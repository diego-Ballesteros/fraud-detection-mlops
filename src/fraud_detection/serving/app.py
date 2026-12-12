"""The REST API: ``create_app`` builds it, and its startup loads the model and the baseline once.

D7 (ADR 0014): the API's logic lives in the package, under mypy and tests; ``app/main.py`` only
mounts it. Endpoints, as ``docs/ROADMAP.md`` section 5.2 lists them:

- ``GET /``: status and links. ``HEAD`` too, the probe Render sends when it starts the service.
- ``GET /health``: ``{"status": "healthy"}``, or 503 while the model is not loaded. ``HEAD`` too,
  with the same status code.
- ``GET /info``: the artifact's identity, the threshold, the input fields, the derived features,
  the package version, and the commit and image from ``GIT_SHA`` and ``IMAGE_TAG``.
- ``POST /predict``: one transaction, validated by ``serving.contract``.
- ``POST /feedback``: the delayed real label of a past prediction, by its ``request_id``; 404 if
  this instance does not hold that prediction, 409 if it was labelled already
  (``serving.feedback``). The label never travels in ``/predict``.
- ``GET /monitor``: the Lab 10 style JSON summary, read from the same Prometheus samples.
- ``GET /metrics``: the Prometheus exposition of the app's own registry, OpenMetrics or the
  classic text format as the ``Accept`` header negotiates (``serving.metrics``).

**Loading happens at startup, once.** ``create_app`` builds the app and its metrics registry and
reads nothing from disk; the lifespan loads the artifact (sha256 checked before unpickling) and
the baseline. If either fails, startup fails and the server does not come up: it never serves a
model it could not verify. Until startup has finished, ``/health`` answers 503.

**No transformation outside the Pipeline** (CLAUDE.md). ``/predict`` puts the five validated
fields into a one-row frame with ``settings.MODEL_INPUT_COLUMNS`` in order and hands it to the
artifact as it is: the derived features, the encoding and the scaling all happen inside it.

**A 422 never turns into a 500.** FastAPI's default handler echoes the invalid input back, and
Starlette renders JSON with ``allow_nan=False``: a request whose amount is NaN was refused by the
contract and then failed while its 422 was being written, so the client got a 500
(docs/ERRORS_AND_LEARNINGS.md, ERR-028). The handler here is FastAPI's own, with the non-finite
numbers of the echo written as text.

**One log line per prediction**, JSON on stdout: request id, score, decision and the fields out
of reference; and one per label received, with its outcome. Nothing is written to files: Render's
disk is ephemeral.

**``/feedback`` has no authentication** (ADR 0014, turn 8B note). What limits it is that it only
accepts a ``request_id`` this same instance issued and still remembers, and each one once.
"""

import json
import math
import os
import time
import uuid
from collections.abc import AsyncIterator, Awaitable, Callable, Sequence
from contextlib import asynccontextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final

import pandas as pd
from fastapi import FastAPI, HTTPException, Request, Response
from fastapi.encoders import jsonable_encoder
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.routing import BaseRoute, Match, Route
from starlette.types import Scope

from fraud_detection import __version__
from fraud_detection.config import settings
from fraud_detection.features.builder import DERIVATION_INPUTS
from fraud_detection.monitoring.performance import OPERATING_THRESHOLD
from fraud_detection.serving.artifact import LoadedArtifact, load_artifact
from fraud_detection.serving.baseline import BASELINE_PATH, ReferenceBaseline
from fraud_detection.serving.contract import (
    OUTCOMES,
    FeedbackRequest,
    FeedbackResponse,
    ModelIdentity,
    PredictionResponse,
    TransactionRequest,
)
from fraud_detection.serving.feedback import (
    AlreadyLabelledError,
    FeedbackStore,
    UnknownPredictionError,
)
from fraud_detection.serving.metrics import UNMATCHED_PATH, ServingMetrics, create_metrics

GIT_SHA_ENV: Final[str] = "GIT_SHA"
IMAGE_TAG_ENV: Final[str] = "IMAGE_TAG"
UNKNOWN: Final[str] = "unknown"
"""What ``/info`` reports for the commit or the image when the environment does not say."""

HEALTHY: Final[str] = "healthy"
UNAVAILABLE: Final[str] = "unavailable"


@dataclass
class _Runtime:
    """What the startup loads; both stay ``None`` until it has finished."""

    artifact: LoadedArtifact | None = None
    baseline: ReferenceBaseline | None = None

    @property
    def loaded(self) -> bool:
        """Whether startup has loaded both the artifact and the baseline."""
        return self.artifact is not None and self.baseline is not None

    def require(self) -> tuple[LoadedArtifact, ReferenceBaseline]:
        """The loaded artifact and baseline, or a 503 if startup has not loaded them."""
        if self.artifact is None or self.baseline is None:
            raise HTTPException(status_code=503, detail="Model not loaded")
        return self.artifact, self.baseline


def route_template(routes: Sequence[BaseRoute], scope: Scope) -> str:
    """The template of the route a request matches, never its raw URL.

    A full match wins; a path that exists under another method (a 405) keeps its template.
    Anything else is ``UNMATCHED_PATH``, so an unknown URL cannot create a new label value.

    Args:
        routes: The app's routes.
        scope: The request's ASGI scope.

    Returns:
        The route template, or ``UNMATCHED_PATH``.
    """
    partial: str | None = None
    for route in routes:
        if not isinstance(route, Route):
            continue
        match, _ = route.matches(scope)
        if match is Match.FULL:
            return route.path
        if match is Match.PARTIAL and partial is None:
            partial = route.path
    return partial if partial is not None else UNMATCHED_PATH


def _percentage(part: float, whole: float) -> float | None:
    """``part`` as a percentage of ``whole``; ``None`` when there is no whole to divide by.

    With no prediction the share is undefined, not zero (docs/METHODOLOGY.md, section 7.1).
    """
    return 100.0 * part / whole if whole else None


def json_safe(value: Any) -> Any:
    """Replace every non-finite float, at any depth, with its text: ``nan``, ``inf``, ``-inf``.

    JSON has no NaN nor infinity, and Starlette refuses to write them.

    Args:
        value: A structure of dicts, lists and scalars, as ``jsonable_encoder`` returns.

    Returns:
        The same structure, with non-finite floats as strings.
    """
    if isinstance(value, float) and not math.isfinite(value):
        return str(value)
    if isinstance(value, dict):
        return {key: json_safe(item) for key, item in value.items()}
    if isinstance(value, list | tuple):
        return [json_safe(item) for item in value]
    return value


def _ratio(part: float, whole: float) -> float | None:
    """``part / whole`` in [0, 1]; ``None`` when there is nothing to divide by."""
    return part / whole if whole else None


def _log_prediction(record: dict[str, Any]) -> None:
    """Write one structured line to stdout, where Docker and Render collect it."""
    print(json.dumps(record), flush=True)


def create_app(
    artifact_path: Path = settings.ARTIFACT_PATH,
    baseline_path: Path = BASELINE_PATH,
    feedback_capacity: int = settings.FEEDBACK_CAPACITY,
) -> FastAPI:
    """Build the API with its own metrics registry; its startup loads the model and the baseline.

    Args:
        artifact_path: The serialized Pipeline; its sha256 must be ``settings.ARTIFACT_SHA256``.
        baseline_path: The reference baseline JSON written by
            ``scripts/build_reference_baseline.py``.
        feedback_capacity: How many recent predictions ``/feedback`` can match a label with.

    Returns:
        The FastAPI app.
    """
    metrics: ServingMetrics = create_metrics()
    feedback_store = FeedbackStore(feedback_capacity)
    runtime = _Runtime()
    git_sha = os.environ.get(GIT_SHA_ENV, UNKNOWN)
    image_tag = os.environ.get(IMAGE_TAG_ENV, UNKNOWN)

    @asynccontextmanager
    async def lifespan(_: FastAPI) -> AsyncIterator[None]:
        artifact = load_artifact(artifact_path)
        baseline = ReferenceBaseline.load(baseline_path)
        metrics.set_model(
            registry_version=artifact.registry_version,
            sha256=artifact.sha256,
            git_sha=git_sha,
            expected_drift_ratio=baseline.expected_rate,
        )
        runtime.artifact, runtime.baseline = artifact, baseline
        yield

    app = FastAPI(
        title="Fraud detection API",
        description=(
            "Scores PaySim transactions with the Course III Pipeline (LightGBM), unchanged. "
            "The request takes exactly five raw fields; any other field is a 422."
        ),
        version=__version__,
        lifespan=lifespan,
    )

    def identity(artifact: LoadedArtifact) -> ModelIdentity:
        return ModelIdentity(
            name=artifact.name, registry_version=artifact.registry_version, sha256=artifact.sha256
        )

    @app.exception_handler(RequestValidationError)
    async def validation_error(_: Request, exc: RequestValidationError) -> JSONResponse:
        """FastAPI's default 422, with the echoed input made JSON-safe."""
        return JSONResponse(
            status_code=422, content={"detail": json_safe(jsonable_encoder(exc.errors()))}
        )

    @app.middleware("http")
    async def count_http_requests(
        request: Request, call_next: Callable[[Request], Awaitable[Response]]
    ) -> Response:
        path = route_template(app.router.routes, request.scope)
        started = time.perf_counter()
        status = 500  # what the client gets if the handler raises
        try:
            response = await call_next(request)
            status = response.status_code
            return response
        finally:
            metrics.observe_http(
                method=request.method,
                path=path,
                status=status,
                seconds=time.perf_counter() - started,
            )

    # HEAD too: Render probes a service it starts with `HEAD /`, and FastAPI, unlike Starlette,
    # does not add HEAD to a GET route. The server drops the body of a HEAD answer.
    @app.api_route("/", methods=["GET", "HEAD"])
    def root() -> dict[str, str]:
        """Status and where to go next."""
        return {
            "service": app.title,
            "status": HEALTHY if runtime.loaded else UNAVAILABLE,
            "docs": "/docs",
            "health": "/health",
            "info": "/info",
        }

    @app.api_route("/health", methods=["GET", "HEAD"])
    def health(response: Response) -> dict[str, str]:
        """``healthy`` once the model and the baseline are loaded; 503 before."""
        if not runtime.loaded:
            response.status_code = 503
            return {"status": UNAVAILABLE}
        return {"status": HEALTHY}

    @app.get("/info")
    def info() -> dict[str, Any]:
        """What is being served: the artifact, its threshold and inputs, and the build."""
        artifact, _ = runtime.require()
        return {
            "model": {
                **identity(artifact).model_dump(),
                "algorithm": artifact.algorithm,
                "size_bytes": artifact.size_bytes,
            },
            "threshold": OPERATING_THRESHOLD,
            "input_fields": list(settings.MODEL_INPUT_COLUMNS),
            "derived_features": list(DERIVATION_INPUTS),
            "app_version": __version__,
            "git_sha": git_sha,
            "image_tag": image_tag,
        }

    @app.post("/predict")
    def predict(transaction: TransactionRequest) -> PredictionResponse:
        """Score one transaction with the artifact, at the fixed threshold."""
        artifact, baseline = runtime.require()
        values = transaction.model_dump()
        rows = pd.DataFrame([values], columns=list(settings.MODEL_INPUT_COLUMNS))
        started = time.perf_counter()
        score = float(artifact.fraud_probability(rows)[0])
        latency = time.perf_counter() - started
        is_fraud = score >= OPERATING_THRESHOLD
        out_of_reference = list(baseline.out_of_reference_fields(values))
        metrics.observe_prediction(
            score=score,
            is_fraud=is_fraud,
            out_of_reference=bool(out_of_reference),
            latency_seconds=latency,
        )
        request_id = uuid.uuid4()
        feedback_store.remember(request_id, is_fraud)
        _log_prediction(
            {
                "event": "prediction",
                "request_id": str(request_id),
                "fraud_probability": score,
                "is_fraud": is_fraud,
                "out_of_reference_fields": out_of_reference,
            }
        )
        return PredictionResponse(
            request_id=request_id,
            fraud_probability=score,
            is_fraud=is_fraud,
            threshold=OPERATING_THRESHOLD,
            out_of_reference_fields=out_of_reference,
            model=identity(artifact),
        )

    @app.post(
        "/feedback",
        responses={
            404: {"description": "This instance never issued that request_id, or discarded it."},
            409: {"description": "That prediction already received its label."},
        },
    )
    def feedback(label: FeedbackRequest) -> FeedbackResponse:
        """Match the real label of a past prediction with what was predicted, once."""
        runtime.require()
        try:
            predicted, outcome = feedback_store.label(label.request_id, label.is_fraud)
        except UnknownPredictionError:
            raise HTTPException(
                status_code=404,
                detail="Unknown request_id: never issued by this instance, or already discarded",
            ) from None
        except AlreadyLabelledError:
            raise HTTPException(
                status_code=409, detail="This prediction already received its label"
            ) from None
        metrics.observe_feedback(outcome)
        _log_prediction(
            {"event": "feedback", "request_id": str(label.request_id), "outcome": outcome}
        )
        return FeedbackResponse(
            request_id=label.request_id,
            outcome=outcome,
            predicted_is_fraud=predicted,
            is_fraud=label.is_fraud,
        )

    @app.get("/monitor")
    def monitor() -> dict[str, Any]:
        """The Lab 10 style summary, read from the same samples ``/metrics`` exposes.

        ``recall_online`` and ``precision_online`` are ratios in [0, 1] over the labels received
        through ``/feedback``, at the API's threshold; ``None`` while their denominator is 0.
        """
        predictions = metrics.value("prediction_requests_total")
        drift = metrics.value("prediction_drift_total")
        fraud = metrics.value("fraud_alerts_total")
        expected = metrics.value("prediction_drift_expected_ratio")
        outcomes = {
            outcome: metrics.value("prediction_feedback_total", {"outcome": outcome})
            for outcome in OUTCOMES
        }
        tp, fp, fn = outcomes["tp"], outcomes["fp"], outcomes["fn"]
        return {
            "predictions": int(predictions),
            "drift_alerts": int(drift),
            "drift_percentage": _percentage(drift, predictions),
            "expected_drift_percentage": 100.0 * expected if runtime.loaded else None,
            "fraud_alerts": int(fraud),
            "fraud_alert_percentage": _percentage(fraud, predictions),
            "feedback_received": int(sum(outcomes.values())),
            "recall_online": _ratio(tp, tp + fn),
            "precision_online": _ratio(tp, tp + fp),
            "model": identity(runtime.artifact).model_dump() if runtime.artifact else None,
            "status": HEALTHY if runtime.loaded else UNAVAILABLE,
        }

    @app.get("/metrics")
    def prometheus_metrics(request: Request) -> Response:
        """Every metric of the app's registry, in the format the ``Accept`` header negotiates."""
        body, content_type = metrics.exposition(request.headers.get("accept"))
        return Response(content=body, media_type=content_type)

    return app
