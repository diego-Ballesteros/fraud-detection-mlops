"""The API's Prometheus metrics (ROADMAP section 5.4), in a registry of their own.

``create_metrics`` builds a new ``CollectorRegistry`` every time it is called, one per app,
never the global one: a test can create the app twice without a "duplicated timeseries" error,
and two apps never share a counter. The process collector is registered in that same registry.
On Linux it exposes ``process_cpu_seconds_total`` and ``process_resident_memory_bytes``; on
Windows it exposes nothing, because it reads ``/proc``.

**Every label value that is known in advance is born at 0.** ``prediction_feedback_total``
creates its four ``outcome`` series (tp, fp, fn, tn) when the registry is built, so they are in
``/metrics`` at 0 before the first label arrives. A series that appears with its first increment
loses that increment in ``rate()`` and ``increase()``: Prometheus never saw it at 0
(docs/ERRORS_AND_LEARNINGS.md, ERR-032).

**The score buckets are declared, and the threshold is one of them,** so the histogram splits
the scores exactly where the decision does. A bucket counts the scores *at or below* its bound,
and the decision is ``score >= threshold``: a score exactly equal to the threshold lands in the
threshold's bucket and is also a fraud alert. ``fraud_alerts_total`` is the exact count.

The JSON summary of ``/monitor`` reads these same samples back (``value``): there is no
parallel counter that could disagree with what Prometheus scrapes.

**The format is negotiated, and the content type is the encoder's own.** ``exposition`` hands
the request's ``Accept`` header to ``prometheus_client.exposition.choose_encoder`` and answers
with the body that encoder writes and the content type it returns, so the two cannot disagree.
Prometheus 2.x and 3.x ask for OpenMetrics first and get it; a request with no ``Accept`` gets
the classic text format, ``text/plain; version=0.0.4``. Both carry the same samples.
"""

from dataclasses import dataclass
from typing import Final

from prometheus_client import (
    CollectorRegistry,
    Counter,
    Gauge,
    Histogram,
    ProcessCollector,
)
from prometheus_client.exposition import choose_encoder

from fraud_detection.monitoring.performance import OPERATING_THRESHOLD
from fraud_detection.serving.contract import OUTCOMES, Outcome

SCORE_BUCKETS: Final[tuple[float, ...]] = (
    0.0001,
    0.001,
    0.01,
    0.05,
    0.1,
    0.2,
    0.3,
    0.4,
    OPERATING_THRESHOLD,
    0.5,
    0.6,
    0.7,
    0.8,
    0.9,
    0.99,
    0.999,
)
"""Upper bounds of the score histogram, the operating threshold among them; ``+Inf`` is added
by the client. The low end is fine-grained because legitimate scores pile up near zero."""

UNMATCHED_PATH: Final[str] = "unmatched"
"""The ``path`` label of a request that matched no route, instead of its raw URL."""


@dataclass(frozen=True)
class ServingMetrics:
    """Every metric of the catalog, bound to the one registry that exposes them.

    Attributes:
        registry: The app's own registry; ``/metrics`` exposes it.
        prediction_requests: Predictions served.
        prediction_drift: Predictions with some field out of reference (ADR 0016).
        prediction_drift_expected_ratio: The share the rule flags on the reference period.
        fraud_alerts: Predictions at or over the threshold.
        prediction_score: Distribution of the score.
        prediction_latency: Time the Pipeline takes to score one request.
        http_requests: Requests by method, route template and status code.
        http_request_duration: End-to-end latency by method and route template.
        model_info: 1, labelled with the artifact and the commit being served.
        prediction_feedback: Delayed labels received, by outcome (tp, fp, fn, tn).
    """

    registry: CollectorRegistry
    prediction_requests: Counter
    prediction_drift: Counter
    prediction_drift_expected_ratio: Gauge
    fraud_alerts: Counter
    prediction_score: Histogram
    prediction_latency: Histogram
    http_requests: Counter
    http_request_duration: Histogram
    model_info: Gauge
    prediction_feedback: Counter

    def set_model(
        self, *, registry_version: str, sha256: str, git_sha: str, expected_drift_ratio: float
    ) -> None:
        """Publish what is being served, once the artifact and the baseline are loaded.

        Args:
            registry_version: The artifact's version in the Model Registry.
            sha256: The sha256 of the artifact's bytes.
            git_sha: The commit the image was built from.
            expected_drift_ratio: The baseline's expected rate.
        """
        self.model_info.labels(
            registry_version=registry_version, sha256=sha256, git_sha=git_sha
        ).set(1)
        self.prediction_drift_expected_ratio.set(expected_drift_ratio)

    def observe_prediction(
        self, *, score: float, is_fraud: bool, out_of_reference: bool, latency_seconds: float
    ) -> None:
        """Count one served prediction.

        Args:
            score: The fraud probability.
            is_fraud: Whether the score is at or over the threshold.
            out_of_reference: Whether some field of the request is out of reference.
            latency_seconds: Time the Pipeline took.
        """
        self.prediction_requests.inc()
        if out_of_reference:
            self.prediction_drift.inc()
        if is_fraud:
            self.fraud_alerts.inc()
        self.prediction_score.observe(score)
        self.prediction_latency.observe(latency_seconds)

    def observe_http(self, *, method: str, path: str, status: int, seconds: float) -> None:
        """Count one HTTP request, whatever its outcome.

        Args:
            method: The HTTP method.
            path: The route template, or ``UNMATCHED_PATH``; never the raw URL.
            status: The response status code.
            seconds: Time from receiving the request to having the response.
        """
        self.http_requests.labels(method=method, path=path, status=str(status)).inc()
        self.http_request_duration.labels(method=method, path=path).observe(seconds)

    def observe_feedback(self, outcome: Outcome) -> None:
        """Count one delayed label, by the outcome it gave its prediction.

        Args:
            outcome: ``tp``, ``fp``, ``fn`` or ``tn``.
        """
        self.prediction_feedback.labels(outcome=outcome).inc()

    def value(self, sample: str, labels: dict[str, str] | None = None) -> float:
        """Read one sample back from the registry.

        Args:
            sample: The sample name, such as ``prediction_requests_total``.
            labels: The sample's labels, for a labelled metric; ``None`` for an unlabelled one.

        Returns:
            Its current value.

        Raises:
            KeyError: If the registry has no such sample: an unknown name is an error, not 0.
        """
        found = self.registry.get_sample_value(sample, labels)
        if found is None:
            raise KeyError(f"No sample {sample!r} with labels {labels} in the registry")
        return float(found)

    def exposition(self, accept: str | None = None) -> tuple[bytes, str]:
        """Every metric of the registry, in the format the ``Accept`` header asks for.

        Args:
            accept: The request's ``Accept`` header; ``None`` or empty means the classic text
                format.

        Returns:
            The body and its content type, both from the encoder ``choose_encoder`` picked.
        """
        encoder, content_type = choose_encoder(accept or "")
        return encoder(self.registry), content_type


def create_metrics() -> ServingMetrics:
    """Build the catalog in a new registry, with the process collector registered there.

    Returns:
        The metrics, all at zero, the four feedback outcomes included; ``set_model`` publishes
        the model once it is loaded.
    """
    registry = CollectorRegistry()
    ProcessCollector(registry=registry)
    prediction_feedback = Counter(
        "prediction_feedback_total",
        "Delayed labels received through /feedback, by the outcome of their prediction.",
        labelnames=("outcome",),
        registry=registry,
    )
    for outcome in OUTCOMES:
        prediction_feedback.labels(outcome=outcome)  # born at 0 (ERR-032)
    return ServingMetrics(
        registry=registry,
        prediction_requests=Counter(
            "prediction_requests_total", "Predictions served.", registry=registry
        ),
        prediction_drift=Counter(
            "prediction_drift_total",
            "Predictions with some money field over the reference 0.999 quantile (ADR 0016).",
            registry=registry,
        ),
        prediction_drift_expected_ratio=Gauge(
            "prediction_drift_expected_ratio",
            "Share of reference rows the drift rule flags: the rate to read the counter against.",
            registry=registry,
        ),
        fraud_alerts=Counter(
            "fraud_alerts_total",
            "Predictions at or over the operating threshold.",
            registry=registry,
        ),
        prediction_score=Histogram(
            "prediction_score",
            "Fraud probability of each prediction.",
            buckets=SCORE_BUCKETS,
            registry=registry,
        ),
        prediction_latency=Histogram(
            "prediction_latency_seconds",
            "Time the Pipeline takes to score one request.",
            registry=registry,
        ),
        http_requests=Counter(
            "http_requests_total",
            "HTTP requests by method, route template and status code.",
            labelnames=("method", "path", "status"),
            registry=registry,
        ),
        http_request_duration=Histogram(
            "http_request_duration_seconds",
            "End-to-end latency of HTTP requests by method and route template.",
            labelnames=("method", "path"),
            registry=registry,
        ),
        model_info=Gauge(
            "model_info",
            "1 for the artifact and the commit being served.",
            labelnames=("registry_version", "sha256", "git_sha"),
            registry=registry,
        ),
        prediction_feedback=prediction_feedback,
    )
