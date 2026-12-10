"""Tests of the API through ``TestClient``: endpoints, counters, the JSON summary and the log line.

The real artifact is loaded in every test; the drift baseline is a synthetic one, injected, so
the expected counts are known exactly. One test starts the app on its default paths, so the
committed baseline is exercised too.
"""

import json
import shutil
import uuid
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient
from prometheus_client.openmetrics import parser as openmetrics_parser
from prometheus_client.parser import text_string_to_metric_families

from fraud_detection import __version__
from fraud_detection.config import settings
from fraud_detection.features.builder import DERIVATION_INPUTS
from fraud_detection.monitoring.performance import OPERATING_THRESHOLD
from fraud_detection.serving.app import GIT_SHA_ENV, IMAGE_TAG_ENV, create_app
from fraud_detection.serving.artifact import ArtifactIntegrityError
from fraud_detection.serving.baseline import ReferenceBaseline
from fraud_detection.serving.contract import OUTCOMES
from fraud_detection.serving.metrics import UNMATCHED_PATH

FRAUD = {
    "step": 450,
    "type": "TRANSFER",
    "amount": 181000.0,
    "oldbalanceOrg": 181000.0,
    "oldbalanceDest": 0.0,
}
LEGITIMATE = {
    "step": 450,
    "type": "PAYMENT",
    "amount": 9839.64,
    "oldbalanceOrg": 170136.0,
    "oldbalanceDest": 0.0,
}

# Cuts chosen so the two known requests land on known sides:
# FRAUD: amount 181,000 > 100,000 and oldbalanceOrg 181,000 > 175,000 -> two fields out.
# LEGITIMATE: 9,839.64 <= 100,000 and 170,136 <= 175,000; and 0 > 0 is false -> none.
SYNTHETIC = ReferenceBaseline(
    cutoffs={"amount": 100_000.0, "oldbalanceOrg": 175_000.0, "oldbalanceDest": 0.0},
    quantile=0.999,
    rows=1000,
    flagged_rows=4,
    first_step=1,
    last_step=settings.REFERENCE_LAST_STEP,
)


@pytest.fixture
def baseline_path(tmp_path: Path) -> Path:
    path = tmp_path / "reference_baseline.json"
    SYNTHETIC.save(path)
    return path


@pytest.fixture
def client(baseline_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[TestClient]:
    monkeypatch.delenv(GIT_SHA_ENV, raising=False)
    monkeypatch.delenv(IMAGE_TAG_ENV, raising=False)
    with TestClient(create_app(baseline_path=baseline_path)) as started:
        yield started


def samples(client: TestClient) -> dict[tuple[str, frozenset[tuple[str, str]]], float]:
    """Every sample of /metrics, parsed with the Prometheus client's own text parser."""
    response = client.get("/metrics")
    assert response.status_code == 200
    return {
        (sample.name, frozenset(sample.labels.items())): sample.value
        for family in text_string_to_metric_families(response.text)
        for sample in family.samples
    }


def sample(
    found: dict[tuple[str, frozenset[tuple[str, str]]], float], name: str, **labels: str
) -> float:
    return found[(name, frozenset(labels.items()))]


def send_known_traffic(client: TestClient) -> None:
    """3 frauds, 4 legitimate, one 422 and one unknown route."""
    for payload in [FRAUD] * 3 + [LEGITIMATE] * 4:
        assert client.post("/predict", json=payload).status_code == 200
    assert client.post("/predict", json={**FRAUD, "newbalanceOrig": 0.0}).status_code == 422
    assert client.get("/does-not-exist/12345").status_code == 404


def test_health_and_info(client: TestClient) -> None:
    assert client.get("/health").json() == {"status": "healthy"}
    info = client.get("/info").json()
    assert info["model"] == {
        "name": settings.REGISTERED_MODEL_NAME,
        "registry_version": settings.ARTIFACT_VERSION,
        "sha256": settings.ARTIFACT_SHA256,
        "algorithm": "LGBMClassifier",
        "size_bytes": settings.ARTIFACT_PATH.stat().st_size,
    }
    assert info["threshold"] == OPERATING_THRESHOLD
    assert info["input_fields"] == list(settings.MODEL_INPUT_COLUMNS)
    assert info["derived_features"] == list(DERIVATION_INPUTS)
    assert info["app_version"] == __version__
    assert (info["git_sha"], info["image_tag"]) == ("unknown", "unknown")
    root = client.get("/").json()
    assert (root["status"], root["docs"], root["health"]) == ("healthy", "/docs", "/health")


def test_head_on_the_root_answers_200_like_get(client: TestClient) -> None:
    """Render probes a service it starts with ``HEAD /``; a 405 there reads as a failed probe."""
    head = client.head("/")
    assert head.status_code == 200
    assert head.headers["content-type"] == client.get("/").headers["content-type"]


def test_head_on_health_answers_the_status_of_get(client: TestClient, baseline_path: Path) -> None:
    """``HEAD /health`` is 200 once the model is loaded and 503 before, as ``GET`` is."""
    assert client.head("/health").status_code == 200
    not_started = TestClient(create_app(baseline_path=baseline_path))
    assert not_started.head("/health").status_code == 503


def test_info_and_model_info_read_the_build_from_the_environment(
    baseline_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv(GIT_SHA_ENV, "abc1234")
    monkeypatch.setenv(IMAGE_TAG_ENV, "sha-abc1234")
    with TestClient(create_app(baseline_path=baseline_path)) as started:
        info = started.get("/info").json()
        assert (info["git_sha"], info["image_tag"]) == ("abc1234", "sha-abc1234")
        labels = {
            "registry_version": settings.ARTIFACT_VERSION,
            "sha256": settings.ARTIFACT_SHA256,
            "git_sha": "abc1234",
        }
        assert sample(samples(started), "model_info", **labels) == 1.0


def test_predict_the_two_known_cases(client: TestClient) -> None:
    fraud = client.post("/predict", json=FRAUD)
    assert fraud.status_code == 200
    body = fraud.json()
    assert body["is_fraud"] is True
    assert body["fraud_probability"] >= OPERATING_THRESHOLD
    assert body["threshold"] == OPERATING_THRESHOLD
    assert body["out_of_reference_fields"] == ["amount", "oldbalanceOrg"]
    assert body["model"] == {
        "name": settings.REGISTERED_MODEL_NAME,
        "registry_version": settings.ARTIFACT_VERSION,
        "sha256": settings.ARTIFACT_SHA256,
    }
    assert uuid.UUID(body["request_id"]).version == 4

    legitimate = client.post("/predict", json=LEGITIMATE).json()
    assert legitimate["is_fraud"] is False
    assert legitimate["fraud_probability"] < OPERATING_THRESHOLD
    assert legitimate["out_of_reference_fields"] == []
    assert legitimate["request_id"] != body["request_id"]


@pytest.mark.parametrize(
    ("payload", "location"),
    [
        ({**FRAUD, "newbalanceOrig": 0.0}, ["body", "newbalanceOrig"]),
        ({**FRAUD, "isFraud": 1}, ["body", "isFraud"]),
        ({**FRAUD, "type": "WIRE"}, ["body", "type"]),
        ({key: value for key, value in FRAUD.items() if key != "amount"}, ["body", "amount"]),
        ({**FRAUD, "amount": -1.0}, ["body", "amount"]),
    ],
)
def test_contract_violations_are_422(
    client: TestClient, payload: dict[str, Any], location: list[str]
) -> None:
    response = client.post("/predict", json=payload)
    assert response.status_code == 422
    assert [error["loc"] for error in response.json()["detail"]] == [location]


def test_an_integer_in_a_float_field_is_accepted(client: TestClient) -> None:
    """The one widening strict mode keeps: 181000 is the same amount as 181000.0."""
    as_float = client.post("/predict", json=FRAUD)
    as_int = client.post("/predict", json={**FRAUD, "amount": 181000, "oldbalanceOrg": 181000})
    assert (as_float.status_code, as_int.status_code) == (200, 200)
    assert as_int.json()["fraud_probability"] == as_float.json()["fraud_probability"]


@pytest.mark.parametrize(
    ("field", "value", "error_type"),
    [
        ("step", True, "int_type"),
        ("amount", "100", "float_type"),
        ("step", 450.0, "int_type"),
        ("step", "450", "int_type"),
    ],
)
def test_a_value_of_another_json_type_is_422_not_coerced(
    client: TestClient, field: str, value: Any, error_type: str
) -> None:
    """Strict contract: in lax mode these four were 200, ``true`` scored as step 1 and ``"100"``
    as an amount of 100 (measured in turn 6C, ADR 0014)."""
    response = client.post("/predict", json={**FRAUD, field: value})
    assert response.status_code == 422
    assert [(error["loc"], error["type"]) for error in response.json()["detail"]] == [
        (["body", field], error_type)
    ]
    assert sample(samples(client), "prediction_requests_total") == 0


@pytest.mark.parametrize(
    ("token", "echoed"),
    [("NaN", "nan"), ("Infinity", "inf"), ("-Infinity", "-inf"), ("1e400", "inf")],
)
def test_non_finite_numbers_in_the_raw_body_are_422_not_500(
    client: TestClient, token: str, echoed: str
) -> None:
    """ERR-028: the 422 echoes the input, and JSON cannot carry NaN; it used to become a 500.
    1e400 overflows to infinity when the body is parsed."""
    body = (
        f'{{"step": 450, "type": "TRANSFER", "amount": {token}, '
        '"oldbalanceOrg": 1.0, "oldbalanceDest": 0.0}'
    )
    response = client.post("/predict", content=body, headers={"content-type": "application/json"})
    assert response.status_code == 422
    (error,) = response.json()["detail"]
    assert (error["loc"], error["type"], error["input"]) == (
        ["body", "amount"],
        "finite_number",
        echoed,
    )
    found = samples(client)
    assert sample(found, "http_requests_total", method="POST", path="/predict", status="422") == 1
    assert (
        "http_requests_total",
        frozenset({("method", "POST"), ("path", "/predict"), ("status", "500")}),
    ) not in found


def test_counters_count_exactly_what_was_served(client: TestClient) -> None:
    send_known_traffic(client)
    found = samples(client)
    assert sample(found, "prediction_requests_total") == 7
    assert sample(found, "prediction_drift_total") == 3
    assert sample(found, "fraud_alerts_total") == 3
    assert sample(found, "prediction_drift_expected_ratio") == SYNTHETIC.expected_rate == 0.004
    assert sample(found, "prediction_score_count") == 7
    assert sample(found, "prediction_latency_seconds_count") == 7
    # The threshold is a bucket bound: the 4 legitimate scores lie at or below it.
    threshold_bucket = [
        value
        for (name, labels), value in found.items()
        if name == "prediction_score_bucket" and float(dict(labels)["le"]) == OPERATING_THRESHOLD
    ]
    assert threshold_bucket == [4]


def test_http_requests_use_the_route_template_and_count_the_422(client: TestClient) -> None:
    send_known_traffic(client)
    found = samples(client)
    assert sample(found, "http_requests_total", method="POST", path="/predict", status="200") == 7
    assert sample(found, "http_requests_total", method="POST", path="/predict", status="422") == 1
    assert (
        sample(found, "http_requests_total", method="GET", path=UNMATCHED_PATH, status="404") == 1
    )
    assert sample(found, "http_request_duration_seconds_count", method="POST", path="/predict") == 8
    paths = {dict(labels).get("path") for (name, labels) in found if name == "http_requests_total"}
    assert not any(path and "does-not-exist" in path for path in paths), paths


def test_monitor_reads_the_same_counters(client: TestClient) -> None:
    send_known_traffic(client)
    monitor = client.get("/monitor").json()
    found = samples(client)
    assert monitor == {
        "predictions": 7,
        "drift_alerts": 3,
        "drift_percentage": 100.0 * 3 / 7,
        "expected_drift_percentage": 100.0 * SYNTHETIC.expected_rate,
        "fraud_alerts": 3,
        "fraud_alert_percentage": 100.0 * 3 / 7,
        "feedback_received": 0,
        "recall_online": None,
        "precision_online": None,
        "model": {
            "name": settings.REGISTERED_MODEL_NAME,
            "registry_version": settings.ARTIFACT_VERSION,
            "sha256": settings.ARTIFACT_SHA256,
        },
        "status": "healthy",
    }
    assert monitor["predictions"] == sample(found, "prediction_requests_total")
    assert monitor["drift_alerts"] == sample(found, "prediction_drift_total")
    assert monitor["fraud_alerts"] == sample(found, "fraud_alerts_total")


def test_monitor_with_no_prediction_has_no_percentage(client: TestClient) -> None:
    monitor = client.get("/monitor").json()
    assert (monitor["predictions"], monitor["drift_percentage"]) == (0, None)
    assert monitor["fraud_alert_percentage"] is None


# The Accept header Prometheus sends by default when it scrapes: 2.x without scrape_protocols,
# and 3.x. choose_encoder reads the entries in order and takes the first OpenMetrics or text
# entry it supports, so the q-values do not change which encoder answers.
PROMETHEUS_ACCEPT = {
    "prometheus-2": (
        "application/openmetrics-text;version=1.0.0,application/openmetrics-text;version=0.0.1;"
        "q=0.75,text/plain;version=0.0.4;q=0.5,*/*;q=0.1"
    ),
    "prometheus-3": (
        "application/openmetrics-text;version=1.0.0;escaping=allow-utf-8;q=0.5,"
        "application/openmetrics-text;version=0.0.1;q=0.4,"
        "text/plain;version=1.0.0;escaping=allow-utf-8;q=0.3,"
        "text/plain;version=0.0.4;q=0.2,*/*;q=0.1"
    ),
}
CLASSIC_TEXT = "text/plain; version=0.0.4; charset=utf-8"


@pytest.mark.parametrize("accept", PROMETHEUS_ACCEPT.values(), ids=PROMETHEUS_ACCEPT)
def test_metrics_answer_prometheus_in_openmetrics(client: TestClient, accept: str) -> None:
    assert client.post("/predict", json=FRAUD).status_code == 200
    response = client.get("/metrics", headers={"accept": accept})
    assert response.status_code == 200
    assert response.headers["content-type"].startswith(
        "application/openmetrics-text; version=1.0.0; charset=utf-8"
    )
    for name in ("prediction_requests_total", "prediction_drift_total", "model_info"):
        assert name in response.text
    # Parsed with the OpenMetrics parser, which refuses the classic text format (control below).
    found = {
        sample.name: sample.value
        for family in openmetrics_parser.text_string_to_metric_families(response.text)
        for sample in family.samples
        if not sample.labels
    }
    assert found["prediction_requests_total"] == 1


def test_metrics_with_an_empty_accept_are_the_classic_text_format(client: TestClient) -> None:
    assert client.post("/predict", json=FRAUD).status_code == 200
    response = client.get("/metrics", headers={"accept": ""})
    assert response.status_code == 200
    assert response.headers["content-type"] == CLASSIC_TEXT
    for name in ("prediction_requests_total", "prediction_drift_total", "model_info"):
        assert name in response.text
    found = {
        sample.name: sample.value
        for family in text_string_to_metric_families(response.text)
        for sample in family.samples
        if not sample.labels
    }
    assert found["prediction_requests_total"] == 1
    # Control: the OpenMetrics parser refuses this body, so the parse in the OpenMetrics test is
    # what tells the two formats apart, not the presence of a sample name.
    with pytest.raises(ValueError):  # noqa: PT011 - any refusal is the point
        list(openmetrics_parser.text_string_to_metric_families(response.text))


def test_one_log_line_per_prediction(
    client: TestClient, capsys: pytest.CaptureFixture[str]
) -> None:
    capsys.readouterr()
    body = client.post("/predict", json=FRAUD).json()
    lines = [
        json.loads(line) for line in capsys.readouterr().out.splitlines() if line.startswith("{")
    ]
    assert lines == [
        {
            "event": "prediction",
            "request_id": body["request_id"],
            "fraud_probability": body["fraud_probability"],
            "is_fraud": True,
            "out_of_reference_fields": ["amount", "oldbalanceOrg"],
        }
    ]


def test_before_startup_the_app_is_unavailable(baseline_path: Path) -> None:
    """Without running the lifespan nothing is loaded: /health is 503, and so is /predict."""
    not_started = TestClient(create_app(baseline_path=baseline_path))
    health = not_started.get("/health")
    assert (health.status_code, health.json()) == (503, {"status": "unavailable"})
    assert not_started.post("/predict", json=FRAUD).status_code == 503
    assert not_started.get("/info").status_code == 503
    assert not_started.get("/monitor").json()["status"] == "unavailable"


def test_startup_refuses_an_altered_artifact(baseline_path: Path, tmp_path: Path) -> None:
    altered = tmp_path / "altered.pkl"
    shutil.copyfile(settings.ARTIFACT_PATH, altered)
    with altered.open("ab") as stream:
        stream.write(b"\0")
    with (
        pytest.raises(ArtifactIntegrityError),
        TestClient(create_app(artifact_path=altered, baseline_path=baseline_path)),
    ):
        pass


def test_two_apps_have_their_own_registries(baseline_path: Path) -> None:
    with (
        TestClient(create_app(baseline_path=baseline_path)) as first,
        TestClient(create_app(baseline_path=baseline_path)) as second,
    ):
        first.post("/predict", json=FRAUD)
        assert sample(samples(first), "prediction_requests_total") == 1
        assert sample(samples(second), "prediction_requests_total") == 0


def test_the_default_paths_serve_the_committed_baseline() -> None:
    committed = ReferenceBaseline.load()
    with TestClient(create_app()) as started:
        assert started.get("/health").status_code == 200
        monitor = started.get("/monitor").json()
        assert monitor["expected_drift_percentage"] == 100.0 * committed.expected_rate
        body = started.post("/predict", json=FRAUD).json()
        assert body["out_of_reference_fields"] == list(committed.out_of_reference_fields(FRAUD))


# --- /feedback: the delayed label --------------------------------------------------------------


def predict_id(client: TestClient, payload: dict[str, Any]) -> str:
    response = client.post("/predict", json=payload)
    assert response.status_code == 200
    return str(response.json()["request_id"])


def feedback_samples(client: TestClient) -> dict[str, float]:
    found = samples(client)
    return {
        outcome: sample(found, "prediction_feedback_total", outcome=outcome) for outcome in OUTCOMES
    }


def test_metrics_expose_the_four_outcomes_at_zero_before_any_label(client: TestClient) -> None:
    """Born at 0 (ERR-032): Prometheus must see each series before its first increment."""
    assert feedback_samples(client) == {"tp": 0, "fp": 0, "fn": 0, "tn": 0}
    # Control: the parse reads a real value, not a default. One label moves exactly one series.
    client.post("/feedback", json={"request_id": predict_id(client, FRAUD), "is_fraud": True})
    assert feedback_samples(client) == {"tp": 1, "fp": 0, "fn": 0, "tn": 0}


@pytest.mark.parametrize(
    ("payload", "real", "outcome"),
    [
        (FRAUD, True, "tp"),
        (FRAUD, False, "fp"),
        (LEGITIMATE, True, "fn"),
        (LEGITIMATE, False, "tn"),
    ],
)
def test_a_label_lands_in_its_outcome(
    client: TestClient, payload: dict[str, Any], real: bool, outcome: str
) -> None:
    request_id = predict_id(client, payload)
    response = client.post("/feedback", json={"request_id": request_id, "is_fraud": real})
    assert response.status_code == 200
    assert response.json() == {
        "request_id": request_id,
        "outcome": outcome,
        "predicted_is_fraud": payload is FRAUD,
        "is_fraud": real,
    }
    counts = feedback_samples(client)
    assert counts == {name: float(name == outcome) for name in OUTCOMES}


def test_an_unknown_request_id_is_404_and_counts_nothing(client: TestClient) -> None:
    predict_id(client, FRAUD)
    response = client.post("/feedback", json={"request_id": str(uuid.uuid4()), "is_fraud": True})
    assert response.status_code == 404
    assert sum(feedback_samples(client).values()) == 0


def test_a_second_label_is_409_and_the_first_stands(client: TestClient) -> None:
    request_id = predict_id(client, FRAUD)
    first = client.post("/feedback", json={"request_id": request_id, "is_fraud": True})
    again = client.post("/feedback", json={"request_id": request_id, "is_fraud": False})
    assert (first.status_code, again.status_code) == (200, 409)
    assert feedback_samples(client) == {"tp": 1, "fp": 0, "fn": 0, "tn": 0}


def test_a_discarded_prediction_is_404(baseline_path: Path) -> None:
    with TestClient(create_app(baseline_path=baseline_path, feedback_capacity=2)) as small:
        oldest, kept_1, kept_2 = (predict_id(small, LEGITIMATE) for _ in range(3))
        assert (
            small.post("/feedback", json={"request_id": oldest, "is_fraud": False}).status_code
            == 404
        )
        for kept in (kept_1, kept_2):
            assert (
                small.post("/feedback", json={"request_id": kept, "is_fraud": False}).status_code
                == 200
            )
        assert feedback_samples(small) == {"tp": 0, "fp": 0, "fn": 0, "tn": 2}


@pytest.mark.parametrize(
    "body",
    [
        {"is_fraud": True},
        {"request_id": "VALID"},
        {"request_id": "not-a-uuid", "is_fraud": True},
        {"request_id": 12345, "is_fraud": True},
        {"request_id": "VALID", "is_fraud": 1},
        {"request_id": "VALID", "is_fraud": "true"},
        {"request_id": "VALID", "is_fraud": None},
        {"request_id": "VALID", "is_fraud": True, "fraud_probability": 0.9},
    ],
    ids=[
        "no-request-id",
        "no-label",
        "malformed-id",
        "integer-id",
        "integer-label",
        "string-label",
        "null-label",
        "extra-field",
    ],
)
def test_an_invalid_feedback_body_is_422_and_counts_nothing(
    client: TestClient, body: dict[str, Any]
) -> None:
    request_id = predict_id(client, FRAUD)
    filled = {key: request_id if value == "VALID" else value for key, value in body.items()}
    assert client.post("/feedback", json=filled).status_code == 422
    assert sum(feedback_samples(client).values()) == 0
    # Control: the same prediction still accepts a valid label, so the 422 was the body's.
    valid = client.post("/feedback", json={"request_id": request_id, "is_fraud": True})
    assert valid.status_code == 200


def test_the_label_never_travels_in_predict(client: TestClient) -> None:
    for label in ("is_fraud", "isFraud"):
        assert client.post("/predict", json={**FRAUD, label: True}).status_code == 422


def test_monitor_reads_the_feedback_counters(client: TestClient) -> None:
    labels = [(FRAUD, True)] * 3 + [(FRAUD, False)] + [(LEGITIMATE, True)] * 2
    labels += [(LEGITIMATE, False)] * 4
    for payload, real in labels:
        request_id = predict_id(client, payload)
        assert (
            client.post("/feedback", json={"request_id": request_id, "is_fraud": real}).status_code
            == 200
        )
    monitor = client.get("/monitor").json()
    counts = feedback_samples(client)
    assert counts == {"tp": 3, "fp": 1, "fn": 2, "tn": 4}
    assert monitor["feedback_received"] == sum(counts.values()) == 10
    assert monitor["recall_online"] == counts["tp"] / (counts["tp"] + counts["fn"]) == 3 / 5
    assert monitor["precision_online"] == counts["tp"] / (counts["tp"] + counts["fp"]) == 3 / 4


def test_monitor_has_no_recall_without_frauds_labelled(client: TestClient) -> None:
    """Only legitimate labels: recall has no denominator, precision neither (no alert labelled)."""
    request_id = predict_id(client, LEGITIMATE)
    client.post("/feedback", json={"request_id": request_id, "is_fraud": False})
    monitor = client.get("/monitor").json()
    assert monitor["feedback_received"] == 1
    assert (monitor["recall_online"], monitor["precision_online"]) == (None, None)


def test_one_log_line_per_label(client: TestClient, capsys: pytest.CaptureFixture[str]) -> None:
    request_id = predict_id(client, LEGITIMATE)
    capsys.readouterr()
    client.post("/feedback", json={"request_id": request_id, "is_fraud": True})
    lines = [
        json.loads(line) for line in capsys.readouterr().out.splitlines() if line.startswith("{")
    ]
    assert lines == [{"event": "feedback", "request_id": request_id, "outcome": "fn"}]


def test_before_startup_feedback_is_unavailable(baseline_path: Path) -> None:
    not_started = TestClient(create_app(baseline_path=baseline_path))
    response = not_started.post(
        "/feedback", json={"request_id": str(uuid.uuid4()), "is_fraud": True}
    )
    assert response.status_code == 503
