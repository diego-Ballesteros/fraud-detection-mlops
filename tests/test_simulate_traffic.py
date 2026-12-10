"""Tests of ``scripts/simulate_traffic.py``: its guards, the rows it sends, and one run end to end.

No test reads the production parquet (CI has no data): the rows are synthetic. The end-to-end
test hands the script's ``send`` a ``TestClient`` of the real app, which is an ``httpx.Client``,
so the requests go through the whole API without a server.
"""

import importlib.util
import math
from collections.abc import Iterator
from pathlib import Path
from types import ModuleType
from typing import Any

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from fraud_detection.config import settings
from fraud_detection.serving.app import create_app
from fraud_detection.serving.baseline import ReferenceBaseline

SCRIPT = settings.ROOT_DIR / "scripts" / "simulate_traffic.py"


def load_script() -> ModuleType:
    spec = importlib.util.spec_from_file_location("simulate_traffic", SCRIPT)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


sim = load_script()


def synthetic_production(rows: int) -> pd.DataFrame:
    """Alternating frauds (a TRANSFER that empties the account) and ordinary payments."""
    fraud = [i % 2 == 0 for i in range(rows)]
    return pd.DataFrame(
        {
            "step": [settings.PRODUCTION_FIRST_STEP + (rows - i) for i in range(rows)],
            "type": ["TRANSFER" if f else "PAYMENT" for f in fraud],
            "amount": [181_000.0 if f else 9_839.64 for f in fraud],
            "nameOrig": ["C1"] * rows,
            "oldbalanceOrg": [181_000.0 if f else 170_136.0 for f in fraud],
            "oldbalanceDest": [0.0] * rows,
            "isFraud": [int(f) for f in fraud],
        }
    )


def test_a_shift_is_amount_with_a_positive_factor() -> None:
    shift = sim.parse_shift("amount=10", 0.5)
    assert (shift.field, shift.factor, shift.from_fraction) == ("amount", 10.0, 0.5)
    assert shift.first_position(3000) == 1500
    assert shift.first_position(5) == 3  # ceil: the shifted segment never starts early


@pytest.mark.parametrize(
    ("spec", "fraction"),
    [
        ("oldbalanceOrg=10", 0.5),
        ("amount", 0.5),
        ("amount=x", 0.5),
        ("amount=0", 0.5),
        ("amount=-2", 0.5),
        ("amount=nan", 0.5),
        ("amount=inf", 0.5),
        ("amount=10", 1.0),
        ("amount=10", -0.1),
    ],
)
def test_an_impossible_shift_is_refused(spec: str, fraction: float) -> None:
    with pytest.raises(ValueError):  # noqa: PT011 - any refusal is the point
        sim.parse_shift(spec, fraction)


def test_render_gets_at_most_two_predictions_per_second() -> None:
    sim.check_rate("https://fraud-api.onrender.com", 2.0)
    sim.check_rate("http://localhost:8000", 50.0)
    with pytest.raises(ValueError, match="Render"):
        sim.check_rate("https://fraud-api.onrender.com", 2.5)
    with pytest.raises(ValueError, match="positive"):
        sim.check_rate("http://localhost:8000", 0.0)


def test_the_rows_are_reproducible_in_step_order_and_shift_only_amount() -> None:
    production = synthetic_production(40)
    plain = sim.select_rows(production, 20, None)
    assert plain.equals(sim.select_rows(production, 20, None))
    assert plain["step"].is_monotonic_increasing
    assert not plain["shifted"].any()
    shifted = sim.select_rows(production, 20, sim.parse_shift("amount=10", 0.5))
    assert shifted["shifted"].tolist() == [False] * 10 + [True] * 10
    assert (shifted["amount"][10:] == 10 * plain["amount"][10:]).all()
    assert (shifted["amount"][:10] == plain["amount"][:10]).all()
    untouched = ["source_row", "step", "type", "oldbalanceOrg", "oldbalanceDest", "label"]
    assert shifted[untouched].equals(plain[untouched])
    with pytest.raises(ValueError, match="--n"):
        sim.select_rows(production, 41, None)


def test_the_payload_is_the_contract_in_native_json_types() -> None:
    row = sim.select_rows(synthetic_production(4), 1, None).iloc[0]
    body = sim.payload(row.to_dict())
    assert tuple(body) == settings.MODEL_INPUT_COLUMNS  # no label, no extra field
    assert type(body["step"]) is int
    assert type(body["type"]) is str
    assert all(type(body[field]) is float for field in sim.MONEY_FIELDS)


def test_the_wilson_interval() -> None:
    low, high = sim.wilson(5, 10)
    assert math.isclose(low, 0.2366, abs_tol=1e-4)
    assert math.isclose(high, 0.7634, abs_tol=1e-4)
    assert sim.wilson(0, 10)[0] == 0.0
    assert sim.wilson(10, 10)[1] == 1.0
    assert sim.wilson(0, 0) is None


@pytest.fixture
def client(tmp_path: Path) -> Iterator[TestClient]:
    baseline = ReferenceBaseline(
        cutoffs={"amount": 1_000_000.0, "oldbalanceOrg": 10_000_000.0, "oldbalanceDest": 1e9},
        quantile=0.999,
        rows=1000,
        flagged_rows=4,
        first_step=1,
        last_step=settings.REFERENCE_LAST_STEP,
    )
    path = tmp_path / "baseline.json"
    baseline.save(path)
    with TestClient(create_app(baseline_path=path)) as started:
        yield started


def test_a_run_end_to_end_agrees_with_the_api(client: TestClient) -> None:
    """20 rows, the second half with amount x10: only the shifted frauds cross the cut.

    181,000 x 10 = 1,810,000 > 1,000,000; 9,839.64 x 10 stays under it. So the shifted segment
    has 5 rows out of reference (its 5 frauds) and the unshifted segment none.
    """
    rows = sim.select_rows(synthetic_production(20), 20, sim.parse_shift("amount=10", 0.5))
    before = client.get("/monitor").json()
    log = sim.send(client, rows, rps=10_000.0, feedback=True)
    after = client.get("/monitor").json()
    summary: dict[str, Any] = sim.summarize(
        log,
        expected_rate=before["expected_drift_percentage"] / 100,
        monitor_before=before,
        monitor_after=after,
        run={},
    )
    assert summary["http"] == {"predict": {"200": 20}, "feedback": {"200": 20}}
    segments = summary["segments"]
    assert segments["unshifted"]["out_of_reference"]["count"] == 0
    assert segments["shifted"]["out_of_reference"]["count"] == 5
    assert segments["shifted"]["out_of_reference"]["by_field"]["amount"] == 5
    assert summary["feedback"]["disagreements_with_local"] == 0
    assert summary["monitor_delta"] == {
        "predictions": 20,
        "drift_alerts": 5,
        "fraud_alerts": int(log["is_fraud"].sum()),
        "feedback_received": 20,
    }
    total = summary["total"]["quality"]
    outcomes = summary["feedback"]["outcomes_from_api"]
    assert {key: outcomes.get(key, 0) for key in ("tp", "fp", "fn", "tn")} == {
        key: total[key] for key in ("tp", "fp", "fn", "tn")
    }
    # The unshifted frauds are the known TRANSFER that empties the account: all caught.
    assert segments["unshifted"]["quality"]["recall"] == 1.0
    assert set(log.columns) >= {
        "step",
        "type",
        "amount",
        "oldbalanceOrg",
        "oldbalanceDest",
        "shifted",
        "fraud_probability",
        "is_fraud",
        "out_of_reference_fields",
        "request_id",
        "label",
        "predict_seconds",
    }
