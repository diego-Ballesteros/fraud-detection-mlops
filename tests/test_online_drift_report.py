"""Tests of ``scripts/run_online_drift_report.py``: which rows of a log it reads, and the tenths.

No test reads a real simulation log or the reference parquet; the logs here are synthetic, with
the columns ``simulate_traffic.py`` writes, and the expected counts are computed by hand.
"""

import importlib.util
from types import ModuleType

import pandas as pd
import pytest

from fraud_detection.config import settings

SCRIPT = settings.ROOT_DIR / "scripts" / "run_online_drift_report.py"


def load_script() -> ModuleType:
    spec = importlib.util.spec_from_file_location("run_online_drift_report", SCRIPT)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


online = load_script()


def _log(size: int) -> pd.DataFrame:
    """A log of ``size`` rows: the second half shifted, frauds at rows 2, 3 and 9."""
    return pd.DataFrame(
        {
            "step": [401 + i // 2 for i in range(size)],
            "type": ["TRANSFER"] * size,
            "amount": [100.0] * size,
            "oldbalanceOrg": [100.0] * size,
            "oldbalanceDest": [0.0] * size,
            "label": [i in (2, 3, 9) for i in range(size)],
            "shifted": [i >= size // 2 for i in range(size)],
            "predict_status": pd.array([200] * size, dtype="Int64"),
            "fraud_probability": [0.9 if i in (2, 3) else 0.01 for i in range(size)],
            "is_fraud": pd.array([i in (2, 3) for i in range(size)], dtype="boolean"),
            "out_of_reference": [i == 8 for i in range(size)],
        }
    )


def test_only_answered_rows_and_with_the_flag_only_shifted_ones() -> None:
    log = _log(10)
    log.loc[1, "predict_status"] = pd.NA
    log.loc[6, "predict_status"] = 500
    everything = online.answered_rows(log, shifted_only=False)
    assert len(everything) == 8
    shifted = online.answered_rows(log, shifted_only=True)
    assert len(shifted) == 4  # rows 5, 7, 8 and 9: row 6 got a 500
    assert shifted.index.tolist() == [0, 1, 2, 3]


def test_a_log_without_its_columns_or_without_rows_is_refused() -> None:
    with pytest.raises(ValueError, match="Not a simulation log"):
        online.answered_rows(_log(4).drop(columns=["fraud_probability"]), shifted_only=False)
    with pytest.raises(ValueError, match="no shifted rows"):
        online.answered_rows(_log(4).assign(shifted=False), shifted_only=True)


def test_the_run_by_parts_counts_by_hand() -> None:
    table = online.run_by_tenths(_log(10), parts=2)
    # Part 1: rows 0-4, steps 401-403, frauds 2 and 3 (both alerted), nothing shifted.
    # Part 2: rows 5-9, steps 403-405, fraud 9 (missed), one row out of reference, all shifted.
    assert table["first_row"].tolist() == [0, 5]
    assert table["last_row"].tolist() == [4, 9]
    assert table["first_step"].tolist() == [401, 403]
    assert table["last_step"].tolist() == [403, 405]
    assert table["rows"].tolist() == [5, 5]
    assert table["shifted"].tolist() == [0, 5]
    assert table["frauds"].tolist() == [2, 1]
    assert table["alerts"].tolist() == [2, 0]
    assert table["out_of_reference"].tolist() == [0, 1]
    assert table["prevalence"].tolist() == [0.4, 0.2]
    assert table["alert_rate"].tolist() == [0.4, 0.0]


def test_the_reference_sample_and_the_outputs_are_declared() -> None:
    assert online.REFERENCE_SAMPLE_ROWS > 1_000  # Evidently's tests for large data
    assert online.OUTPUT_PATH.name == "online_drift_report.html"
    assert online.SHIFT_OUTPUT_PATH.name == "online_drift_report_shift.html"
    assert online.OUTPUT_PATH.parent == online.SHIFT_OUTPUT_PATH.parent
    assert online.OUTPUT_PATH.parent == settings.REPORTS_DIR / "deliverables"
