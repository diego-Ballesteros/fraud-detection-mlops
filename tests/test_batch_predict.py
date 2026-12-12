"""Tests of ``scripts/batch_predict.py``: batches, the table it writes and its summary.

No test reads the production parquet (CI has no data). The counts of the summary are computed
by hand; batching is checked against a single call, with a recording scorer and with the real
artifact when this checkout has it.
"""

import importlib.util
from types import ModuleType

import numpy as np
import pandas as pd
import pytest

from fraud_detection.config import settings
from fraud_detection.monitoring.performance import OPERATING_THRESHOLD

SCRIPT = settings.ROOT_DIR / "scripts" / "batch_predict.py"


def load_script() -> ModuleType:
    spec = importlib.util.spec_from_file_location("batch_predict", SCRIPT)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


batch = load_script()


def _rows(size: int) -> pd.DataFrame:
    fraud = [i % 3 == 0 for i in range(size)]
    return pd.DataFrame(
        {
            "step": [401 + i for i in range(size)],
            "type": ["TRANSFER" if f else "PAYMENT" for f in fraud],
            "amount": [181_000.0 if f else 9_839.64 + i for i, f in enumerate(fraud)],
            "oldbalanceOrg": [181_000.0 if f else 170_136.0 for f in fraud],
            "oldbalanceDest": [0.0] * size,
        }
    )


def test_batches_cover_every_row_once_and_in_order() -> None:
    seen: list[int] = []

    def score(rows: pd.DataFrame) -> np.ndarray:
        seen.append(len(rows))
        return rows["amount"].to_numpy() / 1e6

    rows = _rows(7)
    scores, batches = batch.score_in_batches(score, rows, 3)
    assert (seen, batches) == ([3, 3, 1], 3)
    assert np.array_equal(scores, rows["amount"].to_numpy() / 1e6)


def test_batches_refuse_a_bad_size_and_a_short_answer() -> None:
    with pytest.raises(ValueError, match="positive"):
        batch.score_in_batches(lambda r: np.zeros(len(r)), _rows(3), 0)
    with pytest.raises(ValueError, match="got"):
        batch.score_in_batches(lambda r: np.zeros(len(r) - 1), _rows(3), 2)


def test_the_table_keeps_the_row_position_and_flags_at_the_threshold() -> None:
    rows = _rows(4)
    rows.index = pd.RangeIndex(10, 14)  # positions in a larger input file
    scores = np.array([OPERATING_THRESHOLD, np.nextafter(OPERATING_THRESHOLD, 0), 0.9, 0.0])
    table = batch.prediction_table(rows, scores)
    assert table.columns.tolist() == [
        "source_row",
        *settings.MODEL_INPUT_COLUMNS,
        "score",
        "is_fraud",
    ]
    assert table["source_row"].tolist() == [10, 11, 12, 13]
    # At least the threshold is fraud, as in the API: equal is in, the next float below is out.
    assert table["is_fraud"].tolist() == [True, False, True, False]


def test_the_summary_counts_by_hand() -> None:
    rows = _rows(6)
    # Labels 1 0 0 1 0 1; the model flags rows 0, 1 and 3; the rule flags rows 0 and 5.
    labels = np.array([1, 0, 0, 1, 0, 1])
    table = batch.prediction_table(rows, np.array([0.9, 0.8, 0.1, 0.7, 0.0, 0.2]))
    rule = np.array([1, 0, 0, 0, 0, 1], dtype=np.int8)
    summary = batch.summarize(
        table, labels, rule, batches=2, batch_rows=3, seconds={"score": 0.1234}, source={}
    )
    assert (summary["rows"], summary["batches"], summary["batch_rows"]) == (6, 2, 3)
    assert summary["alerts"] == {"count": 3, "rate": 0.5}
    assert summary["labels"] == {"positives": 3, "prevalence": 0.5}
    # Model: 2 of the 3 flags are fraud, 2 of the 3 frauds are flagged.
    assert summary["model"] == {
        "flagged": 3,
        "true_positives": 2,
        "false_positives": 1,
        "false_negatives": 1,
        "recall": 2 / 3,
        "precision": 2 / 3,
    }
    # Rule: both flags are fraud, 2 of the 3 frauds are flagged.
    assert summary["baseline_signature_rule"]["recall"] == 2 / 3
    assert summary["baseline_signature_rule"]["precision"] == 1.0
    assert summary["seconds"] == {"score": 0.123}


@pytest.mark.skipif(not settings.ARTIFACT_PATH.is_file(), reason="The artifact is not here.")
def test_batched_scores_equal_one_call_of_the_real_artifact() -> None:
    from fraud_detection.serving.artifact import load_artifact

    artifact = load_artifact()
    rows = _rows(50)
    whole = artifact.fraud_probability(rows)
    batched, batches = batch.score_in_batches(artifact.fraud_probability, rows, 7)
    assert batches == 8
    assert np.array_equal(batched, whole)
    # Control: the frauds and the payments do score differently, so equality says something.
    assert whole[0] > OPERATING_THRESHOLD > whole[1]
