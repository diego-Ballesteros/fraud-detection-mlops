"""The Evidently reports: the HTML deliverables of the monitoring, in ``reports/deliverables/``.

Two reports. The first, of phase 4, is the production period against the reference period,
with labels. The second, of phase 8, is the online report: what the API received in a
simulation against a sample of the reference period (``build_online_report``, at the end).

The phase 4 report is one ``Report``, with current = production and reference = the reference
period:

- ``DataDriftPreset`` over the 11 model features, with PSI for every column.
- ``ClassificationPreset`` at the fixed threshold (``performance.OPERATING_THRESHOLD``), on
  the artifact's scores. Evidently flags a row when its probability is at least the threshold
  (read in evidently 0.7.23), the project's convention; it receives the probabilities and the
  threshold, never flags computed here, so a test can check that the two agree. The reference
  side of this part is in-sample, because the artifact was fitted on those rows: context,
  never a baseline.

**Column types are declared, not inferred.** The money features are numerical and the other
eight categorical. Evidently bins a numerical column with more than 20 distinct values with
equal-width bins over reference and current together; ``hour_sin`` and ``hour_cos`` hold 21
and 22 distinct float values (symmetric hours differ in the last bits), so left to inference
they would take that path. Declared categorical, Evidently compares their value shares
exactly, as ``drift`` does, and the two instruments must agree on those eight features. On the
three money features the bins differ by design (``drift`` takes them from the reference
only), and so do the values.

**The online report lets Evidently choose each test.** Its six columns are declared by type,
as above: ``amount``, ``oldbalanceOrg``, ``oldbalanceDest`` and the score numerical; ``type``
and the hour of the day categorical, the hour because the question is how the volume spreads
over the 24 hours, and an ordinal hour would put 23 and 0 at the ends of a scale. No method is
imposed: in 0.7.23 Evidently picks it by the size of the reference (above 1,000 rows, the
normed Wasserstein distance for a numerical column with more than 5 values and the
Jensen-Shannon distance for a categorical one; at most 1,000, KS and chi-squared), read in its
``_get_default_stattest``. ``column_drift`` reads back the method it chose and its verdict.

**Telemetry.** Evidently ships a telemetry client. In 0.7.23 only its UI, service and
collector import it, not report generation (read in the code, not measured). ``DO_NOT_TRACK``,
the switch that client reads, is set before Evidently is imported anyway.
"""

import os

os.environ.setdefault("DO_NOT_TRACK", "1")

from collections.abc import Sequence
from pathlib import Path
from typing import Any, Final

import numpy as np
import pandas as pd
from evidently import BinaryClassification, DataDefinition, Dataset, Report
from evidently.core.report import Snapshot
from evidently.presets import ClassificationPreset, DataDriftPreset

from fraud_detection.data.schema import TARGET_COLUMN
from fraud_detection.features.builder import HOURS_PER_DAY
from fraud_detection.monitoring.drift import PSI_MODERATE
from fraud_detection.monitoring.performance import OPERATING_THRESHOLD

SCORE_COLUMN: Final[str] = "score"
"""The artifact's probability of fraud, the column Evidently thresholds."""

HOUR_COLUMN: Final[str] = "hour"
"""The hour of the day of a request, ``step % 24``, in the online report."""

ONLINE_NUMERICAL: Final[tuple[str, ...]] = (
    "amount",
    "oldbalanceOrg",
    "oldbalanceDest",
    SCORE_COLUMN,
)
"""The online report's numerical columns: the three money fields and the score."""

ONLINE_CATEGORICAL: Final[tuple[str, ...]] = ("type", HOUR_COLUMN)
"""The online report's categorical columns: the transaction type and the hour of the day."""

ONLINE_COLUMNS: Final[tuple[str, ...]] = (
    "type",
    "amount",
    "oldbalanceOrg",
    "oldbalanceDest",
    HOUR_COLUMN,
    SCORE_COLUMN,
)
"""The online report's columns, in the order the report shows them."""

DRIFT_FAILED: Final[str] = "FAIL"
"""Status of Evidently's drift test on a column whose drift it detected."""

DRIFT_PASSED: Final[str] = "SUCCESS"
"""Status of Evidently's drift test on a column whose drift it did not detect."""

_METRIC_TYPE_PREFIX: Final[str] = "evidently:metric_v2:"


def report_frame(features: pd.DataFrame, labels: np.ndarray, scores: np.ndarray) -> pd.DataFrame:
    """The model features with the label and the score, as Evidently reads them.

    Args:
        features: The model features of some rows.
        labels: Their 0/1 labels.
        scores: The artifact's score of each row.

    Returns:
        A new frame: the features, then the label and the score.
    """
    frame = features.copy()
    frame[TARGET_COLUMN] = np.asarray(labels, dtype=np.int64)
    frame[SCORE_COLUMN] = np.asarray(scores, dtype=float)
    return frame


def build_report(
    reference: pd.DataFrame,
    production: pd.DataFrame,
    features: Sequence[str],
    discrete: Sequence[str],
    threshold: float = OPERATING_THRESHOLD,
) -> Snapshot:
    """Run the report: drift of every feature by PSI, and classification at the threshold.

    Args:
        reference: ``report_frame`` of the reference period.
        production: ``report_frame`` of the production period.
        features: The feature columns whose drift is measured.
        discrete: Which of them are categorical; the others are numerical.
        threshold: Where Evidently cuts the score.

    Returns:
        The computed snapshot.
    """
    definition = DataDefinition(
        numerical_columns=[name for name in features if name not in discrete] + [SCORE_COLUMN],
        categorical_columns=[name for name in features if name in discrete] + [TARGET_COLUMN],
        classification=[
            BinaryClassification(target=TARGET_COLUMN, prediction_probas=SCORE_COLUMN, pos_label=1)
        ],
    )
    report = Report(
        [
            DataDriftPreset(columns=list(features), method="psi", threshold=PSI_MODERATE),
            ClassificationPreset(probas_threshold=threshold),
        ]
    )
    return report.run(
        Dataset.from_pandas(production, data_definition=definition),
        Dataset.from_pandas(reference, data_definition=definition),
    )


def _metrics(snapshot: Snapshot, kind: str) -> list[dict[str, Any]]:
    wanted = _METRIC_TYPE_PREFIX + kind
    return [item for item in snapshot.dict()["metrics"] if item["config"]["type"] == wanted]


def drift_values(snapshot: Snapshot) -> pd.Series:
    """Evidently's PSI of each feature, current against reference.

    Args:
        snapshot: From ``build_report``.

    Returns:
        PSI by feature name.
    """
    items = _metrics(snapshot, "ValueDrift")
    values = {item["config"]["column"]: float(item["value"]) for item in items}
    return pd.Series(values, name="evidently_psi", dtype=float)


def classification_values(snapshot: Snapshot) -> dict[str, float]:
    """Evidently's precision and recall of the positive class on the current data.

    Args:
        snapshot: From ``build_report``.

    Returns:
        ``precision`` and ``recall``.

    Raises:
        ValueError: If the snapshot does not hold exactly one of each.
    """
    found = {}
    for name in ("Precision", "Recall"):
        items = _metrics(snapshot, name)
        if len(items) != 1:
            raise ValueError(f"Expected one {name} metric, found {len(items)}")
        found[name.lower()] = float(items[0]["value"])
    return found


def save_report(snapshot: Snapshot, path: Path) -> int:
    """Write the report as one HTML file.

    Args:
        snapshot: From ``build_report``.
        path: Destination; its folder is created if needed.

    Returns:
        The file size in bytes.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    snapshot.save_html(str(path))
    return path.stat().st_size


# --- The online report ------------------------------------------------------------------


def online_frame(rows: pd.DataFrame, scores: np.ndarray) -> pd.DataFrame:
    """The columns of the online report, from raw request fields and their scores.

    Args:
        rows: Rows with ``step``, ``type`` and the three money fields, as the API received
            them.
        scores: The artifact's score of each row.

    Returns:
        A new frame with ``ONLINE_COLUMNS``, on a fresh index: the hour is ``step % 24``.

    Raises:
        ValueError: If ``rows`` and ``scores`` differ in length.
    """
    values = np.asarray(scores, dtype=float)
    if len(values) != len(rows):
        raise ValueError(f"{len(rows)} rows and {len(values)} scores differ in length")
    return pd.DataFrame(
        {
            "type": rows["type"].astype(str).to_numpy(),
            "amount": rows["amount"].astype(float).to_numpy(),
            "oldbalanceOrg": rows["oldbalanceOrg"].astype(float).to_numpy(),
            "oldbalanceDest": rows["oldbalanceDest"].astype(float).to_numpy(),
            HOUR_COLUMN: rows["step"].astype(np.int64).to_numpy() % HOURS_PER_DAY,
            SCORE_COLUMN: values,
        },
        columns=list(ONLINE_COLUMNS),
    )


def build_online_report(reference: pd.DataFrame, current: pd.DataFrame) -> Snapshot:
    """Run the online report: drift of every column, each with the test Evidently picks.

    Evidently's tests are included, because its verdict on each column (drift detected or
    not) is the status of the test that goes with that column's drift metric.

    Args:
        reference: ``online_frame`` of a sample of the reference period.
        current: ``online_frame`` of the requests.

    Returns:
        The computed snapshot.
    """
    definition = DataDefinition(
        numerical_columns=list(ONLINE_NUMERICAL),
        categorical_columns=list(ONLINE_CATEGORICAL),
    )
    report = Report([DataDriftPreset(columns=list(ONLINE_COLUMNS))], include_tests=True)
    return report.run(
        Dataset.from_pandas(current, data_definition=definition),
        Dataset.from_pandas(reference, data_definition=definition),
    )


def column_drift(snapshot: Snapshot) -> pd.DataFrame:
    """What Evidently decided on each column: the method it used, its threshold, score and verdict.

    Args:
        snapshot: From ``build_online_report``, or any report run with its tests.

    Returns:
        One row per column, indexed by column name: ``method``, ``threshold``, ``score`` and
        ``drift``, True when Evidently's drift test on that column failed.

    Raises:
        ValueError: If a column's drift metric does not have exactly one test, or its test
            ended in a status other than passed or failed, so there is no verdict.
    """
    content = snapshot.dict()
    statuses: dict[str, list[str]] = {}
    for test in content["tests"]:
        # TestStatus is a str Enum: equal to its value, while str() gives its qualified name.
        status = test["status"]
        statuses.setdefault(test["metric_config"]["metric_id"], []).append(
            str(getattr(status, "value", status))
        )
    rows = []
    for item in _metrics(snapshot, "ValueDrift"):
        column = item["config"]["column"]
        found = statuses.get(item["id"], [])
        if len(found) != 1:
            raise ValueError(f"Expected one drift test for {column!r}, found {len(found)}")
        if found[0] not in (DRIFT_PASSED, DRIFT_FAILED):
            raise ValueError(f"The drift test for {column!r} ended in {found[0]}: no verdict")
        rows.append(
            {
                "column": column,
                "method": item["config"]["method"],
                "threshold": float(item["config"]["threshold"]),
                "score": float(item["value"]),
                "drift": found[0] == DRIFT_FAILED,
            }
        )
    return pd.DataFrame(rows).set_index("column")
