"""Evidently report of the requests a simulation sent to the API, against a reference sample.

Run from the repository root, with a log of ``scripts/simulate_traffic.py``::

    uv run python scripts/run_online_drift_report.py --log reports/simulation/sim_<UTC>.parquet
    uv run python scripts/run_online_drift_report.py --log <log with --shift> --shifted-only

**Reference:** ``REFERENCE_SAMPLE_ROWS`` rows of the reference period (``step <= 400``), drawn
with ``settings.RANDOM_STATE``. Their score is computed here with the artifact the API serves
(``serving.artifact.load_artifact``: the same file, its sha256 checked). Those rows were in the
artifact's training set, so their score is in-sample: context, never a baseline.

**Current:** the rows of the log the API answered (HTTP 200), with the fields as they were sent
and the score the API returned. Nothing is scored again. ``--shifted-only`` keeps only the rows
the simulator shifted: the positive control, where ``amount`` has to come out with drift, or the
script exits with 1.

**Columns, declared by type** (``monitoring.report``): ``amount``, ``oldbalanceOrg``,
``oldbalanceDest`` and ``score`` numerical; ``type`` and ``hour`` (``step % 24``) categorical.
Evidently picks the test of each column; the script prints which one it picked, its threshold,
its score and its verdict.

**For reading the numbers**, printed and not part of the HTML:

- The same report on the legitimate rows of both sides alone, by the labels of the log and of
  the reference. A column that drifts on all rows and not on the legitimate ones moved because
  the mix of classes moved, not because the legitimate traffic changed. Beside it, each side's
  fraud share and share of scores at or above the API's threshold.
- The whole run by tenths, in the order it was sent: steps, rows, frauds, alerts and rows out of
  reference. At a constant pace a tenth of the run is a tenth of its time, so this is what the
  Grafana panels saw, in the same order.

The production rows of the log are only read: nothing is fitted, and the reference sample comes
from the reference period alone.
"""

import argparse
import sys
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Final

import numpy as np
import pandas as pd

from fraud_detection.config import settings
from fraud_detection.data.loader import read_reference
from fraud_detection.data.schema import TARGET_COLUMN
from fraud_detection.monitoring.performance import OPERATING_THRESHOLD
from fraud_detection.monitoring.report import (
    build_online_report,
    column_drift,
    online_frame,
    save_report,
)
from fraud_detection.serving.artifact import load_artifact

REFERENCE_SAMPLE_ROWS: Final[int] = 100_000
"""Rows drawn from the reference period. Measured on log A in turn 8C, ad hoc and not versioned
(ADR 0018, turn 8C note): with 3,000, 30,000 and 100,000 rows and five seeds each, Evidently's
verdict on every column is the same; the score's distance is what moves with the size, from 0.20
to 0.46 with 3,000 rows and from 0.27 to 0.32 with 100,000, because the reference holds 0.077%
fraud and a small sample holds one or two."""

OUTPUT_PATH: Final[Path] = settings.REPORTS_DIR / "deliverables" / "online_drift_report.html"
SHIFT_OUTPUT_PATH: Final[Path] = (
    settings.REPORTS_DIR / "deliverables" / "online_drift_report_shift.html"
)

POSITIVE_CONTROL_COLUMN: Final[str] = "amount"
"""The column the simulator shifts, the only one it can shift (``simulate_traffic.py``)."""

ANSWERED: Final[int] = 200
TENTHS: Final[int] = 10

LOG_COLUMNS: Final[tuple[str, ...]] = (
    "step",
    "type",
    "amount",
    "oldbalanceOrg",
    "oldbalanceDest",
    "label",
    "shifted",
    "predict_status",
    "fraud_probability",
    "is_fraud",
    "out_of_reference",
)
"""The columns of a simulation log this script reads."""


def answered_rows(log: pd.DataFrame, shifted_only: bool) -> pd.DataFrame:
    """The rows of a simulation log the API answered, in the order they were sent.

    Args:
        log: A log of ``simulate_traffic.py``.
        shifted_only: Keep only the rows the simulator shifted.

    Returns:
        The rows, on a fresh index.

    Raises:
        ValueError: If the log lacks a column this script reads, or no row is left.
    """
    missing = [name for name in LOG_COLUMNS if name not in log.columns]
    if missing:
        raise ValueError(f"Not a simulation log: no columns {missing}")
    rows = log[log["predict_status"] == ANSWERED]
    if shifted_only:
        rows = rows[rows["shifted"].astype(bool)]
    if rows.empty:
        which = "shifted rows answered" if shifted_only else "rows answered"
        raise ValueError(f"The log has no {which}")
    return rows.reset_index(drop=True)


def run_by_tenths(rows: pd.DataFrame, parts: int = TENTHS) -> pd.DataFrame:
    """The run cut into consecutive parts of (nearly) equal size, in the order it was sent.

    Args:
        rows: Answered rows of a log, in order.
        parts: How many parts.

    Returns:
        One row per part: first and last position and step, rows, shifted rows, frauds, alerts
        and rows out of reference, with the fraud share (prevalence) and the alert rate.
    """
    table = []
    for number, positions in enumerate(np.array_split(np.arange(len(rows)), parts), start=1):
        part = rows.iloc[positions]
        frauds = int(part["label"].astype(bool).sum())
        alerts = int(part["is_fraud"].astype(bool).sum())
        table.append(
            {
                "part": number,
                "first_row": int(positions[0]),
                "last_row": int(positions[-1]),
                "first_step": int(part["step"].min()),
                "last_step": int(part["step"].max()),
                "rows": len(part),
                "shifted": int(part["shifted"].astype(bool).sum()),
                "frauds": frauds,
                "alerts": alerts,
                "out_of_reference": int(part["out_of_reference"].astype(bool).sum()),
                "prevalence": frauds / len(part),
                "alert_rate": alerts / len(part),
            }
        )
    return pd.DataFrame(table).set_index("part")


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Read the command line."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--log", type=Path, required=True, help="a simulation log (.parquet)")
    parser.add_argument(
        "--shifted-only",
        action="store_true",
        help="keep only the shifted rows: the positive control",
    )
    parser.add_argument(
        "--output",
        type=Path,
        help=f"the HTML (default {OUTPUT_PATH.name}, or {SHIFT_OUTPUT_PATH.name} with "
        "--shifted-only, in reports/deliverables/)",
    )
    return parser.parse_args(argv)


def _relative(path: Path) -> str:
    resolved = path.resolve()
    if resolved.is_relative_to(settings.ROOT_DIR):
        return resolved.relative_to(settings.ROOT_DIR).as_posix()
    return str(path)


def main(argv: Sequence[str] | None = None) -> int:
    """Build the report; 1 if the positive control finds no drift where it must."""
    # The project's standard defense (ERR-012): redirected, stdout on Windows is cp1252.
    sys.stdout.reconfigure(encoding="utf-8")
    pd.set_option("display.width", 200)
    args = parse_args(argv)
    output = args.output or (SHIFT_OUTPUT_PATH if args.shifted_only else OUTPUT_PATH)

    log = pd.read_parquet(args.log)
    try:
        current_rows = answered_rows(log, args.shifted_only)
        whole_run = answered_rows(log, shifted_only=False)
    except ValueError as error:
        print(f"error: {error}", file=sys.stderr)
        return 2
    print(f"log {_relative(args.log)}: {len(log)} rows, {len(whole_run)} answered")
    print(
        f"current: {len(current_rows)} rows ({'shifted only' if args.shifted_only else 'all'}), "
        f"steps {current_rows['step'].min()}-{current_rows['step'].max()}, "
        f"{int(current_rows['shifted'].sum())} shifted"
    )

    artifact = load_artifact()
    print(f"artifact {artifact.name} v{artifact.registry_version} sha256 {artifact.sha256}")
    clock = time.perf_counter()
    reference = read_reference()
    sample = reference.sample(n=REFERENCE_SAMPLE_ROWS, random_state=settings.RANDOM_STATE)
    del reference
    reference_scores = artifact.fraud_probability(sample[list(settings.MODEL_INPUT_COLUMNS)])
    print(
        f"reference: {len(sample)} rows drawn with random_state {settings.RANDOM_STATE}, steps "
        f"{sample['step'].min()}-{sample['step'].max()}, {int(sample[TARGET_COLUMN].sum())} "
        f"fraud; scored in-sample ({time.perf_counter() - clock:.1f} s)"
    )

    reference_frame = online_frame(sample, reference_scores)
    current_frame = online_frame(current_rows, current_rows["fraud_probability"].to_numpy())
    clock = time.perf_counter()
    snapshot = build_online_report(reference_frame, current_frame)
    size = save_report(snapshot, output)
    print(f"{_relative(output)}: {size} bytes ({time.perf_counter() - clock:.1f} s)")

    verdicts = column_drift(snapshot)
    drifted = list(verdicts.index[verdicts["drift"]])
    print("\nEvidently, by column (method chosen by Evidently, not imposed):")
    print(verdicts.to_string())
    print(f"columns with drift: {drifted or 'none'} ({len(drifted)} of {len(verdicts)})")

    legitimate_reference = (sample[TARGET_COLUMN] == 0).to_numpy()
    legitimate_current = ~current_rows["label"].astype(bool).to_numpy()
    legitimate = column_drift(
        build_online_report(
            reference_frame[legitimate_reference], current_frame[legitimate_current]
        )
    )
    print(
        f"\nFor reading: the same, legitimate rows only ({int(legitimate_reference.sum())} "
        f"reference, {int(legitimate_current.sum())} current):"
    )
    print(legitimate.to_string())
    current_scores = current_frame["score"].to_numpy()
    for side, labels, scores in (
        ("reference", sample[TARGET_COLUMN].to_numpy(dtype=bool), reference_scores),
        ("current", current_rows["label"].to_numpy(dtype=bool), current_scores),
    ):
        print(
            f"{side}: fraud share {labels.mean():.5f}, score at or above the API's threshold "
            f"{(scores >= OPERATING_THRESHOLD).mean():.5f} ({len(labels)} rows)"
        )

    print(f"\nThe whole run by tenths, in the order it was sent ({len(whole_run)} rows):")
    print(run_by_tenths(whole_run).to_string(float_format=lambda value: f"{value:.4f}"))

    if args.shifted_only and not bool(verdicts.loc[POSITIVE_CONTROL_COLUMN, "drift"]):
        print(f"positive control: no drift on {POSITIVE_CONTROL_COLUMN!r}; failing.")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
