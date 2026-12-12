"""Batch deployment: score a period in batches with the API's artifact and threshold.

Run from the repository root::

    uv run python scripts/batch_predict.py

**What it scores.** Every row of ``--input``, by default the production period
(``data/processed/production.parquet``, steps 401 to 743), read with the project's loader and its
declared dtypes, in batches of ``--batch-size`` rows. Only the five fields of the API's contract
reach the artifact. The artifact is the one the API serves, loaded the same way
(``serving.artifact.load_artifact``: the same file, its sha256 checked against ADR 0010, the same
``fraud_probability``), and a row is flagged when its score is at least the API's threshold
(``performance.OPERATING_THRESHOLD``). Nothing is fitted.

**What it writes.**

- ``--output`` (by default ``reports/batch/production_predictions.csv``, not versioned): one line
  per row, with ``source_row`` (the row's position in the input file, the identifier the
  simulator's log also uses), the five fields, ``score`` and ``is_fraud``.
- ``--summary`` (by default ``reports/deliverables/batch_summary.json``, versioned): rows, batches,
  seconds, alerts, and, with the labels of the file, recall and precision at the threshold, with
  ``SignatureRule`` on the same rows beside them as the baseline.

The labels never reach the artifact: they are read after scoring, only to evaluate. On the
production period these are the rows, artifact and threshold of EVAL-011, so its recall and
precision have to come out exactly.
"""

import argparse
import json
import sys
import time
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any, Final

import numpy as np
import pandas as pd

from fraud_detection.config import settings
from fraud_detection.data.loader import PRODUCTION_PATH, STEP_COLUMN, read_production
from fraud_detection.data.schema import TARGET_COLUMN
from fraud_detection.models.baseline import SignatureRule
from fraud_detection.monitoring.performance import OPERATING_THRESHOLD, Confusion, confusion
from fraud_detection.serving.artifact import load_artifact

OUTPUT_PATH: Final[Path] = settings.REPORTS_DIR / "batch" / "production_predictions.csv"
SUMMARY_PATH: Final[Path] = settings.REPORTS_DIR / "deliverables" / "batch_summary.json"
DEFAULT_BATCH_ROWS: Final[int] = 50_000
"""Rows per batch: what the artifact scores at once, which bounds its working memory."""

ROW_ID_COLUMN: Final[str] = "source_row"
SCORE_COLUMN: Final[str] = "score"
DECISION_COLUMN: Final[str] = "is_fraud"


def score_in_batches(
    score: Callable[[pd.DataFrame], np.ndarray], rows: pd.DataFrame, batch_rows: int
) -> tuple[np.ndarray, int]:
    """Score rows in consecutive batches, in order.

    Args:
        score: What scores a batch of raw rows, such as ``LoadedArtifact.fraud_probability``.
        rows: The raw rows, with exactly the columns ``score`` reads.
        batch_rows: Rows per batch.

    Returns:
        One score per row, in the order of ``rows``, and the number of batches.

    Raises:
        ValueError: If ``batch_rows`` is not positive, or a batch comes back with another
            number of scores than rows.
    """
    if batch_rows < 1:
        raise ValueError(f"--batch-size must be positive, got {batch_rows}")
    parts = []
    for start in range(0, len(rows), batch_rows):
        batch = rows.iloc[start : start + batch_rows]
        scores = np.asarray(score(batch), dtype=float)
        if scores.shape != (len(batch),):
            raise ValueError(f"A batch of {len(batch)} rows got {scores.shape} scores")
        parts.append(scores)
    scored = np.concatenate(parts) if parts else np.empty(0, dtype=float)
    return scored, len(parts)


def prediction_table(
    rows: pd.DataFrame, scores: np.ndarray, threshold: float = OPERATING_THRESHOLD
) -> pd.DataFrame:
    """One line per row: its position in the input, the five fields, the score and the decision.

    Args:
        rows: The input rows, on the input file's index (0 to n - 1).
        scores: One score per row.
        threshold: A row is flagged when its score is at least this.

    Returns:
        The table the CSV holds.
    """
    table = rows[list(settings.MODEL_INPUT_COLUMNS)].copy()
    table.insert(0, ROW_ID_COLUMN, rows.index.to_numpy())
    table[SCORE_COLUMN] = np.asarray(scores, dtype=float)
    table[DECISION_COLUMN] = table[SCORE_COLUMN] >= threshold
    return table.reset_index(drop=True)


def _rates(counts: Confusion) -> dict[str, Any]:
    return {
        "flagged": counts.flagged,
        "true_positives": counts.true_positives,
        "false_positives": counts.false_positives,
        "false_negatives": counts.false_negatives,
        "recall": counts.recall,
        "precision": counts.precision,
    }


def summarize(
    table: pd.DataFrame,
    labels: np.ndarray,
    rule_flags: np.ndarray,
    *,
    batches: int,
    batch_rows: int,
    seconds: dict[str, float],
    source: dict[str, Any],
) -> dict[str, Any]:
    """The small summary of one batch run.

    Args:
        table: From ``prediction_table``.
        labels: The 0/1 label of each row, in the same order.
        rule_flags: ``SignatureRule``'s flags on the same rows.
        batches: Number of batches scored.
        batch_rows: Rows per batch.
        seconds: Wall times by stage.
        source: What was scored: file, steps, artifact, threshold.

    Returns:
        Rows, batches, seconds, alerts, and the model's recall and precision with the rule's
        beside them.
    """
    flags = table[DECISION_COLUMN].to_numpy(dtype=bool)
    model = confusion(labels, flags)
    return {
        "source": source,
        "rows": len(table),
        "batches": batches,
        "batch_rows": batch_rows,
        "seconds": {name: round(value, 3) for name, value in seconds.items()},
        "alerts": {
            "count": model.flagged,
            "rate": model.flagged / len(table) if len(table) else None,
        },
        "labels": {"positives": model.positives, "prevalence": float(np.mean(labels))},
        "model": _rates(model),
        "baseline_signature_rule": _rates(confusion(labels, rule_flags)),
    }


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Read the command line."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--input", type=Path, default=PRODUCTION_PATH, help="parquet to score")
    parser.add_argument("--output", type=Path, default=OUTPUT_PATH, help="CSV of predictions")
    parser.add_argument("--summary", type=Path, default=SUMMARY_PATH, help="JSON summary")
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_ROWS, help="rows per batch")
    return parser.parse_args(argv)


def _relative(path: Path) -> str:
    resolved = path.resolve()
    if resolved.is_relative_to(settings.ROOT_DIR):
        return resolved.relative_to(settings.ROOT_DIR).as_posix()
    return str(path)


def main(argv: Sequence[str] | None = None) -> int:
    """Score, write the CSV and the summary."""
    args = parse_args(argv)
    if args.batch_size < 1:
        print(f"error: --batch-size must be positive, got {args.batch_size}", file=sys.stderr)
        return 2
    started = time.perf_counter()
    artifact = load_artifact()
    rows = read_production(args.input)
    read_seconds = time.perf_counter() - started

    clock = time.perf_counter()
    scores, batches = score_in_batches(
        artifact.fraud_probability, rows[list(settings.MODEL_INPUT_COLUMNS)], args.batch_size
    )
    score_seconds = time.perf_counter() - clock

    clock = time.perf_counter()
    table = prediction_table(rows, scores)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(args.output, index=False)
    write_seconds = time.perf_counter() - clock

    labels = rows[TARGET_COLUMN].to_numpy(dtype=np.int64)
    rule_flags = SignatureRule().predict(rows)
    summary = summarize(
        table,
        labels,
        rule_flags,
        batches=batches,
        batch_rows=args.batch_size,
        seconds={
            "load": read_seconds,
            "score": score_seconds,
            "write_csv": write_seconds,
            "total": time.perf_counter() - started,
        },
        source={
            "input": _relative(args.input),
            "steps": [int(rows[STEP_COLUMN].min()), int(rows[STEP_COLUMN].max())],
            "artifact": {
                "name": artifact.name,
                "registry_version": artifact.registry_version,
                "sha256": artifact.sha256,
            },
            "threshold": OPERATING_THRESHOLD,
            "output": _relative(args.output),
        },
    )
    text = json.dumps(summary, indent=2)
    args.summary.parent.mkdir(parents=True, exist_ok=True)
    args.summary.write_text(text + "\n", encoding="utf-8")
    print(text)
    print(f"{_relative(args.output)}: {args.output.stat().st_size} bytes")
    return 0


if __name__ == "__main__":
    sys.exit(main())
