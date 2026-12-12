"""Simulate traffic against a live API with production rows, and log what it answered.

Run from the repository root, with the API up (``docker compose up -d``)::

    uv run python scripts/simulate_traffic.py --feedback
    uv run python scripts/simulate_traffic.py --feedback --shift amount=10 --shift-from 0.5

**What is sent.** ``--n`` rows of the production period (``step >= 401``), sampled with
``settings.RANDOM_STATE`` and sent in step order. Each ``POST /predict`` carries only the five
fields of the contract, as native JSON types (``step`` an integer, the money fields floats).
The real label never goes to ``/predict``.

**The delayed label** (``--feedback``). After each prediction, the row's real ``isFraud`` goes
to ``POST /feedback`` with the ``request_id`` the prediction returned. Without the flag, the
labels stay local and are only used for the summary.

**The positive control** (``--shift amount=<factor> --shift-from <fraction>``). From that
fraction of the run on, ``amount`` (and only ``amount``) is multiplied by the factor. Each row of
the log says whether it was shifted. The factor of the evidence run is 10: the smallest of
3, 5 and 10 whose share of rows out of reference, measured offline with
``serving.baseline`` on the production rows, is at least 5 times the expected rate
(ADR 0016, turn 8B note).

**The pace.** ``--rps`` is predictions per second; with ``--feedback`` each one is followed
by its label, so the API receives twice as many requests. One ``httpx`` client keeps the
connection open. Against Render (``*.onrender.com``) the script refuses more than 2 per second:
the free instance is shared and the run is evidence, not a load test.

**What it writes**, to ``reports/simulation/`` (not versioned): ``sim_<UTC>.parquet``, one row
per transaction (the five fields as sent, whether shifted, score, decision, fields out of
reference, request_id, real label, HTTP codes, outcome of the label, client latency), and
``sim_<UTC>.json``, the summary it also prints: HTTP codes; alert rate; out-of-reference rate
observed against expected, in total and by segment (unshifted and shifted); recall and
precision with the local labels at the API's threshold, by segment, each with its 95% Wilson
interval and its baseline beside it; client latency p50 and p95; and the change of ``/monitor``
over the run, to compare with what the client saw.

The production period is read here only to replay it as traffic. Nothing is fitted; the
baseline and the threshold are the API's own. Exit code 0 when every request got a 2xx,
1 otherwise.
"""

import argparse
import json
import math
import sys
import time
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Final
from urllib.parse import urlparse

import httpx
import numpy as np
import pandas as pd

from fraud_detection.config import settings
from fraud_detection.data.loader import STEP_COLUMN, read_production
from fraud_detection.data.schema import TARGET_COLUMN
from fraud_detection.monitoring.performance import REFERENCE_RECALL, confusion
from fraud_detection.serving.feedback import outcome_of

DEFAULT_URL: Final[str] = "http://localhost:8000"
DEFAULT_ROWS: Final[int] = 3000
DEFAULT_RPS: Final[float] = 50.0
RENDER_HOST_SUFFIX: Final[str] = ".onrender.com"
RENDER_MAX_RPS: Final[float] = 2.0
"""The most predictions per second the script sends to a Render URL."""

SHIFTABLE_FIELDS: Final[tuple[str, ...]] = ("amount",)
"""The only field ``--shift`` may multiply."""

OUTPUT_DIR: Final[Path] = settings.REPORTS_DIR / "simulation"
REQUEST_TIMEOUT_SECONDS: Final[float] = 30.0
Z_95: Final[float] = 1.959963984540054
"""Two-sided 95% normal quantile, for the Wilson interval."""

MONEY_FIELDS: Final[tuple[str, ...]] = ("amount", "oldbalanceOrg", "oldbalanceDest")
UNSHIFTED: Final[str] = "unshifted"
SHIFTED: Final[str] = "shifted"


@dataclass(frozen=True)
class Shift:
    """A multiplicative shift of one field, from a fraction of the run on."""

    field: str
    factor: float
    from_fraction: float

    def first_position(self, rows: int) -> int:
        """Position of the first shifted row in a run of ``rows`` rows."""
        return math.ceil(self.from_fraction * rows)


def parse_shift(spec: str, from_fraction: float) -> Shift:
    """Read ``--shift field=factor`` and ``--shift-from``.

    Args:
        spec: ``amount=<factor>``; the factor is a finite number greater than 0.
        from_fraction: Where the shift starts, in [0, 1).

    Returns:
        The shift.

    Raises:
        ValueError: If the field is not shiftable, the factor is not a positive finite number,
            or the fraction is outside [0, 1).
    """
    field, sep, raw_factor = spec.partition("=")
    if not sep or field not in SHIFTABLE_FIELDS:
        raise ValueError(f"--shift must be one of {SHIFTABLE_FIELDS} as field=factor, got {spec!r}")
    try:
        factor = float(raw_factor)
    except ValueError:
        raise ValueError(f"The shift factor must be a number, got {raw_factor!r}") from None
    if not math.isfinite(factor) or factor <= 0:
        raise ValueError(f"The shift factor must be finite and > 0, got {factor}")
    if not 0 <= from_fraction < 1:
        raise ValueError(f"--shift-from must lie in [0, 1), got {from_fraction}")
    return Shift(field=field, factor=factor, from_fraction=from_fraction)


def check_rate(url: str, rps: float) -> None:
    """Refuse a pace the target should not get.

    Args:
        url: The API's base URL.
        rps: Predictions per second.

    Raises:
        ValueError: If ``rps`` is not positive, or the URL is Render's and ``rps`` exceeds
            ``RENDER_MAX_RPS``.
    """
    if not math.isfinite(rps) or rps <= 0:
        raise ValueError(f"--rps must be a positive number, got {rps}")
    host = urlparse(url).hostname or ""
    if host.endswith(RENDER_HOST_SUFFIX) and rps > RENDER_MAX_RPS:
        raise ValueError(
            f"{host} is a Render instance: at most {RENDER_MAX_RPS:g} predictions per second, "
            f"got {rps:g}"
        )


def select_rows(production: pd.DataFrame, rows: int, shift: Shift | None) -> pd.DataFrame:
    """Sample the rows to send, in step order, and apply the shift if there is one.

    Args:
        production: Production rows with the five input fields and the label.
        rows: How many to send.
        shift: The shift, or ``None``.

    Returns:
        One row per transaction, positions 0..rows-1, with the values to send, ``shifted`` and
        ``label``.

    Raises:
        ValueError: If ``rows`` is not between 1 and the number of production rows.
    """
    if not 1 <= rows <= len(production):
        raise ValueError(f"--n must lie in [1, {len(production)}], got {rows}")
    sampled = production.sample(n=rows, random_state=settings.RANDOM_STATE)
    # Step order, and the source row's index within a step, so the order is reproducible.
    sampled = sampled.rename_axis("source_row").reset_index()
    sampled = sampled.sort_values([STEP_COLUMN, "source_row"], kind="stable").reset_index(drop=True)
    selected = pd.DataFrame(
        {
            "source_row": sampled["source_row"].to_numpy(),
            "step": sampled[STEP_COLUMN].astype(int).to_numpy(),
            "type": sampled["type"].astype(str).to_numpy(),
            **{field: sampled[field].astype(float).to_numpy() for field in MONEY_FIELDS},
            "label": sampled[TARGET_COLUMN].astype(bool).to_numpy(),
        }
    )
    selected["shifted"] = False
    if shift is not None:
        shifted = np.arange(rows) >= shift.first_position(rows)
        selected.loc[shifted, shift.field] = selected.loc[shifted, shift.field] * shift.factor
        selected["shifted"] = shifted
    return selected


def payload(row: Mapping[str, Any]) -> dict[str, Any]:
    """The body of ``/predict``: the five fields of the contract, as native JSON types."""
    return {
        "step": int(row["step"]),
        "type": str(row["type"]),
        "amount": float(row["amount"]),
        "oldbalanceOrg": float(row["oldbalanceOrg"]),
        "oldbalanceDest": float(row["oldbalanceDest"]),
    }


def wilson(successes: int, trials: int) -> list[float] | None:
    """95% Wilson score interval of a proportion; ``None`` with no trials."""
    if trials == 0:
        return None
    p = successes / trials
    z2 = Z_95**2
    centre = (p + z2 / (2 * trials)) / (1 + z2 / trials)
    half = Z_95 * math.sqrt(p * (1 - p) / trials + z2 / (4 * trials**2)) / (1 + z2 / trials)
    # At 0 or at every trial the exact bound is 0 or 1; the formula leaves rounding noise there.
    low = 0.0 if successes == 0 else max(0.0, centre - half)
    high = 1.0 if successes == trials else min(1.0, centre + half)
    return [low, high]


def _share(part: int, whole: int) -> float | None:
    return part / whole if whole else None


def _quantiles_ms(seconds: pd.Series) -> dict[str, float | None]:
    values = seconds.dropna().to_numpy(dtype=float)
    if not len(values):
        return {"p50": None, "p95": None}
    p50, p95 = np.quantile(values, [0.5, 0.95])
    return {"p50": round(1000 * float(p50), 3), "p95": round(1000 * float(p95), 3)}


def segment_summary(log: pd.DataFrame, expected_rate: float) -> dict[str, Any]:
    """Drift, alerts and quality of one segment of the run, over its answered predictions.

    Args:
        log: Rows of the log with ``predict_status`` 200.
        expected_rate: The API's expected out-of-reference rate, as a ratio.

    Returns:
        Counts, rates with their 95% intervals, and the baseline of each beside it.
    """
    rows = len(log)
    out = int(log["out_of_reference"].sum())
    alerts = int(log["is_fraud"].sum())
    counts = confusion(log["label"].to_numpy(dtype=bool), log["is_fraud"].to_numpy(dtype=bool))
    observed = _share(out, rows)
    return {
        "rows": rows,
        "out_of_reference": {
            "count": out,
            "observed_rate": observed,
            "observed_ci95": wilson(out, rows),
            "expected_rate": expected_rate,
            "observed_over_expected": observed / expected_rate if observed is not None else None,
            "by_field": {
                field: int(log["out_of_reference_fields"].map(lambda f, x=field: x in f).sum())
                for field in MONEY_FIELDS
            },
        },
        "alerts": {"count": alerts, "rate": _share(alerts, rows), "ci95": wilson(alerts, rows)},
        "quality": {
            "labelled_frauds": counts.positives,
            "prevalence": _share(counts.positives, rows),
            "tp": counts.true_positives,
            "fp": counts.false_positives,
            "fn": counts.false_negatives,
            "tn": counts.true_negatives,
            "recall": _share(counts.true_positives, counts.positives),
            "recall_ci95": wilson(counts.true_positives, counts.positives),
            "recall_reference": float(REFERENCE_RECALL),
            "precision": _share(counts.true_positives, counts.flagged),
            "precision_ci95": wilson(counts.true_positives, counts.flagged),
            "precision_baseline_prevalence": _share(counts.positives, rows),
        },
    }


def summarize(
    log: pd.DataFrame,
    *,
    expected_rate: float,
    monitor_before: dict[str, Any],
    monitor_after: dict[str, Any],
    run: dict[str, Any],
) -> dict[str, Any]:
    """The JSON summary of a run.

    Args:
        log: Every row sent, answered or not.
        expected_rate: The API's expected out-of-reference rate, as a ratio.
        monitor_before: ``/monitor`` before the first request.
        monitor_after: ``/monitor`` after the last one.
        run: What was run: URL, sizes, pace, shift, files.

    Returns:
        The summary.
    """
    answered = log[log["predict_status"] == 200]
    segments = {
        name: segment_summary(answered[answered["shifted"] == (name == SHIFTED)], expected_rate)
        for name in (UNSHIFTED, SHIFTED)
        if (answered["shifted"] == (name == SHIFTED)).any()
    }
    labelled = log[log["feedback_status"].notna()]
    local_outcomes = [
        outcome_of(bool(p), bool(y))
        for p, y in zip(labelled["is_fraud"], labelled["label"], strict=True)
    ]
    api_outcomes = labelled["outcome"].tolist()
    deltas = {
        key: monitor_after[key] - monitor_before[key]
        for key in ("predictions", "drift_alerts", "fraud_alerts", "feedback_received")
    }
    return {
        "run": run,
        "http": {
            "predict": _codes(log["predict_status"]),
            "feedback": _codes(labelled["feedback_status"]) if len(labelled) else {},
        },
        "total": segment_summary(answered, expected_rate),
        "segments": segments,
        "feedback": {
            "sent": len(labelled),
            "outcomes_from_api": dict(Counter(o for o in api_outcomes if isinstance(o, str))),
            "disagreements_with_local": sum(
                a != b for a, b in zip(api_outcomes, local_outcomes, strict=True)
            ),
        },
        "latency_ms": {
            "predict": _quantiles_ms(log["predict_seconds"]),
            "feedback": _quantiles_ms(log["feedback_seconds"]),
        },
        "monitor_delta": deltas,
        "monitor_after": {
            key: monitor_after[key]
            for key in (
                "predictions",
                "drift_percentage",
                "expected_drift_percentage",
                "feedback_received",
                "recall_online",
                "precision_online",
            )
        },
    }


def _codes(statuses: pd.Series) -> dict[str, int]:
    found = Counter(
        "no_response" if pd.isna(code) else str(int(code)) for code in statuses.tolist()
    )
    return dict(sorted(found.items()))


def send(client: httpx.Client, rows: pd.DataFrame, *, rps: float, feedback: bool) -> pd.DataFrame:
    """Send every row at the given pace and record what came back.

    Args:
        client: An open client bound to the API's base URL.
        rows: The rows ``select_rows`` returned.
        rps: Predictions per second.
        feedback: Whether to send each real label to ``/feedback`` after its prediction.

    Returns:
        ``rows`` with the answer of each request added.
    """
    records: list[dict[str, Any]] = []
    started = time.perf_counter()
    for position, row in enumerate(rows.itertuples(index=False)):
        due = started + position / rps
        wait = due - time.perf_counter()
        if wait > 0:
            time.sleep(wait)
        body = payload(row._asdict())
        record: dict[str, Any] = {
            "sent_at": datetime.now(UTC),
            "predict_status": None,
            "predict_seconds": None,
            "request_id": None,
            "fraud_probability": None,
            "is_fraud": None,
            "out_of_reference_fields": [],
            "feedback_status": None,
            "feedback_seconds": None,
            "outcome": None,
        }
        t0 = time.perf_counter()
        try:
            answer = client.post("/predict", json=body)
        except httpx.HTTPError as error:
            print(f"row {position}: /predict failed: {error!r}", file=sys.stderr)
            records.append(record)
            continue
        record["predict_seconds"] = time.perf_counter() - t0
        record["predict_status"] = answer.status_code
        if answer.status_code == 200:
            scored = answer.json()
            record |= {
                "request_id": scored["request_id"],
                "fraud_probability": scored["fraud_probability"],
                "is_fraud": scored["is_fraud"],
                "out_of_reference_fields": list(scored["out_of_reference_fields"]),
            }
            if feedback:
                label = {"request_id": scored["request_id"], "is_fraud": bool(row.label)}
                t1 = time.perf_counter()
                try:
                    labelled = client.post("/feedback", json=label)
                    record["feedback_seconds"] = time.perf_counter() - t1
                    record["feedback_status"] = labelled.status_code
                    if labelled.status_code == 200:
                        record["outcome"] = labelled.json()["outcome"]
                except httpx.HTTPError as error:
                    print(f"row {position}: /feedback failed: {error!r}", file=sys.stderr)
        records.append(record)
    log = pd.concat([rows.reset_index(drop=True), pd.DataFrame(records)], axis=1)
    log["out_of_reference"] = log["out_of_reference_fields"].map(bool)
    log["predict_status"] = log["predict_status"].astype("Int64")
    log["feedback_status"] = log["feedback_status"].astype("Int64")
    log["is_fraud"] = log["is_fraud"].astype("boolean")
    return log


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Read the command line."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--url", default=DEFAULT_URL, help=f"API base URL ({DEFAULT_URL})")
    parser.add_argument("--n", type=int, default=DEFAULT_ROWS, help="transactions to send")
    parser.add_argument("--rps", type=float, default=DEFAULT_RPS, help="predictions per second")
    parser.add_argument("--shift", help="multiply a field from --shift-from on: amount=<factor>")
    parser.add_argument(
        "--shift-from",
        type=float,
        default=0.0,
        help="fraction of the run where the shift starts, in [0, 1) (default 0: the whole run)",
    )
    parser.add_argument("--feedback", action="store_true", help="send each real label to /feedback")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    """Run the simulation; 0 when every request got a 2xx."""
    args = parse_args(argv)
    try:
        check_rate(args.url, args.rps)
        shift = parse_shift(args.shift, args.shift_from) if args.shift else None
    except ValueError as error:
        print(f"error: {error}", file=sys.stderr)
        return 2
    if args.shift is None and args.shift_from != 0.0:
        print("error: --shift-from needs --shift", file=sys.stderr)
        return 2

    production = read_production()
    rows = select_rows(production, args.n, shift)
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    log_path = OUTPUT_DIR / f"sim_{stamp}.parquet"
    summary_path = OUTPUT_DIR / f"sim_{stamp}.json"

    with httpx.Client(base_url=args.url, timeout=REQUEST_TIMEOUT_SECONDS) as client:
        monitor_before = client.get("/monitor").raise_for_status().json()
        expected_percentage = monitor_before["expected_drift_percentage"]
        if expected_percentage is None:
            print("error: the API has not loaded its baseline", file=sys.stderr)
            return 1
        started_at = datetime.now(UTC)
        clock = time.perf_counter()
        log = send(client, rows, rps=args.rps, feedback=args.feedback)
        elapsed = time.perf_counter() - clock
        finished_at = datetime.now(UTC)
        monitor_after = client.get("/monitor").raise_for_status().json()

    log.to_parquet(log_path, index=False)
    run = {
        "url": args.url,
        "rows": len(rows),
        "source": {
            "production_rows": len(production),
            "steps": [int(rows["step"].min()), int(rows["step"].max())],
            "random_state": settings.RANDOM_STATE,
        },
        "rps_target": args.rps,
        "rps_achieved": round(len(rows) / elapsed, 2),
        "feedback": args.feedback,
        "shift": None
        if shift is None
        else {
            "field": shift.field,
            "factor": shift.factor,
            "from_fraction": shift.from_fraction,
            "first_shifted_position": shift.first_position(len(rows)),
        },
        "started_at": started_at.isoformat(),
        "finished_at": finished_at.isoformat(),
        "log": str(log_path.relative_to(settings.ROOT_DIR).as_posix()),
    }
    summary = summarize(
        log,
        expected_rate=expected_percentage / 100.0,
        monitor_before=monitor_before,
        monitor_after=monitor_after,
        run=run,
    )
    text = json.dumps(summary, indent=2)
    summary_path.write_text(text + "\n", encoding="utf-8")
    print(text)
    ok_predict = set(summary["http"]["predict"]) == {"200"}
    ok_feedback = not args.feedback or set(summary["http"]["feedback"]) == {"200"}
    return 0 if ok_predict and ok_feedback else 1


if __name__ == "__main__":
    sys.exit(main())
