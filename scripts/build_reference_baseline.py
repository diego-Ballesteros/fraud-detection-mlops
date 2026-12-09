"""Build the online drift baseline from the reference period and write it beside the artifact.

Reads **only** ``data/processed/reference.parquet``, through ``loader.read_reference``, which
refuses a file with a row past ``step 400``; ``serving.baseline.build_baseline`` refuses it
again. Production is never opened. Writes ``app/model/reference_baseline.json`` (ADR 0016) and
prints the cut of each money field, how many reference rows lie above each one, and the
expected rate: the share of reference rows the rule itself flags.

Run with ``uv run python scripts/build_reference_baseline.py``.
"""

import sys

from fraud_detection.data.loader import REFERENCE_PATH, STEP_COLUMN, read_reference
from fraud_detection.serving.baseline import (
    BASELINE_PATH,
    MONITORED_FIELDS,
    QUANTILE_METHOD,
    ReferenceBaseline,
    build_baseline,
)


def main() -> int:
    """Build, write and re-read the baseline, printing its figures.

    Returns:
        0 when the written file loads back equal to what was built.
    """
    print(f"reading {REFERENCE_PATH} (reference period only)")
    reference = read_reference()[[STEP_COLUMN, *MONITORED_FIELDS]]
    baseline = build_baseline(reference)
    print(
        f"rows {baseline.rows:,} | steps {baseline.first_step}..{baseline.last_step} | "
        f"quantile {baseline.quantile} ({QUANTILE_METHOD})"
    )
    print(f"{'field':<16}{'cut':>20}{'rows above':>12}{'share':>10}")
    above_cut = baseline.above_cut(reference)
    for field, cut in baseline.cutoffs.items():
        above = int(above_cut[field].sum())
        print(f"{field:<16}{cut:>20,.2f}{above:>12,}{above / baseline.rows:>10.4%}")
    print(
        f"expected rate: {baseline.flagged_rows:,} of {baseline.rows:,} rows flagged "
        f"(some field over its cut) = {baseline.expected_rate:.6f} "
        f"({baseline.expected_rate:.4%})"
    )

    baseline.save(BASELINE_PATH)
    reloaded = ReferenceBaseline.load(BASELINE_PATH)
    if reloaded != baseline:
        print(f"{BASELINE_PATH} does not load back equal to the baseline built; stopping.")
        return 1
    print(f"wrote {BASELINE_PATH} and loaded it back equal")
    return 0


if __name__ == "__main__":
    sys.exit(main())
