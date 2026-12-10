"""Tests of the online drift baseline (ADR 0016), with the expected values computed by hand."""

import dataclasses
import itertools
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from fraud_detection.config import settings
from fraud_detection.serving.baseline import (
    BASELINE_PATH,
    MONITORED_FIELDS,
    REFERENCE_QUANTILE,
    ReferenceBaseline,
    build_baseline,
)

ROWS = 2000


def hand_frame() -> pd.DataFrame:
    """2,000 reference rows whose 0.999 cuts and flags are worked out by hand.

    With ``inverted_cdf`` the cut is the smallest value whose empirical share at or below it
    reaches 0.999, that is 1,998 of the 2,000 rows.

    - amount = 1..2000: share(1998) = 1998/2000 = 0.999, share(1997) = 0.9985, so the cut is
      1998.0. Above it: 1999 and 2000, rows 1998 and 1999.
    - oldbalanceOrg = 100 everywhere but row 0 (50): share(50) = 1/2000, share(100) = 1, so the
      cut is 100.0, and no row is strictly above it: a tie at the cut is not flagged.
    - oldbalanceDest = 0 everywhere but row 10 (5), row 20 (6), row 1999 (7) and row 0 (8):
      share(0) = 1996/2000, share(5) = 0.9985, share(6) = 0.999, so the cut is 6.0. Above it:
      rows 1999 (also over in amount) and 0.
    - Flagged rows: {0, 1998, 1999} = 3, so the expected rate is 3/2000 = 0.0015.
    """
    index = np.arange(ROWS)
    old_balance_org = np.full(ROWS, 100.0)
    old_balance_org[0] = 50.0
    old_balance_dest = np.zeros(ROWS)
    old_balance_dest[[10, 20, 1999, 0]] = [5.0, 6.0, 7.0, 8.0]
    return pd.DataFrame(
        {
            "step": index % settings.REFERENCE_LAST_STEP + 1,
            "amount": (index + 1).astype(float),
            "oldbalanceOrg": old_balance_org,
            "oldbalanceDest": old_balance_dest,
        }
    )


def reference_like(rows: int = 20_000) -> pd.DataFrame:
    """Rows shaped like the reference: heavy-tailed, non-negative amounts with ties at zero."""
    rng = np.random.default_rng(settings.RANDOM_STATE)
    old_balance_dest = rng.lognormal(12.0, 2.0, rows)
    old_balance_dest[rng.random(rows) < 0.4] = 0.0
    return pd.DataFrame(
        {
            "step": rng.integers(1, settings.REFERENCE_LAST_STEP + 1, rows),
            "amount": rng.lognormal(11.0, 1.5, rows),
            "oldbalanceOrg": rng.lognormal(10.0, 2.5, rows),
            "oldbalanceDest": old_balance_dest,
        }
    )


@pytest.fixture
def baseline() -> ReferenceBaseline:
    return build_baseline(hand_frame())


def test_cuts_and_expected_rate_match_the_hand_computation(baseline: ReferenceBaseline) -> None:
    assert dict(baseline.cutoffs) == {
        "amount": 1998.0,
        "oldbalanceOrg": 100.0,
        "oldbalanceDest": 6.0,
    }
    assert baseline.rows == ROWS
    assert baseline.flagged_rows == 3
    assert baseline.expected_rate == 3 / 2000
    assert (baseline.first_step, baseline.last_step) == (1, settings.REFERENCE_LAST_STEP)
    assert baseline.quantile == REFERENCE_QUANTILE == 0.999
    assert np.flatnonzero(baseline.flags(hand_frame())).tolist() == [0, 1998, 1999]
    above = baseline.above_cut(hand_frame())
    assert {field: int(mask.sum()) for field, mask in above.items()} == {
        "amount": 2,
        "oldbalanceOrg": 0,
        "oldbalanceDest": 2,
    }


def test_a_request_and_a_frame_apply_the_same_rule(baseline: ReferenceBaseline) -> None:
    frame = hand_frame()
    one_by_one = [bool(baseline.out_of_reference_fields(row)) for row in frame.to_dict("records")]
    assert one_by_one == baseline.flags(frame).tolist()


def test_fields_come_back_in_field_order(baseline: ReferenceBaseline) -> None:
    request = {"oldbalanceDest": 1e9, "oldbalanceOrg": 0.0, "amount": 1e9, "step": 1}
    assert baseline.out_of_reference_fields(request) == ("amount", "oldbalanceDest")
    everything = {"oldbalanceDest": 1e9, "oldbalanceOrg": 1e9, "amount": 1e9}
    assert baseline.out_of_reference_fields(everything) == MONITORED_FIELDS
    at_the_cut = {"amount": 1998.0, "oldbalanceOrg": 100.0, "oldbalanceDest": 6.0}
    assert baseline.out_of_reference_fields(at_the_cut) == ()


def test_the_rate_rises_monotonically_with_a_known_shift() -> None:
    """Positive control (ROADMAP 5.3): x1 reproduces the expected rate; x2, x3, x5 raise it."""
    frame = reference_like()
    baseline = build_baseline(frame)
    rates = []
    for factor in (1, 2, 3, 5):
        shifted = frame.assign(amount=frame["amount"] * factor)
        rates.append(float(baseline.flags(shifted).mean()))
    assert rates[0] == baseline.expected_rate
    assert all(low < high for low, high in itertools.pairwise(rates)), rates


def test_refuses_rows_past_the_reference_period() -> None:
    frame = hand_frame()
    frame.loc[5, "step"] = settings.PRODUCTION_FIRST_STEP
    with pytest.raises(ValueError, match="reference period"):
        build_baseline(frame)
    # Control: the same frame on the last reference step builds.
    frame.loc[5, "step"] = settings.REFERENCE_LAST_STEP
    assert build_baseline(frame).last_step == settings.REFERENCE_LAST_STEP


def test_refuses_empty_frames_and_missing_values() -> None:
    with pytest.raises(ValueError, match="No reference rows"):
        build_baseline(hand_frame().iloc[0:0])
    frame = hand_frame()
    frame.loc[3, "oldbalanceOrg"] = np.nan
    with pytest.raises(ValueError, match="Missing values"):
        build_baseline(frame)


def test_json_round_trip(baseline: ReferenceBaseline, tmp_path: Path) -> None:
    assert ReferenceBaseline.from_json(baseline.to_json()) == baseline
    path = tmp_path / "nested" / "baseline.json"
    baseline.save(path)
    loaded = ReferenceBaseline.load(path)
    assert loaded == baseline
    assert list(loaded.cutoffs) == list(MONITORED_FIELDS)
    assert json.loads(path.read_text(encoding="utf-8"))["schema_version"] == 1


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (lambda d: d.pop("rows"), r"missing keys \['rows'\]"),
        (lambda d: d.update(comment="hi"), r"unknown keys \['comment'\]"),
        (lambda d: d["cutoffs"].pop("amount"), r"missing keys \['amount'\]"),
        (lambda d: d["cutoffs"].update(step=1.0), r"unknown keys \['step'\]"),
        (lambda d: d.update(schema_version=2), "Schema version 2"),
        (lambda d: d.update(quantile_method="linear"), "Quantile method"),
        (lambda d: d.update(expected_rate=0.5), "Stored expected rate"),
        (lambda d: d.update(rows=True), "must be an integer"),
        (lambda d: d.update(last_step=settings.PRODUCTION_FIRST_STEP), "reference period"),
    ],
)
def test_loading_refuses_a_bad_file(baseline: ReferenceBaseline, change, message: str) -> None:
    data = json.loads(baseline.to_json())
    change(data)
    with pytest.raises(ValueError, match=message):
        ReferenceBaseline.from_json(json.dumps(data))


def test_the_loaded_object_is_immutable(baseline: ReferenceBaseline) -> None:
    with pytest.raises(dataclasses.FrozenInstanceError):
        baseline.rows = 1  # type: ignore[misc]
    with pytest.raises(TypeError):
        baseline.cutoffs["amount"] = 0.0  # type: ignore[index]


def test_the_committed_baseline_loads_and_is_a_reference_baseline() -> None:
    """The JSON the API serves loads, comes from reference only, and its rate is bounded:
    with no ties at the cuts each field flags at most 0.1% of the rows, so their union at
    most 0.3%."""
    committed = ReferenceBaseline.load(BASELINE_PATH)
    assert committed.last_step <= settings.REFERENCE_LAST_STEP
    assert committed.quantile == REFERENCE_QUANTILE
    assert all(cut > 0 for cut in committed.cutoffs.values())
    assert 0 < committed.expected_rate <= 3 * (1 - REFERENCE_QUANTILE) + 1e-12
