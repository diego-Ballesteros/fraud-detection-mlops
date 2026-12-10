"""The online drift baseline: the reference cut of each money field, and the rate it flags.

**What it marks** (D6, ADR 0016). A request is out of reference in a field when its value is
**strictly greater** than the 0.999 quantile of that field over the reference period. Only
``amount``, ``oldbalanceOrg`` and ``oldbalanceDest`` are watched: they are non-negative and pile
up at zero, so only their upper tail matters. An unknown ``type`` is not drift: the contract
rejects it before the model sees it. ``prediction_drift_total`` counts the requests with at
least one field out of reference.

**The cut is a reference value.** The quantile uses ``method="inverted_cdf"``, the convention of
``monitoring.drift``: the smallest reference value whose empirical cumulative share reaches the
quantile. With strict comparison, at most 0.1% of the reference rows can lie above each cut.

**The expected rate is measured, not assumed.** It is the share of reference rows the rule itself
flags (any field over its cut), computed by the same comparison the API applies to a request. A
counter alone says nothing; it is read against this rate.

**The temporal cut is law.** ``build_baseline`` refuses a frame with a row past
``settings.REFERENCE_LAST_STEP``: no production row can move a cut or the rate.

**On disk** it is JSON, not a pickle: readable, and loading it runs no code. The file carries a
schema version, and loading refuses a missing key or an unknown one. The loaded object is
immutable.
"""

import json
import math
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Any, Final, Literal

import numpy as np
import pandas as pd

from fraud_detection.config import settings
from fraud_detection.data.loader import STEP_COLUMN

MONITORED_FIELDS: Final[tuple[str, ...]] = ("amount", "oldbalanceOrg", "oldbalanceDest")
"""The request fields that can be out of reference, in the order a request reports them."""

REFERENCE_QUANTILE: Final[float] = 0.999
"""Quantile of each field's reference values that marks its cut (D6)."""

QUANTILE_METHOD: Final[Literal["inverted_cdf"]] = "inverted_cdf"
"""numpy's quantile method: the cut is a value the reference actually has."""

SCHEMA_VERSION: Final[int] = 1
"""Version of the JSON layout; loading refuses any other."""

BASELINE_PATH: Final[Path] = settings.ARTIFACT_PATH.parent / "reference_baseline.json"
"""Where the build script writes the baseline and the API reads it: beside the artifact."""

_JSON_KEYS: Final[frozenset[str]] = frozenset(
    {
        "schema_version",
        "quantile",
        "quantile_method",
        "cutoffs",
        "rows",
        "flagged_rows",
        "expected_rate",
        "first_step",
        "last_step",
    }
)


def _above(values: Mapping[str, Any], cutoffs: Mapping[str, float]) -> dict[str, np.ndarray]:
    """The one comparison of the rule: per field, whether each value is strictly over its cut.

    Works on a single request (scalars) and on a frame (columns) alike, so the API and the
    expected rate apply the very same rule.
    """
    return {
        field: np.asarray(values[field], dtype=float) > cutoffs[field] for field in MONITORED_FIELDS
    }


def _check_keys(found: Mapping[str, Any], expected: frozenset[str], where: str) -> None:
    """Refuse a mapping whose keys are not exactly the expected ones, naming the difference."""
    missing = sorted(expected - set(found))
    unknown = sorted(set(found) - expected)
    if missing or unknown:
        raise ValueError(f"{where}: missing keys {missing}, unknown keys {unknown}")


def _integer(data: Mapping[str, Any], key: str) -> int:
    """Read an integer from parsed JSON; a bool or a float is refused."""
    value = data[key]
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{key!r} must be an integer, got {value!r}")
    return value


def _number(value: Any, key: str) -> float:
    """Read a finite number from parsed JSON; a bool, a string or a non-finite value is refused."""
    if isinstance(value, bool) or not isinstance(value, int | float) or not math.isfinite(value):
        raise ValueError(f"{key!r} must be a finite number, got {value!r}")
    return float(value)


@dataclass(frozen=True)
class ReferenceBaseline:
    """The cuts of the reference period and what the rule flags there.

    Built by ``build_baseline`` from reference rows, or loaded from its JSON. Immutable.

    Attributes:
        cutoffs: The cut of each field of ``MONITORED_FIELDS``, in that order.
        quantile: The quantile the cuts were taken at.
        rows: Reference rows the cuts and the rate were measured on.
        flagged_rows: How many of those rows the rule flags (some field over its cut).
        first_step: First step of those rows.
        last_step: Last step of those rows; never past ``settings.REFERENCE_LAST_STEP``.
    """

    cutoffs: Mapping[str, float]
    quantile: float
    rows: int
    flagged_rows: int
    first_step: int
    last_step: int

    def __post_init__(self) -> None:
        """Validate the values and freeze the cuts, in field order.

        Raises:
            ValueError: If the cuts are not one finite number per monitored field, or a count,
                the quantile or the step range is impossible.
        """
        _check_keys(self.cutoffs, frozenset(MONITORED_FIELDS), "cutoffs")
        frozen = MappingProxyType(
            {field: _number(self.cutoffs[field], field) for field in MONITORED_FIELDS}
        )
        object.__setattr__(self, "cutoffs", frozen)
        if not 0 < self.quantile < 1:
            raise ValueError(f"The quantile must lie in (0, 1), got {self.quantile}")
        if self.rows < 1 or not 0 <= self.flagged_rows <= self.rows:
            raise ValueError(f"Impossible counts: {self.flagged_rows} flagged of {self.rows} rows")
        if not 1 <= self.first_step <= self.last_step <= settings.REFERENCE_LAST_STEP:
            raise ValueError(
                f"Steps {self.first_step}..{self.last_step} are not a range of the reference "
                f"period (step <= {settings.REFERENCE_LAST_STEP})"
            )

    @property
    def expected_rate(self) -> float:
        """Share of the reference rows the rule flags: what a reference-like stream should show."""
        return self.flagged_rows / self.rows

    def out_of_reference_fields(self, request: Mapping[str, Any]) -> tuple[str, ...]:
        """The fields of one request whose value is strictly over its reference cut.

        Args:
            request: At least the monitored fields, with scalar values.

        Returns:
            The fields out of reference, in the order of ``MONITORED_FIELDS``; empty if none.
        """
        above = _above(request, self.cutoffs)
        return tuple(field for field in MONITORED_FIELDS if bool(above[field]))

    def above_cut(self, frame: pd.DataFrame) -> dict[str, np.ndarray]:
        """Per monitored field, whether each row's value is strictly over that field's cut.

        Args:
            frame: Rows with at least the monitored fields.

        Returns:
            One boolean array per field, in field order.
        """
        return _above(frame, self.cutoffs)

    def flags(self, frame: pd.DataFrame) -> np.ndarray:
        """Whether each row has some field over its cut: the rule, over many rows at once.

        Args:
            frame: Rows with at least the monitored fields.

        Returns:
            One boolean per row.
        """
        return _flag_rows(frame, self.cutoffs)

    def to_json(self) -> str:
        """Serialize with every key the loader requires.

        Returns:
            The JSON text. Floats are written with ``repr`` precision, so they load back equal.
        """
        payload = {
            "schema_version": SCHEMA_VERSION,
            "quantile": self.quantile,
            "quantile_method": QUANTILE_METHOD,
            "cutoffs": dict(self.cutoffs),
            "rows": self.rows,
            "flagged_rows": self.flagged_rows,
            "expected_rate": self.expected_rate,
            "first_step": self.first_step,
            "last_step": self.last_step,
        }
        return json.dumps(payload, indent=2) + "\n"

    @classmethod
    def from_json(cls, text: str) -> "ReferenceBaseline":
        """Parse a baseline, refusing anything but the exact layout of ``SCHEMA_VERSION``.

        Args:
            text: JSON written by ``to_json``.

        Returns:
            The baseline.

        Raises:
            ValueError: If a key is missing or unknown, at the top level or among the cuts;
                if the schema version or the quantile method is another; if a value has the
                wrong type; or if the stored rate is not the stored count over the stored rows.
        """
        data = json.loads(text)
        if not isinstance(data, dict):
            raise ValueError("A baseline is a JSON object")
        _check_keys(data, _JSON_KEYS, "baseline")
        version = _integer(data, "schema_version")
        if version != SCHEMA_VERSION:
            raise ValueError(f"Schema version {version}, this code reads {SCHEMA_VERSION}")
        if data["quantile_method"] != QUANTILE_METHOD:
            raise ValueError(f"Quantile method {data['quantile_method']!r}, not {QUANTILE_METHOD}")
        if not isinstance(data["cutoffs"], dict):
            raise ValueError("'cutoffs' must be a JSON object")
        baseline = cls(
            cutoffs=data["cutoffs"],
            quantile=_number(data["quantile"], "quantile"),
            rows=_integer(data, "rows"),
            flagged_rows=_integer(data, "flagged_rows"),
            first_step=_integer(data, "first_step"),
            last_step=_integer(data, "last_step"),
        )
        stored_rate = _number(data["expected_rate"], "expected_rate")
        if stored_rate != baseline.expected_rate:
            raise ValueError(
                f"Stored expected rate {stored_rate} is not {baseline.flagged_rows}/"
                f"{baseline.rows} = {baseline.expected_rate}"
            )
        return baseline

    def save(self, path: Path = BASELINE_PATH) -> None:
        """Write the JSON, creating the folder if needed.

        Args:
            path: Destination file.
        """
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(self.to_json(), encoding="utf-8")

    @classmethod
    def load(cls, path: Path = BASELINE_PATH) -> "ReferenceBaseline":
        """Read a baseline written by ``save``.

        Args:
            path: The JSON file.

        Returns:
            The baseline, validated as ``from_json`` does.
        """
        return cls.from_json(path.read_text(encoding="utf-8"))


def _flag_rows(frame: pd.DataFrame, cutoffs: Mapping[str, float]) -> np.ndarray:
    """Whether each row has some monitored field strictly over its cut."""
    above = _above(frame, cutoffs)
    return np.asarray(np.logical_or.reduce([above[field] for field in MONITORED_FIELDS]), bool)


def build_baseline(
    reference: pd.DataFrame, quantile: float = REFERENCE_QUANTILE
) -> ReferenceBaseline:
    """Take each monitored field's cut from reference rows, and measure the rate the rule flags.

    A pure function: it reads only the frame it receives and writes nothing.

    Args:
        reference: Rows of the reference period, with ``step`` and the monitored fields.
        quantile: Quantile of each field that becomes its cut.

    Returns:
        The baseline, with the expected rate measured on these same rows.

    Raises:
        ValueError: If the frame is empty, a monitored field has a missing value, or a row is
            past the reference period.
    """
    if reference.empty:
        raise ValueError("No reference rows to build a baseline from")
    steps = reference[STEP_COLUMN]
    last_step = int(steps.max())
    if last_step > settings.REFERENCE_LAST_STEP:
        raise ValueError(
            f"Rows up to step {last_step}: the baseline comes from the reference period only "
            f"(step <= {settings.REFERENCE_LAST_STEP})"
        )
    values = {field: reference[field].to_numpy(dtype=float) for field in MONITORED_FIELDS}
    missing = [field for field, x in values.items() if np.isnan(x).any()]
    if missing:
        raise ValueError(f"Missing values in {missing}: a cut needs every reference value")
    cutoffs = {
        field: float(np.quantile(x, quantile, method=QUANTILE_METHOD))
        for field, x in values.items()
    }
    return ReferenceBaseline(
        cutoffs=cutoffs,
        quantile=quantile,
        rows=len(reference),
        flagged_rows=int(_flag_rows(reference, cutoffs).sum()),
        first_step=int(steps.min()),
        last_step=last_step,
    )
