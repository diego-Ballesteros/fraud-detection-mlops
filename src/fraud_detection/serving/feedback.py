"""A bounded memory of recent predictions, to match a delayed label with its prediction.

``POST /feedback`` receives the real label of a transaction some time after ``POST /predict``
scored it, identified by the ``request_id`` the prediction returned. To turn the label into a
cell of the confusion matrix, the API has to remember what it predicted for that request.

**Bounded.** The store keeps the last ``capacity`` predictions (``settings.FEEDBACK_CAPACITY``)
and discards the oldest when a new one would exceed it. A label for a discarded prediction, or
for a ``request_id`` this instance never issued, is unknown: ``/feedback`` answers 404. Nothing
is written to disk, so a restart forgets every prediction (Render's disk is ephemeral anyway).

**Each prediction counts once.** A labelled prediction stays in the store, marked, until it is
discarded by age, so a second label for it is refused (409) instead of being counted twice.
Labelling does not refresh its age.

**Small on purpose.** The key is the UUID's 128-bit integer and the value is ``True``,
``False`` or ``None`` (labelled): three singletons, so a value costs no allocation. The cost of
a full store is measured in ADR 0014 (turn 8B note).

**Thread-safe.** FastAPI runs synchronous endpoints in a thread pool, so ``/predict`` and
``/feedback`` can touch the store at the same time; one lock guards it.
"""

import threading
import uuid
from collections import OrderedDict

from fraud_detection.serving.contract import Outcome


class UnknownPredictionError(LookupError):
    """The request_id was never issued by this instance, or its prediction was discarded."""


class AlreadyLabelledError(Exception):
    """The prediction already received its label; it counts once."""


def outcome_of(predicted_is_fraud: bool, is_fraud: bool) -> Outcome:
    """The cell of the confusion matrix a labelled prediction lands in.

    Args:
        predicted_is_fraud: What the API predicted, at its threshold.
        is_fraud: The real label.

    Returns:
        ``tp``, ``fp``, ``fn`` or ``tn``.
    """
    if predicted_is_fraud:
        return "tp" if is_fraud else "fp"
    return "fn" if is_fraud else "tn"


class FeedbackStore:
    """The last ``capacity`` predictions, by request_id, in the order they were made."""

    def __init__(self, capacity: int) -> None:
        """Create an empty store.

        Args:
            capacity: How many predictions to remember; at least 1.

        Raises:
            ValueError: If the capacity is not a positive integer.
        """
        if isinstance(capacity, bool) or not isinstance(capacity, int) or capacity < 1:
            raise ValueError(f"The capacity must be a positive integer, got {capacity!r}")
        self._capacity = capacity
        # request_id.int -> predicted is_fraud, or None once labelled. Oldest first.
        self._predictions: OrderedDict[int, bool | None] = OrderedDict()
        self._lock = threading.Lock()
        self._discarded = 0

    @property
    def capacity(self) -> int:
        """How many predictions the store remembers at most."""
        return self._capacity

    @property
    def discarded(self) -> int:
        """How many predictions were dropped by age since the store was created."""
        return self._discarded

    def __len__(self) -> int:
        """How many predictions the store holds now, labelled or not."""
        return len(self._predictions)

    def remember(self, request_id: uuid.UUID, predicted_is_fraud: bool) -> None:
        """Keep a new prediction, discarding the oldest one if the store is full.

        Args:
            request_id: The id ``/predict`` returned.
            predicted_is_fraud: What it predicted.
        """
        with self._lock:
            self._predictions[request_id.int] = bool(predicted_is_fraud)
            if len(self._predictions) > self._capacity:
                self._predictions.popitem(last=False)
                self._discarded += 1

    def label(self, request_id: uuid.UUID, is_fraud: bool) -> tuple[bool, Outcome]:
        """Match a real label with its prediction, once.

        Args:
            request_id: The id of the prediction being labelled.
            is_fraud: The real label.

        Returns:
            What was predicted, and the outcome.

        Raises:
            UnknownPredictionError: If the store does not hold that prediction.
            AlreadyLabelledError: If the prediction was labelled before.
        """
        key = request_id.int
        with self._lock:
            if key not in self._predictions:
                raise UnknownPredictionError(str(request_id))
            predicted = self._predictions[key]
            if predicted is None:
                raise AlreadyLabelledError(str(request_id))
            self._predictions[key] = None
        return predicted, outcome_of(predicted, is_fraud)
