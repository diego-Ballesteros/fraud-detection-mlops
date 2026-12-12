"""Tests of fraud_detection.serving.feedback: the outcome mapping and the bounded store.

The API's /feedback endpoint is tested in test_serving_app.py; these tests pin the store alone.
"""

import threading
import uuid

import pytest

from fraud_detection.serving.contract import OUTCOMES
from fraud_detection.serving.feedback import (
    AlreadyLabelledError,
    FeedbackStore,
    UnknownPredictionError,
    outcome_of,
)


@pytest.mark.parametrize(
    ("predicted", "real", "expected"),
    [(True, True, "tp"), (True, False, "fp"), (False, True, "fn"), (False, False, "tn")],
)
def test_each_pair_lands_in_its_cell(predicted: bool, real: bool, expected: str) -> None:
    assert outcome_of(predicted, real) == expected


def test_the_four_cells_are_the_declared_outcomes() -> None:
    cells = {outcome_of(predicted, real) for predicted in (True, False) for real in (True, False)}
    assert cells == set(OUTCOMES)
    assert len(OUTCOMES) == 4


def test_a_label_matches_its_prediction_once() -> None:
    store = FeedbackStore(capacity=10)
    request_id = uuid.uuid4()
    store.remember(request_id, True)
    assert store.label(request_id, False) == (True, "fp")
    with pytest.raises(AlreadyLabelledError):
        store.label(request_id, False)
    # A second label with the other value is refused too: the first one stands.
    with pytest.raises(AlreadyLabelledError):
        store.label(request_id, True)


def test_an_id_never_remembered_is_unknown() -> None:
    store = FeedbackStore(capacity=10)
    store.remember(uuid.uuid4(), True)
    with pytest.raises(UnknownPredictionError):
        store.label(uuid.uuid4(), True)


def test_past_capacity_the_oldest_prediction_is_discarded() -> None:
    store = FeedbackStore(capacity=3)
    ids = [uuid.uuid4() for _ in range(5)]
    for request_id in ids:
        store.remember(request_id, False)
    assert (len(store), store.discarded) == (3, 2)
    for discarded in ids[:2]:
        with pytest.raises(UnknownPredictionError):
            store.label(discarded, False)
    assert [store.label(kept, True)[1] for kept in ids[2:]] == ["fn", "fn", "fn"]


def test_labelling_does_not_refresh_the_age_of_a_prediction() -> None:
    store = FeedbackStore(capacity=2)
    first, second, third = uuid.uuid4(), uuid.uuid4(), uuid.uuid4()
    store.remember(first, True)
    store.remember(second, True)
    store.label(first, True)
    store.remember(third, True)  # discards the oldest, `first`, labelled or not
    with pytest.raises(UnknownPredictionError):
        store.label(first, True)
    assert store.label(second, True) == (True, "tp")


@pytest.mark.parametrize("capacity", [0, -1, 1.5, True])
def test_an_impossible_capacity_is_refused(capacity: object) -> None:
    with pytest.raises(ValueError, match="capacity"):
        FeedbackStore(capacity)  # type: ignore[arg-type]


def test_concurrent_labels_of_one_prediction_count_once() -> None:
    """Many threads label the same prediction: exactly one succeeds."""
    store = FeedbackStore(capacity=10)
    request_id = uuid.uuid4()
    store.remember(request_id, True)
    successes: list[str] = []
    refused: list[str] = []
    barrier = threading.Barrier(16)

    def label() -> None:
        barrier.wait()
        try:
            successes.append(store.label(request_id, True)[1])
        except AlreadyLabelledError:
            refused.append("409")

    threads = [threading.Thread(target=label) for _ in range(16)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert (successes, len(refused)) == (["tp"], 15)
