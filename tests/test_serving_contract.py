"""Tests of the /predict contract (D8, ADR 0014). They assert on the field an error names, not on
its message (docs/METHODOLOGY.md, section 6.4)."""

import math
import uuid
from typing import Any

import pytest
from pydantic import ValidationError

from fraud_detection.config import settings
from fraud_detection.data.schema import TRANSACTION_TYPES
from fraud_detection.serving.contract import (
    EXAMPLE_REQUEST,
    ModelIdentity,
    PredictionResponse,
    TransactionRequest,
)

MONEY_FIELDS = ("amount", "oldbalanceOrg", "oldbalanceDest")
FORBIDDEN_FIELDS = (
    "nameOrig",
    "nameDest",
    "newbalanceOrig",
    "newbalanceDest",
    "isFlaggedFraud",
    "isFraud",
)


def errors_for(payload: dict[str, Any]) -> list[tuple[tuple[Any, ...], str]]:
    with pytest.raises(ValidationError) as caught:
        TransactionRequest.model_validate(payload)
    return [(tuple(error["loc"]), error["type"]) for error in caught.value.errors()]


def test_the_example_is_valid_and_the_fields_are_the_model_inputs() -> None:
    request = TransactionRequest.model_validate(EXAMPLE_REQUEST)
    assert request.model_dump() == EXAMPLE_REQUEST
    assert tuple(TransactionRequest.model_fields) == settings.MODEL_INPUT_COLUMNS


@pytest.mark.parametrize("field", FORBIDDEN_FIELDS)
def test_a_field_that_does_not_exist_at_decision_time_is_refused(field: str) -> None:
    assert errors_for({**EXAMPLE_REQUEST, field: 0}) == [((field,), "extra_forbidden")]


@pytest.mark.parametrize("value", ["CASH-OUT", "transfer", "WIRE", ""])
def test_an_unknown_type_is_refused(value: str) -> None:
    assert errors_for({**EXAMPLE_REQUEST, "type": value}) == [(("type",), "value_error")]


@pytest.mark.parametrize("value", TRANSACTION_TYPES)
def test_every_declared_type_is_accepted(value: str) -> None:
    assert TransactionRequest.model_validate({**EXAMPLE_REQUEST, "type": value}).type == value


@pytest.mark.parametrize("field", MONEY_FIELDS)
def test_a_negative_amount_is_refused(field: str) -> None:
    assert errors_for({**EXAMPLE_REQUEST, field: -0.01}) == [((field,), "greater_than_equal")]


@pytest.mark.parametrize("field", MONEY_FIELDS)
@pytest.mark.parametrize("value", [math.nan, math.inf, -math.inf])
def test_nan_and_infinity_are_refused(field: str, value: float) -> None:
    assert errors_for({**EXAMPLE_REQUEST, field: value}) == [((field,), "finite_number")]


@pytest.mark.parametrize("field", MONEY_FIELDS)
@pytest.mark.parametrize("value", ["NaN", "Infinity", "100"])
def test_a_number_written_as_text_is_refused_before_its_value_is_read(
    field: str, value: str
) -> None:
    """Strict mode: a string is the wrong type for a money field, whatever number it spells."""
    assert errors_for({**EXAMPLE_REQUEST, field: value}) == [((field,), "float_type")]


@pytest.mark.parametrize("field", settings.MODEL_INPUT_COLUMNS)
def test_a_missing_field_is_refused(field: str) -> None:
    payload = {name: value for name, value in EXAMPLE_REQUEST.items() if name != field}
    assert errors_for(payload) == [((field,), "missing")]


def test_step_starts_at_one() -> None:
    assert errors_for({**EXAMPLE_REQUEST, "step": 0}) == [(("step",), "greater_than_equal")]
    assert TransactionRequest.model_validate({**EXAMPLE_REQUEST, "step": 1}).step == 1


def test_every_request_field_documents_itself_for_swagger() -> None:
    schema = TransactionRequest.model_json_schema()
    properties = schema["properties"]
    assert list(properties) == list(settings.MODEL_INPUT_COLUMNS)
    for name, spec in properties.items():
        assert spec.get("description"), name
        assert spec.get("examples") == [EXAMPLE_REQUEST[name]], name
    assert properties["type"]["enum"] == list(TRANSACTION_TYPES)
    assert schema["additionalProperties"] is False
    assert schema["examples"] == [EXAMPLE_REQUEST]
    assert set(schema["required"]) == set(settings.MODEL_INPUT_COLUMNS)


def test_the_response_carries_the_model_identity() -> None:
    request_id = uuid.uuid4()
    response = PredictionResponse(
        request_id=request_id,
        fraud_probability=0.9,
        is_fraud=True,
        threshold=0.5,
        out_of_reference_fields=["amount"],
        model=ModelIdentity(name="m", registry_version="1", sha256="abc"),
    )
    dumped = response.model_dump(mode="json")
    assert dumped["request_id"] == str(request_id)
    assert dumped["model"] == {"name": "m", "registry_version": "1", "sha256": "abc"}
    assert set(dumped) == {
        "request_id",
        "fraud_probability",
        "is_fraud",
        "threshold",
        "out_of_reference_fields",
        "model",
    }
