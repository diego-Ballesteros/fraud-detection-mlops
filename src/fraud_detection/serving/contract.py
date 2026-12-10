"""The API contract: what ``/predict`` accepts and what it answers (D8, ADR 0014).

This schema is the single source of truth for the request. ``docs/ROADMAP.md`` (section 5.2),
``docs/DATA_DICTIONARY.md`` (section 5) and the README describe it; none of them replaces it.

**The request is strict.** Exactly the five raw columns the artifact reads
(``settings.MODEL_INPUT_COLUMNS``). An extra field, a missing one or an unknown ``type`` is a
422, before the model sees the row. Ignoring extra fields was discarded: a client that sends
``newbalanceOrig`` would believe the model uses it, and that column only exists after the
transaction (``docs/DATA_DICTIONARY.md``). The derived features are computed inside the
``Pipeline``, never sent by the client.

**The types are strict too** (``strict=True``): a value of another JSON type is a 422, not a
coercion. In lax mode ``"step": true`` was scored as step 1 and ``"amount": "100"`` as 100, with
a 200: a client bug turned into a confident prediction. The one widening strict mode keeps is
an integer in a float field (``"amount": 181000``), which loses nothing. ``"step": 450.0`` and
``"step": "450"`` are 422.

**The domain of ``type``** is taken from ``data.schema.TRANSACTION_TYPES``, not copied: the
schema the model was trained under and the API accept the same five values.

**The delayed label** (``/feedback``) has its own contract, ``FeedbackRequest``: the
``request_id`` a prediction returned and the real ``is_fraud``, nothing else. The label never
travels in ``/predict``. It is strict too, with one exception: FastAPI validates the parsed
body in Python mode, where a strict ``UUID`` field refuses every string, so a valid
``request_id`` would be a 422 (docs/ERRORS_AND_LEARNINGS.md, ERR-033). ``request_id`` alone is
lax: a UUID string parses, and an integer or a malformed string is still a 422.
"""

import uuid
from typing import Any, Final, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

from fraud_detection.data.schema import TRANSACTION_TYPES

EXAMPLE_REQUEST: Final[dict[str, Any]] = {
    "step": 450,
    "type": "TRANSFER",
    "amount": 181000.0,
    "oldbalanceOrg": 181000.0,
    "oldbalanceDest": 0.0,
}
"""A TRANSFER that empties the origin account: the simulator's fraud signature (ADR 0007)."""


class TransactionRequest(BaseModel):
    """One transaction to score: the five raw fields the artifact reads, and nothing else."""

    model_config = ConfigDict(
        extra="forbid", strict=True, json_schema_extra={"examples": [EXAMPLE_REQUEST]}
    )

    step: int = Field(
        ge=1,
        description=(
            "Hour of the simulation (1 step = 1 hour) at which the transaction is requested. "
            "The model uses only the hour of the day, step mod 24."
        ),
        examples=[450],
    )
    type: str = Field(
        description="Kind of operation, one of " + ", ".join(TRANSACTION_TYPES) + ".",
        examples=["TRANSFER"],
        json_schema_extra={"enum": list(TRANSACTION_TYPES)},
    )
    amount: float = Field(
        ge=0,
        allow_inf_nan=False,
        description="Amount the customer asks to move, in local currency. Finite, >= 0.",
        examples=[181000.0],
    )
    oldbalanceOrg: float = Field(  # noqa: N815 - the dataset's column name, kept as the source has it
        ge=0,
        allow_inf_nan=False,
        description="Balance of the origin account BEFORE the transaction. Finite, >= 0.",
        examples=[181000.0],
    )
    oldbalanceDest: float = Field(  # noqa: N815 - the dataset's column name
        ge=0,
        allow_inf_nan=False,
        description=(
            "Balance of the destination account BEFORE the transaction; 0 for merchants, "
            "whose balance the dataset does not record. Finite, >= 0."
        ),
        examples=[0.0],
    )

    @field_validator("type")
    @classmethod
    def _known_type(cls, value: str) -> str:
        """Refuse a type the schema does not declare."""
        if value not in TRANSACTION_TYPES:
            raise ValueError(f"type must be one of {', '.join(TRANSACTION_TYPES)}")
        return value


class ModelIdentity(BaseModel):
    """Which artifact answered: its registry name and version, and the sha256 of its bytes."""

    name: str = Field(description="Name in the MLflow Model Registry.")
    registry_version: str = Field(description="Version in the MLflow Model Registry.")
    sha256: str = Field(description="sha256 of the serialized Pipeline the API loaded.")


class PredictionResponse(BaseModel):
    """The model's answer for one transaction."""

    request_id: uuid.UUID = Field(
        description="Identifier of this prediction (uuid4), also in the API's log line."
    )
    fraud_probability: float = Field(description="Score of the Pipeline for the fraud class.")
    is_fraud: bool = Field(description="Whether fraud_probability >= threshold.")
    threshold: float = Field(description="The fixed operating threshold (ADR 0011).")
    out_of_reference_fields: list[str] = Field(
        description=(
            "Money fields over the 0.999 quantile of the reference period, in field order "
            "(ADR 0016); empty if none."
        )
    )
    model: ModelIdentity


Outcome = Literal["tp", "fp", "fn", "tn"]
"""Where a labelled prediction lands in the confusion matrix, at the API's threshold."""

OUTCOMES: Final[tuple[Outcome, ...]] = ("tp", "fp", "fn", "tn")
"""Every outcome, in a fixed order: the label values ``prediction_feedback_total`` is born with."""


class FeedbackRequest(BaseModel):
    """The real label of a past prediction, identified by the ``request_id`` it returned."""

    model_config = ConfigDict(
        extra="forbid",
        strict=True,
        json_schema_extra={
            "examples": [{"request_id": "5d0c3b9e-8f1a-4c2e-9a4b-7e6f1d2c3b4a", "is_fraud": True}]
        },
    )

    request_id: uuid.UUID = Field(
        strict=False,
        description="The request_id that POST /predict returned for that transaction.",
    )
    is_fraud: bool = Field(description="Whether the transaction was really fraud.")


class FeedbackResponse(BaseModel):
    """What the label made of the prediction: its cell of the confusion matrix."""

    request_id: uuid.UUID = Field(description="The prediction the label was matched to.")
    outcome: Outcome = Field(
        description="tp, fp, fn or tn: the predicted is_fraud against the real one."
    )
    predicted_is_fraud: bool = Field(description="What the API predicted for that request.")
    is_fraud: bool = Field(description="The real label that was received.")
