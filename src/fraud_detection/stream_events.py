"""Validate the Kafka replay event contract shared by producers and consumers."""

from datetime import datetime
from typing import Annotated, ClassVar, Self

from pydantic import BaseModel, ConfigDict, Field, StringConstraints, field_validator, model_validator

from .schema import FEATURE_COLUMNS


EVENT_SCHEMA_VERSION = 1
MAX_STREAM_INTEGER = 2**63 - 1
IDENTIFIER_PATTERN = r"[A-Za-z0-9][A-Za-z0-9_.-]{0,127}"
Identifier = Annotated[str, StringConstraints(pattern=f"^{IDENTIFIER_PATTERN}$")]
EventId = Annotated[str, StringConstraints(pattern=f"^{IDENTIFIER_PATTERN}:{IDENTIFIER_PATTERN}$")]
FEATURE_NAMES = frozenset(FEATURE_COLUMNS)
FiniteNumber = Annotated[float, Field(allow_inf_nan=False)]
UnitScore = Annotated[float, Field(ge=0, le=1, allow_inf_nan=False)]
BinaryClass = Annotated[int, Field(ge=0, le=1)]


def make_event_id(replay_id: str, synthetic_row_id: str) -> str:
    return f"{replay_id}:{synthetic_row_id}"


class ReplayEvent(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, frozen=True)

    schema_version: ClassVar[int] = EVENT_SCHEMA_VERSION
    event_id: EventId
    replay_id: Identifier

    @model_validator(mode="after")
    def validate_replay_identity(self) -> Self:
        if self.event_id.partition(":")[0] != self.replay_id:
            raise ValueError("event_id does not belong to replay_id")
        return self


class TransactionEvent(ReplayEvent):
    synthetic_row_id: Identifier
    emitted_at: str
    scenario: Identifier
    batch_id: Annotated[int, Field(ge=1, le=MAX_STREAM_INTEGER)]
    sequence: Annotated[int, Field(ge=0, le=MAX_STREAM_INTEGER)]
    features: dict[str, FiniteNumber]

    @field_validator("emitted_at")
    @classmethod
    def validate_emission_time(cls, value: str) -> str:
        timestamp = datetime.fromisoformat(value)
        if timestamp.utcoffset() is None:
            raise ValueError("emitted_at must be an ISO timestamp with a timezone")
        return value

    @field_validator("features")
    @classmethod
    def validate_features(cls, value: dict[str, float]) -> dict[str, float]:
        if value.keys() != FEATURE_NAMES:
            missing = sorted(FEATURE_NAMES - value.keys())
            unexpected = sorted(value.keys() - FEATURE_NAMES)
            raise ValueError(f"Wrong predictor keys. Missing: {missing}. Unexpected: {unexpected}.")
        if value["Time"] < 0 or value["Amount"] < 0:
            raise ValueError("Time and Amount must be nonnegative")
        return {name: value[name] for name in FEATURE_COLUMNS}

    @model_validator(mode="after")
    def validate_row_identity(self) -> Self:
        if self.event_id != make_event_id(self.replay_id, self.synthetic_row_id):
            raise ValueError("event_id must be derived from replay_id and synthetic_row_id")
        return self


class LabelEvent(ReplayEvent):
    Class: BinaryClass


class PredictionEvent(TransactionEvent):
    fraud_score: UnitScore
    decision: BinaryClass
    threshold: UnitScore
    model_version: Identifier
    scoring_latency_ms: Annotated[float, Field(ge=0, allow_inf_nan=False)]

    @model_validator(mode="after")
    def validate_decision(self) -> Self:
        if self.decision != int(self.fraud_score >= self.threshold):
            raise ValueError("decision must match the fraud_score and threshold")
        return self


def encode_event(event: ReplayEvent) -> bytes:
    return event.model_dump_json().encode("utf-8")
