from datetime import datetime
from enum import StrEnum

from pydantic import BaseModel, Field, field_validator


class Channel(StrEnum):
    MOBILE = "MOBILE"
    WEB = "WEB"
    ATM = "ATM"
    POS = "POS"


class Decision(StrEnum):
    APPROVE = "APPROVE"
    REVIEW = "REVIEW"
    DECLINE = "DECLINE"

    @property
    def severity(self) -> int:
        return {"APPROVE": 0, "REVIEW": 1, "DECLINE": 2}[self.value]


class Transaction(BaseModel):
    transaction_id: str = Field(min_length=1, max_length=64)
    account_id: str = Field(min_length=1, max_length=64)
    amount: int = Field(gt=0, description="Amount in minor units (e.g. cents), never a float")
    currency: str = Field(pattern=r"^[A-Z]{3}$")
    channel: Channel
    merchant_category: str = Field(pattern=r"^\d{4}$", description="ISO 18245 MCC")
    country: str = Field(
        pattern=r"^[A-Z]{2}$", description="Country where the transaction happened"
    )
    home_country: str = Field(pattern=r"^[A-Z]{2}$", description="Account holder's home country")
    device_id: str = Field(min_length=1, max_length=128)
    timestamp: datetime

    @field_validator("timestamp")
    @classmethod
    def must_be_timezone_aware(cls, value: datetime) -> datetime:
        if value.tzinfo is None or value.utcoffset() is None:
            raise ValueError("timestamp must include a timezone offset")
        return value


class ScoreResponse(BaseModel):
    transaction_id: str
    score: float = Field(ge=0, le=1, description="Model fraud probability")
    decision: Decision
    reasons: list[str]
    model_version: str


class ModelInfo(BaseModel):
    version: str
    trained_at: str
    features: list[str]
    metrics: dict[str, float]
    review_threshold: float
    decline_threshold: float
