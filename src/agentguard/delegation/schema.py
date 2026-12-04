"""The delegation payload: exactly what a principal signs when granting an agent spending power."""

import datetime as dt
import secrets
from typing import Annotated, Literal, Self
from uuid import UUID

from pydantic import (
    AfterValidator,
    AwareDatetime,
    BaseModel,
    ConfigDict,
    Field,
    PlainSerializer,
    StrictInt,
    StringConstraints,
    model_validator,
)

from agentguard.core.canonical import canonical_json
from agentguard.core.crypto import CryptoError, b64url_decode, validate_public_key

MAX_MINOR_UNITS = 2**63 - 1  # largest value a PostgreSQL BIGINT can hold
NONCE_MIN_BYTES = 16
MAX_LIFETIME = dt.timedelta(days=365)

# Currencies we accept. All are ISO 4217 codes supported by Stripe test mode.
Currency = Literal["USD", "EUR", "GBP", "INR", "JPY", "CAD", "AUD", "CHF", "SGD"]

# What a delegation may be used for. The gateway compares a request's purpose to this exactly.
Purpose = Literal[
    "travel",
    "lodging",
    "meals",
    "software",
    "cloud_services",
    "office_supplies",
    "advertising",
]


def _check_public_key(value: str) -> str:
    try:
        validate_public_key(value)
    except CryptoError as exc:
        raise ValueError(str(exc)) from exc
    return value


def _check_nonce(value: str) -> str:
    try:
        raw = b64url_decode(value)
    except CryptoError as exc:
        raise ValueError(str(exc)) from exc
    if len(raw) < NONCE_MIN_BYTES:
        raise ValueError(f"nonce must encode at least {NONCE_MIN_BYTES} random bytes")
    return value


def _to_utc(value: dt.datetime) -> dt.datetime:
    if value.microsecond:
        raise ValueError("timestamps must have whole-second precision")
    return value.astimezone(dt.UTC)


def _check_unique(merchants: list[str]) -> list[str]:
    if len(set(merchants)) != len(merchants):
        raise ValueError("merchant_allowlist contains duplicates")
    return merchants


def _new_nonce() -> str:
    return secrets.token_urlsafe(NONCE_MIN_BYTES)


MinorUnits = Annotated[StrictInt, Field(ge=0, le=MAX_MINOR_UNITS)]
Merchant = Annotated[
    str,
    StringConstraints(
        max_length=253,
        pattern=r"^[a-z0-9]([a-z0-9-]*[a-z0-9])?(\.[a-z0-9]([a-z0-9-]*[a-z0-9])?)*$",
    ),
]
PublicKey = Annotated[str, AfterValidator(_check_public_key)]
Nonce = Annotated[str, AfterValidator(_check_nonce)]
Timestamp = Annotated[
    AwareDatetime,
    AfterValidator(_to_utc),
    PlainSerializer(lambda v: v.strftime("%Y-%m-%dT%H:%M:%SZ"), return_type=str, when_used="json"),
]


class DelegationPayload(BaseModel):
    """A principal's grant of spending power to one agent. Signed as canonical JSON."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    version: Literal[1] = 1
    principal_id: UUID
    agent_id: UUID
    agent_public_key: PublicKey
    spend_cap_minor: Annotated[MinorUnits, Field(gt=0)]
    currency: Currency
    period: Literal["day", "week", "month"]
    merchant_allowlist: Annotated[
        list[Merchant], Field(min_length=1, max_length=100), AfterValidator(_check_unique)
    ]
    purpose: Purpose
    approval_threshold_minor: MinorUnits
    not_before: Timestamp
    expires_at: Timestamp
    nonce: Nonce = Field(default_factory=_new_nonce)

    @model_validator(mode="after")
    def _check_cross_field_rules(self) -> Self:
        if self.approval_threshold_minor > self.spend_cap_minor:
            raise ValueError("approval_threshold_minor must not exceed spend_cap_minor")
        if self.expires_at <= self.not_before:
            raise ValueError("expires_at must be after not_before")
        if self.expires_at - self.not_before > MAX_LIFETIME:
            raise ValueError(f"a delegation may last at most {MAX_LIFETIME.days} days")
        return self

    def canonical_bytes(self) -> bytes:
        """The exact bytes the principal signs and the gateway verifies."""
        return canonical_json(self.model_dump(mode="json"))
