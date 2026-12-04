import datetime as dt
from typing import Any, get_args
from uuid import UUID

import pytest
from pydantic import ValidationError

from agentguard.core.crypto import b64url_encode, generate_keypair, sign, verify
from agentguard.delegation.schema import MAX_LIFETIME, Currency, DelegationPayload, Purpose

PRINCIPAL_ID = UUID("11111111-1111-4111-8111-111111111111")
AGENT_ID = UUID("22222222-2222-4222-8222-222222222222")
AGENT_KEY = generate_keypair().public_key
NONCE = b64url_encode(b"\x07" * 16)
START = dt.datetime(2026, 11, 1, 9, 0, 0, tzinfo=dt.UTC)
END = dt.datetime(2026, 12, 1, 9, 0, 0, tzinfo=dt.UTC)


def fields(**overrides: Any) -> dict[str, Any]:
    base: dict[str, Any] = {
        "principal_id": PRINCIPAL_ID,
        "agent_id": AGENT_ID,
        "agent_public_key": AGENT_KEY,
        "spend_cap_minor": 50_000,
        "currency": "USD",
        "period": "month",
        "merchant_allowlist": ["rail.example", "hotel.example"],
        "purpose": "travel",
        "approval_threshold_minor": 10_000,
        "not_before": START,
        "expires_at": END,
        "nonce": NONCE,
    }
    base.update(overrides)
    return base


def make(**overrides: Any) -> DelegationPayload:
    return DelegationPayload(**fields(**overrides))


def rejected_fields(**overrides: Any) -> set[Any]:
    """Build a payload that must fail, and return the names of the fields that failed."""
    with pytest.raises(ValidationError) as excinfo:
        make(**overrides)
    return {error["loc"][0] if error["loc"] else None for error in excinfo.value.errors()}


# --- valid payloads and canonical form -------------------------------------


def test_valid_payload() -> None:
    payload = make()
    assert payload.version == 1
    assert payload.spend_cap_minor == 50_000


def test_nonce_is_generated_when_omitted_and_unique() -> None:
    data = fields()
    del data["nonce"]
    first, second = DelegationPayload(**data), DelegationPayload(**data)
    assert first.nonce != second.nonce
    assert first.canonical_bytes() != second.canonical_bytes()


def test_canonical_bytes_exact_form() -> None:
    expected = (
        '{"agent_id":"22222222-2222-4222-8222-222222222222",'
        f'"agent_public_key":"{AGENT_KEY}",'
        '"approval_threshold_minor":10000,'
        '"currency":"USD",'
        '"expires_at":"2026-12-01T09:00:00Z",'
        '"merchant_allowlist":["rail.example","hotel.example"],'
        f'"nonce":"{NONCE}",'
        '"not_before":"2026-11-01T09:00:00Z",'
        '"period":"month",'
        '"principal_id":"11111111-1111-4111-8111-111111111111",'
        '"purpose":"travel",'
        '"spend_cap_minor":50000,'
        '"version":1}'
    ).encode()
    assert make().canonical_bytes() == expected


def test_canonical_round_trip() -> None:
    payload = make()
    parsed = DelegationPayload.model_validate_json(payload.canonical_bytes())
    assert parsed == payload
    assert parsed.canonical_bytes() == payload.canonical_bytes()


def test_timestamps_are_converted_to_utc() -> None:
    india = dt.timezone(dt.timedelta(hours=5, minutes=30))
    payload = make(not_before=dt.datetime(2026, 11, 1, 14, 30, tzinfo=india))
    assert payload.not_before == START
    assert b'"not_before":"2026-11-01T09:00:00Z"' in payload.canonical_bytes()


def test_iso_strings_are_accepted_for_timestamps_and_ids() -> None:
    payload = make(
        principal_id=str(PRINCIPAL_ID),
        not_before="2026-11-01T09:00:00Z",
        expires_at="2026-12-01T09:00:00+00:00",
    )
    assert payload == make()


def test_signature_breaks_when_payload_changes() -> None:
    principal = generate_keypair()
    payload = make()
    signature = sign(principal.private_key, payload.canonical_bytes())
    tampered = make(spend_cap_minor=5_000_000)
    assert verify(principal.public_key, payload.canonical_bytes(), signature)
    assert not verify(principal.public_key, tampered.canonical_bytes(), signature)


# --- structure ---------------------------------------------------------------


def test_payload_is_immutable() -> None:
    payload = make()
    with pytest.raises(ValidationError):
        payload.spend_cap_minor = 1  # type: ignore[misc]


def test_unknown_fields_are_rejected() -> None:
    assert rejected_fields(is_admin=True) == {"is_admin"}


def test_missing_field_is_rejected() -> None:
    data = fields()
    del data["purpose"]
    with pytest.raises(ValidationError, match="purpose"):
        DelegationPayload(**data)


def test_unsupported_version_is_rejected() -> None:
    assert rejected_fields(version=2) == {"version"}


# --- money -------------------------------------------------------------------


@pytest.mark.parametrize(
    "value",
    ["50000", 500.0, 500.5, True, 0, -1, 2**63],
    ids=["string", "whole-float", "float", "bool", "zero", "negative", "too-large"],
)
def test_bad_spend_cap_is_rejected(value: Any) -> None:
    assert rejected_fields(spend_cap_minor=value) == {"spend_cap_minor"}


@pytest.mark.parametrize("value", ["100", 1.0, -1], ids=["string", "float", "negative"])
def test_bad_approval_threshold_is_rejected(value: Any) -> None:
    assert rejected_fields(approval_threshold_minor=value) == {"approval_threshold_minor"}


def test_threshold_may_be_zero_or_equal_to_cap() -> None:
    make(approval_threshold_minor=0)
    make(approval_threshold_minor=50_000)


def test_threshold_above_cap_is_rejected() -> None:
    with pytest.raises(ValidationError, match="must not exceed spend_cap_minor"):
        make(approval_threshold_minor=50_001)


@pytest.mark.parametrize("value", get_args(Currency))
def test_every_supported_currency_is_accepted(value: str) -> None:
    assert make(currency=value).currency == value


@pytest.mark.parametrize("value", ["ABC", "XYZ", "usd", "US", "USDX", "U5D", ""])
def test_bad_or_unsupported_currency_is_rejected(value: str) -> None:
    assert rejected_fields(currency=value) == {"currency"}


def test_bad_period_is_rejected() -> None:
    assert rejected_fields(period="year") == {"period"}


# --- merchants and purpose -----------------------------------------------------


def test_valid_merchant_forms() -> None:
    make(merchant_allowlist=["api.rail-co.example", "x", "shop1.example"])


@pytest.mark.parametrize(
    "allowlist",
    [
        [],
        ["rail.example", "rail.example"],
        ["Rail.example"],
        ["rail example"],
        ["-rail.example"],
        ["rail-.example"],
        ["rail..example"],
        ["rail.example/path"],
        [f"m{i}.example" for i in range(101)],
    ],
    ids=[
        "empty",
        "duplicate",
        "uppercase",
        "space",
        "leading-hyphen",
        "trailing-hyphen",
        "empty-label",
        "path",
        "too-many",
    ],
)
def test_bad_merchant_allowlist_is_rejected(allowlist: list[str]) -> None:
    assert rejected_fields(merchant_allowlist=allowlist) == {"merchant_allowlist"}


@pytest.mark.parametrize("value", get_args(Purpose))
def test_every_purpose_category_is_accepted(value: str) -> None:
    assert make(purpose=value).purpose == value


@pytest.mark.parametrize(
    "value",
    ["", "business travel", "Travel", "gift_cards"],
    ids=["empty", "free-text", "wrong-case", "unknown-category"],
)
def test_bad_purpose_is_rejected(value: str) -> None:
    assert rejected_fields(purpose=value) == {"purpose"}


# --- keys and nonce ------------------------------------------------------------


@pytest.mark.parametrize(
    "value",
    ["", "not-a-key!", b64url_encode(b"\x01" * 31)],
    ids=["empty", "bad-characters", "wrong-length"],
)
def test_bad_agent_public_key_is_rejected(value: str) -> None:
    assert rejected_fields(agent_public_key=value) == {"agent_public_key"}


@pytest.mark.parametrize(
    "value",
    ["", "short", b64url_encode(b"\x01" * 15), "has spaces in it at all"],
    ids=["empty", "too-short", "15-bytes", "bad-characters"],
)
def test_bad_nonce_is_rejected(value: str) -> None:
    assert rejected_fields(nonce=value) == {"nonce"}


# --- time window ---------------------------------------------------------------


def test_naive_timestamp_is_rejected() -> None:
    assert rejected_fields(not_before=dt.datetime(2026, 11, 1, 9, 0)) == {"not_before"}


def test_sub_second_timestamp_is_rejected() -> None:
    assert rejected_fields(expires_at=END.replace(microsecond=500)) == {"expires_at"}


@pytest.mark.parametrize("expires_at", [START, START - dt.timedelta(seconds=1)])
def test_expiry_must_be_after_start(expires_at: dt.datetime) -> None:
    with pytest.raises(ValidationError, match="expires_at must be after not_before"):
        make(expires_at=expires_at)


def test_lifetime_of_exactly_the_maximum_is_allowed() -> None:
    make(expires_at=START + MAX_LIFETIME)


def test_lifetime_over_the_maximum_is_rejected() -> None:
    with pytest.raises(ValidationError, match="may last at most 365 days"):
        make(expires_at=START + MAX_LIFETIME + dt.timedelta(seconds=1))
