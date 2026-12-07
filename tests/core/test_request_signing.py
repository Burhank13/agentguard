"""Agent request signing: round trip, tampering, the time window and malformed headers."""

import datetime as dt
import hashlib
import uuid

import pytest

from agentguard.core.crypto import b64url_encode, generate_keypair
from agentguard.core.request_signing import (
    HEADER_AGENT_ID,
    HEADER_NONCE,
    HEADER_SIGNATURE,
    HEADER_TIMESTAMP,
    MAX_CLOCK_SKEW,
    Problem,
    RequestSignatureError,
    format_timestamp,
    parse_headers,
    sign_request,
    string_to_sign,
    verify_request,
)

KEYS = generate_keypair()
AGENT_ID = uuid.UUID("0b5e7c1e-8a52-4b0e-9a3c-6f1d2e3a4b5c")
NOW = dt.datetime(2026, 12, 7, 9, 30, tzinfo=dt.UTC)
METHOD, PATH, BODY = "POST", "/actions/pay", b'{"amount_minor":2000}'
NONCE = b64url_encode(bytes(range(16)))


def signed_headers(**overrides: object) -> dict[str, str]:
    args: dict[str, object] = {
        "agent_id": AGENT_ID,
        "private_key": KEYS.private_key,
        "method": METHOD,
        "path": PATH,
        "body": BODY,
        "now": NOW,
        "nonce": NONCE,
    } | overrides
    return sign_request(**args)  # type: ignore[arg-type]


def check(
    headers: dict[str, str],
    *,
    method: str = METHOD,
    path: str = PATH,
    body: bytes = BODY,
    now: dt.datetime = NOW,
    public_key: str = KEYS.public_key,
) -> None:
    verify_request(parse_headers(headers), public_key, method, path, body, now=now)


def problem_of(call: object) -> Problem:
    assert callable(call)
    with pytest.raises(RequestSignatureError) as caught:
        call()
    return caught.value.problem


# --- the happy path ----------------------------------------------------------------------


def test_signed_request_verifies() -> None:
    headers = signed_headers()
    verified = verify_request(parse_headers(headers), KEYS.public_key, METHOD, PATH, BODY, now=NOW)
    assert verified.agent_id == AGENT_ID
    assert verified.timestamp == NOW
    assert verified.nonce == NONCE


def test_string_to_sign_is_exactly_the_documented_line() -> None:
    line = string_to_sign(AGENT_ID, METHOD, PATH, "2026-12-07T09:30:00Z", NONCE, BODY)
    assert (
        line
        == (
            f"AGENTGUARD-REQUEST-V1|{AGENT_ID}|POST|/actions/pay|2026-12-07T09:30:00Z|{NONCE}|"
            f"{hashlib.sha256(BODY).hexdigest()}"
        ).encode()
    )


def test_empty_body_signs_the_hash_of_nothing() -> None:
    line = string_to_sign(AGENT_ID, "GET", "/delegations", "2026-12-07T09:30:00Z", NONCE, b"")
    assert line.endswith(b"|e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855")
    check(
        signed_headers(method="GET", path="/delegations", body=b""),
        method="GET",
        path="/delegations",
        body=b"",
    )


def test_each_call_gets_a_fresh_nonce() -> None:
    first = sign_request(AGENT_ID, KEYS.private_key, METHOD, PATH, BODY, now=NOW)
    second = sign_request(AGENT_ID, KEYS.private_key, METHOD, PATH, BODY, now=NOW)
    assert first[HEADER_NONCE] != second[HEADER_NONCE]


# --- tampering: anything changed after signing breaks the signature ----------------------


@pytest.mark.parametrize(
    "changes",
    [
        {"method": "PUT"},
        {"path": "/actions/refund"},
        {"path": "/actions/pay?merchant=shady.example"},  # the query string is signed too
        {"body": b'{"amount_minor":200000}'},
        {"body": BODY + b" "},
    ],
)
def test_changed_request_fails(changes: dict[str, object]) -> None:
    assert problem_of(lambda: check(signed_headers(), **changes)) is Problem.BAD_SIGNATURE  # type: ignore[arg-type]


@pytest.mark.parametrize(
    ("header", "value"),
    [
        (HEADER_AGENT_ID, str(uuid.UUID(int=1))),  # claim to be another agent
        (HEADER_TIMESTAMP, "2026-12-07T09:30:01Z"),  # still inside the window
        (HEADER_NONCE, b64url_encode(bytes(16))),  # fresh nonce to dodge replay checks
    ],
)
def test_changed_header_fails(header: str, value: str) -> None:
    headers = signed_headers() | {header: value}
    assert problem_of(lambda: check(headers)) is Problem.BAD_SIGNATURE


def test_wrong_key_fails() -> None:
    other = generate_keypair().public_key
    assert problem_of(lambda: check(signed_headers(), public_key=other)) is Problem.BAD_SIGNATURE


@pytest.mark.parametrize("signature", ["", "garbage!", b64url_encode(bytes(64)), "A" * 200])
def test_bad_signature_value_fails(signature: str) -> None:
    headers = signed_headers() | {HEADER_SIGNATURE: signature}
    expected = Problem.MALFORMED if signature == "" else Problem.BAD_SIGNATURE
    assert problem_of(lambda: check(headers)) is expected


# --- the time window ---------------------------------------------------------------------


@pytest.mark.parametrize("offset", [-MAX_CLOCK_SKEW, dt.timedelta(0), MAX_CLOCK_SKEW])
def test_timestamp_inside_window_is_accepted(offset: dt.timedelta) -> None:
    check(signed_headers(), now=NOW + offset)


@pytest.mark.parametrize("seconds", [-61, 61, 3600, -86_400])
def test_timestamp_outside_window_is_stale(seconds: int) -> None:
    later = NOW + dt.timedelta(seconds=seconds)
    assert problem_of(lambda: check(signed_headers(), now=later)) is Problem.STALE_TIMESTAMP


def test_signature_is_checked_before_the_clock() -> None:
    # A forged, stale request is reported as forged: the caller learns nothing else.
    headers = signed_headers() | {HEADER_SIGNATURE: b64url_encode(bytes(64))}
    much_later = NOW + dt.timedelta(days=1)
    assert problem_of(lambda: check(headers, now=much_later)) is Problem.BAD_SIGNATURE


def test_naive_now_is_a_programming_error() -> None:
    with pytest.raises(ValueError, match="timezone-aware"):
        check(signed_headers(), now=NOW.replace(tzinfo=None))


# --- malformed headers -------------------------------------------------------------------


@pytest.mark.parametrize(
    "missing", [HEADER_AGENT_ID, HEADER_TIMESTAMP, HEADER_NONCE, HEADER_SIGNATURE]
)
def test_missing_header_is_malformed(missing: str) -> None:
    headers = signed_headers()
    del headers[missing]
    assert problem_of(lambda: parse_headers(headers)) is Problem.MALFORMED


@pytest.mark.parametrize(
    ("header", "value"),
    [
        (HEADER_AGENT_ID, "agent-7"),
        (HEADER_AGENT_ID, str(AGENT_ID).upper()),
        (HEADER_AGENT_ID, AGENT_ID.hex),  # same id, no hyphens
        (HEADER_TIMESTAMP, "2026-12-07T09:30:00+00:00"),
        (HEADER_TIMESTAMP, "2026-12-07T09:30:00.123Z"),
        (HEADER_TIMESTAMP, "2026-12-07t09:30:00z"),
        (HEADER_TIMESTAMP, "1796635800"),
        (HEADER_TIMESTAMP, "2026-13-07T09:30:00Z"),
        (HEADER_TIMESTAMP, "2026-02-30T09:30:00Z"),
        (HEADER_NONCE, b64url_encode(bytes(15))),  # too short to be unguessable
        (HEADER_NONCE, b64url_encode(bytes(65))),  # too long to store
        (HEADER_NONCE, NONCE + "=="),  # padding
        (HEADER_NONCE, "nonce|with|pipes-0123456789"),
    ],
)
def test_bad_header_value_is_malformed(header: str, value: str) -> None:
    headers = signed_headers() | {header: value}
    assert problem_of(lambda: parse_headers(headers)) is Problem.MALFORMED


@pytest.mark.parametrize(
    ("method", "path"),
    [
        ("post", PATH),
        ("", PATH),
        ("PO|ST", PATH),
        (METHOD, "actions/pay"),  # no leading slash
        (METHOD, "/actions/pay|x"),  # would make the line ambiguous
        (METHOD, "/actions/pay x"),
        (METHOD, "/café"),  # non-ASCII must arrive percent-encoded
        (METHOD, "/" + "a" * 2048),
    ],
)
def test_unsignable_method_or_path_is_rejected(method: str, path: str) -> None:
    assert (
        problem_of(
            lambda: string_to_sign(AGENT_ID, method, path, "2026-12-07T09:30:00Z", NONCE, b"")
        )
        is Problem.MALFORMED
    )


# --- timestamps --------------------------------------------------------------------------


def test_format_timestamp_converts_to_utc_and_drops_microseconds() -> None:
    ist = dt.timezone(dt.timedelta(hours=5, minutes=30))
    moment = dt.datetime(2026, 12, 7, 15, 0, 0, 999_999, tzinfo=ist)
    assert format_timestamp(moment) == "2026-12-07T09:30:00Z"


def test_format_timestamp_refuses_naive_datetimes() -> None:
    with pytest.raises(ValueError, match="timezone-aware"):
        format_timestamp(dt.datetime(2026, 12, 7, 9, 30))
