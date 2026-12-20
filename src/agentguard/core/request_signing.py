"""Signing and checking the HTTP requests an agent sends to the gateway.

The agent signs one line of text with its Ed25519 key:

    AGENTGUARD-REQUEST-V1|<agent id>|<METHOD>|<path?query>|<timestamp>|<nonce>|<sha256(body)>

and sends the pieces in headers. The gateway rebuilds the line from what it actually
received, so changing any part of the request breaks the signature. Every field is
validated so that none can contain `|`, which keeps the line unambiguous.

No I/O and no clock: callers pass `now`. Whether a nonce was seen before is checked by
the gateway against the database, not here.
"""

import datetime as dt
import hashlib
import re
import secrets
import uuid
from collections.abc import Mapping
from dataclasses import dataclass
from enum import StrEnum

from agentguard.core.crypto import CryptoError, b64url_decode, sign, verify

SCHEME = "AGENTGUARD-REQUEST-V1"
MAX_CLOCK_SKEW = dt.timedelta(seconds=60)
NONCE_MIN_BYTES = 16
NONCE_MAX_BYTES = 64
MAX_PATH_LENGTH = 2048
TIMESTAMP_FORMAT = "%Y-%m-%dT%H:%M:%SZ"

HEADER_AGENT_ID = "X-Agent-Id"
HEADER_TIMESTAMP = "X-Timestamp"
HEADER_NONCE = "X-Nonce"
HEADER_SIGNATURE = "X-Signature"

_METHOD = re.compile(r"[A-Z]{1,16}")
_PATH = re.compile(r"/[\x21-\x7b\x7d\x7e]*")  # printable ASCII, no space, no "|"
_TIMESTAMP = re.compile(r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z")


class Problem(StrEnum):
    """Why a signed request was refused."""

    MALFORMED = "MALFORMED"
    BAD_SIGNATURE = "BAD_SIGNATURE"
    STALE_TIMESTAMP = "STALE_TIMESTAMP"
    REPLAY = "REPLAY"  # raised by the gateway, which owns the record of used nonces


class RequestSignatureError(Exception):
    def __init__(self, problem: Problem, detail: str = "") -> None:
        super().__init__(f"{problem}: {detail}" if detail else str(problem))
        self.problem = problem


@dataclass(frozen=True)
class SignedHeaders:
    """The signing headers, checked for format but not yet for authenticity."""

    agent_id: uuid.UUID
    timestamp: dt.datetime
    nonce: str
    signature: str


@dataclass(frozen=True)
class VerifiedRequest:
    """A request whose signature and timestamp checked out. The nonce is still unchecked."""

    agent_id: uuid.UUID
    timestamp: dt.datetime
    nonce: str


def format_timestamp(moment: dt.datetime) -> str:
    """UTC, whole seconds, `Z` suffix: the only timestamp form the gateway accepts."""
    if moment.tzinfo is None:
        raise ValueError("timestamp must be timezone-aware")
    return moment.astimezone(dt.UTC).strftime(TIMESTAMP_FORMAT)


def new_nonce() -> str:
    return secrets.token_urlsafe(NONCE_MIN_BYTES)


def string_to_sign(
    agent_id: uuid.UUID, method: str, path: str, timestamp: str, nonce: str, body: bytes
) -> bytes:
    """The exact bytes the agent signs. Raises `RequestSignatureError` on any bad field."""
    if not _METHOD.fullmatch(method):
        raise RequestSignatureError(Problem.MALFORMED, "method must be uppercase letters")
    if len(path) > MAX_PATH_LENGTH or not _PATH.fullmatch(path):
        raise RequestSignatureError(Problem.MALFORMED, "path must be printable ASCII without |")
    parse_timestamp(timestamp)
    _check_nonce(nonce)
    body_hash = hashlib.sha256(body).hexdigest()
    fields = (SCHEME, str(agent_id), method, path, timestamp, nonce, body_hash)
    return "|".join(fields).encode("ascii")


def sign_request(
    agent_id: uuid.UUID,
    private_key: str,
    method: str,
    path: str,
    body: bytes,
    *,
    now: dt.datetime,
    nonce: str | None = None,
) -> dict[str, str]:
    """Agent side: return the headers to send with this request."""
    timestamp = format_timestamp(now)
    nonce = nonce or new_nonce()
    message = string_to_sign(agent_id, method, path, timestamp, nonce, body)
    return {
        HEADER_AGENT_ID: str(agent_id),
        HEADER_TIMESTAMP: timestamp,
        HEADER_NONCE: nonce,
        HEADER_SIGNATURE: sign(private_key, message),
    }


def parse_headers(headers: Mapping[str, str]) -> SignedHeaders:
    """Read the signing headers. Done first, so the gateway knows whose key to check with."""

    def required(name: str) -> str:
        value = headers.get(name)
        if not value:
            raise RequestSignatureError(Problem.MALFORMED, f"missing {name} header")
        return value

    agent_text = required(HEADER_AGENT_ID)
    try:
        agent_id = uuid.UUID(agent_text)
    except ValueError:
        raise RequestSignatureError(Problem.MALFORMED, f"{HEADER_AGENT_ID} is not a UUID") from None
    if str(agent_id) != agent_text:
        # One accepted spelling per id: lowercase with hyphens.
        raise RequestSignatureError(Problem.MALFORMED, f"{HEADER_AGENT_ID} is not canonical")

    timestamp = parse_timestamp(required(HEADER_TIMESTAMP))
    nonce = required(HEADER_NONCE)
    _check_nonce(nonce)
    return SignedHeaders(agent_id, timestamp, nonce, required(HEADER_SIGNATURE))


def verify_request(
    signed: SignedHeaders,
    public_key: str,
    method: str,
    path: str,
    body: bytes,
    *,
    now: dt.datetime,
) -> VerifiedRequest:
    """Gateway side: check the signature, then the timestamp window.

    The signature is checked first so that an unauthenticated caller learns nothing
    beyond "bad signature".
    """
    if now.tzinfo is None:
        raise ValueError("now must be timezone-aware")
    message = string_to_sign(
        signed.agent_id, method, path, format_timestamp(signed.timestamp), signed.nonce, body
    )
    if not verify(public_key, message, signed.signature):
        raise RequestSignatureError(Problem.BAD_SIGNATURE)
    if abs(now - signed.timestamp) > MAX_CLOCK_SKEW:
        raise RequestSignatureError(
            Problem.STALE_TIMESTAMP, f"timestamp must be within {MAX_CLOCK_SKEW} of server time"
        )
    return VerifiedRequest(signed.agent_id, signed.timestamp, signed.nonce)


def parse_timestamp(text: str) -> dt.datetime:
    """Read a timestamp in the one accepted form (see `format_timestamp`)."""
    if not _TIMESTAMP.fullmatch(text):
        raise RequestSignatureError(
            Problem.MALFORMED, "timestamp must look like 2026-01-31T09:00:00Z"
        )
    try:
        parsed = dt.datetime.strptime(text, TIMESTAMP_FORMAT)
    except ValueError:
        raise RequestSignatureError(Problem.MALFORMED, "timestamp is not a real date") from None
    return parsed.replace(tzinfo=dt.UTC)


def _check_nonce(nonce: str) -> None:
    try:
        raw = b64url_decode(nonce)
    except CryptoError:
        raise RequestSignatureError(Problem.MALFORMED, "nonce must be base64url") from None
    if not NONCE_MIN_BYTES <= len(raw) <= NONCE_MAX_BYTES:
        raise RequestSignatureError(
            Problem.MALFORMED, f"nonce must encode {NONCE_MIN_BYTES}-{NONCE_MAX_BYTES} bytes"
        )
