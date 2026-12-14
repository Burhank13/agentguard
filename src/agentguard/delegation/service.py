"""Issue, verify and revoke delegations.

The principal's private key never reaches this module: the principal signs with
`sign_delegation()` on their own machine, and `issue()` receives only the payload and
signature. Functions here flush but never commit; the caller owns the transaction.

Issuing and revoking each append an audit event in that same transaction, so a permission
change and its record are committed together or not at all.
"""

import datetime as dt
import uuid
from dataclasses import dataclass
from enum import StrEnum
from typing import Any

from pydantic import ValidationError
from sqlalchemy import select
from sqlalchemy.orm import Session

from agentguard.audit import events
from agentguard.core.canonical import canonical_json
from agentguard.core.crypto import sign, verify
from agentguard.db.models import Agent, Delegation, Principal
from agentguard.delegation.schema import DelegationPayload


class Problem(StrEnum):
    """Why a delegation could not be issued, verified or revoked."""

    NOT_FOUND = "NOT_FOUND"
    PRINCIPAL_NOT_FOUND = "PRINCIPAL_NOT_FOUND"
    AGENT_NOT_FOUND = "AGENT_NOT_FOUND"
    AGENT_NOT_OWNED_BY_PRINCIPAL = "AGENT_NOT_OWNED_BY_PRINCIPAL"
    AGENT_KEY_MISMATCH = "AGENT_KEY_MISMATCH"
    BAD_SIGNATURE = "BAD_SIGNATURE"
    MALFORMED_PAYLOAD = "MALFORMED_PAYLOAD"
    PAYLOAD_MISMATCH = "PAYLOAD_MISMATCH"
    DUPLICATE = "DUPLICATE"
    NOT_YET_VALID = "NOT_YET_VALID"
    EXPIRED = "EXPIRED"
    REVOKED = "REVOKED"


class DelegationError(Exception):
    """Raised by `issue()` and `revoke()` when the request cannot be carried out."""

    def __init__(self, problem: Problem, detail: str = "") -> None:
        super().__init__(f"{problem}: {detail}" if detail else str(problem))
        self.problem = problem


@dataclass(frozen=True)
class VerificationResult:
    """Outcome of `verify()`. `payload` is set only when the delegation is valid."""

    delegation_id: uuid.UUID
    problem: Problem | None = None
    payload: DelegationPayload | None = None

    @property
    def ok(self) -> bool:
        return self.problem is None


def sign_delegation(payload: DelegationPayload, principal_private_key: str) -> str:
    """Sign a payload. Runs wherever the principal's private key lives, not on the gateway."""
    return sign(principal_private_key, payload.canonical_bytes())


def issue(
    session: Session,
    payload: DelegationPayload,
    signature: str,
    *,
    now: dt.datetime | None = None,
) -> Delegation:
    """Check a signed payload and store it as a new delegation."""
    now = now or _utcnow()

    principal = session.get(Principal, payload.principal_id)
    if principal is None:
        raise DelegationError(Problem.PRINCIPAL_NOT_FOUND, str(payload.principal_id))
    agent = session.get(Agent, payload.agent_id)
    if agent is None:
        raise DelegationError(Problem.AGENT_NOT_FOUND, str(payload.agent_id))
    if agent.principal_id != principal.id:
        raise DelegationError(Problem.AGENT_NOT_OWNED_BY_PRINCIPAL)
    if agent.public_key != payload.agent_public_key:
        raise DelegationError(Problem.AGENT_KEY_MISMATCH)

    signed_bytes = payload.canonical_bytes()
    if not verify(principal.public_key, signed_bytes, signature):
        raise DelegationError(Problem.BAD_SIGNATURE)
    if payload.expires_at <= now:
        raise DelegationError(Problem.EXPIRED, "delegation has already expired")
    if session.scalar(select(Delegation.id).where(Delegation.nonce == payload.nonce)):
        raise DelegationError(Problem.DUPLICATE, "a delegation with this nonce already exists")

    delegation = Delegation(
        payload_json=signed_bytes.decode("utf-8"),
        signature=signature,
        **_columns_from(payload),
    )
    session.add(delegation)
    session.flush()
    events.delegation_issued(session, delegation)
    return delegation


def verify_delegation(
    session: Session, delegation_id: uuid.UUID, *, now: dt.datetime | None = None
) -> VerificationResult:
    """Decide whether a stored delegation is currently valid.

    Checks, in order: it exists; the principal's signature over the stored payload is
    valid; the payload parses; the queryable columns match the signed payload; it is not
    revoked; `now` is inside its time window; the agent's registered key still matches.
    Nothing from the payload is trusted until the signature has been checked.
    """
    now = now or _utcnow()

    def fail(problem: Problem) -> VerificationResult:
        return VerificationResult(delegation_id=delegation_id, problem=problem)

    delegation = session.get(Delegation, delegation_id)
    if delegation is None:
        return fail(Problem.NOT_FOUND)

    principal = session.get(Principal, delegation.principal_id)
    signed_bytes = delegation.payload_json.encode("utf-8")
    if principal is None or not verify(principal.public_key, signed_bytes, delegation.signature):
        return fail(Problem.BAD_SIGNATURE)

    try:
        payload = DelegationPayload.model_validate_json(signed_bytes)
    except ValidationError:
        return fail(Problem.MALFORMED_PAYLOAD)
    if _columns_from(payload) != _columns_of(delegation):
        return fail(Problem.PAYLOAD_MISMATCH)

    if delegation.revoked_at is not None:
        return fail(Problem.REVOKED)
    if now < payload.not_before:
        return fail(Problem.NOT_YET_VALID)
    if now >= payload.expires_at:
        return fail(Problem.EXPIRED)

    agent = session.get(Agent, payload.agent_id)
    if agent is None or agent.public_key != payload.agent_public_key:
        return fail(Problem.AGENT_KEY_MISMATCH)

    return VerificationResult(delegation_id=delegation_id, payload=payload)


def revoke(
    session: Session, delegation_id: uuid.UUID, *, actor: str, now: dt.datetime | None = None
) -> Delegation:
    """Mark a delegation as revoked. The row is kept; revocation is permanent.

    `actor` is who asked for it (see `agentguard.audit.events`); the caller has checked
    their right to, e.g. the principal's revocation signature or the operator token.
    """
    delegation = session.scalar(
        select(Delegation).where(Delegation.id == delegation_id).with_for_update()
    )
    if delegation is None:
        raise DelegationError(Problem.NOT_FOUND, str(delegation_id))
    if delegation.revoked_at is not None:
        raise DelegationError(Problem.REVOKED, "delegation is already revoked")
    delegation.revoked_at = now or _utcnow()
    session.flush()
    # After the row lock above: the audit lock is always taken last (see audit.writer).
    events.delegation_revoked(session, delegation, actor=actor)
    return delegation


def revocation_bytes(delegation_id: uuid.UUID) -> bytes:
    """What a principal signs to revoke one delegation. Naming the id stops reuse elsewhere."""
    return canonical_json({"action": "revoke_delegation", "delegation_id": str(delegation_id)})


def sign_revocation(delegation_id: uuid.UUID, principal_private_key: str) -> str:
    """Sign a revocation. Runs wherever the principal's private key lives."""
    return sign(principal_private_key, revocation_bytes(delegation_id))


def check_revocation_signature(
    session: Session, delegation_id: uuid.UUID, signature: str
) -> Delegation:
    """Raise unless `signature` is the delegating principal's signature of this revocation."""
    delegation = session.get(Delegation, delegation_id)
    if delegation is None:
        raise DelegationError(Problem.NOT_FOUND, str(delegation_id))
    principal = session.get(Principal, delegation.principal_id)
    message = revocation_bytes(delegation_id)
    if principal is None or not verify(principal.public_key, message, signature):
        raise DelegationError(Problem.BAD_SIGNATURE, "revocation not signed by the principal")
    return delegation


_COPIED_FIELDS = (
    "principal_id",
    "agent_id",
    "nonce",
    "spend_cap_minor",
    "currency",
    "period",
    "merchant_allowlist",
    "purpose",
    "approval_threshold_minor",
    "not_before",
    "expires_at",
)


def columns_match_payload(delegation: Delegation) -> bool:
    """True if the row's queryable columns equal its stored signed payload (which must parse).

    Does not check the signature; `verify_delegation()` does the full check.
    """
    try:
        payload = DelegationPayload.model_validate_json(delegation.payload_json)
    except ValidationError:
        return False
    return _columns_from(payload) == _columns_of(delegation)


def _columns_from(payload: DelegationPayload) -> dict[str, Any]:
    """The column values a delegation row must have for this payload."""
    return {name: getattr(payload, name) for name in _COPIED_FIELDS}


def _columns_of(delegation: Delegation) -> dict[str, Any]:
    return {name: getattr(delegation, name) for name in _COPIED_FIELDS}


def _utcnow() -> dt.datetime:
    return dt.datetime.now(dt.UTC)
