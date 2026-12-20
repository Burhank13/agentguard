"""What goes into the audit log: event types, actors and the payload of each event.

Every event is recorded through a function here, so each event type always has the same
payload shape, and the verifier can rely on it. Each function appends inside the caller's
transaction (see `writer.append`).

Payloads hold ids, keys, hashes and decisions, never personal data: a principal's name is
not logged, so the log can be kept forever without keeping anyone's name in it.

Actors say who caused the event:
- `principal:<id>`  a principal, proven by their signature
- `agent:<id>`      an agent, proven by a signed request
- `operator`        the operator, through the API with the operator token
- `cli`             the operator, through the CLI (direct database access)
- `gateway`         the gateway itself, e.g. the outcome of a payment it made
"""

import datetime as dt
import hashlib
import uuid
from enum import StrEnum

from sqlalchemy.orm import Session

from agentguard.audit.writer import append
from agentguard.core.hashchain import format_timestamp
from agentguard.db.models import (
    ActionRequest,
    Agent,
    Alert,
    Approval,
    AuditAnchor,
    AuditLogEntry,
    Delegation,
    Principal,
)

CLI = "cli"
OPERATOR = "operator"  # the operator token on the API
DASHBOARD = "dashboard"  # the operator, logged in to the dashboard
GATEWAY = "gateway"


class EventType(StrEnum):
    PRINCIPAL_REGISTERED = "principal.registered"
    AGENT_REGISTERED = "agent.registered"
    AGENT_FROZEN = "agent.frozen"
    AGENT_UNFROZEN = "agent.unfrozen"
    ALERT_RAISED = "alert.raised"
    ANCHOR_PUBLISHED = "anchor.published"
    DELEGATION_ISSUED = "delegation.issued"
    DELEGATION_REVOKED = "delegation.revoked"
    ACTION_DECIDED = "action.decided"
    ACTION_APPROVED = "action.approved"
    ACTION_REJECTED = "action.rejected"
    ACTION_EXECUTED = "action.executed"
    ACTION_FAILED = "action.failed"
    ACTION_CANCELLED = "action.cancelled"
    ACTION_OUTCOME_UNKNOWN = "action.outcome_unknown"


def principal_actor(principal_id: uuid.UUID) -> str:
    return f"principal:{principal_id}"


def agent_actor(agent_id: uuid.UUID) -> str:
    return f"agent:{agent_id}"


def principal_registered(session: Session, principal: Principal, *, actor: str) -> AuditLogEntry:
    return append(
        session,
        EventType.PRINCIPAL_REGISTERED,
        actor,
        {"principal_id": str(principal.id), "public_key": principal.public_key},
    )


def agent_registered(session: Session, agent: Agent, *, actor: str) -> AuditLogEntry:
    return append(
        session,
        EventType.AGENT_REGISTERED,
        actor,
        {
            "agent_id": str(agent.id),
            "principal_id": str(agent.principal_id),
            "name": agent.name,
            "public_key": agent.public_key,
        },
    )


def agent_frozen(session: Session, agent: Agent, *, reason: str, actor: str) -> AuditLogEntry:
    if agent.status != "frozen" or agent.frozen_at is None or agent.freeze_id is None:
        raise ValueError(f"agent {agent.id} is not frozen")
    return append(
        session,
        EventType.AGENT_FROZEN,
        actor,
        {
            "agent_id": str(agent.id),
            "reason": reason,
            "frozen_at": format_timestamp(agent.frozen_at),
            "freeze_id": str(agent.freeze_id),
        },
    )


def agent_unfrozen(
    session: Session,
    agent: Agent,
    *,
    lifted: dt.datetime,
    unfrozen_at: dt.datetime,
    actor: str,
) -> AuditLogEntry:
    """`lifted` is the `frozen_at` of the freeze that just ended."""
    if agent.status != "active":
        raise ValueError(f"agent {agent.id} is not active")
    return append(
        session,
        EventType.AGENT_UNFROZEN,
        actor,
        {
            "agent_id": str(agent.id),
            "frozen_at": format_timestamp(lifted),
            "unfrozen_at": format_timestamp(unfrozen_at),
        },
    )


def alert_raised(session: Session, alert: Alert) -> AuditLogEntry:
    """Something the monitor flagged. Details hold ids, counts and merchants, never people."""
    return append(
        session,
        EventType.ALERT_RAISED,
        GATEWAY,
        {
            "alert_id": str(alert.id),
            "agent_id": str(alert.agent_id),
            "rule": alert.rule,
            "severity": alert.severity,
            "details": alert.details,
            "created_at": format_timestamp(alert.created_at),
            "freeze_id": str(alert.freeze_id) if alert.freeze_id else None,
        },
    )


def delegation_issued(session: Session, delegation: Delegation) -> AuditLogEntry:
    """The actor is always the principal: their signature is what made it valid."""
    return append(
        session,
        EventType.DELEGATION_ISSUED,
        principal_actor(delegation.principal_id),
        {
            "delegation_id": str(delegation.id),
            "principal_id": str(delegation.principal_id),
            "agent_id": str(delegation.agent_id),
            # The signed payload is in the delegations row; its hash here pins it down.
            "payload_sha256": hashlib.sha256(delegation.payload_json.encode("utf-8")).hexdigest(),
            "signature": delegation.signature,
        },
    )


def delegation_revoked(session: Session, delegation: Delegation, *, actor: str) -> AuditLogEntry:
    if delegation.revoked_at is None:
        raise ValueError("delegation is not revoked")
    return append(
        session,
        EventType.DELEGATION_REVOKED,
        actor,
        {
            "delegation_id": str(delegation.id),
            "revoked_at": format_timestamp(delegation.revoked_at),
        },
    )


def action_decided(session: Session, action: ActionRequest) -> AuditLogEntry:
    """The gateway's decision on an authenticated payment request."""
    return append(
        session,
        EventType.ACTION_DECIDED,
        agent_actor(action.agent_id),
        {
            "action_id": str(action.id),
            "agent_id": str(action.agent_id),
            "delegation_id": str(action.delegation_id) if action.delegation_id else None,
            "merchant": action.merchant,
            "amount_minor": action.amount_minor,
            "currency": action.currency,
            "purpose": action.purpose,
            "status": action.status,
            "reason": action.decision_reason,
        },
    )


def approval_recorded(session: Session, approval: Approval) -> AuditLogEntry:
    """A decision on a request that needed approval. The actor is whoever decided:
    a human, or the gateway when it rejected on its own (expired, failed re-check)."""
    if approval.decision == "approved":
        event = EventType.ACTION_APPROVED
    elif approval.decision == "rejected":
        event = EventType.ACTION_REJECTED
    else:
        raise ValueError(f"unknown decision {approval.decision!r}")
    return append(
        session,
        event,
        approval.decided_by,
        {
            "action_id": str(approval.action_request_id),
            "approval_id": str(approval.id),
            "reason": approval.reason,
            "decided_at": format_timestamp(approval.decided_at),
        },
    )


def action_paid(session: Session, action: ActionRequest) -> AuditLogEntry:
    """The payment provider's answer: executed or failed."""
    if action.status == "executed":
        event = EventType.ACTION_EXECUTED
    elif action.status == "failed":
        event = EventType.ACTION_FAILED
    else:
        raise ValueError(f"action {action.id} has no payment outcome (status {action.status})")
    return append(
        session,
        event,
        GATEWAY,
        {"action_id": str(action.id), "payment_ref": action.payment_ref},
    )


def action_cancelled(session: Session, action: ActionRequest, *, reason: str) -> AuditLogEntry:
    """The gateway released the hold instead of capturing it: no money was taken.

    `reason` is the check that failed just before the capture (e.g. the agent was frozen).
    """
    if action.status != "cancelled":
        raise ValueError(f"action {action.id} is not cancelled (status {action.status})")
    return append(
        session,
        EventType.ACTION_CANCELLED,
        GATEWAY,
        {"action_id": str(action.id), "payment_ref": action.payment_ref, "reason": reason},
    )


def action_outcome_unknown(session: Session, action: ActionRequest) -> AuditLogEntry:
    """The provider did not answer: the money may or may not have moved."""
    return append(session, EventType.ACTION_OUTCOME_UNKNOWN, GATEWAY, {"action_id": str(action.id)})


def anchor_published(session: Session, anchor: AuditAnchor) -> AuditLogEntry:
    """A Merkle root over entries from_seq..to_seq was published to a witness.

    This entry comes after to_seq, so it is covered by the next anchor, not this one.
    """
    return append(
        session,
        EventType.ANCHOR_PUBLISHED,
        GATEWAY,
        {
            "anchor_id": str(anchor.id),
            "from_seq": anchor.from_seq,
            "to_seq": anchor.to_seq,
            "merkle_root": anchor.merkle_root,
            "anchor_type": anchor.anchor_type,
            "anchor_ref": anchor.anchor_ref,
        },
    )
