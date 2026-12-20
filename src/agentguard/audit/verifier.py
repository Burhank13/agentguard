"""Checking the audit log, and checking the database against it.

Two questions:

1. Is the log intact? Every entry's hashes are recomputed and every link is followed
   (`core.hashchain.verify_chain`). The first broken seq is reported, with the reason.
2. Does the database still say what the log says? Each principal, agent, delegation,
   payment request, approval decision and alert is compared with the events that recorded it.
   A public key that differs from its registration, an agent unfrozen without an event,
   a delegation whose payload changed or
   whose revocation was undone, a payment whose amount or outcome changed, an approval
   whose decider changed, a row with no event, an event with no row: each is reported as
   a finding.

The cross-check only runs on an intact log: events after a break cannot be trusted, so
comparing against them would only produce noise.

3. Given an anchor (a witness), is the log still the one that was anchored? See
   `anchoring.check`. This is what catches someone who rewrites rows *and* rebuilds the
   whole log to match, which the first two checks cannot see.
"""

import hashlib
import json
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from enum import StrEnum
from typing import Any

from sqlalchemy import Engine, select
from sqlalchemy.orm import Session

from agentguard.anchoring.base import Anchor
from agentguard.anchoring.check import AnchorCheck, check_anchors
from agentguard.audit.events import EventType
from agentguard.core.hashchain import AuditEntry, ChainResult, format_timestamp, verify_chain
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
from agentguard.delegation.service import columns_match_payload

READ_BATCH = 1_000  # log entries fetched from the database at a time


class FindingKind(StrEnum):
    NOT_LOGGED = "NOT_LOGGED"  # a row (or a revocation) with no event recording it
    ROW_MISSING = "ROW_MISSING"  # an event whose row is gone
    KEY_CHANGED = "KEY_CHANGED"  # a public key differs from the one registered
    ROW_CHANGED = "ROW_CHANGED"  # other fields differ from what was logged
    REVOCATION_UNDONE = "REVOCATION_UNDONE"  # logged as revoked, row says it is not


@dataclass(frozen=True)
class Finding:
    kind: FindingKind
    subject: str  # e.g. "agent:<id>"
    seq: int | None  # the log entry the row was compared with, if there is one
    detail: str


@dataclass(frozen=True)
class AuditReport:
    chain: ChainResult
    cross_checked: bool  # False when the chain is broken
    findings: tuple[Finding, ...] = ()
    anchors: AnchorCheck | None = None  # None when no anchor was given

    @property
    def ok(self) -> bool:
        anchors_ok = self.anchors is None or self.anchors.ok
        return self.chain.ok and not self.findings and anchors_ok


@dataclass(frozen=True)
class _Event:
    seq: int
    actor: str
    payload: dict[str, Any]


class _Events:
    """The events the cross-check needs, keyed by the id they are about."""

    def __init__(self) -> None:
        self.by_type: dict[str, dict[str, _Event]] = {t: {} for t in EventType}

    def record(self, entry: AuditEntry) -> None:
        """Note an event. Runs before the chain check reaches this entry, so it must not
        trust it: anything unreadable is skipped, and the chain check reports it."""
        if entry.event_type not in self.by_type:
            return
        try:
            payload = json.loads(entry.payload_json)
            subject_id = payload[_SUBJECT_FIELD[EventType(entry.event_type)]]
            self.by_type[entry.event_type][subject_id] = _Event(entry.seq, entry.actor, payload)
        except (ValueError, KeyError, TypeError):
            return

    def get(self, event_type: EventType, subject_id: str) -> _Event | None:
        return self.by_type[event_type].get(subject_id)

    def pop(self, event_type: EventType, subject_id: str) -> _Event | None:
        return self.by_type[event_type].pop(subject_id, None)


_SUBJECT_FIELD = {
    EventType.PRINCIPAL_REGISTERED: "principal_id",
    EventType.AGENT_REGISTERED: "agent_id",
    EventType.AGENT_FROZEN: "agent_id",
    EventType.AGENT_UNFROZEN: "agent_id",
    EventType.ALERT_RAISED: "alert_id",
    EventType.ANCHOR_PUBLISHED: "anchor_id",
    EventType.DELEGATION_ISSUED: "delegation_id",
    EventType.DELEGATION_REVOKED: "delegation_id",
    EventType.ACTION_DECIDED: "action_id",
    EventType.ACTION_APPROVED: "action_id",
    EventType.ACTION_REJECTED: "action_id",
    EventType.ACTION_EXECUTED: "action_id",
    EventType.ACTION_FAILED: "action_id",
    EventType.ACTION_CANCELLED: "action_id",
    EventType.ACTION_OUTCOME_UNKNOWN: "action_id",
}


def verify_database(engine: Engine, anchor: Anchor | None = None) -> AuditReport:
    """`verify_log` in one read-only snapshot, so the log and the rows are seen at one moment.

    Without the snapshot, a principal registered between reading the log and reading the
    principals would look like a row with no event.
    """
    snapshot = engine.execution_options(isolation_level="REPEATABLE READ", postgresql_readonly=True)
    with Session(snapshot) as session, session.begin():
        return verify_log(session, anchor)


def verify_log(session: Session, anchor: Anchor | None = None) -> AuditReport:
    """Verify the chain, cross-check the database against it and, given an anchor, check
    the log against the witness.

    The anchor check runs even when the chain is broken: which anchored ranges no longer
    match is useful to know either way.
    """
    events = _Events()

    rows = session.scalars(
        select(AuditLogEntry).order_by(AuditLogEntry.seq).execution_options(yield_per=READ_BATCH)
    )

    def entries() -> Iterator[AuditEntry]:
        """Stream the log in batches, noting each event on the way past."""
        for row in rows:
            entry = row.to_entry()
            events.record(entry)
            yield entry

    try:
        chain = verify_chain(entries())
    finally:
        # The chain check stops reading at a break. Close the stream now rather than
        # leaving its server-side cursor open until garbage collection.
        rows.close()
    anchors = check_anchors(session, anchor) if anchor is not None else None
    if not chain.ok:
        # The noted events are not trusted.
        return AuditReport(chain, cross_checked=False, anchors=anchors)

    findings: list[Finding] = []
    for check in _CHECKS:
        findings.extend(check(session, events))
    return AuditReport(chain, cross_checked=True, findings=tuple(findings), anchors=anchors)


# --- cross-checks: one per table ---------------------------------------------------------


def _check_principals(session: Session, events: _Events) -> Iterator[Finding]:
    for principal in session.scalars(select(Principal)):
        subject = f"principal:{principal.id}"
        logged = events.pop(EventType.PRINCIPAL_REGISTERED, str(principal.id))
        if logged is None:
            yield Finding(FindingKind.NOT_LOGGED, subject, None, "no registration event")
        elif logged.payload["public_key"] != principal.public_key:
            yield Finding(
                FindingKind.KEY_CHANGED, subject, logged.seq, "public key differs from registration"
            )
    yield from _missing(events, EventType.PRINCIPAL_REGISTERED, "principal")


def _check_agents(session: Session, events: _Events) -> Iterator[Finding]:
    for agent in session.scalars(select(Agent)):
        subject = f"agent:{agent.id}"
        logged = events.pop(EventType.AGENT_REGISTERED, str(agent.id))
        if logged is None:
            yield Finding(FindingKind.NOT_LOGGED, subject, None, "no registration event")
            continue
        if logged.payload["public_key"] != agent.public_key:
            yield Finding(
                FindingKind.KEY_CHANGED, subject, logged.seq, "public key differs from registration"
            )
        changed = _differences(
            logged.payload, {"principal_id": str(agent.principal_id), "name": agent.name}
        )
        if changed:
            yield Finding(FindingKind.ROW_CHANGED, subject, logged.seq, changed)
        yield from _check_freeze(agent, events)
    for event_type in (
        EventType.AGENT_REGISTERED,
        EventType.AGENT_FROZEN,
        EventType.AGENT_UNFROZEN,
    ):
        yield from _missing(events, event_type, "agent")


def _check_freeze(agent: Agent, events: _Events) -> Iterator[Finding]:
    """The agent's status against its latest freeze or unfreeze (by seq), if any."""
    subject = f"agent:{agent.id}"
    logged = [
        (event.seq, event_type, event)
        for event_type in (EventType.AGENT_FROZEN, EventType.AGENT_UNFROZEN)
        if (event := events.pop(event_type, str(agent.id))) is not None
    ]
    current = {
        "status": agent.status,
        "frozen_at": format_timestamp(agent.frozen_at) if agent.frozen_at else None,
        "freeze_id": str(agent.freeze_id) if agent.freeze_id else None,
    }
    if not logged:
        if agent.status != "active" or agent.frozen_at is not None:
            yield Finding(FindingKind.NOT_LOGGED, subject, None, "freeze has no event")
        return
    seq, event_type, latest = max(logged, key=lambda item: item[0])
    expected: dict[str, Any] = {"status": "active", "frozen_at": None, "freeze_id": None}
    if event_type is EventType.AGENT_FROZEN:
        expected = {
            "status": "frozen",
            "frozen_at": latest.payload["frozen_at"],
            # None for freezes logged before freeze_id existed (migration 0011).
            "freeze_id": latest.payload.get("freeze_id"),
        }
    if changed := _differences(expected, current):
        yield Finding(FindingKind.ROW_CHANGED, subject, seq, changed)


def _check_delegations(session: Session, events: _Events) -> Iterator[Finding]:
    for delegation in session.scalars(select(Delegation)):
        subject = f"delegation:{delegation.id}"
        issued = events.pop(EventType.DELEGATION_ISSUED, str(delegation.id))
        if issued is None:
            yield Finding(FindingKind.NOT_LOGGED, subject, None, "no issue event")
        else:
            changed = _differences(
                issued.payload,
                {
                    "principal_id": str(delegation.principal_id),
                    "agent_id": str(delegation.agent_id),
                    "payload_sha256": _sha256(delegation.payload_json),
                    "signature": delegation.signature,
                },
            )
            if changed:
                yield Finding(FindingKind.ROW_CHANGED, subject, issued.seq, changed)
            elif not columns_match_payload(delegation):
                yield Finding(
                    FindingKind.ROW_CHANGED,
                    subject,
                    issued.seq,
                    "columns differ from the signed payload",
                )

        revoked = events.pop(EventType.DELEGATION_REVOKED, str(delegation.id))
        if revoked is not None and delegation.revoked_at is None:
            yield Finding(FindingKind.REVOCATION_UNDONE, subject, revoked.seq, "logged as revoked")
        elif revoked is not None and delegation.revoked_at is not None:
            if revoked.payload["revoked_at"] != format_timestamp(delegation.revoked_at):
                yield Finding(
                    FindingKind.ROW_CHANGED, subject, revoked.seq, "revoked_at differs from log"
                )
        elif revoked is None and delegation.revoked_at is not None:
            yield Finding(FindingKind.NOT_LOGGED, subject, None, "revocation has no event")
    yield from _missing(events, EventType.DELEGATION_ISSUED, "delegation")
    yield from _missing(events, EventType.DELEGATION_REVOKED, "delegation")


_DECISIONS = {
    EventType.ACTION_APPROVED: "approved",
    EventType.ACTION_REJECTED: "rejected",
}
_OUTCOMES = {
    EventType.ACTION_EXECUTED: "executed",
    EventType.ACTION_FAILED: "failed",
    EventType.ACTION_CANCELLED: "cancelled",  # the released hold's ref, like a payment's
}


def _check_approvals(session: Session, events: _Events) -> Iterator[Finding]:
    """Each approvals row against its event. Reads the events without using them up:
    `_check_actions` needs them too, for the request's status."""
    rows = {str(row.action_request_id): row for row in session.scalars(select(Approval))}
    for action_id, approval in sorted(rows.items()):
        subject = f"approval:{approval.id}"
        logged_as = {
            decision: event
            for event_type, decision in _DECISIONS.items()
            if (event := events.get(event_type, action_id)) is not None
        }
        logged = logged_as.get(approval.decision)
        if logged is None:
            yield Finding(FindingKind.NOT_LOGGED, subject, None, f"no {approval.decision} event")
            continue
        changed = _differences(
            logged.payload | {"decided_by": logged.actor},
            {
                "approval_id": str(approval.id),
                "decided_by": approval.decided_by,
                "reason": approval.reason,
                "decided_at": format_timestamp(approval.decided_at),
            },
        )
        if changed:
            yield Finding(FindingKind.ROW_CHANGED, subject, logged.seq, changed)
    for event_type in _DECISIONS:
        for action_id, event in sorted(events.by_type[event_type].items()):
            if action_id not in rows:
                yield Finding(
                    FindingKind.ROW_MISSING,
                    f"approval:{event.payload.get('approval_id')}",
                    event.seq,
                    f"{event_type} has no row",
                )


def _check_actions(session: Session, events: _Events) -> Iterator[Finding]:
    for action in session.scalars(select(ActionRequest)):
        subject = f"action:{action.id}"
        decided = events.pop(EventType.ACTION_DECIDED, str(action.id))
        if decided is None:
            yield Finding(FindingKind.NOT_LOGGED, subject, None, "no decision event")
            continue
        expected: dict[str, Any] = {
            "agent_id": str(action.agent_id),
            "delegation_id": str(action.delegation_id) if action.delegation_id else None,
            "merchant": action.merchant,
            "amount_minor": action.amount_minor,
            "currency": action.currency,
            "purpose": action.purpose,
            "reason": action.decision_reason,
        }
        # What the log says now, latest event winning: the decision, then an approval
        # decision if there is one, then the payment outcome if there is one.
        # An unknown outcome leaves the status ("allowed" / "approved") as it was.
        events.pop(EventType.ACTION_OUTCOME_UNKNOWN, str(action.id))
        logged = decided.payload | {"payment_ref": None}
        last_seq = decided.seq
        for event_type, decision_status in _DECISIONS.items():
            approval = events.pop(event_type, str(action.id))
            if approval is not None:
                logged |= {"status": decision_status}
                last_seq = approval.seq
        for event_type, outcome_status in _OUTCOMES.items():
            outcome = events.pop(event_type, str(action.id))
            if outcome is not None:
                logged |= {"status": outcome_status, "payment_ref": outcome.payload["payment_ref"]}
                last_seq = outcome.seq
        changed = _differences(
            logged, expected | {"status": action.status, "payment_ref": action.payment_ref}
        )
        if changed:
            yield Finding(FindingKind.ROW_CHANGED, subject, last_seq, changed)
    for event_type in (
        EventType.ACTION_DECIDED,
        *_DECISIONS,
        *_OUTCOMES,
        EventType.ACTION_OUTCOME_UNKNOWN,
    ):
        yield from _missing(events, event_type, "action")


def _check_alerts(session: Session, events: _Events) -> Iterator[Finding]:
    """A softened alert (severity lowered, details edited) would hide why an agent froze."""
    for alert in session.scalars(select(Alert)):
        subject = f"alert:{alert.id}"
        logged = events.pop(EventType.ALERT_RAISED, str(alert.id))
        if logged is None:
            yield Finding(FindingKind.NOT_LOGGED, subject, None, "no alert.raised event")
            continue
        changed = _differences(
            logged.payload,
            {
                "agent_id": str(alert.agent_id),
                "rule": alert.rule,
                "severity": alert.severity,
                "details": alert.details,
                "created_at": format_timestamp(alert.created_at),
                # Moving an alert onto another freeze would change what the principal is
                # shown as its cause. (Absent from events before 0011: read as None.)
                "freeze_id": str(alert.freeze_id) if alert.freeze_id else None,
            },
        )
        if changed:
            yield Finding(FindingKind.ROW_CHANGED, subject, logged.seq, changed)
    yield from _missing(events, EventType.ALERT_RAISED, "alert")


def _check_anchors(session: Session, events: _Events) -> Iterator[Finding]:
    """Our anchors rows against their events. (Against the witness: `anchoring.check`.)"""
    for anchor in session.scalars(select(AuditAnchor)):
        subject = f"anchor:{anchor.id}"
        logged = events.pop(EventType.ANCHOR_PUBLISHED, str(anchor.id))
        if logged is None:
            yield Finding(FindingKind.NOT_LOGGED, subject, None, "no anchor.published event")
            continue
        changed = _differences(
            logged.payload,
            {
                "from_seq": anchor.from_seq,
                "to_seq": anchor.to_seq,
                "merkle_root": anchor.merkle_root,
                "anchor_type": anchor.anchor_type,
                "anchor_ref": anchor.anchor_ref,
            },
        )
        if changed:
            yield Finding(FindingKind.ROW_CHANGED, subject, logged.seq, changed)
    yield from _missing(events, EventType.ANCHOR_PUBLISHED, "anchor")


_CHECKS: tuple[Callable[[Session, _Events], Iterator[Finding]], ...] = (
    _check_principals,
    _check_agents,
    _check_delegations,
    _check_approvals,  # before _check_actions, which uses up the decision events
    _check_actions,
    _check_alerts,
    _check_anchors,
)


def _missing(events: _Events, event_type: EventType, kind: str) -> Iterator[Finding]:
    """Events left over after every row was matched: their rows are gone."""
    for subject_id, event in sorted(events.by_type[event_type].items()):
        yield Finding(
            FindingKind.ROW_MISSING, f"{kind}:{subject_id}", event.seq, f"{event_type} has no row"
        )


def _differences(logged: dict[str, Any], current: dict[str, Any]) -> str:
    """Names of the fields in `current` whose value differs from the log, or ""."""
    names = [name for name, value in current.items() if logged.get(name) != value]
    return f"differs from log: {', '.join(names)}" if names else ""


def _sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()
