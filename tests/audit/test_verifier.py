"""The verifier: a clean database passes, and every kind of tampering is pinpointed.

Tampering runs as the owner, switching off the trigger in its way, the way an insider
with database access would. Every test is rolled back afterwards.
"""

import datetime as dt
import uuid

import pytest
from sqlalchemy import Engine, text
from sqlalchemy.orm import Session

from agentguard.approvals.service import approve, expire_pending, reject
from agentguard.audit import events
from agentguard.audit.verifier import AuditReport, Finding, FindingKind, verify_database, verify_log
from agentguard.audit.writer import append
from agentguard.core.crypto import generate_keypair
from agentguard.core.hashchain import BreakReason, format_timestamp
from agentguard.db.models import ActionRequest, Principal
from agentguard.delegation.service import revoke
from agentguard.monitor.breaker import freeze, unfreeze
from agentguard.monitor.rules import Thresholds
from agentguard.monitor.runner import check_agent
from tests.audit_world import World, build_world, record_payment, record_pending, register
from tests.conftest import audit_events

pytestmark = pytest.mark.db


@pytest.fixture
def world(db_session: Session) -> World:
    return build_world(db_session)


def tamper(session: Session, statement: str, *, bypass: str = "", **params: object) -> None:
    """Run `statement` as the owner, with the named table's trigger(s) switched off."""
    if bypass:
        table, trigger = bypass.split(".")
        session.execute(text(f"ALTER TABLE {table} DISABLE TRIGGER {trigger}"))
    session.execute(text(statement), params)
    if bypass:
        session.execute(text(f"ALTER TABLE {table} ENABLE TRIGGER {trigger}"))
    session.expire_all()


def seq_of(session: Session, event_type: str, **payload: str) -> int:
    for seq, (event, _, logged) in enumerate(audit_events(session), start=1):
        if event == event_type and all(logged.get(k) == v for k, v in payload.items()):
            return seq
    raise AssertionError(f"no {event_type} {payload}")


def only_finding(report: AuditReport) -> Finding:
    assert report.chain.ok, report.chain.problem
    assert report.cross_checked
    [finding] = report.findings
    return finding


# --- clean ---------------------------------------------------------------------------


def test_empty_database_verifies(db_session: Session) -> None:
    report = verify_log(db_session)
    assert report.ok
    assert report.chain.entries_checked == 0


def test_clean_world_verifies(db_session: Session, world: World) -> None:
    revoke(db_session, world.delegation.id, actor=events.OPERATOR)
    report = verify_log(db_session)
    assert report.ok, report.findings
    assert report.cross_checked
    assert report.chain.entries_checked == len(audit_events(db_session)) == 8


def test_chain_of_1000_entries_verifies(db_session: Session) -> None:
    for i in range(1000):
        append(db_session, "test.event", "cli", {"i": i})
    report = verify_log(db_session)
    assert report.ok
    assert report.chain.entries_checked == 1000


def test_snapshot_verify_of_the_committed_database(engine: Engine) -> None:
    report = verify_database(engine)  # nothing is committed between tests
    assert report.ok
    assert report.chain.entries_checked == 0


# --- tampering with the log ----------------------------------------------------------


def test_edited_payload_is_reported_at_that_seq(db_session: Session, world: World) -> None:
    seq = seq_of(db_session, "action.decided", action_id=str(world.paid.id))
    tamper(
        db_session,
        "UPDATE audit_log SET payload_json = replace(payload_json, '2000', '200') WHERE seq = :seq",
        bypass="audit_log.audit_log_refuse_change",
        seq=seq,
    )
    report = verify_log(db_session)
    assert report.chain.problem is not None
    assert (report.chain.problem.seq, report.chain.problem.reason) == (
        seq,
        BreakReason.PAYLOAD_HASH_MISMATCH,
    )
    assert not report.cross_checked
    assert not report.ok


@pytest.mark.parametrize("garbage", ["not json", "[]", '{"other":1}'])
def test_unreadable_payload_is_reported_not_raised(
    db_session: Session, world: World, garbage: str
) -> None:
    """A verifier that crashes on bad data is one an attacker can switch off."""
    seq = seq_of(db_session, "agent.registered")
    tamper(
        db_session,
        "UPDATE audit_log SET payload_json = :garbage WHERE seq = :seq",
        bypass="audit_log.audit_log_refuse_change",
        garbage=garbage,
        seq=seq,
    )
    problem = verify_log(db_session).chain.problem
    assert problem is not None
    assert (problem.seq, problem.reason) == (seq, BreakReason.PAYLOAD_HASH_MISMATCH)


def test_deleted_entry_is_reported_as_a_gap(db_session: Session, world: World) -> None:
    tamper(
        db_session,
        "DELETE FROM audit_log WHERE seq = 4",
        bypass="audit_log.audit_log_refuse_change",
    )
    problem = verify_log(db_session).chain.problem
    assert problem is not None
    assert (problem.seq, problem.reason) == (4, BreakReason.SEQ_GAP)


def test_deleted_newest_entry_is_caught_by_the_cross_check(
    db_session: Session, world: World
) -> None:
    """The chain alone can't see a missing tail, but the row it described is still there."""
    latest = record_payment(db_session, world.delegation, "executed")
    tamper(
        db_session,
        "DELETE FROM audit_log WHERE seq = (SELECT max(seq) FROM audit_log)",
        bypass="audit_log.audit_log_refuse_change",
    )
    finding = only_finding(verify_log(db_session))
    assert (finding.kind, finding.subject) == (FindingKind.ROW_CHANGED, f"action:{latest.id}")
    # The row says executed with a reference; what is left of the log says only "allowed".
    assert finding.detail == "differs from log: status, payment_ref"


# --- tampering with the rows ---------------------------------------------------------


def test_swapped_agent_key_is_reported(db_session: Session, world: World) -> None:
    tamper(
        db_session,
        "UPDATE agents SET public_key = :key WHERE id = :id",
        key=generate_keypair().public_key,
        id=world.agent.id,
    )
    finding = only_finding(verify_log(db_session))
    assert finding.kind is FindingKind.KEY_CHANGED
    assert finding.subject == f"agent:{world.agent.id}"
    assert finding.seq == seq_of(db_session, "agent.registered")


def test_swapped_principal_key_is_reported(db_session: Session, world: World) -> None:
    tamper(
        db_session,
        "UPDATE principals SET public_key = :key WHERE id = :id",
        key=generate_keypair().public_key,
        id=world.principal.id,
    )
    finding = only_finding(verify_log(db_session))
    assert (finding.kind, finding.subject) == (
        FindingKind.KEY_CHANGED,
        f"principal:{world.principal.id}",
    )


FROZE_AT = dt.datetime(2026, 12, 16, 9, 0, tzinfo=dt.UTC)


def test_frozen_and_unfrozen_agents_verify_clean(db_session: Session, world: World) -> None:
    freeze(db_session, world.agent.id, reason="velocity", actor=events.GATEWAY, now=FROZE_AT)
    assert verify_log(db_session).ok
    unfreeze(db_session, world.agent.id, actor=events.OPERATOR, now=FROZE_AT)
    assert verify_log(db_session).ok
    later = FROZE_AT + dt.timedelta(hours=1)
    freeze(db_session, world.agent.id, reason="velocity", actor=events.GATEWAY, now=later)
    assert verify_log(db_session).ok  # the latest event (the second freeze) wins


def test_silently_lifted_freeze_is_reported(db_session: Session, world: World) -> None:
    """The quiet way out for a compromised agent: someone sets it active without the log."""
    freeze(db_session, world.agent.id, reason="velocity", actor=events.GATEWAY, now=FROZE_AT)
    tamper(
        db_session,
        "UPDATE agents SET status = 'active', frozen_at = NULL, freeze_id = NULL WHERE id = :id",
        id=world.agent.id,
    )
    finding = only_finding(verify_log(db_session))
    assert (finding.kind, finding.subject) == (FindingKind.ROW_CHANGED, f"agent:{world.agent.id}")
    assert finding.detail == "differs from log: status, frozen_at, freeze_id"
    assert finding.seq == seq_of(db_session, "agent.frozen")


def test_unlogged_freeze_is_reported(db_session: Session, world: World) -> None:
    tamper(
        db_session,
        "UPDATE agents SET status = 'frozen', frozen_at = now() WHERE id = :id",
        id=world.agent.id,
    )
    finding = only_finding(verify_log(db_session))
    assert (finding.kind, finding.detail) == (FindingKind.NOT_LOGGED, "freeze has no event")


def test_refreeze_after_a_logged_unfreeze_is_reported(db_session: Session, world: World) -> None:
    freeze(db_session, world.agent.id, reason="velocity", actor=events.GATEWAY, now=FROZE_AT)
    unfreeze(db_session, world.agent.id, actor=events.OPERATOR, now=FROZE_AT)
    tamper(
        db_session,
        "UPDATE agents SET status = 'frozen', frozen_at = now() WHERE id = :id",
        id=world.agent.id,
    )
    finding = only_finding(verify_log(db_session))
    assert finding.kind is FindingKind.ROW_CHANGED
    assert finding.seq == seq_of(db_session, "agent.unfrozen")


def test_moved_frozen_at_is_reported(db_session: Session, world: World) -> None:
    """Moving frozen_at would make an old unfreeze signature fit the current freeze."""
    freeze(db_session, world.agent.id, reason="velocity", actor=events.GATEWAY, now=FROZE_AT)
    tamper(
        db_session,
        "UPDATE agents SET frozen_at = frozen_at - interval '1 hour' WHERE id = :id",
        id=world.agent.id,
    )
    assert only_finding(verify_log(db_session)).detail == "differs from log: frozen_at"


def test_moved_freeze_id_is_reported(db_session: Session, world: World) -> None:
    """A different freeze_id would show other alerts as the cause of this freeze."""
    freeze(db_session, world.agent.id, reason="velocity", actor=events.GATEWAY, now=FROZE_AT)
    tamper(
        db_session,
        "UPDATE agents SET freeze_id = gen_random_uuid() WHERE id = :id",
        id=world.agent.id,
    )
    assert only_finding(verify_log(db_session)).detail == "differs from log: freeze_id"


def test_freezes_and_alerts_logged_before_freeze_id_still_verify(
    db_session: Session, world: World
) -> None:
    """Events written before migration 0011 have no freeze_id key: read as None."""
    append(
        db_session,
        events.EventType.AGENT_FROZEN,
        events.GATEWAY,
        {
            "agent_id": str(world.agent.id),
            "reason": "velocity",
            "frozen_at": format_timestamp(FROZE_AT),
        },
    )
    tamper(
        db_session,
        "UPDATE agents SET status = 'frozen', frozen_at = :at WHERE id = :id",
        at=FROZE_AT,
        id=world.agent.id,
    )
    alert_id = uuid.uuid4()
    append(
        db_session,
        events.EventType.ALERT_RAISED,
        events.GATEWAY,
        {
            "alert_id": str(alert_id),
            "agent_id": str(world.agent.id),
            "rule": "velocity",
            "severity": "high",
            "details": {},
            "created_at": format_timestamp(FROZE_AT),
        },
    )
    tamper(
        db_session,
        "INSERT INTO alerts (id, agent_id, rule, severity, details, created_at) "
        "VALUES (:id, :agent, 'velocity', 'high', '{}', :at)",
        id=alert_id,
        agent=world.agent.id,
        at=FROZE_AT,
    )
    assert verify_log(db_session).ok

    # ...but giving either one a freeze_id afterwards is still caught.
    tamper(
        db_session, "UPDATE alerts SET freeze_id = gen_random_uuid() WHERE id = :id", id=alert_id
    )
    assert only_finding(verify_log(db_session)).subject == f"alert:{alert_id}"


def raise_an_alert(session: Session, world: World) -> str:
    """The monitor notes the world's first payment: a new merchant. Returns the alert id."""
    now = dt.datetime.now(dt.UTC) + dt.timedelta(seconds=1)
    result = check_agent(session, world.agent.id, now=now, thresholds=Thresholds())
    [alert] = result.raised
    return str(alert.id)


def test_alerts_verify_clean(db_session: Session, world: World) -> None:
    raise_an_alert(db_session, world)
    assert verify_log(db_session).ok


@pytest.mark.parametrize(
    ("change", "fields"),
    [
        ("severity = 'medium'", "severity"),
        ('details = details || \'{"merchant": "other.example"}\'', "details"),
        ("created_at = created_at - interval '1 day'", "created_at"),
        ("freeze_id = gen_random_uuid()", "freeze_id"),  # shown as a freeze's cause
    ],
)
def test_softened_alert_is_reported(
    db_session: Session, world: World, change: str, fields: str
) -> None:
    alert_id = raise_an_alert(db_session, world)
    statement = f"UPDATE alerts SET {change} WHERE id = :id"  # noqa: S608 (fixed test values)
    tamper(db_session, statement, id=alert_id)
    finding = only_finding(verify_log(db_session))
    assert (finding.kind, finding.subject) == (FindingKind.ROW_CHANGED, f"alert:{alert_id}")
    assert finding.detail == f"differs from log: {fields}"


def test_deleted_alert_is_reported(db_session: Session, world: World) -> None:
    alert_id = raise_an_alert(db_session, world)
    tamper(db_session, "DELETE FROM alerts WHERE id = :id", id=alert_id)
    finding = only_finding(verify_log(db_session))
    assert (finding.kind, finding.subject) == (FindingKind.ROW_MISSING, f"alert:{alert_id}")


def test_unlogged_alert_is_reported(db_session: Session, world: World) -> None:
    tamper(
        db_session,
        "INSERT INTO alerts (id, agent_id, rule, severity, details) "
        "VALUES (gen_random_uuid(), :agent, 'velocity', 'high', '{}')",
        agent=world.agent.id,
    )
    finding = only_finding(verify_log(db_session))
    assert (finding.kind, finding.detail) == (FindingKind.NOT_LOGGED, "no alert.raised event")


def test_undone_revocation_is_reported(db_session: Session, world: World) -> None:
    revoke(db_session, world.delegation.id, actor=events.OPERATOR)
    tamper(
        db_session,
        "UPDATE delegations SET revoked_at = NULL WHERE id = :id",
        bypass="delegations.delegations_keep_revocation",
        id=world.delegation.id,
    )
    finding = only_finding(verify_log(db_session))
    assert finding.kind is FindingKind.REVOCATION_UNDONE
    assert finding.seq == seq_of(db_session, "delegation.revoked")


def test_unlogged_revocation_is_reported(db_session: Session, world: World) -> None:
    tamper(
        db_session,
        "UPDATE delegations SET revoked_at = now() WHERE id = :id",
        id=world.delegation.id,
    )
    finding = only_finding(verify_log(db_session))
    assert (finding.kind, finding.detail) == (FindingKind.NOT_LOGGED, "revocation has no event")


def test_rewritten_delegation_payload_is_reported(db_session: Session, world: World) -> None:
    tamper(
        db_session,
        "UPDATE delegations SET payload_json = replace(payload_json, '10000', '99999') "
        "WHERE id = :id",
        id=world.delegation.id,
    )
    finding = only_finding(verify_log(db_session))
    assert finding.kind is FindingKind.ROW_CHANGED
    assert "payload_sha256" in finding.detail


def test_raised_cap_column_is_reported(db_session: Session, world: World) -> None:
    tamper(
        db_session,
        "UPDATE delegations SET spend_cap_minor = 99999 WHERE id = :id",
        id=world.delegation.id,
    )
    finding = only_finding(verify_log(db_session))
    assert (finding.kind, finding.detail) == (
        FindingKind.ROW_CHANGED,
        "columns differ from the signed payload",
    )


def test_changed_payment_amount_is_reported(db_session: Session, world: World) -> None:
    tamper(
        db_session, "UPDATE action_requests SET amount_minor = 1 WHERE id = :id", id=world.paid.id
    )
    finding = only_finding(verify_log(db_session))
    assert (finding.kind, finding.subject) == (FindingKind.ROW_CHANGED, f"action:{world.paid.id}")
    assert finding.detail == "differs from log: amount_minor"


def test_changed_payment_outcome_is_reported(db_session: Session, world: World) -> None:
    tamper(
        db_session,
        "UPDATE action_requests SET status = 'failed' WHERE id = :id",
        bypass="action_requests.action_requests_check_status",
        id=world.paid.id,
    )
    finding = only_finding(verify_log(db_session))
    assert finding.detail == "differs from log: status"
    assert finding.seq == seq_of(db_session, "action.executed")


def test_cancelled_payment_verifies(db_session: Session, world: World) -> None:
    record_payment(db_session, world.delegation, "cancelled")
    report = verify_log(db_session)
    assert report.ok, report.findings


def test_cancelled_payment_rewritten_as_executed_is_reported(
    db_session: Session, world: World
) -> None:
    """Claiming a released hold was paid (e.g. to hide a refund owed) shows in the check."""
    cancelled = record_payment(db_session, world.delegation, "cancelled")
    tamper(
        db_session,
        "UPDATE action_requests SET status = 'executed' WHERE id = :id",
        bypass="action_requests.action_requests_check_status",
        id=cancelled.id,
    )
    finding = only_finding(verify_log(db_session))
    assert (finding.kind, finding.subject) == (FindingKind.ROW_CHANGED, f"action:{cancelled.id}")
    assert finding.detail == "differs from log: status"
    assert finding.seq == seq_of(db_session, "action.cancelled")


def test_executed_payment_rewritten_as_cancelled_is_reported(
    db_session: Session, world: World
) -> None:
    """The other way round: hiding a payment that did happen."""
    tamper(
        db_session,
        "UPDATE action_requests SET status = 'cancelled' WHERE id = :id",
        bypass="action_requests.action_requests_check_status",
        id=world.paid.id,
    )
    finding = only_finding(verify_log(db_session))
    assert finding.detail == "differs from log: status"
    assert finding.seq == seq_of(db_session, "action.executed")


def test_unlogged_principal_is_reported(db_session: Session, world: World) -> None:
    sneaky = Principal(name="Mallory", public_key=generate_keypair().public_key)
    db_session.add(sneaky)
    db_session.flush()
    finding = only_finding(verify_log(db_session))
    assert (finding.kind, finding.subject) == (FindingKind.NOT_LOGGED, f"principal:{sneaky.id}")


def test_deleted_principal_is_reported(db_session: Session, world: World) -> None:
    lonely, _, _ = register(db_session)
    tamper(db_session, "DELETE FROM agents WHERE principal_id = :id", id=lonely.id)
    tamper(db_session, "DELETE FROM principals WHERE id = :id", id=lonely.id)
    report = verify_log(db_session)
    assert {(f.kind, f.subject.split(":")[0]) for f in report.findings} == {
        (FindingKind.ROW_MISSING, "principal"),
        (FindingKind.ROW_MISSING, "agent"),
    }


# --- approvals -------------------------------------------------------------------------

TTL = dt.timedelta(minutes=15)


def approved_and_paid(session: Session, world: World) -> ActionRequest:
    """A pending request a human approved, then paid (approved -> executed)."""
    action = record_pending(session, world.delegation)
    approve(session, action.id, actor="operator", now=dt.datetime.now(dt.UTC), approval_ttl=TTL)
    action.status, action.payment_ref = "executed", "mock_approved"
    session.flush()
    events.action_paid(session, action)
    return action


def test_approved_and_expired_requests_verify(db_session: Session, world: World) -> None:
    approved_and_paid(db_session, world)
    stale = record_pending(db_session, world.delegation)
    expire_pending(
        db_session, now=stale.created_at + TTL, approval_ttl=TTL
    )  # rejected by the gateway
    report = verify_log(db_session)
    assert report.ok, report.findings


def test_changed_decider_is_reported(db_session: Session, world: World) -> None:
    action = approved_and_paid(db_session, world)
    tamper(
        db_session,
        "UPDATE approvals SET decided_by = 'principal:someone-else' WHERE action_request_id = :id",
        id=action.id,
    )
    finding = only_finding(verify_log(db_session))
    assert finding.kind is FindingKind.ROW_CHANGED
    assert finding.subject.startswith("approval:")
    assert finding.seq == seq_of(db_session, "action.approved", action_id=str(action.id))
    assert finding.detail == "differs from log: decided_by"


def test_deleted_approval_is_reported(db_session: Session, world: World) -> None:
    action = approved_and_paid(db_session, world)
    tamper(db_session, "DELETE FROM approvals WHERE action_request_id = :id", id=action.id)
    finding = only_finding(verify_log(db_session))
    assert finding.kind is FindingKind.ROW_MISSING
    assert finding.seq == seq_of(db_session, "action.approved", action_id=str(action.id))


def test_approval_with_no_event_is_reported(db_session: Session, world: World) -> None:
    # Recorded straight into the table: no one is on record as having decided it.
    action = record_pending(db_session, world.delegation)
    tamper(
        db_session,
        "INSERT INTO approvals (id, action_request_id, decision, decided_by, decided_at)"
        " VALUES (gen_random_uuid(), :id, 'approved', 'operator', now())",
        id=action.id,
    )
    finding = only_finding(verify_log(db_session))
    assert (finding.kind, finding.detail) == (FindingKind.NOT_LOGGED, "no approved event")


def test_rejected_request_moved_back_to_pending_is_reported(
    db_session: Session, world: World
) -> None:
    action = record_pending(db_session, world.delegation)
    reject(db_session, action.id, actor="operator", now=dt.datetime.now(dt.UTC), approval_ttl=TTL)
    tamper(
        db_session,
        "UPDATE action_requests SET status = 'pending_approval' WHERE id = :id",
        bypass="action_requests.action_requests_check_status",
        id=action.id,
    )
    finding = only_finding(verify_log(db_session))
    assert (finding.kind, finding.subject) == (FindingKind.ROW_CHANGED, f"action:{action.id}")
    assert finding.seq == seq_of(db_session, "action.rejected", action_id=str(action.id))
    assert finding.detail == "differs from log: status"
