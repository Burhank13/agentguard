"""The verifier: a clean database passes, and every kind of tampering is pinpointed.

Tampering runs as the owner, switching off the trigger in its way, the way an insider
with database access would. Every test is rolled back afterwards.
"""

import datetime as dt
import uuid
from dataclasses import dataclass

import pytest
from sqlalchemy import Engine, text
from sqlalchemy.orm import Session

from agentguard.audit import events
from agentguard.audit.verifier import AuditReport, Finding, FindingKind, verify_database, verify_log
from agentguard.audit.writer import append
from agentguard.core.crypto import generate_keypair
from agentguard.core.hashchain import BreakReason
from agentguard.db.models import ActionRequest, Agent, Delegation, Principal
from agentguard.delegation.schema import DelegationPayload
from agentguard.delegation.service import issue, revoke, sign_delegation
from tests.conftest import audit_events

pytestmark = pytest.mark.db


@dataclass
class World:
    principal: Principal
    agent: Agent
    delegation: Delegation
    paid: ActionRequest  # executed
    unknown: ActionRequest  # provider never answered


def register(session: Session) -> tuple[Principal, Agent, str]:
    principal_keys = generate_keypair()
    principal = Principal(name="Asha", public_key=principal_keys.public_key)
    session.add(principal)
    session.flush()
    events.principal_registered(session, principal, actor=events.CLI)
    agent = Agent(
        principal_id=principal.id, name="booker", public_key=generate_keypair().public_key
    )
    session.add(agent)
    session.flush()
    events.agent_registered(session, agent, actor=events.CLI)
    return principal, agent, principal_keys.private_key


def record_payment(session: Session, delegation: Delegation, outcome: str | None) -> ActionRequest:
    """What the gateway records for an allowed payment, ending in `outcome`."""
    action = ActionRequest(
        id=uuid.uuid4(),
        agent_id=delegation.agent_id,
        delegation_id=delegation.id,
        merchant="trains.example",
        amount_minor=2_000,
        currency="USD",
        purpose="travel",
        status="allowed",
        decision_reason="OK",
    )
    session.add(action)
    session.flush()
    events.action_decided(session, action)
    if outcome is None:
        events.action_outcome_unknown(session, action)
    else:
        action.status, action.payment_ref = outcome, f"mock_{action.id.hex[:8]}"
        session.flush()
        events.action_paid(session, action)
    return action


@pytest.fixture
def world(db_session: Session) -> World:
    principal, agent, private_key = register(db_session)
    start = dt.datetime.now(dt.UTC).replace(microsecond=0)
    payload = DelegationPayload(
        principal_id=principal.id,
        agent_id=agent.id,
        agent_public_key=agent.public_key,
        spend_cap_minor=10_000,
        currency="USD",
        period="week",
        merchant_allowlist=["trains.example"],
        purpose="travel",
        approval_threshold_minor=5_000,
        not_before=start,
        expires_at=start + dt.timedelta(days=30),
    )
    delegation = issue(db_session, payload, sign_delegation(payload, private_key))
    return World(
        principal,
        agent,
        delegation,
        paid=record_payment(db_session, delegation, "executed"),
        unknown=record_payment(db_session, delegation, None),
    )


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
