"""Approvals, alerts and freezing: what migration 0007 allows and refuses."""

import datetime as dt
import uuid
from typing import Any

import pytest
from sqlalchemy import text
from sqlalchemy.exc import IntegrityError, ProgrammingError
from sqlalchemy.orm import Session

from agentguard.db.models import ActionRequest, Agent, Alert, Approval
from tests.db.test_app_role import (
    CHECK_VIOLATION,
    INSUFFICIENT_PRIVILEGE,
    make_delegation,
    sqlstate,
)
from tests.db.test_request_tables import add_request

pytestmark = pytest.mark.db

NOW = dt.datetime(2026, 12, 14, 10, 0, 0, tzinfo=dt.UTC)


def pending_request(session: Session) -> ActionRequest:
    return add_request(
        session,
        make_delegation(session),
        amount_minor=8_000,
        status="pending_approval",
        decision_reason="NEEDS_APPROVAL",
    )


def record(session: Session, action: ActionRequest, decision: str, **overrides: Any) -> Approval:
    approval = Approval(
        action_request_id=action.id,
        decision=decision,
        decided_by="operator",
        decided_at=NOW,
    )
    for key, value in overrides.items():
        setattr(approval, key, value)
    session.add(approval)
    session.flush()
    return approval


def move(session: Session, action: ActionRequest, status: str) -> None:
    session.execute(
        text("UPDATE action_requests SET status = :status WHERE id = :id"),
        {"status": status, "id": action.id},
    )


def add_alert(session: Session, agent_id: uuid.UUID, /, **overrides: Any) -> Alert:
    alert = Alert(agent_id=agent_id, rule="velocity", severity="high", details={"count": 12})
    for key, value in overrides.items():
        setattr(alert, key, value)
    session.add(alert)
    session.flush()
    return alert


# --- approvals: recording a decision -----------------------------------------------------


@pytest.mark.parametrize("decision", ["approved", "rejected"])
def test_app_login_records_a_decision_and_moves_the_request(
    app_session: Session, decision: str
) -> None:
    action = pending_request(app_session)
    record(app_session, action, decision)
    move(app_session, action, decision)
    app_session.refresh(action)
    assert action.status == decision


def test_gateway_rejection_carries_a_reason(app_session: Session) -> None:
    action = pending_request(app_session)
    approval = record(app_session, action, "rejected", decided_by="gateway", reason="EXPIRED")
    app_session.refresh(approval)
    assert approval.reason == "EXPIRED"


def test_an_approval_carries_no_reason(app_session: Session) -> None:
    with pytest.raises(IntegrityError, match="ck_approvals_reason_only_on_rejection"):
        record(app_session, pending_request(app_session), "approved", reason="OK")


@pytest.mark.parametrize("decision", ["expired", "maybe", ""])
def test_decision_must_be_approved_or_rejected(app_session: Session, decision: str) -> None:
    with pytest.raises(IntegrityError, match="ck_approvals_decision"):
        record(app_session, pending_request(app_session), decision)


def test_one_decision_per_request(app_session: Session) -> None:
    action = pending_request(app_session)
    record(app_session, action, "rejected")
    with pytest.raises(IntegrityError, match="uq_approvals_action_request_id"):
        record(app_session, action, "approved")


def test_decision_needs_a_real_request(app_session: Session) -> None:
    # The pending check runs first and finds no request at all.
    with pytest.raises(IntegrityError) as caught:
        app_session.execute(
            text(
                "INSERT INTO approvals (id, action_request_id, decision, decided_by, decided_at)"
                " VALUES (gen_random_uuid(), gen_random_uuid(), 'approved', 'cli', now())"
            )
        )
    assert sqlstate(caught.value) == CHECK_VIOLATION


# --- approvals and request status stay in step, for every role ---------------------------


@pytest.mark.parametrize("status", ["allowed", "denied"])
@pytest.mark.parametrize("session_fixture", ["app_session", "db_session"])
def test_cannot_approve_a_request_that_never_needed_it(
    request: pytest.FixtureRequest, session_fixture: str, status: str
) -> None:
    session: Session = request.getfixturevalue(session_fixture)
    action = add_request(session, make_delegation(session), status=status)
    with pytest.raises(IntegrityError) as caught:
        record(session, action, "approved")
    assert sqlstate(caught.value) == CHECK_VIOLATION
    assert "is not pending approval" in str(caught.value)


@pytest.mark.parametrize("status", ["approved", "rejected"])
@pytest.mark.parametrize("session_fixture", ["app_session", "db_session"])
def test_request_cannot_leave_pending_without_a_decision(
    request: pytest.FixtureRequest, session_fixture: str, status: str
) -> None:
    session: Session = request.getfixturevalue(session_fixture)
    action = pending_request(session)
    with pytest.raises(IntegrityError) as caught:
        move(session, action, status)
    assert sqlstate(caught.value) == CHECK_VIOLATION
    assert "without a recorded decision" in str(caught.value)


@pytest.mark.parametrize(
    ("decision", "status"), [("rejected", "approved"), ("approved", "rejected")]
)
def test_request_status_must_match_the_decision(
    app_session: Session, decision: str, status: str
) -> None:
    action = pending_request(app_session)
    record(app_session, action, decision)
    with pytest.raises(IntegrityError, match="without a recorded decision"):
        move(app_session, action, status)


def test_approved_request_then_pays_as_before(app_session: Session) -> None:
    action = pending_request(app_session)
    record(app_session, action, "approved")
    move(app_session, action, "approved")
    move(app_session, action, "executed")


# --- alerts ------------------------------------------------------------------------------


def test_app_login_records_an_alert(app_session: Session) -> None:
    agent_id = make_delegation(app_session).agent_id
    alert = add_alert(app_session, agent_id)
    app_session.refresh(alert)
    assert alert.details == {"count": 12}
    assert alert.created_at.tzinfo is not None


@pytest.mark.parametrize(
    ("overrides", "constraint"),
    [
        ({"severity": "urgent"}, "ck_alerts_severity"),
        ({"rule": "Velocity"}, "ck_alerts_rule"),
        ({"rule": ""}, "ck_alerts_rule"),
        ({"agent_id": uuid.uuid4()}, "fk_alerts_agent_id_agents"),
    ],
)
def test_alert_constraints(
    app_session: Session, overrides: dict[str, Any], constraint: str
) -> None:
    agent_id = make_delegation(app_session).agent_id
    with pytest.raises(IntegrityError, match=constraint):
        add_alert(app_session, agent_id, **overrides)


# --- freezing ----------------------------------------------------------------------------


def test_app_login_can_freeze_and_unfreeze(app_session: Session) -> None:
    agent_id = make_delegation(app_session).agent_id
    for status, frozen_at in (("frozen", "2026-12-16T10:00:00Z"), ("active", None)):
        app_session.execute(
            text("UPDATE agents SET status = :status, frozen_at = :at WHERE id = :id"),
            {"status": status, "at": frozen_at, "id": agent_id},
        )
        agent = app_session.get(Agent, agent_id, populate_existing=True)
        assert agent is not None
        assert agent.status == status
        assert (agent.frozen_at is None) == (frozen_at is None)


@pytest.mark.parametrize(
    "statement",
    [
        "UPDATE agents SET status = 'frozen' WHERE id = :id",  # frozen, but since when?
        "UPDATE agents SET frozen_at = now() WHERE id = :id",  # a time, but not frozen
    ],
)
def test_frozen_at_is_set_exactly_while_frozen(app_session: Session, statement: str) -> None:
    agent_id = make_delegation(app_session).agent_id
    with pytest.raises(IntegrityError, match="ck_agents_frozen_at_when_frozen"):
        app_session.execute(text(statement), {"id": agent_id})


def test_app_login_can_set_and_clear_freeze_id(app_session: Session) -> None:
    agent_id = make_delegation(app_session).agent_id
    freeze_id = uuid.uuid4()
    app_session.execute(
        text(
            "UPDATE agents SET status = 'frozen', frozen_at = now(), freeze_id = :f WHERE id = :id"
        ),
        {"f": freeze_id, "id": agent_id},
    )
    assert app_session.get_one(Agent, agent_id, populate_existing=True).freeze_id == freeze_id
    app_session.execute(
        text(
            "UPDATE agents SET status = 'active', frozen_at = NULL, freeze_id = NULL WHERE id = :id"
        ),
        {"id": agent_id},
    )


def test_freeze_id_is_never_set_on_an_active_agent(app_session: Session) -> None:
    agent_id = make_delegation(app_session).agent_id
    with pytest.raises(IntegrityError, match="ck_agents_freeze_id_only_when_frozen"):
        app_session.execute(
            text("UPDATE agents SET freeze_id = gen_random_uuid() WHERE id = :id"),
            {"id": agent_id},
        )


def test_an_alert_can_carry_a_freeze_id(app_session: Session) -> None:
    agent_id = make_delegation(app_session).agent_id
    freeze_id = uuid.uuid4()
    alert = add_alert(app_session, agent_id, freeze_id=freeze_id)
    app_session.refresh(alert)
    assert alert.freeze_id == freeze_id


def test_agent_status_is_still_checked(app_session: Session) -> None:
    agent_id = make_delegation(app_session).agent_id
    with pytest.raises(IntegrityError, match="ck_agents_status"):
        app_session.execute(
            text("UPDATE agents SET status = 'paused' WHERE id = :id"), {"id": agent_id}
        )


# --- what the app login cannot change ------------------------------------------------------


@pytest.mark.parametrize(
    "statement",
    [
        "UPDATE approvals SET decision = 'approved'",
        "UPDATE approvals SET decided_by = 'principal:x'",
        "DELETE FROM approvals",
        "TRUNCATE approvals",
        "UPDATE alerts SET severity = 'low'",
        "UPDATE alerts SET freeze_id = NULL",
        "DELETE FROM alerts",
        "TRUNCATE alerts",
        "ALTER TABLE approvals DISABLE TRIGGER approvals_check_pending",
        "ALTER TABLE action_requests DISABLE TRIGGER action_requests_require_approval",
    ],
)
def test_app_login_cannot_rewrite_decisions_or_alerts(app_session: Session, statement: str) -> None:
    with pytest.raises(ProgrammingError) as caught:
        app_session.execute(text(statement))
    assert sqlstate(caught.value) == INSUFFICIENT_PRIVILEGE
