"""Nonces and action requests: single-use nonces, status rules and the app login's rights."""

import uuid
from typing import Any

import pytest
from sqlalchemy import text
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.exc import IntegrityError, ProgrammingError
from sqlalchemy.orm import Session

from agentguard.db.models import ActionRequest, Delegation, Nonce
from tests.db.test_app_role import (
    CHECK_VIOLATION,
    INSUFFICIENT_PRIVILEGE,
    make_delegation,
    sqlstate,
)

pytestmark = pytest.mark.db

NONCE = "kxX8S8O9flhluZA8gZaRCA"


def add_nonce(session: Session, agent_id: uuid.UUID, nonce: str = NONCE) -> bool:
    """Record a nonce the way the gateway will: True if new, False if seen before."""
    # ON CONFLICT DO NOTHING inserts 0 rows for a replay. SQLAlchemy only reports the row
    # count of an INSERT when asked to. RETURNING would need SELECT on nonces, which the
    # app login deliberately lacks.
    statement = (
        insert(Nonce)
        .values(agent_id=agent_id, nonce=nonce)
        .on_conflict_do_nothing()
        .execution_options(preserve_rowcount=True)
    )
    result = session.execute(statement)
    return result.rowcount == 1  # type: ignore[attr-defined]


def add_request(session: Session, delegation: Delegation, **overrides: Any) -> ActionRequest:
    row = ActionRequest(
        agent_id=delegation.agent_id,
        delegation_id=delegation.id,
        merchant="trains.example",
        amount_minor=2_000,
        currency="USD",
        purpose="travel",
        status="allowed",
        decision_reason="OK",
    )
    for key, value in overrides.items():
        setattr(row, key, value)
    session.add(row)
    session.flush()
    return row


def set_status(session: Session, row: ActionRequest, status: str) -> None:
    """Move a request to `status`, first recording the decision if it is leaving pending.

    Migration 0007 refuses approved / rejected without a matching approvals row.
    """
    current = session.scalar(
        text("SELECT status FROM action_requests WHERE id = :id"), {"id": row.id}
    )
    if current == "pending_approval" and status in ("approved", "rejected"):
        session.execute(
            text(
                "INSERT INTO approvals (id, action_request_id, decision, decided_by, decided_at)"
                " VALUES (gen_random_uuid(), :id, :decision, 'cli', now())"
            ),
            {"id": row.id, "decision": status},
        )
    session.execute(
        text("UPDATE action_requests SET status = :status WHERE id = :id"),
        {"status": status, "id": row.id},
    )


# --- nonces ----------------------------------------------------------------------------


def test_nonce_is_accepted_once(app_session: Session) -> None:
    agent_id = make_delegation(app_session).agent_id
    assert add_nonce(app_session, agent_id) is True
    assert add_nonce(app_session, agent_id) is False  # the replay


def test_plain_insert_of_a_seen_nonce_fails(app_session: Session) -> None:
    agent_id = make_delegation(app_session).agent_id
    add_nonce(app_session, agent_id)
    with pytest.raises(IntegrityError, match="pk_nonces"):
        app_session.execute(insert(Nonce).values(agent_id=agent_id, nonce=NONCE))


def test_same_nonce_from_another_agent_is_fine(app_session: Session) -> None:
    first = make_delegation(app_session).agent_id
    second = make_delegation(app_session).agent_id
    assert add_nonce(app_session, first)
    assert add_nonce(app_session, second)


def test_nonce_needs_a_real_agent(app_session: Session) -> None:
    with pytest.raises(IntegrityError, match="fk_nonces_agent_id_agents"):
        add_nonce(app_session, uuid.uuid4())


@pytest.mark.parametrize(
    "statement",
    [
        "SELECT * FROM nonces",
        "DELETE FROM nonces",  # deleting a nonce would re-open it for replay
        "UPDATE nonces SET nonce = 'x'",
        "TRUNCATE nonces",
    ],
)
def test_app_login_can_only_add_nonces(app_session: Session, statement: str) -> None:
    with pytest.raises(ProgrammingError) as caught:
        app_session.execute(text(statement))
    assert sqlstate(caught.value) == INSUFFICIENT_PRIVILEGE


# --- action requests: what can be recorded -----------------------------------------------


def test_app_login_records_a_request(app_session: Session) -> None:
    row = add_request(app_session, make_delegation(app_session))
    app_session.refresh(row)
    assert row.created_at.tzinfo is not None


def test_request_without_a_delegation_is_recorded(app_session: Session) -> None:
    agent_id = make_delegation(app_session).agent_id
    row = ActionRequest(
        agent_id=agent_id,
        delegation_id=None,
        merchant="trains.example",
        amount_minor=2_000,
        currency="USD",
        purpose="travel",
        status="denied",
        decision_reason="DELEGATION_INVALID",
    )
    app_session.add(row)
    app_session.flush()


def test_request_cannot_use_another_agents_delegation(app_session: Session) -> None:
    mine = make_delegation(app_session)
    theirs = make_delegation(app_session)
    with pytest.raises(IntegrityError, match="fk_action_requests_delegation_id_agent_id"):
        add_request(app_session, mine, delegation_id=theirs.id)


@pytest.mark.parametrize(
    ("overrides", "constraint"),
    [
        ({"amount_minor": 0}, "ck_action_requests_amount_positive"),
        ({"amount_minor": -500}, "ck_action_requests_amount_positive"),
        ({"currency": "US"}, "ck_action_requests_currency_length"),
    ],
)
def test_request_check_constraints(
    app_session: Session, overrides: dict[str, Any], constraint: str
) -> None:
    with pytest.raises(IntegrityError, match=constraint):
        add_request(app_session, make_delegation(app_session), **overrides)


@pytest.mark.parametrize(
    "status", ["approved", "rejected", "executed", "failed", "cancelled", "paid"]
)
def test_request_cannot_start_in_a_later_status(app_session: Session, status: str) -> None:
    # e.g. recording a payment as already approved without any approval step. The trigger
    # runs before the CHECK constraint, so an unknown status is reported here too.
    with pytest.raises(IntegrityError) as caught:
        add_request(app_session, make_delegation(app_session), status=status)
    assert sqlstate(caught.value) == CHECK_VIOLATION
    assert "cannot start as" in str(caught.value)


# --- action requests: how status may change ----------------------------------------------


@pytest.mark.parametrize(
    "path",
    [
        ["allowed", "executed"],
        ["allowed", "failed"],
        ["pending_approval", "approved", "executed"],
        ["pending_approval", "approved", "failed"],
        ["pending_approval", "rejected"],
        ["allowed", "cancelled"],  # held, then released by the last check
        ["pending_approval", "approved", "cancelled"],
    ],
)
def test_allowed_status_moves(app_session: Session, path: list[str]) -> None:
    row = add_request(app_session, make_delegation(app_session), status=path[0])
    for status in path[1:]:
        set_status(app_session, row, status)


@pytest.mark.parametrize(
    "path",
    [
        ["denied", "allowed"],  # a denial is final
        ["denied", "executed"],
        ["pending_approval", "executed"],  # skipping the human
        ["pending_approval", "allowed"],
        ["allowed", "approved"],
        ["pending_approval", "rejected", "approved"],  # a rejection is final
        ["allowed", "executed", "failed"],  # a payment that happened stays happened
        ["allowed", "failed", "executed"],
        ["allowed", "executed", "allowed"],
        ["denied", "cancelled"],  # only a payment being made can be cancelled
        ["pending_approval", "cancelled"],  # that is what rejected is for
        ["pending_approval", "rejected", "cancelled"],
        ["allowed", "executed", "cancelled"],  # too late: the money was taken
        ["allowed", "failed", "cancelled"],
        ["allowed", "cancelled", "executed"],  # a released hold cannot be paid after all
        ["allowed", "cancelled", "allowed"],
    ],
)
@pytest.mark.parametrize("session_fixture", ["app_session", "db_session"])
def test_forbidden_status_moves(
    request: pytest.FixtureRequest, session_fixture: str, path: list[str]
) -> None:
    session: Session = request.getfixturevalue(session_fixture)
    row = add_request(session, make_delegation(session), status=path[0])
    for status in path[1:-1]:
        set_status(session, row, status)
    with pytest.raises(IntegrityError) as caught:
        set_status(session, row, path[-1])
    assert sqlstate(caught.value) == CHECK_VIOLATION
    assert "cannot move from" in str(caught.value)


def test_setting_the_same_status_is_harmless(app_session: Session) -> None:
    row = add_request(app_session, make_delegation(app_session), status="denied")
    set_status(app_session, row, "denied")


# --- action requests: what the app login cannot change ----------------------------------


@pytest.mark.parametrize(
    "statement",
    [
        "UPDATE action_requests SET amount_minor = 1",
        "UPDATE action_requests SET merchant = 'shady.example'",
        "UPDATE action_requests SET delegation_id = NULL",
        "UPDATE action_requests SET decision_reason = 'OK'",
        "UPDATE action_requests SET created_at = now()",
        "DELETE FROM action_requests",
        "TRUNCATE action_requests",
        "ALTER TABLE action_requests DISABLE TRIGGER action_requests_check_status",
    ],
)
def test_app_login_cannot_rewrite_requests(app_session: Session, statement: str) -> None:
    with pytest.raises(ProgrammingError) as caught:
        app_session.execute(text(statement))
    assert sqlstate(caught.value) == INSUFFICIENT_PRIVILEGE


# --- action requests: the payment reference ----------------------------------------------


def finish(session: Session, row: ActionRequest, status: str, payment_ref: str | None) -> None:
    session.execute(
        text("UPDATE action_requests SET status = :status, payment_ref = :ref WHERE id = :id"),
        {"status": status, "ref": payment_ref, "id": row.id},
    )


@pytest.mark.parametrize("status", ["executed", "failed", "cancelled"])
def test_app_login_records_the_payment_reference(app_session: Session, status: str) -> None:
    row = add_request(app_session, make_delegation(app_session))
    finish(app_session, row, status, "mock_abc")
    app_session.refresh(row)
    assert row.payment_ref == "mock_abc"


@pytest.mark.parametrize("status", ["allowed", "denied", "pending_approval"])
def test_payment_reference_only_after_a_payment(app_session: Session, status: str) -> None:
    with pytest.raises(IntegrityError, match="ck_action_requests_payment_ref_after_payment"):
        add_request(app_session, make_delegation(app_session), status=status, payment_ref="x")


@pytest.mark.parametrize("new_ref", ["mock_other", None])
@pytest.mark.parametrize("session_fixture", ["app_session", "db_session"])
def test_payment_reference_never_changes_once_set(
    request: pytest.FixtureRequest, session_fixture: str, new_ref: str | None
) -> None:
    session: Session = request.getfixturevalue(session_fixture)
    row = add_request(session, make_delegation(session))
    finish(session, row, "executed", "mock_abc")
    with pytest.raises(IntegrityError) as caught:
        finish(session, row, "executed", new_ref)
    assert sqlstate(caught.value) == CHECK_VIOLATION
    assert "already has payment reference" in str(caught.value)
