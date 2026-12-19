"""Audit events: the delegation service logs its changes, and events refuse wrong states."""

import uuid

import pytest
from sqlalchemy.orm import Session

from agentguard.audit import events
from agentguard.db.models import ActionRequest
from agentguard.delegation.service import DelegationError, revoke
from tests.conftest import audit_events
from tests.db.test_app_role import make_delegation

pytestmark = pytest.mark.db


def test_issue_and_revoke_through_the_service_are_logged(app_session: Session) -> None:
    delegation = make_delegation(app_session)
    revoke(app_session, delegation.id, actor=events.OPERATOR)
    assert [(event, actor) for event, actor, _ in audit_events(app_session)] == [
        ("delegation.issued", f"principal:{delegation.principal_id}"),
        ("delegation.revoked", "operator"),
    ]


@pytest.mark.parametrize("twice", [False, True])
def test_failed_revoke_logs_nothing(app_session: Session, twice: bool) -> None:
    delegation = make_delegation(app_session)
    target = delegation.id if twice else uuid.uuid4()
    if twice:
        revoke(app_session, target, actor=events.CLI)
    before = audit_events(app_session)
    with pytest.raises(DelegationError):
        revoke(app_session, target, actor=events.CLI)
    assert audit_events(app_session) == before


def test_revocation_event_needs_a_revoked_delegation(app_session: Session) -> None:
    with pytest.raises(ValueError, match="not revoked"):
        events.delegation_revoked(app_session, make_delegation(app_session), actor=events.CLI)


@pytest.mark.parametrize("status", ["allowed", "denied", "pending_approval"])
def test_payment_event_needs_a_payment_outcome(app_session: Session, status: str) -> None:
    action = ActionRequest(id=uuid.uuid4(), agent_id=uuid.uuid4(), status=status)
    with pytest.raises(ValueError, match="no payment outcome"):
        events.action_paid(app_session, action)


@pytest.mark.parametrize("status", ["allowed", "approved", "executed", "failed"])
def test_cancel_event_needs_a_cancelled_request(app_session: Session, status: str) -> None:
    action = ActionRequest(id=uuid.uuid4(), agent_id=uuid.uuid4(), status=status)
    with pytest.raises(ValueError, match="not cancelled"):
        events.action_cancelled(app_session, action, reason="AGENT_FROZEN")


def test_cancel_is_not_a_payment_outcome(app_session: Session) -> None:
    """A released hold has its own event; `action_paid` must not log it as a payment."""
    action = ActionRequest(id=uuid.uuid4(), agent_id=uuid.uuid4(), status="cancelled")
    with pytest.raises(ValueError, match="no payment outcome"):
        events.action_paid(app_session, action)


def test_cancel_event_payload(app_session: Session) -> None:
    action = ActionRequest(
        id=uuid.uuid4(), agent_id=uuid.uuid4(), status="cancelled", payment_ref="mock_abc"
    )
    events.action_cancelled(app_session, action, reason="AGENT_FROZEN")
    assert audit_events(app_session)[-1] == (
        "action.cancelled",
        "gateway",
        {"action_id": str(action.id), "payment_ref": "mock_abc", "reason": "AGENT_FROZEN"},
    )


def test_actor_names() -> None:
    some_id = uuid.UUID("0b5e7c1e-8a52-4b0e-9a3c-6f1d2e3a4b5c")
    assert events.principal_actor(some_id) == f"principal:{some_id}"
    assert events.agent_actor(some_id) == f"agent:{some_id}"
