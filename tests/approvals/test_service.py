"""The approval service: approve (with the policy checked again), reject, and expiry.

Pending requests are created the real way, through `POST /actions/pay`; decisions are
then made by calling the service directly, as the API and CLI will in Step 4.3.
"""

import datetime as dt
import uuid
from typing import Any

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import text
from sqlalchemy.orm import Session

from agentguard.approvals.service import (
    ApprovalError,
    Outcome,
    Problem,
    approve,
    approve_and_pay,
    expire_pending,
    expires_at,
    pending,
    reject,
)
from agentguard.db.models import ActionRequest, Approval, Delegation
from agentguard.delegation.service import revoke
from agentguard.payments.mock import MockPaymentAdapter
from agentguard.spending import PaymentOutcomeUnknown
from tests.conftest import audit_events
from tests.test_api_pay import NOW, BrokenAdapter, Clock, World, decided, pay

pytestmark = pytest.mark.db

TTL = dt.timedelta(minutes=15)
HUMAN = "operator"


def ask(
    client: TestClient,
    world: World,
    clock: Clock,
    amount_minor: int = 6_000,
    delegation: Delegation | None = None,
) -> uuid.UUID:
    """The agent asks for a payment above the 50.00 threshold; returns the pending id."""
    response = pay(client, world, clock, amount_minor=amount_minor, delegation=delegation)
    assert response.status_code == 202, response.text
    return uuid.UUID(response.json()["id"])


def decide(
    session: Session, action_id: uuid.UUID, at: dt.datetime = NOW, *, how: Any = approve
) -> Outcome:
    outcome: Outcome = how(session, action_id, actor=HUMAN, now=at, approval_ttl=TTL)
    return outcome


def decision_events(session: Session) -> list[tuple[str, str, dict[str, Any]]]:
    return [e for e in audit_events(session, "action.") if e[0] != "action.decided"]


# --- approve -----------------------------------------------------------------------------


def test_approve_then_pay(
    client: TestClient,
    world: World,
    clock: Clock,
    adapter: MockPaymentAdapter,
    app_session: Session,
) -> None:
    action_id = ask(client, world, clock)
    outcome = approve_and_pay(
        app_session, adapter, action_id, actor=HUMAN, now=NOW, approval_ttl=TTL
    )
    assert outcome.action.status == "executed"
    assert outcome.approval.decision == "approved"
    assert (outcome.approval.decided_by, outcome.approval.reason) == (HUMAN, None)
    assert outcome.action.payment_ref is not None
    assert [(p.ref, p.amount_minor) for p in adapter.payments] == [(str(action_id), 6_000)]

    [approved, executed] = decision_events(app_session)
    assert approved == (
        "action.approved",
        HUMAN,
        {
            "action_id": str(action_id),
            "approval_id": str(outcome.approval.id),
            "reason": None,
            "decided_at": "2026-12-09T12:00:00.000000Z",
        },
    )
    assert executed[:2] == ("action.executed", "gateway")


def test_approved_payment_keeps_counting_toward_the_cap(
    client: TestClient,
    world: World,
    clock: Clock,
    adapter: MockPaymentAdapter,
    app_session: Session,
) -> None:
    action_id = ask(client, world, clock)
    approve_and_pay(app_session, adapter, action_id, actor=HUMAN, now=NOW, approval_ttl=TTL)
    assert decided(pay(client, world, clock, amount_minor=4_001))["reason"] == "OVER_CAP"
    assert decided(pay(client, world, clock, amount_minor=4_000))["status"] == "executed"


def test_approval_is_possible_until_the_last_moment(
    client: TestClient, world: World, clock: Clock, app_session: Session
) -> None:
    action_id = ask(client, world, clock)
    last_moment = NOW + TTL - dt.timedelta(microseconds=1)
    assert decide(app_session, action_id, last_moment).action.status == "approved"


def test_declined_after_approval_is_failed(
    client: TestClient,
    world: World,
    clock: Clock,
    adapter: MockPaymentAdapter,
    app_session: Session,
) -> None:
    response = pay(client, world, clock, merchant="declines.example", amount_minor=6_000)
    action_id = uuid.UUID(response.json()["id"])
    outcome = approve_and_pay(
        app_session, adapter, action_id, actor=HUMAN, now=NOW, approval_ttl=TTL
    )
    assert outcome.action.status == "failed"
    assert outcome.detail == "declined by mock"


def test_unknown_outcome_leaves_it_approved_and_reserving(
    client: TestClient, world: World, clock: Clock, app_session: Session
) -> None:
    action_id = ask(client, world, clock)
    with pytest.raises(PaymentOutcomeUnknown):
        approve_and_pay(
            app_session, BrokenAdapter(), action_id, actor=HUMAN, now=NOW, approval_ttl=TTL
        )
    row = app_session.get_one(ActionRequest, action_id, populate_existing=True)
    assert (row.status, row.payment_ref) == ("approved", None)
    assert [e[0] for e in decision_events(app_session)] == [
        "action.approved",
        "action.outcome_unknown",
    ]
    # Still counts: the money may have moved.
    assert decided(pay(client, world, clock, amount_minor=4_001))["reason"] == "OVER_CAP"


# --- the policy is checked again when approving -------------------------------------------


def rejected_because(outcome: Outcome) -> tuple[str, str, str | None]:
    return (outcome.action.status, outcome.approval.decided_by, outcome.approval.reason)


def test_revoked_delegation_is_rejected_not_paid(
    client: TestClient, world: World, clock: Clock, app_session: Session
) -> None:
    action_id = ask(client, world, clock)
    revoke(app_session, world.delegation.id, actor="cli", now=NOW)
    outcome = decide(app_session, action_id)
    # The human asked to approve; the gateway refused to let it through.
    assert rejected_because(outcome) == ("rejected", HUMAN, "DELEGATION_INVALID")
    assert outcome.detail == "delegation is no longer valid: REVOKED"


def test_expired_delegation_is_rejected(
    client: TestClient, world: World, clock: Clock, app_session: Session
) -> None:
    short = world.grant(expires_at=NOW + dt.timedelta(minutes=5))
    response = pay(client, world, clock, delegation=short, amount_minor=6_000)
    action_id = uuid.UUID(response.json()["id"])
    outcome = decide(app_session, action_id, NOW + dt.timedelta(minutes=10))
    assert rejected_because(outcome) == ("rejected", HUMAN, "DELEGATION_INVALID")
    assert outcome.detail.endswith("EXPIRED")


def test_frozen_agent_is_rejected(
    client: TestClient, world: World, clock: Clock, app_session: Session
) -> None:
    action_id = ask(client, world, clock)
    app_session.execute(
        text("UPDATE agents SET status = 'frozen' WHERE id = :id"), {"id": world.agent.id}
    )
    assert rejected_because(decide(app_session, action_id)) == ("rejected", HUMAN, "AGENT_FROZEN")


def test_cap_used_up_meanwhile_is_rejected(
    client: TestClient, world: World, clock: Clock, app_session: Session
) -> None:
    # Normally unreachable (the pending amount is reserved), so the spend is planted
    # directly: a payment recorded without going through the reservation.
    action_id = ask(client, world, clock)
    app_session.add(
        ActionRequest(
            agent_id=world.agent.id,
            delegation_id=world.delegation.id,
            merchant="trains.example",
            amount_minor=4_001,
            currency="USD",
            purpose="travel",
            status="allowed",
            decision_reason="OK",
            created_at=NOW,
        )
    )
    app_session.flush()
    outcome = decide(app_session, action_id)
    assert rejected_because(outcome) == ("rejected", HUMAN, "OVER_CAP")
    assert outcome.detail == "amount 6000 exceeds remaining 5999"


def test_its_own_reservation_does_not_count_against_it(
    client: TestClient, world: World, clock: Clock, app_session: Session
) -> None:
    # 60.00 + 40.00 is exactly the cap; counting the 60.00 twice would reject it.
    action_id = ask(client, world, clock)
    assert decided(pay(client, world, clock, amount_minor=4_000))["status"] == "executed"
    assert decide(app_session, action_id).action.status == "approved"


# --- reject ------------------------------------------------------------------------------


def test_reject(client: TestClient, world: World, clock: Clock, app_session: Session) -> None:
    action_id = ask(client, world, clock)
    outcome = decide(app_session, action_id, how=reject)
    assert rejected_because(outcome) == ("rejected", HUMAN, None)
    [(event, actor, payload)] = decision_events(app_session)
    assert (event, actor, payload["reason"]) == ("action.rejected", HUMAN, None)


def test_rejected_request_frees_the_cap(
    client: TestClient, world: World, clock: Clock, app_session: Session
) -> None:
    action_id = ask(client, world, clock)
    decide(app_session, action_id, how=reject)
    assert decided(pay(client, world, clock, amount_minor=5_000))["status"] == "executed"
    assert decided(pay(client, world, clock, amount_minor=5_000))["status"] == "executed"


# --- expiry --------------------------------------------------------------------------------


@pytest.mark.parametrize("how", [approve, reject])
def test_late_decision_finds_it_expired(
    client: TestClient, world: World, clock: Clock, app_session: Session, how: Any
) -> None:
    action_id = ask(client, world, clock)
    outcome = decide(app_session, action_id, NOW + TTL, how=how)
    assert outcome.expired
    assert rejected_because(outcome) == ("rejected", "gateway", "EXPIRED")


def test_sweep_expires_only_stale_requests(
    client: TestClient, world: World, clock: Clock, app_session: Session
) -> None:
    old = ask(client, world, clock)
    clock.now = NOW + dt.timedelta(minutes=10)
    young = ask(client, world, clock, delegation=world.grant())  # its own cap

    swept = expire_pending(app_session, now=NOW + TTL, approval_ttl=TTL)
    assert [o.action.id for o in swept] == [old]
    assert rejected_because(swept[0]) == ("rejected", "gateway", "EXPIRED")
    assert [a.id for a in pending(app_session)] == [young]
    # Running it again finds nothing new.
    assert expire_pending(app_session, now=NOW + TTL, approval_ttl=TTL) == []


def test_pending_lists_oldest_first_and_filters_by_agent(
    client: TestClient, world: World, clock: Clock, app_session: Session
) -> None:
    first = ask(client, world, clock)
    clock.now = NOW + dt.timedelta(seconds=1)
    second = ask(client, world, clock, delegation=world.grant())
    other = World(app_session)
    third = ask(client, other, clock)

    assert [a.id for a in pending(app_session)][-3:] == [first, second, third]
    assert [a.id for a in pending(app_session, agent_id=world.agent.id)] == [first, second]
    assert expires_at(pending(app_session, agent_id=other.agent.id)[0], TTL) == clock.now + TTL


# --- what cannot be decided ----------------------------------------------------------------


@pytest.mark.parametrize("how", [approve, reject])
def test_decision_is_final(
    client: TestClient, world: World, clock: Clock, app_session: Session, how: Any
) -> None:
    action_id = ask(client, world, clock)
    decide(app_session, action_id, how=reject)
    with pytest.raises(ApprovalError) as caught:
        decide(app_session, action_id, how=how)
    assert caught.value.problem is Problem.NOT_PENDING
    assert app_session.query(Approval).filter_by(action_request_id=action_id).count() == 1


@pytest.mark.parametrize("amount_minor", [2_000, 20_000])  # allowed, denied
@pytest.mark.parametrize("how", [approve, reject])
def test_only_pending_requests_can_be_decided(
    client: TestClient,
    world: World,
    clock: Clock,
    app_session: Session,
    how: Any,
    amount_minor: int,
) -> None:
    action_id = uuid.UUID(decided(pay(client, world, clock, amount_minor=amount_minor))["id"])
    with pytest.raises(ApprovalError) as caught:
        decide(app_session, action_id, how=how)
    assert caught.value.problem is Problem.NOT_PENDING


@pytest.mark.parametrize("how", [approve, reject])
def test_unknown_request(app_session: Session, how: Any) -> None:
    with pytest.raises(ApprovalError) as caught:
        decide(app_session, uuid.uuid4(), how=how)
    assert caught.value.problem is Problem.NOT_FOUND
