"""Hold, re-check, then capture: a freeze or revocation in the gap releases the hold.

The hooked adapter freezes the agent or revokes the delegation right after the money is
held, i.e. after the gateway decided to allow the payment but before it is taken. Here
everything runs in one rolled-back session; `test_live_gateway.py` shows the same with
separate transactions and the row locks between them.
"""

import datetime as dt
import uuid
from collections.abc import Callable

import pytest
from fastapi.testclient import TestClient
from sqlalchemy.orm import Session

from agentguard.approvals.service import approve_and_pay
from agentguard.audit import events
from agentguard.audit.verifier import verify_log
from agentguard.db.models import ActionRequest
from agentguard.delegation.service import revoke
from agentguard.gateway.actions import get_payment_adapter
from agentguard.gateway.app import app
from agentguard.monitor.breaker import freeze
from agentguard.spending import PaymentOutcomeUnknown
from tests.payments.hooked import HookedAdapter
from tests.test_api_pay import NOW, Clock, World, action_events, decided, pay, stored

pytestmark = pytest.mark.db

TTL = dt.timedelta(minutes=15)


def freezer(session: Session, world: World) -> Callable[[], None]:
    def freeze_now() -> None:
        freeze(session, world.agent.id, reason="TEST", actor=events.OPERATOR, now=NOW)

    return freeze_now


def revoker(session: Session, world: World) -> Callable[[], None]:
    def revoke_now() -> None:
        revoke(session, world.delegation.id, actor=events.OPERATOR)

    return revoke_now


def use(hooked: HookedAdapter) -> HookedAdapter:
    app.dependency_overrides[get_payment_adapter] = lambda: hooked
    return hooked


# --- the gap is closed -------------------------------------------------------------------


@pytest.mark.parametrize(
    ("make_hook", "reason"),
    [(freezer, "AGENT_FROZEN"), (revoker, "DELEGATION_REVOKED")],
)
def test_change_between_hold_and_capture_releases_the_hold(
    client: TestClient,
    world: World,
    clock: Clock,
    app_session: Session,
    make_hook: Callable[[Session, World], Callable[[], None]],
    reason: str,
) -> None:
    hooked = use(HookedAdapter(after_hold=make_hook(app_session, world)))
    response = pay(client, world, clock, amount_minor=5_000)

    result = decided(response)
    assert (result["status"], result["reason"]) == ("cancelled", "OK")  # OK: it was allowed
    assert result["detail"] == f"hold released: {reason}"
    [payment] = hooked.payments
    assert payment.state == "released"  # held, never taken
    assert result["payment_reference"] == payment.result.reference

    row = stored(app_session, response)
    assert (row.status, row.payment_ref) == ("cancelled", payment.result.reference)
    assert action_events(app_session)[-1] == (
        "action.cancelled",
        "gateway",
        {"action_id": result["id"], "payment_ref": payment.result.reference, "reason": reason},
    )
    # This world's principal and agent were made without registration events, so only
    # the chain and the findings about this payment are checked.
    report = verify_log(app_session)
    assert report.chain.ok
    assert not [f for f in report.findings if f.subject == f"action:{result['id']}"]


def test_unchanged_agent_and_delegation_are_captured(
    client: TestClient, world: World, clock: Clock, app_session: Session
) -> None:
    """The re-check passes when nothing changed: the ordinary path, through the hook."""
    calls: list[str] = []
    hooked = use(HookedAdapter(after_hold=lambda: calls.append("held")))
    result = decided(pay(client, world, clock))
    assert (result["status"], calls) == ("executed", ["held"])
    assert hooked.payments[0].state == "captured"


def test_cancelled_payment_frees_the_cap(
    client: TestClient, world: World, clock: Clock, app_session: Session
) -> None:
    """After a revoke nothing else can be paid on it anyway; a freeze can be lifted, so
    the freeze is the case where the freed cap shows."""
    use(HookedAdapter(after_hold=freezer(app_session, world)))
    assert decided(pay(client, world, clock, amount_minor=5_000))["status"] == "cancelled"
    world.agent.status, world.agent.frozen_at = "active", None  # as an unfreeze would
    app_session.flush()
    use(HookedAdapter())
    for _ in range(2):  # the whole 10,000 cap is still there
        assert decided(pay(client, world, clock, amount_minor=5_000))["status"] == "executed"


# --- the release itself goes wrong -------------------------------------------------------


def test_release_timeout_is_an_unknown_outcome(
    client: TestClient, world: World, clock: Clock, app_session: Session
) -> None:
    hooked = use(HookedAdapter(after_hold=freezer(app_session, world), release_fails=True))
    response = pay(client, world, clock, amount_minor=5_000)
    assert response.status_code == 502
    detail = response.json()["detail"]
    assert (detail["status"], detail["detail"]) == ("allowed", "payment outcome unknown")
    assert hooked.payments[0].state == "held"  # the hold may still be there
    row = app_session.get_one(ActionRequest, uuid.UUID(detail["id"]))
    assert (row.status, row.payment_ref) == ("allowed", None)  # keeps counting
    assert [event for event, _, _ in action_events(app_session)] == [
        "action.decided",
        "action.outcome_unknown",
    ]


# --- after a human approved --------------------------------------------------------------


def test_freeze_between_approval_hold_and_capture_releases_the_hold(
    client: TestClient, world: World, clock: Clock, app_session: Session
) -> None:
    response = pay(client, world, clock, amount_minor=6_000)  # above the 50.00 threshold
    assert response.status_code == 202
    action_id = uuid.UUID(response.json()["id"])

    hooked = HookedAdapter(after_hold=freezer(app_session, world))
    outcome = approve_and_pay(
        app_session, hooked, action_id, actor="operator", now=NOW, approval_ttl=TTL
    )
    assert outcome.approval.decision == "approved"  # the human said yes...
    assert outcome.action.status == "cancelled"  # ...but the agent was frozen before capture
    assert outcome.detail == "hold released: AGENT_FROZEN"
    assert hooked.payments[0].state == "released"
    assert [event for event, _, _ in action_events(app_session)][-2:] == [
        "action.approved",
        "action.cancelled",
    ]


def test_approval_release_timeout_raises_unknown_outcome(
    client: TestClient, world: World, clock: Clock, app_session: Session
) -> None:
    response = pay(client, world, clock, amount_minor=6_000)
    action_id = uuid.UUID(response.json()["id"])
    hooked = HookedAdapter(after_hold=freezer(app_session, world), release_fails=True)
    with pytest.raises(PaymentOutcomeUnknown):
        approve_and_pay(app_session, hooked, action_id, actor="operator", now=NOW, approval_ttl=TTL)
    row = stored(app_session, response)
    assert row.status == "approved"
