"""The circuit breaker: freeze, unfreeze, and the principal's signature for unfreezing."""

import datetime as dt
import uuid

import pytest
from fastapi.testclient import TestClient
from sqlalchemy.orm import Session

from agentguard.core.crypto import generate_keypair
from agentguard.db.models import ActionRequest, Agent
from agentguard.monitor.breaker import (
    BreakerError,
    Problem,
    check_unfreeze_signature,
    freeze,
    sign_unfreeze,
    unfreeze,
    unfreeze_bytes,
)
from agentguard.payments.mock import MockPaymentAdapter
from tests.conftest import audit_events
from tests.test_api_pay import NOW, Clock, World, decided, pay

pytestmark = pytest.mark.db

LATER = NOW + dt.timedelta(minutes=30)


def agent_of(session: Session, world: World) -> Agent:
    return session.get_one(Agent, world.agent.id, populate_existing=True)


def freeze_it(session: Session, world: World, at: dt.datetime = NOW) -> bool:
    return freeze(session, world.agent.id, reason="repeated_denials", actor="gateway", now=at)


def problem_of(caught: pytest.ExceptionInfo[BreakerError]) -> Problem:
    return caught.value.problem


# --- freeze ------------------------------------------------------------------------------


def test_freeze_sets_status_and_logs_it(app_session: Session, world: World) -> None:
    assert freeze_it(app_session, world) is True
    agent = agent_of(app_session, world)
    assert (agent.status, agent.frozen_at) == ("frozen", NOW)
    assert agent.freeze_id is not None
    assert audit_events(app_session, "agent.") == [
        (
            "agent.frozen",
            "gateway",
            {
                "agent_id": str(world.agent.id),
                "reason": "repeated_denials",
                "frozen_at": "2026-12-09T12:00:00.000000Z",
                "freeze_id": str(agent.freeze_id),
            },
        )
    ]


def test_each_freeze_gets_its_own_id_and_unfreeze_clears_it(
    app_session: Session, world: World
) -> None:
    freeze_it(app_session, world)
    first = agent_of(app_session, world).freeze_id
    unfreeze(app_session, world.agent.id, actor="operator", now=LATER)
    assert agent_of(app_session, world).freeze_id is None
    freeze_it(app_session, world, at=LATER)
    second = agent_of(app_session, world).freeze_id
    assert None not in (first, second)
    assert first != second


def test_freeze_uses_the_id_it_is_given(app_session: Session, world: World) -> None:
    """The monitor names the freeze first, so the alerts behind it can carry the id."""
    given = uuid.uuid4()
    freeze(
        app_session, world.agent.id, reason="velocity", actor="gateway", now=NOW, freeze_id=given
    )
    assert agent_of(app_session, world).freeze_id == given


def test_freezing_a_frozen_agent_keeps_its_freeze_id(app_session: Session, world: World) -> None:
    freeze_it(app_session, world)
    first = agent_of(app_session, world).freeze_id
    assert freeze_it(app_session, world, at=LATER) is False
    assert agent_of(app_session, world).freeze_id == first


def test_freezing_a_frozen_agent_changes_nothing(app_session: Session, world: World) -> None:
    freeze_it(app_session, world)
    assert freeze_it(app_session, world, at=LATER) is False
    assert agent_of(app_session, world).frozen_at == NOW  # the first freeze still stands
    assert len(audit_events(app_session, "agent.frozen")) == 1


@pytest.mark.parametrize("reason", ["", "   ", "x" * 201])
def test_freeze_needs_a_reason(app_session: Session, world: World, reason: str) -> None:
    with pytest.raises(ValueError, match="reason"):
        freeze(app_session, world.agent.id, reason=reason, actor="gateway", now=NOW)
    assert agent_of(app_session, world).status == "active"


def test_freeze_unknown_agent(app_session: Session) -> None:
    with pytest.raises(BreakerError) as caught:
        freeze(app_session, uuid.uuid4(), reason="velocity", actor="gateway", now=NOW)
    assert problem_of(caught) is Problem.NOT_FOUND


# --- unfreeze ----------------------------------------------------------------------------


def test_unfreeze_clears_status_and_logs_which_freeze_it_lifted(
    app_session: Session, world: World
) -> None:
    freeze_it(app_session, world)
    unfreeze(app_session, world.agent.id, actor="operator", now=LATER)
    agent = agent_of(app_session, world)
    assert (agent.status, agent.frozen_at) == ("active", None)
    assert audit_events(app_session, "agent.unfrozen") == [
        (
            "agent.unfrozen",
            "operator",
            {
                "agent_id": str(world.agent.id),
                "frozen_at": "2026-12-09T12:00:00.000000Z",
                "unfrozen_at": "2026-12-09T12:30:00.000000Z",
            },
        )
    ]


def test_unfreeze_an_active_agent_is_refused(app_session: Session, world: World) -> None:
    with pytest.raises(BreakerError, match="is not frozen") as caught:
        unfreeze(app_session, world.agent.id, actor="operator", now=NOW)
    assert problem_of(caught) is Problem.NOT_FROZEN
    assert audit_events(app_session, "agent.") == []


def test_unfreeze_unknown_agent(app_session: Session) -> None:
    with pytest.raises(BreakerError) as caught:
        unfreeze(app_session, uuid.uuid4(), actor="operator", now=NOW)
    assert problem_of(caught) is Problem.NOT_FOUND


def test_unfreeze_of_a_named_freeze_refuses_a_later_one(app_session: Session, world: World) -> None:
    """Signed for the freeze at NOW; by the time it arrives, the agent was unfrozen and
    frozen again at LATER. Lifting that new freeze is not what was signed for."""
    freeze_it(app_session, world)
    unfreeze(app_session, world.agent.id, actor="operator", now=NOW)
    freeze_it(app_session, world, at=LATER)
    with pytest.raises(BreakerError) as caught:
        unfreeze(app_session, world.agent.id, actor="principal:x", now=LATER, frozen_at=NOW)
    assert problem_of(caught) is Problem.FROZEN_AGAIN
    assert str(caught.value) == (
        f"agent {world.agent.id} was frozen again at 2026-12-09T12:30:00.000000Z; this "
        "unfreeze was signed for the freeze at 2026-12-09T12:00:00.000000Z"
    )
    assert agent_of(app_session, world).status == "frozen"


# --- the principal's unfreeze signature --------------------------------------------------


def test_what_the_principal_signs(world: World) -> None:
    assert unfreeze_bytes(world.agent.id, NOW) == (
        b'{"action":"unfreeze_agent","agent_id":"'
        + str(world.agent.id).encode()
        + b'","frozen_at":"2026-12-09T12:00:00.000000Z"}'
    )


def test_principal_signature_is_accepted(app_session: Session, world: World) -> None:
    freeze_it(app_session, world)
    signature = sign_unfreeze(world.agent.id, NOW, world.principal_keys.private_key)
    principal_id = check_unfreeze_signature(app_session, world.agent.id, NOW, signature)
    assert principal_id == world.agent.principal_id


@pytest.mark.parametrize(
    "who", ["agent", "stranger", "other_principal"], ids=lambda who: f"signed_by_{who}"
)
def test_nobody_else_can_sign_an_unfreeze(app_session: Session, world: World, who: str) -> None:
    freeze_it(app_session, world)
    if who == "agent":  # the frozen agent trying to free itself
        key = world.agent_keys.private_key
    elif who == "stranger":
        key = generate_keypair().private_key
    else:  # a real principal, but not this agent's
        key = World(app_session).principal_keys.private_key
    signature = sign_unfreeze(world.agent.id, NOW, key)
    with pytest.raises(BreakerError) as caught:
        check_unfreeze_signature(app_session, world.agent.id, NOW, signature)
    assert problem_of(caught) is Problem.BAD_SIGNATURE


def test_old_unfreeze_signature_cannot_lift_a_new_freeze(
    app_session: Session, world: World
) -> None:
    """Replay: the signature that lifted the first freeze is useless against the second."""
    freeze_it(app_session, world)
    old = sign_unfreeze(world.agent.id, NOW, world.principal_keys.private_key)
    check_unfreeze_signature(app_session, world.agent.id, NOW, old)
    unfreeze(app_session, world.agent.id, actor="principal:x", now=NOW, frozen_at=NOW)
    freeze_it(app_session, world, at=LATER)

    # Honest about what it was signed for: a real signature, for a freeze that is over.
    check_unfreeze_signature(app_session, world.agent.id, NOW, old)
    with pytest.raises(BreakerError) as caught:
        unfreeze(app_session, world.agent.id, actor="principal:x", now=LATER, frozen_at=NOW)
    assert problem_of(caught) is Problem.FROZEN_AGAIN
    # Passed off as made for the new freeze: not what the principal signed.
    with pytest.raises(BreakerError) as caught:
        check_unfreeze_signature(app_session, world.agent.id, LATER, old)
    assert problem_of(caught) is Problem.BAD_SIGNATURE
    assert agent_of(app_session, world).status == "frozen"


def test_signature_check_is_only_about_who_signed(app_session: Session, world: World) -> None:
    """On an active agent the signature still checks out; `unfreeze` then says NOT_FROZEN."""
    signature = sign_unfreeze(world.agent.id, NOW, world.principal_keys.private_key)
    check_unfreeze_signature(app_session, world.agent.id, NOW, signature)
    with pytest.raises(BreakerError) as caught:
        unfreeze(app_session, world.agent.id, actor="principal:x", now=NOW, frozen_at=NOW)
    assert problem_of(caught) is Problem.NOT_FROZEN


def test_signature_check_on_an_unknown_agent(app_session: Session) -> None:
    with pytest.raises(BreakerError) as caught:
        check_unfreeze_signature(app_session, uuid.uuid4(), NOW, "sig")
    assert problem_of(caught) is Problem.NOT_FOUND


# --- what a freeze does to payments ------------------------------------------------------


def test_frozen_agent_is_denied_until_unfrozen(
    client: TestClient,
    world: World,
    clock: Clock,
    adapter: MockPaymentAdapter,
    app_session: Session,
) -> None:
    assert decided(pay(client, world, clock))["status"] == "executed"
    freeze_it(app_session, world)

    refused = decided(pay(client, world, clock))
    assert (refused["status"], refused["reason"]) == ("denied", "AGENT_FROZEN")
    assert len(adapter.payments) == 1

    unfreeze(app_session, world.agent.id, actor="operator", now=NOW)
    assert decided(pay(client, world, clock))["status"] == "executed"
    assert len(adapter.payments) == 2


def test_freeze_leaves_pending_approvals_alone(
    client: TestClient, world: World, clock: Clock, app_session: Session
) -> None:
    """They stay pending; approving one while frozen re-checks and rejects it (see the
    approval service tests)."""
    response = pay(client, world, clock, amount_minor=6_000)
    assert response.status_code == 202
    freeze_it(app_session, world)
    action = app_session.get_one(ActionRequest, uuid.UUID(response.json()["id"]))
    app_session.refresh(action)
    assert action.status == "pending_approval"
