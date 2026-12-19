"""A small, fully logged world for audit tests: rows plus the events that record them."""

import datetime as dt
import uuid
from dataclasses import dataclass

from sqlalchemy.orm import Session

from agentguard.audit import events
from agentguard.core.crypto import generate_keypair
from agentguard.db.models import ActionRequest, Agent, Delegation, Principal
from agentguard.delegation.schema import DelegationPayload
from agentguard.delegation.service import issue, sign_delegation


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
        if outcome == "cancelled":
            events.action_cancelled(session, action, reason="AGENT_FROZEN")
        else:
            events.action_paid(session, action)
    return action


def record_pending(session: Session, delegation: Delegation) -> ActionRequest:
    """What the gateway records for a request above the approval threshold."""
    action = ActionRequest(
        id=uuid.uuid4(),
        agent_id=delegation.agent_id,
        delegation_id=delegation.id,
        merchant="trains.example",
        amount_minor=6_000,
        currency="USD",
        purpose="travel",
        status="pending_approval",
        decision_reason="NEEDS_APPROVAL",
        created_at=dt.datetime.now(dt.UTC),
    )
    session.add(action)
    session.flush()
    events.action_decided(session, action)
    return action


def build_world(session: Session) -> World:
    """Everything recorded the way the CLI and gateway record it: a principal and agent,
    a delegation, one executed payment and one whose outcome is unknown (7 log entries)."""
    principal, agent, private_key = register(session)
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
    delegation = issue(session, payload, sign_delegation(payload, private_key))
    return World(
        principal,
        agent,
        delegation,
        paid=record_payment(session, delegation, "executed"),
        unknown=record_payment(session, delegation, None),
    )
