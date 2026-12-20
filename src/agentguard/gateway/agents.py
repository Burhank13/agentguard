"""HTTP endpoints for an agent's standing: read it, and lift a freeze.

Reading: the operator token, or the agent's principal signing `{"action":"read_agent",
"agent_id":…,"signed_at":…}` in the `X-Signed-At` / `X-Principal-Signature` headers. The
view includes the freeze's `frozen_at` and the alerts behind it, so the principal sees why
the agent was frozen before signing the unfreeze, which binds to that `frozen_at`.

Unfreezing is human only: the agent's principal, signing `{"action":"unfreeze_agent",
"agent_id":"<id>","frozen_at":"<when the freeze began>"}`, or the operator token. The
agent has neither, so a frozen agent cannot free itself.
"""

import datetime as dt
import uuid
from typing import Annotated, Any

from fastapi import APIRouter, Depends, Header, HTTPException, status
from pydantic import BaseModel, ConfigDict, Field
from sqlalchemy import select
from sqlalchemy.orm import Session

from agentguard.audit import events
from agentguard.db.models import Agent, Alert
from agentguard.db.session import get_session
from agentguard.gateway.agent_auth import utc_now
from agentguard.gateway.auth import is_operator
from agentguard.monitor.breaker import (
    HEADER_PRINCIPAL_SIGNATURE,
    HEADER_SIGNED_AT,
    BreakerError,
    Problem,
    check_read_signature,
    check_unfreeze_signature,
    unfreeze,
)

router = APIRouter(prefix="/agents", tags=["agents"])

SessionDep = Annotated[Session, Depends(get_session)]
NowDep = Annotated[dt.datetime, Depends(utc_now)]
OperatorDep = Annotated[bool, Depends(is_operator)]


class UnfreezeRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    signature: Annotated[str, Field(max_length=200)]


class AlertView(BaseModel):
    id: uuid.UUID
    rule: str
    severity: str
    details: dict[str, Any]
    created_at: dt.datetime


class AgentView(BaseModel):
    id: uuid.UUID
    principal_id: uuid.UUID
    status: str  # active or frozen
    frozen_at: dt.datetime | None  # what the principal signs to unfreeze
    freeze_id: uuid.UUID | None  # names the current freeze (None for one from before 0011)
    # The monitor's alerts that caused the current freeze; empty when the agent is active
    # or was frozen by hand.
    freeze_alerts: list[AlertView]


@router.get("/{agent_id}")
def get_agent(
    agent_id: uuid.UUID,
    session: SessionDep,
    now: NowDep,
    operator: OperatorDep,
    signed_at: Annotated[str | None, Header(alias=HEADER_SIGNED_AT, max_length=40)] = None,
    signature: Annotated[
        str | None, Header(alias=HEADER_PRINCIPAL_SIGNATURE, max_length=200)
    ] = None,
) -> AgentView:
    """An agent's status, for the operator or the agent's principal."""
    if not operator:
        if signed_at is None or signature is None:
            raise HTTPException(
                status.HTTP_401_UNAUTHORIZED,
                f"send the principal's read signature ({HEADER_SIGNED_AT}, "
                f"{HEADER_PRINCIPAL_SIGNATURE}) or an operator token",
                headers={"WWW-Authenticate": "Bearer"},
            )
        check_read_signature(session, agent_id, signed_at, signature, now=now)
    agent = session.get(Agent, agent_id)
    if agent is None:
        raise BreakerError(Problem.NOT_FOUND, f"no agent {agent_id}")
    return _view(session, agent)


@router.post("/{agent_id}/unfreeze")
def unfreeze_agent(
    agent_id: uuid.UUID,
    session: SessionDep,
    now: NowDep,
    operator: OperatorDep,
    body: UnfreezeRequest | None = None,
) -> AgentView:
    """Lift the agent's freeze, with its principal's signature or as the operator."""
    actor = events.OPERATOR
    frozen_at = None
    if not operator:
        if body is None:
            raise HTTPException(
                status.HTTP_401_UNAUTHORIZED,
                "send the principal's unfreeze signature or an operator token",
                headers={"WWW-Authenticate": "Bearer"},
            )
        principal_id, frozen_at = check_unfreeze_signature(session, agent_id, body.signature)
        actor = events.principal_actor(principal_id)
    agent = unfreeze(session, agent_id, actor=actor, now=now, frozen_at=frozen_at)
    session.commit()
    return _view(session, agent)


def _view(session: Session, agent: Agent) -> AgentView:
    return AgentView(
        id=agent.id,
        principal_id=agent.principal_id,
        status=agent.status,
        frozen_at=agent.frozen_at.astimezone(dt.UTC) if agent.frozen_at else None,
        freeze_id=agent.freeze_id,
        freeze_alerts=_freeze_alerts(session, agent),
    )


def _freeze_alerts(session: Session, agent: Agent) -> list[AlertView]:
    """The alerts that caused the current freeze: those carrying its freeze_id.

    A freeze by hand has none, and so has one from before freeze_id existed.
    """
    if agent.freeze_id is None:
        return []
    rows = session.scalars(
        select(Alert)
        .where(Alert.agent_id == agent.id, Alert.freeze_id == agent.freeze_id)
        .order_by(Alert.rule, Alert.id)
    )
    return [
        AlertView(
            id=row.id,
            rule=row.rule,
            severity=row.severity,
            details=row.details,
            created_at=row.created_at.astimezone(dt.UTC),
        )
        for row in rows
    ]
