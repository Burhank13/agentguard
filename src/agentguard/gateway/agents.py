"""HTTP endpoints for an agent's standing: read it, and lift a freeze.

Unfreezing is human only: the agent's principal, signing `{"action":"unfreeze_agent",
"agent_id":"<id>","frozen_at":"<when the freeze began>"}`, or the operator token. The
agent has neither, so a frozen agent cannot free itself.
"""

import datetime as dt
import uuid
from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, status
from pydantic import BaseModel, ConfigDict, Field
from sqlalchemy.orm import Session

from agentguard.audit import events
from agentguard.db.models import Agent
from agentguard.db.session import get_session
from agentguard.gateway.agent_auth import utc_now
from agentguard.gateway.auth import is_operator, require_operator
from agentguard.monitor.breaker import (
    BreakerError,
    Problem,
    check_unfreeze_signature,
    unfreeze,
)

router = APIRouter(prefix="/agents", tags=["agents"])

SessionDep = Annotated[Session, Depends(get_session)]


class UnfreezeRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    signature: Annotated[str, Field(max_length=200)]


class AgentView(BaseModel):
    id: uuid.UUID
    principal_id: uuid.UUID
    status: str  # active or frozen
    frozen_at: dt.datetime | None  # what the principal signs to unfreeze


@router.get("/{agent_id}", dependencies=[Depends(require_operator)])
def get_agent(agent_id: uuid.UUID, session: SessionDep) -> AgentView:
    """An agent's status. Operator only."""
    agent = session.get(Agent, agent_id)
    if agent is None:
        raise BreakerError(Problem.NOT_FOUND, f"no agent {agent_id}")
    return _view(agent)


@router.post("/{agent_id}/unfreeze")
def unfreeze_agent(
    agent_id: uuid.UUID,
    session: SessionDep,
    now: Annotated[dt.datetime, Depends(utc_now)],
    operator: Annotated[bool, Depends(is_operator)],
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
    return _view(agent)


def _view(agent: Agent) -> AgentView:
    return AgentView(
        id=agent.id,
        principal_id=agent.principal_id,
        status=agent.status,
        frozen_at=agent.frozen_at.astimezone(dt.UTC) if agent.frozen_at else None,
    )
