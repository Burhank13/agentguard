"""HTTP endpoints for issuing, reading and revoking delegations.

Every endpoint demands proof: a principal's signature, or the operator token.
"""

import datetime as dt
import uuid
from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, status
from pydantic import BaseModel, ConfigDict, Field
from sqlalchemy.orm import Session

from agentguard.audit import events
from agentguard.db.models import Delegation
from agentguard.db.session import get_session
from agentguard.delegation.schema import DelegationPayload
from agentguard.delegation.service import (
    DelegationError,
    Problem,
    check_revocation_signature,
    issue,
    revoke,
    verify_delegation,
)
from agentguard.gateway.auth import is_operator, require_operator

router = APIRouter(prefix="/delegations", tags=["delegations"])

SessionDep = Annotated[Session, Depends(get_session)]
Signature = Annotated[str, Field(max_length=200)]


class IssueRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    payload: DelegationPayload
    signature: Signature


class RevokeRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    signature: Signature


class DelegationView(BaseModel):
    """A stored delegation. `payload_json` is the exact signed text, so clients can verify it."""

    id: uuid.UUID
    status: str  # "VALID" or the Problem code that makes it invalid
    revoked_at: dt.datetime | None
    payload_json: str
    signature: str


@router.post("", status_code=status.HTTP_201_CREATED)
def issue_delegation(body: IssueRequest, session: SessionDep) -> DelegationView:
    """Store a delegation signed by its principal."""
    delegation = issue(session, body.payload, body.signature)
    session.commit()
    return _view(session, delegation)


@router.get("/{delegation_id}", dependencies=[Depends(require_operator)])
def get_delegation(delegation_id: uuid.UUID, session: SessionDep) -> DelegationView:
    """Return a delegation and whether it is currently valid. Operator only."""
    delegation = session.get(Delegation, delegation_id)
    if delegation is None:
        raise DelegationError(Problem.NOT_FOUND, str(delegation_id))
    return _view(session, delegation)


@router.post("/{delegation_id}/revoke")
def revoke_delegation(
    delegation_id: uuid.UUID,
    session: SessionDep,
    operator: Annotated[bool, Depends(is_operator)],
    body: RevokeRequest | None = None,
) -> DelegationView:
    """Revoke with the principal's signature, or as the operator."""
    actor = events.OPERATOR
    if not operator:
        if body is None:
            raise HTTPException(
                status.HTTP_401_UNAUTHORIZED,
                "send the principal's revocation signature or an operator token",
                headers={"WWW-Authenticate": "Bearer"},
            )
        signed = check_revocation_signature(session, delegation_id, body.signature)
        actor = events.principal_actor(signed.principal_id)
    delegation = revoke(session, delegation_id, actor=actor)
    session.commit()
    return _view(session, delegation)


def _view(session: Session, delegation: Delegation) -> DelegationView:
    result = verify_delegation(session, delegation.id)
    revoked_at = delegation.revoked_at
    return DelegationView(
        id=delegation.id,
        status="VALID" if result.ok else str(result.problem),
        revoked_at=revoked_at.astimezone(dt.UTC) if revoked_at else None,
        payload_json=delegation.payload_json,
        signature=delegation.signature,
    )
