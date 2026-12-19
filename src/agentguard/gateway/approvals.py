"""HTTP endpoints for the approval queue: list what waits, approve it, or reject it.

Deciding needs the principal's signature over `{"action":"approve_action"|"reject_action",
"action_id":"<id>"}` or the operator token, exactly like revoking a delegation. The agent
has neither, so it can ask for a payment but never approve its own request.
"""

import datetime as dt
import uuid
from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, Query, status
from pydantic import BaseModel, ConfigDict, Field
from sqlalchemy.orm import Session

from agentguard.approvals.service import (
    Outcome,
    Verdict,
    approve_and_pay,
    check_decision_signature,
    expires_at,
    pending,
    reject,
)
from agentguard.audit import events
from agentguard.config import Settings, get_settings
from agentguard.db.models import ActionRequest
from agentguard.db.session import get_session
from agentguard.gateway.agent_auth import utc_now
from agentguard.gateway.auth import is_operator, require_operator
from agentguard.payments.base import PaymentAdapter
from agentguard.payments.default import get_payment_adapter
from agentguard.spending import PaymentOutcomeUnknown

router = APIRouter(prefix="/approvals", tags=["approvals"])

SessionDep = Annotated[Session, Depends(get_session)]
SettingsDep = Annotated[Settings, Depends(get_settings)]
NowDep = Annotated[dt.datetime, Depends(utc_now)]
OperatorDep = Annotated[bool, Depends(is_operator)]


class DecideRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    signature: Annotated[str, Field(max_length=200)]


class PendingView(BaseModel):
    id: uuid.UUID
    agent_id: uuid.UUID
    delegation_id: uuid.UUID | None
    merchant: str
    amount_minor: int
    currency: str
    purpose: str
    created_at: dt.datetime
    expires_at: dt.datetime
    expired: bool  # past its deadline; the sweep has not rejected it yet


class DecisionView(BaseModel):
    id: uuid.UUID
    status: str  # executed / failed / cancelled after an approval, rejected otherwise
    decided_by: str
    reason: str | None  # why the gateway rejected it, e.g. EXPIRED or OVER_CAP
    detail: str
    payment_reference: str | None


@router.get("", dependencies=[Depends(require_operator)])
def list_pending(
    session: SessionDep,
    settings: SettingsDep,
    now: NowDep,
    agent_id: uuid.UUID | None = None,
    limit: Annotated[int, Query(ge=1, le=1_000)] = 100,
) -> list[PendingView]:
    """Requests waiting for a decision, oldest first. Operator only."""
    waiting = pending(session, agent_id=agent_id, limit=limit)
    return [_pending_view(action, settings.approval_ttl, now) for action in waiting]


@router.post("/{action_id}/approve")
def approve_request(
    action_id: uuid.UUID,
    session: SessionDep,
    settings: SettingsDep,
    now: NowDep,
    operator: OperatorDep,
    adapter: Annotated[PaymentAdapter, Depends(get_payment_adapter)],
    body: DecideRequest | None = None,
) -> DecisionView:
    """Approve and pay, if the policy still allows it as of now; otherwise it is rejected.

    200 with the outcome either way: the decision was made, even if it went against the
    request (`status` rejected, `reason` says why).
    """
    actor = _decider(session, action_id, Verdict.APPROVE, operator, body)
    try:
        outcome = approve_and_pay(
            session, adapter, action_id, actor=actor, now=now, approval_ttl=settings.approval_ttl
        )
    except PaymentOutcomeUnknown:
        raise HTTPException(
            status.HTTP_502_BAD_GATEWAY,
            {"id": str(action_id), "status": "approved", "detail": "payment outcome unknown"},
        ) from None
    return _decision_view(outcome)


@router.post("/{action_id}/reject")
def reject_request(
    action_id: uuid.UUID,
    session: SessionDep,
    settings: SettingsDep,
    now: NowDep,
    operator: OperatorDep,
    body: DecideRequest | None = None,
) -> DecisionView:
    """Reject a pending request."""
    actor = _decider(session, action_id, Verdict.REJECT, operator, body)
    outcome = reject(session, action_id, actor=actor, now=now, approval_ttl=settings.approval_ttl)
    session.commit()
    return _decision_view(outcome)


def _decider(
    session: Session,
    action_id: uuid.UUID,
    verdict: Verdict,
    operator: bool,
    body: DecideRequest | None,
) -> str:
    """The audit actor making this decision, or raise if there is no proof of one."""
    if operator:
        return events.OPERATOR
    if body is None:
        raise HTTPException(
            status.HTTP_401_UNAUTHORIZED,
            "send the principal's signature or an operator token",
            headers={"WWW-Authenticate": "Bearer"},
        )
    principal_id = check_decision_signature(session, action_id, verdict, body.signature)
    return events.principal_actor(principal_id)


def _pending_view(action: ActionRequest, ttl: dt.timedelta, now: dt.datetime) -> PendingView:
    deadline = expires_at(action, ttl)
    return PendingView(
        id=action.id,
        agent_id=action.agent_id,
        delegation_id=action.delegation_id,
        merchant=action.merchant,
        amount_minor=action.amount_minor,
        currency=action.currency,
        purpose=action.purpose,
        created_at=action.created_at.astimezone(dt.UTC),
        expires_at=deadline.astimezone(dt.UTC),
        expired=now >= deadline,
    )


def _decision_view(outcome: Outcome) -> DecisionView:
    return DecisionView(
        id=outcome.action.id,
        status=outcome.action.status,
        decided_by=outcome.approval.decided_by,
        reason=outcome.approval.reason,
        detail=outcome.detail,
        payment_reference=outcome.action.payment_ref,
    )
