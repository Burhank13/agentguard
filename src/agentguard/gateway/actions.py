"""`POST /actions/pay`: an agent asks to pay, and the gateway decides, pays and records.

The agent only asks. The gateway checks the delegation, adds up what has been spent this
period, applies the policy, and only then calls the payment adapter, which holds the keys.
Every request that gets this far is recorded, whatever the decision, both as a row in
`action_requests` and as audit events: the decision, then the payment outcome.
"""

import datetime as dt
import uuid
from functools import lru_cache
from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, status
from pydantic import BaseModel, ConfigDict, Field, StrictInt, StringConstraints, ValidationError
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from agentguard.audit import events
from agentguard.core.policy import (
    Decision,
    DelegationLimits,
    PaymentRequest,
    Reason,
    evaluate,
    period_start,
)
from agentguard.db.models import ActionRequest, Agent, Delegation
from agentguard.db.session import get_session
from agentguard.delegation.schema import MAX_MINOR_UNITS, DelegationPayload, Merchant
from agentguard.delegation.service import verify_delegation
from agentguard.gateway.agent_auth import AgentRequestDep, utc_now
from agentguard.payments.base import PaymentAdapter
from agentguard.payments.mock import MockPaymentAdapter

router = APIRouter(prefix="/actions", tags=["actions"])

# Requests that use up part of the cap: paid, being paid, or waiting for or past approval.
# Denied, rejected and failed requests moved no money and do not count.
SPENDING_STATUSES = ("allowed", "pending_approval", "approved", "executed")


@lru_cache
def get_payment_adapter() -> PaymentAdapter:
    """The adapter the gateway pays through. The mock until a real one is configured."""
    return MockPaymentAdapter()


class PayRequest(BaseModel):
    """What the agent sends, as the signed JSON body."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    delegation_id: uuid.UUID
    merchant: Merchant
    amount_minor: Annotated[StrictInt, Field(gt=0, le=MAX_MINOR_UNITS)]
    # Any well-formed code: one the delegation does not cover is a policy decision
    # (CURRENCY_MISMATCH, PURPOSE_MISMATCH) and gets recorded, not a malformed request.
    currency: Annotated[str, StringConstraints(pattern=r"^[A-Z]{3}$")]
    purpose: Annotated[str, StringConstraints(pattern=r"^[a-z_]{1,50}$")]


class PayResponse(BaseModel):
    id: uuid.UUID
    status: str
    reason: Reason
    detail: str
    payment_reference: str | None


@router.post("/pay")
def pay(
    request: AgentRequestDep,
    session: Annotated[Session, Depends(get_session)],
    adapter: Annotated[PaymentAdapter, Depends(get_payment_adapter)],
    now: Annotated[dt.datetime, Depends(utc_now)],
) -> PayResponse:
    """Decide one payment and, if it is allowed, make it."""
    try:
        # Parse the exact bytes that were signed, never a second read of the request.
        body = PayRequest.model_validate_json(request.body)
    except ValidationError as exc:
        errors = exc.errors(include_url=False, include_context=False, include_input=False)
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT, errors) from None

    action, decision = _decide_and_record(session, request.agent, body, now)
    # Committing releases the delegation lock. An allowed request already counts toward
    # the cap, so a parallel request sees it even while this payment is in flight.
    session.commit()

    detail = decision.detail
    if action.status == "allowed":
        detail = _execute(session, adapter, action)

    return PayResponse(
        id=action.id,
        status=action.status,
        reason=decision.reason,
        detail=detail,
        payment_reference=action.payment_ref,
    )


def _decide_and_record(
    session: Session, agent: Agent, body: PayRequest, now: dt.datetime
) -> tuple[ActionRequest, Decision]:
    # Lock the delegation row until commit. A parallel request for the same delegation
    # waits here, then sees this one in its spend so far, so two requests can't both
    # slip under the cap. Revoking takes the same lock, so it can't happen mid-decision.
    # Filtering on the agent means another agent's delegation is simply "not found".
    delegation = session.scalar(
        select(Delegation)
        .where(Delegation.id == body.delegation_id, Delegation.agent_id == agent.id)
        .with_for_update()
        .execution_options(populate_existing=True)
    )

    limits: DelegationLimits | None = None
    spent = 0
    invalid_because = "NOT_FOUND"
    if delegation is not None:
        verification = verify_delegation(session, delegation.id, now=now)
        if verification.payload is not None:
            limits = _limits(verification.payload)
            spent = _spend_so_far(session, delegation.id, verification.payload.period, now)
        else:
            invalid_because = str(verification.problem)

    decision = evaluate(
        limits,
        spent,
        PaymentRequest(body.merchant, body.amount_minor, body.currency, body.purpose),
        agent_frozen=agent.status == "frozen",
    )
    if decision.reason is Reason.DELEGATION_INVALID:
        decision = Decision(decision.reason, invalid_because)

    if decision.allowed:
        action_status = "allowed"
    elif decision.needs_approval:
        action_status = "pending_approval"
    else:
        action_status = "denied"

    action = ActionRequest(
        id=uuid.uuid4(),
        agent_id=agent.id,
        delegation_id=delegation.id if delegation is not None else None,
        merchant=body.merchant,
        amount_minor=body.amount_minor,
        currency=body.currency,
        purpose=body.purpose,
        status=action_status,
        decision_reason=decision.reason,
        # The gateway's clock, the same one the period start was worked out from.
        created_at=now,
    )
    session.add(action)
    session.flush()
    # Last, after the delegation row lock: the audit lock is always taken last.
    events.action_decided(session, action)
    return action, decision


def _limits(payload: DelegationPayload) -> DelegationLimits:
    return DelegationLimits(
        spend_cap_minor=payload.spend_cap_minor,
        currency=payload.currency,
        merchant_allowlist=frozenset(payload.merchant_allowlist),
        purpose=payload.purpose,
        approval_threshold_minor=payload.approval_threshold_minor,
    )


def _spend_so_far(session: Session, delegation_id: uuid.UUID, period: str, now: dt.datetime) -> int:
    """What this delegation has used this period (index: delegation_id, created_at)."""
    total = session.scalar(
        select(func.coalesce(func.sum(ActionRequest.amount_minor), 0)).where(
            ActionRequest.delegation_id == delegation_id,
            ActionRequest.status.in_(SPENDING_STATUSES),
            ActionRequest.created_at >= period_start(period, now),
        )
    )
    return int(total or 0)  # SUM of a BIGINT comes back as a Decimal


def _execute(session: Session, adapter: PaymentAdapter, action: ActionRequest) -> str:
    """Pay an allowed request and record the outcome. Returns the provider's detail."""
    try:
        result = adapter.pay(
            merchant=action.merchant,
            amount_minor=action.amount_minor,
            currency=action.currency,
            ref=str(action.id),
        )
    except Exception:
        # The outcome is unknown: the money may or may not have moved. Leave the request
        # `allowed`, so it keeps counting toward the cap, to be settled later by asking the
        # provider about this ref. Never retry here with a new ref: that could pay twice.
        events.action_outcome_unknown(session, action)
        session.commit()
        raise HTTPException(
            status.HTTP_502_BAD_GATEWAY,
            {"id": str(action.id), "status": action.status, "detail": "payment outcome unknown"},
        ) from None

    action.status = "executed" if result.succeeded else "failed"
    action.payment_ref = result.reference
    session.flush()
    events.action_paid(session, action)
    session.commit()
    return result.detail
