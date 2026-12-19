"""`POST /actions/pay`: an agent asks to pay, and the gateway decides, pays and records.

The agent only asks. The gateway checks the delegation, adds up what has been spent this
period, applies the policy, and only then calls the payment adapter, which holds the keys.
Every request that gets this far is recorded, whatever the decision, both as a row in
`action_requests` and as audit events: the decision, then the payment outcome. Then the
monitor checks the agent (and may freeze it) before the response goes back.
"""

import datetime as dt
import uuid
from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, Response, status
from pydantic import BaseModel, ConfigDict, Field, StrictInt, StringConstraints, ValidationError
from sqlalchemy.orm import Session

from agentguard import spending
from agentguard.audit import events
from agentguard.config import Settings, get_settings
from agentguard.core.policy import Decision, PaymentRequest, Reason
from agentguard.db.models import ActionRequest, Agent
from agentguard.db.session import get_session
from agentguard.delegation.schema import MAX_MINOR_UNITS, Merchant
from agentguard.gateway.agent_auth import AgentRequestDep, utc_now
from agentguard.monitor.runner import run_after_request
from agentguard.payments.base import PaymentAdapter
from agentguard.payments.default import get_payment_adapter

router = APIRouter(prefix="/actions", tags=["actions"])

__all__ = ["get_payment_adapter", "router"]  # get_payment_adapter: re-exported for tests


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


@router.post(
    "/pay",
    responses={status.HTTP_202_ACCEPTED: {"model": PayResponse, "description": "Needs approval"}},
)
def pay(
    request: AgentRequestDep,
    session: Annotated[Session, Depends(get_session)],
    adapter: Annotated[PaymentAdapter, Depends(get_payment_adapter)],
    now: Annotated[dt.datetime, Depends(utc_now)],
    settings: Annotated[Settings, Depends(get_settings)],
    response: Response,
) -> PayResponse:
    """Decide one payment and, if it is allowed, make it.

    200 with the decision (executed, failed, cancelled or denied), or 202 when it waits
    for a human.
    """
    try:
        # Parse the exact bytes that were signed, never a second read of the request.
        body = PayRequest.model_validate_json(request.body)
    except ValidationError as exc:
        errors = exc.errors(include_url=False, include_context=False, include_input=False)
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT, errors) from None

    action, decision = _decide_and_record(session, request.agent, body, now, settings.approval_ttl)
    # Committing releases the delegation lock. An allowed request already counts toward
    # the cap, so a parallel request sees it even while this payment is in flight.
    session.commit()

    detail = decision.detail
    try:
        if action.status == "allowed":
            try:
                detail = spending.execute(session, adapter, action, now=now).detail
            except spending.PaymentOutcomeUnknown:
                raise HTTPException(
                    status.HTTP_502_BAD_GATEWAY,
                    {
                        "id": str(action.id),
                        "status": action.status,
                        "detail": "payment outcome unknown",
                    },
                ) from None
        elif action.status == "pending_approval":
            response.status_code = status.HTTP_202_ACCEPTED
    finally:
        # Whatever happened, the monitor looks at the agent before the agent hears back,
        # so if this request tipped it over, its next one is already denied.
        run_after_request(session, action.agent_id, now=now, thresholds=settings.monitor_thresholds)

    return PayResponse(
        id=action.id,
        status=action.status,
        reason=decision.reason,
        detail=detail,
        payment_reference=action.payment_ref,
    )


def _decide_and_record(
    session: Session,
    agent: Agent,
    body: PayRequest,
    now: dt.datetime,
    approval_ttl: dt.timedelta,
) -> tuple[ActionRequest, Decision]:
    delegation = spending.lock_delegation(session, body.delegation_id, agent.id)
    decision = spending.check(
        session,
        delegation,
        agent,
        PaymentRequest(body.merchant, body.amount_minor, body.currency, body.purpose),
        now=now,
        approval_ttl=approval_ttl,
    )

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
