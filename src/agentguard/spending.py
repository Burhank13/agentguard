"""The steps every payment goes through, whether it was allowed at once or approved later.

`POST /actions/pay` and the approval service both use these, so a request approved by a
human is checked and paid exactly the way an allowed one is:

1. `lock_delegation`: lock the delegation row, so parallel decisions take turns.
2. `check`: verify the delegation, add up spend so far, apply the policy.
3. `execute`: pay through the adapter (after the lock is released): hold the money, then
   take it, and record the outcome.

None of these commit, except `execute`, which must commit around the payment call.
"""

import datetime as dt
import uuid

from sqlalchemy import and_, func, or_, select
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
from agentguard.delegation.schema import DelegationPayload
from agentguard.delegation.service import verify_delegation
from agentguard.payments.base import PaymentAdapter, PaymentResult

# Requests that use up part of the cap: paid, being paid, or approved and about to be.
# Pending requests count too, but only until they expire (see `spend_so_far`).
# Denied, rejected, failed and cancelled (hold released) requests moved no money and do
# not count.
RESERVING_STATUSES = ("allowed", "approved", "executed")


class PaymentOutcomeUnknown(Exception):
    """The provider did not answer. The request stays as it was and keeps counting."""

    def __init__(self, action: ActionRequest) -> None:
        super().__init__(f"payment outcome unknown for action {action.id}")
        self.action = action


def lock_delegation(
    session: Session, delegation_id: uuid.UUID, agent_id: uuid.UUID
) -> Delegation | None:
    """Lock the delegation row until commit, or None if the agent holds no such delegation.

    A parallel decision on the same delegation waits here, then sees this one in its
    spend so far. Revoking takes the same lock, so it can't happen mid-decision.
    Filtering on the agent means another agent's delegation is simply "not found".
    """
    return session.scalar(
        select(Delegation)
        .where(Delegation.id == delegation_id, Delegation.agent_id == agent_id)
        .with_for_update()
        .execution_options(populate_existing=True)
    )


def check(
    session: Session,
    delegation: Delegation | None,
    agent: Agent,
    request: PaymentRequest,
    *,
    now: dt.datetime,
    approval_ttl: dt.timedelta,
    exclude: uuid.UUID | None = None,
) -> Decision:
    """Verify the (locked) delegation, work out spend so far, and apply the policy.

    `exclude` leaves one request out of spend so far: a pending request being approved
    must not count against itself.
    """
    limits: DelegationLimits | None = None
    spent = 0
    invalid_because = "NOT_FOUND"
    if delegation is not None:
        verification = verify_delegation(session, delegation.id, now=now)
        if verification.payload is not None:
            limits = limits_from(verification.payload)
            spent = spend_so_far(
                session,
                delegation.id,
                verification.payload.period,
                now=now,
                approval_ttl=approval_ttl,
                exclude=exclude,
            )
        else:
            invalid_because = str(verification.problem)

    decision = evaluate(limits, spent, request, agent_frozen=agent.status == "frozen")
    if decision.reason is Reason.DELEGATION_INVALID:
        decision = Decision(decision.reason, invalid_because)
    return decision


def limits_from(payload: DelegationPayload) -> DelegationLimits:
    return DelegationLimits(
        spend_cap_minor=payload.spend_cap_minor,
        currency=payload.currency,
        merchant_allowlist=frozenset(payload.merchant_allowlist),
        purpose=payload.purpose,
        approval_threshold_minor=payload.approval_threshold_minor,
    )


def spend_so_far(
    session: Session,
    delegation_id: uuid.UUID,
    period: str,
    *,
    now: dt.datetime,
    approval_ttl: dt.timedelta,
    exclude: uuid.UUID | None = None,
) -> int:
    """What this delegation has used this period (index: delegation_id, created_at).

    A pending request reserves its amount only while it can still be approved, so an
    expired one stops counting at once, even before the expiry sweep has rejected it.
    """
    query = select(func.coalesce(func.sum(ActionRequest.amount_minor), 0)).where(
        ActionRequest.delegation_id == delegation_id,
        ActionRequest.created_at >= period_start(period, now),
        or_(
            ActionRequest.status.in_(RESERVING_STATUSES),
            and_(
                ActionRequest.status == "pending_approval",
                ActionRequest.created_at > now - approval_ttl,
            ),
        ),
    )
    if exclude is not None:
        query = query.where(ActionRequest.id != exclude)
    return int(session.scalar(query) or 0)  # SUM of a BIGINT comes back as a Decimal


def execute(session: Session, adapter: PaymentAdapter, action: ActionRequest) -> PaymentResult:
    """Pay an allowed or approved request and record the outcome, then commit.

    Call only after committing the decision, so the delegation lock is not held while
    the provider is being called.
    """
    if action.status not in ("allowed", "approved"):
        raise ValueError(f"action {action.id} is {action.status}, not ready to pay")
    ref = str(action.id)
    try:
        result = adapter.authorize(
            merchant=action.merchant,
            amount_minor=action.amount_minor,
            currency=action.currency,
            ref=ref,
        )
        if result.succeeded:
            result = adapter.capture(ref)
    except Exception:
        # The outcome is unknown: the money may or may not have moved. Leave the status as
        # it is, so it keeps counting toward the cap, to be settled later by asking the
        # provider about this ref. Never retry here with a new ref: that could pay twice.
        events.action_outcome_unknown(session, action)
        session.commit()
        raise PaymentOutcomeUnknown(action) from None

    action.status = "executed" if result.succeeded else "failed"
    action.payment_ref = result.reference
    session.flush()
    events.action_paid(session, action)
    session.commit()
    return result
