"""The steps every payment goes through, whether it was allowed at once or approved later.

`POST /actions/pay` and the approval service both use these, so a request approved by a
human is checked and paid exactly the way an allowed one is:

1. `lock_delegation`: lock the delegation row, so parallel decisions take turns.
2. `check`: verify the delegation, add up spend so far, apply the policy.
3. `execute`: pay through the adapter (after the lock is released): hold the money,
   `recheck` the agent and delegation, then take it (or release the hold), and record
   the outcome.

None of these commit, except `execute`, which must commit around the payment call.
"""

import datetime as dt
import uuid
from collections.abc import Callable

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


def execute(
    session: Session, adapter: PaymentAdapter, action: ActionRequest, *, now: dt.datetime
) -> PaymentResult:
    """Pay an allowed or approved request: hold, re-check, then capture or release. Commits.

    Call only after committing the decision, so the delegation lock is not held while
    the provider is asked for the hold.

    Between the hold and the capture, `recheck` locks the agent and delegation rows
    (FOR SHARE) and looks again: if the agent was frozen or the delegation stopped being
    valid since the decision, the hold is released and the request ends `cancelled`.
    The locks are held through the capture until the final commit, so a freeze or a
    revocation either lands before the re-check (and stops the payment) or waits until
    the payment is recorded; never in between. The cost: they wait for one capture call,
    and so does the next decision on the same delegation.

    The result's `detail` says what happened, also for a cancelled payment, whose result
    has `succeeded=False` and the released hold's reference.
    """
    if action.status not in ("allowed", "approved"):
        raise ValueError(f"action {action.id} is {action.status}, not ready to pay")
    ref = str(action.id)

    held = _ask_provider(
        session,
        action,
        lambda: adapter.authorize(
            merchant=action.merchant,
            amount_minor=action.amount_minor,
            currency=action.currency,
            ref=ref,
        ),
    )
    if not held.succeeded:
        return _record_payment(session, action, held)

    stop = recheck(session, action, now=now)
    if stop is not None:
        _ask_provider(session, action, lambda: adapter.release(ref))
        action.status = "cancelled"
        action.payment_ref = held.reference
        session.flush()
        events.action_cancelled(session, action, reason=stop)
        session.commit()
        return PaymentResult(False, held.reference, f"hold released: {stop}")

    return _record_payment(
        session, action, _ask_provider(session, action, lambda: adapter.capture(ref))
    )


def recheck(session: Session, action: ActionRequest, *, now: dt.datetime) -> str | None:
    """Why the held payment must not be taken now, or None if it may.

    Locks the agent row, then the delegation row, FOR SHARE until the caller commits:
    a freeze or revocation (which take these rows FOR UPDATE) waits until then. Agent
    before delegation, audit lock after both: no other path takes them the other way.

    `now` is the decision's time. What can change in the short gap is the rows, not the
    rules, so the delegation is held to the same time window it was decided under.
    """
    agent = session.scalars(
        select(Agent)
        .where(Agent.id == action.agent_id)
        .with_for_update(read=True)
        .execution_options(populate_existing=True)
    ).one()  # the FK guarantees it exists
    if agent.status == "frozen":
        return "AGENT_FROZEN"

    if action.delegation_id is None:  # an allowed request always has one; be safe
        return "DELEGATION_NOT_FOUND"
    session.scalars(
        select(Delegation)
        .where(Delegation.id == action.delegation_id)
        .with_for_update(read=True)
        .execution_options(populate_existing=True)
    ).one()  # refreshes the row verify_delegation reads next
    verification = verify_delegation(session, action.delegation_id, now=now)
    if verification.problem is not None:
        return f"DELEGATION_{verification.problem}"
    return None


def _ask_provider[T](session: Session, action: ActionRequest, call: Callable[[], T]) -> T:
    """Make one call to the payment adapter. If it raises, the outcome is unknown.

    Then the money may or may not have moved (or still be held). Leave the status as it
    is, so it keeps counting toward the cap, to be settled later by asking the provider
    about this ref. Never retry here with a new ref: that could pay twice.
    """
    try:
        return call()
    except Exception:
        events.action_outcome_unknown(session, action)
        session.commit()
        raise PaymentOutcomeUnknown(action) from None


def _record_payment(
    session: Session, action: ActionRequest, result: PaymentResult
) -> PaymentResult:
    """Record the provider's final answer (executed or failed), then commit."""
    action.status = "executed" if result.succeeded else "failed"
    action.payment_ref = result.reference
    session.flush()
    events.action_paid(session, action)
    session.commit()
    return result
