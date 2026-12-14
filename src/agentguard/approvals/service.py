"""Deciding requests that wait for a human: approve, reject, and expire.

A request above its delegation's approval threshold is recorded as `pending_approval`
and reserves its amount. From there it ends one of three ways:

- `approve()`: the policy is checked again, as of now, under the delegation lock. If it
  still passes, the request becomes `approved` and is then paid (`approve_and_pay`). If it
  no longer passes (cap used up meanwhile, delegation revoked or expired, agent frozen),
  it is rejected instead: the human stays the decider, and `reason` says why.
- `reject()`: a human says no.
- expiry: nobody decided within the approval TTL. The gateway rejects it with reason
  `EXPIRED`, whether the sweep (`expire_pending`) or a late approve / reject finds it first.

Each decision writes an `approvals` row, then moves the request's status (the database
refuses the move without that row), then logs `action.approved` / `action.rejected`.
Functions here flush but do not commit, except `approve_and_pay`, which must commit
before calling the payment provider.
"""

import datetime as dt
import uuid
from dataclasses import dataclass
from enum import StrEnum

from sqlalchemy import select
from sqlalchemy.orm import Session

from agentguard import spending
from agentguard.audit import events
from agentguard.core.policy import Decision, PaymentRequest, Reason
from agentguard.db.models import ActionRequest, Agent, Approval
from agentguard.payments.base import PaymentAdapter

EXPIRED = "EXPIRED"


class Problem(StrEnum):
    NOT_FOUND = "NOT_FOUND"
    NOT_PENDING = "NOT_PENDING"  # already decided (or never needed a decision)


class ApprovalError(Exception):
    def __init__(self, problem: Problem, action_id: uuid.UUID) -> None:
        super().__init__(f"action {action_id}: {problem}")
        self.problem = problem
        self.action_id = action_id


@dataclass(frozen=True)
class Outcome:
    """What happened to the request. `detail` explains a rejection by the gateway."""

    action: ActionRequest
    approval: Approval
    detail: str = ""

    @property
    def expired(self) -> bool:
        return self.approval.reason == EXPIRED


def expires_at(action: ActionRequest, approval_ttl: dt.timedelta) -> dt.datetime:
    """The moment a pending request can no longer be approved."""
    return action.created_at + approval_ttl


def approve(
    session: Session,
    action_id: uuid.UUID,
    *,
    actor: str,
    now: dt.datetime,
    approval_ttl: dt.timedelta,
) -> Outcome:
    """Approve a pending request if the policy still allows it; otherwise reject it."""
    # Read the request once without a lock, only to learn its delegation, so the locks
    # can be taken in the same order as `POST /actions/pay`: delegation first.
    found = session.get(ActionRequest, action_id)
    if found is None:
        raise ApprovalError(Problem.NOT_FOUND, action_id)
    delegation = None
    if found.delegation_id is not None:
        delegation = spending.lock_delegation(session, found.delegation_id, found.agent_id)

    action = _lock_pending(session, action_id)
    if now >= expires_at(action, approval_ttl):
        return _record(session, action, "rejected", events.GATEWAY, now, reason=EXPIRED)

    agent = session.get_one(Agent, action.agent_id, populate_existing=True)  # FK: it exists
    decision = spending.check(
        session,
        delegation,
        agent,
        PaymentRequest(action.merchant, action.amount_minor, action.currency, action.purpose),
        now=now,
        approval_ttl=approval_ttl,
        exclude=action.id,  # its own reservation must not count against it
    )
    if decision.allowed or decision.needs_approval:  # the human is the approval
        return _record(session, action, "approved", actor, now)
    return _record(
        session, action, "rejected", actor, now, reason=decision.reason, detail=_detail(decision)
    )


def reject(
    session: Session,
    action_id: uuid.UUID,
    *,
    actor: str,
    now: dt.datetime,
    approval_ttl: dt.timedelta,
) -> Outcome:
    """Reject a pending request. One that has already expired is rejected as expired."""
    action = _lock_pending(session, action_id)
    if now >= expires_at(action, approval_ttl):
        return _record(session, action, "rejected", events.GATEWAY, now, reason=EXPIRED)
    return _record(session, action, "rejected", actor, now)


def expire_pending(
    session: Session, *, now: dt.datetime, approval_ttl: dt.timedelta
) -> list[Outcome]:
    """Reject every pending request whose time is up, oldest first.

    SKIP LOCKED: a request someone is deciding right now is left to that decision (which
    sees the expiry itself), and the sweep never waits behind it.
    """
    stale = session.scalars(
        select(ActionRequest)
        .where(
            ActionRequest.status == "pending_approval",
            ActionRequest.created_at <= now - approval_ttl,
        )
        .order_by(ActionRequest.created_at)
        .with_for_update(skip_locked=True)
        .execution_options(populate_existing=True)
    ).all()
    return [
        _record(session, action, "rejected", events.GATEWAY, now, reason=EXPIRED)
        for action in stale
    ]


def pending(session: Session, *, agent_id: uuid.UUID | None = None) -> list[ActionRequest]:
    """Requests waiting for a decision, oldest first (index: ix_action_requests_pending).

    Includes expired ones the sweep has not reached yet; `expires_at` tells them apart.
    """
    query = select(ActionRequest).where(ActionRequest.status == "pending_approval")
    if agent_id is not None:
        query = query.where(ActionRequest.agent_id == agent_id)
    return list(session.scalars(query.order_by(ActionRequest.created_at)))


def approve_and_pay(
    session: Session,
    adapter: PaymentAdapter,
    action_id: uuid.UUID,
    *,
    actor: str,
    now: dt.datetime,
    approval_ttl: dt.timedelta,
) -> Outcome:
    """Approve, commit (releasing the delegation lock), then pay as `POST /actions/pay` does.

    Owns the transaction. Raises `spending.PaymentOutcomeUnknown` if the provider does not
    answer; the decision and that fact are committed by then.
    """
    outcome = approve(session, action_id, actor=actor, now=now, approval_ttl=approval_ttl)
    session.commit()
    if outcome.action.status != "approved":
        return outcome
    result = spending.execute(session, adapter, outcome.action)
    return Outcome(outcome.action, outcome.approval, result.detail)


def _lock_pending(session: Session, action_id: uuid.UUID) -> ActionRequest:
    action = session.scalar(
        select(ActionRequest)
        .where(ActionRequest.id == action_id)
        .with_for_update()
        .execution_options(populate_existing=True)
    )
    if action is None:
        raise ApprovalError(Problem.NOT_FOUND, action_id)
    if action.status != "pending_approval":
        raise ApprovalError(Problem.NOT_PENDING, action_id)
    return action


def _record(
    session: Session,
    action: ActionRequest,
    decision: str,
    decided_by: str,
    now: dt.datetime,
    *,
    reason: str | None = None,
    detail: str = "",
) -> Outcome:
    # The order matters: the database only lets the status move once the decision exists.
    approval = Approval(
        id=uuid.uuid4(),
        action_request_id=action.id,
        decision=decision,
        decided_by=decided_by,
        reason=reason,
        decided_at=now,
    )
    session.add(approval)
    session.flush()
    action.status = decision
    session.flush()
    events.approval_recorded(session, approval)  # last: the audit lock is taken last
    return Outcome(action, approval, detail)


def _detail(decision: Decision) -> str:
    if decision.reason is Reason.DELEGATION_INVALID:
        return f"delegation is no longer valid: {decision.detail}"
    return decision.detail
