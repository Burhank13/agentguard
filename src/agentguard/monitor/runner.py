"""The monitor runner: load an agent's recent requests, apply the rules, act on what fires.

Runs after every decided payment request (`run_after_request`, called by the gateway once
the decision and any payment are committed) and on a schedule (`run_pass`, from the CLI's
`monitor run`, which also expires stale approvals).

For each alert the rules return:
- If the same rule already fired about the same subject inside that rule's window, it is
  the same incident: nothing is written. A new merchant is noted once, ever.
- Otherwise an `alerts` row and an `alert.raised` audit event are written.
If any newly raised alert is high severity, the agent is frozen (actor `gateway`), and
those high alerts carry the freeze's `freeze_id`, so reading the agent shows why.

Requests denied because the agent was already frozen are left out: they cannot move money,
and counting them would freeze the agent again the moment a human lifted the freeze.

The agent row is locked for the whole run, so two runs for one agent (two requests that
finished together) take turns and never raise the same alert twice. Lock order: agent
row, then the audit lock, as in the breaker.
"""

import datetime as dt
import logging
import uuid
from dataclasses import dataclass, field

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from agentguard.approvals.service import Outcome, expire_pending
from agentguard.audit import events
from agentguard.core.policy import Reason
from agentguard.db.models import ActionRequest, Delegation
from agentguard.db.models import Alert as AlertRow
from agentguard.monitor import rules
from agentguard.monitor.breaker import freeze, lock_agent

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class AgentResult:
    agent_id: uuid.UUID
    raised: list[AlertRow] = field(default_factory=list)
    froze: bool = False


@dataclass(frozen=True)
class PassResult:
    expired: list[Outcome]
    agents: list[AgentResult]


def lookback(thresholds: rules.Thresholds) -> dt.timedelta:
    """How far back any rule looks."""
    return max(thresholds.velocity_window, thresholds.spike_window, thresholds.denials_window)


def repeat_window(rule: rules.Rule, thresholds: rules.Thresholds) -> dt.timedelta | None:
    """How long an alert stands for its incident; None: for good."""
    return {
        rules.Rule.VELOCITY: thresholds.velocity_window,
        rules.Rule.SPEND_SPIKE: thresholds.spike_window,
        rules.Rule.REPEATED_DENIALS: thresholds.denials_window,
        rules.Rule.NEW_MERCHANT: None,
    }[rule]


def check_agent(
    session: Session, agent_id: uuid.UUID, *, now: dt.datetime, thresholds: rules.Thresholds
) -> AgentResult:
    """Run every rule over one agent's recent requests; record and act. Flushes only."""
    agent = lock_agent(session, agent_id)
    start = now - lookback(thresholds)
    recent = session.scalars(
        select(ActionRequest)
        .where(
            ActionRequest.agent_id == agent_id,
            ActionRequest.created_at > start,
            ActionRequest.created_at <= now,
            ActionRequest.decision_reason != Reason.AGENT_FROZEN,
        )
        .order_by(ActionRequest.created_at)
    ).all()
    actions = [
        rules.RecentAction(
            id=a.id,
            delegation_id=a.delegation_id,
            merchant=a.merchant,
            amount_minor=a.amount_minor,
            currency=a.currency,
            status=a.status,
            created_at=a.created_at,
        )
        for a in recent
    ]
    found = rules.check_all(
        actions,
        now=now,
        thresholds=thresholds,
        caps=_caps(session, {a.delegation_id for a in recent if a.delegation_id}),
        known_merchants=_known_merchants(session, agent_id, before=start),
    )

    new = [a for a in found if not _already_raised(session, agent_id, a, now, thresholds)]
    high = sorted({str(a.rule) for a in new if a.severity is rules.Severity.HIGH})
    # Decide on the freeze before writing the alerts: they are insert-only, so the ones
    # behind it must carry its id from the start. The agent row is locked, so its status
    # cannot change in between. Already frozen: these alerts did not cause that freeze.
    freeze_id = uuid.uuid4() if high and agent.status != "frozen" else None
    raised = [
        _raise(
            session,
            agent_id,
            alert,
            now,
            freeze_id=freeze_id if alert.severity is rules.Severity.HIGH else None,
        )
        for alert in new
    ]
    froze = False
    if freeze_id is not None:
        froze = freeze(
            session,
            agent_id,
            reason=",".join(high),
            actor=events.GATEWAY,
            now=now,
            freeze_id=freeze_id,
        )
    return AgentResult(agent_id, raised, froze)


def run_after_request(
    session: Session, agent_id: uuid.UUID, *, now: dt.datetime, thresholds: rules.Thresholds
) -> AgentResult | None:
    """Check the agent after one of its requests was decided, and commit.

    The decision is already committed and answered for, so a failure here must not turn
    into an error for that request: it is logged and rolled back, and the scheduled pass
    looks at the agent again.
    """
    try:
        result = check_agent(session, agent_id, now=now, thresholds=thresholds)
        session.commit()
    except Exception:
        session.rollback()
        logger.exception("monitor failed for agent %s", agent_id)
        return None
    return result


def active_agents(
    session: Session, *, now: dt.datetime, thresholds: rules.Thresholds
) -> list[uuid.UUID]:
    """Agents with any request inside the lookback window, the only ones a rule can fire on."""
    return list(
        session.scalars(
            select(ActionRequest.agent_id)
            .where(
                ActionRequest.created_at > now - lookback(thresholds),
                ActionRequest.created_at <= now,
            )
            .group_by(ActionRequest.agent_id)
            .order_by(ActionRequest.agent_id)
        )
    )


def run_pass(
    session: Session,
    *,
    now: dt.datetime,
    thresholds: rules.Thresholds,
    approval_ttl: dt.timedelta,
) -> PassResult:
    """One scheduled pass: expire stale approvals, then check every recently active agent.

    Commits after the sweep and after each agent, so one agent's trouble neither waits
    for nor undoes another's.
    """
    expired = expire_pending(session, now=now, approval_ttl=approval_ttl)
    session.commit()
    results = []
    for agent_id in active_agents(session, now=now, thresholds=thresholds):
        results.append(check_agent(session, agent_id, now=now, thresholds=thresholds))
        session.commit()
    return PassResult(expired, results)


def _caps(session: Session, delegation_ids: set[uuid.UUID]) -> dict[uuid.UUID, rules.Cap]:
    if not delegation_ids:
        return {}
    found = session.scalars(select(Delegation).where(Delegation.id.in_(delegation_ids)))
    return {d.id: rules.Cap(d.spend_cap_minor, d.currency) for d in found}


def _known_merchants(
    session: Session, agent_id: uuid.UUID, *, before: dt.datetime
) -> frozenset[str]:
    """Merchants the agent was paid through before the lookback window."""
    return frozenset(
        session.scalars(
            select(ActionRequest.merchant)
            .where(
                ActionRequest.agent_id == agent_id,
                ActionRequest.status == "executed",
                ActionRequest.created_at <= before,
            )
            .distinct()
        )
    )


def _already_raised(
    session: Session,
    agent_id: uuid.UUID,
    alert: rules.Alert,
    now: dt.datetime,
    thresholds: rules.Thresholds,
) -> bool:
    query = select(func.count()).where(
        AlertRow.agent_id == agent_id,
        AlertRow.rule == alert.rule,
        AlertRow.details["subject"].astext == alert.subject,
    )
    window = repeat_window(alert.rule, thresholds)
    if window is not None:
        query = query.where(AlertRow.created_at > now - window)
    return bool(session.scalar(query))


def _raise(
    session: Session,
    agent_id: uuid.UUID,
    alert: rules.Alert,
    now: dt.datetime,
    *,
    freeze_id: uuid.UUID | None,
) -> AlertRow:
    row = AlertRow(
        id=uuid.uuid4(),
        agent_id=agent_id,
        rule=str(alert.rule),
        severity=str(alert.severity),
        details={"subject": alert.subject, **alert.details},
        freeze_id=freeze_id,
        created_at=now,
    )
    session.add(row)
    session.flush()
    events.alert_raised(session, row)
    return row
