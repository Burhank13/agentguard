"""Monitor rules: pure functions that look at one agent's recent requests and flag trouble.

No I/O and no clock. The runner (Step 4.6) loads the agent's recent requests and passes
them in as plain values with `now`; each rule returns zero or more `Alert`s. Given the
same inputs, the same alerts come out.

The rules, and why each matters:
- velocity:          more than N requests in M minutes. A runaway loop, or an agent being
                     driven by someone else, asks far faster than a person's errand needs.
- spend_spike:       more than X% of a delegation's cap committed within a short window.
                     Legitimate spending is usually spread out; draining fast is not.
- new_merchant:      money going to a merchant this agent has never paid before. Allowed
                     by the delegation, so only worth a note (low severity).
- repeated_denials:  K or more denied requests in M minutes. Agents that keep asking for
                     what they are not allowed are often following injected instructions.

A high-severity alert freezes the agent (Steps 4.5 / 4.6). All amounts are integer
minor units; percentages are compared with integer arithmetic, never floats.
"""

import datetime as dt
import uuid
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from enum import StrEnum

from agentguard.core.canonical import JsonValue


class Rule(StrEnum):
    VELOCITY = "velocity"
    SPEND_SPIKE = "spend_spike"
    NEW_MERCHANT = "new_merchant"
    REPEATED_DENIALS = "repeated_denials"


class Severity(StrEnum):
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"


SEVERITY = {
    Rule.VELOCITY: Severity.HIGH,
    Rule.SPEND_SPIKE: Severity.MEDIUM,
    Rule.NEW_MERCHANT: Severity.LOW,
    Rule.REPEATED_DENIALS: Severity.HIGH,
}

# Requests that commit money: paid, being paid, approved, or waiting for approval.
# Denied, rejected and failed requests moved nothing.
COMMITTING_STATUSES = frozenset({"allowed", "pending_approval", "approved", "executed"})


@dataclass(frozen=True)
class RecentAction:
    """One request, as the rules see it: plain values, no database row."""

    id: uuid.UUID
    delegation_id: uuid.UUID | None
    merchant: str
    amount_minor: int
    currency: str
    status: str
    created_at: dt.datetime


@dataclass(frozen=True)
class Cap:
    """A delegation's spend cap, for the spend spike rule."""

    amount_minor: int
    currency: str


def _positive(name: str, value: int) -> None:
    if type(value) is not int or value <= 0:
        raise ValueError(f"{name} must be a positive int")


@dataclass(frozen=True)
class Thresholds:
    """Where each rule fires. Defaults are deliberately strict for a demo; see config."""

    velocity_max_requests: int = 20  # more than this many ...
    velocity_window: dt.timedelta = dt.timedelta(minutes=5)  # ... within this long
    spike_percent_of_cap: int = 50  # more than this share of the cap ...
    spike_window: dt.timedelta = dt.timedelta(minutes=10)  # ... committed within this long
    denials_min: int = 5  # this many or more denials ...
    denials_window: dt.timedelta = dt.timedelta(minutes=10)  # ... within this long

    def __post_init__(self) -> None:
        _positive("velocity_max_requests", self.velocity_max_requests)
        _positive("denials_min", self.denials_min)
        _positive("spike_percent_of_cap", self.spike_percent_of_cap)
        if self.spike_percent_of_cap > 100:
            raise ValueError("spike_percent_of_cap must be at most 100")
        for name in ("velocity_window", "spike_window", "denials_window"):
            if getattr(self, name) <= dt.timedelta(0):
                raise ValueError(f"{name} must be positive")


@dataclass(frozen=True)
class Alert:
    """What a rule found. `subject` says what it is about within the agent ("" for the
    agent as a whole, else a delegation id or a merchant), so the runner can tell a new
    alert from one it has already raised."""

    rule: Rule
    severity: Severity
    subject: str
    details: dict[str, JsonValue]


def _within(
    actions: Sequence[RecentAction], window: dt.timedelta, now: dt.datetime
) -> list[RecentAction]:
    """The actions in (now - window, now]. Anything after `now` is ignored."""
    if now.tzinfo is None:
        raise ValueError("now must be timezone-aware")
    start = now - window
    return [a for a in actions if start < a.created_at <= now]


def _alert(rule: Rule, subject: str, details: dict[str, JsonValue]) -> Alert:
    return Alert(rule, SEVERITY[rule], subject, details)


def velocity(
    actions: Sequence[RecentAction], *, now: dt.datetime, thresholds: Thresholds
) -> list[Alert]:
    """More than N requests, whatever their outcome, within the window."""
    count = len(_within(actions, thresholds.velocity_window, now))
    if count <= thresholds.velocity_max_requests:
        return []
    return [
        _alert(
            Rule.VELOCITY,
            "",
            {
                "requests": count,
                "max_requests": thresholds.velocity_max_requests,
                "window_seconds": int(thresholds.velocity_window.total_seconds()),
            },
        )
    ]


def spend_spike(
    actions: Sequence[RecentAction],
    *,
    now: dt.datetime,
    thresholds: Thresholds,
    caps: Mapping[uuid.UUID, Cap],
) -> list[Alert]:
    """Per delegation: more than X% of its cap committed within the window.

    Delegations missing from `caps` are skipped (the runner passes every one it found).
    Only amounts in the cap's currency count; others were denied anyway.
    """
    committed: dict[uuid.UUID, int] = defaultdict(int)
    for action in _within(actions, thresholds.spike_window, now):
        if action.status not in COMMITTING_STATUSES or action.delegation_id is None:
            continue
        cap = caps.get(action.delegation_id)
        if cap is not None and action.currency == cap.currency:
            committed[action.delegation_id] += action.amount_minor

    alerts = []
    for delegation_id, amount in sorted(committed.items()):
        cap = caps[delegation_id]
        # amount / cap > percent / 100, without floats.
        if amount * 100 > thresholds.spike_percent_of_cap * cap.amount_minor:
            alerts.append(
                _alert(
                    Rule.SPEND_SPIKE,
                    str(delegation_id),
                    {
                        "delegation_id": str(delegation_id),
                        "committed_minor": amount,
                        "cap_minor": cap.amount_minor,
                        "currency": cap.currency,
                        "percent_of_cap": thresholds.spike_percent_of_cap,
                        "window_seconds": int(thresholds.spike_window.total_seconds()),
                    },
                )
            )
    return alerts


def new_merchant(
    actions: Sequence[RecentAction], *, now: dt.datetime, known_merchants: frozenset[str]
) -> list[Alert]:
    """Merchants money is going to that this agent had never paid before.

    `known_merchants` are the merchants of the agent's earlier executed payments, before
    `actions`. One alert per merchant, on its first committing request.
    """
    alerts = []
    seen = set(known_merchants)
    for action in sorted(actions, key=lambda a: a.created_at):
        if action.created_at > now or action.status not in COMMITTING_STATUSES:
            continue
        if action.merchant in seen:
            continue
        seen.add(action.merchant)
        alerts.append(
            _alert(
                Rule.NEW_MERCHANT,
                action.merchant,
                {"merchant": action.merchant, "action_id": str(action.id)},
            )
        )
    return alerts


def repeated_denials(
    actions: Sequence[RecentAction], *, now: dt.datetime, thresholds: Thresholds
) -> list[Alert]:
    """K or more requests denied by the policy within the window."""
    denied = [a for a in _within(actions, thresholds.denials_window, now) if a.status == "denied"]
    if len(denied) < thresholds.denials_min:
        return []
    merchants: list[JsonValue] = [m for m in sorted({a.merchant for a in denied})]
    return [
        _alert(
            Rule.REPEATED_DENIALS,
            "",
            {
                "denials": len(denied),
                "min_denials": thresholds.denials_min,
                "window_seconds": int(thresholds.denials_window.total_seconds()),
                "merchants": merchants,
            },
        )
    ]


def check_all(
    actions: Sequence[RecentAction],
    *,
    now: dt.datetime,
    thresholds: Thresholds,
    caps: Mapping[uuid.UUID, Cap],
    known_merchants: frozenset[str],
) -> list[Alert]:
    """Every rule over one agent's recent requests, most severe first."""
    alerts = [
        *repeated_denials(actions, now=now, thresholds=thresholds),
        *velocity(actions, now=now, thresholds=thresholds),
        *spend_spike(actions, now=now, thresholds=thresholds, caps=caps),
        *new_merchant(actions, now=now, known_merchants=known_merchants),
    ]
    order = list(Severity)
    return sorted(alerts, key=lambda a: -order.index(a.severity))  # stable within a level


def is_high(alerts: Sequence[Alert]) -> bool:
    """True if any alert should freeze the agent."""
    return any(a.severity is Severity.HIGH for a in alerts)
