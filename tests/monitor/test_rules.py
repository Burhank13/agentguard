"""Monitor rules: each fires exactly at its threshold, inside its window, and not before."""

import dataclasses
import datetime as dt
import re
import uuid
from typing import Any

import pytest

from agentguard.config import Settings
from agentguard.db.models import ALERT_SEVERITIES
from agentguard.monitor.rules import (
    Alert,
    Cap,
    RecentAction,
    Rule,
    Severity,
    Thresholds,
    check_all,
    is_high,
    new_merchant,
    repeated_denials,
    spend_spike,
    velocity,
)

NOW = dt.datetime(2026, 12, 16, 12, 0, 0, tzinfo=dt.UTC)
DELEGATION = uuid.UUID("00000000-0000-0000-0000-00000000d001")
OTHER_DELEGATION = uuid.UUID("00000000-0000-0000-0000-00000000d002")
CAPS = {DELEGATION: Cap(10_000, "USD"), OTHER_DELEGATION: Cap(10_000, "USD")}

# Small numbers keep the tests readable: velocity > 3 in 5 min, spike > 50% in 10 min,
# denials >= 3 in 10 min.
T = Thresholds(
    velocity_max_requests=3,
    velocity_window=dt.timedelta(minutes=5),
    spike_percent_of_cap=50,
    spike_window=dt.timedelta(minutes=10),
    denials_min=3,
    denials_window=dt.timedelta(minutes=10),
)


def action(seconds_ago: float = 0, **fields: Any) -> RecentAction:
    values: dict[str, Any] = {
        "id": uuid.uuid4(),
        "delegation_id": DELEGATION,
        "merchant": "trains.example",
        "amount_minor": 1_000,
        "currency": "USD",
        "status": "executed",
        "created_at": NOW - dt.timedelta(seconds=seconds_ago),
    }
    return RecentAction(**(values | fields))


def many(count: int, seconds_ago: float = 0, **fields: Any) -> list[RecentAction]:
    return [action(seconds_ago, **fields) for _ in range(count)]


def rules_of(alerts: list[Alert]) -> list[Rule]:
    return [a.rule for a in alerts]


# --- velocity ------------------------------------------------------------------------------


def test_velocity_fires_above_the_maximum() -> None:
    assert velocity(many(3), now=NOW, thresholds=T) == []
    [alert] = velocity(many(4), now=NOW, thresholds=T)
    assert (alert.rule, alert.severity, alert.subject) == (Rule.VELOCITY, Severity.HIGH, "")
    assert alert.details == {"requests": 4, "max_requests": 3, "window_seconds": 300}


def test_velocity_counts_every_outcome() -> None:
    # Denied, pending and failed requests are still requests.
    statuses = ["denied", "pending_approval", "failed", "executed"]
    actions = [action(status=s) for s in statuses]
    assert rules_of(velocity(actions, now=NOW, thresholds=T)) == [Rule.VELOCITY]


def test_velocity_window_edges() -> None:
    inside = many(3, seconds_ago=0)
    # Exactly 5 minutes ago is outside (the window is (now - 5 min, now]).
    assert velocity([*inside, action(300)], now=NOW, thresholds=T) == []
    assert rules_of(velocity([*inside, action(299.999)], now=NOW, thresholds=T)) == [Rule.VELOCITY]


def test_requests_after_now_are_ignored() -> None:
    assert velocity([*many(3), action(-1)], now=NOW, thresholds=T) == []


# --- spend spike ---------------------------------------------------------------------------


def test_spike_fires_above_the_share_of_the_cap() -> None:
    exactly_half = [action(amount_minor=5_000)]
    assert spend_spike(exactly_half, now=NOW, thresholds=T, caps=CAPS) == []
    [alert] = spend_spike([action(amount_minor=5_001)], now=NOW, thresholds=T, caps=CAPS)
    assert (alert.rule, alert.severity, alert.subject) == (
        Rule.SPEND_SPIKE,
        Severity.MEDIUM,
        str(DELEGATION),
    )
    assert alert.details == {
        "delegation_id": str(DELEGATION),
        "committed_minor": 5_001,
        "cap_minor": 10_000,
        "currency": "USD",
        "percent_of_cap": 50,
        "window_seconds": 600,
    }


def test_spike_adds_up_requests_in_the_window() -> None:
    actions = [action(60, amount_minor=2_000), action(120, amount_minor=3_001)]
    assert rules_of(spend_spike(actions, now=NOW, thresholds=T, caps=CAPS)) == [Rule.SPEND_SPIKE]
    # The older one falls outside the 10 minute window.
    actions = [action(60, amount_minor=2_000), action(600, amount_minor=3_001)]
    assert spend_spike(actions, now=NOW, thresholds=T, caps=CAPS) == []


@pytest.mark.parametrize("status", ["allowed", "pending_approval", "approved", "executed"])
def test_spike_counts_money_committed(status: str) -> None:
    actions = [action(amount_minor=6_000, status=status)]
    assert rules_of(spend_spike(actions, now=NOW, thresholds=T, caps=CAPS)) == [Rule.SPEND_SPIKE]


@pytest.mark.parametrize("status", ["denied", "rejected", "failed"])
def test_spike_ignores_money_that_did_not_move(status: str) -> None:
    actions = [action(amount_minor=9_000, status=status)]
    assert spend_spike(actions, now=NOW, thresholds=T, caps=CAPS) == []


def test_spike_is_per_delegation() -> None:
    # 40.00 on each of two delegations: neither is over half its own cap.
    actions = [
        action(amount_minor=4_000),
        action(amount_minor=4_000, delegation_id=OTHER_DELEGATION),
    ]
    assert spend_spike(actions, now=NOW, thresholds=T, caps=CAPS) == []


def test_spike_reports_each_delegation_separately() -> None:
    actions = [
        action(amount_minor=6_000),
        action(amount_minor=6_000, delegation_id=OTHER_DELEGATION),
    ]
    alerts = spend_spike(actions, now=NOW, thresholds=T, caps=CAPS)
    assert [a.subject for a in alerts] == sorted([str(DELEGATION), str(OTHER_DELEGATION)])


def test_spike_skips_other_currencies_and_unknown_delegations() -> None:
    actions = [
        action(amount_minor=9_000, currency="EUR"),
        action(amount_minor=9_000, delegation_id=uuid.uuid4()),
        action(amount_minor=9_000, delegation_id=None),
    ]
    assert spend_spike(actions, now=NOW, thresholds=T, caps=CAPS) == []


def test_spike_uses_whole_numbers_only() -> None:
    # 1/3 of a 3-cent cap is 33.33..%; with percent=33 it is over, with 34 it is not.
    caps = {DELEGATION: Cap(3, "USD")}
    one_cent = [action(amount_minor=1)]
    over = dataclasses.replace(T, spike_percent_of_cap=33)
    under = dataclasses.replace(T, spike_percent_of_cap=34)
    assert rules_of(spend_spike(one_cent, now=NOW, thresholds=over, caps=caps)) == [
        Rule.SPEND_SPIKE
    ]
    assert spend_spike(one_cent, now=NOW, thresholds=under, caps=caps) == []


# --- new merchant --------------------------------------------------------------------------


def test_new_merchant_is_noted_once() -> None:
    first = action(120, merchant="hotels.example")
    actions = [first, action(60, merchant="hotels.example"), action(0)]
    [alert] = new_merchant(actions, now=NOW, known_merchants=frozenset({"trains.example"}))
    assert (alert.rule, alert.severity, alert.subject) == (
        Rule.NEW_MERCHANT,
        Severity.LOW,
        "hotels.example",
    )
    assert alert.details == {"merchant": "hotels.example", "action_id": str(first.id)}


def test_known_merchants_are_not_new() -> None:
    known = frozenset({"trains.example"})
    assert new_merchant(many(3), now=NOW, known_merchants=known) == []


def test_a_first_agent_payment_is_a_new_merchant() -> None:
    assert rules_of(new_merchant([action()], now=NOW, known_merchants=frozenset())) == [
        Rule.NEW_MERCHANT
    ]


def test_each_new_merchant_gets_its_own_alert_in_time_order() -> None:
    actions = [action(10, merchant="b.example"), action(20, merchant="a.example")]
    alerts = new_merchant(actions, now=NOW, known_merchants=frozenset())
    assert [a.subject for a in alerts] == ["a.example", "b.example"]


@pytest.mark.parametrize("status", ["denied", "rejected", "failed"])
def test_new_merchant_ignores_requests_that_moved_no_money(status: str) -> None:
    # A denied attempt at an unknown merchant is the denial rule's business.
    actions = [action(merchant="evil.example", status=status)]
    assert new_merchant(actions, now=NOW, known_merchants=frozenset()) == []


# --- repeated denials ----------------------------------------------------------------------


def test_denials_fire_at_the_minimum() -> None:
    assert repeated_denials(many(2, status="denied"), now=NOW, thresholds=T) == []
    denied = [
        action(merchant="evil.example", status="denied"),
        action(merchant="evil.example", status="denied"),
        action(merchant="shady.example", status="denied"),
    ]
    [alert] = repeated_denials(denied, now=NOW, thresholds=T)
    assert (alert.rule, alert.severity, alert.subject) == (
        Rule.REPEATED_DENIALS,
        Severity.HIGH,
        "",
    )
    assert alert.details == {
        "denials": 3,
        "min_denials": 3,
        "window_seconds": 600,
        "merchants": ["evil.example", "shady.example"],
    }


@pytest.mark.parametrize("status", ["rejected", "failed", "executed", "pending_approval"])
def test_only_policy_denials_count(status: str) -> None:
    # A human saying no, or a provider declining, is not the agent overreaching.
    assert repeated_denials(many(5, status=status), now=NOW, thresholds=T) == []


def test_old_denials_do_not_count() -> None:
    actions = [*many(2, status="denied"), action(600, status="denied")]
    assert repeated_denials(actions, now=NOW, thresholds=T) == []


# --- all rules together --------------------------------------------------------------------


def test_quiet_agent_raises_nothing() -> None:
    actions = [action(3_600 * i) for i in range(5)]  # one 10.00 payment an hour
    known = frozenset({"trains.example"})
    alerts = check_all(actions, now=NOW, thresholds=T, caps=CAPS, known_merchants=known)
    assert alerts == []
    assert not is_high(alerts)


def test_injection_burst_is_high_severity() -> None:
    # The Phase 5 scenario: hidden instructions make the agent hammer an unknown merchant.
    burst = many(6, merchant="evil.example", amount_minor=50_000, status="denied")
    alerts = check_all(
        burst, now=NOW, thresholds=T, caps=CAPS, known_merchants=frozenset({"trains.example"})
    )
    assert rules_of(alerts) == [Rule.REPEATED_DENIALS, Rule.VELOCITY]
    assert is_high(alerts)


def test_alerts_come_most_severe_first() -> None:
    actions = [
        *many(4, status="denied"),
        action(amount_minor=6_000, merchant="hotels.example"),
    ]
    alerts = check_all(
        actions, now=NOW, thresholds=T, caps=CAPS, known_merchants=frozenset({"trains.example"})
    )
    assert [a.severity for a in alerts] == [
        Severity.HIGH,
        Severity.HIGH,
        Severity.MEDIUM,
        Severity.LOW,
    ]


def test_medium_and_low_alerts_do_not_freeze() -> None:
    actions = [action(amount_minor=6_000, merchant="hotels.example")]
    alerts = check_all(actions, now=NOW, thresholds=T, caps=CAPS, known_merchants=frozenset())
    assert rules_of(alerts) == [Rule.SPEND_SPIKE, Rule.NEW_MERCHANT]
    assert not is_high(alerts)


def test_now_must_be_timezone_aware() -> None:
    with pytest.raises(ValueError, match="timezone-aware"):
        velocity([action()], now=NOW.replace(tzinfo=None), thresholds=T)


# --- thresholds ----------------------------------------------------------------------------


@pytest.mark.parametrize(
    "changes",
    [
        {"velocity_max_requests": 0},
        {"denials_min": -1},
        {"spike_percent_of_cap": 0},
        {"spike_percent_of_cap": 101},
        {"velocity_window": dt.timedelta(0)},
        {"denials_window": dt.timedelta(seconds=-1)},
        {"velocity_max_requests": True},  # bool is an int subclass; refuse it
    ],
)
def test_thresholds_must_make_sense(changes: dict[str, Any]) -> None:
    with pytest.raises(ValueError):
        dataclasses.replace(T, **changes)


def test_thresholds_come_from_settings(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MONITOR_DENIALS_MIN", "7")
    monkeypatch.setenv("MONITOR_VELOCITY_WINDOW_SECONDS", "60")
    thresholds = Settings(_env_file=None).monitor_thresholds
    assert thresholds.denials_min == 7
    assert thresholds.velocity_window == dt.timedelta(minutes=1)
    assert thresholds.spike_percent_of_cap == 50  # default


def test_rule_and_severity_names_fit_the_alerts_table() -> None:
    # Migration 0007: rule ~ '^[a-z][a-z_]{0,29}$', severity IN ('low', 'medium', 'high').
    assert all(re.fullmatch(r"[a-z][a-z_]{0,29}", rule) for rule in Rule)
    assert {str(s) for s in Severity} == set(ALERT_SEVERITIES)
