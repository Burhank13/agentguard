"""The monitor runner, end to end: requests through `POST /actions/pay`, alerts, freezing."""

import datetime as dt
from typing import Any

import httpx
import pytest
from fastapi.testclient import TestClient
from sqlalchemy import select
from sqlalchemy.orm import Session

from agentguard.config import Settings, get_settings
from agentguard.db.models import Agent, Alert
from agentguard.gateway.app import app
from agentguard.monitor import rules, runner
from agentguard.monitor.breaker import freeze, unfreeze
from agentguard.monitor.rules import Thresholds
from agentguard.payments.mock import MockPaymentAdapter
from tests.conftest import audit_events
from tests.test_api_pay import NOW, Clock, World, decided, pay

pytestmark = pytest.mark.db

TEN_MINUTES = dt.timedelta(minutes=10)


def use_settings(**changes: Any) -> None:
    """The settings the gateway reads for the rest of this test (the client fixture clears
    its overrides afterwards)."""
    app.dependency_overrides[get_settings] = lambda: Settings(**changes)


def attack(client: TestClient, world: World, clock: Clock) -> httpx.Response:
    """What an injected agent tries: an expensive payment to a merchant it may not use."""
    clock.now += dt.timedelta(seconds=10)
    return pay(client, world, clock, merchant="evil.example", amount_minor=50_000)


def errand(client: TestClient, world: World, clock: Clock, **fields: Any) -> dict[str, Any]:
    clock.now += dt.timedelta(seconds=10)
    return decided(pay(client, world, clock, **fields))


def alerts(session: Session, world: World) -> list[Alert]:
    query = select(Alert).where(Alert.agent_id == world.agent.id).order_by(Alert.created_at)
    return list(session.scalars(query))


def rules_raised(session: Session, world: World) -> list[str]:
    return [alert.rule for alert in alerts(session, world)]


def status_of(session: Session, world: World) -> str:
    return session.get_one(Agent, world.agent.id, populate_existing=True).status


# --- the burst that freezes --------------------------------------------------------------


def test_burst_of_suspicious_requests_freezes_the_agent(
    client: TestClient,
    world: World,
    clock: Clock,
    adapter: MockPaymentAdapter,
    app_session: Session,
) -> None:
    for _ in range(4):
        assert decided(attack(client, world, clock))["reason"] == "MERCHANT_NOT_ALLOWED"
    assert status_of(app_session, world) == "active"  # 4 denials: under the threshold

    # The fifth denial is answered as usual, but the agent is frozen before it hears back.
    assert decided(attack(client, world, clock))["reason"] == "MERCHANT_NOT_ALLOWED"
    assert status_of(app_session, world) == "frozen"

    # From now on everything is denied, the harmful and the harmless alike.
    assert decided(attack(client, world, clock))["reason"] == "AGENT_FROZEN"
    assert errand(client, world, clock)["reason"] == "AGENT_FROZEN"
    assert adapter.payments == []

    [alert] = alerts(app_session, world)
    assert (alert.rule, alert.severity) == ("repeated_denials", "high")
    assert alert.details == {
        "subject": "",
        "denials": 5,
        "min_denials": 5,
        "window_seconds": 600,
        "merchants": ["evil.example"],
    }
    logged = [
        (e[0], e[1]) for e in audit_events(app_session) if e[0].startswith(("alert", "agent"))
    ]
    assert logged == [("alert.raised", "gateway"), ("agent.frozen", "gateway")]
    [(_, _, frozen)] = audit_events(app_session, "agent.frozen")
    assert frozen["reason"] == "repeated_denials"

    # The alert names the freeze it caused, in the row and in the log.
    freeze_id = app_session.get_one(Agent, world.agent.id).freeze_id
    assert freeze_id is not None
    assert alert.freeze_id == freeze_id
    assert frozen["freeze_id"] == str(freeze_id)
    [(_, _, raised)] = audit_events(app_session, "alert.raised")
    assert raised["freeze_id"] == str(freeze_id)


def test_velocity_freezes_too(
    client: TestClient, world: World, clock: Clock, app_session: Session
) -> None:
    use_settings(monitor_velocity_max_requests=3)
    for _ in range(3):
        errand(client, world, clock, amount_minor=100)
    assert status_of(app_session, world) == "active"
    errand(client, world, clock, amount_minor=100)  # the fourth inside 5 minutes
    assert status_of(app_session, world) == "frozen"
    assert "velocity" in rules_raised(app_session, world)


def test_spend_spike_alerts_without_freezing(
    client: TestClient, world: World, clock: Clock, app_session: Session
) -> None:
    errand(client, world, clock, amount_minor=3_000)
    errand(client, world, clock, amount_minor=3_000)  # 60.00 of a 100.00 cap in a minute
    assert rules_raised(app_session, world) == ["new_merchant", "spend_spike"]
    assert status_of(app_session, world) == "active"
    assert [a.freeze_id for a in alerts(app_session, world)] == [None, None]


def test_new_merchant_is_noted_once_ever(
    client: TestClient, world: World, clock: Clock, app_session: Session
) -> None:
    errand(client, world, clock)
    errand(client, world, clock)
    clock.now += dt.timedelta(hours=1)  # long after every window
    errand(client, world, clock)
    [alert] = alerts(app_session, world)
    assert (alert.rule, alert.severity, alert.details["merchant"]) == (
        "new_merchant",
        "low",
        "trains.example",
    )
    assert status_of(app_session, world) == "active"


# --- not repeating an alert --------------------------------------------------------------


def test_same_incident_does_not_freeze_again_after_a_human_unfreeze(
    client: TestClient, world: World, clock: Clock, app_session: Session
) -> None:
    for _ in range(5):
        attack(client, world, clock)
    unfreeze(app_session, world.agent.id, actor="operator", now=clock.now)

    # Still inside the window: the five denials are still there, but that alert stands.
    attack(client, world, clock)
    assert status_of(app_session, world) == "active"
    assert rules_raised(app_session, world) == ["repeated_denials"]

    # A new window, a new burst: a new incident.
    clock.now += TEN_MINUTES
    for _ in range(5):
        attack(client, world, clock)
    assert status_of(app_session, world) == "frozen"
    assert rules_raised(app_session, world) == ["repeated_denials", "repeated_denials"]


def test_requests_while_frozen_do_not_count(
    client: TestClient, world: World, clock: Clock, app_session: Session
) -> None:
    """Hammering while frozen achieves nothing, and must not freeze it again once a
    human lifts the freeze."""
    use_settings(monitor_velocity_max_requests=3)
    freeze(app_session, world.agent.id, reason="manual", actor="operator", now=clock.now)
    for _ in range(10):
        assert decided(attack(client, world, clock))["reason"] == "AGENT_FROZEN"
    unfreeze(app_session, world.agent.id, actor="operator", now=clock.now)

    assert errand(client, world, clock)["status"] == "executed"
    assert status_of(app_session, world) == "active"
    assert rules_raised(app_session, world) == ["new_merchant"]


# --- a broken monitor does not break payments --------------------------------------------


def test_monitor_failure_does_not_fail_the_request(
    client: TestClient,
    world: World,
    clock: Clock,
    app_session: Session,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    def broken(*args: Any, **kwargs: Any) -> None:
        raise RuntimeError("monitor bug")

    monkeypatch.setattr(runner, "check_agent", broken)
    assert errand(client, world, clock)["status"] == "executed"  # paid, and told so
    assert "monitor failed for agent" in caplog.text
    assert alerts(app_session, world) == []


# --- the scheduled pass ------------------------------------------------------------------


def test_scheduled_pass_expires_approvals_and_checks_agents(
    client: TestClient, world: World, clock: Clock, app_session: Session
) -> None:
    # The gateway's own checks are switched off here (thresholds out of reach), so only
    # the scheduled pass, with the real thresholds, can raise anything.
    use_settings(monitor_denials_min=1_000, monitor_velocity_max_requests=1_000)
    waiting = pay(client, world, clock, amount_minor=6_000)  # at NOW
    assert waiting.status_code == 202
    clock.now = NOW + TEN_MINUTES
    for _ in range(5):
        attack(client, world, clock)
    assert status_of(app_session, world) == "active"

    clock.now = NOW + dt.timedelta(minutes=15)  # the pending request's time is up
    settings = Settings()
    result = runner.run_pass(
        app_session,
        now=clock.now,
        thresholds=settings.monitor_thresholds,
        approval_ttl=settings.approval_ttl,
    )
    assert [str(o.action.id) for o in result.expired] == [waiting.json()["id"]]
    [checked] = result.agents
    assert checked.agent_id == world.agent.id
    assert checked.froze
    assert [alert.rule for alert in checked.raised] == ["repeated_denials"]
    assert status_of(app_session, world) == "frozen"


def test_scheduled_pass_skips_quiet_agents(app_session: Session, world: World) -> None:
    settings = Settings()
    result = runner.run_pass(
        app_session, now=NOW, thresholds=settings.monitor_thresholds, approval_ttl=TEN_MINUTES
    )
    assert (result.expired, result.agents) == ([], [])


# --- which alerts carry the freeze_id ---------------------------------------------------


def fire(monkeypatch: pytest.MonkeyPatch, *found: rules.Alert) -> None:
    """Make the rules report exactly these alerts on the next run."""
    monkeypatch.setattr(runner.rules, "check_all", lambda *args, **kwargs: list(found))


HIGH = rules.Alert(rules.Rule.VELOCITY, rules.Severity.HIGH, "", {"requests": 99})
LOW = rules.Alert(rules.Rule.NEW_MERCHANT, rules.Severity.LOW, "shop.example", {})


def test_only_the_high_alerts_of_the_freezing_pass_carry_its_id(
    app_session: Session, world: World, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The low alert was raised in the same pass but did not cause the freeze."""
    fire(monkeypatch, HIGH, LOW)
    result = runner.check_agent(app_session, world.agent.id, now=NOW, thresholds=Thresholds())
    assert result.froze
    freeze_id = app_session.get_one(Agent, world.agent.id).freeze_id
    assert {a.rule: a.freeze_id for a in alerts(app_session, world)} == {
        "velocity": freeze_id,
        "new_merchant": None,
    }


def test_alerts_on_an_already_frozen_agent_carry_no_freeze_id(
    app_session: Session, world: World, monkeypatch: pytest.MonkeyPatch
) -> None:
    """They did not cause the freeze that is in place, so they are not shown as its cause."""
    freeze(app_session, world.agent.id, reason="manual", actor="operator", now=NOW)
    before = app_session.get_one(Agent, world.agent.id).freeze_id
    fire(monkeypatch, HIGH)
    later = NOW + TEN_MINUTES
    result = runner.check_agent(app_session, world.agent.id, now=later, thresholds=Thresholds())
    assert not result.froze
    [alert] = alerts(app_session, world)
    assert alert.freeze_id is None
    assert app_session.get_one(Agent, world.agent.id).freeze_id == before
