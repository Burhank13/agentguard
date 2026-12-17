"""`agentguard monitor run [--every N]`: the scheduled pass from the CLI."""

import datetime as dt

import pytest
from fastapi.testclient import TestClient
from sqlalchemy.orm import Session, sessionmaker
from typer.testing import CliRunner, Result

from agentguard import cli
from agentguard.config import Settings, get_settings
from agentguard.db.models import Agent
from agentguard.gateway.app import app
from tests.test_api_pay import NOW, Clock, World, pay

pytestmark = pytest.mark.db

runner = CliRunner()


@pytest.fixture(autouse=True)
def cli_on_the_test_connection(
    app_session: Session, clock: Clock, monkeypatch: pytest.MonkeyPatch
) -> None:
    factory = sessionmaker(
        bind=app_session.connection(),
        class_=Session,
        expire_on_commit=False,
        join_transaction_mode="create_savepoint",
    )
    monkeypatch.setattr(cli, "get_session_factory", lambda: factory)
    monkeypatch.setattr(cli, "_now", lambda: clock.now)
    monkeypatch.setattr(cli, "get_settings", Settings)  # defaults, whatever .env says


def run(*args: str) -> Result:
    return runner.invoke(cli.app, list(args))


def burst_the_gateway_missed(client: TestClient, world: World, clock: Clock) -> None:
    """Five denials made while the gateway's own checks were set out of reach."""
    app.dependency_overrides[get_settings] = lambda: Settings(monitor_denials_min=1_000)
    for _ in range(5):
        clock.now += dt.timedelta(seconds=10)
        pay(client, world, clock, merchant="evil.example")


def test_one_pass_raises_and_freezes(
    client: TestClient, world: World, clock: Clock, app_session: Session
) -> None:
    burst_the_gateway_missed(client, world, clock)
    result = run("monitor", "run")
    assert result.exit_code == 0, result.output
    assert result.output.splitlines() == [
        f"alert:   {world.agent.id}  high   repeated_denials  -",
        f"frozen:  {world.agent.id}",
        "2026-12-09T12:00:50Z  checked 1 agents, raised 1 alerts, froze 1, expired 0 approvals",
    ]
    assert app_session.get_one(Agent, world.agent.id, populate_existing=True).status == "frozen"

    # The next pass finds the same incident and stays quiet.
    again = run("monitor", "run")
    assert again.output.splitlines()[-1].endswith("raised 0 alerts, froze 0, expired 0 approvals")


def test_quiet_pass(world: World) -> None:
    result = run("monitor", "run")
    assert (result.exit_code, result.output) == (
        0,
        "2026-12-09T12:00:00Z  checked 0 agents, raised 0 alerts, froze 0, expired 0 approvals\n",
    )


def test_every_repeats_until_interrupted(world: World, monkeypatch: pytest.MonkeyPatch) -> None:
    naps: list[int] = []

    def nap(seconds: int) -> None:
        naps.append(seconds)
        if len(naps) == 2:
            raise KeyboardInterrupt

    monkeypatch.setattr(cli, "_sleep", nap)
    result = run("monitor", "run", "--every=30")
    assert result.exit_code == 0, result.output
    assert naps == [30, 30]  # pass, nap, pass, nap (Ctrl+C)
    lines = result.output.splitlines()
    assert [line.endswith("expired 0 approvals") for line in lines[:2]] == [True, True]
    assert lines[2:] == ["stopped"]


def test_every_must_be_positive() -> None:
    assert run("monitor", "run", "--every=0").exit_code == 2


def test_pass_reports_expired_approvals(client: TestClient, world: World, clock: Clock) -> None:
    waiting = pay(client, world, clock, amount_minor=6_000)
    clock.now = NOW + dt.timedelta(minutes=15)
    result = run("monitor", "run")
    assert result.output.splitlines()[0] == f"expired: {waiting.json()['id']}"
    assert result.output.rstrip().endswith("expired 1 approvals")
