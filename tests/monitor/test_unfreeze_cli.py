"""`agentguard agent show | unfreeze`: the operator lifting a freeze from the CLI."""

import uuid

import pytest
from sqlalchemy.orm import Session, sessionmaker
from typer.testing import CliRunner, Result

from agentguard import cli
from agentguard.db.models import Agent
from agentguard.monitor.breaker import freeze
from tests.conftest import audit_events
from tests.test_api_pay import NOW, Clock, World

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


def run(*args: str) -> Result:
    return runner.invoke(cli.app, list(args))


def test_show_and_unfreeze(world: World, app_session: Session) -> None:
    freeze(app_session, world.agent.id, reason="velocity", actor="gateway", now=NOW)

    shown = run("agent", "show", str(world.agent.id))
    assert shown.exit_code == 0, shown.output
    assert "status:    frozen" in shown.output
    assert "frozen at: 2026-12-09T12:00:00.000000Z" in shown.output

    result = run("agent", "unfreeze", str(world.agent.id))
    assert (result.exit_code, result.output) == (0, f"unfrozen: {world.agent.id}\n")
    assert app_session.get_one(Agent, world.agent.id, populate_existing=True).status == "active"
    [(_, actor, _)] = audit_events(app_session, "agent.unfrozen")
    assert actor == "cli"

    shown = run("agent", "show", str(world.agent.id))
    assert "status:    active" in shown.output
    assert "frozen at" not in shown.output


def test_unfreeze_an_active_agent_is_an_error(world: World) -> None:
    result = run("agent", "unfreeze", str(world.agent.id))
    assert result.exit_code == 1
    assert "is not frozen" in result.output


@pytest.mark.parametrize("command", ["show", "unfreeze"])
def test_unknown_agent_is_an_error(command: str) -> None:
    agent_id = uuid.uuid4()
    result = run("agent", command, str(agent_id))
    assert result.exit_code == 1
    assert str(agent_id) in result.output
