"""`agentguard agent show | unfreeze`: lifting a freeze from the CLI, as the operator (in
the database) or as the principal (`--key`, through the gateway)."""

import datetime as dt
import uuid
from pathlib import Path
from urllib.parse import urlsplit

import pytest
from fastapi.testclient import TestClient
from sqlalchemy.orm import Session, sessionmaker
from typer.testing import CliRunner, Result

from agentguard import cli
from agentguard.agent_client import GatewayUnreachable
from agentguard.db.models import Agent
from agentguard.monitor.breaker import freeze, unfreeze
from tests.conftest import audit_events
from tests.monitor.test_runner import attack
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


def test_operator_show_lists_the_alerts_behind_a_monitor_freeze(
    client: TestClient, world: World, clock: Clock
) -> None:
    for _ in range(5):
        attack(client, world, clock)
    shown = run("agent", "show", str(world.agent.id))
    assert "status:    frozen" in shown.output
    assert "repeated_denials (high):" in shown.output


# --- as the principal, through the gateway ---------------------------------------------

Sent = list[tuple[str, str]]


@pytest.fixture
def sent(client: TestClient, monkeypatch: pytest.MonkeyPatch) -> Sent:
    """Send the CLI's gateway calls to the app in-process; record (method, path)."""
    calls: Sent = []

    def send(method: str, url: str, headers: dict[str, str], body: bytes) -> tuple[int, bytes]:
        path = urlsplit(url).path
        calls.append((method, path))
        response = client.request(method, path, headers=headers, content=body)
        return response.status_code, response.content

    monkeypatch.setattr(cli, "_gateway_send", send)
    return calls


@pytest.fixture
def principal_key(world: World, tmp_path: Path) -> Path:
    path = tmp_path / "principal.key"
    path.write_text(world.principal_keys.private_key + "\n", encoding="ascii")
    return path


def as_principal(command: str, world: World, key: Path, *extra: str, answer: str = "") -> Result:
    args = ["agent", command, str(world.agent.id), f"--key={key}", *extra]
    return runner.invoke(cli.app, args, input=answer)


def status_of(session: Session, world: World) -> str:
    return session.get_one(Agent, world.agent.id, populate_existing=True).status


def monitor_freezes(client: TestClient, world: World, clock: Clock) -> None:
    for _ in range(5):
        attack(client, world, clock)
    clock.now += dt.timedelta(minutes=5)


def test_principal_sees_why_the_agent_was_frozen(
    client: TestClient, world: World, clock: Clock, principal_key: Path, sent: Sent
) -> None:
    monitor_freezes(client, world, clock)
    shown = as_principal("show", world, principal_key)
    assert shown.exit_code == 0, shown.output
    assert "status:    frozen" in shown.output
    assert "freeze id: " in shown.output
    assert "repeated_denials (high):" in shown.output
    assert '"merchants":["evil.example"]' in shown.output
    assert sent == [("GET", f"/agents/{world.agent.id}")]


def test_principal_shows_an_active_agent(world: World, principal_key: Path, sent: Sent) -> None:
    shown = as_principal("show", world, principal_key)
    assert shown.exit_code == 0, shown.output
    assert "status:    active" in shown.output
    assert "frozen at" not in shown.output


def test_a_freeze_by_hand_says_so(
    world: World, app_session: Session, principal_key: Path, sent: Sent
) -> None:
    freeze(app_session, world.agent.id, reason="manual", actor="operator", now=NOW)
    shown = as_principal("show", world, principal_key)
    assert "frozen at: 2026-12-09T12:00:00.000000Z" in shown.output
    assert "no alerts linked to this freeze" in shown.output


def test_principal_unfreezes_after_reading(
    client: TestClient,
    world: World,
    clock: Clock,
    app_session: Session,
    principal_key: Path,
    sent: Sent,
) -> None:
    monitor_freezes(client, world, clock)
    result = as_principal("unfreeze", world, principal_key, "--yes")
    assert result.exit_code == 0, result.output
    assert "repeated_denials (high):" in result.output  # shown before lifting
    assert result.output.endswith(f"unfrozen: {world.agent.id}\n")
    assert status_of(app_session, world) == "active"
    [(_, actor, _)] = audit_events(app_session, "agent.unfrozen")
    assert actor == f"principal:{world.agent.principal_id}"
    assert sent == [
        ("GET", f"/agents/{world.agent.id}"),
        ("POST", f"/agents/{world.agent.id}/unfreeze"),
    ]


def test_principal_confirms_at_the_prompt(
    world: World, app_session: Session, principal_key: Path, sent: Sent
) -> None:
    freeze(app_session, world.agent.id, reason="manual", actor="operator", now=NOW)
    result = as_principal("unfreeze", world, principal_key, answer="y\n")
    assert result.exit_code == 0, result.output
    assert "Lift this freeze?" in result.output
    assert status_of(app_session, world) == "active"


def test_saying_no_leaves_it_frozen(
    world: World, app_session: Session, principal_key: Path, sent: Sent
) -> None:
    freeze(app_session, world.agent.id, reason="manual", actor="operator", now=NOW)
    result = as_principal("unfreeze", world, principal_key, answer="n\n")
    assert result.exit_code == 1
    assert "Aborted" in result.output
    assert status_of(app_session, world) == "frozen"
    assert [method for method, _ in sent] == ["GET"]  # nothing was signed or sent


def test_a_new_freeze_after_reading_is_not_lifted(
    world: World,
    app_session: Session,
    clock: Clock,
    principal_key: Path,
    sent: Sent,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Between the read and the unfreeze the agent is unfrozen and frozen again: the
    principal approved lifting the freeze they were shown, not this new one."""
    freeze(app_session, world.agent.id, reason="manual", actor="operator", now=NOW)
    later = NOW + dt.timedelta(minutes=10)
    send = cli._gateway_send

    def refreeze_after_the_read(
        method: str, url: str, headers: dict[str, str], body: bytes
    ) -> tuple[int, bytes]:
        answer = send(method, url, headers, body)
        if method == "GET":
            unfreeze(app_session, world.agent.id, actor="operator", now=later)
            freeze(app_session, world.agent.id, reason="velocity", actor="gateway", now=later)
        return answer

    monkeypatch.setattr(cli, "_gateway_send", refreeze_after_the_read)
    result = as_principal("unfreeze", world, principal_key, "--yes")
    assert result.exit_code == 1
    assert "was frozen again at 2026-12-09T12:10:00.000000Z" in result.output
    assert "Nothing was lifted: run this again to see the new freeze." in result.output
    assert status_of(app_session, world) == "frozen"
    assert app_session.get_one(Agent, world.agent.id).frozen_at == later


def test_operator_lifting_it_first_is_reported_as_the_gateway_says(
    world: World,
    app_session: Session,
    principal_key: Path,
    sent: Sent,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    freeze(app_session, world.agent.id, reason="manual", actor="operator", now=NOW)
    send = cli._gateway_send

    def operator_unfreezes_after_the_read(
        method: str, url: str, headers: dict[str, str], body: bytes
    ) -> tuple[int, bytes]:
        answer = send(method, url, headers, body)
        if method == "GET" and status_of(app_session, world) == "frozen":
            unfreeze(app_session, world.agent.id, actor="operator", now=NOW)
        return answer

    monkeypatch.setattr(cli, "_gateway_send", operator_unfreezes_after_the_read)
    result = as_principal("unfreeze", world, principal_key, "--yes")
    assert result.exit_code == 1
    assert "HTTP 409" in result.output and "is not frozen" in result.output
    [(_, actor, _)] = audit_events(app_session, "agent.unfrozen")
    assert actor == "operator"


def test_unfreezing_an_active_agent_sends_nothing(
    world: World, principal_key: Path, sent: Sent
) -> None:
    result = as_principal("unfreeze", world, principal_key, "--yes")
    assert result.exit_code == 1
    assert "is not frozen" in result.output
    assert [method for method, _ in sent] == ["GET"]


@pytest.mark.parametrize("command", ["show", "unfreeze"])
def test_the_agents_own_key_is_refused(
    world: World, app_session: Session, tmp_path: Path, sent: Sent, command: str
) -> None:
    freeze(app_session, world.agent.id, reason="manual", actor="operator", now=NOW)
    key = tmp_path / "agent.key"
    key.write_text(world.agent_keys.private_key, encoding="ascii")
    result = as_principal(command, world, key, *(["--yes"] if command == "unfreeze" else []))
    assert result.exit_code == 1
    assert "HTTP 403" in result.output
    assert status_of(app_session, world) == "frozen"


def test_unknown_agent_through_the_gateway(principal_key: Path, sent: Sent) -> None:
    agent_id = uuid.uuid4()
    result = runner.invoke(cli.app, ["agent", "show", str(agent_id), f"--key={principal_key}"])
    assert result.exit_code == 1
    assert "HTTP 404" in result.output


def test_bad_gateway_url(world: World, principal_key: Path) -> None:
    result = as_principal("show", world, principal_key, "--gateway=ftp://gateway.test")
    assert result.exit_code == 1
    assert "gateway URL" in result.output


def test_unreachable_gateway(
    world: World, principal_key: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def down(*args: object) -> tuple[int, bytes]:
        raise GatewayUnreachable("connection refused")

    monkeypatch.setattr(cli, "_gateway_send", down)
    result = as_principal("show", world, principal_key, "--gateway=http://gw.test:9")
    assert result.exit_code == 1
    assert "cannot reach the gateway at http://gw.test:9: connection refused" in result.output


def test_unreadable_key_file(world: World, tmp_path: Path) -> None:
    result = as_principal("show", world, tmp_path / "missing.key")
    assert result.exit_code == 1
    assert "cannot read key file" in result.output
