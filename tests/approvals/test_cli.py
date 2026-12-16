"""`agentguard approvals list | approve | reject`: the operator deciding from the CLI."""

import datetime as dt
import uuid

import pytest
from fastapi.testclient import TestClient
from sqlalchemy.orm import Session, sessionmaker
from typer.testing import CliRunner, Result

from agentguard import cli
from agentguard.delegation.service import revoke
from agentguard.payments.mock import MockPaymentAdapter
from tests.conftest import audit_events
from tests.test_api_pay import NOW, BrokenAdapter, Clock, World, pay

pytestmark = pytest.mark.db

runner = CliRunner()


@pytest.fixture(autouse=True)
def cli_on_the_test_connection(
    app_session: Session,
    clock: Clock,
    adapter: MockPaymentAdapter,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Point the CLI at the same rolled-back connection the API test client uses, with the
    same clock and payment adapter, so requests made over HTTP can be decided here."""
    factory = sessionmaker(
        bind=app_session.connection(),
        class_=Session,
        expire_on_commit=False,
        join_transaction_mode="create_savepoint",
    )
    monkeypatch.setattr(cli, "get_session_factory", lambda: factory)
    monkeypatch.setattr(cli, "_now", lambda: clock.now)
    monkeypatch.setattr(cli, "get_payment_adapter", lambda: adapter)


def run(*args: str) -> Result:
    return runner.invoke(cli.app, list(args))


def ask(client: TestClient, world: World, clock: Clock) -> str:
    response = pay(client, world, clock, amount_minor=6_000)
    assert response.status_code == 202, response.text
    action_id: str = response.json()["id"]
    return action_id


def lines(result: Result) -> dict[str, str]:
    return {
        label.strip(): value.strip()
        for label, _, value in (line.partition(":") for line in result.output.splitlines())
    }


# --- list --------------------------------------------------------------------------------


def test_list_shows_what_is_waiting(client: TestClient, world: World, clock: Clock) -> None:
    action_id = ask(client, world, clock)
    result = run("approvals", "list", f"--agent={world.agent.id}")
    assert result.exit_code == 0, result.output
    [line] = result.output.splitlines()
    assert line.startswith(f"{action_id}  6000 USD  trains.example  travel  agent {world.agent.id}")
    assert line.endswith("expires 2026-12-09T12:15:00Z")


def test_list_marks_expired_requests(client: TestClient, world: World, clock: Clock) -> None:
    ask(client, world, clock)
    clock.now = NOW + dt.timedelta(minutes=15)
    result = run("approvals", "list", f"--agent={world.agent.id}")
    assert result.output.rstrip().endswith("EXPIRED")


def test_list_with_nothing_waiting(world: World) -> None:
    result = run("approvals", "list", f"--agent={world.agent.id}")
    assert (result.exit_code, result.output) == (0, "nothing waiting for approval\n")


# --- approve -----------------------------------------------------------------------------


def test_approve_pays(
    client: TestClient,
    world: World,
    clock: Clock,
    adapter: MockPaymentAdapter,
    app_session: Session,
) -> None:
    action_id = ask(client, world, clock)
    result = run("approvals", "approve", action_id)
    assert result.exit_code == 0, result.output
    out = lines(result)
    assert (out["status"], out["decided by"]) == ("executed", "cli")
    assert out["reference"].startswith("mock_")
    assert [p.ref for p in adapter.payments] == [action_id]
    assert ("action.approved", "cli") in [(e[0], e[1]) for e in audit_events(app_session)]


def test_approve_that_fails_the_recheck_exits_2(
    client: TestClient, world: World, clock: Clock, app_session: Session
) -> None:
    action_id = ask(client, world, clock)
    revoke(app_session, world.delegation.id, actor="cli", now=NOW)
    result = run("approvals", "approve", action_id)
    assert result.exit_code == 2, result.output
    out = lines(result)
    assert (out["status"], out["reason"]) == ("rejected", "DELEGATION_INVALID")
    assert out["detail"] == "delegation is no longer valid: REVOKED"


def test_late_approve_exits_2_as_expired(client: TestClient, world: World, clock: Clock) -> None:
    action_id = ask(client, world, clock)
    clock.now = NOW + dt.timedelta(minutes=15)
    result = run("approvals", "approve", action_id)
    assert result.exit_code == 2, result.output
    out = lines(result)
    assert (out["status"], out["decided by"], out["reason"]) == ("rejected", "gateway", "EXPIRED")


def test_unknown_outcome_is_an_error(
    client: TestClient, world: World, clock: Clock, monkeypatch: pytest.MonkeyPatch
) -> None:
    action_id = ask(client, world, clock)
    monkeypatch.setattr(cli, "get_payment_adapter", BrokenAdapter)
    result = run("approvals", "approve", action_id)
    assert result.exit_code == 1
    assert "payment outcome is unknown" in result.output


# --- reject ------------------------------------------------------------------------------


def test_reject(client: TestClient, world: World, clock: Clock) -> None:
    action_id = ask(client, world, clock)
    result = run("approvals", "reject", action_id)
    assert result.exit_code == 0, result.output
    out = lines(result)
    assert (out["status"], out["decided by"]) == ("rejected", "cli")
    assert "reason" not in out


# --- errors ------------------------------------------------------------------------------


@pytest.mark.parametrize("command", ["approve", "reject"])
def test_deciding_twice_is_an_error(
    client: TestClient, world: World, clock: Clock, command: str
) -> None:
    action_id = ask(client, world, clock)
    assert run("approvals", "reject", action_id).exit_code == 0
    result = run("approvals", command, action_id)
    assert result.exit_code == 1
    assert "is rejected, not pending approval" in result.output


@pytest.mark.parametrize("command", ["approve", "reject"])
def test_unknown_request_is_an_error(command: str) -> None:
    action_id = uuid.uuid4()
    result = run("approvals", command, str(action_id))
    assert result.exit_code == 1
    assert f"no action request {action_id}" in result.output


def test_bad_id_is_a_usage_error() -> None:
    assert run("approvals", "approve", "not-a-uuid").exit_code == 2
