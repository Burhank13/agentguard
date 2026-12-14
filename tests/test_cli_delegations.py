"""CLI commands for keys, principals, agents and delegations."""

import uuid
from collections.abc import Iterator
from pathlib import Path

import pytest
from sqlalchemy import Engine
from sqlalchemy.orm import Session, sessionmaker
from typer.testing import CliRunner, Result

from agentguard import cli
from agentguard.core.crypto import public_key_from_private
from tests.conftest import audit_events

runner = CliRunner()


@pytest.fixture(autouse=True)
def rolled_back_database(
    app_engine: Engine, monkeypatch: pytest.MonkeyPatch
) -> Iterator[sessionmaker[Session]]:
    """Let the CLI commit for real as the app login, inside a transaction rolled back after.

    Yields the CLI's session factory, so a test can read what the CLI wrote.
    """
    with app_engine.connect() as connection:
        transaction = connection.begin()
        factory = sessionmaker(
            bind=connection,
            class_=Session,
            expire_on_commit=False,
            join_transaction_mode="create_savepoint",
        )
        monkeypatch.setattr(cli, "get_session_factory", lambda: factory)
        yield factory
        transaction.rollback()


def run(*args: str) -> Result:
    return runner.invoke(cli.app, list(args))


def ok(*args: str) -> str:
    result = run(*args)
    assert result.exit_code == 0, result.output
    return result.output


def value_of(output: str, label: str) -> str:
    for line in output.splitlines():
        if line.startswith(f"{label}:"):
            return line.split(":", 1)[1].strip()
    raise AssertionError(f"no {label!r} in output:\n{output}")


def new_key(path: Path) -> str:
    return value_of(ok("keys", "new", str(path)), "public key")


def new_principal(public_key: str) -> str:
    out = ok("principal", "create", "--name", "Asha", f"--public-key={public_key}")
    return value_of(out, "principal id")


def new_agent(principal_id: str, public_key: str) -> str:
    out = ok(
        "agent",
        "create",
        f"--principal-id={principal_id}",
        "--name=booker",
        f"--public-key={public_key}",
    )
    return value_of(out, "agent id")


@pytest.fixture
def setup(tmp_path: Path) -> tuple[Path, str]:
    """A registered principal and agent; returns the principal key file and the agent id."""
    key_file = tmp_path / "principal.key"
    principal_id = new_principal(new_key(key_file))
    agent_id = new_agent(principal_id, new_key(tmp_path / "agent.key"))
    return key_file, agent_id


def issue_args(key_file: Path, agent_id: str, **changes: str) -> list[str]:
    options = {
        "agent-id": agent_id,
        "key": str(key_file),
        "cap-minor": "10000",
        "currency": "USD",
        "period": "week",
        "merchant": "trains.example",
        "purpose": "travel",
        "approval-threshold-minor": "5000",
    }
    options.update({name.replace("_", "-"): value for name, value in changes.items()})
    return ["delegation", "issue", *(f"--{name}={value}" for name, value in options.items())]


def test_keys_new_writes_matching_private_key(tmp_path: Path) -> None:
    path = tmp_path / "a.key"
    output = ok("keys", "new", str(path))
    private_key = path.read_text().strip()
    assert public_key_from_private(private_key) == value_of(output, "public key")
    assert private_key not in output


def test_keys_new_never_overwrites(tmp_path: Path) -> None:
    path = tmp_path / "a.key"
    new_key(path)
    before = path.read_text()
    result = run("keys", "new", str(path))
    assert result.exit_code == 1
    assert "already exists" in result.output
    assert path.read_text() == before


def test_keys_new_requires_key_suffix(tmp_path: Path) -> None:
    result = run("keys", "new", str(tmp_path / "a.txt"))
    assert result.exit_code == 1
    assert not (tmp_path / "a.txt").exists()


def test_keys_new_missing_directory(tmp_path: Path) -> None:
    result = run("keys", "new", str(tmp_path / "nowhere" / "a.key"))
    assert result.exit_code == 1
    assert "cannot write" in result.output


@pytest.mark.parametrize(
    ("name", "public_key", "message"),
    [("Asha", "nonsense", "public key"), ("   ", None, "name"), ("x" * 201, None, "name")],
)
def test_principal_create_rejects_bad_input(
    tmp_path: Path, name: str, public_key: str | None, message: str
) -> None:
    public_key = public_key or new_key(tmp_path / "p.key")
    result = run("principal", "create", f"--name={name}", f"--public-key={public_key}")
    assert result.exit_code == 1
    assert message in result.output


def test_principal_create_rejects_duplicate_key(tmp_path: Path) -> None:
    public_key = new_key(tmp_path / "p.key")
    new_principal(public_key)
    result = run("principal", "create", "--name=Other", f"--public-key={public_key}")
    assert result.exit_code == 1
    assert "already registered" in result.output


def test_agent_create_unknown_principal(tmp_path: Path) -> None:
    public_key = new_key(tmp_path / "a.key")
    result = run(
        "agent",
        "create",
        f"--principal-id={uuid.uuid4()}",
        "--name=x",
        f"--public-key={public_key}",
    )
    assert result.exit_code == 1
    assert "no principal" in result.output


def test_issue_show_revoke(setup: tuple[Path, str]) -> None:
    key_file, agent_id = setup
    out = ok(*issue_args(key_file, agent_id), "--merchant=hotels.example")
    delegation_id = value_of(out, "delegation id")

    shown = ok("delegation", "show", delegation_id)
    assert value_of(shown, "status") == "VALID"
    assert '"merchant_allowlist":["trains.example","hotels.example"]' in shown
    assert key_file.read_text().strip() not in shown

    ok("delegation", "revoke", delegation_id)
    shown = ok("delegation", "show", delegation_id)
    assert value_of(shown, "status") == "REVOKED"
    assert "revoked at:" in shown

    again = run("delegation", "revoke", delegation_id)
    assert again.exit_code == 1
    assert "already revoked" in again.output


def test_issue_future_start(setup: tuple[Path, str]) -> None:
    out = ok(*issue_args(*setup, not_before="2999-01-01T00:00:00Z", valid_days="1"))
    assert value_of(out, "expires at") == "2999-01-02T00:00:00Z"
    shown = ok("delegation", "show", value_of(out, "delegation id"))
    assert value_of(shown, "status") == "NOT_YET_VALID"


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"cap_minor": "0"}, "spend_cap_minor"),
        ({"currency": "XXX"}, "currency"),
        ({"period": "year"}, "period"),
        ({"merchant": "Trains.Example"}, "merchant_allowlist"),
        ({"purpose": "gambling"}, "purpose"),
        ({"approval_threshold_minor": "20000"}, "must not exceed"),
        ({"not_before": "tomorrow"}, "ISO 8601"),
        ({"not_before": "2999-01-01T00:00:00"}, "timezone"),
        ({"not_before": "2000-01-01T00:00:00Z"}, "EXPIRED"),
    ],
)
def test_issue_rejects_bad_input(
    setup: tuple[Path, str], changes: dict[str, str], message: str
) -> None:
    result = run(*issue_args(*setup, **changes))
    assert result.exit_code == 1
    assert message in result.output


@pytest.mark.parametrize("days", ["0", "366"])
def test_issue_rejects_bad_lifetime(setup: tuple[Path, str], days: str) -> None:
    assert run(*issue_args(*setup, valid_days=days)).exit_code == 2


def test_issue_missing_key_file(setup: tuple[Path, str], tmp_path: Path) -> None:
    result = run(*issue_args(tmp_path / "gone.key", setup[1]))
    assert result.exit_code == 1
    assert "cannot read key file" in result.output


@pytest.mark.parametrize("contents", [b"", b"not a key", b"\xff\xfe"])
def test_issue_malformed_key_file(setup: tuple[Path, str], tmp_path: Path, contents: bytes) -> None:
    bad = tmp_path / "bad.key"
    bad.write_bytes(contents)
    result = run(*issue_args(bad, setup[1]))
    assert result.exit_code == 1
    assert "valid private key" in result.output


def test_issue_with_wrong_key(setup: tuple[Path, str], tmp_path: Path) -> None:
    other = tmp_path / "other.key"
    new_key(other)
    result = run(*issue_args(other, setup[1]))
    assert result.exit_code == 1
    assert "BAD_SIGNATURE" in result.output


def test_issue_unknown_agent(setup: tuple[Path, str]) -> None:
    result = run(*issue_args(setup[0], str(uuid.uuid4())))
    assert result.exit_code == 1
    assert "no agent" in result.output


@pytest.mark.parametrize("command", ["show", "revoke"])
def test_unknown_delegation(command: str) -> None:
    result = run("delegation", command, str(uuid.uuid4()))
    assert result.exit_code == 1


def test_invalid_id_is_a_usage_error() -> None:
    assert run("delegation", "show", "not-a-uuid").exit_code == 2


# --- audit log -------------------------------------------------------------------------


def test_registrations_and_permission_changes_are_logged(
    tmp_path: Path, rolled_back_database: sessionmaker[Session]
) -> None:
    principal_public = new_key(tmp_path / "principal.key")
    agent_public = new_key(tmp_path / "agent.key")
    principal_id = new_principal(principal_public)
    agent_id = new_agent(principal_id, agent_public)
    delegation_id = value_of(ok(*issue_args(tmp_path / "principal.key", agent_id)), "delegation id")
    ok("delegation", "revoke", delegation_id)

    with rolled_back_database() as session:
        logged = audit_events(session)
    assert [(event, actor) for event, actor, _ in logged] == [
        ("principal.registered", "cli"),
        ("agent.registered", "cli"),
        ("delegation.issued", f"principal:{principal_id}"),
        ("delegation.revoked", "cli"),
    ]
    assert logged[0][2] == {"principal_id": principal_id, "public_key": principal_public}
    assert logged[1][2] == {
        "agent_id": agent_id,
        "principal_id": principal_id,
        "name": "booker",
        "public_key": agent_public,
    }
    assert logged[3][2]["delegation_id"] == delegation_id
    # The principal's name is personal data and stays out of the permanent log.
    assert all("Asha" not in str(payload) for _, _, payload in logged)


def test_failed_commands_log_nothing(
    tmp_path: Path, rolled_back_database: sessionmaker[Session]
) -> None:
    key = new_key(tmp_path / "a.key")
    assert (
        run(
            "agent", "create", f"--principal-id={uuid.uuid4()}", "--name=x", f"--public-key={key}"
        ).exit_code
        == 1
    )
    assert run("delegation", "revoke", str(uuid.uuid4())).exit_code == 1
    with rolled_back_database() as session:
        assert audit_events(session) == []
