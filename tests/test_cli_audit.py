"""`agentguard audit verify` and `audit show`.

`verify` runs exactly as shipped, against real committed entries that are then tampered
with as the owner. `show` reads a rolled-back world through the CLI's session factory.
"""

import uuid
from collections.abc import Iterator
from pathlib import Path

import pytest
from sqlalchemy import Engine, create_engine, delete
from sqlalchemy.orm import Session, sessionmaker
from typer.testing import CliRunner, Result

from agentguard import cli
from agentguard.config import Settings
from agentguard.core.crypto import generate_keypair
from agentguard.db.models import Principal
from tests.audit_world import World, build_world
from tests.conftest import commit_events, tamper_committed

pytestmark = pytest.mark.db

runner = CliRunner()


def run(*args: str) -> Result:
    return runner.invoke(cli.app, list(args))


@pytest.fixture(autouse=True)
def empty_witness(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Not whatever anchors.jsonl the working folder holds (see test_cli_anchor.py)."""
    settings = Settings(anchor_type="local", anchor_file=tmp_path / "anchors.jsonl")
    monkeypatch.setattr(cli, "get_settings", lambda: settings)


# --- audit verify --------------------------------------------------------------------


@pytest.mark.usefixtures("committed_log")
def test_verify_passes_on_clean_data(engine: Engine) -> None:
    commit_events(engine, 5)
    result = run("audit", "verify")
    assert result.exit_code == 0, result.output
    assert "audit log intact: 5 entries, last seq 5" in result.output
    assert "database matches the log" in result.output


@pytest.mark.usefixtures("committed_log")
def test_verify_pinpoints_a_tampered_entry(engine: Engine) -> None:
    commit_events(engine, 5)
    tamper_committed(engine, 3)
    result = run("audit", "verify")
    assert result.exit_code == 1
    assert "AUDIT LOG BROKEN at seq 3: PAYLOAD_HASH_MISMATCH" in result.output
    assert "entries verified before the break: 2" in result.output
    assert "database not cross-checked" in result.output


@pytest.mark.usefixtures("committed_log")
def test_verify_reports_a_row_the_log_does_not_know(engine: Engine) -> None:
    commit_events(engine, 1)
    sneaky_id = uuid.uuid4()
    with Session(engine) as session, session.begin():  # inserted behind the CLI's back
        session.add(
            Principal(id=sneaky_id, name="Mallory", public_key=generate_keypair().public_key)
        )
    try:
        result = run("audit", "verify")
    finally:
        with Session(engine) as session, session.begin():
            session.execute(delete(Principal).where(Principal.id == sneaky_id))
    assert result.exit_code == 1
    assert "DATABASE DOES NOT MATCH THE LOG (1 findings):" in result.output
    assert f"NOT_LOGGED principal:{sneaky_id}: no registration event" in result.output


def test_verify_reports_an_unreachable_database(monkeypatch: pytest.MonkeyPatch) -> None:
    nowhere = create_engine(
        "postgresql+psycopg://nobody@127.0.0.1:1/none", connect_args={"connect_timeout": 2}
    )
    monkeypatch.setattr(cli, "get_engine", lambda: nowhere)
    result = run("audit", "verify")
    assert result.exit_code == 1
    assert "cannot reach the database" in result.output


# --- audit show ----------------------------------------------------------------------


@pytest.fixture
def world(engine: Engine, monkeypatch: pytest.MonkeyPatch) -> Iterator[World]:
    """A logged world the CLI can read, rolled back afterwards."""
    with engine.connect() as connection:
        transaction = connection.begin()
        factory = sessionmaker(
            bind=connection, expire_on_commit=False, join_transaction_mode="create_savepoint"
        )
        monkeypatch.setattr(cli, "get_session_factory", lambda: factory)
        with factory() as session:
            yield build_world(session)
        transaction.rollback()


def test_show_prints_every_entry(world: World) -> None:
    result = run("audit", "show")
    assert result.exit_code == 0, result.output
    lines = result.output.splitlines()
    assert len(lines) == 7
    assert lines[0].split()[0] == "1"
    assert "principal.registered" in lines[0]
    assert "more:" not in result.output


def test_show_one_agent_in_pages(world: World) -> None:
    first = run("audit", "show", f"--agent={world.agent.id}", "--limit=2")
    assert first.exit_code == 0, first.output
    assert [line.split()[2] for line in first.output.splitlines()[:2]] == [
        "agent.registered",
        "delegation.issued",
    ]
    assert first.output.splitlines()[-1] == "more: --from-seq 4"
    rest = run("audit", "show", f"--agent={world.agent.id}", "--from-seq=4")
    assert [line.split()[2] for line in rest.output.splitlines()] == [
        "action.decided",
        "action.executed",
        "action.decided",
        "action.outcome_unknown",
    ]


def test_show_with_nothing_to_show(world: World) -> None:
    result = run("audit", "show", "--from-seq=100")
    assert result.exit_code == 0
    assert result.output.strip() == "no entries"


@pytest.mark.parametrize("args", [["--limit=0"], ["--limit=1001"], ["--from-seq=0"], ["--agent=x"]])
def test_show_rejects_bad_options(args: list[str]) -> None:
    assert run("audit", "show", *args).exit_code == 2  # usage error, before any database work
