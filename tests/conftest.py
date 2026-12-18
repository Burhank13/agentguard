"""Shared test fixtures.

Database tests use a separate `<name>_test` database that is dropped and recreated at the
start of every test run, so they never touch development data. Each test runs inside a
transaction that is rolled back afterwards, so tests cannot affect each other.

`db_session` connects as the owner; `app_session` connects as the restricted app login,
so tests of the gateway and CLI run with exactly the privileges they get in production.
"""

import json
import os
import secrets
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
from alembic import command
from alembic.config import Config
from sqlalchemy import Engine, create_engine, select, text
from sqlalchemy.engine import make_url
from sqlalchemy.exc import OperationalError
from sqlalchemy.orm import Session

from agentguard.audit.writer import append
from agentguard.config import get_settings
from agentguard.db.models import AuditLogEntry
from agentguard.db.roles import ensure_app_login

ROOT = Path(__file__).resolve().parent.parent
TEST_APP_USER = "agentguard_app_test"


def _test_database_url() -> str:
    url = make_url(get_settings().database_url)
    return url.set(database=f"{url.database}_test").render_as_string(hide_password=False)


# Point everything (app, Alembic, session helpers) at the test database before any test runs.
TEST_DATABASE_URL = _test_database_url()
os.environ["DATABASE_URL"] = TEST_DATABASE_URL
os.environ["APP_DATABASE_URL"] = ""  # ignore any dev app login in .env
get_settings.cache_clear()


def pytest_addoption(parser: pytest.Parser) -> None:
    parser.addoption(
        "--run-network",
        action="store_true",
        help="also run tests marked `network`, which call public services (e.g. a TSA)",
    )


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    if config.getoption("--run-network"):
        return
    skip = pytest.mark.skip(reason="calls a public service; run with --run-network")
    for item in items:
        if "network" in item.keywords:
            item.add_marker(skip)


def alembic_config() -> Config:
    config = Config(str(ROOT / "alembic.ini"))
    config.attributes["configure_logger"] = False
    return config


def _recreate_test_database() -> None:
    test_url = make_url(TEST_DATABASE_URL)
    admin = create_engine(
        test_url.set(database="postgres"),
        isolation_level="AUTOCOMMIT",  # CREATE/DROP DATABASE cannot run inside a transaction
        connect_args={"connect_timeout": 5},
    )
    try:
        with admin.connect() as conn:
            name = conn.dialect.identifier_preparer.quote(str(test_url.database))
            conn.execute(text(f"DROP DATABASE IF EXISTS {name} WITH (FORCE)"))
            conn.execute(text(f"CREATE DATABASE {name}"))
    except OperationalError as exc:
        pytest.fail(
            "Cannot reach PostgreSQL at DATABASE_URL. Run `docker compose up -d` first.\n"
            f"{exc.orig}"
        )
    finally:
        admin.dispose()


@pytest.fixture(scope="session")
def engine() -> Iterator[Engine]:
    """Engine for a freshly created test database, migrated to the latest revision."""
    _recreate_test_database()
    command.upgrade(alembic_config(), "head")
    eng = create_engine(TEST_DATABASE_URL)
    yield eng
    eng.dispose()


@pytest.fixture(scope="session")
def app_engine(engine: Engine) -> Iterator[Engine]:
    """Engine that connects as the restricted app login, like the gateway and CLI do."""
    password = secrets.token_urlsafe(24)  # new each run; never stored
    with engine.begin() as connection:
        ensure_app_login(connection, TEST_APP_USER, password)
    url = make_url(TEST_DATABASE_URL).set(username=TEST_APP_USER, password=password)
    eng = create_engine(url)
    yield eng
    eng.dispose()


def _rolled_back_session(engine: Engine) -> Iterator[Session]:
    with engine.connect() as connection:
        transaction = connection.begin()
        session = Session(bind=connection, join_transaction_mode="create_savepoint")
        try:
            yield session
        finally:
            session.close()
            transaction.rollback()


@pytest.fixture
def db_session(engine: Engine) -> Iterator[Session]:
    """An owner session whose changes are rolled back when the test ends."""
    yield from _rolled_back_session(engine)


@pytest.fixture
def app_session(app_engine: Engine) -> Iterator[Session]:
    """An app-login session whose changes are rolled back when the test ends."""
    yield from _rolled_back_session(app_engine)


def wipe_audit_log(engine: Engine) -> None:
    """Remove committed audit entries after a test that had to commit them.

    The log is append-only even for the owner, so this switches the refusal trigger off
    for one transaction. ALTER TABLE is transactional: if anything fails, it stays on.
    Only tests do this; it is the insider power that the hash chain and anchoring expose.
    """
    with engine.begin() as connection:
        # Anchors point at audit entries, so they go first (also append-only).
        connection.execute(text("ALTER TABLE anchors DISABLE TRIGGER anchors_refuse_change"))
        connection.execute(text("DELETE FROM anchors"))
        connection.execute(text("ALTER TABLE anchors ENABLE TRIGGER anchors_refuse_change"))
        connection.execute(text("ALTER TABLE audit_log DISABLE TRIGGER audit_log_refuse_change"))
        connection.execute(text("DELETE FROM audit_log"))
        connection.execute(text("ALTER TABLE audit_log ENABLE TRIGGER audit_log_refuse_change"))


def audit_events(session: Session, prefix: str = "") -> list[tuple[str, str, dict[str, Any]]]:
    """(event_type, actor, payload) for each audit entry, oldest first, read from the database."""
    rows = session.scalars(
        select(AuditLogEntry)
        .where(AuditLogEntry.event_type.startswith(prefix))
        .order_by(AuditLogEntry.seq)
    )
    return [(row.event_type, row.actor, json.loads(row.payload_json)) for row in rows]


@pytest.fixture
def committed_log(engine: Engine) -> Iterator[None]:
    """For tests that must commit audit entries: starts empty, wiped afterwards."""
    with Session(engine) as session:
        assert audit_events(session) == [], "another test left committed audit entries behind"
    yield
    wipe_audit_log(engine)


def commit_events(engine: Engine, count: int) -> None:
    """Commit `count` plain test events (ones the verifier's cross-check ignores)."""
    with Session(engine) as session, session.begin():
        for i in range(count):
            append(session, "test.event", "cli", {"i": i})


def tamper_committed(engine: Engine, seq: int) -> None:
    """As the owner, rewrite one committed entry's payload past the append-only trigger."""
    with engine.begin() as conn:
        conn.execute(text("ALTER TABLE audit_log DISABLE TRIGGER audit_log_refuse_change"))
        conn.execute(
            text("UPDATE audit_log SET payload_json = :payload WHERE seq = :seq"),
            {"payload": '{"i":99}', "seq": seq},
        )
        conn.execute(text("ALTER TABLE audit_log ENABLE TRIGGER audit_log_refuse_change"))
