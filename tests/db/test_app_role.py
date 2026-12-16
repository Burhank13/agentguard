"""The restricted app login: what it can do, what it cannot, and permanent revocation."""

import datetime as dt
import secrets
from collections.abc import Iterator

import pytest
from sqlalchemy import Engine, create_engine, text
from sqlalchemy.engine import make_url
from sqlalchemy.exc import DBAPIError, IntegrityError, ProgrammingError
from sqlalchemy.orm import Session
from typer.testing import CliRunner

from agentguard import cli
from agentguard.config import get_settings
from agentguard.core.crypto import generate_keypair
from agentguard.db.models import Agent, Delegation, Principal
from agentguard.db.roles import RoleError, ensure_app_login
from agentguard.delegation.schema import DelegationPayload
from agentguard.delegation.service import issue, revoke, sign_delegation
from tests.conftest import TEST_DATABASE_URL

pytestmark = pytest.mark.db

INSUFFICIENT_PRIVILEGE = "42501"
CHECK_VIOLATION = "23514"


def sqlstate(error: DBAPIError) -> str | None:
    return getattr(error.orig, "sqlstate", None)


def make_delegation(session: Session) -> Delegation:
    """Register a principal and agent and issue them a delegation, all through `session`."""
    keys = generate_keypair()
    principal = Principal(name="Asha", public_key=keys.public_key)
    session.add(principal)
    session.flush()
    agent = Agent(
        principal_id=principal.id, name="booker", public_key=generate_keypair().public_key
    )
    session.add(agent)
    session.flush()
    start = dt.datetime.now(dt.UTC).replace(microsecond=0)
    payload = DelegationPayload(
        principal_id=principal.id,
        agent_id=agent.id,
        agent_public_key=agent.public_key,
        spend_cap_minor=10_000,
        currency="USD",
        period="week",
        merchant_allowlist=["trains.example"],
        purpose="travel",
        approval_threshold_minor=5_000,
        not_before=start,
        expires_at=start + dt.timedelta(days=30),
    )
    return issue(session, payload, sign_delegation(payload, keys.private_key))


# --- what the app login can do -------------------------------------------------------


def test_app_login_can_register_issue_and_revoke(app_session: Session) -> None:
    delegation = make_delegation(app_session)
    revoked = revoke(app_session, delegation.id, actor="cli")  # SELECT ... FOR UPDATE, then UPDATE
    assert revoked.revoked_at is not None


def test_app_login_is_not_the_owner(app_session: Session) -> None:
    user = app_session.execute(text("SELECT current_user")).scalar_one()
    assert user != make_url(TEST_DATABASE_URL).username


# --- what it cannot do ---------------------------------------------------------------


@pytest.mark.parametrize(
    "statement",
    [
        "DELETE FROM principals",
        "DELETE FROM agents",
        "DELETE FROM delegations",
        "TRUNCATE delegations",
        "UPDATE principals SET public_key = 'swapped'",
        "UPDATE agents SET public_key = 'swapped'",
        "UPDATE agents SET name = 'renamed'",  # only status and frozen_at may change
        "UPDATE delegations SET payload_json = '{}'",
        "UPDATE delegations SET spend_cap_minor = 1",
        "SELECT * FROM alembic_version",
        "CREATE TABLE sneaky (id int)",
        "DROP TABLE delegations",
        "ALTER TABLE delegations DISABLE TRIGGER delegations_keep_revocation",
    ],
)
def test_app_login_is_refused(app_session: Session, statement: str) -> None:
    with pytest.raises(ProgrammingError) as caught:
        app_session.execute(text(statement))
    assert sqlstate(caught.value) == INSUFFICIENT_PRIVILEGE


# --- revocation is permanent, for every role -----------------------------------------


@pytest.mark.parametrize("new_value", ["NULL", "now() + interval '1 day'"])
@pytest.mark.parametrize("session_fixture", ["app_session", "db_session"])
def test_revocation_cannot_be_undone_or_changed(
    request: pytest.FixtureRequest, session_fixture: str, new_value: str
) -> None:
    session: Session = request.getfixturevalue(session_fixture)
    delegation = make_delegation(session)
    revoke(session, delegation.id, actor="cli")
    with pytest.raises(IntegrityError) as caught:
        session.execute(
            text(f"UPDATE delegations SET revoked_at = {new_value} WHERE id = :id"),  # noqa: S608
            {"id": delegation.id},
        )
    assert sqlstate(caught.value) == CHECK_VIOLATION
    assert "revocation is permanent" in str(caught.value)


def test_trigger_allows_other_owner_updates(db_session: Session) -> None:
    """Only revoked_at is frozen; the trigger does not block unrelated owner changes."""
    delegation = make_delegation(db_session)
    db_session.execute(
        text("UPDATE delegations SET purpose = 'food' WHERE id = :id"), {"id": delegation.id}
    )


# --- creating the login ----------------------------------------------------------------


def test_ensure_app_login_refuses_the_owner(engine: Engine) -> None:
    owner = make_url(TEST_DATABASE_URL).username
    assert owner is not None
    with engine.connect() as connection, pytest.raises(RoleError):
        ensure_app_login(connection, owner, "anything")


def test_ensure_app_login_refuses_an_empty_password(engine: Engine) -> None:
    with engine.connect() as connection, pytest.raises(RoleError):
        ensure_app_login(connection, "agentguard_app_test", "")


CLI_USER = "agentguard_app_cli_test"


@pytest.fixture
def app_url_env(monkeypatch: pytest.MonkeyPatch) -> Iterator[str]:
    """Point APP_DATABASE_URL at a throwaway login and reload settings around the test."""
    url = make_url(TEST_DATABASE_URL).set(username=CLI_USER, password=secrets.token_urlsafe(24))
    rendered = url.render_as_string(hide_password=False)
    monkeypatch.setenv("APP_DATABASE_URL", rendered)
    get_settings.cache_clear()
    yield rendered
    get_settings.cache_clear()


def test_cli_creates_a_working_app_login(app_url_env: str) -> None:
    result = CliRunner().invoke(cli.app, ["db", "create-app-user"])
    assert result.exit_code == 0, result.output
    assert CLI_USER in result.output

    login = create_engine(app_url_env)
    try:
        with login.connect() as connection:
            connection.execute(text("SELECT count(*) FROM delegations"))
            with pytest.raises(ProgrammingError):
                connection.execute(text("DELETE FROM delegations"))
    finally:
        login.dispose()


def test_cli_refuses_to_use_the_owner_as_app_login(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("APP_DATABASE_URL", TEST_DATABASE_URL)
    get_settings.cache_clear()
    try:
        result = CliRunner().invoke(cli.app, ["db", "create-app-user"])
    finally:
        get_settings.cache_clear()
    assert result.exit_code == 1
    assert "owner or a superuser" in result.output


def test_cli_needs_app_database_url(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("APP_DATABASE_URL", "")
    get_settings.cache_clear()
    try:
        result = CliRunner().invoke(cli.app, ["db", "create-app-user"])
    finally:
        get_settings.cache_clear()
    assert result.exit_code == 1
    assert "APP_DATABASE_URL" in result.output
