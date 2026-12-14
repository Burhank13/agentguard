import pytest
from alembic import command
from alembic.script import ScriptDirectory
from sqlalchemy import Engine, inspect, text

from tests.conftest import alembic_config

pytestmark = pytest.mark.db

TABLES = {
    "principals",
    "agents",
    "delegations",
    "nonces",
    "action_requests",
    "audit_log",
    "approvals",
    "alerts",
}


def test_postgres_is_version_16(engine: Engine) -> None:
    with engine.connect() as conn:
        version = conn.execute(text("SHOW server_version")).scalar_one()
    assert str(version).startswith("16.")


def test_test_database_is_separate_from_development(engine: Engine) -> None:
    assert str(engine.url.database).endswith("_test")


def test_database_is_at_alembic_head(engine: Engine) -> None:
    head = ScriptDirectory.from_config(alembic_config()).get_current_head()
    with engine.connect() as conn:
        current = conn.execute(text("SELECT version_num FROM alembic_version")).scalar_one()
    assert current == head


def test_migrations_downgrade_and_upgrade_cleanly(engine: Engine) -> None:
    config = alembic_config()
    command.downgrade(config, "base")
    assert TABLES.isdisjoint(inspect(engine).get_table_names())
    command.upgrade(config, "head")
    assert set(inspect(engine).get_table_names()) >= TABLES
