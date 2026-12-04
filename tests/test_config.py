import pytest

from agentguard.config import Settings


def test_database_url_read_from_env(monkeypatch: pytest.MonkeyPatch) -> None:
    url = "postgresql+psycopg://u:p@db.example:5432/x"
    monkeypatch.setenv("DATABASE_URL", url)
    assert Settings().database_url == url
