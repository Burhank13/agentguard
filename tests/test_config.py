import datetime as dt

import pytest
from pydantic import ValidationError

from agentguard.config import Settings


def test_database_url_read_from_env(monkeypatch: pytest.MonkeyPatch) -> None:
    url = "postgresql+psycopg://u:p@db.example:5432/x"
    monkeypatch.setenv("DATABASE_URL", url)
    assert Settings().database_url == url


def test_approval_ttl_defaults_to_15_minutes(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("APPROVAL_TTL_SECONDS", raising=False)
    assert Settings(_env_file=None).approval_ttl == dt.timedelta(minutes=15)


def test_approval_ttl_read_from_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("APPROVAL_TTL_SECONDS", "60")
    assert Settings().approval_ttl == dt.timedelta(minutes=1)


@pytest.mark.parametrize("seconds", ["0", "-5", "604801"])
def test_approval_ttl_must_be_sensible(monkeypatch: pytest.MonkeyPatch, seconds: str) -> None:
    monkeypatch.setenv("APPROVAL_TTL_SECONDS", seconds)
    with pytest.raises(ValidationError):
        Settings()


def test_agent_settings_defaults(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("AGENT_MODEL", raising=False)
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    settings = Settings(_env_file=None)
    assert settings.agent_model == "claude-sonnet-5-5"
    assert settings.anthropic_api_key is None


def test_agent_settings_read_from_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("AGENT_MODEL", "claude-opus-5-5")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-test")
    settings = Settings(_env_file=None)
    assert settings.agent_model == "claude-opus-5-5"
    assert settings.anthropic_api_key is not None
    assert settings.anthropic_api_key.get_secret_value() == "sk-test"
    assert "sk-test" not in repr(settings)  # never printed by accident
