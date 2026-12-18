import datetime as dt
from pathlib import Path

import pytest
from pydantic import ValidationError

from agentguard.anchoring.base import AnchorError
from agentguard.anchoring.factory import get_anchor
from agentguard.anchoring.local_file import LocalFileAnchor
from agentguard.anchoring.timestamp import TimestampAnchor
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


def test_anchor_settings_defaults(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("ANCHOR_TYPE", raising=False)
    monkeypatch.delenv("ANCHOR_FILE", raising=False)
    settings = Settings(_env_file=None)
    assert settings.anchor_type == "local"
    assert settings.anchor_file == Path("anchors.jsonl")  # gitignored


def test_anchor_settings_read_from_env(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("ANCHOR_TYPE", "local")
    monkeypatch.setenv("ANCHOR_FILE", str(tmp_path / "w.jsonl"))
    anchor = get_anchor(Settings(_env_file=None))
    assert isinstance(anchor, LocalFileAnchor)
    assert anchor.path == tmp_path / "w.jsonl"


def test_anchoring_can_be_switched_off(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ANCHOR_TYPE", "none")
    assert get_anchor(Settings(_env_file=None)) is None


@pytest.mark.parametrize("value", ["", "local_file", "RFC3161", "LOCAL"])
def test_unknown_anchor_type_is_refused(monkeypatch: pytest.MonkeyPatch, value: str) -> None:
    monkeypatch.setenv("ANCHOR_TYPE", value)
    with pytest.raises(ValidationError):
        Settings(_env_file=None)


FREETSA_CA = Path(__file__).parent / "anchoring" / "data" / "freetsa_cacert.pem"


def test_rfc3161_anchor_from_env(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("ANCHOR_TYPE", "rfc3161")
    monkeypatch.setenv("ANCHOR_TSA_URL", "https://freetsa.org/tsr")
    monkeypatch.setenv("ANCHOR_TSA_CERTS", str(FREETSA_CA))
    monkeypatch.setenv("ANCHOR_TOKEN_FILE", str(tmp_path / "tokens.jsonl"))
    anchor = get_anchor(Settings(_env_file=None))
    assert isinstance(anchor, TimestampAnchor)
    assert anchor.tsa_url == "https://freetsa.org/tsr"
    assert anchor.token_file == tmp_path / "tokens.jsonl"


def test_token_file_default(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("ANCHOR_TOKEN_FILE", raising=False)
    assert Settings(_env_file=None).anchor_token_file == Path("anchor_tokens.jsonl")  # gitignored


@pytest.mark.parametrize("missing", ["ANCHOR_TSA_URL", "ANCHOR_TSA_CERTS"])
def test_rfc3161_needs_a_tsa_and_its_ca(monkeypatch: pytest.MonkeyPatch, missing: str) -> None:
    monkeypatch.setenv("ANCHOR_TYPE", "rfc3161")
    monkeypatch.setenv("ANCHOR_TSA_URL", "https://freetsa.org/tsr")
    monkeypatch.setenv("ANCHOR_TSA_CERTS", str(FREETSA_CA))
    monkeypatch.delenv(missing)
    with pytest.raises(ValidationError, match="needs ANCHOR_TSA_URL and ANCHOR_TSA_CERTS"):
        Settings(_env_file=None)


def test_unreadable_tsa_certificates(tmp_path: Path) -> None:
    settings = Settings(
        _env_file=None,
        anchor_type="rfc3161",
        anchor_tsa_url="https://freetsa.org/tsr",
        anchor_tsa_certs=tmp_path / "missing.pem",
    )
    with pytest.raises(AnchorError, match="cannot read TSA certificates"):
        get_anchor(settings)


def test_anchor_schedule(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("ANCHOR_EVERY_SECONDS", raising=False)
    assert Settings(_env_file=None).anchor_every_seconds is None  # run once
    monkeypatch.setenv("ANCHOR_EVERY_SECONDS", "300")
    assert Settings(_env_file=None).anchor_every_seconds == 300
    monkeypatch.setenv("ANCHOR_EVERY_SECONDS", "0")
    with pytest.raises(ValidationError):
        Settings(_env_file=None)
