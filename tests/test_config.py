import datetime as dt
from collections.abc import Iterator
from pathlib import Path

import pytest
from pydantic import ValidationError

from agentguard.anchoring.base import AnchorError
from agentguard.anchoring.factory import get_anchor
from agentguard.anchoring.local_file import LocalFileAnchor
from agentguard.anchoring.timestamp import TimestampAnchor
from agentguard.config import Settings, get_settings
from agentguard.payments.default import get_payment_adapter
from agentguard.payments.mock import MockPaymentAdapter
from agentguard.payments.stripe_test import StripeTestAdapter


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


# --- payments ----------------------------------------------------------------------------


@pytest.fixture
def fresh_adapter() -> Iterator[None]:
    """`get_settings` and `get_payment_adapter` are cached per process: start and end clean."""
    get_settings.cache_clear()
    get_payment_adapter.cache_clear()
    yield
    get_settings.cache_clear()
    get_payment_adapter.cache_clear()


def test_payments_default_to_the_mock(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("PAYMENT_ADAPTER", raising=False)
    monkeypatch.delenv("STRIPE_SECRET_KEY", raising=False)
    settings = Settings(_env_file=None)
    assert (settings.payment_adapter, settings.stripe_secret_key) == ("mock", None)


@pytest.mark.parametrize("key", ["sk_test_abc", "rk_test_abc"])
def test_stripe_test_with_a_test_key(monkeypatch: pytest.MonkeyPatch, key: str) -> None:
    monkeypatch.setenv("PAYMENT_ADAPTER", "stripe_test")
    monkeypatch.setenv("STRIPE_SECRET_KEY", key)
    settings = Settings(_env_file=None)
    assert settings.stripe_secret_key is not None
    assert settings.stripe_secret_key.get_secret_value() == key
    assert key not in repr(settings)  # SecretStr: never printed


@pytest.mark.parametrize("key", [None, "", "sk_live_abc123", "pk_test_abc", "rk_live_abc123"])
def test_stripe_test_refuses_anything_but_a_test_key(
    monkeypatch: pytest.MonkeyPatch, key: str | None
) -> None:
    monkeypatch.setenv("PAYMENT_ADAPTER", "stripe_test")
    if key is None:
        monkeypatch.delenv("STRIPE_SECRET_KEY", raising=False)
    else:
        monkeypatch.setenv("STRIPE_SECRET_KEY", key)
    with pytest.raises(ValidationError, match="test-mode key") as caught:
        Settings(_env_file=None)
    if key:
        assert key not in str(caught.value)


def test_a_live_key_is_ignored_while_payments_use_the_mock(monkeypatch: pytest.MonkeyPatch) -> None:
    """Only checked when Stripe is selected; the mock never reads it."""
    monkeypatch.setenv("PAYMENT_ADAPTER", "mock")
    monkeypatch.setenv("STRIPE_SECRET_KEY", "sk_live_abc123")
    assert Settings(_env_file=None).payment_adapter == "mock"


@pytest.mark.parametrize("value", ["stripe", "stripe_live", "MOCK", ""])
def test_unknown_payment_adapter_is_refused(monkeypatch: pytest.MonkeyPatch, value: str) -> None:
    monkeypatch.setenv("PAYMENT_ADAPTER", value)
    with pytest.raises(ValidationError):
        Settings(_env_file=None)


@pytest.mark.usefixtures("fresh_adapter")
def test_factory_builds_the_mock_by_default(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("PAYMENT_ADAPTER", "mock")
    adapter = get_payment_adapter()
    assert isinstance(adapter, MockPaymentAdapter)
    assert get_payment_adapter() is adapter  # one per process


@pytest.mark.usefixtures("fresh_adapter")
def test_factory_builds_stripe_in_test_mode(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("PAYMENT_ADAPTER", "stripe_test")
    monkeypatch.setenv("STRIPE_SECRET_KEY", "sk_test_abc")
    assert isinstance(get_payment_adapter(), StripeTestAdapter)  # no call to Stripe yet


def test_validation_errors_never_repeat_secrets(monkeypatch: pytest.MonkeyPatch) -> None:
    """Any bad setting: the error names the problem, never the values (which hold secrets)."""
    monkeypatch.setenv("APPROVAL_TTL_SECONDS", "-5")  # the error
    monkeypatch.setenv("OPERATOR_TOKEN", "operator-secret-123")
    monkeypatch.setenv("DATABASE_URL", "postgresql+psycopg://u:db-password-456@h/x")
    with pytest.raises(ValidationError) as caught:
        Settings(_env_file=None)
    assert "operator-secret-123" not in str(caught.value)
    assert "db-password-456" not in str(caught.value)
