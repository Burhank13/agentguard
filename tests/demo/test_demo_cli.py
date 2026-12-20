"""`agentguard demo run`: choosing the model, exit codes and errors. No database needed:
the scenario itself is replaced, so only the command's own logic runs."""

import subprocess
import sys
from pathlib import Path

import anthropic
import pytest
from pydantic import SecretStr
from typer.testing import CliRunner

from agentguard import cli
from agentguard.agent.loop import AnthropicModel, ScriptedModel
from agentguard.anchoring.base import AnchorError
from agentguard.anchoring.local_file import LocalFileAnchor
from agentguard.config import Settings
from agentguard.demo import SCENARIO_NAMES, scenarios
from agentguard.demo.scenarios import DemoSetup

runner = CliRunner()


def use_scenario(monkeypatch: pytest.MonkeyPatch, result: bool | Exception) -> list[DemoSetup]:
    """Replace the happy scenario with one that returns `result` (or raises it)."""
    calls: list[DemoSetup] = []

    def fake(setup: DemoSetup) -> bool:
        calls.append(setup)
        if isinstance(result, Exception):
            raise result
        return result

    monkeypatch.setitem(scenarios.SCENARIOS, "happy", fake)
    return calls


def test_unknown_scenario() -> None:
    result = runner.invoke(cli.app, ["demo", "run", "nope"])
    assert result.exit_code == 1
    assert "unknown scenario 'nope'" in result.output


def test_passing_scenario_exits_0(monkeypatch: pytest.MonkeyPatch) -> None:
    calls = use_scenario(monkeypatch, True)
    result = runner.invoke(cli.app, ["demo", "run", "happy", "--scripted", "--max-turns", "4"])
    assert result.exit_code == 0
    assert "Scenario passed" in result.output
    assert calls[0].max_turns == 4


def test_failing_scenario_exits_2(monkeypatch: pytest.MonkeyPatch) -> None:
    use_scenario(monkeypatch, False)
    result = runner.invoke(cli.app, ["demo", "run", "happy", "--scripted"])
    assert result.exit_code == 2
    assert "did NOT go as expected" in result.output


def test_claude_error_is_reported_plainly(monkeypatch: pytest.MonkeyPatch) -> None:
    use_scenario(monkeypatch, anthropic.AnthropicError("no credentials"))
    result = runner.invoke(cli.app, ["demo", "run", "happy"])
    assert result.exit_code == 1
    assert "could not use Claude: no credentials" in result.output
    assert "--scripted" in result.output


def test_scripted_uses_the_script() -> None:
    make_model = cli._demo_model(Settings(_env_file=None), scripted=True)
    model = make_model(["hello"])
    assert isinstance(model, ScriptedModel)


def test_unscripted_uses_claude_with_the_configured_model() -> None:
    settings = Settings(
        _env_file=None, agent_model="claude-opus-5-5", anthropic_api_key=SecretStr("sk-test")
    )
    model = cli._demo_model(settings, scripted=False)(["ignored"])
    assert isinstance(model, AnthropicModel)
    assert model._model == "claude-opus-5-5"


def test_the_configured_witness_is_handed_to_the_scenario(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    settings = Settings(_env_file=None, anchor_type="local", anchor_file=tmp_path / "a.jsonl")
    monkeypatch.setattr(cli, "get_settings", lambda: settings)
    calls = use_scenario(monkeypatch, True)
    assert runner.invoke(cli.app, ["demo", "run", "happy", "--scripted"]).exit_code == 0
    anchor = calls[0].anchor
    assert isinstance(anchor, LocalFileAnchor)
    assert anchor.path == tmp_path / "a.jsonl"


def test_anchoring_error_is_reported_plainly(monkeypatch: pytest.MonkeyPatch) -> None:
    use_scenario(monkeypatch, AnchorError("the TSA at https://tsa.example did not answer"))
    result = runner.invoke(cli.app, ["demo", "run", "happy", "--scripted"])
    assert result.exit_code == 1
    assert "anchoring failed: the TSA at https://tsa.example did not answer" in result.output


@pytest.mark.parametrize(
    ("adapter", "key", "shown"),
    [
        ("mock", None, "Payments: mock (PAYMENT_ADAPTER=mock)"),
        ("stripe_test", "sk_test_abc", "Payments: Stripe test mode (PAYMENT_ADAPTER=stripe_test)"),
    ],
)
def test_the_payment_provider_is_shown(
    monkeypatch: pytest.MonkeyPatch, adapter: str, key: str | None, shown: str
) -> None:
    settings = Settings(
        _env_file=None,
        payment_adapter=adapter,
        stripe_secret_key=SecretStr(key) if key else None,
    )
    monkeypatch.setattr(cli, "get_settings", lambda: settings)
    use_scenario(monkeypatch, True)
    result = runner.invoke(cli.app, ["demo", "run", "happy", "--scripted"])
    assert shown in result.output
    if key:
        assert key not in result.output


def test_the_listed_scenario_names_are_the_scenarios() -> None:
    """The CLI lists SCENARIO_NAMES without importing the scenarios; keep them in step."""
    assert tuple(scenarios.SCENARIOS) == SCENARIO_NAMES


def test_the_cli_does_not_load_the_anthropic_sdk() -> None:
    """Loading it took ~5 s on every command (found in the fresh-clone dry run). Only the
    demo commands need it, and they import it themselves."""
    code = "import sys, agentguard.cli; print('anthropic' in sys.modules)"
    out = subprocess.run(  # noqa: S603 (fixed code, this test's own Python)
        [sys.executable, "-c", code], capture_output=True, text=True, check=True
    ).stdout
    assert out.strip() == "False"
