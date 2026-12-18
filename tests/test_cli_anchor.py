"""`agentguard anchor run`, `audit prove` and the anchor part of `audit verify`.

End to end against committed entries, as shipped: the CLI's own sessions, a witness file
in a temporary folder. The rewrite attack runs as the owner, like an insider would.
"""

import json
from pathlib import Path

import pytest
from sqlalchemy import Engine
from sqlalchemy.orm import Session
from typer.testing import CliRunner, Result

from agentguard import cli
from agentguard.config import Settings
from tests.anchoring.test_check import rewrite_in_place
from tests.conftest import commit_events, tamper_committed

pytestmark = [pytest.mark.db, pytest.mark.usefixtures("committed_log")]

runner = CliRunner()


@pytest.fixture(autouse=True)
def witness_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    path = tmp_path / "anchors.jsonl"
    monkeypatch.setattr(
        cli, "get_settings", lambda: Settings(anchor_type="local", anchor_file=path)
    )
    return path


def run(*args: str) -> Result:
    return runner.invoke(cli.app, list(args))


def rewrite_everything(engine: Engine) -> None:
    """Change entry 3 and recompute every hash after it, committed."""
    with Session(engine) as session, session.begin():
        rewrite_in_place(session, {3: {"i": 999}})


# --- anchor run ------------------------------------------------------------------------


def test_run_with_nothing_to_anchor() -> None:
    result = run("anchor", "run")
    assert result.exit_code == 0, result.output
    assert "nothing new to anchor" in result.output


def test_run_anchors_new_entries_once(engine: Engine, witness_file: Path) -> None:
    commit_events(engine, 5)
    result = run("anchor", "run")
    assert result.exit_code == 0, result.output
    assert "anchored:  seq 1..5" in result.output
    [line] = witness_file.read_bytes().splitlines()
    assert json.loads(line)["to_seq"] == 5
    # The only new entry is the anchor's own event: nothing to do.
    assert "nothing new to anchor" in run("anchor", "run").output


def test_run_refuses_a_broken_chain(engine: Engine, witness_file: Path) -> None:
    commit_events(engine, 5)
    tamper_committed(engine, 3)
    result = run("anchor", "run")
    assert result.exit_code == 1
    assert "refusing to anchor: audit chain broken at seq 3" in result.output
    assert not witness_file.exists()


def test_run_needs_a_witness(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(cli, "get_settings", lambda: Settings(anchor_type="none"))
    for args in (["anchor", "run"], ["audit", "prove", "1"]):
        result = run(*args)
        assert result.exit_code == 1
        assert "no witness configured" in result.output


# --- audit verify ----------------------------------------------------------------------


def test_verify_reports_the_anchors(engine: Engine) -> None:
    commit_events(engine, 5)
    run("anchor", "run")
    commit_events(engine, 2)
    result = run("audit", "verify")
    assert result.exit_code == 0, result.output
    assert (
        "anchors (local_file, from the witness's own list): 1 match the witness, "
        "covering up to seq 5"
    ) in result.output
    assert "not anchored yet: seq 6..8" in result.output


def test_verify_catches_a_full_rewrite(engine: Engine) -> None:
    """The headline: the chain and the database checks pass; only the witness disagrees."""
    commit_events(engine, 5)
    run("anchor", "run")
    rewrite_everything(engine)
    result = run("audit", "verify")
    assert result.exit_code == 1
    assert "audit log intact: 6 entries" in result.output
    assert "database matches the log" in result.output
    assert "LOG DOES NOT MATCH THE WITNESS (1 findings):" in result.output
    assert "ROOT_MISMATCH seq 1..5" in result.output


def test_verify_without_a_witness_says_so(engine: Engine, monkeypatch: pytest.MonkeyPatch) -> None:
    commit_events(engine, 2)
    monkeypatch.setattr(cli, "get_settings", lambda: Settings(anchor_type="none"))
    result = run("audit", "verify")
    assert result.exit_code == 0, result.output
    assert "anchors not checked: ANCHOR_TYPE=none" in result.output


# --- audit prove -----------------------------------------------------------------------


def test_prove_an_anchored_entry(engine: Engine, witness_file: Path) -> None:
    commit_events(engine, 5)
    run("anchor", "run")
    result = run("audit", "prove", "3")
    assert result.exit_code == 0, result.output
    record = json.loads(witness_file.read_bytes().splitlines()[0])
    assert f"root:        {record['root']}" in result.output
    assert "anchored in: seq 1..5 (leaf 2 of 5)" in result.output
    assert "proof verifies: seq 3 is in the root the witness holds" in result.output


def test_prove_an_entry_not_anchored_yet(engine: Engine) -> None:
    commit_events(engine, 5)
    run("anchor", "run")
    result = run("audit", "prove", "6")  # the anchor's own event
    assert result.exit_code == 1
    assert "seq 6 is not anchored yet" in result.output


def test_prove_fails_after_a_full_rewrite(engine: Engine) -> None:
    commit_events(engine, 5)
    run("anchor", "run")
    rewrite_everything(engine)
    result = run("audit", "prove", "3")
    assert result.exit_code == 1
    assert "PROOF DOES NOT VERIFY" in result.output


def test_prove_rejects_a_bad_seq() -> None:
    assert run("audit", "prove", "0").exit_code == 2


# --- RFC 3161 settings -------------------------------------------------------------------


def test_an_unusable_witness_is_reported(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    broken = Settings(
        anchor_type="rfc3161",
        anchor_tsa_url="https://freetsa.org/tsr",
        anchor_tsa_certs=tmp_path / "missing.pem",
    )
    monkeypatch.setattr(cli, "get_settings", lambda: broken)
    for args in (["audit", "verify"], ["anchor", "run"], ["audit", "prove", "1"]):
        result = run(*args)
        assert result.exit_code == 1
        assert "the configured witness cannot be used: cannot read TSA certificates" in (
            result.output
        )


def test_long_refs_are_shortened_for_printing() -> None:
    assert cli._ref_label("ab" * 32) == "ab" * 32  # a local_file ref prints as it is
    token = '{"tsr":"' + "A" * 6000 + '"}'
    label = cli._ref_label(token)
    assert label.startswith("token sha256:")
    assert label.endswith(f"({len(token)} chars)")


# --- on a schedule -----------------------------------------------------------------------


def stop_after(monkeypatch: pytest.MonkeyPatch, naps: int) -> list[int]:
    """Replace the CLI's sleep: record each nap, Ctrl+C on the `naps`-th."""
    taken: list[int] = []

    def nap(seconds: int) -> None:
        taken.append(seconds)
        if len(taken) == naps:
            raise KeyboardInterrupt

    monkeypatch.setattr(cli, "_sleep", nap)
    return taken


def test_every_anchors_what_is_new_each_time(
    engine: Engine, monkeypatch: pytest.MonkeyPatch
) -> None:
    commit_events(engine, 3)
    naps = stop_after(monkeypatch, 2)
    result = run("anchor", "run", "--every", "30")
    assert result.exit_code == 0, result.output
    assert naps == [30, 30]
    lines = result.output.splitlines()
    assert lines[0] == "anchoring to local_file every 30s; Ctrl+C to stop"
    assert "anchored seq 1..3" in lines[1]
    assert lines[2].endswith("nothing new to anchor")  # only its own event since
    assert lines[3] == "stopped"


def test_schedule_from_settings(
    engine: Engine, monkeypatch: pytest.MonkeyPatch, witness_file: Path
) -> None:
    settings = Settings(anchor_type="local", anchor_file=witness_file, anchor_every_seconds=600)
    monkeypatch.setattr(cli, "get_settings", lambda: settings)
    naps = stop_after(monkeypatch, 1)
    assert run("anchor", "run").exit_code == 0
    assert naps == [600]
    # --once wins over the setting.
    once = run("anchor", "run", "--once")
    assert once.output == "nothing new to anchor\n"
    assert naps == [600]


def test_a_failed_run_does_not_end_the_schedule(
    engine: Engine, monkeypatch: pytest.MonkeyPatch, witness_file: Path
) -> None:
    commit_events(engine, 5)
    tamper_committed(engine, 3)
    naps = stop_after(monkeypatch, 2)
    result = run("anchor", "run", "--every", "5")
    assert result.exit_code == 0
    assert naps == [5, 5]  # it kept going
    assert result.output.count("anchoring FAILED, retrying next time: refusing to anchor") == 2
    assert not witness_file.exists()


def test_every_must_be_positive() -> None:
    assert run("anchor", "run", "--every", "0").exit_code == 2
