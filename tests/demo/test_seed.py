"""`agentguard demo seed`: a ready-to-demo state, made through the real gateway.

Like the scenario tests, everything commits (the gateway serves on a real port with its
own connections) and is deleted afterwards.
"""

import datetime as dt
import uuid
from collections.abc import Iterator
from pathlib import Path

import pytest
from sqlalchemy import Engine, delete, select
from sqlalchemy.orm import Session, sessionmaker
from typer.testing import CliRunner

from agentguard import cli
from agentguard.anchoring.local_file import LocalFileAnchor
from agentguard.audit.verifier import verify_database
from agentguard.config import Settings
from agentguard.core.crypto import public_key_from_private
from agentguard.db.models import (
    ActionRequest,
    Agent,
    Alert,
    Approval,
    Delegation,
    Nonce,
    Principal,
)
from agentguard.db.session import get_session
from agentguard.demo import seed as seed_module
from agentguard.demo.seed import SeedError, SeedResult, seed
from agentguard.gateway.app import app
from agentguard.monitor.breaker import check_read_signature, sign_read_agent
from agentguard.payments.default import get_payment_adapter
from agentguard.payments.mock import MockPaymentAdapter

pytestmark = pytest.mark.db

SETTINGS = Settings(_env_file=None)  # the defaults: approval TTL, monitor thresholds


@pytest.fixture
def factory(
    engine: Engine, app_engine: Engine, committed_log: None
) -> Iterator[sessionmaker[Session]]:
    """The app login, for the seed and for the gateway it serves; all rows removed after."""
    made = sessionmaker(bind=app_engine, expire_on_commit=False)

    def session_per_request() -> Iterator[Session]:
        with made() as session:
            yield session

    app.dependency_overrides[get_session] = session_per_request
    app.dependency_overrides[get_payment_adapter] = MockPaymentAdapter
    yield made
    app.dependency_overrides.clear()
    with Session(engine) as session, session.begin():
        for table in (Approval, Alert, ActionRequest, Nonce, Delegation, Agent, Principal):
            session.execute(delete(table))


def run_seed(
    factory: sessionmaker[Session], keys_dir: Path, anchor: LocalFileAnchor | None = None
) -> SeedResult:
    now = dt.datetime.now(dt.UTC)
    return seed(factory, app, SETTINGS, keys_dir=keys_dir, anchor=anchor, now=now)


def statuses(session: Session, agent_id: uuid.UUID) -> list[str]:
    query = (
        select(ActionRequest.status)
        .where(ActionRequest.agent_id == agent_id)
        .order_by(ActionRequest.created_at)
    )
    return list(session.scalars(query))


def test_the_seed_tells_both_stories(factory: sessionmaker[Session], tmp_path: Path) -> None:
    result = run_seed(factory, tmp_path)
    with factory() as session:
        assert statuses(session, result.travel.agent_id) == [
            "executed",
            "executed",
            "denied",
            "pending_approval",
        ]
        office_statuses = statuses(session, result.office.agent_id)
        assert office_statuses == ["executed"] + ["denied"] * SETTINGS.monitor_denials_min

        travel = session.get_one(Agent, result.travel.agent_id)
        office = session.get_one(Agent, result.office.agent_id)
        assert travel.status == "active"
        assert office.status == "frozen"
        # The alert behind the freeze, linked by freeze_id (what the principal is shown).
        [cause] = session.scalars(select(Alert).where(Alert.freeze_id == office.freeze_id))
        assert (cause.rule, cause.severity) == ("repeated_denials", "high")

        waiting = session.get_one(ActionRequest, result.waiting_id)
        assert (waiting.status, waiting.amount_minor) == ("pending_approval", 12_000)
        assert result.waiting_until == waiting.created_at + SETTINGS.approval_ttl
    assert result.anchored is None


def test_the_saved_keys_are_the_registered_ones(
    factory: sessionmaker[Session], tmp_path: Path
) -> None:
    result = run_seed(factory, tmp_path)
    folder = tmp_path / result.tag
    assert sorted(p.name for p in folder.iterdir()) == [
        "office-buyer.key",
        "principal.key",
        "travel-booker.key",
    ]

    def public(path: Path) -> str:
        return public_key_from_private(path.read_text(encoding="ascii").strip())

    with factory() as session:
        principal = session.get_one(Principal, result.principal_id)
        assert public(result.principal_key_file) == principal.public_key
        for seeded in (result.travel, result.office):
            assert public(seeded.key_file) == session.get_one(Agent, seeded.agent_id).public_key

        # Usable as the demo needs: the principal can read the frozen agent.
        key = result.principal_key_file.read_text(encoding="ascii").strip()
        now = dt.datetime.now(dt.UTC)
        headers = sign_read_agent(result.office.agent_id, key, now=now)
        check_read_signature(
            session,
            result.office.agent_id,
            headers["X-Signed-At"],
            headers["X-Principal-Signature"],
            now=now,
        )


def test_the_seeded_log_verifies(
    factory: sessionmaker[Session], app_engine: Engine, tmp_path: Path
) -> None:
    run_seed(factory, tmp_path / "keys")
    report = verify_database(app_engine)
    assert report.ok, report.findings


def test_with_a_witness_the_log_is_anchored(
    factory: sessionmaker[Session], app_engine: Engine, tmp_path: Path
) -> None:
    witness = LocalFileAnchor(tmp_path / "anchors.jsonl")
    result = run_seed(factory, tmp_path / "keys", witness)
    assert result.anchored is not None
    assert result.anchored.from_seq == 1
    report = verify_database(app_engine, witness)
    assert report.ok
    assert report.anchors is not None
    assert report.anchors.anchored_through == result.anchored.to_seq


def test_seeding_again_adds_a_second_set(factory: sessionmaker[Session], tmp_path: Path) -> None:
    first = run_seed(factory, tmp_path)
    second = run_seed(factory, tmp_path)
    assert first.tag != second.tag
    assert first.principal_key_file.exists() and second.principal_key_file.exists()
    with factory() as session:
        assert session.query(Principal).count() == 2


def test_an_unexpected_outcome_stops_the_seed(
    factory: sessionmaker[Session], tmp_path: Path
) -> None:
    """The provider declines the first ticket: the demo would tell the wrong story."""
    app.dependency_overrides[get_payment_adapter] = lambda: MockPaymentAdapter(
        decline_merchants=frozenset({"trains.example"})
    )
    with pytest.raises(SeedError, match="expected status executed"):
        run_seed(factory, tmp_path)


# --- the command ----------------------------------------------------------------------


def test_the_command_prints_what_was_made_and_what_to_do_next(
    factory: sessionmaker[Session], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(cli, "get_session_factory", lambda: factory)
    monkeypatch.setattr(cli, "get_settings", lambda: SETTINGS)
    monkeypatch.setattr(cli, "_anchor_or_none", lambda: None)
    keys = tmp_path / "demo-keys"
    result = CliRunner().invoke(cli.app, ["demo", "seed", f"--keys-dir={keys}"])
    assert result.exit_code == 0, result.output
    out = result.output
    assert out.startswith("Seeded demo set ") and "(payments: mock)" in out
    assert "2 paid, 1 denied, 1 waiting for approval" in out
    assert "denied until the monitor froze it" in out
    assert "not anchored   ANCHOR_TYPE=none" in out
    assert "agentguard agent unfreeze" in out and str(keys) in out


def test_the_command_reports_a_seed_that_went_wrong(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def broken(*args: object, **kwargs: object) -> SeedResult:
        raise SeedError("expected status executed, got HTTP 200")

    monkeypatch.setattr(seed_module, "seed", broken)
    monkeypatch.setattr(cli, "get_session_factory", lambda: None)
    result = CliRunner().invoke(cli.app, ["demo", "seed", f"--keys-dir={tmp_path}"])
    assert result.exit_code == 1
    assert "the demo state is not as intended" in result.output
