"""HTTP API for the audit log: operator only, raw entries a client can re-hash, verify."""

import datetime as dt
import secrets
from collections.abc import Iterator
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from pydantic import SecretStr
from sqlalchemy import Engine
from sqlalchemy.orm import Session

from agentguard.anchoring.local_file import LocalFileAnchor
from agentguard.anchoring.service import anchor_new_entries
from agentguard.audit.verifier import AuditReport, Finding, FindingKind
from agentguard.config import Settings, get_settings
from agentguard.core.hashchain import GENESIS_HASH, ChainResult, entry_hash, hash_bytes
from agentguard.db.session import get_session
from agentguard.gateway import audit
from agentguard.gateway.app import app
from tests.anchoring.test_check import rewrite_in_place
from tests.audit_world import World, build_world, register
from tests.conftest import commit_events, tamper_committed

pytestmark = pytest.mark.db


@pytest.fixture
def world(db_session: Session) -> World:
    return build_world(db_session)


@pytest.fixture
def witness_file(tmp_path: Path) -> Path:
    return tmp_path / "anchors.jsonl"


TOKEN = secrets.token_urlsafe(32)
OPERATOR = {"Authorization": f"Bearer {TOKEN}"}


@pytest.fixture
def client(db_session: Session, witness_file: Path) -> Iterator[TestClient]:
    app.dependency_overrides[get_session] = lambda: db_session
    app.dependency_overrides[get_settings] = lambda: Settings(
        operator_token=SecretStr(TOKEN), anchor_type="local", anchor_file=witness_file
    )
    yield TestClient(app)
    app.dependency_overrides.clear()


# --- who may read --------------------------------------------------------------------


@pytest.mark.parametrize("path", ["/audit", "/audit/verify"])
def test_operator_token_required(client: TestClient, path: str) -> None:
    verified: list[bool] = []
    app.dependency_overrides[audit.run_verification] = lambda: verified.append(True)
    assert client.get(path).status_code == 401
    wrong = {"Authorization": "Bearer wrong"}
    assert client.get(path, headers=wrong).status_code == 403
    assert verified == []  # refused before the (expensive) verification ran


# --- reading entries -----------------------------------------------------------------


def test_entries_come_back_exactly_as_hashed(client: TestClient, world: World) -> None:
    """A client can recompute every hash from the response alone."""
    body = client.get("/audit", headers=OPERATOR).json()
    assert body["next_from_seq"] is None
    previous = GENESIS_HASH
    for entry in body["entries"]:
        assert entry["prev_hash"] == previous
        assert hash_bytes(entry["payload_json"].encode()) == entry["payload_hash"]
        created_at = dt.datetime.fromisoformat(entry["created_at"])
        recomputed = entry_hash(
            previous,
            entry["seq"],
            created_at,
            entry["event_type"],
            entry["actor"],
            entry["payload_hash"],
        )
        assert recomputed == entry["entry_hash"]
        previous = entry["entry_hash"]
    assert len(body["entries"]) == 7


def test_agent_filter_and_paging(client: TestClient, world: World, db_session: Session) -> None:
    register(db_session)  # another agent, not in the filtered view
    first = client.get(
        "/audit", params={"agent_id": str(world.agent.id), "limit": 4}, headers=OPERATOR
    ).json()
    assert [e["event_type"] for e in first["entries"]] == [
        "agent.registered",
        "delegation.issued",
        "action.decided",
        "action.executed",
    ]
    rest = client.get(
        "/audit",
        params={"agent_id": str(world.agent.id), "from_seq": first["next_from_seq"]},
        headers=OPERATOR,
    ).json()
    assert [e["event_type"] for e in rest["entries"]] == [
        "action.decided",
        "action.outcome_unknown",
    ]
    assert rest["next_from_seq"] is None


@pytest.mark.parametrize(
    "params",
    [{"limit": 0}, {"limit": 1001}, {"from_seq": 0}, {"agent_id": "not-a-uuid"}],
)
def test_bad_query_is_422(client: TestClient, params: dict[str, object]) -> None:
    assert client.get("/audit", params=params, headers=OPERATOR).status_code == 422


# --- verify --------------------------------------------------------------------------


@pytest.mark.usefixtures("committed_log")
def test_verify_reports_a_clean_log(client: TestClient, engine: Engine) -> None:
    commit_events(engine, 5)
    body = client.get("/audit/verify", headers=OPERATOR).json()
    assert body["ok"] is True
    assert (body["entries_checked"], body["last_seq"]) == (5, 5)
    assert body["chain_problem"] is None
    assert body["cross_checked"] is True
    assert body["findings"] == []


@pytest.mark.usefixtures("committed_log")
def test_verify_pinpoints_a_tampered_entry(client: TestClient, engine: Engine) -> None:
    commit_events(engine, 5)
    tamper_committed(engine, 3)
    response = client.get("/audit/verify", headers=OPERATOR)
    assert response.status_code == 200  # the check ran; the answer is in the body
    body = response.json()
    assert body["ok"] is False
    assert body["chain_problem"] == {
        "seq": 3,
        "reason": "PAYLOAD_HASH_MISMATCH",
        "detail": "payload does not match its hash",
    }
    assert body["entries_checked"] == 2
    assert body["cross_checked"] is False


def test_verify_lists_findings(client: TestClient) -> None:
    report = AuditReport(
        ChainResult(4, 4, "ab" * 32, None),
        cross_checked=True,
        findings=(Finding(FindingKind.KEY_CHANGED, "agent:x", 2, "public key differs"),),
    )
    app.dependency_overrides[audit.run_verification] = lambda: report
    body = client.get("/audit/verify", headers=OPERATOR).json()
    assert body["ok"] is False
    assert body["findings"] == [
        {"kind": "KEY_CHANGED", "subject": "agent:x", "seq": 2, "detail": "public key differs"}
    ]


# --- verify: the anchor check ----------------------------------------------------------


def anchor_committed(engine: Engine, witness_file: Path) -> None:
    with Session(engine) as session, session.begin():
        anchor_new_entries(session, LocalFileAnchor(witness_file))


@pytest.mark.usefixtures("committed_log")
def test_verify_includes_the_anchor_check(
    client: TestClient, engine: Engine, witness_file: Path
) -> None:
    commit_events(engine, 5)
    anchor_committed(engine, witness_file)
    body = client.get("/audit/verify", headers=OPERATOR).json()
    assert body["ok"] is True
    assert body["anchors"] == {
        "ok": True,
        "anchor_type": "local_file",
        "listed": True,
        "anchors_verified": 1,
        "anchored_through": 5,
        "skipped": 0,
        "findings": [],
    }


@pytest.mark.usefixtures("committed_log")
def test_verify_catches_a_full_rewrite(
    client: TestClient, engine: Engine, witness_file: Path
) -> None:
    commit_events(engine, 5)
    anchor_committed(engine, witness_file)
    with Session(engine) as session, session.begin():
        rewrite_in_place(session, {3: {"i": 999}})
    body = client.get("/audit/verify", headers=OPERATOR).json()
    assert body["ok"] is False
    assert body["chain_problem"] is None  # the chain was rebuilt to match
    assert body["findings"] == []
    [finding] = body["anchors"]["findings"]
    assert (finding["kind"], finding["from_seq"], finding["to_seq"]) == ("ROOT_MISMATCH", 1, 5)


def test_verify_without_a_witness(client: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:
    app.dependency_overrides[get_settings] = lambda: Settings(
        operator_token=SecretStr(TOKEN), anchor_type="none"
    )
    seen: list[object] = []

    def fake_verify(engine: object, anchor: object) -> AuditReport:
        seen.append(anchor)
        return AuditReport(ChainResult(0, 0, GENESIS_HASH, None), cross_checked=True)

    monkeypatch.setattr(audit, "verify_database", fake_verify)
    body = client.get("/audit/verify", headers=OPERATOR).json()
    assert seen == [None]  # no witness was handed to the verifier
    assert body["anchors"] is None


def test_verify_with_an_unusable_witness_is_503(client: TestClient, tmp_path: Path) -> None:
    app.dependency_overrides[get_settings] = lambda: Settings(
        operator_token=SecretStr(TOKEN),
        anchor_type="rfc3161",
        anchor_tsa_url="https://freetsa.org/tsr",
        anchor_tsa_certs=tmp_path / "missing.pem",
    )
    response = client.get("/audit/verify", headers=OPERATOR)
    assert response.status_code == 503
    assert "cannot read TSA certificates" in response.json()["detail"]
