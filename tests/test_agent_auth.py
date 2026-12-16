"""Agent request verification in the gateway: signature, timestamp, single-use nonce."""

import datetime as dt
import uuid
from collections.abc import Iterator
from typing import Any

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from sqlalchemy.orm import Session

from agentguard.core.crypto import KeyPair, generate_keypair
from agentguard.core.request_signing import (
    HEADER_AGENT_ID,
    HEADER_NONCE,
    HEADER_SIGNATURE,
    HEADER_TIMESTAMP,
    new_nonce,
    sign_request,
)
from agentguard.db.models import Agent, Principal
from agentguard.db.session import get_session
from agentguard.gateway.agent_auth import MAX_BODY_BYTES, AgentRequestDep, utc_now

pytestmark = pytest.mark.db

NOW = dt.datetime(2026, 12, 7, 9, 0, 0, tzinfo=dt.UTC)
BODY = b'{"merchant":"trains.example","amount_minor":2000}'

# A stand-in for the real agent endpoints, which arrive with POST /actions/pay.
agent_app = FastAPI()


@agent_app.post("/echo")
@agent_app.get("/echo")
def echo(request: AgentRequestDep) -> dict[str, str]:
    return {
        "agent_id": str(request.agent.id),
        "status": request.agent.status,
        "body": request.body.decode(),
    }


@agent_app.post("/boom")
def boom(request: AgentRequestDep) -> None:
    raise RuntimeError("the endpoint failed after the request was verified")


@pytest.fixture
def client(app_session: Session) -> Iterator[TestClient]:
    agent_app.dependency_overrides[get_session] = lambda: app_session
    agent_app.dependency_overrides[utc_now] = lambda: NOW
    yield TestClient(agent_app, raise_server_exceptions=False)
    agent_app.dependency_overrides.clear()


def make_agent(session: Session, status: str = "active") -> tuple[Agent, KeyPair]:
    keys = generate_keypair()
    principal = Principal(name="Asha", public_key=generate_keypair().public_key)
    session.add(principal)
    session.flush()
    agent = Agent(principal_id=principal.id, name="booker", public_key=keys.public_key)
    agent.status = status
    agent.frozen_at = NOW if status == "frozen" else None
    session.add(agent)
    session.flush()
    return agent, keys


@pytest.fixture
def agent(app_session: Session) -> tuple[Agent, KeyPair]:
    return make_agent(app_session)


def send(
    client: TestClient,
    agent: tuple[Agent, KeyPair],
    *,
    method: str = "POST",
    path: str = "/echo",
    body: bytes = BODY,
    signed_at: dt.datetime = NOW,
    nonce: str | None = None,
    sign_method: str | None = None,
    sign_path: str | None = None,
    sign_body: bytes | None = None,
    keys: KeyPair | None = None,
    header_changes: dict[str, Any] | None = None,
) -> Any:
    """Sign a request as `agent` and send it. The sign_* arguments sign something else
    than what is sent, to simulate tampering in transit."""
    row, agent_keys = agent
    headers = sign_request(
        row.id,
        (keys or agent_keys).private_key,
        sign_method or method,
        sign_path or path,
        body if sign_body is None else sign_body,
        now=signed_at,
        nonce=nonce,
    )
    for name, value in (header_changes or {}).items():
        if value is None:
            del headers[name]
        else:
            headers[name] = value
    return client.request(method, path, content=body, headers=headers)


def problem(response: Any) -> str:
    assert response.status_code == 401, response.text
    return str(response.json()["detail"]["problem"])


# --- accepted ----------------------------------------------------------------------------


def test_signed_request_reaches_the_endpoint(
    client: TestClient, agent: tuple[Agent, KeyPair]
) -> None:
    response = send(client, agent)
    assert response.status_code == 200
    assert response.json() == {
        "agent_id": str(agent[0].id),
        "status": "active",
        "body": BODY.decode(),
    }


def test_signed_get_with_a_query(client: TestClient, agent: tuple[Agent, KeyPair]) -> None:
    response = send(client, agent, method="GET", path="/echo?limit=5&page=2", body=b"")
    assert response.status_code == 200


def test_path_is_checked_as_sent_before_url_decoding(
    client: TestClient, agent: tuple[Agent, KeyPair]
) -> None:
    assert send(client, agent, path="/echo?q=a%20b").status_code == 200


@pytest.mark.parametrize("seconds", [-60, 60])
def test_timestamp_at_the_edge_of_the_window_is_accepted(
    client: TestClient, agent: tuple[Agent, KeyPair], seconds: int
) -> None:
    response = send(client, agent, signed_at=NOW + dt.timedelta(seconds=seconds))
    assert response.status_code == 200


def test_frozen_agent_is_authenticated(client: TestClient, app_session: Session) -> None:
    # Being frozen is a policy decision (AGENT_FROZEN), recorded like any other denial,
    # not an authentication failure.
    response = send(client, make_agent(app_session, status="frozen"))
    assert response.status_code == 200
    assert response.json()["status"] == "frozen"


# --- replays -----------------------------------------------------------------------------


def test_replayed_request_is_refused(client: TestClient, agent: tuple[Agent, KeyPair]) -> None:
    nonce = new_nonce()
    assert send(client, agent, nonce=nonce).status_code == 200
    assert problem(send(client, agent, nonce=nonce)) == "REPLAY"


def test_nonce_is_spent_even_when_the_endpoint_fails(
    client: TestClient, agent: tuple[Agent, KeyPair]
) -> None:
    nonce = new_nonce()
    assert send(client, agent, path="/boom", nonce=nonce).status_code == 500
    assert problem(send(client, agent, path="/boom", nonce=nonce)) == "REPLAY"


def test_nonce_of_a_forged_request_is_not_spent(
    client: TestClient, agent: tuple[Agent, KeyPair]
) -> None:
    # Otherwise anyone could burn an agent's nonces without its key.
    nonce = new_nonce()
    forged = send(client, agent, nonce=nonce, keys=generate_keypair())
    assert problem(forged) == "BAD_SIGNATURE"
    assert send(client, agent, nonce=nonce).status_code == 200


def test_same_nonce_from_two_agents_is_fine(client: TestClient, app_session: Session) -> None:
    nonce = new_nonce()
    assert send(client, make_agent(app_session), nonce=nonce).status_code == 200
    assert send(client, make_agent(app_session), nonce=nonce).status_code == 200


# --- tampering and wrong keys ------------------------------------------------------------


@pytest.mark.parametrize(
    "tamper",
    [
        {"sign_body": b'{"merchant":"trains.example","amount_minor":20}'},
        {"sign_path": "/echo?x=1", "path": "/echo?x=2"},
        {"sign_method": "GET"},
        {"keys": generate_keypair()},
    ],
    ids=["body", "query", "method", "wrong key"],
)
def test_tampered_request_is_refused(
    client: TestClient, agent: tuple[Agent, KeyPair], tamper: dict[str, Any]
) -> None:
    assert problem(send(client, agent, **tamper)) == "BAD_SIGNATURE"


def test_header_naming_another_agent_is_refused(
    client: TestClient, app_session: Session, agent: tuple[Agent, KeyPair]
) -> None:
    other, _ = make_agent(app_session)
    response = send(client, agent, header_changes={HEADER_AGENT_ID: str(other.id)})
    assert problem(response) == "BAD_SIGNATURE"


def test_unknown_agent_gets_the_same_answer_as_a_wrong_key(
    client: TestClient, agent: tuple[Agent, KeyPair]
) -> None:
    keys = generate_keypair()
    headers = sign_request(uuid.uuid4(), keys.private_key, "POST", "/echo", BODY, now=NOW)
    unknown = client.post("/echo", content=BODY, headers=headers)
    wrong_key = send(client, agent, keys=keys)
    assert problem(unknown) == "BAD_SIGNATURE"
    assert unknown.json() == wrong_key.json()


@pytest.mark.parametrize("seconds", [-61, 61, -3600])
def test_stale_timestamp_is_refused(
    client: TestClient, agent: tuple[Agent, KeyPair], seconds: int
) -> None:
    response = send(client, agent, signed_at=NOW + dt.timedelta(seconds=seconds))
    assert problem(response) == "STALE_TIMESTAMP"


# --- malformed ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "header", [HEADER_AGENT_ID, HEADER_TIMESTAMP, HEADER_NONCE, HEADER_SIGNATURE]
)
def test_missing_header_is_refused(
    client: TestClient, agent: tuple[Agent, KeyPair], header: str
) -> None:
    assert problem(send(client, agent, header_changes={header: None})) == "MALFORMED"


@pytest.mark.parametrize(
    "changes",
    [
        {HEADER_AGENT_ID: "not-a-uuid"},
        {HEADER_TIMESTAMP: "2026-12-07 09:00:00"},
        {HEADER_NONCE: "short"},
    ],
)
def test_malformed_header_is_refused(
    client: TestClient, agent: tuple[Agent, KeyPair], changes: dict[str, str]
) -> None:
    assert problem(send(client, agent, header_changes=changes)) == "MALFORMED"


def test_unsigned_request_is_refused(client: TestClient) -> None:
    assert problem(client.post("/echo", content=BODY)) == "MALFORMED"


# --- body size ---------------------------------------------------------------------------


def test_body_at_the_limit_is_accepted(client: TestClient, agent: tuple[Agent, KeyPair]) -> None:
    assert send(client, agent, body=b"x" * MAX_BODY_BYTES).status_code == 200


def test_oversized_body_is_refused(client: TestClient, agent: tuple[Agent, KeyPair]) -> None:
    response = send(client, agent, body=b"x" * (MAX_BODY_BYTES + 1))
    assert response.status_code == 413


def test_oversized_body_without_content_length_is_refused(client: TestClient) -> None:
    def chunks() -> Iterator[bytes]:
        for _ in range(4):
            yield b"x" * MAX_BODY_BYTES

    response = client.post("/echo", content=chunks())
    assert "content-length" not in {k.lower() for k in response.request.headers}
    assert response.status_code == 413
