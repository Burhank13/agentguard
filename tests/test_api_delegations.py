"""HTTP API for delegations: issue, read, revoke, and who is allowed to do each."""

import datetime as dt
import hashlib
import secrets
import uuid
from collections.abc import Iterator
from typing import Any

import pytest
from fastapi.testclient import TestClient
from pydantic import SecretStr
from sqlalchemy.orm import Session

from agentguard.config import Settings, get_settings
from agentguard.core.crypto import KeyPair, generate_keypair
from agentguard.core.hashchain import format_timestamp
from agentguard.db.models import Agent, Principal
from agentguard.db.session import get_session
from agentguard.delegation.schema import DelegationPayload
from agentguard.delegation.service import sign_delegation, sign_revocation
from agentguard.gateway.app import app
from tests.conftest import audit_events

TOKEN = secrets.token_urlsafe(32)
OPERATOR = {"Authorization": f"Bearer {TOKEN}"}


@pytest.fixture
def client(app_session: Session) -> Iterator[TestClient]:
    """A client that uses the restricted app login (rolled back) and a known operator token."""
    app.dependency_overrides[get_session] = lambda: app_session
    app.dependency_overrides[get_settings] = lambda: Settings(operator_token=SecretStr(TOKEN))
    yield TestClient(app)
    app.dependency_overrides.clear()


class World:
    """A registered principal and agent, with the principal's key pair."""

    def __init__(self, session: Session) -> None:
        self.principal_keys = generate_keypair()
        principal = Principal(name="Asha", public_key=self.principal_keys.public_key)
        session.add(principal)
        session.flush()
        self.agent = Agent(
            principal_id=principal.id, name="booker", public_key=generate_keypair().public_key
        )
        session.add(self.agent)
        session.flush()

    def payload(self, **changes: Any) -> DelegationPayload:
        start = dt.datetime.now(dt.UTC).replace(microsecond=0)
        fields: dict[str, Any] = {
            "principal_id": self.agent.principal_id,
            "agent_id": self.agent.id,
            "agent_public_key": self.agent.public_key,
            "spend_cap_minor": 10_000,
            "currency": "USD",
            "period": "week",
            "merchant_allowlist": ["trains.example"],
            "purpose": "travel",
            "approval_threshold_minor": 5_000,
            "not_before": start,
            "expires_at": start + dt.timedelta(days=30),
        }
        return DelegationPayload(**(fields | changes))

    def issue_body(self, keys: KeyPair | None = None, **changes: Any) -> dict[str, Any]:
        payload = self.payload(**changes)
        signer = keys or self.principal_keys
        return {
            "payload": payload.model_dump(mode="json"),
            "signature": sign_delegation(payload, signer.private_key),
        }


@pytest.fixture
def world(app_session: Session) -> World:
    return World(app_session)


def issued(client: TestClient, world: World) -> str:
    response = client.post("/delegations", json=world.issue_body())
    assert response.status_code == 201, response.text
    return str(response.json()["id"])


# --- issue ---------------------------------------------------------------------------


def test_issue_then_read(client: TestClient, world: World) -> None:
    body = world.issue_body()
    created = client.post("/delegations", json=body)
    assert created.status_code == 201
    view = created.json()
    assert view["status"] == "VALID"
    assert view["revoked_at"] is None
    assert view["signature"] == body["signature"]
    expected = DelegationPayload.model_validate(body["payload"]).canonical_bytes().decode()
    assert view["payload_json"] == expected

    fetched = client.get(f"/delegations/{view['id']}", headers=OPERATOR)
    assert fetched.status_code == 200
    assert fetched.json() == view


def test_issue_signed_by_wrong_key_is_rejected(client: TestClient, world: World) -> None:
    response = client.post("/delegations", json=world.issue_body(keys=generate_keypair()))
    assert response.status_code == 403
    assert response.json()["problem"] == "BAD_SIGNATURE"


def test_issue_with_payload_changed_after_signing_is_rejected(
    client: TestClient, world: World
) -> None:
    body = world.issue_body()
    body["payload"]["spend_cap_minor"] = 1_000_000
    response = client.post("/delegations", json=body)
    assert response.status_code == 403
    assert response.json()["problem"] == "BAD_SIGNATURE"


def test_issue_twice_is_a_conflict(client: TestClient, world: World) -> None:
    body = world.issue_body()
    assert client.post("/delegations", json=body).status_code == 201
    response = client.post("/delegations", json=body)
    assert response.status_code == 409
    assert response.json()["problem"] == "DUPLICATE"


def test_issue_for_unknown_agent_is_rejected(client: TestClient, world: World) -> None:
    response = client.post("/delegations", json=world.issue_body(agent_id=uuid.uuid4()))
    assert response.status_code == 422
    assert response.json()["problem"] == "AGENT_NOT_FOUND"


@pytest.mark.parametrize(
    "change",
    [
        {"spend_cap_minor": 0},
        {"currency": "XXX"},
        {"unexpected": "field"},
    ],
)
def test_issue_with_invalid_payload_is_rejected(
    client: TestClient, world: World, change: dict[str, Any]
) -> None:
    body = world.issue_body()
    body["payload"] |= change
    assert client.post("/delegations", json=body).status_code == 422


def test_issue_with_missing_signature_is_rejected(client: TestClient, world: World) -> None:
    body = world.issue_body()
    del body["signature"]
    assert client.post("/delegations", json=body).status_code == 422


# --- read ----------------------------------------------------------------------------


def test_read_unknown_id_is_404(client: TestClient) -> None:
    response = client.get(f"/delegations/{uuid.uuid4()}", headers=OPERATOR)
    assert response.status_code == 404


def test_read_invalid_id_is_422(client: TestClient) -> None:
    assert client.get("/delegations/not-a-uuid", headers=OPERATOR).status_code == 422


def test_read_needs_operator_token(client: TestClient, world: World) -> None:
    delegation_id = issued(client, world)
    missing = client.get(f"/delegations/{delegation_id}")
    assert missing.status_code == 401
    assert missing.headers["WWW-Authenticate"] == "Bearer"
    wrong = client.get(f"/delegations/{delegation_id}", headers={"Authorization": "Bearer nope"})
    assert wrong.status_code == 403
    no_scheme = client.get(f"/delegations/{delegation_id}", headers={"Authorization": TOKEN})
    assert no_scheme.status_code == 403


def test_operator_access_is_refused_when_no_token_is_configured(
    client: TestClient, world: World
) -> None:
    delegation_id = issued(client, world)
    for configured in (None, SecretStr("")):
        app.dependency_overrides[get_settings] = lambda c=configured: Settings(operator_token=c)
        assert client.get(f"/delegations/{delegation_id}", headers=OPERATOR).status_code == 403
        assert (
            client.get(f"/delegations/{delegation_id}", headers={"Authorization": "Bearer "})
        ).status_code == 403


# --- revoke --------------------------------------------------------------------------


def test_principal_can_revoke_once(client: TestClient, world: World) -> None:
    delegation_id = issued(client, world)
    signature = sign_revocation(uuid.UUID(delegation_id), world.principal_keys.private_key)

    response = client.post(f"/delegations/{delegation_id}/revoke", json={"signature": signature})
    assert response.status_code == 200
    assert response.json()["status"] == "REVOKED"
    assert response.json()["revoked_at"] is not None

    again = client.post(f"/delegations/{delegation_id}/revoke", json={"signature": signature})
    assert again.status_code == 409
    assert again.json()["problem"] == "REVOKED"


def test_operator_can_revoke(client: TestClient, world: World) -> None:
    delegation_id = issued(client, world)
    response = client.post(f"/delegations/{delegation_id}/revoke", headers=OPERATOR)
    assert response.status_code == 200
    assert response.json()["status"] == "REVOKED"


def test_revoke_without_proof_is_401(client: TestClient, world: World) -> None:
    delegation_id = issued(client, world)
    response = client.post(f"/delegations/{delegation_id}/revoke")
    assert response.status_code == 401
    shown = client.get(f"/delegations/{delegation_id}", headers=OPERATOR)
    assert shown.json()["status"] == "VALID"


def test_revoke_signed_by_someone_else_is_rejected(client: TestClient, world: World) -> None:
    delegation_id = issued(client, world)
    signature = sign_revocation(uuid.UUID(delegation_id), generate_keypair().private_key)
    response = client.post(f"/delegations/{delegation_id}/revoke", json={"signature": signature})
    assert response.status_code == 403
    assert response.json()["problem"] == "BAD_SIGNATURE"


def test_revocation_signature_only_works_for_its_own_delegation(
    client: TestClient, world: World
) -> None:
    first = issued(client, world)
    second = issued(client, world)
    signature = sign_revocation(uuid.UUID(first), world.principal_keys.private_key)
    response = client.post(f"/delegations/{second}/revoke", json={"signature": signature})
    assert response.status_code == 403
    shown = client.get(f"/delegations/{second}", headers=OPERATOR)
    assert shown.json()["status"] == "VALID"


def test_revoke_with_wrong_token_is_rejected_even_with_a_signature(
    client: TestClient, world: World
) -> None:
    delegation_id = issued(client, world)
    signature = sign_revocation(uuid.UUID(delegation_id), world.principal_keys.private_key)
    response = client.post(
        f"/delegations/{delegation_id}/revoke",
        json={"signature": signature},
        headers={"Authorization": "Bearer nope"},
    )
    assert response.status_code == 403


@pytest.mark.parametrize("proof", ["operator", "signature"])
def test_revoke_unknown_id_is_404(client: TestClient, proof: str) -> None:
    delegation_id = uuid.uuid4()
    if proof == "operator":
        response = client.post(f"/delegations/{delegation_id}/revoke", headers=OPERATOR)
    else:
        signature = sign_revocation(delegation_id, generate_keypair().private_key)
        response = client.post(
            f"/delegations/{delegation_id}/revoke", json={"signature": signature}
        )
    assert response.status_code == 404


# --- audit log -----------------------------------------------------------------------


def delegation_events(session: Session) -> list[tuple[str, str, dict[str, Any]]]:
    return audit_events(session, prefix="delegation.")


def test_issue_is_logged_as_the_principal(
    client: TestClient, world: World, app_session: Session
) -> None:
    body = world.issue_body()
    response = client.post("/delegations", json=body)
    stored = response.json()
    [(event, actor, payload)] = delegation_events(app_session)
    assert event == "delegation.issued"
    assert actor == f"principal:{world.agent.principal_id}"
    assert payload == {
        "delegation_id": stored["id"],
        "principal_id": str(world.agent.principal_id),
        "agent_id": str(world.agent.id),
        "payload_sha256": hashlib.sha256(stored["payload_json"].encode()).hexdigest(),
        "signature": body["signature"],
    }


def test_refused_issue_is_not_logged(
    client: TestClient, world: World, app_session: Session
) -> None:
    response = client.post("/delegations", json=world.issue_body(keys=generate_keypair()))
    assert response.status_code == 403
    assert delegation_events(app_session) == []


def test_principal_revocation_is_logged_once_as_the_principal(
    client: TestClient, world: World, app_session: Session
) -> None:
    delegation_id = issued(client, world)
    signature = sign_revocation(uuid.UUID(delegation_id), world.principal_keys.private_key)
    response = client.post(f"/delegations/{delegation_id}/revoke", json={"signature": signature})
    client.post(f"/delegations/{delegation_id}/revoke", json={"signature": signature})  # 409

    revocations = delegation_events(app_session)[1:]
    assert revocations == [
        (
            "delegation.revoked",
            f"principal:{world.agent.principal_id}",
            {
                "delegation_id": delegation_id,
                "revoked_at": format_timestamp(
                    dt.datetime.fromisoformat(response.json()["revoked_at"])
                ),
            },
        )
    ]


def test_operator_revocation_is_logged_as_the_operator(
    client: TestClient, world: World, app_session: Session
) -> None:
    delegation_id = issued(client, world)
    client.post(f"/delegations/{delegation_id}/revoke", headers=OPERATOR)
    [_, (event, actor, payload)] = delegation_events(app_session)
    assert (event, actor, payload["delegation_id"]) == (
        "delegation.revoked",
        "operator",
        delegation_id,
    )


def test_refused_revocation_is_not_logged(
    client: TestClient, world: World, app_session: Session
) -> None:
    delegation_id = issued(client, world)
    client.post(f"/delegations/{delegation_id}/revoke")  # no proof
    stranger = sign_revocation(uuid.UUID(delegation_id), generate_keypair().private_key)
    client.post(f"/delegations/{delegation_id}/revoke", json={"signature": stranger})
    assert [event for event, _, _ in delegation_events(app_session)] == ["delegation.issued"]
