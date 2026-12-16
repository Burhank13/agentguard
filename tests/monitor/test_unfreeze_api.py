"""GET /agents/{id} and POST /agents/{id}/unfreeze: who may lift a freeze."""

import datetime as dt
import secrets
import uuid
from collections.abc import Iterator
from typing import Any

import httpx
import pytest
from fastapi.testclient import TestClient
from pydantic import SecretStr
from sqlalchemy.orm import Session

from agentguard.config import Settings, get_settings
from agentguard.db.models import Agent
from agentguard.db.session import get_session
from agentguard.gateway.actions import get_payment_adapter
from agentguard.gateway.agent_auth import utc_now
from agentguard.gateway.app import app
from agentguard.monitor.breaker import freeze, sign_unfreeze, unfreeze
from agentguard.payments.mock import MockPaymentAdapter
from tests.conftest import audit_events
from tests.test_api_pay import NOW, Clock, World

pytestmark = pytest.mark.db

TOKEN = secrets.token_urlsafe(32)
OPERATOR = {"Authorization": f"Bearer {TOKEN}"}
LATER = NOW + dt.timedelta(minutes=30)


@pytest.fixture
def client(app_session: Session, clock: Clock, adapter: MockPaymentAdapter) -> Iterator[TestClient]:
    app.dependency_overrides[get_session] = lambda: app_session
    app.dependency_overrides[utc_now] = lambda: clock.now
    app.dependency_overrides[get_payment_adapter] = lambda: adapter
    app.dependency_overrides[get_settings] = lambda: Settings(operator_token=SecretStr(TOKEN))
    yield TestClient(app)
    app.dependency_overrides.clear()


@pytest.fixture
def frozen(app_session: Session, world: World, clock: Clock) -> World:
    freeze(app_session, world.agent.id, reason="velocity", actor="gateway", now=NOW)
    clock.now = LATER
    return world


def unfreeze_request(
    client: TestClient,
    agent_id: uuid.UUID,
    *,
    signature: str | None = None,
    headers: dict[str, str] | None = None,
) -> httpx.Response:
    body = None if signature is None else {"signature": signature}
    return client.post(f"/agents/{agent_id}/unfreeze", json=body, headers=headers)


def principal_signs(world: World, frozen_at: dt.datetime = NOW) -> str:
    return sign_unfreeze(world.agent.id, frozen_at, world.principal_keys.private_key)


def ok(response: httpx.Response) -> dict[str, Any]:
    assert response.status_code == 200, response.text
    result: dict[str, Any] = response.json()
    return result


def problem(response: httpx.Response, code: int) -> str:
    assert response.status_code == code, response.text
    found: str = response.json()["problem"]
    return found


def status_of(session: Session, world: World) -> str:
    return session.get_one(Agent, world.agent.id, populate_existing=True).status


# --- reading -----------------------------------------------------------------------------


def test_operator_reads_a_frozen_agent(client: TestClient, frozen: World) -> None:
    view = ok(client.get(f"/agents/{frozen.agent.id}", headers=OPERATOR))
    assert view == {
        "id": str(frozen.agent.id),
        "principal_id": str(frozen.agent.principal_id),
        "status": "frozen",
        "frozen_at": "2026-12-09T12:00:00Z",
    }


@pytest.mark.parametrize(("headers", "code"), [({}, 401), ({"Authorization": "Bearer x"}, 403)])
def test_reading_needs_the_operator(
    client: TestClient, world: World, headers: dict[str, str], code: int
) -> None:
    assert client.get(f"/agents/{world.agent.id}", headers=headers).status_code == code


def test_reading_an_unknown_agent(client: TestClient) -> None:
    assert problem(client.get(f"/agents/{uuid.uuid4()}", headers=OPERATOR), 404) == "NOT_FOUND"


# --- unfreezing --------------------------------------------------------------------------


def test_principal_unfreezes_with_a_signature(
    client: TestClient, frozen: World, app_session: Session
) -> None:
    view = ok(unfreeze_request(client, frozen.agent.id, signature=principal_signs(frozen)))
    assert (view["status"], view["frozen_at"]) == ("active", None)
    assert status_of(app_session, frozen) == "active"
    [(_, actor, payload)] = audit_events(app_session, "agent.unfrozen")
    assert actor == f"principal:{frozen.agent.principal_id}"
    assert payload["unfrozen_at"] == "2026-12-09T12:30:00.000000Z"


def test_operator_unfreezes_with_the_token(
    client: TestClient, frozen: World, app_session: Session
) -> None:
    assert ok(unfreeze_request(client, frozen.agent.id, headers=OPERATOR))["status"] == "active"
    [(_, actor, _)] = audit_events(app_session, "agent.unfrozen")
    assert actor == "operator"


def test_no_proof_is_401(client: TestClient, frozen: World, app_session: Session) -> None:
    response = unfreeze_request(client, frozen.agent.id)
    assert response.status_code == 401
    assert status_of(app_session, frozen) == "frozen"


def test_wrong_operator_token_is_403(client: TestClient, frozen: World) -> None:
    response = unfreeze_request(client, frozen.agent.id, headers={"Authorization": "Bearer x"})
    assert response.status_code == 403


def test_the_agent_cannot_unfreeze_itself(
    client: TestClient, frozen: World, app_session: Session
) -> None:
    signature = sign_unfreeze(frozen.agent.id, NOW, frozen.agent_keys.private_key)
    assert problem(unfreeze_request(client, frozen.agent.id, signature=signature), 403) == (
        "BAD_SIGNATURE"
    )
    assert status_of(app_session, frozen) == "frozen"


def test_replayed_signature_cannot_lift_a_later_freeze(
    client: TestClient, frozen: World, app_session: Session
) -> None:
    old = principal_signs(frozen)
    ok(unfreeze_request(client, frozen.agent.id, signature=old))
    freeze(app_session, frozen.agent.id, reason="velocity", actor="gateway", now=LATER)

    assert problem(unfreeze_request(client, frozen.agent.id, signature=old), 403) == (
        "BAD_SIGNATURE"
    )
    assert status_of(app_session, frozen) == "frozen"
    # A signature for the new freeze works.
    ok(unfreeze_request(client, frozen.agent.id, signature=principal_signs(frozen, LATER)))


@pytest.mark.parametrize("proof", ["signature", "operator"])
def test_unfreezing_an_active_agent_is_409(client: TestClient, world: World, proof: str) -> None:
    if proof == "signature":
        response = unfreeze_request(client, world.agent.id, signature=principal_signs(world))
    else:
        response = unfreeze_request(client, world.agent.id, headers=OPERATOR)
    assert problem(response, 409) == "NOT_FROZEN"


def test_unfreezing_an_unknown_agent_is_404(client: TestClient) -> None:
    assert problem(unfreeze_request(client, uuid.uuid4(), headers=OPERATOR), 404) == "NOT_FOUND"


def test_extra_fields_are_refused(client: TestClient, frozen: World) -> None:
    response = client.post(
        f"/agents/{frozen.agent.id}/unfreeze",
        json={"signature": principal_signs(frozen), "frozen_at": "2030-01-01T00:00:00Z"},
    )
    assert response.status_code == 422


def test_unfreeze_after_operator_already_did_is_409(
    client: TestClient, frozen: World, app_session: Session
) -> None:
    signature = principal_signs(frozen)
    unfreeze(app_session, frozen.agent.id, actor="cli", now=LATER)
    assert problem(unfreeze_request(client, frozen.agent.id, signature=signature), 409) == (
        "NOT_FROZEN"
    )
