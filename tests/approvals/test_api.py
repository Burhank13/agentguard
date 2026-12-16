"""The approval queue over HTTP: who may decide, and what each decision does."""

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

from agentguard.approvals.service import Verdict, sign_decision
from agentguard.config import Settings, get_settings
from agentguard.core.crypto import generate_keypair
from agentguard.db.models import ActionRequest
from agentguard.db.session import get_session
from agentguard.delegation.service import revoke
from agentguard.gateway.actions import get_payment_adapter
from agentguard.gateway.agent_auth import utc_now
from agentguard.gateway.app import app
from agentguard.payments.mock import MockPaymentAdapter
from tests.conftest import audit_events
from tests.test_api_pay import NOW, BrokenAdapter, Clock, World, decided, pay

pytestmark = pytest.mark.db

TOKEN = secrets.token_urlsafe(32)
OPERATOR = {"Authorization": f"Bearer {TOKEN}"}


@pytest.fixture
def client(app_session: Session, clock: Clock, adapter: MockPaymentAdapter) -> Iterator[TestClient]:
    app.dependency_overrides[get_session] = lambda: app_session
    app.dependency_overrides[utc_now] = lambda: clock.now
    app.dependency_overrides[get_payment_adapter] = lambda: adapter
    app.dependency_overrides[get_settings] = lambda: Settings(
        operator_token=SecretStr(TOKEN), approval_ttl_seconds=900
    )
    yield TestClient(app)
    app.dependency_overrides.clear()


def ask(client: TestClient, world: World, clock: Clock, amount_minor: int = 6_000) -> str:
    response = pay(client, world, clock, amount_minor=amount_minor)
    assert response.status_code == 202, response.text
    action_id: str = response.json()["id"]
    return action_id


def decide(
    client: TestClient,
    action_id: str,
    verdict: str = "approve",
    *,
    signature: str | None = None,
    headers: dict[str, str] | None = None,
) -> httpx.Response:
    body = None if signature is None else {"signature": signature}
    return client.post(f"/approvals/{action_id}/{verdict}", json=body, headers=headers)


def signed_by(private_key: str, action_id: str, verdict: Verdict = Verdict.APPROVE) -> str:
    return sign_decision(uuid.UUID(action_id), verdict, private_key)


def ok(response: httpx.Response) -> dict[str, Any]:
    assert response.status_code == 200, response.text
    result: dict[str, Any] = response.json()
    return result


def problem(response: httpx.Response, code: int) -> str:
    assert response.status_code == code, response.text
    found: str = response.json()["problem"]
    return found


def status_of(session: Session, action_id: str) -> str:
    return session.get_one(ActionRequest, uuid.UUID(action_id), populate_existing=True).status


# --- listing -----------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("headers", "code"),
    [({}, 401), ({"Authorization": "Bearer wrong"}, 403)],
)
def test_list_needs_the_operator(client: TestClient, headers: dict[str, str], code: int) -> None:
    assert client.get("/approvals", headers=headers).status_code == code


def test_list_shows_deadlines(client: TestClient, world: World, clock: Clock) -> None:
    action_id = ask(client, world, clock)
    clock.now = NOW + dt.timedelta(minutes=15)
    [item] = [
        i
        for i in client.get("/approvals", headers=OPERATOR).json()
        if i["agent_id"] == str(world.agent.id)
    ]
    assert item["id"] == action_id
    assert (item["merchant"], item["amount_minor"], item["currency"]) == (
        "trains.example",
        6_000,
        "USD",
    )
    assert item["created_at"] == "2026-12-09T12:00:00Z"
    assert item["expires_at"] == "2026-12-09T12:15:00Z"
    assert item["expired"] is True


def test_list_filters_by_agent_and_limits(
    client: TestClient, world: World, clock: Clock, app_session: Session
) -> None:
    first = ask(client, world, clock)
    other = World(app_session)
    ask(client, other, clock)

    mine = client.get(f"/approvals?agent_id={world.agent.id}", headers=OPERATOR).json()
    assert [i["id"] for i in mine] == [first]
    assert len(client.get("/approvals?limit=1", headers=OPERATOR).json()) == 1
    assert client.get("/approvals?limit=0", headers=OPERATOR).status_code == 422


# --- approving -----------------------------------------------------------------------------


def test_operator_approves_and_it_is_paid(
    client: TestClient, world: World, clock: Clock, adapter: MockPaymentAdapter
) -> None:
    action_id = ask(client, world, clock)
    result = ok(decide(client, action_id, headers=OPERATOR))
    assert (result["status"], result["decided_by"], result["reason"]) == (
        "executed",
        "operator",
        None,
    )
    assert result["payment_reference"].startswith("mock_")
    assert [p.ref for p in adapter.payments] == [action_id]


def test_principal_approves_with_a_signature(
    client: TestClient, world: World, clock: Clock, app_session: Session
) -> None:
    action_id = ask(client, world, clock)
    signature = signed_by(world.principal_keys.private_key, action_id)
    result = ok(decide(client, action_id, signature=signature))
    principal = f"principal:{world.agent.principal_id}"
    assert (result["status"], result["decided_by"]) == ("executed", principal)
    approved = [e for e in audit_events(app_session) if e[0] == "action.approved"]
    assert [(e[1], e[2]["action_id"]) for e in approved] == [(principal, action_id)]


def test_principal_rejects_with_a_signature(
    client: TestClient, world: World, clock: Clock, adapter: MockPaymentAdapter
) -> None:
    action_id = ask(client, world, clock)
    signature = signed_by(world.principal_keys.private_key, action_id, Verdict.REJECT)
    result = ok(decide(client, action_id, "reject", signature=signature))
    assert (result["status"], result["reason"]) == ("rejected", None)
    assert result["decided_by"] == f"principal:{world.agent.principal_id}"
    assert adapter.payments == []


def test_operator_rejects(client: TestClient, world: World, clock: Clock) -> None:
    action_id = ask(client, world, clock)
    result = ok(decide(client, action_id, "reject", headers=OPERATOR))
    assert (result["status"], result["decided_by"]) == ("rejected", "operator")


# --- who may not decide ----------------------------------------------------------------------


@pytest.mark.parametrize("verdict", ["approve", "reject"])
def test_no_proof_is_401(client: TestClient, world: World, clock: Clock, verdict: str) -> None:
    action_id = ask(client, world, clock)
    assert decide(client, action_id, verdict).status_code == 401


def test_the_agent_cannot_approve_its_own_request(
    client: TestClient, world: World, clock: Clock, app_session: Session
) -> None:
    # The agent's only key is its request-signing key; the principal's is never shared.
    action_id = ask(client, world, clock)
    signature = signed_by(world.agent_keys.private_key, action_id)
    assert problem(decide(client, action_id, signature=signature), 403) == "BAD_SIGNATURE"
    assert status_of(app_session, action_id) == "pending_approval"


def test_another_principal_cannot_approve(
    client: TestClient, world: World, clock: Clock, app_session: Session
) -> None:
    action_id = ask(client, world, clock)
    stranger = World(app_session)  # a real, registered principal, just not this one
    signature = signed_by(stranger.principal_keys.private_key, action_id)
    assert problem(decide(client, action_id, signature=signature), 403) == "BAD_SIGNATURE"


def test_signature_is_bound_to_the_verdict(
    client: TestClient, world: World, clock: Clock, app_session: Session
) -> None:
    # A "reject" signature cannot be turned into an approval, or the other way round.
    action_id = ask(client, world, clock)
    key = world.principal_keys.private_key
    reject_sig = signed_by(key, action_id, Verdict.REJECT)
    approve_sig = signed_by(key, action_id, Verdict.APPROVE)
    assert problem(decide(client, action_id, signature=reject_sig), 403) == "BAD_SIGNATURE"
    assert problem(decide(client, action_id, "reject", signature=approve_sig), 403) == (
        "BAD_SIGNATURE"
    )
    assert status_of(app_session, action_id) == "pending_approval"


def test_signature_is_bound_to_the_request(client: TestClient, world: World, clock: Clock) -> None:
    first = ask(client, world, clock)
    other = ask_on(client, world, clock)  # same principal, another pending request
    signature = signed_by(world.principal_keys.private_key, first)
    assert problem(decide(client, other, signature=signature), 403) == "BAD_SIGNATURE"


def ask_on(client: TestClient, world: World, clock: Clock) -> str:
    """A pending request on a fresh delegation (its own cap)."""
    response = pay(client, world, clock, amount_minor=6_000, delegation=world.grant())
    assert response.status_code == 202, response.text
    action_id: str = response.json()["id"]
    return action_id


def test_wrong_operator_token_is_refused_even_with_a_good_signature(
    client: TestClient, world: World, clock: Clock
) -> None:
    action_id = ask(client, world, clock)
    signature = signed_by(world.principal_keys.private_key, action_id)
    response = decide(
        client, action_id, signature=signature, headers={"Authorization": "Bearer wrong"}
    )
    assert response.status_code == 403


def test_extra_fields_in_the_body_are_refused(
    client: TestClient, world: World, clock: Clock
) -> None:
    action_id = ask(client, world, clock)
    response = client.post(
        f"/approvals/{action_id}/approve", json={"signature": "x", "decided_by": "operator"}
    )
    assert response.status_code == 422


# --- what cannot be decided ------------------------------------------------------------------


def test_a_decision_is_final_and_its_signature_cannot_be_replayed(
    client: TestClient, world: World, clock: Clock, adapter: MockPaymentAdapter
) -> None:
    action_id = ask(client, world, clock)
    signature = signed_by(world.principal_keys.private_key, action_id)
    ok(decide(client, action_id, signature=signature))
    assert problem(decide(client, action_id, signature=signature), 409) == "NOT_PENDING"
    assert problem(decide(client, action_id, "reject", headers=OPERATOR), 409) == "NOT_PENDING"
    assert len(adapter.payments) == 1


def test_a_request_that_never_needed_approval_cannot_be_approved(
    client: TestClient, world: World, clock: Clock
) -> None:
    action_id = decided(pay(client, world, clock, amount_minor=20_000))["id"]  # denied
    assert problem(decide(client, action_id, headers=OPERATOR), 409) == "NOT_PENDING"


@pytest.mark.parametrize("as_principal", [False, True])
def test_unknown_request_is_404(client: TestClient, world: World, as_principal: bool) -> None:
    action_id = str(uuid.uuid4())
    if as_principal:
        response = decide(
            client, action_id, signature=signed_by(world.principal_keys.private_key, action_id)
        )
    else:
        response = decide(client, action_id, headers=OPERATOR)
    assert problem(response, 404) == "NOT_FOUND"


# --- outcomes the human did not choose ---------------------------------------------------------


def test_late_approval_is_rejected_as_expired(
    client: TestClient, world: World, clock: Clock, adapter: MockPaymentAdapter
) -> None:
    action_id = ask(client, world, clock)
    clock.now = NOW + dt.timedelta(minutes=15)
    result = ok(decide(client, action_id, headers=OPERATOR))
    assert (result["status"], result["decided_by"], result["reason"]) == (
        "rejected",
        "gateway",
        "EXPIRED",
    )
    assert adapter.payments == []


def test_approval_after_revocation_is_rejected(
    client: TestClient, world: World, clock: Clock, app_session: Session
) -> None:
    action_id = ask(client, world, clock)
    revoke(app_session, world.delegation.id, actor="cli", now=NOW)
    result = ok(decide(client, action_id, headers=OPERATOR))
    assert (result["status"], result["reason"]) == ("rejected", "DELEGATION_INVALID")
    assert result["detail"] == "delegation is no longer valid: REVOKED"


def test_unknown_payment_outcome_is_502(
    client: TestClient, world: World, clock: Clock, app_session: Session
) -> None:
    action_id = ask(client, world, clock)
    app.dependency_overrides[get_payment_adapter] = BrokenAdapter
    response = decide(client, action_id, headers=OPERATOR)
    assert response.status_code == 502
    assert response.json()["detail"]["status"] == "approved"
    assert status_of(app_session, action_id) == "approved"


def test_a_generated_key_is_not_a_principal(client: TestClient, world: World, clock: Clock) -> None:
    action_id = ask(client, world, clock)
    signature = signed_by(generate_keypair().private_key, action_id)
    assert problem(decide(client, action_id, signature=signature), 403) == "BAD_SIGNATURE"
