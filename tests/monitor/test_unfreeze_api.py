"""GET /agents/{id} and POST /agents/{id}/unfreeze: who may read an agent, and lift a freeze."""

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
from agentguard.core.crypto import generate_keypair
from agentguard.core.hashchain import format_timestamp
from agentguard.db.models import Agent, Alert
from agentguard.db.session import get_session
from agentguard.gateway.actions import get_payment_adapter
from agentguard.gateway.agent_auth import utc_now
from agentguard.gateway.app import app
from agentguard.monitor.breaker import (
    HEADER_PRINCIPAL_SIGNATURE,
    HEADER_SIGNED_AT,
    freeze,
    sign_read_agent,
    sign_unfreeze,
    unfreeze,
)
from agentguard.payments.mock import MockPaymentAdapter
from tests.conftest import audit_events
from tests.monitor.test_runner import attack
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
    frozen_at: dt.datetime = NOW,
    headers: dict[str, str] | None = None,
) -> httpx.Response:
    """POST an unfreeze; with a signature, the body also names the freeze it was made for."""
    body = None
    if signature is not None:
        body = {"signature": signature, "frozen_at": format_timestamp(frozen_at)}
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
        "freeze_id": str(frozen.agent.freeze_id),
        "freeze_alerts": [],  # frozen by hand, not by the monitor
    }


@pytest.mark.parametrize(("headers", "code"), [({}, 401), ({"Authorization": "Bearer x"}, 403)])
def test_reading_needs_proof(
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

    # Sent as what it is, a signature for the freeze at NOW: a clear "frozen again".
    response = unfreeze_request(client, frozen.agent.id, signature=old)
    assert problem(response, 409) == "FROZEN_AGAIN"
    assert response.json()["detail"] == (
        f"agent {frozen.agent.id} was frozen again at 2026-12-09T12:30:00.000000Z; this "
        "unfreeze was signed for the freeze at 2026-12-09T12:00:00.000000Z"
    )
    # Passed off as made for the new freeze: the principal never signed that.
    response = unfreeze_request(client, frozen.agent.id, signature=old, frozen_at=LATER)
    assert problem(response, 403) == "BAD_SIGNATURE"
    assert status_of(app_session, frozen) == "frozen"
    # A signature for the new freeze works.
    new = principal_signs(frozen, LATER)
    ok(unfreeze_request(client, frozen.agent.id, signature=new, frozen_at=LATER))


def test_frozen_again_is_only_told_to_the_principal(
    client: TestClient, frozen: World, app_session: Session
) -> None:
    """Someone without the key learns nothing about the agent's freezes."""
    unfreeze(app_session, frozen.agent.id, actor="cli", now=LATER)
    freeze(app_session, frozen.agent.id, reason="velocity", actor="gateway", now=LATER)
    forged = sign_unfreeze(frozen.agent.id, NOW, generate_keypair().private_key)
    response = unfreeze_request(client, frozen.agent.id, signature=forged)
    assert problem(response, 403) == "BAD_SIGNATURE"


@pytest.mark.parametrize("proof", ["signature", "operator"])
def test_unfreezing_an_active_agent_is_409(client: TestClient, world: World, proof: str) -> None:
    if proof == "signature":
        response = unfreeze_request(client, world.agent.id, signature=principal_signs(world))
    else:
        response = unfreeze_request(client, world.agent.id, headers=OPERATOR)
    assert problem(response, 409) == "NOT_FROZEN"


def test_unfreezing_an_unknown_agent_is_404(client: TestClient) -> None:
    assert problem(unfreeze_request(client, uuid.uuid4(), headers=OPERATOR), 404) == "NOT_FOUND"


@pytest.mark.parametrize(
    "changes",
    [
        {"agent_id": "00000000-0000-0000-0000-000000000000"},  # an extra field
        {"frozen_at": None},  # which freeze it was signed for is required
        {"frozen_at": "2026-12-09T12:00:00"},  # without a timezone
        {"frozen_at": "yesterday"},
    ],
)
def test_malformed_unfreeze_bodies_are_refused(
    client: TestClient, frozen: World, changes: dict[str, Any]
) -> None:
    body = {"signature": principal_signs(frozen), "frozen_at": "2026-12-09T12:00:00.000000Z"}
    body.update(changes)
    body = {key: value for key, value in body.items() if value is not None}
    response = client.post(f"/agents/{frozen.agent.id}/unfreeze", json=body)
    assert response.status_code == 422


def test_unfreeze_after_operator_already_did_is_409(
    client: TestClient, frozen: World, app_session: Session
) -> None:
    signature = principal_signs(frozen)
    unfreeze(app_session, frozen.agent.id, actor="cli", now=LATER)
    assert problem(unfreeze_request(client, frozen.agent.id, signature=signature), 409) == (
        "NOT_FROZEN"
    )


def principal_reads(
    client: TestClient, world: World, clock: Clock, *, at: dt.datetime | None = None
) -> httpx.Response:
    """The principal signs a read at `at`, by default the gateway's current time."""
    when = clock.now if at is None else at
    headers = sign_read_agent(world.agent.id, world.principal_keys.private_key, now=when)
    return client.get(f"/agents/{world.agent.id}", headers=headers)


def add_alert(session: Session, world: World, *, rule: str, freeze_id: uuid.UUID | None) -> Alert:
    row = Alert(
        id=uuid.uuid4(),
        agent_id=world.agent.id,
        rule=rule,
        severity="high",
        details={"subject": ""},
        freeze_id=freeze_id,
        created_at=NOW,  # all at the freeze's moment: only freeze_id may tell them apart
    )
    session.add(row)
    session.flush()
    return row


# --- reading, signed by the principal: what they see -------------------------------------


def test_principal_reads_an_active_agent(client: TestClient, world: World, clock: Clock) -> None:
    view = ok(principal_reads(client, world, clock))
    assert (view["status"], view["frozen_at"], view["freeze_alerts"]) == ("active", None, [])


def test_principal_reads_a_frozen_agent(client: TestClient, frozen: World, clock: Clock) -> None:
    view = ok(principal_reads(client, frozen, clock))
    assert (view["status"], view["frozen_at"]) == ("frozen", "2026-12-09T12:00:00Z")


def test_monitor_freeze_shows_its_alerts_and_the_principal_lifts_it(
    client: TestClient, world: World, clock: Clock
) -> None:
    """The whole human path: the monitor freezes, the principal reads why, then signs the
    unfreeze for exactly the freeze they were shown."""
    for _ in range(5):
        attack(client, world, clock)
    clock.now += dt.timedelta(minutes=5)

    view = ok(principal_reads(client, world, clock))
    assert view["status"] == "frozen"
    [alert] = view["freeze_alerts"]
    assert (alert["rule"], alert["severity"]) == ("repeated_denials", "high")
    assert alert["details"]["merchants"] == ["evil.example"]
    assert view["freeze_id"] is not None

    shown = dt.datetime.fromisoformat(view["frozen_at"])
    signature = sign_unfreeze(world.agent.id, shown, world.principal_keys.private_key)
    response = unfreeze_request(client, world.agent.id, signature=signature, frozen_at=shown)
    assert ok(response)["status"] == "active"


def test_only_the_alerts_of_the_current_freeze_are_shown(
    client: TestClient, frozen: World, clock: Clock, app_session: Session
) -> None:
    add_alert(app_session, frozen, rule="older_freeze", freeze_id=uuid.uuid4())
    add_alert(app_session, frozen, rule="no_freeze", freeze_id=None)
    add_alert(app_session, frozen, rule="velocity", freeze_id=frozen.agent.freeze_id)

    view = ok(principal_reads(client, frozen, clock))
    assert [a["rule"] for a in view["freeze_alerts"]] == ["velocity"]


def test_operator_sees_the_freeze_alerts_too(
    client: TestClient, frozen: World, app_session: Session
) -> None:
    add_alert(app_session, frozen, rule="velocity", freeze_id=frozen.agent.freeze_id)
    view = ok(client.get(f"/agents/{frozen.agent.id}", headers=OPERATOR))
    assert [a["rule"] for a in view["freeze_alerts"]] == ["velocity"]


def test_an_unfrozen_agent_shows_no_freeze_alerts(
    client: TestClient, frozen: World, clock: Clock, app_session: Session
) -> None:
    add_alert(app_session, frozen, rule="velocity", freeze_id=frozen.agent.freeze_id)
    view = ok(unfreeze_request(client, frozen.agent.id, headers=OPERATOR))
    assert view["freeze_alerts"] == []
    assert ok(principal_reads(client, frozen, clock))["freeze_alerts"] == []


# --- reading, signed by the principal: who may -------------------------------------------


def test_the_agent_cannot_read_with_its_own_key(
    client: TestClient, world: World, clock: Clock
) -> None:
    headers = sign_read_agent(world.agent.id, world.agent_keys.private_key, now=clock.now)
    assert problem(client.get(f"/agents/{world.agent.id}", headers=headers), 403) == (
        "BAD_SIGNATURE"
    )


def test_a_stranger_cannot_read(client: TestClient, world: World, clock: Clock) -> None:
    stranger = generate_keypair()
    headers = sign_read_agent(world.agent.id, stranger.private_key, now=clock.now)
    assert problem(client.get(f"/agents/{world.agent.id}", headers=headers), 403) == (
        "BAD_SIGNATURE"
    )


def test_a_signature_for_one_agent_does_not_read_another(
    client: TestClient, world: World, clock: Clock, app_session: Session
) -> None:
    """Same principal, second agent: the signature names the agent, so it cannot move."""
    other = Agent(
        principal_id=world.agent.principal_id,
        name="other",
        public_key=generate_keypair().public_key,
    )
    app_session.add(other)
    app_session.flush()
    headers = sign_read_agent(world.agent.id, world.principal_keys.private_key, now=clock.now)
    assert problem(client.get(f"/agents/{other.id}", headers=headers), 403) == "BAD_SIGNATURE"


def test_changing_signed_at_breaks_the_signature(
    client: TestClient, world: World, clock: Clock
) -> None:
    """An old signature cannot be refreshed by editing its time."""
    old = clock.now - dt.timedelta(minutes=10)
    headers = sign_read_agent(world.agent.id, world.principal_keys.private_key, now=old)
    headers[HEADER_SIGNED_AT] = sign_read_agent(
        world.agent.id, world.principal_keys.private_key, now=clock.now
    )[HEADER_SIGNED_AT]
    assert problem(client.get(f"/agents/{world.agent.id}", headers=headers), 403) == (
        "BAD_SIGNATURE"
    )


@pytest.mark.parametrize("offset", [61, -61, 3600])
def test_a_read_signed_outside_the_window_is_401(
    client: TestClient, world: World, clock: Clock, offset: int
) -> None:
    at = clock.now - dt.timedelta(seconds=offset)
    assert problem(principal_reads(client, world, clock, at=at), 401) == "STALE_TIMESTAMP"


@pytest.mark.parametrize("offset", [60, -60, 0])
def test_a_read_signed_inside_the_window_is_fine(
    client: TestClient, world: World, clock: Clock, offset: int
) -> None:
    ok(principal_reads(client, world, clock, at=clock.now - dt.timedelta(seconds=offset)))


@pytest.mark.parametrize(
    "signed_at", ["2026-12-09T12:30:00.000000Z", "2026-12-09 12:30:00Z", "2026-02-30T12:00:00Z"]
)
def test_a_malformed_signed_at_is_401(
    client: TestClient, world: World, clock: Clock, signed_at: str
) -> None:
    headers = sign_read_agent(world.agent.id, world.principal_keys.private_key, now=clock.now)
    headers[HEADER_SIGNED_AT] = signed_at
    assert problem(client.get(f"/agents/{world.agent.id}", headers=headers), 401) == "MALFORMED"


@pytest.mark.parametrize("missing", [HEADER_SIGNED_AT, HEADER_PRINCIPAL_SIGNATURE])
def test_half_a_signature_is_401(
    client: TestClient, world: World, clock: Clock, missing: str
) -> None:
    headers = sign_read_agent(world.agent.id, world.principal_keys.private_key, now=clock.now)
    del headers[missing]
    assert client.get(f"/agents/{world.agent.id}", headers=headers).status_code == 401


def test_an_oversized_signature_header_is_refused(
    client: TestClient, world: World, clock: Clock
) -> None:
    headers = sign_read_agent(world.agent.id, world.principal_keys.private_key, now=clock.now)
    headers[HEADER_PRINCIPAL_SIGNATURE] = "A" * 201
    assert client.get(f"/agents/{world.agent.id}", headers=headers).status_code == 422


def test_a_wrong_operator_token_is_refused_even_with_a_good_signature(
    client: TestClient, world: World, clock: Clock
) -> None:
    headers = sign_read_agent(world.agent.id, world.principal_keys.private_key, now=clock.now)
    headers["Authorization"] = "Bearer x"
    assert client.get(f"/agents/{world.agent.id}", headers=headers).status_code == 403


def test_reading_an_unknown_agent_with_a_signature_is_404(
    client: TestClient, world: World, clock: Clock
) -> None:
    unknown = uuid.uuid4()
    headers = sign_read_agent(unknown, world.principal_keys.private_key, now=clock.now)
    assert problem(client.get(f"/agents/{unknown}", headers=headers), 404) == "NOT_FOUND"


def test_unfreeze_still_binds_to_the_freeze_shown(
    client: TestClient, frozen: World, clock: Clock
) -> None:
    """A read signature is not an unfreeze signature, and vice versa."""
    read = sign_read_agent(frozen.agent.id, frozen.principal_keys.private_key, now=LATER)
    response = unfreeze_request(client, frozen.agent.id, signature=read[HEADER_PRINCIPAL_SIGNATURE])
    assert problem(response, 403) == "BAD_SIGNATURE"
    unfreeze = sign_unfreeze(frozen.agent.id, NOW, frozen.principal_keys.private_key)
    headers = {HEADER_SIGNED_AT: read[HEADER_SIGNED_AT], HEADER_PRINCIPAL_SIGNATURE: unfreeze}
    assert problem(client.get(f"/agents/{frozen.agent.id}", headers=headers), 403) == (
        "BAD_SIGNATURE"
    )
