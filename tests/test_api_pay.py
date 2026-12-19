"""POST /actions/pay: every decision, what gets paid, and what gets recorded."""

import datetime as dt
import json
import uuid
from collections.abc import Iterator
from typing import Any

import httpx
import pytest
from fastapi.testclient import TestClient
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from agentguard.core.crypto import generate_keypair
from agentguard.core.hashchain import verify_chain
from agentguard.core.request_signing import sign_request
from agentguard.db.models import ActionRequest, Agent, AuditLogEntry, Delegation, Principal
from agentguard.db.session import get_session
from agentguard.delegation.schema import DelegationPayload
from agentguard.delegation.service import issue, revoke, sign_delegation
from agentguard.gateway.actions import get_payment_adapter
from agentguard.gateway.agent_auth import utc_now
from agentguard.gateway.app import app
from agentguard.payments.base import PaymentResult
from agentguard.payments.mock import MockPaymentAdapter
from tests.conftest import audit_events

pytestmark = pytest.mark.db

UTC = dt.UTC
NOW = dt.datetime(2026, 12, 9, 12, 0, 0, tzinfo=UTC)  # a Wednesday
WEEK_START = dt.datetime(2026, 12, 7, tzinfo=UTC)  # the Monday before


class Clock:
    def __init__(self) -> None:
        self.now = NOW


class World:
    """A principal, their agent, and one delegation: 100.00 USD a week for travel on
    trains.example and declines.example, with approval needed above 50.00."""

    def __init__(self, session: Session, agent_status: str = "active") -> None:
        self.session = session
        self.principal_keys = generate_keypair()
        self.agent_keys = generate_keypair()
        principal = Principal(name="Asha", public_key=self.principal_keys.public_key)
        session.add(principal)
        session.flush()
        self.agent = Agent(
            principal_id=principal.id, name="booker", public_key=self.agent_keys.public_key
        )
        self.agent.status = agent_status
        self.agent.frozen_at = NOW if agent_status == "frozen" else None
        session.add(self.agent)
        session.flush()
        self.delegation = self.grant()

    def grant(self, **changes: Any) -> Delegation:
        fields: dict[str, Any] = {
            "principal_id": self.agent.principal_id,
            "agent_id": self.agent.id,
            "agent_public_key": self.agent.public_key,
            "spend_cap_minor": 10_000,
            "currency": "USD",
            "period": "week",
            "merchant_allowlist": ["trains.example", "declines.example"],
            "purpose": "travel",
            "approval_threshold_minor": 5_000,
            "not_before": NOW - dt.timedelta(days=1),
            "expires_at": NOW + dt.timedelta(days=30),
        }
        payload = DelegationPayload(**(fields | changes))
        signature = sign_delegation(payload, self.principal_keys.private_key)
        return issue(self.session, payload, signature, now=NOW)


class BrokenAdapter:
    """A provider that can't be reached: the outcome of every payment is unknown."""

    def authorize(
        self, *, merchant: str, amount_minor: int, currency: str, ref: str
    ) -> PaymentResult:
        raise ConnectionError("provider timed out")

    def capture(self, ref: str) -> PaymentResult:
        raise ConnectionError("provider timed out")

    def release(self, ref: str) -> None:
        raise ConnectionError("provider timed out")


@pytest.fixture
def clock() -> Clock:
    return Clock()


@pytest.fixture
def adapter() -> MockPaymentAdapter:
    return MockPaymentAdapter(decline_merchants=frozenset({"declines.example"}))


@pytest.fixture
def client(app_session: Session, clock: Clock, adapter: MockPaymentAdapter) -> Iterator[TestClient]:
    app.dependency_overrides[get_session] = lambda: app_session
    app.dependency_overrides[utc_now] = lambda: clock.now
    app.dependency_overrides[get_payment_adapter] = lambda: adapter
    yield TestClient(app)
    app.dependency_overrides.clear()


@pytest.fixture
def world(app_session: Session) -> World:
    return World(app_session)


def pay(
    client: TestClient,
    world: World,
    clock: Clock,
    raw: bytes | None = None,
    delegation: Delegation | None = None,
    **fields: Any,
) -> httpx.Response:
    """Sign a payment request as the world's agent and send it."""
    body = {
        "delegation_id": str((delegation or world.delegation).id),
        "merchant": "trains.example",
        "amount_minor": 2_000,
        "currency": "USD",
        "purpose": "travel",
    } | fields
    content = json.dumps(body).encode() if raw is None else raw
    headers = sign_request(
        world.agent.id,
        world.agent_keys.private_key,
        "POST",
        "/actions/pay",
        content,
        now=clock.now,
    )
    return client.post("/actions/pay", content=content, headers=headers)


def decided(response: httpx.Response) -> dict[str, Any]:
    assert response.status_code == 200, response.text
    result: dict[str, Any] = response.json()
    return result


def stored(session: Session, response: httpx.Response) -> ActionRequest:
    row = session.get(ActionRequest, uuid.UUID(response.json()["id"]))
    assert row is not None
    session.refresh(row)
    return row


def count_requests(session: Session) -> int:
    return session.scalar(select(func.count()).select_from(ActionRequest)) or 0


# --- allowed -----------------------------------------------------------------------------


def test_allowed_payment_is_executed_and_recorded(
    client: TestClient,
    world: World,
    clock: Clock,
    adapter: MockPaymentAdapter,
    app_session: Session,
) -> None:
    response = pay(client, world, clock)
    result = decided(response)
    assert result["status"] == "executed"
    assert result["reason"] == "OK"
    assert result["payment_reference"].startswith("mock_")

    [payment] = adapter.payments
    assert (payment.merchant, payment.amount_minor, payment.currency) == (
        "trains.example",
        2_000,
        "USD",
    )
    assert payment.ref == result["id"]  # the request id is the idempotency key
    assert payment.state == "captured"  # held, then taken

    row = stored(app_session, response)
    assert row.status == "executed"
    assert row.decision_reason == "OK"
    assert row.payment_ref == result["payment_reference"]
    assert row.delegation_id == world.delegation.id
    assert row.agent_id == world.agent.id
    assert row.created_at == NOW


def test_payment_up_to_the_cap_is_allowed(client: TestClient, world: World, clock: Clock) -> None:
    for _ in range(2):
        assert decided(pay(client, world, clock, amount_minor=5_000))["status"] == "executed"


# --- denied ------------------------------------------------------------------------------


def test_over_cap_is_denied_and_not_paid(
    client: TestClient,
    world: World,
    clock: Clock,
    adapter: MockPaymentAdapter,
    app_session: Session,
) -> None:
    for _ in range(2):
        pay(client, world, clock, amount_minor=4_000)
    response = pay(client, world, clock, amount_minor=2_001)  # 8,000 + 2,001 > 10,000
    result = decided(response)
    assert (result["status"], result["reason"]) == ("denied", "OVER_CAP")
    assert result["detail"] == "amount 2001 exceeds remaining 2000"
    assert result["payment_reference"] is None
    assert len(adapter.payments) == 2
    assert stored(app_session, response).status == "denied"


@pytest.mark.parametrize(
    ("fields", "reason"),
    [
        ({"merchant": "shady.example"}, "MERCHANT_NOT_ALLOWED"),
        ({"purpose": "meals"}, "PURPOSE_MISMATCH"),
        ({"currency": "EUR"}, "CURRENCY_MISMATCH"),
    ],
)
def test_request_outside_the_delegation_is_denied_and_recorded(
    client: TestClient,
    world: World,
    clock: Clock,
    adapter: MockPaymentAdapter,
    app_session: Session,
    fields: dict[str, Any],
    reason: str,
) -> None:
    response = pay(client, world, clock, **fields)
    assert (decided(response)["status"], decided(response)["reason"]) == ("denied", reason)
    row = stored(app_session, response)
    assert (row.status, row.decision_reason) == ("denied", reason)
    assert adapter.payments == []


def test_frozen_agent_is_denied_and_recorded(
    client: TestClient, clock: Clock, adapter: MockPaymentAdapter, app_session: Session
) -> None:
    frozen = World(app_session, agent_status="frozen")
    response = pay(client, frozen, clock)
    assert decided(response)["reason"] == "AGENT_FROZEN"
    assert stored(app_session, response).status == "denied"
    assert adapter.payments == []


# --- invalid delegations -----------------------------------------------------------------


def test_unknown_delegation_is_denied_and_recorded_without_one(
    client: TestClient, world: World, clock: Clock, app_session: Session
) -> None:
    response = pay(client, world, clock, delegation_id=str(uuid.uuid4()))
    result = decided(response)
    assert (result["status"], result["reason"], result["detail"]) == (
        "denied",
        "DELEGATION_INVALID",
        "NOT_FOUND",
    )
    assert stored(app_session, response).delegation_id is None


def test_another_agents_delegation_counts_as_not_found(
    client: TestClient,
    world: World,
    clock: Clock,
    app_session: Session,
    adapter: MockPaymentAdapter,
) -> None:
    someone_else = World(app_session)
    response = pay(client, world, clock, delegation=someone_else.delegation)
    assert decided(response)["detail"] == "NOT_FOUND"
    assert stored(app_session, response).delegation_id is None
    assert adapter.payments == []


def test_revoked_delegation_is_denied(
    client: TestClient, world: World, clock: Clock, app_session: Session
) -> None:
    revoke(app_session, world.delegation.id, actor="cli", now=NOW)
    response = pay(client, world, clock)
    result = decided(response)
    assert (result["reason"], result["detail"]) == ("DELEGATION_INVALID", "REVOKED")
    # The delegation exists and is this agent's, so the attempt is linked to it.
    assert stored(app_session, response).delegation_id == world.delegation.id


def test_expired_delegation_is_denied(client: TestClient, world: World, clock: Clock) -> None:
    clock.now = NOW + dt.timedelta(days=30)
    assert decided(pay(client, world, clock))["detail"] == "EXPIRED"


def test_not_yet_valid_delegation_is_denied(client: TestClient, world: World, clock: Clock) -> None:
    later = world.grant(not_before=NOW + dt.timedelta(hours=1))
    assert decided(pay(client, world, clock, delegation=later))["detail"] == "NOT_YET_VALID"


# --- approval ----------------------------------------------------------------------------


def test_above_threshold_waits_for_approval_and_is_not_paid(
    client: TestClient,
    world: World,
    clock: Clock,
    adapter: MockPaymentAdapter,
    app_session: Session,
) -> None:
    response = pay(client, world, clock, amount_minor=5_001)
    assert response.status_code == 202, response.text  # accepted, not yet decided
    result = response.json()
    assert (result["status"], result["reason"]) == ("pending_approval", "NEEDS_APPROVAL")
    assert stored(app_session, response).status == "pending_approval"
    assert adapter.payments == []


def test_pending_approval_counts_toward_the_cap(
    client: TestClient, world: World, clock: Clock
) -> None:
    # If it didn't, approving it later could take the delegation over its cap.
    pay(client, world, clock, amount_minor=6_000)
    assert decided(pay(client, world, clock, amount_minor=4_001))["reason"] == "OVER_CAP"
    assert decided(pay(client, world, clock, amount_minor=4_000))["status"] == "executed"


def test_expired_pending_request_stops_reserving_the_cap(
    client: TestClient, world: World, clock: Clock
) -> None:
    # Nobody approved it in time, so it can never be paid: it must not block other spending,
    # even before the expiry sweep has marked it rejected.
    pay(client, world, clock, amount_minor=6_000)
    clock.now = NOW + dt.timedelta(minutes=14, seconds=59)
    assert decided(pay(client, world, clock, amount_minor=4_001))["reason"] == "OVER_CAP"
    clock.now = NOW + dt.timedelta(minutes=15)
    assert decided(pay(client, world, clock, amount_minor=4_001))["status"] == "executed"


# --- payment outcomes --------------------------------------------------------------------


def test_declined_payment_is_failed_and_frees_the_cap(
    client: TestClient, world: World, clock: Clock, app_session: Session
) -> None:
    response = pay(client, world, clock, merchant="declines.example", amount_minor=5_000)
    result = decided(response)
    assert (result["status"], result["reason"]) == ("failed", "OK")
    assert result["detail"] == "declined by mock"
    assert result["payment_reference"].startswith("mock_")
    assert stored(app_session, response).payment_ref == result["payment_reference"]
    # Nothing was spent, so the whole cap is still there.
    for _ in range(2):
        assert decided(pay(client, world, clock, amount_minor=5_000))["status"] == "executed"


def test_unknown_payment_outcome_leaves_the_request_allowed(
    client: TestClient, world: World, clock: Clock, app_session: Session
) -> None:
    app.dependency_overrides[get_payment_adapter] = BrokenAdapter
    response = pay(client, world, clock, amount_minor=5_000)
    assert response.status_code == 502
    detail = response.json()["detail"]
    assert detail["status"] == "allowed"
    assert detail["detail"] == "payment outcome unknown"
    row = app_session.get(ActionRequest, uuid.UUID(detail["id"]))
    assert row is not None
    assert (row.status, row.payment_ref) == ("allowed", None)
    # It may have been paid, so it still counts toward the cap.
    assert decided(pay(client, world, clock, amount_minor=5_001))["reason"] == "OVER_CAP"


class CaptureTimesOut(MockPaymentAdapter):
    """The hold goes through, then the provider stops answering before the capture."""

    def capture(self, ref: str) -> PaymentResult:
        raise ConnectionError("provider timed out")


def test_capture_timeout_after_a_hold_is_an_unknown_outcome(
    client: TestClient, world: World, clock: Clock, app_session: Session
) -> None:
    adapter = CaptureTimesOut()
    app.dependency_overrides[get_payment_adapter] = lambda: adapter
    response = pay(client, world, clock, amount_minor=5_000)
    assert response.status_code == 502
    detail = response.json()["detail"]
    assert (detail["status"], detail["detail"]) == ("allowed", "payment outcome unknown")
    assert [p.state for p in adapter.payments] == ["held"]  # held, never taken or dropped
    row = app_session.get(ActionRequest, uuid.UUID(detail["id"]))
    assert row is not None
    assert (row.status, row.payment_ref) == ("allowed", None)
    assert [event for event, _, _ in action_events(app_session)] == [
        "action.decided",
        "action.outcome_unknown",
    ]


# --- spending periods --------------------------------------------------------------------


def add_executed(
    session: Session,
    world: World,
    amount_minor: int,
    at: dt.datetime,
    status: str = "executed",
) -> None:
    row = ActionRequest(
        agent_id=world.agent.id,
        delegation_id=world.delegation.id,
        merchant="trains.example",
        amount_minor=amount_minor,
        currency="USD",
        purpose="travel",
        status="allowed",
        decision_reason="OK",
        created_at=at,
    )
    session.add(row)
    session.flush()
    row.status = status
    row.payment_ref = "mock_earlier"
    session.flush()


def test_cancelled_request_does_not_count_toward_the_cap(
    client: TestClient, world: World, clock: Clock, app_session: Session
) -> None:
    """The hold was released, so no money moved: the whole cap is still there."""
    add_executed(app_session, world, 9_000, WEEK_START, status="cancelled")
    for _ in range(2):  # 2 x 5,000 (the approval threshold) = the whole 10,000 cap
        assert decided(pay(client, world, clock, amount_minor=5_000))["status"] == "executed"


def test_spending_last_week_does_not_count(
    client: TestClient, world: World, clock: Clock, app_session: Session
) -> None:
    add_executed(app_session, world, 9_000, WEEK_START - dt.timedelta(seconds=1))
    assert decided(pay(client, world, clock, amount_minor=5_000))["status"] == "executed"


def test_spending_this_week_counts_from_its_first_moment(
    client: TestClient, world: World, clock: Clock, app_session: Session
) -> None:
    add_executed(app_session, world, 9_000, WEEK_START)
    assert decided(pay(client, world, clock, amount_minor=1_001))["reason"] == "OVER_CAP"


def test_cap_resets_when_a_new_week_starts(client: TestClient, world: World, clock: Clock) -> None:
    for _ in range(2):
        pay(client, world, clock, amount_minor=5_000)
    assert decided(pay(client, world, clock, amount_minor=1))["reason"] == "OVER_CAP"
    clock.now = WEEK_START + dt.timedelta(days=7)
    assert decided(pay(client, world, clock, amount_minor=5_000))["status"] == "executed"


def test_spend_is_counted_per_delegation(client: TestClient, world: World, clock: Clock) -> None:
    second = world.grant()
    for _ in range(2):
        pay(client, world, clock, amount_minor=5_000)
    result = decided(pay(client, world, clock, delegation=second, amount_minor=5_000))
    assert result["status"] == "executed"


# --- refused before any decision ---------------------------------------------------------


@pytest.mark.parametrize(
    "raw",
    [
        b"not json",
        b"[]",
        b'{"merchant": "trains.example"}',
    ],
    ids=["not json", "not an object", "missing fields"],
)
def test_malformed_body_is_refused_and_not_recorded(
    client: TestClient, world: World, clock: Clock, app_session: Session, raw: bytes
) -> None:
    assert pay(client, world, clock, raw=raw).status_code == 422
    assert count_requests(app_session) == 0


@pytest.mark.parametrize(
    "fields",
    [
        {"amount_minor": 20.0},
        {"amount_minor": "2000"},
        {"amount_minor": True},
        {"amount_minor": 0},
        {"amount_minor": -1},
        {"amount_minor": 2**63},
        {"currency": "usd"},
        {"merchant": "Trains.Example"},
        {"purpose": "Travel!"},
        {"delegation_id": "not-a-uuid"},
        {"extra": "field"},
    ],
)
def test_invalid_field_is_refused_and_not_recorded(
    client: TestClient, world: World, clock: Clock, app_session: Session, fields: dict[str, Any]
) -> None:
    response = pay(client, world, clock, **fields)
    assert response.status_code == 422, response.text
    assert count_requests(app_session) == 0


def test_unsigned_request_is_refused_and_not_recorded(
    client: TestClient, world: World, app_session: Session
) -> None:
    response = client.post("/actions/pay", json={"delegation_id": str(world.delegation.id)})
    assert response.status_code == 401
    assert count_requests(app_session) == 0


def test_replayed_payment_is_refused_and_pays_once(
    client: TestClient, world: World, clock: Clock, adapter: MockPaymentAdapter
) -> None:
    content = json.dumps(
        {
            "delegation_id": str(world.delegation.id),
            "merchant": "trains.example",
            "amount_minor": 2_000,
            "currency": "USD",
            "purpose": "travel",
        }
    ).encode()
    headers = sign_request(
        world.agent.id, world.agent_keys.private_key, "POST", "/actions/pay", content, now=NOW
    )
    assert client.post("/actions/pay", content=content, headers=headers).status_code == 200
    replay = client.post("/actions/pay", content=content, headers=headers)
    assert replay.status_code == 401
    assert replay.json()["detail"]["problem"] == "REPLAY"
    assert len(adapter.payments) == 1


# --- audit log ---------------------------------------------------------------------------


def action_events(session: Session) -> list[tuple[str, str, dict[str, Any]]]:
    return audit_events(session, prefix="action.")


def test_executed_payment_logs_decision_then_outcome(
    client: TestClient, world: World, clock: Clock, app_session: Session
) -> None:
    result = decided(pay(client, world, clock))
    agent = f"agent:{world.agent.id}"
    assert action_events(app_session) == [
        (
            "action.decided",
            agent,
            {
                "action_id": result["id"],
                "agent_id": str(world.agent.id),
                "delegation_id": str(world.delegation.id),
                "merchant": "trains.example",
                "amount_minor": 2_000,
                "currency": "USD",
                "purpose": "travel",
                "status": "allowed",
                "reason": "OK",
            },
        ),
        (
            "action.executed",
            "gateway",
            {"action_id": result["id"], "payment_ref": result["payment_reference"]},
        ),
    ]
    app_session.expire_all()
    rows = app_session.scalars(select(AuditLogEntry).order_by(AuditLogEntry.seq))
    assert verify_chain(row.to_entry() for row in rows).ok


@pytest.mark.parametrize(
    ("fields", "status", "reason"),
    [
        ({"amount_minor": 10_001}, "denied", "OVER_CAP"),
        ({"merchant": "evil.example"}, "denied", "MERCHANT_NOT_ALLOWED"),
        ({"amount_minor": 5_001}, "pending_approval", "NEEDS_APPROVAL"),
    ],
)
def test_unpaid_decision_is_logged_alone(
    client: TestClient,
    world: World,
    clock: Clock,
    app_session: Session,
    fields: dict[str, Any],
    status: str,
    reason: str,
) -> None:
    pay(client, world, clock, **fields)
    [(event, _, payload)] = action_events(app_session)
    assert event == "action.decided"
    assert (payload["status"], payload["reason"]) == (status, reason)


def test_unknown_delegation_is_logged_without_one(
    client: TestClient, world: World, clock: Clock, app_session: Session
) -> None:
    pay(client, world, clock, delegation_id=str(uuid.uuid4()))
    [(_, _, payload)] = action_events(app_session)
    assert payload["delegation_id"] is None
    assert payload["reason"] == "DELEGATION_INVALID"


def test_declined_payment_logs_failure(
    client: TestClient, world: World, clock: Clock, app_session: Session
) -> None:
    result = decided(pay(client, world, clock, merchant="declines.example"))
    assert [event for event, _, _ in action_events(app_session)] == [
        "action.decided",
        "action.failed",
    ]
    assert action_events(app_session)[1][2]["payment_ref"] == result["payment_reference"]


def test_unknown_outcome_is_logged(
    client: TestClient, world: World, clock: Clock, app_session: Session
) -> None:
    app.dependency_overrides[get_payment_adapter] = BrokenAdapter
    response = pay(client, world, clock)
    assert response.status_code == 502
    events = action_events(app_session)
    assert [event for event, _, _ in events] == ["action.decided", "action.outcome_unknown"]
    assert events[1] == (
        "action.outcome_unknown",
        "gateway",
        {"action_id": response.json()["detail"]["id"]},
    )


def test_refused_requests_are_not_logged(
    client: TestClient, world: World, clock: Clock, app_session: Session
) -> None:
    """Anyone can send unsigned or forged requests: logging them would let anyone fill the log.

    A malformed body from the real agent is refused before any decision, so it is not
    logged either (as it is not recorded in action_requests).
    """
    before = audit_events(app_session)
    assert client.post("/actions/pay", json={}).status_code == 401  # unsigned
    content = b'{"merchant":"trains.example"}'
    forged = sign_request(
        world.agent.id, generate_keypair().private_key, "POST", "/actions/pay", content, now=NOW
    )
    assert client.post("/actions/pay", content=content, headers=forged).status_code == 401
    assert pay(client, world, clock, raw=b"not json").status_code == 422
    assert audit_events(app_session) == before


def test_replay_is_not_logged_twice(
    client: TestClient, world: World, clock: Clock, app_session: Session
) -> None:
    content = json.dumps(
        {
            "delegation_id": str(world.delegation.id),
            "merchant": "trains.example",
            "amount_minor": 2_000,
            "currency": "USD",
            "purpose": "travel",
        }
    ).encode()
    headers = sign_request(
        world.agent.id, world.agent_keys.private_key, "POST", "/actions/pay", content, now=NOW
    )
    client.post("/actions/pay", content=content, headers=headers)
    client.post("/actions/pay", content=content, headers=headers)
    assert [event for event, _, _ in action_events(app_session)] == [
        "action.decided",
        "action.executed",
    ]
