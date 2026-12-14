import datetime as dt
import uuid
from dataclasses import dataclass
from typing import Any

import pytest
from sqlalchemy.orm import Session

from agentguard.core.crypto import KeyPair, generate_keypair, sign
from agentguard.db.models import Agent, Delegation, Principal
from agentguard.delegation.schema import DelegationPayload
from agentguard.delegation.service import (
    DelegationError,
    Problem,
    issue,
    revoke,
    sign_delegation,
    verify_delegation,
)

pytestmark = pytest.mark.db

START = dt.datetime(2026, 11, 1, 9, 0, 0, tzinfo=dt.UTC)
END = dt.datetime(2026, 12, 1, 9, 0, 0, tzinfo=dt.UTC)
DURING = dt.datetime(2026, 11, 15, 12, 0, 0, tzinfo=dt.UTC)
BEFORE = START - dt.timedelta(days=1)


@dataclass
class World:
    """A principal with its keys and one agent it owns."""

    session: Session
    principal: Principal
    principal_keys: KeyPair
    agent: Agent

    def payload(self, **overrides: Any) -> DelegationPayload:
        fields: dict[str, Any] = {
            "principal_id": self.principal.id,
            "agent_id": self.agent.id,
            "agent_public_key": self.agent.public_key,
            "spend_cap_minor": 50_000,
            "currency": "USD",
            "period": "month",
            "merchant_allowlist": ["rail.example"],
            "purpose": "travel",
            "approval_threshold_minor": 10_000,
            "not_before": START,
            "expires_at": END,
        }
        fields.update(overrides)
        return DelegationPayload(**fields)

    def issue(self, **overrides: Any) -> Delegation:
        payload = self.payload(**overrides)
        signature = sign_delegation(payload, self.principal_keys.private_key)
        return issue(self.session, payload, signature, now=BEFORE)


def add_principal(session: Session) -> tuple[Principal, KeyPair]:
    keys = generate_keypair()
    principal = Principal(name="Acme Ltd", public_key=keys.public_key)
    session.add(principal)
    session.flush()
    return principal, keys


def add_agent(session: Session, principal: Principal) -> Agent:
    agent = Agent(
        principal_id=principal.id, name="travel-bot", public_key=generate_keypair().public_key
    )
    session.add(agent)
    session.flush()
    return agent


@pytest.fixture
def world(db_session: Session) -> World:
    principal, keys = add_principal(db_session)
    return World(db_session, principal, keys, add_agent(db_session, principal))


def problem_of(excinfo: pytest.ExceptionInfo[DelegationError]) -> Problem:
    return excinfo.value.problem


# --- issue ---------------------------------------------------------------------


def test_issue_stores_signed_payload_and_copies_columns(world: World) -> None:
    payload = world.payload()
    signature = sign_delegation(payload, world.principal_keys.private_key)
    row = issue(world.session, payload, signature, now=BEFORE)

    assert row.payload_json.encode("utf-8") == payload.canonical_bytes()
    assert row.signature == signature
    assert row.agent_id == world.agent.id
    assert row.spend_cap_minor == 50_000
    assert row.merchant_allowlist == ["rail.example"]
    assert row.nonce == payload.nonce
    assert row.revoked_at is None


def test_issue_rejects_signature_from_wrong_key(world: World) -> None:
    payload = world.payload()
    forged = sign_delegation(payload, generate_keypair().private_key)
    with pytest.raises(DelegationError) as excinfo:
        issue(world.session, payload, forged, now=BEFORE)
    assert problem_of(excinfo) == Problem.BAD_SIGNATURE


def test_issue_rejects_signature_for_different_payload(world: World) -> None:
    small = world.payload(spend_cap_minor=1_000, approval_threshold_minor=0)
    signature = sign_delegation(small, world.principal_keys.private_key)
    big = world.payload(spend_cap_minor=5_000_000, nonce=small.nonce)
    with pytest.raises(DelegationError) as excinfo:
        issue(world.session, big, signature, now=BEFORE)
    assert problem_of(excinfo) == Problem.BAD_SIGNATURE


def test_issue_rejects_unknown_principal(world: World) -> None:
    payload = world.payload(principal_id=uuid.uuid4())
    with pytest.raises(DelegationError) as excinfo:
        issue(world.session, payload, sign_delegation(payload, world.principal_keys.private_key))
    assert problem_of(excinfo) == Problem.PRINCIPAL_NOT_FOUND


def test_issue_rejects_unknown_agent(world: World) -> None:
    payload = world.payload(agent_id=uuid.uuid4())
    with pytest.raises(DelegationError) as excinfo:
        issue(world.session, payload, sign_delegation(payload, world.principal_keys.private_key))
    assert problem_of(excinfo) == Problem.AGENT_NOT_FOUND


def test_issue_rejects_agent_owned_by_someone_else(world: World) -> None:
    other_principal, _ = add_principal(world.session)
    other_agent = add_agent(world.session, other_principal)
    payload = world.payload(agent_id=other_agent.id, agent_public_key=other_agent.public_key)
    with pytest.raises(DelegationError) as excinfo:
        issue(world.session, payload, sign_delegation(payload, world.principal_keys.private_key))
    assert problem_of(excinfo) == Problem.AGENT_NOT_OWNED_BY_PRINCIPAL


def test_issue_rejects_wrong_agent_key(world: World) -> None:
    payload = world.payload(agent_public_key=generate_keypair().public_key)
    with pytest.raises(DelegationError) as excinfo:
        issue(world.session, payload, sign_delegation(payload, world.principal_keys.private_key))
    assert problem_of(excinfo) == Problem.AGENT_KEY_MISMATCH


def test_issue_rejects_already_expired(world: World) -> None:
    payload = world.payload()
    signature = sign_delegation(payload, world.principal_keys.private_key)
    with pytest.raises(DelegationError) as excinfo:
        issue(world.session, payload, signature, now=END)
    assert problem_of(excinfo) == Problem.EXPIRED


def test_issue_rejects_same_delegation_twice(world: World) -> None:
    payload = world.payload()
    signature = sign_delegation(payload, world.principal_keys.private_key)
    issue(world.session, payload, signature, now=BEFORE)
    with pytest.raises(DelegationError) as excinfo:
        issue(world.session, payload, signature, now=BEFORE)
    assert problem_of(excinfo) == Problem.DUPLICATE


def test_issue_allows_future_start(world: World) -> None:
    assert world.issue().not_before > BEFORE


# --- verify: the required cases --------------------------------------------------


def test_valid_delegation_verifies(world: World) -> None:
    row = world.issue()
    result = verify_delegation(world.session, row.id, now=DURING)
    assert result.ok
    assert result.problem is None
    assert result.payload is not None
    assert result.payload.spend_cap_minor == 50_000


def test_tampered_payload_fails(world: World) -> None:
    row = world.issue()
    row.payload_json = row.payload_json.replace(
        '"spend_cap_minor":50000', '"spend_cap_minor":5000000'
    )
    world.session.flush()
    assert verify_delegation(world.session, row.id, now=DURING).problem == Problem.BAD_SIGNATURE


def test_wrong_signer_fails(world: World) -> None:
    row = world.issue()
    row.signature = sign(generate_keypair().private_key, row.payload_json.encode("utf-8"))
    world.session.flush()
    assert verify_delegation(world.session, row.id, now=DURING).problem == Problem.BAD_SIGNATURE


def test_principal_key_change_invalidates_old_signatures(world: World) -> None:
    row = world.issue()
    world.principal.public_key = generate_keypair().public_key
    world.session.flush()
    assert verify_delegation(world.session, row.id, now=DURING).problem == Problem.BAD_SIGNATURE


@pytest.mark.parametrize(
    ("now", "expected"),
    [
        (START - dt.timedelta(seconds=1), Problem.NOT_YET_VALID),
        (START, None),
        (END - dt.timedelta(seconds=1), None),
        (END, Problem.EXPIRED),
        (END + dt.timedelta(days=30), Problem.EXPIRED),
    ],
    ids=["1s-before-start", "at-start", "1s-before-end", "at-end", "long-after-end"],
)
def test_time_window(world: World, now: dt.datetime, expected: Problem | None) -> None:
    row = world.issue()
    assert verify_delegation(world.session, row.id, now=now).problem == expected


def test_revoked_fails(world: World) -> None:
    row = world.issue()
    revoke(world.session, row.id, actor="cli", now=DURING)
    assert verify_delegation(world.session, row.id, now=DURING).problem == Problem.REVOKED


# --- verify: further tampering and edge cases -------------------------------------


def test_tampered_column_fails(world: World) -> None:
    # The signed payload is intact, but the copied column used for queries was changed.
    row = world.issue()
    row.spend_cap_minor = 5_000_000
    world.session.flush()
    assert verify_delegation(world.session, row.id, now=DURING).problem == Problem.PAYLOAD_MISMATCH


def test_validly_signed_garbage_fails(world: World) -> None:
    row = world.issue()
    row.payload_json = '{"hello":"world"}'
    row.signature = sign(world.principal_keys.private_key, row.payload_json.encode("utf-8"))
    world.session.flush()
    assert verify_delegation(world.session, row.id, now=DURING).problem == Problem.MALFORMED_PAYLOAD


def test_agent_key_change_invalidates_delegation(world: World) -> None:
    row = world.issue()
    world.agent.public_key = generate_keypair().public_key
    world.session.flush()
    result = verify_delegation(world.session, row.id, now=DURING)
    assert result.problem == Problem.AGENT_KEY_MISMATCH


def test_unknown_delegation_not_found(world: World) -> None:
    assert verify_delegation(world.session, uuid.uuid4()).problem == Problem.NOT_FOUND


def test_failed_result_carries_no_payload(world: World) -> None:
    row = world.issue()
    result = verify_delegation(world.session, row.id, now=END)
    assert not result.ok
    assert result.payload is None


# --- revoke ----------------------------------------------------------------------


def test_revoke_records_time_and_keeps_row(world: World) -> None:
    row = world.issue()
    revoked = revoke(world.session, row.id, actor="cli", now=DURING)
    assert revoked.revoked_at == DURING
    assert world.session.get(Delegation, row.id) is not None


def test_revoke_twice_is_an_error(world: World) -> None:
    row = world.issue()
    revoke(world.session, row.id, actor="cli", now=DURING)
    with pytest.raises(DelegationError) as excinfo:
        revoke(world.session, row.id, actor="cli", now=DURING)
    assert problem_of(excinfo) == Problem.REVOKED


def test_revoke_unknown_delegation(world: World) -> None:
    with pytest.raises(DelegationError) as excinfo:
        revoke(world.session, uuid.uuid4(), actor="cli")
    assert problem_of(excinfo) == Problem.NOT_FOUND
