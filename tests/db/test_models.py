import datetime as dt
import uuid
from typing import Any

import pytest
from sqlalchemy import select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from agentguard.core.crypto import KeyPair, generate_keypair, sign, verify
from agentguard.db.models import Agent, Delegation, Principal
from agentguard.delegation.schema import DelegationPayload

pytestmark = pytest.mark.db

START = dt.datetime(2026, 11, 1, 9, 0, 0, tzinfo=dt.UTC)
END = dt.datetime(2026, 12, 1, 9, 0, 0, tzinfo=dt.UTC)


def add_principal(session: Session, keys: KeyPair | None = None) -> tuple[Principal, KeyPair]:
    keys = keys or generate_keypair()
    principal = Principal(name="Acme Ltd", public_key=keys.public_key)
    session.add(principal)
    session.flush()
    return principal, keys


def add_agent(session: Session, principal: Principal, **overrides: Any) -> Agent:
    agent = Agent(
        principal_id=principal.id, name="travel-bot", public_key=generate_keypair().public_key
    )
    for key, value in overrides.items():
        setattr(agent, key, value)
    session.add(agent)
    session.flush()
    return agent


def build_delegation(
    principal: Principal, principal_keys: KeyPair, agent: Agent, **overrides: Any
) -> Delegation:
    """A correctly signed delegation row; `overrides` then change individual columns."""
    payload = DelegationPayload(
        principal_id=principal.id,
        agent_id=agent.id,
        agent_public_key=agent.public_key,
        spend_cap_minor=50_000,
        currency="USD",
        period="month",
        merchant_allowlist=["rail.example"],
        purpose="travel",
        approval_threshold_minor=10_000,
        not_before=START,
        expires_at=END,
    )
    signed_bytes = payload.canonical_bytes()
    row = Delegation(
        principal_id=principal.id,
        agent_id=agent.id,
        payload_json=signed_bytes.decode("utf-8"),
        signature=sign(principal_keys.private_key, signed_bytes),
        nonce=payload.nonce,
        spend_cap_minor=payload.spend_cap_minor,
        currency=payload.currency,
        period=payload.period,
        merchant_allowlist=payload.merchant_allowlist,
        purpose=payload.purpose,
        approval_threshold_minor=payload.approval_threshold_minor,
        not_before=payload.not_before,
        expires_at=payload.expires_at,
    )
    for key, value in overrides.items():
        setattr(row, key, value)
    return row


@pytest.fixture
def setup(db_session: Session) -> tuple[Principal, KeyPair, Agent]:
    principal, keys = add_principal(db_session)
    return principal, keys, add_agent(db_session, principal)


# --- happy path --------------------------------------------------------------


def test_agent_defaults(db_session: Session, setup: tuple[Principal, KeyPair, Agent]) -> None:
    _, _, agent = setup
    db_session.refresh(agent)  # load values the database filled in
    assert agent.status == "active"
    assert agent.created_at.tzinfo is not None


def test_delegation_is_stored_byte_for_byte(
    db_session: Session, setup: tuple[Principal, KeyPair, Agent]
) -> None:
    principal, keys, agent = setup
    row = build_delegation(principal, keys, agent)
    original_payload = row.payload_json
    db_session.add(row)
    db_session.flush()
    db_session.expire_all()  # force the next read to come from the database

    stored = db_session.scalars(select(Delegation).where(Delegation.id == row.id)).one()
    assert stored.payload_json == original_payload
    assert verify(principal.public_key, stored.payload_json.encode("utf-8"), stored.signature)
    assert stored.merchant_allowlist == ["rail.example"]
    assert stored.not_before == START
    assert stored.revoked_at is None
    assert stored.created_at.tzinfo is not None


# --- principals and agents -----------------------------------------------------


def test_duplicate_principal_public_key_rejected(db_session: Session) -> None:
    _, keys = add_principal(db_session)
    with pytest.raises(IntegrityError, match="uq_principals_public_key"):
        add_principal(db_session, keys)


def test_duplicate_agent_public_key_rejected(
    db_session: Session, setup: tuple[Principal, KeyPair, Agent]
) -> None:
    principal, _, agent = setup
    with pytest.raises(IntegrityError, match="uq_agents_public_key"):
        add_agent(db_session, principal, public_key=agent.public_key)


def test_invalid_agent_status_rejected(
    db_session: Session, setup: tuple[Principal, KeyPair, Agent]
) -> None:
    principal, _, _ = setup
    with pytest.raises(IntegrityError, match="ck_agents_status"):
        add_agent(db_session, principal, status="deleted")


def test_agent_needs_existing_principal(db_session: Session) -> None:
    ghost = Principal(id=uuid.uuid4(), name="ghost", public_key="x")
    with pytest.raises(IntegrityError, match="fk_agents_principal_id_principals"):
        add_agent(db_session, ghost)


def test_missing_required_value_rejected(db_session: Session) -> None:
    db_session.add(Principal(name=None, public_key=generate_keypair().public_key))
    with pytest.raises(IntegrityError, match="null value"):
        db_session.flush()


# --- delegations ---------------------------------------------------------------


def test_delegation_for_another_principals_agent_rejected(
    db_session: Session, setup: tuple[Principal, KeyPair, Agent]
) -> None:
    _, _, someone_elses_agent = setup
    attacker, attacker_keys = add_principal(db_session)
    db_session.add(build_delegation(attacker, attacker_keys, someone_elses_agent))
    with pytest.raises(IntegrityError, match="fk_delegations_agent_id_principal_id_agents"):
        db_session.flush()


@pytest.mark.parametrize(
    ("overrides", "constraint"),
    [
        (
            {"spend_cap_minor": 0, "approval_threshold_minor": 0},
            "ck_delegations_spend_cap_positive",
        ),
        ({"approval_threshold_minor": -1}, "ck_delegations_approval_threshold_within_cap"),
        ({"approval_threshold_minor": 50_001}, "ck_delegations_approval_threshold_within_cap"),
        ({"currency": "US"}, "ck_delegations_currency_length"),
        ({"period": "year"}, "ck_delegations_period"),
        ({"expires_at": START}, "ck_delegations_expires_after_start"),
    ],
    ids=[
        "zero-cap",
        "negative-threshold",
        "threshold-over-cap",
        "short-currency",
        "bad-period",
        "empty-window",
    ],
)
def test_delegation_check_constraints(
    db_session: Session,
    setup: tuple[Principal, KeyPair, Agent],
    overrides: dict[str, Any],
    constraint: str,
) -> None:
    principal, keys, agent = setup
    db_session.add(build_delegation(principal, keys, agent, **overrides))
    with pytest.raises(IntegrityError, match=constraint):
        db_session.flush()


def test_duplicate_delegation_nonce_rejected(
    db_session: Session, setup: tuple[Principal, KeyPair, Agent]
) -> None:
    principal, keys, agent = setup
    first = build_delegation(principal, keys, agent)
    db_session.add(first)
    db_session.flush()
    db_session.add(build_delegation(principal, keys, agent, nonce=first.nonce))
    with pytest.raises(IntegrityError, match="uq_delegations_nonce"):
        db_session.flush()
