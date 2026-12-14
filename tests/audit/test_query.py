"""Reading the log: pages, and one agent's history including events that only name ids."""

import datetime as dt
import uuid

import pytest
from sqlalchemy.orm import Session

from agentguard.audit import events
from agentguard.audit.query import read_entries, related_to_agent
from agentguard.core.hashchain import AuditEntry, build_entry
from agentguard.delegation.service import revoke
from tests.audit_world import World, build_world, register

pytestmark = pytest.mark.db


@pytest.fixture
def world(db_session: Session) -> World:
    return build_world(db_session)


def kinds(entries: list[AuditEntry]) -> list[str]:
    return [e.event_type for e in entries]


def test_pages_cover_the_log_once(db_session: Session, world: World) -> None:
    seen: list[int] = []
    from_seq: int | None = 1
    while from_seq is not None:
        page = read_entries(db_session, from_seq=from_seq, limit=3)
        assert len(page.entries) <= 3
        seen += [e.seq for e in page.entries]
        from_seq = page.next_from_seq
    assert seen == list(range(1, 8))  # world has 7 entries


def test_last_page_has_no_next(db_session: Session, world: World) -> None:
    page = read_entries(db_session, from_seq=5, limit=100)
    assert [e.seq for e in page.entries] == [5, 6, 7]
    assert page.next_from_seq is None


def test_exactly_full_page_has_no_next(db_session: Session, world: World) -> None:
    assert read_entries(db_session, limit=7).next_from_seq is None
    assert read_entries(db_session, limit=6).next_from_seq == 7


def test_agent_history_includes_events_that_only_name_ids(
    db_session: Session, world: World
) -> None:
    other, _, _ = register(db_session)  # someone else's principal and agent
    revoke(db_session, world.delegation.id, actor=events.OPERATOR)

    page = read_entries(db_session, agent_id=world.agent.id)
    assert kinds(page.entries) == [
        "agent.registered",
        "delegation.issued",
        "action.decided",
        "action.executed",  # names only the action id
        "action.decided",
        "action.outcome_unknown",  # names only the action id
        "delegation.revoked",  # names only the delegation id
    ]
    assert all(str(other.id) not in e.payload_json for e in page.entries)


def test_agent_history_from_a_later_seq_still_follows_ids(
    db_session: Session, world: World
) -> None:
    revoke(db_session, world.delegation.id, actor=events.OPERATOR)
    page = read_entries(db_session, agent_id=world.agent.id, from_seq=8)
    assert kinds(page.entries) == ["delegation.revoked"]


def test_unknown_agent_has_no_history(db_session: Session, world: World) -> None:
    assert read_entries(db_session, agent_id=uuid.uuid4()).entries == []


@pytest.mark.parametrize(("from_seq", "limit"), [(0, 10), (1, 0), (1, 1001)])
def test_bad_page_arguments_rejected(db_session: Session, from_seq: int, limit: int) -> None:
    with pytest.raises(ValueError):
        read_entries(db_session, from_seq=from_seq, limit=limit)


def test_filter_survives_junk_payloads() -> None:
    """Tampered entries may hold anything; the reader must not crash on them."""
    agent_id = uuid.uuid4()
    now = dt.datetime(2026, 12, 14, tzinfo=dt.UTC)
    good = build_entry(None, now, "agent.registered", "cli", {"agent_id": str(agent_id)})
    junk = [
        AuditEntry(2, now, "x", "cli", "not json", "0" * 64, "0" * 64, "0" * 64),
        AuditEntry(3, now, "x", "cli", "[1, 2]", "0" * 64, "0" * 64, "0" * 64),
        AuditEntry(4, now, "x", "cli", '{"delegation_id": [1]}', "0" * 64, "0" * 64, "0" * 64),
        AuditEntry(5, now, "x", f"agent:{agent_id}", "not json", "0" * 64, "0" * 64, "0" * 64),
    ]
    assert [e.seq for e in related_to_agent([good, *junk], agent_id)] == [1, 5]
