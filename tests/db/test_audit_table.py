"""The audit_log table: rows round-trip into a valid chain, and the table is append-only."""

import dataclasses
import datetime as dt

import pytest
from sqlalchemy import select, text
from sqlalchemy.exc import DBAPIError, IntegrityError, ProgrammingError
from sqlalchemy.orm import Session

from agentguard.core.hashchain import AuditEntry, build_entry, verify_chain
from agentguard.db.models import AuditLogEntry
from tests.db.test_app_role import CHECK_VIOLATION, INSUFFICIENT_PRIVILEGE, sqlstate

pytestmark = pytest.mark.db

START = dt.datetime(2026, 12, 7, 9, 30, 0, 123456, tzinfo=dt.UTC)


def make_chain(length: int) -> list[AuditEntry]:
    entries: list[AuditEntry] = []
    previous: AuditEntry | None = None
    for i in range(length):
        previous = build_entry(
            previous, START + dt.timedelta(microseconds=7 * i), "test.event", "cli", {"i": i}
        )
        entries.append(previous)
    return entries


def store(session: Session, *entries: AuditEntry) -> None:
    for entry in entries:
        session.add(AuditLogEntry.from_entry(entry))
        session.flush()


def read_back(session: Session) -> list[AuditEntry]:
    session.expire_all()  # read from the database, not the session's cache
    rows = session.scalars(select(AuditLogEntry).order_by(AuditLogEntry.seq))
    return [row.to_entry() for row in rows]


# --- what goes in --------------------------------------------------------------------


def test_app_login_appends_a_chain_that_verifies_after_reading_back(
    app_session: Session,
) -> None:
    entries = make_chain(20)
    store(app_session, *entries)
    stored = read_back(app_session)
    assert stored == entries  # every field exactly, including microseconds
    assert verify_chain(stored).ok


def test_created_at_comes_back_in_utc(app_session: Session) -> None:
    plus_five = dt.timezone(dt.timedelta(hours=5, minutes=30))
    entry = build_entry(None, START.astimezone(plus_five), "test.event", "cli", {})
    store(app_session, entry)
    (stored,) = read_back(app_session)
    assert stored.created_at == START
    assert verify_chain([stored]).ok


def test_first_entry_must_point_at_genesis(app_session: Session) -> None:
    entry = dataclasses.replace(make_chain(1)[0], prev_hash="ab" * 32)
    with pytest.raises(IntegrityError, match="does not link") as caught:
        store(app_session, entry)
    assert sqlstate(caught.value) == CHECK_VIOLATION


def test_entry_must_point_at_the_previous_hash(app_session: Session) -> None:
    first, second = make_chain(2)
    store(app_session, first)
    with pytest.raises(IntegrityError, match="does not link"):
        store(app_session, dataclasses.replace(second, prev_hash="ab" * 32))


def test_seq_cannot_skip(app_session: Session) -> None:
    first, _, third = make_chain(3)
    store(app_session, first)
    with pytest.raises(IntegrityError, match="has no entry 2 before it"):
        store(app_session, third)


def test_log_cannot_start_after_seq_1(app_session: Session) -> None:
    with pytest.raises(IntegrityError, match="has no entry 1 before it"):
        store(app_session, make_chain(2)[1])


def test_chain_cannot_fork(app_session: Session) -> None:
    """A second entry 2, correctly linked to entry 1, is still refused."""
    first, second = make_chain(2)
    store(app_session, first, second)
    rival = build_entry(first, START, "test.event", "cli", {"rival": True})
    with pytest.raises(IntegrityError, match="pk_audit_log"):
        store(app_session, rival)


@pytest.mark.parametrize(
    ("field", "value", "constraint"),
    [
        # BEFORE triggers run before CHECK constraints, so the link check refuses it first.
        ("seq", 0, "audit entry 0 has no entry -1 before it"),
        ("event_type", "Bad Type", "ck_audit_log_event_type"),
        ("actor", "has space", "ck_audit_log_actor"),
        ("actor", "a|b", "ck_audit_log_actor"),
        ("payload_hash", "AB" * 32, "ck_audit_log_payload_hash"),
        ("entry_hash", "xyz", "ck_audit_log_entry_hash"),
    ],
)
def test_malformed_fields_rejected(
    app_session: Session, field: str, value: object, constraint: str
) -> None:
    entry = dataclasses.replace(make_chain(1)[0], **{field: value})  # type: ignore[arg-type]
    with pytest.raises(IntegrityError, match=constraint):
        store(app_session, entry)


# --- nothing comes out or changes ----------------------------------------------------

CHANGES = [
    "UPDATE audit_log SET actor = 'operator'",
    "UPDATE audit_log SET payload_json = '{}' WHERE seq = 2",
    "DELETE FROM audit_log WHERE seq = 3",
    "DELETE FROM audit_log",
    # CASCADE: a plain TRUNCATE is now refused earlier, because anchors reference the log
    # (migration 0009). With CASCADE it reaches the trigger, which is what is tested here.
    "TRUNCATE audit_log CASCADE",
]


@pytest.mark.parametrize("statement", CHANGES)
def test_app_login_cannot_change_the_log(app_session: Session, statement: str) -> None:
    store(app_session, *make_chain(3))
    with pytest.raises(ProgrammingError) as caught:
        app_session.execute(text(statement))
    assert sqlstate(caught.value) == INSUFFICIENT_PRIVILEGE


@pytest.mark.parametrize("statement", CHANGES)
def test_even_the_owner_cannot_change_the_log(db_session: Session, statement: str) -> None:
    store(db_session, *make_chain(3))
    with pytest.raises(DBAPIError, match="append-only") as caught:
        db_session.execute(text(statement))
    assert sqlstate(caught.value) == CHECK_VIOLATION


def test_refusal_does_not_depend_on_matching_rows(db_session: Session) -> None:
    """The trigger is per statement, so an empty table is protected too."""
    with pytest.raises(DBAPIError, match="append-only"):
        db_session.execute(text("DELETE FROM audit_log"))
