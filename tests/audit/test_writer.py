"""The audit writer: chaining, bad input, rollbacks and concurrent appends."""

import datetime as dt
import itertools
import threading
from collections.abc import Iterator

import pytest
from sqlalchemy import Engine, func, select, text
from sqlalchemy.orm import Session

from agentguard.audit.writer import append
from agentguard.core.canonical import CanonicalJSONError
from agentguard.core.hashchain import GENESIS_HASH, ChainError, verify_chain
from agentguard.db.models import AuditLogEntry
from tests.conftest import wipe_audit_log

pytestmark = pytest.mark.db

NOW = dt.datetime(2026, 12, 14, 9, 0, 0, 250000, tzinfo=dt.UTC)


def entries(session: Session) -> list[AuditLogEntry]:
    return list(session.scalars(select(AuditLogEntry).order_by(AuditLogEntry.seq)))


def count(session: Session) -> int:
    return session.scalar(select(func.count()).select_from(AuditLogEntry)) or 0


# --- one writer (rolled back after each test) ------------------------------------------


def test_first_append_starts_the_chain(app_session: Session) -> None:
    row = append(app_session, "principal.registered", "cli", {"name": "Asha"}, now=NOW)
    assert row.seq == 1
    assert row.prev_hash == GENESIS_HASH
    assert row.created_at == NOW
    assert row.payload_json == '{"name":"Asha"}'


def test_appends_link_up_and_verify(app_session: Session) -> None:
    rows = [append(app_session, "test.event", "gateway", {"i": i}) for i in range(50)]
    assert [r.seq for r in rows] == list(range(1, 51))
    assert all(b.prev_hash == a.entry_hash for a, b in itertools.pairwise(rows))
    app_session.expire_all()
    result = verify_chain(row.to_entry() for row in entries(app_session))
    assert result.ok
    assert result.last_hash == rows[-1].entry_hash


def test_default_time_is_now_in_utc(app_session: Session) -> None:
    before = dt.datetime.now(dt.UTC)
    row = append(app_session, "test.event", "cli", {})
    assert before <= row.created_at <= dt.datetime.now(dt.UTC)
    assert row.created_at.tzinfo is not None


def test_clock_stepping_back_keeps_log_order(app_session: Session) -> None:
    append(app_session, "test.event", "cli", {}, now=NOW)
    row = append(app_session, "test.event", "cli", {}, now=NOW - dt.timedelta(seconds=3))
    assert row.created_at == NOW


@pytest.mark.parametrize(
    ("event_type", "actor", "payload", "error"),
    [
        ("Not Valid", "cli", {}, ChainError),
        ("test.event", "has space", {}, ChainError),
        ("test.event", "a|b", {}, ChainError),
        ("test.event", "cli", {"amount": 1.5}, CanonicalJSONError),
    ],
)
def test_bad_input_writes_nothing(
    app_session: Session, event_type: str, actor: str, payload: dict[str, object], error: type
) -> None:
    with pytest.raises(error):
        append(app_session, event_type, actor, payload)  # type: ignore[arg-type]
    assert count(app_session) == 0


def test_rolled_back_append_leaves_no_gap(app_session: Session) -> None:
    """Why seq is not a sequence: a rolled-back entry's number is simply reused."""
    append(app_session, "test.event", "cli", {"kept": 1})
    savepoint = app_session.begin_nested()
    append(app_session, "test.event", "cli", {"kept": False})
    savepoint.rollback()
    row = append(app_session, "test.event", "cli", {"kept": 2})
    assert row.seq == 2
    assert verify_chain(r.to_entry() for r in entries(app_session)).ok


# --- several writers at once (committed, wiped afterwards) -----------------------------


@pytest.fixture
def committed_log(engine: Engine) -> Iterator[None]:
    with Session(engine) as session:
        assert count(session) == 0, "another test left committed audit entries behind"
    yield
    wipe_audit_log(engine)


@pytest.mark.usefixtures("committed_log")
def test_second_writer_waits_for_the_first_to_finish(app_engine: Engine) -> None:
    done = threading.Event()
    seen: dict[str, int] = {}

    def second_writer() -> None:
        with Session(app_engine) as session, session.begin():
            session.execute(text("SET LOCAL lock_timeout = '10s'"))  # never hang the suite
            seen["seq"] = append(session, "test.second", "cli", {}).seq
        done.set()

    with Session(app_engine) as first:
        with first.begin():
            first_seq = append(first, "test.first", "cli", {}).seq
            thread = threading.Thread(target=second_writer)
            thread.start()
            assert not done.wait(0.5), "second append should wait for the audit lock"
        # first transaction committed here, releasing the lock
        thread.join(10)

    assert done.is_set()
    assert seen["seq"] == first_seq + 1


@pytest.mark.usefixtures("committed_log")
def test_parallel_appends_form_one_unbroken_chain(app_engine: Engine) -> None:
    writers, per_writer = 8, 25
    errors: list[BaseException] = []
    start = threading.Barrier(writers)

    def write(writer: int) -> None:
        try:
            start.wait()
            for i in range(per_writer):
                with Session(app_engine) as session, session.begin():
                    append(session, "test.event", f"writer-{writer}", {"i": i})
        except BaseException as exc:  # reported below; a thread cannot fail the test itself
            errors.append(exc)

    threads = [threading.Thread(target=write, args=(w,)) for w in range(writers)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(60)

    assert errors == []
    with Session(app_engine) as session:
        rows = entries(session)
        result = verify_chain(row.to_entry() for row in rows)
    assert result.ok, result.problem
    assert result.entries_checked == writers * per_writer
    assert {row.actor for row in rows} == {f"writer-{w}" for w in range(writers)}
