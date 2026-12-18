"""The anchoring run: what it anchors, what it refuses, and two runs at once."""

import datetime as dt
import itertools
import json
import threading
from collections.abc import Iterator
from pathlib import Path

import pytest
from sqlalchemy import Engine, func, select, text
from sqlalchemy.orm import Session

from agentguard.anchoring.base import AnchorError, AnchorRecord
from agentguard.anchoring.local_file import LocalFileAnchor
from agentguard.anchoring.service import anchor_new_entries
from agentguard.audit.writer import append
from agentguard.core.hashchain import verify_chain
from agentguard.core.merkle import merkle_root
from agentguard.db.models import AuditAnchor, AuditLogEntry
from tests.conftest import audit_events, commit_events

pytestmark = pytest.mark.db


@pytest.fixture
def witness(tmp_path: Path) -> LocalFileAnchor:
    return LocalFileAnchor(tmp_path / "anchors.jsonl")


def add_events(session: Session, count: int) -> None:
    for i in range(count):
        append(session, "test.event", "cli", {"i": i})


def entry_hashes(session: Session, from_seq: int, to_seq: int) -> list[str]:
    return list(
        session.scalars(
            select(AuditLogEntry.entry_hash)
            .where(AuditLogEntry.seq.between(from_seq, to_seq))
            .order_by(AuditLogEntry.seq)
        )
    )


def anchors(session: Session) -> list[tuple[int, int]]:
    rows = session.scalars(select(AuditAnchor).order_by(AuditAnchor.from_seq))
    return [(row.from_seq, row.to_seq) for row in rows]


def test_empty_log_anchors_nothing(app_session: Session, witness: LocalFileAnchor) -> None:
    assert anchor_new_entries(app_session, witness) is None
    assert not witness.path.exists()


def test_anchors_all_new_entries(app_session: Session, witness: LocalFileAnchor) -> None:
    add_events(app_session, 5)
    record = anchor_new_entries(app_session, witness)
    assert record is not None
    assert (record.from_seq, record.to_seq) == (1, 5)
    assert record.anchor_type == "local_file"
    assert record.merkle_root == merkle_root(entry_hashes(app_session, 1, 5))
    held = witness.fetch(record.anchor_ref)
    assert (held.root, held.from_seq, held.to_seq) == (record.merkle_root, 1, 5)


def test_run_is_logged_after_the_range(app_session: Session, witness: LocalFileAnchor) -> None:
    add_events(app_session, 3)
    record = anchor_new_entries(app_session, witness)
    assert record is not None
    (event,) = audit_events(app_session, "anchor.")
    assert event == (
        "anchor.published",
        "gateway",
        {
            "anchor_id": str(record.id),
            "from_seq": 1,
            "to_seq": 3,
            "merkle_root": record.merkle_root,
            "anchor_type": "local_file",
            "anchor_ref": record.anchor_ref,
        },
    )
    assert app_session.scalar(select(func.max(AuditLogEntry.seq))) == 4


def test_idle_log_does_not_grow(app_session: Session, witness: LocalFileAnchor) -> None:
    add_events(app_session, 3)
    anchor_new_entries(app_session, witness)
    for _ in range(3):
        assert anchor_new_entries(app_session, witness) is None
    assert anchors(app_session) == [(1, 3)]
    assert app_session.scalar(select(func.count()).select_from(AuditLogEntry)) == 4


def test_next_run_picks_up_where_the_last_stopped(
    app_session: Session, witness: LocalFileAnchor
) -> None:
    add_events(app_session, 3)
    anchor_new_entries(app_session, witness)  # 1..3, event at 4
    add_events(app_session, 2)  # 5, 6
    record = anchor_new_entries(app_session, witness)
    assert record is not None
    assert (record.from_seq, record.to_seq) == (4, 6)  # includes the previous run's event
    assert anchors(app_session) == [(1, 3), (4, 6)]


def test_large_backlog_is_anchored_in_batches(
    app_session: Session, witness: LocalFileAnchor
) -> None:
    add_events(app_session, 25)
    while anchor_new_entries(app_session, witness, max_entries=10) is not None:
        pass
    ranges = anchors(app_session)
    # Runs 1 and 2 each logged an anchor.published event (seq 26, 27), so run 3 covers
    # them too; run 4 found only run 3's event and stopped.
    assert ranges == [(1, 10), (11, 20), (21, 27)]
    assert all(b[0] == a[1] + 1 for a, b in itertools.pairwise(ranges))


def test_max_entries_must_be_positive(app_session: Session, witness: LocalFileAnchor) -> None:
    with pytest.raises(ValueError, match="at least 1"):
        anchor_new_entries(app_session, witness, max_entries=0)


def test_whole_log_still_verifies(app_session: Session, witness: LocalFileAnchor) -> None:
    add_events(app_session, 4)
    anchor_new_entries(app_session, witness)
    add_events(app_session, 4)
    anchor_new_entries(app_session, witness)
    rows = app_session.scalars(select(AuditLogEntry).order_by(AuditLogEntry.seq))
    assert verify_chain(row.to_entry() for row in rows).ok


def test_witness_line_holds_no_payload(app_session: Session, witness: LocalFileAnchor) -> None:
    append(app_session, "test.event", "cli", {"secret": "Asha's card"})
    anchor_new_entries(app_session, witness)
    content = witness.path.read_text()
    assert "Asha" not in content
    assert set(json.loads(content)) == {"v", "root", "from_seq", "to_seq", "anchored_at"}


# --- refusals ------------------------------------------------------------------------


def edit_payload(session: Session, seq: int) -> None:
    """As the owner, in the test's own transaction, edit an entry past the trigger."""
    session.execute(text("ALTER TABLE audit_log DISABLE TRIGGER audit_log_refuse_change"))
    session.execute(
        text("UPDATE audit_log SET payload_json = :payload WHERE seq = :seq"),
        {"payload": '{"i":99}', "seq": seq},
    )
    session.execute(text("ALTER TABLE audit_log ENABLE TRIGGER audit_log_refuse_change"))


def test_refuses_to_anchor_a_tampered_entry(db_session: Session, witness: LocalFileAnchor) -> None:
    add_events(db_session, 5)
    edit_payload(db_session, 3)
    with pytest.raises(AnchorError, match="broken at seq 3"):
        anchor_new_entries(db_session, witness)
    assert not witness.path.exists()  # nothing published
    assert anchors(db_session) == []


def test_refuses_when_new_entries_do_not_link_to_the_anchored_ones(
    db_session: Session, witness: LocalFileAnchor
) -> None:
    add_events(db_session, 3)
    anchor_new_entries(db_session, witness)  # 1..3, event at 4
    add_events(db_session, 2)
    # Rewrite entry 5's link, as someone splicing in a different history would.
    db_session.execute(text("ALTER TABLE audit_log DISABLE TRIGGER audit_log_refuse_change"))
    db_session.execute(text("UPDATE audit_log SET prev_hash = repeat('e', 64) WHERE seq = 5"))
    db_session.execute(text("ALTER TABLE audit_log ENABLE TRIGGER audit_log_refuse_change"))
    with pytest.raises(AnchorError, match="broken at seq 5"):
        anchor_new_entries(db_session, witness)
    assert anchors(db_session) == [(1, 3)]


class LyingWitness(LocalFileAnchor):
    """Accepts the root, then reports a different one."""

    def fetch(self, anchor_ref: str) -> AnchorRecord:
        held = super().fetch(anchor_ref)
        return AnchorRecord("0" * 64, held.from_seq, held.to_seq, held.anchored_at)


class FailingWitness(LocalFileAnchor):
    def publish(self, root: str, from_seq: int, to_seq: int) -> str:
        raise AnchorError("witness unreachable")


@pytest.mark.parametrize("witness_class", [LyingWitness, FailingWitness])
def test_witness_trouble_records_nothing(
    app_session: Session, tmp_path: Path, witness_class: type[LocalFileAnchor]
) -> None:
    add_events(app_session, 3)
    with pytest.raises(AnchorError):
        anchor_new_entries(app_session, witness_class(tmp_path / "a.jsonl"))
    assert anchors(app_session) == []
    assert audit_events(app_session, "anchor.") == []


# --- two runs at once (committed) ----------------------------------------------------


@pytest.fixture
def committed(engine: Engine, committed_log: None) -> Iterator[Engine]:
    yield engine


def test_two_runs_at_once_anchor_each_entry_once(
    committed: Engine, app_engine: Engine, witness: LocalFileAnchor
) -> None:
    commit_events(committed, 20)
    barrier = threading.Barrier(2)
    results: list[AuditAnchor | None] = []
    errors: list[BaseException] = []

    def run() -> None:
        try:
            with Session(app_engine) as session, session.begin():
                barrier.wait()
                results.append(anchor_new_entries(session, witness))
        except BaseException as exc:  # surfaced below
            errors.append(exc)

    threads = [threading.Thread(target=run) for _ in range(2)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    assert errors == []
    # The second run waited for the first, then saw only its anchor event: nothing to do.
    assert sorted(r is None for r in results) == [False, True]
    with Session(committed) as session:
        assert anchors(session) == [(1, 20)]
    assert len(witness.path.read_bytes().splitlines()) == 1  # published once


def test_anchored_at_is_recorded_by_the_witness(app_session: Session, tmp_path: Path) -> None:
    moment = dt.datetime(2026, 12, 17, 12, 0, tzinfo=dt.UTC)
    witness = LocalFileAnchor(tmp_path / "w.jsonl", clock=lambda: moment)
    add_events(app_session, 1)
    record = anchor_new_entries(app_session, witness)
    assert record is not None
    assert witness.fetch(record.anchor_ref).anchored_at == moment
