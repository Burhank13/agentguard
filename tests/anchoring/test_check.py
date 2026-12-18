"""The anchor check: a rebuilt log passes the chain check but not the witness.

Attacks run as the owner with triggers switched off, as an insider with full database
access would. Every test is rolled back afterwards.
"""

import json
from pathlib import Path
from typing import Any

import pytest
from sqlalchemy import select, text, update
from sqlalchemy.orm import Session

from agentguard.anchoring.base import AnchorRecord
from agentguard.anchoring.check import AnchorFindingKind, check_anchors
from agentguard.anchoring.local_file import LocalFileAnchor
from agentguard.anchoring.service import anchor_new_entries
from agentguard.audit.verifier import FindingKind, verify_log
from agentguard.audit.writer import append
from agentguard.core.hashchain import AuditEntry, build_entry
from agentguard.core.merkle import merkle_root
from agentguard.db.models import AuditAnchor, AuditLogEntry

pytestmark = pytest.mark.db


@pytest.fixture
def witness(tmp_path: Path) -> LocalFileAnchor:
    return LocalFileAnchor(tmp_path / "anchors.jsonl")


class UnlistedWitness:
    """The same file, but without `records()`: it can only answer for a given ref."""

    anchor_type = "local_file"

    def __init__(self, inner: LocalFileAnchor) -> None:
        self.inner = inner

    def publish(self, root: str, from_seq: int, to_seq: int) -> str:
        return self.inner.publish(root, from_seq, to_seq)

    def fetch(self, anchor_ref: str) -> AnchorRecord:
        return self.inner.fetch(anchor_ref)


def add_events(session: Session, count: int, start: int = 0) -> None:
    for i in range(start, start + count):
        append(session, "test.event", "cli", {"i": i})


@pytest.fixture
def anchored(db_session: Session, witness: LocalFileAnchor) -> Session:
    """Entries 1..5 anchored, event at 6; 6..9 anchored, event at 10; 11..12 not anchored."""
    add_events(db_session, 5)
    anchor_new_entries(db_session, witness)
    add_events(db_session, 3, start=5)
    anchor_new_entries(db_session, witness)
    add_events(db_session, 2, start=8)
    return db_session


def owner(session: Session, statement: str, **params: object) -> None:
    session.execute(text(statement), params)


def triggers(session: Session, state: str) -> None:
    owner(session, f"ALTER TABLE audit_log {state} TRIGGER audit_log_refuse_change")
    owner(session, f"ALTER TABLE anchors {state} TRIGGER anchors_refuse_change")


def current_log(session: Session) -> list[AuditEntry]:
    session.expire_all()
    return [
        r.to_entry() for r in session.scalars(select(AuditLogEntry).order_by(AuditLogEntry.seq))
    ]


def rebuild(entries: list[AuditEntry], payloads: dict[int, Any]) -> list[AuditEntry]:
    """The same history with some payloads changed and every hash recomputed."""
    rebuilt: list[AuditEntry] = []
    previous: AuditEntry | None = None
    for entry in entries:
        payload = payloads.get(entry.seq, json.loads(entry.payload_json))
        previous = build_entry(previous, entry.created_at, entry.event_type, entry.actor, payload)
        rebuilt.append(previous)
    return rebuilt


def rewrite_in_place(session: Session, payloads: dict[int, Any]) -> None:
    """Rewrite every row with recomputed hashes. Our anchors rows are left alone."""
    triggers(session, "DISABLE")
    for entry in rebuild(current_log(session), payloads):
        session.execute(
            update(AuditLogEntry)
            .where(AuditLogEntry.seq == entry.seq)
            .values(
                payload_json=entry.payload_json,
                payload_hash=entry.payload_hash,
                prev_hash=entry.prev_hash,
                entry_hash=entry.entry_hash,
            )
        )
    triggers(session, "ENABLE")
    session.expire_all()


def rewrite_and_erase_anchoring(session: Session, payloads: dict[int, Any]) -> None:
    """The thorough insider: delete our anchors rows, drop every anchor.published event,
    and rebuild the log from scratch, so nothing in the database mentions anchoring."""
    kept = [e for e in current_log(session) if e.event_type != "anchor.published"]
    renumbered = [
        AuditEntry(i, e.created_at, e.event_type, e.actor, e.payload_json, "", "", "")
        for i, e in enumerate(kept, start=1)
    ]
    triggers(session, "DISABLE")
    owner(session, "DELETE FROM anchors")
    owner(session, "DELETE FROM audit_log")
    triggers(session, "ENABLE")
    for entry in rebuild(renumbered, payloads):
        session.add(AuditLogEntry.from_entry(entry))
        session.flush()  # one at a time: the link trigger checks each against the last
    session.expire_all()


# --- clean ---------------------------------------------------------------------------


def test_clean_log_matches_every_anchor(anchored: Session, witness: LocalFileAnchor) -> None:
    check = check_anchors(anchored, witness)
    assert check.ok
    assert (check.anchors_verified, check.anchored_through) == (2, 9)
    assert check.listed
    report = verify_log(anchored, witness)
    assert report.ok
    assert report.anchors == check


def test_nothing_anchored_yet(db_session: Session, witness: LocalFileAnchor) -> None:
    add_events(db_session, 3)
    check = check_anchors(db_session, witness)
    assert check.ok
    assert (check.anchors_verified, check.anchored_through) == (0, 0)


def test_without_an_anchor_the_check_is_skipped(anchored: Session) -> None:
    report = verify_log(anchored)
    assert report.ok
    assert report.anchors is None


def test_orphan_witness_record_is_checked_and_fine(
    db_session: Session, witness: LocalFileAnchor
) -> None:
    # Published, then the commit failed: the witness has a record we have no row for.
    add_events(db_session, 3)
    hashes = [e.entry_hash for e in current_log(db_session)]
    witness.publish(merkle_root(hashes), 1, 3)
    check = check_anchors(db_session, witness)
    assert check.ok
    assert check.anchors_verified == 1


# --- the headline: a fully rebuilt log -----------------------------------------------


def test_rebuilt_log_passes_the_chain_but_not_the_anchor(
    anchored: Session, witness: LocalFileAnchor
) -> None:
    rewrite_in_place(anchored, {3: {"i": 2, "note": "rewritten"}})
    report = verify_log(anchored, witness)

    assert report.chain.ok  # every hash was recomputed: the chain alone sees nothing
    assert report.chain.entries_checked == 12
    assert report.anchors is not None
    # Entry 3's new hash changes every hash after it (they all link), so both anchors
    # over that stretch fail, not just the one holding entry 3.
    found = [(f.kind, f.from_seq, f.to_seq) for f in report.anchors.findings]
    assert found == [
        (AnchorFindingKind.ROOT_MISMATCH, 1, 5),
        (AnchorFindingKind.ROOT_MISMATCH, 6, 9),
    ]
    assert not report.ok


def test_rewrite_after_an_anchor_still_breaks_the_later_anchors(
    anchored: Session, witness: LocalFileAnchor
) -> None:
    # Changing entry 7 changes the hash of 7 and every entry after it (they all link).
    rewrite_in_place(anchored, {7: {"i": 70}})
    check = check_anchors(anchored, witness)
    assert [(f.kind, f.from_seq) for f in check.findings] == [(AnchorFindingKind.ROOT_MISMATCH, 6)]
    assert (check.anchors_verified, check.anchored_through) == (1, 5)


def test_rewrite_of_unanchored_entries_is_not_caught_yet(
    anchored: Session, witness: LocalFileAnchor
) -> None:
    # Entries after the last anchor are only protected by the chain until the next run.
    rewrite_in_place(anchored, {12: {"i": 120}})
    report = verify_log(anchored, witness)
    assert report.ok
    assert report.anchors is not None
    assert report.anchors.anchored_through == 9


def test_erasing_all_trace_of_anchoring_is_caught_by_a_listing_witness(
    anchored: Session, witness: LocalFileAnchor
) -> None:
    rewrite_and_erase_anchoring(anchored, {2: {"i": 20}})
    report = verify_log(anchored, witness)
    assert report.chain.ok
    assert report.findings == ()  # nothing in the database is inconsistent any more
    assert report.anchors is not None
    kinds = {f.kind for f in report.anchors.findings}
    assert AnchorFindingKind.ROOT_MISMATCH in kinds
    assert not report.ok


def test_known_limit_an_unlisted_witness_cannot_see_erased_anchors(
    anchored: Session, witness: LocalFileAnchor
) -> None:
    # Without a list from the witness, the only record of which anchors exist is in the
    # database, and the insider just deleted it. The witness must be listable, or its
    # references kept somewhere the insider cannot reach (see RFC 3161, step 6.6).
    rewrite_and_erase_anchoring(anchored, {2: {"i": 20}})
    check = check_anchors(anchored, UnlistedWitness(witness))
    assert not check.listed
    assert check.ok
    assert check.anchors_verified == 0


# --- other tampering -------------------------------------------------------------------


def test_deleting_the_newest_entries_is_caught(anchored: Session, witness: LocalFileAnchor) -> None:
    # The chain alone cannot see a shortened log. Our anchors rows go too (they would
    # point at deleted entries), but the witness still has its records.
    triggers(anchored, "DISABLE")
    owner(anchored, "DELETE FROM anchors")
    owner(anchored, "DELETE FROM audit_log WHERE seq >= 4")
    triggers(anchored, "ENABLE")
    report = verify_log(anchored, witness)
    assert report.chain.ok
    assert report.anchors is not None
    found = [(f.kind, f.from_seq, f.detail) for f in report.anchors.findings]
    assert found == [
        (AnchorFindingKind.ENTRIES_MISSING, 1, "2 of 5 anchored entries are gone"),
        (AnchorFindingKind.ENTRIES_MISSING, 6, "4 of 4 anchored entries are gone"),
    ]


def test_edited_anchors_row_is_reported(anchored: Session, witness: LocalFileAnchor) -> None:
    triggers(anchored, "DISABLE")
    owner(anchored, "UPDATE anchors SET merkle_root = repeat('c', 64) WHERE from_seq = 1")
    triggers(anchored, "ENABLE")
    anchored.expire_all()
    report = verify_log(anchored, witness)
    assert report.anchors is not None
    [finding] = report.anchors.findings
    assert (finding.kind, finding.from_seq) == (AnchorFindingKind.ROW_CHANGED, 1)
    assert report.anchors.anchors_verified == 2  # the witness's root still matches the log
    # The cross-check against the anchor.published event sees it as well.
    [cross] = report.findings
    assert (cross.kind, cross.detail) == (FindingKind.ROW_CHANGED, "differs from log: merkle_root")


def test_lost_witness_records_are_reported(anchored: Session, witness: LocalFileAnchor) -> None:
    witness.path.unlink()
    check = check_anchors(anchored, witness)
    assert [(f.kind, f.from_seq) for f in check.findings] == [
        (AnchorFindingKind.NOT_FOUND, 1),
        (AnchorFindingKind.NOT_FOUND, 6),
    ]
    assert check.anchors_verified == 0


def test_unreadable_witness_record_is_reported(anchored: Session, witness: LocalFileAnchor) -> None:
    with witness.path.open("ab") as file:
        file.write(b"garbage\n")
    check = check_anchors(anchored, witness)
    [finding] = check.findings
    assert finding.kind is AnchorFindingKind.UNREADABLE
    assert (finding.from_seq, finding.to_seq) == (None, None)
    assert check.anchors_verified == 2


def test_rows_for_another_kind_of_witness_are_skipped(
    db_session: Session, witness: LocalFileAnchor, tmp_path: Path
) -> None:
    class OtherWitness(LocalFileAnchor):
        anchor_type = "other"

    add_events(db_session, 2)
    anchor_new_entries(db_session, OtherWitness(tmp_path / "other.jsonl"))
    check = check_anchors(db_session, witness)
    assert check.ok
    assert (check.skipped, check.anchors_verified) == (1, 0)


def test_anchor_row_without_its_event_is_not_logged(
    db_session: Session, witness: LocalFileAnchor
) -> None:
    add_events(db_session, 2)
    db_session.add(
        AuditAnchor(
            from_seq=1, to_seq=2, merkle_root="ab" * 32, anchor_type="local_file", anchor_ref="r"
        )
    )
    db_session.flush()
    [finding] = verify_log(db_session).findings
    assert (finding.kind, finding.detail) == (FindingKind.NOT_LOGGED, "no anchor.published event")


def test_anchor_check_runs_even_when_the_chain_is_broken(
    anchored: Session, witness: LocalFileAnchor
) -> None:
    triggers(anchored, "DISABLE")
    owner(anchored, "UPDATE audit_log SET payload_json = '{}' WHERE seq = 8")
    triggers(anchored, "ENABLE")
    anchored.expire_all()
    report = verify_log(anchored, witness)
    assert report.chain.problem is not None
    assert report.chain.problem.seq == 8
    assert not report.cross_checked
    assert report.anchors is not None  # still checked
