"""Inclusion proofs: one entry, its Merkle path, and the root the witness holds."""

from pathlib import Path

import pytest
from sqlalchemy import select
from sqlalchemy.orm import Session

from agentguard.anchoring.local_file import LocalFileAnchor
from agentguard.anchoring.proof import ProofError, prove_entry
from agentguard.core.merkle import inclusion_proof, verify_inclusion
from agentguard.db.models import AuditLogEntry
from tests.anchoring.conftest import UnlistedWitness, add_events
from tests.anchoring.test_check import owner, rewrite_in_place, triggers

pytestmark = pytest.mark.db

# `anchored`: 1..5 anchored (event at 6), 6..9 anchored (event at 10), 11..12 not anchored.


def entry_hashes(session: Session, from_seq: int, to_seq: int) -> list[str]:
    return list(
        session.scalars(
            select(AuditLogEntry.entry_hash)
            .where(AuditLogEntry.seq.between(from_seq, to_seq))
            .order_by(AuditLogEntry.seq)
        )
    )


@pytest.mark.parametrize(
    ("seq", "span"),
    [(1, (1, 5)), (3, (1, 5)), (5, (1, 5)), (6, (6, 9)), (9, (6, 9))],
)
def test_every_anchored_entry_proves(
    anchored: Session, witness: LocalFileAnchor, seq: int, span: tuple[int, int]
) -> None:
    proof = prove_entry(anchored, witness, seq)
    assert (proof.from_seq, proof.to_seq) == span
    assert proof.verifies and proof.entry_intact
    record = witness.fetch(proof.anchor_ref)
    assert proof.root == record.root  # the witness's root, not ours
    hashes = entry_hashes(anchored, *span)
    assert proof.entry_hash == hashes[seq - span[0]]
    assert list(proof.path) == inclusion_proof(hashes, seq - span[0])


def test_a_proof_checks_with_nothing_but_its_own_fields(
    anchored: Session, witness: LocalFileAnchor
) -> None:
    """What an outsider does: no database, just the proof and the witness's record."""
    proof = prove_entry(anchored, witness, 7)
    record = witness.fetch(proof.anchor_ref)
    index, size = proof.seq - record.from_seq, record.to_seq - record.from_seq + 1
    assert verify_inclusion(proof.entry_hash, index, size, list(proof.path), record.root)


def test_an_unlisted_witness_proves_through_our_rows(
    anchored: Session, witness: LocalFileAnchor
) -> None:
    proof = prove_entry(anchored, UnlistedWitness(witness), 3)
    assert proof.verifies


@pytest.mark.parametrize(("seq", "message"), [(11, "not anchored yet"), (99, "no audit entry")])
def test_no_proof_for_entries_not_anchored(
    anchored: Session, witness: LocalFileAnchor, seq: int, message: str
) -> None:
    with pytest.raises(ProofError, match=message):
        prove_entry(anchored, witness, seq)


def test_nothing_anchored_with_no_witness_file(db_session: Session, tmp_path: Path) -> None:
    add_events(db_session, 2)
    with pytest.raises(ProofError, match="not anchored yet"):
        prove_entry(db_session, LocalFileAnchor(tmp_path / "missing.jsonl"), 1)


# --- after tampering ---------------------------------------------------------------------


def test_proof_fails_after_a_full_rewrite(anchored: Session, witness: LocalFileAnchor) -> None:
    """The rewritten entry still hashes correctly (the chain was rebuilt); the path does
    not reach the witness's root."""
    rewrite_in_place(anchored, {3: {"i": 999}})
    proof = prove_entry(anchored, witness, 3)
    assert proof.entry_intact
    assert not proof.verifies


def test_an_untouched_entry_in_a_rewritten_range_also_fails(
    anchored: Session, witness: LocalFileAnchor
) -> None:
    """Entry 1 is unchanged, but its siblings in the tree are not."""
    rewrite_in_place(anchored, {3: {"i": 999}})
    assert not prove_entry(anchored, witness, 1).verifies


def test_entry_edited_without_rehashing_is_not_intact(
    anchored: Session, witness: LocalFileAnchor
) -> None:
    triggers(anchored, "DISABLE")
    owner(anchored, "UPDATE audit_log SET payload_json = :p WHERE seq = 3", p='{"i":999}')
    triggers(anchored, "ENABLE")
    anchored.expire_all()
    proof = prove_entry(anchored, witness, 3)
    assert proof.verifies  # entry_hash itself was not changed...
    assert not proof.entry_intact  # ...but the contents no longer give it


def test_range_and_root_come_from_the_witness_not_our_row(
    anchored: Session, witness: LocalFileAnchor
) -> None:
    triggers(anchored, "DISABLE")
    owner(anchored, "UPDATE anchors SET merkle_root = :r WHERE from_seq = 1", r="ab" * 32)
    triggers(anchored, "ENABLE")
    proof = prove_entry(anchored, UnlistedWitness(witness), 3)
    assert proof.root != "ab" * 32
    assert proof.verifies


def test_deleted_anchored_entries_give_no_proof(
    anchored: Session, witness: LocalFileAnchor
) -> None:
    triggers(anchored, "DISABLE")
    owner(anchored, "DELETE FROM anchors WHERE from_seq = 6")
    owner(anchored, "DELETE FROM audit_log WHERE seq >= 8")
    triggers(anchored, "ENABLE")
    anchored.expire_all()
    with pytest.raises(ProofError, match=r"2 of the 4 entries anchored in seq 6\.\.9 are gone"):
        prove_entry(anchored, witness, 7)


def test_no_witness_record_for_our_row(anchored: Session, witness: LocalFileAnchor) -> None:
    """Our row alone is not enough: without the witness's record there is no root."""
    witness.path.unlink()
    with pytest.raises(ProofError, match="the witness has no readable record"):
        prove_entry(anchored, witness, 3)
