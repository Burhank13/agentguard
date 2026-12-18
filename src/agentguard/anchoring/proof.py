"""Proving that one audit entry is covered by an anchor.

The proof is a Merkle path from the entry's hash up to the root the witness holds. Anyone
with the path, the entry hash and the witness's record can check it without the rest of
the log (`core.merkle.verify_inclusion`).

The root, the range and so the tree size come from the witness's record, never from our
`anchors` table: a path also verifies against trees of other sizes, so the size must come
from someone who cannot be edited (see `core.merkle`).

A proof can be built and still fail to verify: that means the log no longer gives the
root the witness holds, i.e. it was rewritten after anchoring. Callers check
`proof.verifies` and `proof.entry_intact`.
"""

import datetime as dt
from dataclasses import dataclass

from sqlalchemy import select
from sqlalchemy.orm import Session

from agentguard.anchoring.base import Anchor, AnchorError, AnchorRecord, ListableAnchor
from agentguard.core.hashchain import verify_chain
from agentguard.core.merkle import inclusion_proof, verify_inclusion
from agentguard.db.models import AuditAnchor, AuditLogEntry


class ProofError(AnchorError):
    """No proof can be built: no such entry, not anchored yet, or anchored entries gone."""


@dataclass(frozen=True)
class InclusionProof:
    seq: int
    entry_hash: str
    entry_intact: bool  # the entry's contents still hash to entry_hash, linked to the last
    anchor_type: str
    anchor_ref: str
    from_seq: int  # the anchored range and root, as the witness holds them
    to_seq: int
    root: str
    anchored_at: dt.datetime
    path: tuple[str, ...]  # sibling hashes, leaf to root

    @property
    def index(self) -> int:
        return self.seq - self.from_seq

    @property
    def tree_size(self) -> int:
        return self.to_seq - self.from_seq + 1

    @property
    def verifies(self) -> bool:
        return verify_inclusion(
            self.entry_hash, self.index, self.tree_size, list(self.path), self.root
        )


def prove_entry(session: Session, anchor: Anchor, seq: int) -> InclusionProof:
    """The proof that entry `seq` is in an anchored range. Raises `ProofError` if it cannot
    be built."""
    row = session.get(AuditLogEntry, seq)
    if row is None:
        raise ProofError(f"no audit entry with seq {seq}")
    candidates, unreadable = _records_covering(session, anchor, seq)
    if not candidates and unreadable:
        raise ProofError(
            f"our anchors table covers seq {seq}, but the witness has no readable record "
            "for it; run `agentguard audit verify`"
        )
    if not candidates:
        raise ProofError(f"seq {seq} is not anchored yet; run `agentguard anchor run`")

    previous = session.get(AuditLogEntry, seq - 1)
    entry_intact = verify_chain(
        [row.to_entry()], after=previous.to_entry() if previous else None
    ).ok

    proofs = [_build(session, anchor, seq, row.entry_hash, entry_intact, *c) for c in candidates]
    # Normally exactly one. An extra one is a witness record whose commit failed (see
    # `anchoring.service`); either is a valid proof, so prefer one that verifies.
    return next((p for p in proofs if p.verifies), proofs[0])


def _records_covering(
    session: Session, anchor: Anchor, seq: int
) -> tuple[list[tuple[str, AnchorRecord]], int]:
    """(ref, record) for every witness record whose range includes `seq`, oldest first;
    and how many of our rows covering `seq` the witness could not answer for."""
    found: dict[str, AnchorRecord] = {}
    unreadable = 0
    if isinstance(anchor, ListableAnchor):
        found.update(
            (ref, record)
            for ref, record in anchor.records()
            if isinstance(record, AnchorRecord) and record.from_seq <= seq <= record.to_seq
        )
    rows = session.scalars(
        select(AuditAnchor.anchor_ref).where(
            AuditAnchor.anchor_type == anchor.anchor_type,
            AuditAnchor.from_seq <= seq,
            AuditAnchor.to_seq >= seq,
        )
    )
    for ref in rows:
        if ref in found:
            continue
        try:
            record = anchor.fetch(ref)
        except AnchorError:  # the anchor check reports which, and why
            unreadable += 1
            continue
        if record.from_seq <= seq <= record.to_seq:  # the witness's range, not our row's
            found[ref] = record
    return sorted(found.items(), key=lambda item: item[1].from_seq), unreadable


def _build(
    session: Session,
    anchor: Anchor,
    seq: int,
    entry_hash: str,
    entry_intact: bool,
    ref: str,
    record: AnchorRecord,
) -> InclusionProof:
    hashes = list(
        session.scalars(
            select(AuditLogEntry.entry_hash)
            .where(AuditLogEntry.seq.between(record.from_seq, record.to_seq))
            .order_by(AuditLogEntry.seq)
        )
    )
    if len(hashes) < record.size:
        raise ProofError(
            f"{record.size - len(hashes)} of the {record.size} entries anchored in "
            f"seq {record.from_seq}..{record.to_seq} are gone; run `agentguard audit verify`"
        )
    return InclusionProof(
        seq=seq,
        entry_hash=entry_hash,
        entry_intact=entry_intact,
        anchor_type=anchor.anchor_type,
        anchor_ref=ref,
        from_seq=record.from_seq,
        to_seq=record.to_seq,
        root=record.root,
        anchored_at=record.anchored_at,
        path=tuple(inclusion_proof(hashes, seq - record.from_seq)),
    )
