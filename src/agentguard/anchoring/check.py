"""Checking the audit log against what the witness holds.

The hash chain shows the log is internally consistent. It cannot show the log is the
same one that was written: whoever can rewrite every row can recompute every hash. This
check closes that gap. For each anchor, the witness says which root it recorded for which
range; we recompute the root from the entries the database holds now and compare.

Which anchors are checked: every row of our `anchors` table, plus, if the witness can list
what it holds (`ListableAnchor`), every record it has. The second part matters because an
insider can delete our rows; they cannot delete the witness's records.

What is compared is always the witness's version: its root and its range. Our `anchors`
row is only compared with the witness (an edited row is reported), never trusted in place
of it.

Findings, per anchor:
- ROOT_MISMATCH:   the entries in the range no longer give the anchored root (rewritten)
- ENTRIES_MISSING: some anchored entries are gone (e.g. the newest ones were deleted)
- ROW_CHANGED:     our `anchors` row differs from what the witness holds
- NOT_FOUND:       our `anchors` row names a record the witness does not have
- UNREADABLE:      the witness's record cannot be read

The anchor check compares `entry_hash` values. It is only meaningful together with the
chain check, which shows each `entry_hash` matches its entry's contents.
"""

import hashlib
from dataclasses import dataclass
from enum import StrEnum

from sqlalchemy import select
from sqlalchemy.orm import Session

from agentguard.anchoring.base import (
    Anchor,
    AnchorError,
    AnchorNotFoundError,
    AnchorRecord,
    ListableAnchor,
)
from agentguard.core.merkle import merkle_root
from agentguard.db.models import AuditAnchor, AuditLogEntry


class AnchorFindingKind(StrEnum):
    ROOT_MISMATCH = "ROOT_MISMATCH"
    ENTRIES_MISSING = "ENTRIES_MISSING"
    ROW_CHANGED = "ROW_CHANGED"
    NOT_FOUND = "NOT_FOUND"
    UNREADABLE = "UNREADABLE"


@dataclass(frozen=True)
class AnchorFinding:
    kind: AnchorFindingKind
    anchor_ref: str
    from_seq: int | None  # the anchored range, when known
    to_seq: int | None
    detail: str


@dataclass(frozen=True)
class AnchorCheck:
    anchor_type: str
    listed: bool  # True if the witness's own list was checked, not just our rows
    anchors_verified: int  # anchors whose range still gives the anchored root
    anchored_through: int  # highest seq covered by a verified anchor (0: none)
    skipped: int  # our rows for another kind of witness, which this one cannot check
    findings: tuple[AnchorFinding, ...] = ()

    @property
    def ok(self) -> bool:
        return not self.findings


def ref_label(ref: str) -> str:
    """A witness reference short enough to show. An RFC 3161 ref is the whole token."""
    if len(ref) <= 64:
        return ref
    return f"token sha256:{hashlib.sha256(ref.encode()).hexdigest()[:16]} ({len(ref)} chars)"


def check_anchors(session: Session, anchor: Anchor) -> AnchorCheck:
    """Compare the log with every anchor we or the witness know of."""
    rows: dict[str, AuditAnchor] = {}
    skipped = 0
    for row in session.scalars(select(AuditAnchor).order_by(AuditAnchor.from_seq)):
        if row.anchor_type == anchor.anchor_type:
            rows[row.anchor_ref] = row
        else:
            skipped += 1

    held: dict[str, AnchorRecord | AnchorError] = {}
    listed = isinstance(anchor, ListableAnchor)
    if isinstance(anchor, ListableAnchor):
        held.update(anchor.records())
    for ref in rows.keys() - held.keys():
        try:
            held[ref] = anchor.fetch(ref)
        except AnchorError as exc:  # includes AnchorNotFoundError
            held[ref] = exc

    findings: list[AnchorFinding] = []
    verified = 0
    anchored_through = 0
    for ref, record in sorted(held.items(), key=lambda item: _order(item[1], rows.get(item[0]))):
        found = _check_one(session, ref, record, rows.get(ref))
        findings.extend(found)
        if isinstance(record, AnchorRecord) and not _breaks_anchor(found):
            verified += 1
            anchored_through = max(anchored_through, record.to_seq)

    return AnchorCheck(
        anchor_type=anchor.anchor_type,
        listed=listed,
        anchors_verified=verified,
        anchored_through=anchored_through,
        skipped=skipped,
        findings=tuple(findings),
    )


def _check_one(
    session: Session, ref: str, record: AnchorRecord | AnchorError, row: AuditAnchor | None
) -> list[AnchorFinding]:
    """Findings for one anchor: the witness's record against our row and the log."""
    if isinstance(record, AnchorError):
        kind = (
            AnchorFindingKind.NOT_FOUND
            if isinstance(record, AnchorNotFoundError)
            else AnchorFindingKind.UNREADABLE
        )
        from_seq, to_seq = (row.from_seq, row.to_seq) if row else (None, None)
        return [AnchorFinding(kind, ref, from_seq, to_seq, str(record))]

    found: list[AnchorFinding] = []

    def finding(kind: AnchorFindingKind, detail: str) -> None:
        found.append(AnchorFinding(kind, ref, record.from_seq, record.to_seq, detail))

    witness_says = (record.root, record.from_seq, record.to_seq)
    if row is not None and (row.merkle_root, row.from_seq, row.to_seq) != witness_says:
        finding(AnchorFindingKind.ROW_CHANGED, "our anchors row differs from the witness")

    hashes = list(
        session.scalars(
            select(AuditLogEntry.entry_hash)
            .where(AuditLogEntry.seq.between(record.from_seq, record.to_seq))
            .order_by(AuditLogEntry.seq)
        )
    )
    if len(hashes) < record.size:
        finding(
            AnchorFindingKind.ENTRIES_MISSING,
            f"{record.size - len(hashes)} of {record.size} anchored entries are gone",
        )
    elif merkle_root(hashes) != record.root:
        finding(
            AnchorFindingKind.ROOT_MISMATCH,
            "entries no longer match the anchored root: rewritten since anchoring",
        )
    return found


def _breaks_anchor(found: list[AnchorFinding]) -> bool:
    """An edited row of ours does not stop the log matching the witness's root."""
    return any(f.kind is not AnchorFindingKind.ROW_CHANGED for f in found)


def _order(record: AnchorRecord | AnchorError, row: AuditAnchor | None) -> tuple[int, int]:
    """Report anchors in seq order; ones with no known range last."""
    if isinstance(record, AnchorRecord):
        return (record.from_seq, record.to_seq)
    if row is not None:
        return (row.from_seq, row.to_seq)
    return (2**63, 2**63)
