"""Anchoring run: publish a Merkle root over the audit entries not anchored yet.

One run:
1. takes the anchoring lock, so two runs never anchor the same entries;
2. reads the entries after the last anchored seq (at most `max_entries`);
3. re-checks their hash chain, linking on from the last anchored entry, and refuses to
   anchor a broken chain (an anchor over tampered entries would vouch for them);
4. publishes the root to the witness, and reads it back to confirm the witness holds
   exactly that root and range;
5. records an `anchors` row and an `anchor.published` audit event.

It runs in the caller's transaction and the caller commits. The witness is written before
the commit, so if the commit fails the witness holds a record we have no row for. That is
harmless: the next run anchors the same entries again under a new reference.

Each run also logs an `anchor.published` event, which only the next run can anchor. A run
whose only new entries are such events does nothing, so an idle log does not keep growing
by one anchor event per run.
"""

import hashlib

from sqlalchemy import func, select, text
from sqlalchemy.orm import Session

from agentguard.anchoring.base import Anchor, AnchorError
from agentguard.audit import events
from agentguard.audit.events import EventType
from agentguard.core.hashchain import verify_chain
from agentguard.core.merkle import merkle_root
from agentguard.db.models import AuditAnchor, AuditLogEntry

# Same scheme as the audit writer's lock key, under a different name.
ANCHOR_LOCK_KEY = int.from_bytes(
    hashlib.sha256(b"agentguard.anchors").digest()[:8], "big", signed=True
)
DEFAULT_MAX_ENTRIES = 10_000


def anchor_new_entries(
    session: Session, anchor: Anchor, *, max_entries: int = DEFAULT_MAX_ENTRIES
) -> AuditAnchor | None:
    """Anchor the entries after the last anchored one. Returns the new anchor, or None if
    there was nothing to anchor. Raises `AnchorError` if the chain is broken or the
    witness fails; nothing is recorded then. The caller commits.
    """
    if max_entries < 1:
        raise ValueError("max_entries must be at least 1")

    # Taken before the audit writer's lock (which `anchor_published` takes last).
    session.execute(text("SELECT pg_advisory_xact_lock(:key)"), {"key": ANCHOR_LOCK_KEY})
    last_anchored = session.scalar(select(func.max(AuditAnchor.to_seq))) or 0
    rows = list(
        session.scalars(
            select(AuditLogEntry)
            .where(AuditLogEntry.seq > last_anchored)
            .order_by(AuditLogEntry.seq)
            .limit(max_entries)
        )
    )
    if all(row.event_type == EventType.ANCHOR_PUBLISHED for row in rows):
        return None  # nothing, or only the record of the previous run

    previous = session.get(AuditLogEntry, last_anchored) if last_anchored else None
    if last_anchored and previous is None:
        raise AnchorError(f"refusing to anchor: anchored entry {last_anchored} is missing")
    chain = verify_chain(
        (row.to_entry() for row in rows), after=previous.to_entry() if previous else None
    )
    if chain.problem is not None:
        raise AnchorError(
            f"refusing to anchor: audit chain broken at seq {chain.problem.seq} "
            f"({chain.problem.reason}: {chain.problem.detail})"
        )

    from_seq, to_seq = rows[0].seq, rows[-1].seq
    root = merkle_root([row.entry_hash for row in rows])
    anchor_ref = anchor.publish(root, from_seq, to_seq)
    held = anchor.fetch(anchor_ref)
    if (held.root, held.from_seq, held.to_seq) != (root, from_seq, to_seq):
        raise AnchorError("the witness does not hold what was just published")

    record = AuditAnchor(
        from_seq=from_seq,
        to_seq=to_seq,
        merkle_root=root,
        anchor_type=anchor.anchor_type,
        anchor_ref=anchor_ref,
    )
    session.add(record)
    session.flush()
    events.anchor_published(session, record)
    return record
