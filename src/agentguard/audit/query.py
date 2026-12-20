"""Reading the audit log a page at a time, optionally narrowed to one agent.

This only reads: it does not check the hashes. Use the verifier for that.

An agent's history is more than the entries that name it. Payment outcomes carry only an
action id and revocations only a delegation id, so one forward pass notes the agent's
delegations and payments as they appear and then picks up the later events about them.
That works because an id always appears in the log (issue, decision) before any event
that refers back to it (revocation, outcome).
"""

import json
import uuid
from collections.abc import Iterable, Iterator
from dataclasses import dataclass

from sqlalchemy import select
from sqlalchemy.orm import Session

from agentguard.core.hashchain import AuditEntry
from agentguard.db.models import AuditLogEntry

DEFAULT_PAGE = 100
MAX_PAGE = 1_000
READ_BATCH = 1_000


@dataclass(frozen=True)
class Page:
    entries: list[AuditEntry]
    next_from_seq: int | None  # pass as from_seq for the next page; None at the end


def read_entries(
    session: Session,
    *,
    agent_id: uuid.UUID | None = None,
    from_seq: int = 1,
    limit: int = DEFAULT_PAGE,
) -> Page:
    """Up to `limit` entries with seq >= `from_seq`, oldest first."""
    if from_seq < 1 or not 1 <= limit <= MAX_PAGE:
        raise ValueError(f"from_seq must be >= 1 and limit 1-{MAX_PAGE}")
    # For one agent, read from the start: its delegations and payments may have appeared
    # before from_seq, and later entries refer back to them.
    start = from_seq if agent_id is None else 1
    query = select(AuditLogEntry).where(AuditLogEntry.seq >= start).order_by(AuditLogEntry.seq)
    rows = session.scalars(query.execution_options(yield_per=READ_BATCH))
    stream: Iterable[AuditEntry] = (row.to_entry() for row in rows)
    if agent_id is not None:
        stream = related_to_agent(stream, agent_id)

    found: list[AuditEntry] = []
    try:
        for entry in stream:
            if entry.seq < from_seq:
                continue
            found.append(entry)
            if len(found) > limit:  # one extra tells us whether there is a next page
                break
    finally:
        rows.close()  # a full page stops early: release the server-side cursor now
    if len(found) > limit:
        return Page(found[:limit], next_from_seq=found[limit].seq)
    return Page(found, next_from_seq=None)


def related_to_agent(entries: Iterable[AuditEntry], agent_id: uuid.UUID) -> Iterator[AuditEntry]:
    """The entries about one agent, from a stream in seq order starting at seq 1."""
    agent = str(agent_id)
    delegations: set[str] = set()
    actions: set[str] = set()
    for entry in entries:
        try:
            payload = json.loads(entry.payload_json)
        except ValueError:
            payload = None
        if not isinstance(payload, dict):
            payload = {}  # unreadable (tampered) payloads can still match on the actor
        delegation_id = _text(payload.get("delegation_id"))
        action_id = _text(payload.get("action_id"))

        if entry.actor == f"agent:{agent}" or payload.get("agent_id") == agent:
            # The agent's own registration, its delegations' issue, its payment decisions.
            if delegation_id:
                delegations.add(delegation_id)
            if action_id:
                actions.add(action_id)
            yield entry
        elif delegation_id in delegations or action_id in actions:
            yield entry


def _text(value: object) -> str | None:
    """Ids are strings; anything else (null, or junk in a tampered entry) matches nothing."""
    return value if isinstance(value, str) else None
