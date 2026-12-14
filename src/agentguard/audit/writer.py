"""Appending to the audit log. This is the only code that writes audit entries.

`append()` runs inside the caller's transaction, so an event and the change it records
are committed together or not at all: the log never claims something that did not
happen, and nothing happens without being logged.

Appends are serialised with a transaction-level advisory lock. Whoever holds it reads
the newest entry and adds the next one; the lock is released when the caller commits or
rolls back. Without it, two transactions could read the same newest entry and both try
to add the next seq; the database would refuse the second (primary key and link trigger,
migration 0006), but as an error rather than a wait.

Lock order: take the audit lock last. Callers that also lock rows (e.g. a delegation
FOR UPDATE) must do so before calling `append()`, so two transactions never wait on
each other in opposite orders.
"""

import datetime as dt
import hashlib

from sqlalchemy import select, text
from sqlalchemy.orm import Session

from agentguard.core.canonical import JsonValue
from agentguard.core.hashchain import build_entry
from agentguard.db.models import AuditLogEntry

# Advisory lock keys are one bigint shared by the whole database, so derive ours from a
# name rather than picking a small number another feature might also pick.
AUDIT_LOCK_KEY = int.from_bytes(
    hashlib.sha256(b"agentguard.audit_log").digest()[:8], "big", signed=True
)


def append(
    session: Session,
    event_type: str,
    actor: str,
    payload: JsonValue,
    *,
    now: dt.datetime | None = None,
) -> AuditLogEntry:
    """Add one entry to the end of the log and flush it. The caller commits.

    Raises `ChainError` for a malformed event type or actor and `CanonicalJSONError` for a
    payload that is not canonical JSON (e.g. contains a float); nothing is written then.
    """
    session.execute(text("SELECT pg_advisory_xact_lock(:key)"), {"key": AUDIT_LOCK_KEY})
    # Read after taking the lock: under READ COMMITTED each statement sees the latest
    # commits, so this is the true newest entry and nobody else can add one until we finish.
    last = session.scalars(
        select(AuditLogEntry).order_by(AuditLogEntry.seq.desc()).limit(1)
    ).first()
    previous = last.to_entry() if last else None

    created_at = now or dt.datetime.now(dt.UTC)
    if previous and created_at < previous.created_at:
        # The clock stepped back (e.g. an NTP correction). Keep times in log order.
        created_at = previous.created_at

    row = AuditLogEntry.from_entry(build_entry(previous, created_at, event_type, actor, payload))
    session.add(row)
    session.flush()
    return row
