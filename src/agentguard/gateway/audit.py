"""HTTP endpoints for reading and verifying the audit log. Operator only.

Entries are returned exactly as stored (`payload_json` is the hashed text and
`created_at` the hashed timestamp form), so a client can recompute every hash itself
rather than trust this server's verdict.
"""

import uuid
from typing import Annotated

from fastapi import APIRouter, Depends, Query
from pydantic import BaseModel
from sqlalchemy.orm import Session

from agentguard.audit.query import DEFAULT_PAGE, MAX_PAGE, read_entries
from agentguard.audit.verifier import AuditReport, verify_database
from agentguard.core.hashchain import AuditEntry, format_timestamp
from agentguard.db.session import get_engine, get_session
from agentguard.gateway.auth import require_operator

# Router-level, so the token is checked before any other dependency (or query) runs.
router = APIRouter(prefix="/audit", tags=["audit"], dependencies=[Depends(require_operator)])


class EntryView(BaseModel):
    seq: int
    created_at: str  # exactly as hashed, e.g. 2026-12-14T09:00:00.250000Z
    event_type: str
    actor: str
    payload_json: str  # exactly as hashed
    payload_hash: str
    prev_hash: str
    entry_hash: str


class PageView(BaseModel):
    entries: list[EntryView]
    next_from_seq: int | None


class ChainBreakView(BaseModel):
    seq: int
    reason: str
    detail: str


class FindingView(BaseModel):
    kind: str
    subject: str
    seq: int | None
    detail: str


class VerifyView(BaseModel):
    ok: bool
    entries_checked: int
    last_seq: int
    last_hash: str
    chain_problem: ChainBreakView | None
    cross_checked: bool
    findings: list[FindingView]


def run_verification() -> AuditReport:
    """The full check, in its own read-only snapshot of the database."""
    return verify_database(get_engine())


@router.get("")
def list_entries(
    session: Annotated[Session, Depends(get_session)],
    agent_id: uuid.UUID | None = None,
    from_seq: Annotated[int, Query(ge=1)] = 1,
    limit: Annotated[int, Query(ge=1, le=MAX_PAGE)] = DEFAULT_PAGE,
) -> PageView:
    """Entries from `from_seq` on, oldest first; only those about `agent_id` if given."""
    page = read_entries(session, agent_id=agent_id, from_seq=from_seq, limit=limit)
    return PageView(
        entries=[_entry_view(e) for e in page.entries], next_from_seq=page.next_from_seq
    )


@router.get("/verify")
def verify(report: Annotated[AuditReport, Depends(run_verification)]) -> VerifyView:
    """Recompute the chain and cross-check the database. 200 either way; see `ok`."""
    problem = report.chain.problem
    return VerifyView(
        ok=report.ok,
        entries_checked=report.chain.entries_checked,
        last_seq=report.chain.last_seq,
        last_hash=report.chain.last_hash,
        chain_problem=(
            ChainBreakView(seq=problem.seq, reason=problem.reason, detail=problem.detail)
            if problem
            else None
        ),
        cross_checked=report.cross_checked,
        findings=[
            FindingView(kind=f.kind, subject=f.subject, seq=f.seq, detail=f.detail)
            for f in report.findings
        ],
    )


def _entry_view(entry: AuditEntry) -> EntryView:
    return EntryView(
        seq=entry.seq,
        created_at=format_timestamp(entry.created_at),
        event_type=entry.event_type,
        actor=entry.actor,
        payload_json=entry.payload_json,
        payload_hash=entry.payload_hash,
        prev_hash=entry.prev_hash,
        entry_hash=entry.entry_hash,
    )
