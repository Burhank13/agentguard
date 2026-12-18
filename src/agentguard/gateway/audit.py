"""HTTP endpoints for reading and verifying the audit log. Operator only.

Entries are returned exactly as stored (`payload_json` is the hashed text and
`created_at` the hashed timestamp form), so a client can recompute every hash itself
rather than trust this server's verdict.
"""

import uuid
from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, Query
from pydantic import BaseModel
from sqlalchemy.orm import Session

from agentguard.anchoring.base import AnchorError
from agentguard.anchoring.check import AnchorCheck
from agentguard.anchoring.factory import get_anchor
from agentguard.audit.query import DEFAULT_PAGE, MAX_PAGE, read_entries
from agentguard.audit.verifier import AuditReport, verify_database
from agentguard.config import Settings, get_settings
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


class AnchorFindingView(BaseModel):
    kind: str
    anchor_ref: str
    from_seq: int | None
    to_seq: int | None
    detail: str


class AnchorCheckView(BaseModel):
    ok: bool
    anchor_type: str
    listed: bool  # the witness's own list was checked, not just our anchors table
    anchors_verified: int
    anchored_through: int  # entries after this seq are protected by the chain only
    skipped: int
    findings: list[AnchorFindingView]


class VerifyView(BaseModel):
    ok: bool
    entries_checked: int
    last_seq: int
    last_hash: str
    chain_problem: ChainBreakView | None
    cross_checked: bool
    findings: list[FindingView]
    anchors: AnchorCheckView | None  # None when ANCHOR_TYPE=none


def run_verification(settings: Annotated[Settings, Depends(get_settings)]) -> AuditReport:
    """The full check, in its own read-only snapshot of the database."""
    try:
        anchor = get_anchor(settings)
    except AnchorError as exc:  # e.g. the TSA's certificate file cannot be read
        raise HTTPException(503, f"the configured witness cannot be used: {exc}") from None
    return verify_database(get_engine(), anchor)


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
    """Recompute the chain, cross-check the database and check the log against the witness.
    200 either way; see `ok`."""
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
        anchors=_anchor_view(report.anchors) if report.anchors else None,
    )


def _anchor_view(check: AnchorCheck) -> AnchorCheckView:
    return AnchorCheckView(
        ok=check.ok,
        anchor_type=check.anchor_type,
        listed=check.listed,
        anchors_verified=check.anchors_verified,
        anchored_through=check.anchored_through,
        skipped=check.skipped,
        findings=[
            AnchorFindingView(
                kind=f.kind,
                anchor_ref=f.anchor_ref,
                from_seq=f.from_seq,
                to_seq=f.to_seq,
                detail=f.detail,
            )
            for f in check.findings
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
