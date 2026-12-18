"""Fixtures shared by the anchor check and inclusion proof tests."""

from pathlib import Path

import pytest
from sqlalchemy.orm import Session

from agentguard.anchoring.base import AnchorRecord
from agentguard.anchoring.local_file import LocalFileAnchor
from agentguard.anchoring.service import anchor_new_entries
from agentguard.audit.writer import append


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
