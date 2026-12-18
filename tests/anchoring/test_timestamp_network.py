"""TimestampAnchor against FreeTSA, live. Skipped unless `pytest --run-network`.

Each test sends FreeTSA one SHA-256 digest of a statement about test data: nothing else.
"""

import hashlib
import os
from pathlib import Path

import pytest
from sqlalchemy.orm import Session

from agentguard.anchoring.check import AnchorFindingKind, check_anchors
from agentguard.anchoring.proof import prove_entry
from agentguard.anchoring.service import anchor_new_entries
from agentguard.anchoring.timestamp import TimestampAnchor, load_certificates
from agentguard.db.models import AuditAnchor
from tests.anchoring.conftest import add_events
from tests.anchoring.test_check import rewrite_in_place

pytestmark = pytest.mark.network

FREETSA = "https://freetsa.org/tsr"
CA = Path(__file__).parent / "data" / "freetsa_cacert.pem"


@pytest.fixture
def tsa(tmp_path: Path) -> TimestampAnchor:
    return TimestampAnchor(FREETSA, load_certificates(CA), tmp_path / "tokens.jsonl")


def test_publish_and_fetch_a_fresh_token(tsa: TimestampAnchor) -> None:
    root = hashlib.sha256(os.urandom(16)).hexdigest()
    ref = tsa.publish(root, 3, 9)  # with a nonce, as in production
    record = tsa.fetch(ref)
    assert (record.root, record.from_seq, record.to_seq) == (root, 3, 9)


@pytest.mark.db
def test_full_rewrite_is_caught_by_the_tsa(db_session: Session, tsa: TimestampAnchor) -> None:
    add_events(db_session, 5)
    row = anchor_new_entries(db_session, tsa)
    assert row is not None and row.anchor_type == "rfc3161"
    assert check_anchors(db_session, tsa).ok
    assert prove_entry(db_session, tsa, 3).verifies

    rewrite_in_place(db_session, {3: {"i": 999}})
    check = check_anchors(db_session, tsa)
    assert [f.kind for f in check.findings] == [AnchorFindingKind.ROOT_MISMATCH]


@pytest.mark.db
def test_our_row_alone_still_verifies_without_the_token_file(
    db_session: Session, tsa: TimestampAnchor
) -> None:
    """The ref is the token: losing the token file loses no evidence we still hold."""
    add_events(db_session, 5)
    anchor_new_entries(db_session, tsa)
    tsa.token_file.unlink()
    check = check_anchors(db_session, tsa)
    assert check.ok
    assert (check.anchors_verified, check.anchored_through) == (1, 5)
    assert db_session.query(AuditAnchor).count() == 1
