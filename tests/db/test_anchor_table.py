"""The anchors table: append-only, contiguous ranges, only over entries that exist."""

import uuid

import pytest
from sqlalchemy import text
from sqlalchemy.exc import DBAPIError, IntegrityError, ProgrammingError
from sqlalchemy.orm import Session

from agentguard.db.models import AuditAnchor
from tests.db.test_app_role import CHECK_VIOLATION, INSUFFICIENT_PRIVILEGE, sqlstate
from tests.db.test_audit_table import make_chain, store

pytestmark = pytest.mark.db

ROOT = "ab" * 32


def add_anchor(session: Session, from_seq: int, to_seq: int, **overrides: str) -> AuditAnchor:
    values = {"merkle_root": ROOT, "anchor_type": "local_file", "anchor_ref": "ref"}
    values.update(overrides)
    anchor = AuditAnchor(from_seq=from_seq, to_seq=to_seq, **values)
    session.add(anchor)
    session.flush()
    return anchor


@pytest.fixture
def log_of_10(app_session: Session) -> Session:
    store(app_session, *make_chain(10))
    return app_session


def test_app_login_records_contiguous_anchors(log_of_10: Session) -> None:
    first = add_anchor(log_of_10, 1, 4)
    second = add_anchor(log_of_10, 5, 5)  # a single entry is a range too
    third = add_anchor(log_of_10, 6, 10)
    assert isinstance(first.id, uuid.UUID)
    assert first.created_at is not None
    assert [a.to_seq for a in (first, second, third)] == [4, 5, 10]


@pytest.mark.parametrize(
    ("ranges", "bad"),
    [
        ([], (2, 4)),  # the first anchor must start at 1
        ([(1, 4)], (6, 8)),  # skips entry 5
        ([(1, 4)], (4, 8)),  # overlaps entry 4
        ([(1, 4)], (1, 4)),  # the same range again
        ([(1, 4), (5, 8)], (5, 10)),  # starts inside an earlier range
    ],
)
def test_only_the_next_range_is_accepted(
    log_of_10: Session, ranges: list[tuple[int, int]], bad: tuple[int, int]
) -> None:
    for from_seq, to_seq in ranges:
        add_anchor(log_of_10, from_seq, to_seq)
    with pytest.raises(DBAPIError, match="anchor must start at seq") as caught:
        add_anchor(log_of_10, *bad)
    assert sqlstate(caught.value) == CHECK_VIOLATION


def test_range_must_end_at_an_existing_entry(log_of_10: Session) -> None:
    with pytest.raises(IntegrityError, match="fk_anchors_to_seq_audit_log"):
        add_anchor(log_of_10, 1, 11)


def test_cannot_anchor_an_empty_log(app_session: Session) -> None:
    with pytest.raises(IntegrityError, match="fk_anchors"):
        add_anchor(app_session, 1, 1)


@pytest.mark.parametrize(
    ("from_seq", "to_seq", "overrides", "constraint"),
    [
        (1, 0, {}, "ck_anchors_range"),
        (1, 3, {"merkle_root": "AB" * 32}, "ck_anchors_merkle_root"),
        (1, 3, {"merkle_root": "ab"}, "ck_anchors_merkle_root"),
        (1, 3, {"anchor_type": "Local File"}, "ck_anchors_anchor_type"),
        (1, 3, {"anchor_ref": ""}, "ck_anchors_anchor_ref"),
    ],
)
def test_check_constraints(
    log_of_10: Session,
    from_seq: int,
    to_seq: int,
    overrides: dict[str, str],
    constraint: str,
) -> None:
    with pytest.raises(IntegrityError, match=constraint):
        add_anchor(log_of_10, from_seq, to_seq, **overrides)


@pytest.mark.parametrize(
    "statement",
    [
        "UPDATE anchors SET merkle_root = repeat('c', 64)",
        "DELETE FROM anchors",
        "TRUNCATE anchors",
    ],
)
def test_app_login_cannot_change_anchors(log_of_10: Session, statement: str) -> None:
    add_anchor(log_of_10, 1, 10)
    with pytest.raises(ProgrammingError) as caught:
        log_of_10.execute(text(statement))
    assert sqlstate(caught.value) == INSUFFICIENT_PRIVILEGE


@pytest.mark.parametrize(
    "statement",
    [
        "UPDATE anchors SET merkle_root = repeat('c', 64)",
        "DELETE FROM anchors",
        "TRUNCATE anchors CASCADE",
    ],
)
def test_even_the_owner_cannot_change_anchors(db_session: Session, statement: str) -> None:
    store(db_session, *make_chain(3))
    add_anchor(db_session, 1, 3)
    with pytest.raises(DBAPIError, match="append-only") as caught:
        db_session.execute(text(statement))
    assert sqlstate(caught.value) == CHECK_VIOLATION
