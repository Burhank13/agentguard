"""Reading the log streams it through a server-side cursor. Stopping early (a broken chain,
a full page) must close that cursor at once, not leave it open until garbage collection.

Found in the fresh-clone dry run: psycopg warned "ServerCursor ... was deleted while still
open" after the tamper scenario's tests.
"""

import gc
import warnings
from collections.abc import Callable

import pytest
from sqlalchemy.orm import Session

from agentguard.audit.query import read_entries
from agentguard.audit.verifier import verify_log
from tests.audit.test_verifier import tamper
from tests.audit_world import build_world

pytestmark = pytest.mark.db


def resource_warnings(action: Callable[[], object]) -> list[str]:
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", ResourceWarning)
        action()
        gc.collect()  # anything left open is deleted now, and warns
    return [str(w.message) for w in caught if issubclass(w.category, ResourceWarning)]


def test_the_verifier_closes_its_stream_at_a_break(db_session: Session) -> None:
    build_world(db_session)  # 7 entries
    tamper(
        db_session,
        "UPDATE audit_log SET actor = 'someone-else' WHERE seq = 2",
        bypass="audit_log.audit_log_refuse_change",
    )

    def verify() -> None:
        report = verify_log(db_session)
        assert report.chain.problem is not None and report.chain.problem.seq == 2

    assert resource_warnings(verify) == []


def test_a_page_of_the_log_closes_its_stream(db_session: Session) -> None:
    build_world(db_session)

    def first_page() -> None:
        page = read_entries(db_session, limit=2)
        assert page.next_from_seq == 3

    assert resource_warnings(first_page) == []
