"""The "Verify integrity" button: the same check as `audit verify`, shown on a page.

The app runs on the owner's session here, so tests can tamper the way an insider would
(see tests/audit/test_verifier.py) and see what the page then says.
"""

import datetime as dt
import re
from collections.abc import Iterator
from pathlib import Path

import httpx
import pytest
from fastapi.testclient import TestClient
from sqlalchemy.orm import Session

from agentguard.anchoring.base import Anchor, AnchorError
from agentguard.anchoring.local_file import LocalFileAnchor
from agentguard.anchoring.service import anchor_new_entries
from agentguard.audit import events
from agentguard.audit.verifier import AuditReport, verify_log
from agentguard.audit.writer import append
from agentguard.dashboard.routes import get_anchor_factory, get_verifier
from agentguard.db.session import get_session
from agentguard.gateway.app import app
from agentguard.monitor.breaker import freeze
from tests.audit.test_verifier import seq_of, tamper
from tests.audit_world import World, build_world
from tests.dashboard.test_pages import TOKEN, goes_to_login, log_in, page, use_token

pytestmark = pytest.mark.db

ORIGIN = {"Origin": "http://testserver"}


class Spy:
    """The verifier, run on the test's owner session, counting how often it was asked."""

    def __init__(self, session: Session) -> None:
        self.session = session
        self.calls = 0

    def __call__(self, anchor: Anchor | None) -> AuditReport:
        self.calls += 1
        return verify_log(self.session, anchor)


@pytest.fixture
def spy(db_session: Session) -> Spy:
    return Spy(db_session)


@pytest.fixture
def browser(db_session: Session, spy: Spy) -> Iterator[TestClient]:
    app.dependency_overrides[get_session] = lambda: db_session
    app.dependency_overrides[get_verifier] = lambda: spy
    app.dependency_overrides[get_anchor_factory] = lambda: lambda: None  # ANCHOR_TYPE=none
    use_token(TOKEN)
    client = TestClient(app, follow_redirects=False)
    assert log_in(client).status_code == 303
    yield client
    app.dependency_overrides.clear()


@pytest.fixture
def world(db_session: Session) -> World:
    return build_world(db_session)  # 7 log entries


def use_witness(anchor: Anchor) -> None:
    app.dependency_overrides[get_anchor_factory] = lambda: lambda: anchor


def verify(browser: TestClient, *, csrf: str | None = "") -> httpx.Response:
    """Press the button. `csrf` "" means the page's own token."""
    if csrf == "":
        [csrf] = re.findall(r'name="csrf" value="([^"]+)"', page(browser, "/dashboard/integrity"))
    data = {"other": "x"} if csrf is None else {"csrf": csrf}
    return browser.post("/dashboard/integrity", data=data, headers=ORIGIN)


def result(browser: TestClient) -> str:
    response = verify(browser)
    assert response.status_code == 200, response.text
    return response.text


# --- the button -----------------------------------------------------------------------


def test_the_page_only_offers_the_button(browser: TestClient, spy: Spy) -> None:
    html = page(browser, "/dashboard/integrity")
    assert '<form method="post" action="/dashboard/integrity">' in html
    assert "Verify integrity</button>" in html
    assert spy.calls == 0  # loading the page checks nothing


def test_the_check_needs_a_login(browser: TestClient, spy: Spy) -> None:
    browser.cookies.clear()
    assert goes_to_login(browser.get("/dashboard/integrity"))
    assert goes_to_login(browser.post("/dashboard/integrity", data={"csrf": "x"}))
    assert spy.calls == 0


@pytest.mark.parametrize("csrf", [None, "wrong"])
def test_the_check_needs_the_csrf_token(browser: TestClient, spy: Spy, csrf: str | None) -> None:
    assert verify(browser, csrf=csrf).status_code == 403
    assert spy.calls == 0


# --- what it reports ------------------------------------------------------------------


def test_an_untouched_database_is_intact(browser: TestClient, world: World, spy: Spy) -> None:
    html = result(browser)
    assert spy.calls == 1
    assert "Intact: no tampering found." in html and "tone-ok" in html
    assert "Intact: 7 entries, last seq 7." in html
    assert re.search(r"Head hash <code>[0-9a-f]{64}</code>", html)
    assert "matches the log" in html
    # Honest about what was not checked.
    assert "Not checked: no witness is configured" in html


def test_a_quietly_lifted_freeze_is_found(
    browser: TestClient, world: World, db_session: Session
) -> None:
    """The insider sets a frozen agent active again, without an event."""
    freeze(
        db_session,
        world.agent.id,
        reason="velocity",
        actor=events.GATEWAY,
        now=dt.datetime.now(dt.UTC),
    )
    tamper(
        db_session,
        "UPDATE agents SET status = 'active', frozen_at = NULL, freeze_id = NULL WHERE id = :id",
        id=world.agent.id,
    )
    html = result(browser)
    assert "TAMPERING OR A PROBLEM FOUND" in html and "tone-bad" in html
    assert "The database does not match the log (1 findings):" in html
    assert f"<code>agent:{world.agent.id}</code>" in html
    assert "ROW_CHANGED" in html and "differs from log: status, frozen_at, freeze_id" in html


def test_an_edited_log_entry_breaks_the_chain(
    browser: TestClient, world: World, db_session: Session
) -> None:
    seq = seq_of(db_session, "action.decided", action_id=str(world.paid.id))
    tamper(
        db_session,
        "UPDATE audit_log SET payload_json = replace(payload_json, '2000', '200') WHERE seq = :seq",
        bypass="audit_log.audit_log_refuse_change",
        seq=seq,
    )
    html = result(browser)
    assert "TAMPERING OR A PROBLEM FOUND" in html
    assert f"Broken at seq {seq}:" in html
    assert "Not checked: the log is broken" in html


# --- the outside witness --------------------------------------------------------------


def test_anchored_entries_are_checked_against_the_witness(
    browser: TestClient, world: World, db_session: Session, tmp_path: Path
) -> None:
    witness = LocalFileAnchor(tmp_path / "anchors.jsonl")
    anchor_new_entries(db_session, witness)  # anchors 1..7 (and logs anchor.published, 8)
    append(db_session, "test.event", "cli", {"i": 1})  # 9: not anchored yet
    use_witness(witness)
    html = result(browser)
    assert "Intact: no tampering found." in html
    assert "1 anchors (local_file, from the witness's own list) match the witness" in html
    assert "covering up to seq 7" in html
    assert "Not anchored yet: seq 8 to 9" in html


def test_a_witness_that_does_not_know_our_anchor_is_reported(
    browser: TestClient, world: World, db_session: Session, tmp_path: Path
) -> None:
    """Our anchors table names an anchor the witness never saw."""
    anchor_new_entries(db_session, LocalFileAnchor(tmp_path / "real.jsonl"))
    use_witness(LocalFileAnchor(tmp_path / "other.jsonl"))
    html = result(browser)
    assert "TAMPERING OR A PROBLEM FOUND" in html
    assert "The log does not match the witness (1 findings):" in html
    assert "1 to 7" in html


def test_a_witness_that_cannot_be_set_up_is_not_called_intact(
    browser: TestClient, world: World
) -> None:
    def broken() -> Anchor:
        raise AnchorError("cannot read ANCHOR_TSA_CERTS")

    app.dependency_overrides[get_anchor_factory] = lambda: broken
    html = result(browser)
    assert "TAMPERING OR A PROBLEM FOUND" in html
    assert "The configured witness cannot be used: cannot read ANCHOR_TSA_CERTS" in html
    assert "Intact: 7 entries" in html  # the other checks still ran
