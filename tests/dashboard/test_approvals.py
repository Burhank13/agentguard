"""Approving and rejecting from the dashboard: same rules as the API, plus CSRF defences."""

import datetime as dt
import re
import uuid
from collections.abc import Iterator

import httpx
import pytest
from fastapi.testclient import TestClient
from sqlalchemy import select
from sqlalchemy.orm import Session

from agentguard.approvals.service import Verdict, sign_decision
from agentguard.dashboard.session import COOKIE_NAME, csrf_token, new_session
from agentguard.db.models import ActionRequest, Approval
from agentguard.db.session import get_session
from agentguard.delegation.service import revoke
from agentguard.gateway.actions import get_payment_adapter
from agentguard.gateway.agent_auth import utc_now
from agentguard.gateway.app import app
from agentguard.payments.mock import MockPaymentAdapter
from tests.conftest import audit_events
from tests.dashboard.test_pages import TOKEN, goes_to_login, log_in, page, use_token
from tests.payments.hooked import HookedAdapter
from tests.test_api_pay import Clock, World, pay

pytestmark = pytest.mark.db

ORIGIN = "http://testserver"


@pytest.fixture
def browser(
    app_session: Session, clock: Clock, adapter: MockPaymentAdapter
) -> Iterator[TestClient]:
    app.dependency_overrides[get_session] = lambda: app_session
    app.dependency_overrides[utc_now] = lambda: clock.now
    app.dependency_overrides[get_payment_adapter] = lambda: adapter
    use_token(TOKEN)
    client = TestClient(app, follow_redirects=False)
    assert log_in(client).status_code == 303
    yield client
    app.dependency_overrides.clear()


def waiting_request(browser: TestClient, world: World, clock: Clock) -> uuid.UUID:
    """The agent asks for 60.00, above the 50.00 threshold: it waits for a human."""
    clock.now += dt.timedelta(seconds=10)
    response = pay(browser, world, clock, amount_minor=6_000)
    assert response.status_code == 202, response.text
    return uuid.UUID(response.json()["id"])


def csrf_of(browser: TestClient) -> str:
    [token] = set(re.findall(r'name="csrf" value="([^"]+)"', page(browser, "/dashboard/approvals")))
    return token


def decide(
    browser: TestClient,
    action_id: uuid.UUID,
    verdict: str,
    *,
    csrf: str | None = "",
    origin: str | None = ORIGIN,
) -> httpx.Response:
    """Press a button: `csrf` "" means the page's own token, None means leave it out."""
    # Leaving the token out still sends a form, so the token check is what refuses it.
    data = {"other": "x"} if csrf is None else {"csrf": csrf or csrf_of(browser)}
    headers = {} if origin is None else {"Origin": origin}
    return browser.post(f"/dashboard/approvals/{action_id}/{verdict}", data=data, headers=headers)


def session_csrf(browser: TestClient) -> str:
    """This session's token, for when the page has no form to take it from."""
    cookie = browser.cookies.get(COOKIE_NAME)
    assert cookie
    return csrf_token(TOKEN, cookie)


def status_of(session: Session, action_id: uuid.UUID) -> str:
    return session.get_one(ActionRequest, action_id, populate_existing=True).status


def shown_after(browser: TestClient, response: httpx.Response) -> str:
    assert response.status_code == 303, response.text
    location = response.headers["location"]
    assert location.startswith("/dashboard/approvals?decided=")
    return page(browser, location)


# --- the list -------------------------------------------------------------------------


def test_waiting_requests_are_listed_with_buttons(
    browser: TestClient, world: World, clock: Clock
) -> None:
    action_id = waiting_request(browser, world, clock)
    html = page(browser, "/dashboard/approvals")
    assert "60.00 USD" in html and "trains.example" in html and "booker" in html
    assert f'action="/dashboard/approvals/{action_id}/approve"' in html
    assert f'action="/dashboard/approvals/{action_id}/reject"' in html
    assert 'hx-get="/dashboard/approvals/rows"' in html


def test_the_refreshed_rows_carry_the_csrf_token(
    browser: TestClient, world: World, clock: Clock
) -> None:
    waiting_request(browser, world, clock)
    rows = browser.get("/dashboard/approvals/rows", headers={"HX-Request": "true"}).text
    assert rows.count(f'value="{csrf_of(browser)}"') == 2  # approve and reject forms


def test_nothing_waiting(browser: TestClient) -> None:
    assert "Nothing is waiting for a decision." in page(browser, "/dashboard/approvals")


def test_an_expired_request_has_no_buttons(browser: TestClient, world: World, clock: Clock) -> None:
    action_id = waiting_request(browser, world, clock)
    clock.now += dt.timedelta(hours=1)  # past the 15-minute approval TTL
    html = page(browser, "/dashboard/approvals")
    assert "expired" in html and "too late" in html
    assert f"/dashboard/approvals/{action_id}/approve" not in html


# --- deciding -------------------------------------------------------------------------


def test_approve_pays_and_says_so(
    browser: TestClient,
    world: World,
    clock: Clock,
    app_session: Session,
    adapter: MockPaymentAdapter,
) -> None:
    action_id = waiting_request(browser, world, clock)
    html = shown_after(browser, decide(browser, action_id, "approve"))
    assert "Approved and paid: 60.00 USD to trains.example" in html
    assert status_of(app_session, action_id) == "executed"
    assert [p.amount_minor for p in adapter.payments] == [6_000]

    approval = app_session.scalar(select(Approval).where(Approval.action_request_id == action_id))
    assert approval is not None and approval.decided_by == "dashboard"
    [(_, actor, _)] = audit_events(app_session, "action.approved")
    assert actor == "dashboard"
    assert f"/dashboard/approvals/{action_id}/approve" not in html  # no longer waiting


def test_reject_does_not_pay(
    browser: TestClient,
    world: World,
    clock: Clock,
    app_session: Session,
    adapter: MockPaymentAdapter,
) -> None:
    action_id = waiting_request(browser, world, clock)
    html = shown_after(browser, decide(browser, action_id, "reject"))
    assert "Rejected: 60.00 USD to trains.example will not be paid." in html
    assert status_of(app_session, action_id) == "rejected"
    assert adapter.payments == []
    [(_, actor, _)] = audit_events(app_session, "action.rejected")
    assert actor == "dashboard"


def test_approve_checks_the_policy_again(
    browser: TestClient,
    world: World,
    clock: Clock,
    app_session: Session,
    adapter: MockPaymentAdapter,
) -> None:
    """The delegation was revoked while the request waited: approving cannot pay it."""
    action_id = waiting_request(browser, world, clock)
    revoke(app_session, world.delegation.id, actor="operator")
    html = shown_after(browser, decide(browser, action_id, "approve"))
    assert "Not paid: the gateway rejected it on checking again (DELEGATION_INVALID)" in html
    assert status_of(app_session, action_id) == "rejected"
    assert adapter.payments == []


def test_pressing_approve_twice_pays_once(
    browser: TestClient, world: World, clock: Clock, adapter: MockPaymentAdapter
) -> None:
    action_id = waiting_request(browser, world, clock)
    csrf = csrf_of(browser)
    decide(browser, action_id, "approve", csrf=csrf)
    html = shown_after(browser, decide(browser, action_id, "approve", csrf=csrf))
    assert "Approved and paid" in html
    assert len(adapter.payments) == 1


def test_someone_else_decided_first(
    browser: TestClient, world: World, clock: Clock, app_session: Session
) -> None:
    """The principal rejected it through the API while the operator had the page open."""
    action_id = waiting_request(browser, world, clock)
    csrf = csrf_of(browser)
    signature = sign_decision(action_id, Verdict.REJECT, world.principal_keys.private_key)
    response = browser.post(f"/approvals/{action_id}/reject", json={"signature": signature})
    assert response.status_code == 200, response.text

    html = shown_after(browser, decide(browser, action_id, "approve", csrf=csrf))
    assert f"Already decided by <strong>principal:{world.agent.principal_id}</strong>" in html
    assert "Nothing was changed." in html
    assert status_of(app_session, action_id) == "rejected"


def test_a_provider_without_an_answer_is_reported_as_unknown(
    browser: TestClient, world: World, clock: Clock, app_session: Session
) -> None:
    action_id = waiting_request(browser, world, clock)

    def timeout() -> None:
        raise TimeoutError("provider did not answer")

    app.dependency_overrides[get_payment_adapter] = lambda: HookedAdapter(before_capture=timeout)
    html = shown_after(browser, decide(browser, action_id, "approve"))
    assert "the outcome is unknown. Check with the provider before trying again." in html
    assert status_of(app_session, action_id) == "approved"


def test_an_unknown_request(browser: TestClient) -> None:
    unknown = uuid.uuid4()
    html = shown_after(browser, decide(browser, unknown, "approve", csrf=session_csrf(browser)))
    assert f"There is no payment request <code>{unknown}</code>." in html


def test_a_request_that_never_waited(browser: TestClient, world: World, clock: Clock) -> None:
    clock.now += dt.timedelta(seconds=10)
    action_id = uuid.UUID(pay(browser, world, clock, amount_minor=1_000).json()["id"])
    html = shown_after(browser, decide(browser, action_id, "reject", csrf=session_csrf(browser)))
    assert "it never needed approval" in html


# --- forged and stale forms -----------------------------------------------------------


@pytest.mark.parametrize("verdict", ["approve", "reject"])
@pytest.mark.parametrize("csrf", [None, "", "x" * 43], ids=["missing", "empty_field", "wrong"])
def test_a_form_without_the_right_csrf_token_changes_nothing(
    browser: TestClient,
    world: World,
    clock: Clock,
    app_session: Session,
    verdict: str,
    csrf: str | None,
) -> None:
    action_id = waiting_request(browser, world, clock)
    if csrf == "":
        response = browser.post(
            f"/dashboard/approvals/{action_id}/{verdict}",
            data={"csrf": ""},
            headers={"Origin": ORIGIN},
        )
    else:
        response = decide(browser, action_id, verdict, csrf=csrf)
    assert response.status_code == 403
    assert status_of(app_session, action_id) == "pending_approval"


def test_another_sessions_csrf_token_is_refused(
    browser: TestClient, world: World, clock: Clock, app_session: Session
) -> None:
    """A token copied from one session (say, an old tab) does not work in another."""
    action_id = waiting_request(browser, world, clock)
    other_cookie = new_session(TOKEN, now=clock.now - dt.timedelta(minutes=1))
    response = decide(browser, action_id, "approve", csrf=csrf_token(TOKEN, other_cookie))
    assert response.status_code == 403
    assert status_of(app_session, action_id) == "pending_approval"


@pytest.mark.parametrize(
    "origin", ["https://evil.example", "http://testserver.evil.example", "null"]
)
def test_a_form_from_another_site_is_refused(
    browser: TestClient, world: World, clock: Clock, app_session: Session, origin: str
) -> None:
    """Even with the right token (should another site ever get hold of it)."""
    action_id = waiting_request(browser, world, clock)
    response = decide(browser, action_id, "approve", origin=origin)
    assert response.status_code == 403
    assert status_of(app_session, action_id) == "pending_approval"


def test_no_origin_header_relies_on_the_token(
    browser: TestClient, world: World, clock: Clock, app_session: Session
) -> None:
    action_id = waiting_request(browser, world, clock)
    shown_after(browser, decide(browser, action_id, "reject", origin=None))
    assert status_of(app_session, action_id) == "rejected"


def test_deciding_needs_a_login(
    browser: TestClient, world: World, clock: Clock, app_session: Session
) -> None:
    action_id = waiting_request(browser, world, clock)
    csrf = csrf_of(browser)
    browser.cookies.clear()
    assert goes_to_login(decide(browser, action_id, "approve", csrf=csrf))
    assert status_of(app_session, action_id) == "pending_approval"


def test_an_ended_session_takes_its_forms_with_it(
    browser: TestClient, world: World, clock: Clock, app_session: Session
) -> None:
    action_id = waiting_request(browser, world, clock)
    csrf = csrf_of(browser)
    use_token("rotated-" + TOKEN)
    assert goes_to_login(decide(browser, action_id, "approve", csrf=csrf))
    assert status_of(app_session, action_id) == "pending_approval"


def test_the_session_cookie_is_not_a_csrf_token(
    browser: TestClient, world: World, clock: Clock, app_session: Session
) -> None:
    action_id = waiting_request(browser, world, clock)
    cookie = browser.cookies.get(COOKIE_NAME)
    assert cookie
    assert decide(browser, action_id, "approve", csrf=cookie).status_code == 403
    assert status_of(app_session, action_id) == "pending_approval"


def test_deciding_is_a_post_only(browser: TestClient, world: World, clock: Clock) -> None:
    action_id = waiting_request(browser, world, clock)
    assert browser.get(f"/dashboard/approvals/{action_id}/approve").status_code == 405


def test_deciding_needs_a_form(browser: TestClient, world: World, clock: Clock) -> None:
    action_id = waiting_request(browser, world, clock)
    response = browser.post(
        f"/dashboard/approvals/{action_id}/approve",
        json={"csrf": csrf_of(browser)},
        headers={"Origin": ORIGIN},
    )
    assert response.status_code == 415
