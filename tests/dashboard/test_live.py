"""The self-refreshing lists: activity (every payment request) and alerts, and htmx."""

import datetime as dt
import hashlib
import json
import re
import uuid
from collections.abc import Iterator

import pytest
from fastapi.testclient import TestClient
from sqlalchemy.orm import Session

from agentguard.dashboard.routes import HTMX_FILE, STATIC_DIR, tone
from agentguard.db.models import Alert
from agentguard.db.session import get_session
from agentguard.gateway.actions import get_payment_adapter
from agentguard.gateway.agent_auth import utc_now
from agentguard.gateway.app import app
from agentguard.monitor.breaker import unfreeze
from agentguard.payments.mock import MockPaymentAdapter
from tests.dashboard.test_pages import TOKEN, goes_to_login, log_in, page, use_token
from tests.monitor.test_runner import attack
from tests.test_api_pay import Clock, World, pay

pytestmark = pytest.mark.db

# The vendored htmx 2.0.11 (npm htmx.org, tarball integrity checked against the registry).
HTMX_SHA256 = "d6fdc75f204e6bdefa99b69bf1e6d4ac69b8a364f77929f45c13476b4000f717"
HTMX = {"HX-Request": "true"}


@pytest.fixture
def browser(
    app_session: Session, clock: Clock, adapter: MockPaymentAdapter
) -> Iterator[TestClient]:
    """A logged-in operator's browser on an app that can also take agent payments."""
    app.dependency_overrides[get_session] = lambda: app_session
    app.dependency_overrides[utc_now] = lambda: clock.now
    app.dependency_overrides[get_payment_adapter] = lambda: adapter
    use_token(TOKEN)
    client = TestClient(app, follow_redirects=False)
    assert log_in(client).status_code == 303
    yield client
    app.dependency_overrides.clear()


def errand(browser: TestClient, world: World, clock: Clock, **fields: object) -> None:
    """The agent asks to pay; decided (200) or waiting for approval (202)."""
    clock.now += dt.timedelta(seconds=10)
    response = pay(browser, world, clock, **fields)
    assert response.status_code in (200, 202), response.text


def rows(html: str) -> list[str]:
    return re.findall(r"<tr>.*?</tr>", html, flags=re.DOTALL)


# --- htmx itself --------------------------------------------------------------------------


def test_the_vendored_htmx_is_the_pinned_file() -> None:
    data = (STATIC_DIR / HTMX_FILE).read_bytes()
    assert hashlib.sha256(data).hexdigest() == HTMX_SHA256


def test_htmx_is_served_from_here(browser: TestClient) -> None:
    response = browser.get(f"/dashboard/static/{HTMX_FILE}")
    assert response.status_code == 200
    assert hashlib.sha256(response.content).hexdigest() == HTMX_SHA256


def test_pages_load_htmx_locked_down(browser: TestClient) -> None:
    html = page(browser, "/dashboard/activity")
    assert f'<script src="/dashboard/static/{HTMX_FILE}" defer></script>' in html
    [raw] = re.findall(r"<meta name=\"htmx-config\" content='([^']*)'>", html)
    assert json.loads(raw) == {
        "includeIndicatorStyles": False,  # it would inject a <style>, which the CSP blocks
        "allowEval": False,
        "allowScriptTags": False,
        "historyCacheSize": 0,  # no copies of pages in localStorage
        "refreshOnHistoryMiss": True,
        "selfRequestsOnly": True,
    }
    assert "<script>" not in html  # no inline script anywhere


# --- activity -----------------------------------------------------------------------------


def test_activity_shows_every_request_newest_first(
    browser: TestClient, world: World, clock: Clock
) -> None:
    errand(browser, world, clock, amount_minor=2_000)
    errand(browser, world, clock, merchant="elsewhere.example")
    errand(browser, world, clock, amount_minor=6_000)  # above the 50.00 threshold
    errand(browser, world, clock, merchant="declines.example")

    html = page(browser, "/dashboard/activity")
    assert 'hx-get="/dashboard/activity/rows"' in html and 'hx-trigger="every 5s"' in html
    newest, waiting, denied, paid = rows(html.split("<tbody", 1)[1])
    assert "declines.example" in newest and "failed" in newest and "tone-bad" in newest
    assert "60.00 USD" in waiting and "pending_approval" in waiting and "tone-wait" in waiting
    assert "MERCHANT_NOT_ALLOWED" in denied and "denied" in denied
    assert "20.00 USD" in paid and "executed" in paid and "tone-ok" in paid
    assert re.search(r"<code>mock_[^<]+</code>", paid)  # the provider's reference


def test_the_rows_fragment_is_just_rows(browser: TestClient, world: World, clock: Clock) -> None:
    errand(browser, world, clock)
    response = browser.get("/dashboard/activity/rows", headers=HTMX)
    assert response.status_code == 200
    assert "<html" not in response.text and "<tbody" not in response.text
    [row] = rows(response.text)
    assert "executed" in row
    assert response.headers["cache-control"] == "no-store"


def test_activity_refresh_picks_up_new_requests(
    browser: TestClient, world: World, clock: Clock
) -> None:
    assert "No payment requests yet." in browser.get("/dashboard/activity/rows").text
    errand(browser, world, clock)
    assert len(rows(browser.get("/dashboard/activity/rows").text)) == 1


# --- alerts -------------------------------------------------------------------------------


def test_alerts_show_what_froze_the_agent(
    browser: TestClient, world: World, clock: Clock, app_session: Session
) -> None:
    for _ in range(5):
        attack(browser, world, clock)

    html = page(browser, "/dashboard/alerts")
    assert 'hx-get="/dashboard/alerts/rows"' in html
    [row] = rows(html.split("<tbody", 1)[1])
    assert "repeated_denials" in row and "tone-bad" in row
    assert "froze the agent: still frozen" in row
    assert "&#34;merchants&#34;:[&#34;evil.example&#34;]" in row  # details, escaped JSON

    unfreeze(app_session, world.agent.id, actor="operator", now=clock.now)
    [row] = rows(browser.get("/dashboard/alerts/rows").text)
    assert "froze the agent (since lifted)" in row


def test_alert_details_are_shown_as_text(
    browser: TestClient, world: World, app_session: Session, clock: Clock
) -> None:
    app_session.add(
        Alert(
            id=uuid.uuid4(),
            agent_id=world.agent.id,
            rule="new_merchant",
            severity="low",
            details={"merchant": "<img src=x onerror=alert(1)>"},
            created_at=clock.now,
        )
    )
    app_session.flush()
    html = browser.get("/dashboard/alerts/rows").text
    assert "<img" not in html and "&lt;img" in html
    assert "tone-plain" in html  # low severity
    assert "froze the agent" not in html


def test_no_alerts_yet(browser: TestClient) -> None:
    assert "No alerts yet." in page(browser, "/dashboard/alerts")


# --- refreshing without a session ---------------------------------------------------------


@pytest.mark.parametrize("path", ["/dashboard/activity/rows", "/dashboard/alerts/rows"])
def test_an_ended_session_sends_htmx_to_the_login_page(
    browser: TestClient, clock: Clock, path: str
) -> None:
    """A redirect would be followed inside the XHR and paste the login form into the
    table; htmx gets 401 + HX-Redirect instead and moves the whole page."""
    clock.now += dt.timedelta(hours=9)
    response = browser.get(path, headers=HTMX)
    assert response.status_code == 401
    assert response.headers["hx-redirect"] == "/dashboard/login"
    assert "location" not in response.headers


@pytest.mark.parametrize("path", ["/dashboard/activity", "/dashboard/activity/rows"])
def test_a_plain_request_without_a_session_is_redirected(browser: TestClient, path: str) -> None:
    browser.cookies.clear()
    assert goes_to_login(browser.get(path))


def test_an_htmx_header_does_not_replace_the_session(browser: TestClient) -> None:
    browser.cookies.clear()
    assert browser.get("/dashboard/activity/rows", headers=HTMX).status_code == 401


# --- colours ------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("value", "colour"),
    [
        ("executed", "ok"),
        ("VALID", "ok"),
        ("pending_approval", "wait"),
        ("medium", "wait"),
        ("allowed", "plain"),  # decided, payment in progress
        ("approved", "plain"),
        ("low", "plain"),
        ("denied", "bad"),
        ("cancelled", "bad"),
        ("high", "bad"),
        ("REVOKED", "bad"),  # any delegation problem
        ("EXPIRED", "bad"),
    ],
)
def test_tones(value: str, colour: str) -> None:
    assert tone(value) == colour
