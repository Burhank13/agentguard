"""The dashboard in the gateway app: login, the session cookie, and the read-only pages."""

import secrets
from collections.abc import Iterator

import httpx
import pytest
from fastapi.testclient import TestClient
from pydantic import SecretStr
from sqlalchemy.orm import Session

from agentguard.config import Settings, get_settings
from agentguard.core.crypto import generate_keypair
from agentguard.dashboard.routes import format_minor
from agentguard.dashboard.session import COOKIE_NAME, LIFETIME, new_session
from agentguard.db.models import Agent, Principal
from agentguard.db.session import get_session
from agentguard.delegation.service import revoke
from agentguard.gateway.agent_auth import utc_now
from agentguard.gateway.app import app
from agentguard.monitor.breaker import freeze
from tests.test_api_pay import NOW, Clock, World

pytestmark = pytest.mark.db

TOKEN = secrets.token_urlsafe(32)
PAGES = ["/dashboard", "/dashboard/agents", "/dashboard/delegations"]


def use_token(token: str | None) -> None:
    secret = SecretStr(token) if token is not None else None
    app.dependency_overrides[get_settings] = lambda: Settings(operator_token=secret)


@pytest.fixture
def browser(app_session: Session, clock: Clock) -> Iterator[TestClient]:
    """A browser that does not follow redirects, so tests see where they point."""
    app.dependency_overrides[get_session] = lambda: app_session
    app.dependency_overrides[utc_now] = lambda: clock.now
    use_token(TOKEN)
    yield TestClient(app, follow_redirects=False)
    app.dependency_overrides.clear()


def log_in(browser: TestClient, token: str = TOKEN) -> httpx.Response:
    return browser.post("/dashboard/login", data={"token": token})


@pytest.fixture
def logged_in(browser: TestClient) -> TestClient:
    assert log_in(browser).status_code == 303
    return browser


def page(browser: TestClient, path: str) -> str:
    response = browser.get(path)
    assert response.status_code == 200, response.text
    return response.text


def goes_to_login(response: httpx.Response) -> bool:
    return response.status_code == 303 and response.headers["location"] == "/dashboard/login"


# --- logging in -----------------------------------------------------------------------


def test_login_page_shows_a_form(browser: TestClient) -> None:
    html = page(browser, "/dashboard/login")
    assert 'name="token"' in html and 'type="password"' in html


def test_the_right_token_starts_a_session(browser: TestClient) -> None:
    response = log_in(browser)
    assert response.status_code == 303
    assert response.headers["location"] == "/dashboard/agents"
    cookie = response.headers["set-cookie"]
    assert cookie.startswith(f"{COOKIE_NAME}=v1.")
    attributes = {part.strip().lower() for part in cookie.split(";")[1:]}
    assert {"httponly", "samesite=strict", "path=/dashboard"} <= attributes
    assert f"max-age={int(LIFETIME.total_seconds())}" in attributes
    assert "secure" not in attributes  # plain http in tests; set when served over https
    assert TOKEN not in cookie


def test_the_cookie_is_secure_over_https(app_session: Session, clock: Clock) -> None:
    app.dependency_overrides[get_session] = lambda: app_session
    use_token(TOKEN)
    try:
        https = TestClient(app, base_url="https://testserver", follow_redirects=False)
        cookie = log_in(https).headers["set-cookie"].lower()
    finally:
        app.dependency_overrides.clear()
    assert "; secure" in cookie


@pytest.mark.parametrize("token", ["wrong", "", TOKEN[:-1], TOKEN + "x"])
def test_a_wrong_token_is_refused(browser: TestClient, token: str) -> None:
    response = log_in(browser, token)
    assert response.status_code == 401
    assert "set-cookie" not in response.headers
    assert "That token is not right." in response.text


def test_the_token_sent_twice_is_refused(browser: TestClient) -> None:
    response = browser.post(
        "/dashboard/login",
        content=f"token={TOKEN}&token={TOKEN}",
        headers={"Content-Type": "application/x-www-form-urlencoded"},
    )
    assert response.status_code == 401


def test_login_needs_a_form(browser: TestClient) -> None:
    response = browser.post("/dashboard/login", json={"token": TOKEN})
    assert response.status_code == 415


def test_an_oversized_login_is_refused(browser: TestClient) -> None:
    response = log_in(browser, "x" * 5000)
    assert response.status_code == 413


@pytest.mark.parametrize("token", [None, ""])
def test_without_an_operator_token_the_dashboard_is_off(
    browser: TestClient, token: str | None
) -> None:
    use_token(token)
    assert "The dashboard is off" in page(browser, "/dashboard/login")
    response = log_in(browser, "")
    assert response.status_code == 503
    assert "set-cookie" not in response.headers


# --- who may see the pages --------------------------------------------------------------


@pytest.mark.parametrize("path", PAGES)
def test_pages_need_a_login(browser: TestClient, path: str) -> None:
    assert goes_to_login(browser.get(path))


@pytest.mark.parametrize("path", PAGES)
def test_the_operator_token_as_a_bearer_header_is_not_a_login(
    browser: TestClient, path: str
) -> None:
    """Pages go by the cookie only, so a browser never has to hold the token itself."""
    assert goes_to_login(browser.get(path, headers={"Authorization": f"Bearer {TOKEN}"}))


def test_a_forged_cookie_is_not_a_login(browser: TestClient) -> None:
    browser.cookies.set(COOKIE_NAME, new_session("not-the-token", now=NOW), path="/dashboard")
    assert goes_to_login(browser.get("/dashboard/agents"))


def test_a_session_ends_after_its_lifetime(logged_in: TestClient, clock: Clock) -> None:
    page(logged_in, "/dashboard/agents")
    clock.now += LIFETIME
    assert goes_to_login(logged_in.get("/dashboard/agents"))


def test_rotating_the_token_logs_everyone_out(logged_in: TestClient) -> None:
    use_token(secrets.token_urlsafe(32))
    assert goes_to_login(logged_in.get("/dashboard/agents"))


def test_turning_the_dashboard_off_ends_sessions(logged_in: TestClient) -> None:
    use_token(None)
    assert goes_to_login(logged_in.get("/dashboard/agents"))


def test_logging_out_clears_the_cookie(logged_in: TestClient) -> None:
    response = logged_in.post("/dashboard/logout")
    assert goes_to_login(response)
    cleared = response.headers["set-cookie"].lower()
    assert cleared.startswith(f"{COOKIE_NAME}=") and "max-age=0" in cleared
    assert "path=/dashboard" in cleared
    assert goes_to_login(logged_in.get("/dashboard/agents"))


def test_the_session_cookie_is_not_an_api_credential(logged_in: TestClient, world: World) -> None:
    """Scoped to /dashboard, and the API only takes the bearer token anyway."""
    cookie = logged_in.cookies.get(COOKIE_NAME)
    assert cookie
    response = logged_in.get(
        f"/agents/{world.agent.id}", headers={"Cookie": f"{COOKIE_NAME}={cookie}"}
    )
    assert response.status_code == 401


# --- what every dashboard response carries ----------------------------------------------


@pytest.mark.parametrize(
    "path", ["/dashboard/login", "/dashboard/agents", "/dashboard/static/dashboard.css"]
)
def test_security_headers(browser: TestClient, path: str) -> None:
    for response in (browser.get(path), log_in(browser)):
        csp = response.headers["content-security-policy"]
        assert "default-src 'none'" in csp and "frame-ancestors 'none'" in csp
        assert "script-src 'self';" in csp and "connect-src 'self';" in csp  # htmx only
        assert "unsafe-inline" not in csp and "unsafe-eval" not in csp
        assert response.headers["x-content-type-options"] == "nosniff"
        # no-referrer would make browsers send `Origin: null` on our own form posts
        # (found with a real browser in 8.5), and the approval forms would be refused.
        assert response.headers["referrer-policy"] == "same-origin"
        assert response.headers["cache-control"] == "no-store"


def test_api_responses_are_left_alone(browser: TestClient) -> None:
    assert "content-security-policy" not in browser.get("/health").headers


def test_the_stylesheet_is_served(browser: TestClient) -> None:
    response = browser.get("/dashboard/static/dashboard.css")
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/css")


# --- the pages --------------------------------------------------------------------------


def test_home_goes_to_agents(logged_in: TestClient) -> None:
    response = logged_in.get("/dashboard")
    assert (response.status_code, response.headers["location"]) == (303, "/dashboard/agents")


def test_agents_page_lists_agents_and_who_is_frozen(
    logged_in: TestClient, world: World, app_session: Session
) -> None:
    html = page(logged_in, "/dashboard/agents")
    assert "booker" in html and "Asha" in html and "tone-ok" in html

    freeze(app_session, world.agent.id, reason="velocity", actor="gateway", now=NOW)
    html = page(logged_in, "/dashboard/agents")
    assert "tone-bad" in html
    assert "2026-12-09 12:00:00 UTC" in html
    assert str(world.agent.id) in html


def test_names_are_shown_as_text_never_run(logged_in: TestClient, app_session: Session) -> None:
    """A principal or agent name is data. Rendered, it must not become markup."""
    evil = '<script>alert("x")</script>'
    principal = Principal(name=evil, public_key=generate_keypair().public_key)
    app_session.add(principal)
    app_session.flush()
    app_session.add(
        Agent(
            principal_id=principal.id,
            name='"><img src=x onerror=alert(1)>',
            public_key=generate_keypair().public_key,
        )
    )
    app_session.flush()
    html = page(logged_in, "/dashboard/agents")
    assert evil not in html and "<img" not in html
    assert "&lt;script&gt;" in html and "&#34;&gt;&lt;img" in html


def test_delegations_page_shows_limits_and_validity(
    logged_in: TestClient, world: World, app_session: Session
) -> None:
    html = page(logged_in, "/dashboard/delegations")
    assert "100.00 USD / week" in html  # the 10,000-cent cap
    assert "50.00 USD" in html  # approval threshold
    assert "trains.example, declines.example" in html
    assert ">VALID<" in html

    revoke(app_session, world.delegation.id, actor="operator")
    html = page(logged_in, "/dashboard/delegations")
    assert ">REVOKED<" in html and "revoked " in html


def test_empty_lists_say_so(logged_in: TestClient) -> None:
    assert "No agents yet." in page(logged_in, "/dashboard/agents")
    assert "No delegations yet." in page(logged_in, "/dashboard/delegations")


@pytest.mark.parametrize(
    ("amount", "currency", "shown"),
    [
        (10_000, "USD", "100.00 USD"),
        (5, "EUR", "0.05 EUR"),
        (123_456_789, "GBP", "1,234,567.89 GBP"),
        (0, "AUD", "0.00 AUD"),
        (-250, "USD", "-2.50 USD"),
        (500, "JPY", "500 JPY"),  # no minor unit
    ],
)
def test_money_is_formatted_from_integers(amount: int, currency: str, shown: str) -> None:
    assert format_minor(amount, currency) == shown
