"""Dashboard pages for the operator, under /dashboard.

Login trades the operator token for a session cookie (see `session`): HttpOnly (page
scripts cannot read it), SameSite=Strict (other sites cannot make the browser send it,
which also stops them posting forms here), Path=/dashboard (never sent to the API),
Secure when served over https. Every page needs a valid cookie, else it redirects to the
login page. Pages only read; acting (approvals) comes later, with CSRF tokens.

The pages read with the app login, like the API. They render with Jinja2 autoescaping,
so names and merchants from the database are shown as text, never run as HTML.
"""

import datetime as dt
import secrets
import urllib.parse
from pathlib import Path
from typing import Annotated, Any

import jinja2
from fastapi import APIRouter, Cookie, Depends, HTTPException, Request, status
from fastapi.responses import HTMLResponse, RedirectResponse, Response
from fastapi.templating import Jinja2Templates
from sqlalchemy import select
from sqlalchemy.orm import Session

from agentguard.config import Settings, get_settings
from agentguard.dashboard import session as login_session
from agentguard.db.models import Agent, Delegation, Principal
from agentguard.db.session import get_session
from agentguard.delegation.service import verify_delegation
from agentguard.gateway.agent_auth import utc_now

PREFIX = "/dashboard"
LOGIN_PATH = f"{PREFIX}/login"
HOME_PATH = f"{PREFIX}/agents"
STATIC_DIR = Path(__file__).parent / "static"
MAX_LOGIN_BODY = 2048
LIST_LIMIT = 200  # newest first; paging can come when a demo needs it

# Two decimal places, except these (the currencies the delegation schema allows).
_ZERO_DECIMAL = frozenset({"JPY"})

router = APIRouter(prefix=PREFIX, include_in_schema=False)

templates = Jinja2Templates(
    env=jinja2.Environment(
        loader=jinja2.FileSystemLoader(Path(__file__).parent / "templates"),
        autoescape=True,  # every template, whatever its name
        undefined=jinja2.StrictUndefined,  # a typo in a template fails loudly
    )
)

SessionDep = Annotated[Session, Depends(get_session)]
SettingsDep = Annotated[Settings, Depends(get_settings)]
NowDep = Annotated[dt.datetime, Depends(utc_now)]


def format_minor(amount_minor: int, currency: str) -> str:
    """10000, "USD" -> "100.00 USD". Integer arithmetic only, never floats."""
    if currency in _ZERO_DECIMAL:
        return f"{amount_minor:,} {currency}"
    sign = "-" if amount_minor < 0 else ""
    whole, cents = divmod(abs(amount_minor), 100)
    return f"{sign}{whole:,}.{cents:02d} {currency}"


def format_time(moment: dt.datetime | None) -> str:
    return "" if moment is None else moment.astimezone(dt.UTC).strftime("%Y-%m-%d %H:%M:%S UTC")


templates.env.filters["money"] = format_minor  # {{ amount_minor | money(currency) }}
templates.env.filters["time"] = format_time


def _operator_token(settings: Settings) -> str:
    """The configured token, or "" when the dashboard (like operator access) is off."""
    return settings.operator_token.get_secret_value() if settings.operator_token else ""


def require_login(
    settings: SettingsDep,
    now: NowDep,
    cookie: Annotated[str | None, Cookie(alias=login_session.COOKIE_NAME, max_length=200)] = None,
) -> None:
    """Let the request through only with a valid session cookie; else go and log in."""
    token = _operator_token(settings)
    if not token or cookie is None or not login_session.is_valid(token, cookie, now=now):
        raise HTTPException(status.HTTP_303_SEE_OTHER, headers={"Location": LOGIN_PATH})


LoggedIn = Depends(require_login)


# --- logging in and out ---------------------------------------------------------------


@router.get("/login")
def login_page(request: Request, settings: SettingsDep) -> HTMLResponse:
    return _login_form(request, settings)


@router.post("/login")
async def login(request: Request, settings: SettingsDep, now: NowDep) -> Response:
    token = _operator_token(settings)
    if not token:
        return _login_form(request, settings, status.HTTP_503_SERVICE_UNAVAILABLE)
    given = await _form_field(request, "token")
    # compare_digest: the time taken does not show how much of the token was right.
    if given is None or not secrets.compare_digest(given.encode(), token.encode()):
        return _login_form(
            request, settings, status.HTTP_401_UNAUTHORIZED, error="That token is not right."
        )
    response = RedirectResponse(HOME_PATH, status.HTTP_303_SEE_OTHER)
    response.set_cookie(
        login_session.COOKIE_NAME,
        login_session.new_session(token, now=now),
        max_age=int(login_session.LIFETIME.total_seconds()),
        path=PREFIX,
        secure=request.url.scheme == "https",
        httponly=True,
        samesite="strict",
    )
    return response


@router.post("/logout")
def logout() -> Response:
    response = RedirectResponse(LOGIN_PATH, status.HTTP_303_SEE_OTHER)
    response.delete_cookie(login_session.COOKIE_NAME, path=PREFIX, httponly=True, samesite="strict")
    return response


def _login_form(
    request: Request, settings: Settings, status_code: int = 200, *, error: str = ""
) -> HTMLResponse:
    context = {"enabled": bool(_operator_token(settings)), "error": error}
    return templates.TemplateResponse(request, "login.html", context, status_code=status_code)


async def _form_field(request: Request, name: str) -> str | None:
    """One field of a small url-encoded form, without a multipart parser."""
    if request.headers.get("content-type", "").split(";")[0].strip() != (
        "application/x-www-form-urlencoded"
    ):
        raise HTTPException(status.HTTP_415_UNSUPPORTED_MEDIA_TYPE, "send a form")
    body = b""
    async for chunk in request.stream():
        body += chunk
        if len(body) > MAX_LOGIN_BODY:
            raise HTTPException(status.HTTP_413_CONTENT_TOO_LARGE, "form too large")
    try:
        fields = urllib.parse.parse_qs(body.decode("ascii"), strict_parsing=False)
    except UnicodeDecodeError:
        return None
    values = fields.get(name, [])
    return values[0] if len(values) == 1 else None


# --- pages ----------------------------------------------------------------------------


@router.get("", dependencies=[LoggedIn])
def home() -> RedirectResponse:
    return RedirectResponse(HOME_PATH, status.HTTP_303_SEE_OTHER)


@router.get("/agents", dependencies=[LoggedIn])
def agents_page(request: Request, session: SessionDep) -> HTMLResponse:
    rows = session.execute(
        select(Agent, Principal)
        .join(Principal, Agent.principal_id == Principal.id)
        .order_by(Principal.name, Agent.name, Agent.id)
        .limit(LIST_LIMIT)
    ).all()
    context: dict[str, Any] = {
        "page": "agents",
        "agents": [{"agent": agent, "principal": principal} for agent, principal in rows],
    }
    return templates.TemplateResponse(request, "agents.html", context)


@router.get("/delegations", dependencies=[LoggedIn])
def delegations_page(request: Request, session: SessionDep, now: NowDep) -> HTMLResponse:
    rows = session.execute(
        select(Delegation, Agent, Principal)
        .join(Agent, Delegation.agent_id == Agent.id)
        .join(Principal, Delegation.principal_id == Principal.id)
        .order_by(Delegation.created_at.desc(), Delegation.id)
        .limit(LIST_LIMIT)
    ).all()
    delegations = []
    for delegation, agent, principal in rows:
        # The full check, signature included: the page shows what the gateway would decide.
        result = verify_delegation(session, delegation.id, now=now)
        delegations.append(
            {
                "delegation": delegation,
                "agent": agent,
                "principal": principal,
                "status": "VALID" if result.ok else str(result.problem),
            }
        )
    context: dict[str, Any] = {"page": "delegations", "delegations": delegations}
    return templates.TemplateResponse(request, "delegations.html", context)
