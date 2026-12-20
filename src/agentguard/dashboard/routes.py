"""Dashboard pages for the operator, under /dashboard.

Login trades the operator token for a session cookie (see `session`): HttpOnly (page
scripts cannot read it), SameSite=Strict (other sites cannot make the browser send it,
which also stops them posting forms here), Path=/dashboard (never sent to the API),
Secure when served over https. Every page needs a valid cookie, else it redirects to the
login page.

Forms that change something (approve, reject) are checked twice beyond SameSite: the
`Origin` header, when the browser sends one, must be this site, and the form must carry
the session's CSRF token (see `session.csrf_token`). The decision itself goes through
the same service as the API and CLI, as actor `dashboard`; the browser is then sent to
the approvals page showing what became of the request (post, redirect, get: reloading
the page does not decide again).

"Verify integrity" runs the same check as `agentguard audit verify`: the hash chain, the
database against the log, and the log against the configured witness. It only reads,
but it reads everything and may ask the witness, so it is a button (POST, with the CSRF
token), never something a prefetched link can set off.

The activity and alerts lists refresh themselves: htmx (vendored in `static/`, no other
script) fetches `.../rows` every few seconds and swaps the table body. Such a request
without a valid session gets 401 with `HX-Redirect`, so the whole page goes to the login
form (a plain redirect would be followed by the browser and land inside the table).

The pages read with the app login, like the API. They render with Jinja2 autoescaping,
so names and merchants from the database are shown as text, never run as HTML.
"""

import contextlib
import datetime as dt
import json
import secrets
import time
import urllib.parse
import uuid
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated, Any

import jinja2
from fastapi import APIRouter, Cookie, Depends, Header, HTTPException, Request, status
from fastapi.responses import HTMLResponse, RedirectResponse, Response
from fastapi.templating import Jinja2Templates
from sqlalchemy import select
from sqlalchemy.orm import Session

from agentguard.anchoring.base import Anchor, AnchorError
from agentguard.anchoring.check import ref_label
from agentguard.anchoring.factory import get_anchor
from agentguard.approvals.service import ApprovalError, approve_and_pay, expires_at, pending, reject
from agentguard.audit import events
from agentguard.audit.verifier import AuditReport, verify_database
from agentguard.config import Settings, get_settings
from agentguard.dashboard import session as login_session
from agentguard.db.models import ActionRequest, Agent, Alert, Approval, Delegation, Principal
from agentguard.db.session import get_engine, get_session
from agentguard.delegation.service import verify_delegation
from agentguard.gateway.agent_auth import utc_now
from agentguard.payments.base import PaymentAdapter
from agentguard.payments.default import get_payment_adapter
from agentguard.spending import PaymentOutcomeUnknown

PREFIX = "/dashboard"
LOGIN_PATH = f"{PREFIX}/login"
HOME_PATH = f"{PREFIX}/agents"
STATIC_DIR = Path(__file__).parent / "static"
MAX_LOGIN_BODY = 2048
LIST_LIMIT = 200  # newest first; paging can come when a demo needs it
FEED_LIMIT = 100  # rows in the self-refreshing lists
REFRESH_SECONDS = 5
HTMX_FILE = "htmx-2.0.11.min.js"  # sha256 pinned in tests/dashboard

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


def canonical(value: Any) -> str:
    """Alert details as compact JSON with sorted keys (shown as text, escaped)."""
    return json.dumps(value, sort_keys=True, separators=(",", ":"))


# How each status or severity is coloured: ok (green), bad (red), wait (amber), or plain.
_TONES = {
    "executed": "ok",
    "active": "ok",
    "VALID": "ok",
    "denied": "bad",
    "failed": "bad",
    "rejected": "bad",
    "cancelled": "bad",
    "frozen": "bad",
    "high": "bad",
    "pending_approval": "wait",
    "medium": "wait",
}


def tone(value: str) -> str:
    """The colour class for a status: unknown values (e.g. a delegation problem) are bad
    unless they mean "in progress", which stays plain."""
    if value in _TONES:
        return _TONES[value]
    return "plain" if value in {"allowed", "approved", "low"} else "bad"


templates.env.filters["money"] = format_minor  # {{ amount_minor | money(currency) }}
templates.env.filters["time"] = format_time
templates.env.filters["canonical"] = canonical
templates.env.filters["tone"] = tone
templates.env.filters["ref_label"] = ref_label
templates.env.globals["htmx_file"] = HTMX_FILE
templates.env.globals["refresh_seconds"] = REFRESH_SECONDS


def _operator_token(settings: Settings) -> str:
    """The configured token, or "" when the dashboard (like operator access) is off."""
    return settings.operator_token.get_secret_value() if settings.operator_token else ""


@dataclass(frozen=True)
class Login:
    """A valid session: what forms need to make and check their CSRF token."""

    token: str
    cookie: str

    @property
    def csrf(self) -> str:
        return login_session.csrf_token(self.token, self.cookie)


def require_login(
    settings: SettingsDep,
    now: NowDep,
    cookie: Annotated[str | None, Cookie(alias=login_session.COOKIE_NAME, max_length=200)] = None,
    hx_request: Annotated[str | None, Header(alias="HX-Request", max_length=10)] = None,
) -> Login:
    """Let the request through only with a valid session cookie; else go and log in.

    A page load is redirected (303). An htmx refresh gets 401 + `HX-Redirect`, which htmx
    turns into a full-page move to the login form.
    """
    token = _operator_token(settings)
    if token and cookie is not None and login_session.is_valid(token, cookie, now=now):
        return Login(token, cookie)
    if hx_request == "true":
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, headers={"HX-Redirect": LOGIN_PATH})
    raise HTTPException(status.HTTP_303_SEE_OTHER, headers={"Location": LOGIN_PATH})


LoggedIn = Depends(require_login)
LoginDep = Annotated[Login, Depends(require_login)]


async def require_action_form(request: Request, login: LoginDep) -> None:
    """For forms that change something: same origin, and this session's CSRF token.

    Async because it reads the body; the endpoints behind it stay plain functions, so
    a slow payment provider holds a worker thread, not the server's event loop.
    """
    origin = request.headers.get("origin")
    if origin is not None and origin != f"{request.url.scheme}://{request.url.netloc}":
        raise HTTPException(status.HTTP_403_FORBIDDEN, "form sent from another site")
    given = await _form_field(request, "csrf")
    if given is None or not login_session.csrf_is_valid(login.token, login.cookie, given):
        raise HTTPException(
            status.HTTP_403_FORBIDDEN,
            "this form is out of date or not from this dashboard: reload the page",
        )


ActionForm = Depends(require_action_form)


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


@router.get("/activity", dependencies=[LoggedIn])
def activity_page(request: Request, session: SessionDep) -> HTMLResponse:
    context: dict[str, Any] = {"page": "activity", "actions": _recent_actions(session)}
    return templates.TemplateResponse(request, "activity.html", context)


@router.get("/activity/rows", dependencies=[LoggedIn])
def activity_rows(request: Request, session: SessionDep) -> HTMLResponse:
    """Just the table rows, for htmx to swap in."""
    context: dict[str, Any] = {"actions": _recent_actions(session)}
    return templates.TemplateResponse(request, "_activity_rows.html", context)


@router.get("/alerts", dependencies=[LoggedIn])
def alerts_page(request: Request, session: SessionDep) -> HTMLResponse:
    context: dict[str, Any] = {"page": "alerts", "alerts": _recent_alerts(session)}
    return templates.TemplateResponse(request, "alerts.html", context)


@router.get("/alerts/rows", dependencies=[LoggedIn])
def alerts_rows(request: Request, session: SessionDep) -> HTMLResponse:
    context: dict[str, Any] = {"alerts": _recent_alerts(session)}
    return templates.TemplateResponse(request, "_alert_rows.html", context)


def _recent_actions(session: Session) -> list[dict[str, Any]]:
    """The newest payment requests, whatever happened to them, with the agent's name."""
    rows = session.execute(
        select(ActionRequest, Agent)
        .join(Agent, ActionRequest.agent_id == Agent.id)
        .order_by(ActionRequest.created_at.desc(), ActionRequest.id)
        .limit(FEED_LIMIT)
    ).all()
    return [{"action": action, "agent": agent} for action, agent in rows]


def _recent_alerts(session: Session) -> list[dict[str, Any]]:
    """The newest alerts, and for each whether it froze its agent and still does."""
    rows = session.execute(
        select(Alert, Agent)
        .join(Agent, Alert.agent_id == Agent.id)
        .order_by(Alert.created_at.desc(), Alert.id)
        .limit(FEED_LIMIT)
    ).all()
    return [
        {
            "alert": alert,
            "agent": agent,
            "froze": alert.freeze_id is not None,
            "current": alert.freeze_id is not None and alert.freeze_id == agent.freeze_id,
        }
        for alert, agent in rows
    ]


# --- approvals ------------------------------------------------------------------------


@router.get("/approvals")
def approvals_page(
    request: Request,
    session: SessionDep,
    settings: SettingsDep,
    now: NowDep,
    login: LoginDep,
    decided: uuid.UUID | None = None,
) -> HTMLResponse:
    """What waits for a decision, oldest first; after a decision, what became of it."""
    context: dict[str, Any] = {
        "page": "approvals",
        "waiting": _waiting(session, settings, now),
        "csrf": login.csrf,
        "decided": _decided(session, decided),
    }
    return templates.TemplateResponse(request, "approvals.html", context)


@router.get("/approvals/rows")
def approvals_rows(
    request: Request, session: SessionDep, settings: SettingsDep, now: NowDep, login: LoginDep
) -> HTMLResponse:
    context: dict[str, Any] = {"waiting": _waiting(session, settings, now), "csrf": login.csrf}
    return templates.TemplateResponse(request, "_approval_rows.html", context)


@router.post("/approvals/{action_id}/approve", dependencies=[ActionForm])
def approve_from_dashboard(
    action_id: uuid.UUID,
    session: SessionDep,
    settings: SettingsDep,
    now: NowDep,
    adapter: Annotated[PaymentAdapter, Depends(get_payment_adapter)],
) -> RedirectResponse:
    """Approve and pay if the policy still allows it now; otherwise it is rejected."""
    # Not found, already decided, or paid with no answer from the provider: the page
    # this redirects to shows which, from the database.
    with contextlib.suppress(ApprovalError, PaymentOutcomeUnknown):
        approve_and_pay(
            session,
            adapter,
            action_id,
            actor=events.DASHBOARD,
            now=now,
            approval_ttl=settings.approval_ttl,
        )
    return _show_decision(action_id)


@router.post("/approvals/{action_id}/reject", dependencies=[ActionForm])
def reject_from_dashboard(
    action_id: uuid.UUID, session: SessionDep, settings: SettingsDep, now: NowDep
) -> RedirectResponse:
    with contextlib.suppress(ApprovalError):  # not found or already decided: the page says
        reject(
            session, action_id, actor=events.DASHBOARD, now=now, approval_ttl=settings.approval_ttl
        )
        session.commit()
    return _show_decision(action_id)


def _show_decision(action_id: uuid.UUID) -> RedirectResponse:
    return RedirectResponse(f"{PREFIX}/approvals?decided={action_id}", status.HTTP_303_SEE_OTHER)


def _waiting(session: Session, settings: Settings, now: dt.datetime) -> list[dict[str, Any]]:
    actions = pending(session, limit=FEED_LIMIT)
    agent_ids = {a.agent_id for a in actions}
    names = {
        row.id: row.name
        for row in session.execute(select(Agent.id, Agent.name).where(Agent.id.in_(agent_ids)))
    }
    rows = []
    for action in actions:
        deadline = expires_at(action, settings.approval_ttl)
        rows.append(
            {
                "action": action,
                "agent_name": names.get(action.agent_id, ""),
                "expires_at": deadline,
                "expired": now >= deadline,
            }
        )
    return rows


def _decided(session: Session, action_id: uuid.UUID | None) -> dict[str, Any] | None:
    """Where a request stands now, read fresh, whatever the form's outcome was."""
    if action_id is None:
        return None
    action = session.get(ActionRequest, action_id, populate_existing=True)
    if action is None:
        return {"id": action_id, "action": None, "approval": None}
    approval = session.scalar(select(Approval).where(Approval.action_request_id == action_id))
    return {"id": action_id, "action": action, "approval": approval}


# --- integrity ------------------------------------------------------------------------

AnchorFactory = Callable[[], Anchor | None]
Verifier = Callable[[Anchor | None], AuditReport]


def get_anchor_factory(settings: SettingsDep) -> AnchorFactory:
    """The configured witness, built when asked (it may fail: unreadable TSA certs)."""
    return lambda: get_anchor(settings)


def get_verifier() -> Verifier:
    """`verify_database`: the whole check in one read-only snapshot, its own connection."""
    return lambda anchor: verify_database(get_engine(), anchor)


@router.get("/integrity")
def integrity_page(request: Request, login: LoginDep) -> HTMLResponse:
    """The button only: nothing is checked until it is pressed."""
    context: dict[str, Any] = {"page": "integrity", "csrf": login.csrf, "result": None}
    return templates.TemplateResponse(request, "integrity.html", context)


@router.post("/integrity", dependencies=[ActionForm])
def verify_integrity(
    request: Request,
    login: LoginDep,
    now: NowDep,
    anchor_factory: Annotated[AnchorFactory, Depends(get_anchor_factory)],
    verifier: Annotated[Verifier, Depends(get_verifier)],
) -> HTMLResponse:
    """Run the check and show the result. A witness that cannot be set up does not stop
    the chain and database checks, but the result is not called intact."""
    anchor_error = ""
    try:
        anchor = anchor_factory()
    except AnchorError as exc:
        anchor, anchor_error = None, str(exc)
    started = time.monotonic()
    report = verifier(anchor)
    result = {
        "report": report,
        "intact": report.ok and not anchor_error,
        "anchor_error": anchor_error,
        "checked_at": now,
        "seconds": time.monotonic() - started,
    }
    context: dict[str, Any] = {"page": "integrity", "csrf": login.csrf, "result": result}
    return templates.TemplateResponse(request, "integrity.html", context)
