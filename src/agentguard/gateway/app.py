"""Policy gateway HTTP application."""

from collections.abc import Awaitable, Callable

from fastapi import FastAPI, Request, Response, status
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from sqlalchemy.exc import IntegrityError

from agentguard import __version__
from agentguard.approvals.service import ApprovalError
from agentguard.approvals.service import Problem as ApprovalProblem
from agentguard.dashboard import routes as dashboard
from agentguard.delegation.service import DelegationError, Problem
from agentguard.gateway import actions, agents, approvals, audit, delegations
from agentguard.monitor.breaker import BreakerError
from agentguard.monitor.breaker import Problem as BreakerProblem

app = FastAPI(title="AgentGuard Gateway", version=__version__)
app.include_router(agents.router)
app.include_router(delegations.router)
app.include_router(actions.router)
app.include_router(approvals.router)
app.include_router(audit.router)
app.include_router(dashboard.router)
app.mount(f"{dashboard.PREFIX}/static", StaticFiles(directory=dashboard.STATIC_DIR), name="static")

# For every dashboard response. Scripts (htmx) and styles only from our own files, never
# inline; htmx may call back only to this origin. Never
# shown inside another site's frame (no clickjacking of buttons), forms post only here,
# and pages are not kept in caches.
DASHBOARD_HEADERS = {
    "Content-Security-Policy": (
        "default-src 'none'; script-src 'self'; connect-src 'self'; style-src 'self'; "
        "form-action 'self'; "
        "frame-ancestors 'none'; base-uri 'none'"
    ),
    "X-Content-Type-Options": "nosniff",
    # Not "no-referrer": under it browsers send `Origin: null` on form posts, which the
    # dashboard's Origin check must refuse. same-origin: our own requests carry their
    # origin, other sites get nothing.
    "Referrer-Policy": "same-origin",
    "Cache-Control": "no-store",
}


@app.middleware("http")
async def dashboard_headers(
    request: Request, call_next: Callable[[Request], Awaitable[Response]]
) -> Response:
    response = await call_next(request)
    if request.url.path == dashboard.PREFIX or request.url.path.startswith(f"{dashboard.PREFIX}/"):
        response.headers.update(DASHBOARD_HEADERS)
    return response


# HTTP status for each Problem; anything not listed is a 422 (the request made no sense).
_STATUS_FOR_PROBLEM = {
    Problem.NOT_FOUND: status.HTTP_404_NOT_FOUND,
    Problem.BAD_SIGNATURE: status.HTTP_403_FORBIDDEN,
    Problem.DUPLICATE: status.HTTP_409_CONFLICT,
    Problem.REVOKED: status.HTTP_409_CONFLICT,
}


@app.exception_handler(DelegationError)
def delegation_error(request: Request, exc: DelegationError) -> JSONResponse:
    return JSONResponse(
        status_code=_STATUS_FOR_PROBLEM.get(exc.problem, status.HTTP_422_UNPROCESSABLE_CONTENT),
        content={"problem": exc.problem, "detail": str(exc)},
    )


_STATUS_FOR_APPROVAL_PROBLEM = {
    ApprovalProblem.NOT_FOUND: status.HTTP_404_NOT_FOUND,
    ApprovalProblem.NOT_PENDING: status.HTTP_409_CONFLICT,
    ApprovalProblem.BAD_SIGNATURE: status.HTTP_403_FORBIDDEN,
}


@app.exception_handler(ApprovalError)
def approval_error(request: Request, exc: ApprovalError) -> JSONResponse:
    return JSONResponse(
        status_code=_STATUS_FOR_APPROVAL_PROBLEM[exc.problem],
        content={"problem": exc.problem, "detail": str(exc)},
    )


_STATUS_FOR_BREAKER_PROBLEM = {
    BreakerProblem.NOT_FOUND: status.HTTP_404_NOT_FOUND,
    BreakerProblem.NOT_FROZEN: status.HTTP_409_CONFLICT,
    BreakerProblem.FROZEN_AGAIN: status.HTTP_409_CONFLICT,
    BreakerProblem.BAD_SIGNATURE: status.HTTP_403_FORBIDDEN,
    # As for agent requests: sign again, now, in the right form.
    BreakerProblem.MALFORMED: status.HTTP_401_UNAUTHORIZED,
    BreakerProblem.STALE_TIMESTAMP: status.HTTP_401_UNAUTHORIZED,
}


@app.exception_handler(BreakerError)
def breaker_error(request: Request, exc: BreakerError) -> JSONResponse:
    return JSONResponse(
        status_code=_STATUS_FOR_BREAKER_PROBLEM[exc.problem],
        content={"problem": exc.problem, "detail": str(exc)},
    )


@app.exception_handler(IntegrityError)
def integrity_error(request: Request, exc: IntegrityError) -> JSONResponse:
    """A database constraint fired, e.g. two identical requests raced each other."""
    return JSONResponse(
        status_code=status.HTTP_409_CONFLICT,
        content={"detail": "conflicts with existing data"},
    )


@app.get("/health")
def health() -> dict[str, str]:
    """Liveness probe. Does not touch the database."""
    return {"status": "ok", "version": __version__}
