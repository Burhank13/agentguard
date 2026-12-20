"""Policy gateway HTTP application."""

from fastapi import FastAPI, Request, status
from fastapi.responses import JSONResponse
from sqlalchemy.exc import IntegrityError

from agentguard import __version__
from agentguard.approvals.service import ApprovalError
from agentguard.approvals.service import Problem as ApprovalProblem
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
