"""Agent authentication: every agent request is signed, fresh and used only once.

Endpoints take `AgentRequestDep`. By the time the endpoint runs, the request's signature
matched the agent's registered key, its timestamp was within the allowed clock skew and its
nonce had never been used before. The endpoint gets the exact body bytes that were signed
and must parse those, never re-read the request, so what it acts on is what was signed.
"""

import datetime as dt
from dataclasses import dataclass
from typing import Annotated

from fastapi import Depends, HTTPException, Request, status
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.orm import Session

from agentguard.core.request_signing import (
    Problem,
    RequestSignatureError,
    parse_headers,
    verify_request,
)
from agentguard.db.models import Agent, Nonce
from agentguard.db.session import get_session

MAX_BODY_BYTES = 16 * 1024  # a payment request is a few hundred bytes


def utc_now() -> dt.datetime:
    """The gateway's clock. A dependency, so tests can pin it."""
    return dt.datetime.now(dt.UTC)


async def read_body(request: Request) -> bytes:
    """The raw body, refused with 413 once it grows past `MAX_BODY_BYTES`."""
    too_large = HTTPException(
        status.HTTP_413_CONTENT_TOO_LARGE, f"body must be at most {MAX_BODY_BYTES} bytes"
    )
    declared = request.headers.get("content-length")
    if declared is not None and declared.isdigit() and int(declared) > MAX_BODY_BYTES:
        raise too_large
    # Read in chunks so an oversized body without a Content-Length is cut off early,
    # not held in memory in full.
    body = bytearray()
    async for chunk in request.stream():
        body += chunk
        if len(body) > MAX_BODY_BYTES:
            raise too_large
    return bytes(body)


def signed_path(request: Request) -> str:
    """The path and query exactly as the client sent them, before any URL decoding."""
    scope = request.scope
    raw_path: bytes = scope.get("raw_path") or scope["path"].encode()
    query: bytes = scope.get("query_string", b"")
    path = raw_path + (b"?" + query if query else b"")
    try:
        return path.decode("ascii")
    except UnicodeDecodeError:
        raise RequestSignatureError(Problem.MALFORMED, "path must be ASCII") from None


@dataclass(frozen=True)
class AgentRequest:
    """A verified agent request: who sent it, and the exact bytes they signed."""

    agent: Agent
    body: bytes


def verify_agent_request(
    request: Request,
    body: Annotated[bytes, Depends(read_body)],
    session: Annotated[Session, Depends(get_session)],
    now: Annotated[dt.datetime, Depends(utc_now)],
) -> AgentRequest:
    """Check the signature, the timestamp and the nonce, in that order.

    The nonce is recorded and committed straight away, before the endpoint runs: a nonce is
    spent once it has been seen with a valid signature, whatever happens to the request
    afterwards. A client that retries must sign again with a new nonce.
    """
    try:
        signed = parse_headers(request.headers)
        agent = session.get(Agent, signed.agent_id)
        if agent is None:
            # Same answer as a wrong key, so callers can't probe which agent ids exist.
            raise RequestSignatureError(Problem.BAD_SIGNATURE)
        verified = verify_request(
            signed, agent.public_key, request.method, signed_path(request), body, now=now
        )
        if not _spend_nonce(session, agent, verified.nonce):
            raise RequestSignatureError(Problem.REPLAY, "nonce already used")
    except RequestSignatureError as exc:
        raise HTTPException(
            status.HTTP_401_UNAUTHORIZED, {"problem": exc.problem, "detail": str(exc)}
        ) from None
    return AgentRequest(agent, body)


AgentRequestDep = Annotated[AgentRequest, Depends(verify_agent_request)]


def _spend_nonce(session: Session, agent: Agent, nonce: str) -> bool:
    """Record the nonce. True if it was new; False if it was used before."""
    # ON CONFLICT DO NOTHING inserts 0 rows for a replay instead of failing, and a
    # parallel insert of the same nonce waits for the first to commit, then sees the
    # conflict. SQLAlchemy only reports the row count of an INSERT when asked to.
    statement = (
        insert(Nonce)
        .values(agent_id=agent.id, nonce=nonce)
        .on_conflict_do_nothing()
        .execution_options(preserve_rowcount=True)
    )
    inserted = bool(session.execute(statement).rowcount == 1)  # type: ignore[attr-defined]
    session.commit()
    return inserted
