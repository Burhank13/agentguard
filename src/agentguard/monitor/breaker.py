"""The circuit breaker: freeze an agent, and let a human unfreeze it.

A frozen agent can still authenticate and ask, but the policy denies every request with
`AGENT_FROZEN` (and records it), until a human lifts the freeze. Freezing leaves pending
approvals alone: approving one re-checks the policy, so it is rejected while frozen.

- `freeze()`: done by the monitor (Step 4.6) when an alert is high severity. Freezing an
  agent that is already frozen changes nothing and logs nothing.
- `unfreeze()`: human only. Through the API that is the agent's principal, proven by a
  signature, or the operator token; through the CLI, the operator.

Each freeze is identified by its `frozen_at`. The principal signs that together with the
agent id, so a signature that lifted one freeze is useless against any later one.

To learn the `frozen_at` (and why the agent was frozen) the principal reads the agent,
signing `{"action":"read_agent","agent_id":…,"signed_at":…}`: `sign_read_agent` and
`check_read_signature`. Same clock window as agent requests; no nonce, because a read
changes nothing, so a replay within the window only shows what the signer already saw.

Both take the agent row lock, so a freeze and an unfreeze never interleave; the audit
lock is taken after it, as everywhere. Functions here flush but never commit.
"""

import datetime as dt
import uuid
from enum import StrEnum

from sqlalchemy import select
from sqlalchemy.orm import Session

from agentguard.audit import events
from agentguard.core.canonical import canonical_json
from agentguard.core.crypto import sign, verify
from agentguard.core.hashchain import format_timestamp
from agentguard.core.request_signing import MAX_CLOCK_SKEW, RequestSignatureError, parse_timestamp
from agentguard.core.request_signing import format_timestamp as format_signed_at
from agentguard.db.models import Agent, Principal

MAX_REASON_LENGTH = 200

# Headers carrying a principal's read signature on `GET /agents/{id}`.
HEADER_SIGNED_AT = "X-Signed-At"
HEADER_PRINCIPAL_SIGNATURE = "X-Principal-Signature"


class Problem(StrEnum):
    NOT_FOUND = "NOT_FOUND"
    NOT_FROZEN = "NOT_FROZEN"  # nothing to unfreeze, or frozen again since it was signed
    BAD_SIGNATURE = "BAD_SIGNATURE"
    MALFORMED = "MALFORMED"  # signed_at is not in the accepted form
    STALE_TIMESTAMP = "STALE_TIMESTAMP"  # a read signed too long ago (or in the future)


class BreakerError(Exception):
    def __init__(self, problem: Problem, message: str) -> None:
        super().__init__(message)
        self.problem = problem


def freeze(
    session: Session,
    agent_id: uuid.UUID,
    *,
    reason: str,
    actor: str,
    now: dt.datetime,
    freeze_id: uuid.UUID | None = None,
) -> bool:
    """Freeze the agent. True if this call froze it, False if it was frozen already.

    `reason` is a short code saying why, e.g. the rules that fired; it goes in the log.
    `freeze_id` names this freeze: the monitor passes the id it put on the alerts behind
    it; otherwise a new one is made.
    """
    if not reason.strip() or len(reason) > MAX_REASON_LENGTH:
        raise ValueError(f"reason must be 1 to {MAX_REASON_LENGTH} characters and not blank")
    agent = lock_agent(session, agent_id)
    if agent.status == "frozen":
        return False
    agent.status = "frozen"
    agent.frozen_at = now
    agent.freeze_id = freeze_id or uuid.uuid4()
    session.flush()
    events.agent_frozen(session, agent, reason=reason, actor=actor)
    return True


def unfreeze(
    session: Session,
    agent_id: uuid.UUID,
    *,
    actor: str,
    now: dt.datetime,
    frozen_at: dt.datetime | None = None,
) -> Agent:
    """Lift the agent's freeze. Raises NOT_FROZEN if it is not frozen.

    `frozen_at`, if given, names the freeze to lift (the one a signature was made for):
    if the agent has been unfrozen and frozen again since, that is NOT_FROZEN too.
    """
    agent = lock_agent(session, agent_id)
    lifted = agent.frozen_at
    if agent.status != "frozen" or lifted is None:
        raise BreakerError(Problem.NOT_FROZEN, f"agent {agent_id} is not frozen")
    if frozen_at is not None and lifted != frozen_at:
        raise BreakerError(
            Problem.NOT_FROZEN, f"agent {agent_id} was frozen again since that was signed"
        )
    agent.status = "active"
    agent.frozen_at = None
    agent.freeze_id = None
    session.flush()
    events.agent_unfrozen(session, agent, lifted=lifted, unfrozen_at=now, actor=actor)
    return agent


def unfreeze_bytes(agent_id: uuid.UUID, frozen_at: dt.datetime) -> bytes:
    """What a principal signs to lift one freeze: the agent and when that freeze began."""
    return canonical_json(
        {
            "action": "unfreeze_agent",
            "agent_id": str(agent_id),
            "frozen_at": format_timestamp(frozen_at),
        }
    )


def sign_unfreeze(agent_id: uuid.UUID, frozen_at: dt.datetime, principal_private_key: str) -> str:
    """Sign an unfreeze. Runs wherever the principal's private key lives, never the gateway."""
    return sign(principal_private_key, unfreeze_bytes(agent_id, frozen_at))


def check_unfreeze_signature(
    session: Session, agent_id: uuid.UUID, signature: str
) -> tuple[uuid.UUID, dt.datetime]:
    """Check `signature` is the agent's principal lifting its current freeze.

    Returns (principal id, the freeze's frozen_at), to pass on to `unfreeze`, which checks
    again under the lock that it is still that freeze.
    """
    agent = session.get(Agent, agent_id, populate_existing=True)
    if agent is None:
        raise BreakerError(Problem.NOT_FOUND, f"no agent {agent_id}")
    if agent.status != "frozen" or agent.frozen_at is None:
        raise BreakerError(Problem.NOT_FROZEN, f"agent {agent_id} is not frozen")
    principal = session.get(Principal, agent.principal_id)
    message = unfreeze_bytes(agent.id, agent.frozen_at)
    if principal is None or not verify(principal.public_key, message, signature):
        raise BreakerError(Problem.BAD_SIGNATURE, "unfreeze not signed by the agent's principal")
    return principal.id, agent.frozen_at


def read_agent_bytes(agent_id: uuid.UUID, signed_at: str) -> bytes:
    """What a principal signs to read its agent: the agent and when they signed."""
    return canonical_json(
        {"action": "read_agent", "agent_id": str(agent_id), "signed_at": signed_at}
    )


def sign_read_agent(
    agent_id: uuid.UUID, principal_private_key: str, *, now: dt.datetime
) -> dict[str, str]:
    """Principal side: the headers to send with `GET /agents/{agent_id}`."""
    signed_at = format_signed_at(now)
    signature = sign(principal_private_key, read_agent_bytes(agent_id, signed_at))
    return {HEADER_SIGNED_AT: signed_at, HEADER_PRINCIPAL_SIGNATURE: signature}


def check_read_signature(
    session: Session, agent_id: uuid.UUID, signed_at: str, signature: str, *, now: dt.datetime
) -> None:
    """Check `signature` is the agent's principal asking to read it, within the window.

    The signature is checked before the time, as for agent requests, so a caller without
    the key learns nothing beyond "bad signature".
    """
    try:
        signed_moment = parse_timestamp(signed_at)
    except RequestSignatureError as exc:
        raise BreakerError(Problem.MALFORMED, str(exc)) from None
    agent = session.get(Agent, agent_id)
    if agent is None:
        raise BreakerError(Problem.NOT_FOUND, f"no agent {agent_id}")
    principal = session.get(Principal, agent.principal_id)
    message = read_agent_bytes(agent.id, signed_at)
    if principal is None or not verify(principal.public_key, message, signature):
        raise BreakerError(Problem.BAD_SIGNATURE, "read not signed by the agent's principal")
    if abs(now - signed_moment) > MAX_CLOCK_SKEW:
        raise BreakerError(
            Problem.STALE_TIMESTAMP, f"signed_at must be within {MAX_CLOCK_SKEW} of server time"
        )


def lock_agent(session: Session, agent_id: uuid.UUID) -> Agent:
    """Lock the agent row until commit (the monitor runner holds it for a whole run)."""
    agent = session.scalar(
        select(Agent)
        .where(Agent.id == agent_id)
        .with_for_update()
        .execution_options(populate_existing=True)
    )
    if agent is None:
        raise BreakerError(Problem.NOT_FOUND, f"no agent {agent_id}")
    return agent
