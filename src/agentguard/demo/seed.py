"""A ready-to-demo state: one principal, two agents, and some history to look at.

Everything goes through the real paths. Principals, agents and delegations are registered
and signed as the CLI does it; every payment request is signed with the agent's key and
sent over HTTP to the real gateway (served in-process, as the demo scenarios do), decided
by the policy, paid through PAYMENT_ADAPTER, watched by the monitor and written to the
audit log. So the dashboard, the CLI and `audit verify` see exactly what a real run
leaves behind, and the log verifies.

What it leaves (names carry a short tag, so running it again adds a new set):

- principal "Asha": signs both delegations; can approve, read and unfreeze.
- agent "travel-booker": travel on trains.example, $200 a day, approval above $100.
  Two tickets paid, one request to an unlisted merchant denied, and one $120 ticket
  waiting for approval (until APPROVAL_TTL_SECONDS runs out).
- agent "office-buyer": office supplies on paper.example, $100 a week, approval above
  $50. One order paid, then repeated tries at an unlisted shop: denied each time, and
  the monitor freezes the agent (repeated_denials).
- the log anchored to the configured witness, if there is one.

The private keys are written to `<keys_dir>/<tag>/` (owner-only, never overwritten), so
whoever runs the demo can act as the principal or an agent by hand afterwards.

Each step checks its outcome; anything unexpected stops the seed with `SeedError`
rather than leaving a demo state that tells the wrong story.
"""

import datetime as dt
import os
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from sqlalchemy.orm import Session, sessionmaker

from agentguard.agent_client import GatewayClient, GatewayReply
from agentguard.anchoring.base import Anchor
from agentguard.anchoring.service import anchor_new_entries
from agentguard.approvals.service import expires_at
from agentguard.audit import events
from agentguard.config import Settings
from agentguard.core.crypto import KeyPair, generate_keypair
from agentguard.db.models import ActionRequest, Agent, AuditAnchor, Principal
from agentguard.delegation.schema import DelegationPayload
from agentguard.delegation.service import issue, sign_delegation
from agentguard.demo.harness import serve

TRAVEL = {
    "purpose": "travel",
    "merchants": ["trains.example"],
    "cap_minor": 20_000,
    "period": "day",
    "threshold_minor": 10_000,
}
OFFICE = {
    "purpose": "office_supplies",
    "merchants": ["paper.example"],
    "cap_minor": 10_000,
    "period": "week",
    "threshold_minor": 5_000,
}
CURRENCY = "USD"
VALID_FOR = dt.timedelta(days=30)


class SeedError(Exception):
    """A step did not turn out as the demo needs; the message says which."""


@dataclass(frozen=True)
class SeededAgent:
    name: str
    agent_id: uuid.UUID
    delegation_id: uuid.UUID
    key_file: Path


@dataclass(frozen=True)
class SeedResult:
    tag: str
    principal_id: uuid.UUID
    principal_key_file: Path
    travel: SeededAgent
    office: SeededAgent
    waiting_id: uuid.UUID  # the request waiting for approval
    waiting_until: dt.datetime
    anchored: AuditAnchor | None  # None when no witness is configured


def seed(
    factory: sessionmaker[Session],
    gateway_app: Any,
    settings: Settings,
    *,
    keys_dir: Path,
    anchor: Anchor | None,
    now: dt.datetime,
) -> SeedResult:
    """Create the demo state described above. Commits as it goes."""
    tag = uuid.uuid4().hex[:6]
    folder = keys_dir / tag
    folder.mkdir(parents=True, exist_ok=False)

    principal_keys = generate_keypair()
    with factory() as session, session.begin():
        principal = Principal(name=f"Asha (demo {tag})", public_key=principal_keys.public_key)
        session.add(principal)
        session.flush()
        events.principal_registered(session, principal, actor=events.CLI)
        principal_id = principal.id
    principal_key_file = _save_key(folder / "principal.key", principal_keys)

    travel = _agent(
        factory, folder, principal_id, principal_keys, "travel-booker", tag, TRAVEL, now
    )
    office = _agent(factory, folder, principal_id, principal_keys, "office-buyer", tag, OFFICE, now)

    with serve(gateway_app) as url:
        traveller = _client(url, travel)
        _expect(_pay(traveller, travel, "trains.example", 4_550, TRAVEL), "executed")
        _expect(_pay(traveller, travel, "trains.example", 2_400, TRAVEL), "executed")
        _expect(_pay(traveller, travel, "cheap-flights.example", 3_000, TRAVEL), "denied")
        waiting = _expect(
            _pay(traveller, travel, "trains.example", 12_000, TRAVEL), "pending_approval"
        )

        buyer = _client(url, office)
        _expect(_pay(buyer, office, "paper.example", 4_000, OFFICE), "executed")
        for _ in range(settings.monitor_thresholds.denials_min):
            _expect(_pay(buyer, office, "gift-cards.example", 2_500, OFFICE), "denied")

    waiting_id = uuid.UUID(waiting["id"])
    with factory() as session:
        if session.get_one(Agent, office.agent_id).status != "frozen":
            raise SeedError("the monitor did not freeze office-buyer after its denials")
        waiting_until = expires_at(
            session.get_one(ActionRequest, waiting_id), settings.approval_ttl
        )

    anchored = None
    if anchor is not None:
        with factory() as session, session.begin():
            anchored = anchor_new_entries(session, anchor)

    return SeedResult(
        tag=tag,
        principal_id=principal_id,
        principal_key_file=principal_key_file,
        travel=travel,
        office=office,
        waiting_id=waiting_id,
        waiting_until=waiting_until,
        anchored=anchored,
    )


def _agent(
    factory: sessionmaker[Session],
    folder: Path,
    principal_id: uuid.UUID,
    principal_keys: KeyPair,
    name: str,
    tag: str,
    terms: dict[str, Any],
    now: dt.datetime,
) -> SeededAgent:
    """Register an agent and sign its delegation with the principal's key."""
    keys = generate_keypair()
    start = now.replace(microsecond=0)
    with factory() as session, session.begin():
        agent = Agent(principal_id=principal_id, name=f"{name} ({tag})", public_key=keys.public_key)
        session.add(agent)
        session.flush()
        events.agent_registered(session, agent, actor=events.CLI)
        payload = DelegationPayload(
            principal_id=principal_id,
            agent_id=agent.id,
            agent_public_key=agent.public_key,
            spend_cap_minor=terms["cap_minor"],
            currency=CURRENCY,
            period=terms["period"],
            merchant_allowlist=terms["merchants"],
            purpose=terms["purpose"],
            approval_threshold_minor=terms["threshold_minor"],
            not_before=start,
            expires_at=start + VALID_FOR,
        )
        delegation = issue(session, payload, sign_delegation(payload, principal_keys.private_key))
        ids = (agent.id, delegation.id)
    key_file = _save_key(folder / f"{name}.key", keys)
    return SeededAgent(name, ids[0], ids[1], key_file)


def _client(url: str, agent: SeededAgent) -> GatewayClient:
    private_key = agent.key_file.read_text(encoding="ascii").strip()
    return GatewayClient(url, agent.agent_id, private_key)


def _pay(
    client: GatewayClient,
    agent: SeededAgent,
    merchant: str,
    amount_minor: int,
    terms: dict[str, Any],
) -> GatewayReply:
    return client.pay(
        delegation_id=agent.delegation_id,
        merchant=merchant,
        amount_minor=amount_minor,
        currency=CURRENCY,
        purpose=terms["purpose"],
    )


def _expect(reply: GatewayReply, status: str) -> dict[str, Any]:
    body = reply.body
    if reply.status_code not in (200, 202) or body.get("status") != status:
        raise SeedError(
            f"expected status {status}, got HTTP {reply.status_code}: {body}. "
            "Is PAYMENT_ADAPTER working, and are the MONITOR_* settings the defaults?"
        )
    return body


def _save_key(path: Path, keys: KeyPair) -> Path:
    """Owner-only (0o600, ignored on Windows) and never over an existing file."""
    descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(descriptor, "w", encoding="ascii") as file:
        file.write(keys.private_key + "\n")
    return path
