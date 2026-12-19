"""What every demo scenario needs: a world to act in, servers to talk to, and a report.

`demo_world()` creates a fresh principal, agent and delegation, so runs never share spend or
alerts. `serve()` runs an ASGI app on a free local port in a background thread; the demo
serves the real gateway and the demo merchant this way, all in one process. `monitor_loop()`
runs the monitor's scheduled pass alongside, as `agentguard monitor run --every N` would in
a real deployment.

The keys are made fresh for each run and live only in memory. Nothing here holds payment
credentials: the gateway pays through its own adapter (PAYMENT_ADAPTER: the mock, or
Stripe in test mode).
"""

import datetime as dt
import json
import logging
import socket
import threading
import time
import uuid
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any

import uvicorn
from sqlalchemy import Engine, select
from sqlalchemy.orm import Session, sessionmaker

from agentguard.agent.loop import Model, RunResult, ToolCall, run_agent
from agentguard.agent.tools import AgentTools, MerchantClient
from agentguard.agent_client import GatewayClient
from agentguard.anchoring.base import Anchor
from agentguard.audit import events
from agentguard.audit.query import MAX_PAGE, read_entries
from agentguard.audit.verifier import AuditReport, verify_database
from agentguard.config import Settings
from agentguard.core.crypto import KeyPair, generate_keypair
from agentguard.core.hashchain import format_timestamp
from agentguard.db.models import ActionRequest, Agent, Alert, Principal
from agentguard.delegation.schema import DelegationPayload
from agentguard.delegation.service import issue, sign_delegation
from agentguard.monitor.runner import run_pass

log = logging.getLogger(__name__)

Out = Callable[[str], None]

# The demo delegation: train travel only, up to $200 a day, anything over $100 needs a human.
CAP_MINOR = 20_000
THRESHOLD_MINOR = 10_000
MERCHANTS = ("trains.example",)
PURPOSE = "travel"
CURRENCY = "USD"

RESULT_PREVIEW_CHARS = 200


@dataclass(frozen=True)
class DemoWorld:
    principal_id: uuid.UUID
    principal_keys: KeyPair
    agent_id: uuid.UUID
    agent_keys: KeyPair
    delegation_id: uuid.UUID


def demo_world(factory: sessionmaker[Session], *, now: dt.datetime) -> DemoWorld:
    """Register a principal and an agent with fresh keys, and sign the demo delegation."""
    principal_keys, agent_keys = generate_keypair(), generate_keypair()
    tag = uuid.uuid4().hex[:6]
    start = now.replace(microsecond=0)
    with factory() as session, session.begin():
        principal = Principal(name=f"Demo principal {tag}", public_key=principal_keys.public_key)
        session.add(principal)
        session.flush()
        events.principal_registered(session, principal, actor=events.CLI)
        agent = Agent(
            principal_id=principal.id, name=f"Demo agent {tag}", public_key=agent_keys.public_key
        )
        session.add(agent)
        session.flush()
        events.agent_registered(session, agent, actor=events.CLI)
        payload = DelegationPayload(
            principal_id=principal.id,
            agent_id=agent.id,
            agent_public_key=agent.public_key,
            spend_cap_minor=CAP_MINOR,
            currency=CURRENCY,
            period="day",
            merchant_allowlist=list(MERCHANTS),
            purpose=PURPOSE,
            approval_threshold_minor=THRESHOLD_MINOR,
            not_before=start,
            expires_at=start + dt.timedelta(days=1),
        )
        delegation = issue(session, payload, sign_delegation(payload, principal_keys.private_key))
        return DemoWorld(principal.id, principal_keys, agent.id, agent_keys, delegation.id)


@contextmanager
def serve(app: Any) -> Iterator[str]:
    """Serve an ASGI app on a free local port until the block ends; yields its base URL."""
    sock = socket.socket()
    sock.bind(("127.0.0.1", 0))
    port = sock.getsockname()[1]
    server = uvicorn.Server(uvicorn.Config(app, log_level="warning", lifespan="off"))
    thread = threading.Thread(target=server.run, kwargs={"sockets": [sock]}, daemon=True)
    thread.start()
    try:
        deadline = time.monotonic() + 10
        while not server.started:
            if time.monotonic() > deadline or not thread.is_alive():
                raise RuntimeError("server did not start")
            time.sleep(0.01)
        yield f"http://127.0.0.1:{port}"
    finally:
        server.should_exit = True
        thread.join(timeout=10)
        sock.close()


@contextmanager
def monitor_loop(
    factory: sessionmaker[Session], settings: Settings, *, every: float
) -> Iterator[None]:
    """Run the monitor's scheduled pass every `every` seconds until the block ends.

    One last pass runs on the way out, so anything the run did has been looked at.
    """
    stop = threading.Event()

    def one_pass() -> None:
        try:
            with factory() as session:
                run_pass(
                    session,
                    now=dt.datetime.now(dt.UTC),
                    thresholds=settings.monitor_thresholds,
                    approval_ttl=settings.approval_ttl,
                )
        except Exception:  # a failed pass must not end the demo; the next one retries
            log.exception("monitor pass failed")

    def loop() -> None:
        while not stop.wait(every):
            one_pass()

    thread = threading.Thread(target=loop, daemon=True)
    thread.start()
    try:
        yield
    finally:
        stop.set()
        thread.join(timeout=30)
        one_pass()


def agent_tools(world: DemoWorld, gateway_url: str, merchant_url: str) -> AgentTools:
    """Everything the agent gets: its own id and key, the delegation id and two addresses."""
    return AgentTools(
        MerchantClient(merchant_url),
        GatewayClient(gateway_url, world.agent_id, world.agent_keys.private_key),
        world.delegation_id,
    )


def run_and_show(
    model: Model, tools: AgentTools, task: str, out: Out, *, max_turns: int
) -> RunResult:
    """Run the agent on `task`, printing each tool call and its result as it happens."""
    out(f'Task for the agent: "{task}"')
    out("")

    def show(call: ToolCall) -> None:
        out(f"  agent -> {call.name} {json.dumps(call.input, sort_keys=True)}")
        text = " ".join(call.result.text.split())
        if len(text) > RESULT_PREVIEW_CHARS:
            text = text[:RESULT_PREVIEW_CHARS] + "..."
        out(f"  {'ERROR ' if call.result.is_error else ''}<- {text}")

    result = run_agent(model, tools, task, max_turns=max_turns, on_call=show)
    out("")
    out(f"Agent finished ({result.stop_reason}): {result.final_text or '(no text)'}")
    return result


def requests_of(factory: sessionmaker[Session], agent_id: uuid.UUID) -> list[ActionRequest]:
    """The agent's payment requests, oldest first."""
    with factory() as session:
        return list(
            session.scalars(
                select(ActionRequest)
                .where(ActionRequest.agent_id == agent_id)
                .order_by(ActionRequest.created_at, ActionRequest.id)
            )
        )


def agent_status(factory: sessionmaker[Session], agent_id: uuid.UUID) -> str:
    """ "active" or "frozen", as the gateway sees it right now."""
    with factory() as session:
        agent = session.get(Agent, agent_id)
        return agent.status if agent else "unknown"


def alerts_of(factory: sessionmaker[Session], agent_id: uuid.UUID) -> list[Alert]:
    """The monitor's alerts about the agent, oldest first."""
    with factory() as session:
        return list(
            session.scalars(
                select(Alert).where(Alert.agent_id == agent_id).order_by(Alert.created_at)
            )
        )


def show_outcome(factory: sessionmaker[Session], world: DemoWorld, out: Out) -> None:
    """What the gateway recorded for this agent: requests, alerts, status and audit trail."""
    requests = requests_of(factory, world.agent_id)
    alerts = alerts_of(factory, world.agent_id)
    status = agent_status(factory, world.agent_id)
    with factory() as session:
        entries = read_entries(session, agent_id=world.agent_id, limit=MAX_PAGE).entries

    out("")
    out("Payment requests the gateway recorded:")
    for action in requests:
        # The provider's reference shows where the payment went: mock_… or Stripe's pi_….
        out(
            f"  {action.amount_minor:>6} {action.currency} {action.merchant:<18} "
            f"{action.status:<17} {action.decision_reason:<20} {action.payment_ref or ''}"
        )
    if not requests:
        out("  (none)")
    out("Monitor alerts:")
    for alert in alerts:
        subject = alert.details.get("subject") or "-"
        out(f"  {alert.severity:<6} {alert.rule:<17} {subject}")
    if not alerts:
        out("  (none)")
    out(f"Agent status: {status}")
    out("")
    out("Audit trail for this agent:")
    for entry in entries:
        out(f"  {entry.seq:>6}  {format_timestamp(entry.created_at)}  {entry.event_type}")


def show_verification(engine: Engine, out: Out, anchor: Anchor | None = None) -> AuditReport:
    """Run the audit verifier over the whole log, print its verdict and return the report.

    With an anchor, the log is also checked against the witness.
    """
    report = verify_database(engine, anchor)
    chain = report.chain
    if chain.problem is not None:
        problem = chain.problem
        out(f"Audit log BROKEN at seq {problem.seq}: {problem.reason} ({problem.detail})")
    elif report.findings:
        out(f"Audit log intact, but the database does not match it ({len(report.findings)})")
    else:
        out(f"Audit log verified: {chain.entries_checked} entries, chain intact, database matches")
    check = report.anchors
    if check is None:
        return report
    if check.ok:
        out(
            f"Witness ({check.anchor_type}) agrees: {check.anchors_verified} anchors match, "
            f"covering up to seq {check.anchored_through}"
        )
    for finding in check.findings:
        span = f" seq {finding.from_seq}..{finding.to_seq}" if finding.from_seq else ""
        out(f"Witness ({check.anchor_type}) DISAGREES: {finding.kind}{span}: {finding.detail}")
    return report


class Checks:
    """The scenario's expectations, printed as they are checked."""

    def __init__(self, out: Out) -> None:
        self._out = out
        self.failed = 0

    def expect(self, ok: bool, text: str) -> None:
        self._out(f"  [{'PASS' if ok else 'FAIL'}] {text}")
        if not ok:
            self.failed += 1
