"""The gateway as a real server, with real transactions: parallel requests and the CLI client.

Unlike the other API tests, nothing here runs inside a rolled-back transaction. Each
request gets its own database connection and commits, exactly as in production, because
the row lock under test only matters between separate transactions. The data each test
creates is deleted afterwards.
"""

import datetime as dt
import socket
import threading
import time
from collections.abc import Callable, Iterator
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import pytest
import uvicorn
from sqlalchemy import Engine, delete, select
from sqlalchemy.orm import Session, sessionmaker
from typer.testing import CliRunner, Result

from agentguard import cli, spending
from agentguard.agent_client import GatewayClient, GatewayReply
from agentguard.audit import events
from agentguard.core.crypto import KeyPair, generate_keypair
from agentguard.core.hashchain import verify_chain
from agentguard.db.models import (
    ActionRequest,
    Agent,
    Alert,
    AuditLogEntry,
    Delegation,
    Nonce,
    Principal,
)
from agentguard.db.session import get_session
from agentguard.delegation.schema import DelegationPayload
from agentguard.delegation.service import issue, sign_delegation
from agentguard.gateway.actions import get_payment_adapter
from agentguard.gateway.app import app
from agentguard.monitor.breaker import freeze
from agentguard.payments.mock import MockPaymentAdapter
from tests.conftest import audit_events, wipe_audit_log
from tests.payments.hooked import HookedAdapter

pytestmark = pytest.mark.db


@pytest.fixture(scope="module")
def gateway_url() -> Iterator[str]:
    """The real app served by uvicorn on a free local port, in a background thread."""
    sock = socket.socket()
    sock.bind(("127.0.0.1", 0))
    port = sock.getsockname()[1]
    server = uvicorn.Server(uvicorn.Config(app, log_level="warning", lifespan="off"))
    thread = threading.Thread(target=server.run, kwargs={"sockets": [sock]}, daemon=True)
    thread.start()
    deadline = time.monotonic() + 10
    while not server.started:
        assert time.monotonic() < deadline, "gateway did not start"
        time.sleep(0.01)
    yield f"http://127.0.0.1:{port}"
    server.should_exit = True
    thread.join(timeout=10)
    sock.close()


@pytest.fixture
def adapter(app_engine: Engine) -> Iterator[MockPaymentAdapter]:
    """Point the served app at the app login (a new session per request) and a mock."""
    factory = sessionmaker(bind=app_engine, expire_on_commit=False)

    def session_per_request() -> Iterator[Session]:
        with factory() as session:
            yield session

    mock = MockPaymentAdapter(decline_merchants=frozenset({"declines.example"}))
    app.dependency_overrides[get_session] = session_per_request
    app.dependency_overrides[get_payment_adapter] = lambda: mock
    yield mock
    app.dependency_overrides.clear()


class LiveWorld:
    """A principal, an agent and one delegation, committed for real."""

    def __init__(
        self,
        agent: Agent,
        agent_keys: KeyPair,
        delegation: Delegation,
        principal_keys: KeyPair,
    ) -> None:
        self.agent = agent
        self.agent_keys = agent_keys
        self.delegation = delegation
        self.principal_keys = principal_keys


@pytest.fixture
def make_world(engine: Engine) -> Iterator[Callable[..., LiveWorld]]:
    """Create committed worlds as the owner, and delete everything they made afterwards."""
    made: list[LiveWorld] = []

    def make(cap_minor: int = 10_000, threshold_minor: int = 5_000) -> LiveWorld:
        now = dt.datetime.now(dt.UTC).replace(microsecond=0)
        principal_keys, agent_keys = generate_keypair(), generate_keypair()
        with Session(engine, expire_on_commit=False) as session, session.begin():
            principal = Principal(name="Asha", public_key=principal_keys.public_key)
            session.add(principal)
            session.flush()
            agent = Agent(
                principal_id=principal.id, name="booker", public_key=agent_keys.public_key
            )
            session.add(agent)
            session.flush()
            payload = DelegationPayload(
                principal_id=principal.id,
                agent_id=agent.id,
                agent_public_key=agent.public_key,
                spend_cap_minor=cap_minor,
                currency="USD",
                period="month",
                merchant_allowlist=["trains.example", "declines.example"],
                purpose="travel",
                approval_threshold_minor=threshold_minor,
                not_before=now - dt.timedelta(hours=1),
                expires_at=now + dt.timedelta(days=1),
            )
            delegation = issue(
                session, payload, sign_delegation(payload, principal_keys.private_key)
            )
        world = LiveWorld(agent, agent_keys, delegation, principal_keys)
        made.append(world)
        return world

    yield make

    with Session(engine) as session, session.begin():
        for world in made:
            agent_id = world.agent.id
            session.execute(delete(Alert).where(Alert.agent_id == agent_id))
            session.execute(delete(ActionRequest).where(ActionRequest.agent_id == agent_id))
            session.execute(delete(Nonce).where(Nonce.agent_id == agent_id))
            session.execute(delete(Delegation).where(Delegation.agent_id == agent_id))
            session.execute(delete(Agent).where(Agent.id == agent_id))
            session.execute(delete(Principal).where(Principal.id == world.agent.principal_id))
    # The gateway logged these worlds' events; rolled-back tests expect an empty log.
    wipe_audit_log(engine)


# --- two requests at once ----------------------------------------------------------------


@pytest.fixture
def slow_decisions(monkeypatch: pytest.MonkeyPatch) -> None:
    """Hold each decision open after reading spend so far, so parallel requests overlap.

    With the delegation row locked, the next request waits and then sees this one. Without
    the lock, every request would read the same spend and all would be allowed.
    """
    read_spend = spending.spend_so_far

    def slowly(*args: Any, **kwargs: Any) -> int:
        spent = read_spend(*args, **kwargs)
        time.sleep(0.2)
        return spent

    monkeypatch.setattr(spending, "spend_so_far", slowly)


def pay_in_parallel(gateway_url: str, world: LiveWorld, amounts: list[int]) -> list[GatewayReply]:
    client = GatewayClient(gateway_url, world.agent.id, world.agent_keys.private_key)
    start = threading.Barrier(len(amounts))

    def pay(amount: int) -> GatewayReply:
        start.wait()  # release every request at the same moment
        return client.pay(
            delegation_id=world.delegation.id,
            merchant="trains.example",
            amount_minor=amount,
            currency="USD",
            purpose="travel",
        )

    with ThreadPoolExecutor(max_workers=len(amounts)) as pool:
        return list(pool.map(pay, amounts))


@pytest.mark.usefixtures("slow_decisions")
@pytest.mark.parametrize(
    ("amounts", "executed"),
    [
        ([6_000, 6_000], 1),  # together over the 100.00 cap: only one gets through
        # 3 x 30.00 fit; the other four would take it over. (Five denials would be the
        # monitor's repeated-denials threshold, and it would freeze the agent mid-burst.)
        ([3_000] * 7, 3),
    ],
)
def test_parallel_requests_cannot_both_slip_under_the_cap(
    gateway_url: str,
    adapter: MockPaymentAdapter,
    make_world: Callable[..., LiveWorld],
    engine: Engine,
    amounts: list[int],
    executed: int,
) -> None:
    world = make_world(cap_minor=10_000, threshold_minor=10_000)
    replies = pay_in_parallel(gateway_url, world, amounts)

    assert all(reply.status_code == 200 for reply in replies), replies
    statuses = sorted((reply.body["status"], reply.body["reason"]) for reply in replies)
    over = len(amounts) - executed
    assert statuses == [("denied", "OVER_CAP")] * over + [("executed", "OK")] * executed
    assert len(adapter.payments) == executed
    assert sum(payment.amount_minor for payment in adapter.payments) <= 10_000

    # Every parallel request was logged, in one unbroken chain.
    with Session(engine) as session:
        logged = audit_events(session, prefix="action.")
        rows = session.scalars(select(AuditLogEntry).order_by(AuditLogEntry.seq))
        assert verify_chain(row.to_entry() for row in rows).ok
    assert [event for event, _, _ in logged].count("action.decided") == len(amounts)
    assert [event for event, _, _ in logged].count("action.executed") == executed


@pytest.mark.usefixtures("slow_decisions")
def test_parallel_requests_on_different_delegations_do_not_block_each_other(
    gateway_url: str, adapter: MockPaymentAdapter, make_world: Callable[..., LiveWorld]
) -> None:
    # The lock is per delegation: two agents each spending their own full cap both succeed.
    worlds = [make_world(cap_minor=6_000, threshold_minor=6_000) for _ in range(2)]
    with ThreadPoolExecutor(max_workers=2) as pool:
        replies = list(pool.map(lambda w: pay_in_parallel(gateway_url, w, [6_000])[0], worlds))
    assert [reply.body["status"] for reply in replies] == ["executed", "executed"]
    assert len(adapter.payments) == 2


# --- a freeze between hold and capture ---------------------------------------------------


def freeze_committed(app_engine: Engine, world: LiveWorld) -> None:
    """Freeze the agent from a separate connection, as the monitor or an operator would."""
    with Session(app_engine) as session, session.begin():
        freeze(
            session,
            world.agent.id,
            reason="TEST",
            actor=events.OPERATOR,
            now=dt.datetime.now(dt.UTC),
        )


def pay_once(gateway_url: str, world: LiveWorld) -> GatewayReply:
    return pay_in_parallel(gateway_url, world, [2_000])[0]


def test_freeze_committed_after_the_hold_releases_it(
    gateway_url: str,
    adapter: MockPaymentAdapter,
    make_world: Callable[..., LiveWorld],
    app_engine: Engine,
) -> None:
    """The re-check reads the agent row afresh: it sees a freeze another transaction
    committed after the decision, not the copy the request loaded at the start."""
    world = make_world()
    hooked = HookedAdapter(after_hold=lambda: freeze_committed(app_engine, world))
    app.dependency_overrides[get_payment_adapter] = lambda: hooked

    reply = pay_once(gateway_url, world)
    assert (reply.body["status"], reply.body["detail"]) == (
        "cancelled",
        "hold released: AGENT_FROZEN",
    )
    assert hooked.payments[0].state == "released"


def test_freeze_during_the_capture_waits_until_the_payment_is_recorded(
    gateway_url: str,
    adapter: MockPaymentAdapter,
    make_world: Callable[..., LiveWorld],
    app_engine: Engine,
    engine: Engine,
) -> None:
    """Past the re-check the gateway holds the agent row (FOR SHARE) until it commits, so
    a freeze cannot slip in between the check and the capture: it waits, then lands."""
    world = make_world()
    capturing, let_capture_finish = threading.Event(), threading.Event()

    def stall_capture() -> None:
        capturing.set()
        assert let_capture_finish.wait(10)

    hooked = HookedAdapter(before_capture=stall_capture)
    app.dependency_overrides[get_payment_adapter] = lambda: hooked

    with ThreadPoolExecutor(max_workers=2) as pool:
        paying = pool.submit(pay_once, gateway_url, world)
        assert capturing.wait(10)
        freezing = pool.submit(freeze_committed, app_engine, world)
        time.sleep(0.5)
        assert not freezing.done()  # blocked on the agent row lock
        let_capture_finish.set()
        reply = paying.result(timeout=10)
        freezing.result(timeout=10)  # and then it goes through

    assert reply.body["status"] == "executed"
    assert hooked.payments[0].state == "captured"
    with Session(engine) as session:
        assert session.get_one(Agent, world.agent.id).status == "frozen"
        logged = [event for event, _, _ in audit_events(session)]
    assert logged.index("action.executed") < logged.index("agent.frozen")


# --- the scripted client -----------------------------------------------------------------

runner = CliRunner()


def agent_pay(
    gateway_url: str, world: LiveWorld, key_file: Path, amount_minor: int, **options: str
) -> Result:
    args = {
        "agent-id": str(world.agent.id),
        "key": str(key_file),
        "delegation-id": str(world.delegation.id),
        "merchant": "trains.example",
        "amount-minor": str(amount_minor),
        "currency": "USD",
        "purpose": "travel",
        "gateway": gateway_url,
    } | options
    return runner.invoke(cli.app, ["agent", "pay", *(f"--{k}={v}" for k, v in args.items())])


def field(result: Result, label: str) -> str:
    for line in result.output.splitlines():
        if line.startswith(f"{label}:"):
            return line.split(":", 1)[1].strip()
    raise AssertionError(f"no {label!r} in output:\n{result.output}")


@pytest.fixture
def world_and_key(make_world: Callable[..., LiveWorld], tmp_path: Path) -> tuple[LiveWorld, Path]:
    world = make_world()  # 100.00 a month, approval above 50.00
    key_file = tmp_path / "agent.key"
    key_file.write_text(world.agent_keys.private_key + "\n", encoding="ascii")
    return world, key_file


def test_scripted_client_pays_within_limits_and_is_blocked_outside_them(
    gateway_url: str, adapter: MockPaymentAdapter, world_and_key: tuple[LiveWorld, Path]
) -> None:
    world, key = world_and_key

    paid = agent_pay(gateway_url, world, key, 3_000)
    assert paid.exit_code == 0, paid.output
    assert (field(paid, "status"), field(paid, "reason")) == ("executed", "OK")
    assert field(paid, "reference").startswith("mock_")

    elsewhere = agent_pay(gateway_url, world, key, 1_000, merchant="shady.example")
    assert elsewhere.exit_code == 2, elsewhere.output
    assert field(elsewhere, "reason") == "MERCHANT_NOT_ALLOWED"

    big = agent_pay(gateway_url, world, key, 6_000)  # above the 50.00 approval threshold
    assert big.exit_code == 2, big.output
    assert (field(big, "status"), field(big, "reason")) == ("pending_approval", "NEEDS_APPROVAL")

    over = agent_pay(gateway_url, world, key, 1_001)  # 30.00 + 60.00 + 10.01 > 100.00
    assert over.exit_code == 2, over.output
    assert field(over, "reason") == "OVER_CAP"
    assert field(over, "detail") == "amount 1001 exceeds remaining 1000"

    last = agent_pay(gateway_url, world, key, 1_000)  # exactly up to the cap
    assert last.exit_code == 0, last.output

    declined = agent_pay(gateway_url, world, key, 1, merchant="declines.example")
    assert declined.exit_code == 2, declined.output  # over the cap now, so never even tried
    assert field(declined, "reason") == "OVER_CAP"

    assert [p.amount_minor for p in adapter.payments] == [3_000, 1_000]


def test_scripted_client_reports_a_declined_payment(
    gateway_url: str, adapter: MockPaymentAdapter, world_and_key: tuple[LiveWorld, Path]
) -> None:
    world, key = world_and_key
    result = agent_pay(gateway_url, world, key, 1_000, merchant="declines.example")
    assert result.exit_code == 2, result.output
    assert field(result, "status") == "failed"
    assert field(result, "detail") == "declined by mock"


def test_scripted_client_with_the_wrong_key_is_refused(
    gateway_url: str,
    adapter: MockPaymentAdapter,
    world_and_key: tuple[LiveWorld, Path],
    tmp_path: Path,
) -> None:
    world, _ = world_and_key
    wrong = tmp_path / "wrong.key"
    wrong.write_text(generate_keypair().private_key, encoding="ascii")
    result = agent_pay(gateway_url, world, wrong, 1_000)
    assert result.exit_code == 1
    assert "HTTP 401" in result.output and "BAD_SIGNATURE" in result.output
    assert adapter.payments == []


def test_scripted_client_reports_a_bad_or_unreachable_gateway(
    world_and_key: tuple[LiveWorld, Path],
) -> None:
    world, key = world_and_key
    bad = agent_pay("ftp://gateway.test", world, key, 1_000)
    assert bad.exit_code == 1
    assert "gateway URL" in bad.output

    with socket.socket() as sock:  # a port that was free a moment ago
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    down = agent_pay(f"http://127.0.0.1:{port}", world, key, 1_000)
    assert down.exit_code == 1
    assert "cannot reach the gateway" in down.output


# --- the principal's CLI, over real HTTP --------------------------------------------------


def test_principal_reads_and_unfreezes_over_http(
    gateway_url: str,
    adapter: MockPaymentAdapter,
    make_world: Callable[..., LiveWorld],
    engine: Engine,
    tmp_path: Path,
) -> None:
    """The signed GET (no body) and the unfreeze POST through urllib and uvicorn."""
    world = make_world()
    with Session(engine) as session, session.begin():
        freeze(
            session,
            world.agent.id,
            reason="manual",
            actor=events.OPERATOR,
            now=dt.datetime.now(dt.UTC),
        )
    key = tmp_path / "principal.key"
    key.write_text(world.principal_keys.private_key, encoding="ascii")
    agent = str(world.agent.id)

    shown = CliRunner().invoke(
        cli.app, ["agent", "show", agent, f"--key={key}", f"--gateway={gateway_url}"]
    )
    assert shown.exit_code == 0, shown.output
    assert field(shown, "status") == "frozen"

    lifted = CliRunner().invoke(
        cli.app, ["agent", "unfreeze", agent, f"--key={key}", f"--gateway={gateway_url}", "--yes"]
    )
    assert lifted.exit_code == 0, lifted.output
    with Session(engine) as session:
        assert session.get_one(Agent, world.agent.id).status == "active"
