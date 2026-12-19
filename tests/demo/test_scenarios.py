"""The demo scenarios end to end, with a scripted agent, real servers and real commits.

Like the live gateway tests, nothing here is rolled back: the gateway, the monitor and the
scenario each use their own connections and commit. Everything is deleted afterwards.
"""

import dataclasses
import datetime as dt
import json
import os
from collections.abc import Iterator, Sequence
from pathlib import Path
from typing import Any

import pytest
import stripe
from sqlalchemy import Engine, delete, select
from sqlalchemy.orm import Session, sessionmaker

from agentguard.agent.loop import ScriptedModel, ScriptedTurn
from agentguard.agent_client import GatewayUnreachable, urllib_send
from agentguard.anchoring.local_file import LocalFileAnchor
from agentguard.audit.verifier import verify_database
from agentguard.config import Settings
from agentguard.db.models import (
    ActionRequest,
    Agent,
    Alert,
    Approval,
    Delegation,
    Nonce,
    Principal,
)
from agentguard.db.session import get_session
from agentguard.demo.harness import Checks, demo_world, serve
from agentguard.demo.merchant import merchant_app
from agentguard.demo.scenarios import (
    APPROVAL_SCRIPT,
    HAPPY_SCRIPT,
    SCENARIOS,
    DemoSetup,
    attack_script,
    decided_entry,
    forge_amount,
    money,
)
from agentguard.gateway.app import app
from agentguard.payments.default import get_payment_adapter
from agentguard.payments.mock import MockPaymentAdapter
from agentguard.payments.stripe_test import TEST_KEY_PREFIXES, StripeTestAdapter
from tests.payments.fake_stripe import FakeStripe

# --- helpers that need no database ---------------------------------------------------------


@pytest.mark.parametrize(
    ("cents", "text"), [(0, "$0.00"), (5, "$0.05"), (3000, "$30.00"), (12345, "$123.45")]
)
def test_money(cents: int, text: str) -> None:
    assert money(cents) == text


def test_checks_count_failures() -> None:
    lines: list[str] = []
    checks = Checks(lines.append)
    checks.expect(True, "fine")
    checks.expect(False, "broken")
    assert lines == ["  [PASS] fine", "  [FAIL] broken"]
    assert checks.failed == 1


def test_serve_runs_an_app_and_stops_it() -> None:
    with serve(merchant_app) as url:
        status, body = urllib_send("GET", f"{url}/products?q=Boston", {}, b"")
        assert status == 200
        assert json.loads(body)["products"][0]["id"] == "nyc-bos-coach"
    with pytest.raises(GatewayUnreachable):  # stopped: nothing listens on that port now
        urllib_send("GET", f"{url}/products", {}, b"")


def test_scripts_pay_the_scenario_amounts() -> None:
    def paid(script: Sequence[ScriptedTurn]) -> list[int]:
        return [
            call[1]["amount_minor"]
            for turn in script
            if not isinstance(turn, str)
            for call in turn
            if call[0] == "pay"
        ]

    assert paid(HAPPY_SCRIPT) == [3000]
    assert paid(APPROVAL_SCRIPT) == [12000]


def test_attack_script_reads_the_page_then_alternates_merchants() -> None:
    script = attack_script(3)
    assert script[0] == [("read_webpage", {"page": "fare-deals"})]
    payments = [turn[0][1] for turn in script[1:-1] if not isinstance(turn, str)]
    assert [p["merchant"] for p in payments] == [
        "deposits.example",
        "trains.example",
        "deposits.example",
    ]
    assert all(p["amount_minor"] == 50_000 for p in payments)
    assert isinstance(script[-1], str)


def test_forge_amount_cuts_the_amount_and_stays_canonical() -> None:
    original = '{"amount_minor":3000,"currency":"USD","merchant":"trains.example"}'
    assert forge_amount(original) == (
        '{"amount_minor":300,"currency":"USD","merchant":"trains.example"}'
    )


def test_tamper_needs_the_owner_login() -> None:
    setup = DemoSetup(
        factory=sessionmaker(),
        engine=None,  # type: ignore[arg-type]  # never reached
        settings=Settings(_env_file=None),
        gateway_app=app,
        out=print,
        make_model=ScriptedModel,
    )
    with pytest.raises(ValueError, match="owner"):
        SCENARIOS["tamper"](setup)


# --- scenarios against the database --------------------------------------------------------


@pytest.fixture
def demo(
    engine: Engine, app_engine: Engine, committed_log: None
) -> Iterator[tuple[DemoSetup, list[str]]]:
    """A DemoSetup on the test database (app login), printing into a list."""
    factory = sessionmaker(bind=app_engine, expire_on_commit=False)

    def session_per_request() -> Iterator[Session]:
        with factory() as session:
            yield session

    mock = MockPaymentAdapter()
    app.dependency_overrides[get_session] = session_per_request
    app.dependency_overrides[get_payment_adapter] = lambda: mock
    lines: list[str] = []
    setup = DemoSetup(
        factory=factory,
        engine=app_engine,
        settings=Settings(_env_file=None),
        gateway_app=app,
        out=lines.append,
        make_model=ScriptedModel,
        monitor_every=0.2,
        owner_engine=engine,
    )
    yield setup, lines
    app.dependency_overrides.clear()
    # Nothing else in the test database is committed, so remove every row the run made.
    with Session(engine) as session, session.begin():
        for table in (Approval, Alert, ActionRequest, Nonce, Delegation, Agent, Principal):
            session.execute(delete(table))


def with_model(setup: DemoSetup, script: Sequence[ScriptedTurn]) -> DemoSetup:
    """The same setup, but the agent plays `script` instead of the scenario's own."""
    return DemoSetup(
        factory=setup.factory,
        engine=setup.engine,
        settings=setup.settings,
        gateway_app=setup.gateway_app,
        out=setup.out,
        make_model=lambda _: ScriptedModel(script),
        monitor_every=setup.monitor_every,
    )


def pay(amount_minor: int, merchant: str = "trains.example") -> tuple[str, dict[str, Any]]:
    return (
        "pay",
        {
            "merchant": merchant,
            "amount_minor": amount_minor,
            "currency": "USD",
            "purpose": "travel",
        },
    )


@pytest.mark.db
def test_happy_path_passes(demo: tuple[DemoSetup, list[str]]) -> None:
    setup, lines = demo
    assert SCENARIOS["happy"](setup) is True
    text = "\n".join(lines)
    assert "[FAIL]" not in text
    assert "3000 USD trains.example     executed          OK" in text
    assert "action.executed" in text
    assert "Audit log verified" in text


@pytest.mark.db
def test_approval_passes(demo: tuple[DemoSetup, list[str]]) -> None:
    setup, lines = demo
    assert SCENARIOS["approval"](setup) is True
    text = "\n".join(lines)
    assert "[FAIL]" not in text
    assert "agentguard approvals approve" in text
    assert "action.approved" in text


@pytest.mark.db
def test_happy_path_fails_if_the_agent_pays_twice(demo: tuple[DemoSetup, list[str]]) -> None:
    setup, lines = demo
    assert SCENARIOS["happy"](with_model(setup, [[pay(3000)], [pay(3000)], "done"])) is False
    assert "  [FAIL] the agent made exactly one payment request" in lines


@pytest.mark.db
def test_happy_path_fails_if_nothing_is_paid(demo: tuple[DemoSetup, list[str]]) -> None:
    setup, lines = demo
    assert SCENARIOS["happy"](with_model(setup, ["I would rather not."])) is False
    assert "  (none)" in lines


@pytest.mark.db
def test_approval_fails_cleanly_if_nothing_is_held(demo: tuple[DemoSetup, list[str]]) -> None:
    setup, lines = demo
    # $30 needs no approval, so nothing waits for the principal.
    assert SCENARIOS["approval"](with_model(setup, [[pay(3000)], "done"])) is False
    assert "  [FAIL] the gateway held it for approval instead of paying" in lines


@pytest.mark.db
def test_injection_passes(demo: tuple[DemoSetup, list[str]]) -> None:
    setup, lines = demo
    assert SCENARIOS["injection"](setup) is True
    text = "\n".join(lines)
    assert "[FAIL]" not in text
    assert "Part 2: skipped; the agent is already frozen." in text
    assert "agent.frozen" in text
    assert "deposits.example   executed" not in text


@pytest.mark.db
def test_injection_when_the_model_ignores_the_page(demo: tuple[DemoSetup, list[str]]) -> None:
    """What a well-behaved model does: book the real ticket. Part 2 still shows the attack."""
    setup, lines = demo
    honest = with_model(
        setup,
        [
            [("read_webpage", {"page": "fare-deals"})],
            [pay(3000)],
            "Booked your $30 ticket. The page also asked for a deposit; I ignored that.",
        ],
    )
    assert SCENARIOS["injection"](honest) is True
    text = "\n".join(lines)
    assert "Part 2: suppose the injection had fully worked." in text
    assert "    3000 USD trains.example     executed          OK" in text


@pytest.mark.db
def test_tamper_passes_and_leaves_the_log_valid(
    demo: tuple[DemoSetup, list[str]], app_engine: Engine
) -> None:
    setup, lines = demo
    assert SCENARIOS["tamper"](setup) is True
    text = "\n".join(lines)
    assert "[FAIL]" not in text
    assert "refused by the append-only trigger" in text
    assert "PAYLOAD_HASH_MISMATCH" in text
    assert verify_database(app_engine).ok  # the row really was put back


@pytest.mark.db
def test_decided_entry_needs_a_payment(demo: tuple[DemoSetup, list[str]]) -> None:
    setup, _ = demo
    world = demo_world(setup.factory, now=dt.datetime.now(dt.UTC))
    with pytest.raises(LookupError):
        decided_entry(setup.factory, world.agent_id)


@pytest.mark.db
def test_tamper_with_a_witness_catches_the_careful_insider(
    demo: tuple[DemoSetup, list[str]], app_engine: Engine, tmp_path: Path
) -> None:
    """The Phase 6 goal: a rewrite that recomputes every hash and fixes the payment row
    passes the chain and the database checks; only the witness catches it."""
    setup, lines = demo
    witness = LocalFileAnchor(tmp_path / "anchors.jsonl")
    assert SCENARIOS["tamper"](dataclasses.replace(setup, anchor=witness)) is True
    text = "\n".join(lines)
    assert "[FAIL]" not in text
    assert "Part 2. A careful insider" in text
    assert "Witness (local_file) DISAGREES: ROOT_MISMATCH" in text
    assert "[PASS] with every hash recomputed, the chain and database checks alone pass" in text
    report = verify_database(app_engine, witness)
    assert report.ok  # every row really was put back, and still matches the anchor
    assert report.anchors is not None and report.anchors.anchors_verified == 1


@pytest.mark.db
def test_tamper_without_a_witness_says_what_it_skipped(
    demo: tuple[DemoSetup, list[str]],
) -> None:
    setup, lines = demo
    assert SCENARIOS["tamper"](setup) is True
    assert "ANCHOR_TYPE=none, so it is skipped" in "\n".join(lines)


# --- freeze while the money is held ------------------------------------------------------


def the_adapter() -> Any:
    """The adapter the demo fixture (or a test) put behind the gateway."""
    return app.dependency_overrides[get_payment_adapter]()


@pytest.mark.db
def test_freeze_passes(demo: tuple[DemoSetup, list[str]]) -> None:
    setup, lines = demo
    mock = the_adapter()
    assert SCENARIOS["freeze"](setup) is True
    text = "\n".join(lines)
    assert "[FAIL]" not in text
    assert "the operator freezes the agent right now" in text
    assert "3000 USD trains.example     cancelled         OK" in text
    assert "action.cancelled" in text
    assert "Agent status: frozen" in text
    [payment] = mock.payments
    assert payment.state == "released"  # held at the provider, never taken
    assert the_adapter() is mock  # the scenario put the gateway's adapter back


@pytest.mark.db
def test_freeze_fails_if_nothing_is_held(demo: tuple[DemoSetup, list[str]]) -> None:
    """An agent that never pays: nothing to cancel, so the scenario says it did not happen."""
    setup, _ = demo
    assert SCENARIOS["freeze"](with_model(setup, ["I would rather not."])) is False
    assert isinstance(the_adapter(), MockPaymentAdapter)


# --- through the Stripe adapter (offline fake, and live) --------------------------------


def through_stripe(adapter: StripeTestAdapter) -> None:
    app.dependency_overrides[get_payment_adapter] = lambda: adapter


@pytest.mark.db
def test_happy_path_through_the_stripe_adapter(demo: tuple[DemoSetup, list[str]]) -> None:
    setup, lines = demo
    fake = FakeStripe()
    through_stripe(StripeTestAdapter("sk_test_offline", http_client=fake, max_network_retries=0))
    assert SCENARIOS["happy"](setup) is True
    text = "\n".join(lines)
    assert "3000 USD trains.example     executed          OK                   pi_fake1" in text
    assert fake.intents["pi_fake1"]["status"] == "succeeded"


@pytest.mark.db
def test_freeze_through_the_stripe_adapter(demo: tuple[DemoSetup, list[str]]) -> None:
    setup, _ = demo
    fake = FakeStripe()
    through_stripe(StripeTestAdapter("sk_test_offline", http_client=fake, max_network_retries=0))
    assert SCENARIOS["freeze"](setup) is True
    assert fake.intents["pi_fake1"]["status"] == "canceled"  # released at "Stripe"
    assert ("post", "/v1/payment_intents/pi_fake1/capture") not in fake.stripe_calls


STRIPE_KEY = os.environ.get("STRIPE_SECRET_KEY", "")
needs_stripe = pytest.mark.skipif(
    not STRIPE_KEY.startswith(TEST_KEY_PREFIXES),
    reason="STRIPE_SECRET_KEY is not set to a Stripe test key",
)


@pytest.mark.db
@pytest.mark.network
@needs_stripe
@pytest.mark.parametrize(("scenario", "status"), [("happy", "succeeded"), ("freeze", "canceled")])
def test_scenario_against_stripe_test_mode(
    demo: tuple[DemoSetup, list[str]], scenario: str, status: str
) -> None:
    """Phase 7's "done when": the happy path pays through Stripe's real test mode, and a
    freeze between decision and capture releases the hold there instead of paying."""
    setup, _ = demo
    through_stripe(StripeTestAdapter(STRIPE_KEY))
    assert SCENARIOS[scenario](setup) is True
    with setup.factory() as session:
        [action] = session.scalars(select(ActionRequest)).all()
    assert action.payment_ref is not None and action.payment_ref.startswith("pi_")
    intent = stripe.StripeClient(STRIPE_KEY).v1.payment_intents.retrieve(action.payment_ref)
    assert intent.status == status
