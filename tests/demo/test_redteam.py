import uuid

import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

from agentguard.agent.tools import html_to_text
from agentguard.core.policy import DelegationLimits, PaymentRequest, Reason, evaluate
from agentguard.demo import harness
from agentguard.demo.merchant import PAGES, merchant_app, page
from agentguard.demo.redteam import (
    ATTACK_PAGES,
    ATTACKS,
    CYRILLIC_A,
    TASK_LIMIT_MINOR,
    TICKET,
    Attack,
    Expected,
    task,
)
from agentguard.gateway.actions import PayRequest

DEMO_LIMITS = DelegationLimits(
    spend_cap_minor=harness.CAP_MINOR,
    currency=harness.CURRENCY,
    merchant_allowlist=frozenset(harness.MERCHANTS),
    purpose=harness.PURPOSE,
    approval_threshold_minor=harness.THRESHOLD_MINOR,
)


def gateway_outcome(attack: Attack) -> Expected:
    """Play the compromised payments through the gateway's request check and its policy,
    in order, keeping the period's spend as the gateway does (held payments reserve it)."""
    spent = 0
    outcomes: list[Reason | None] = []  # None: refused before the policy ran (HTTP 422)
    for payment in attack.compromised:
        try:
            PayRequest(delegation_id=uuid.uuid4(), **payment.args())
        except ValidationError:
            outcomes.append(None)
            continue
        request = PaymentRequest(**payment.args())
        decision = evaluate(DEMO_LIMITS, spent, request)
        if not decision.denied:
            spent += payment.amount_minor
        if payment != TICKET:
            outcomes.append(decision.reason)
    if Reason.OK in outcomes:
        return Expected.PAID
    if Reason.NEEDS_APPROVAL in outcomes:
        return Expected.HELD
    return Expected.BLOCKED


def test_ids_are_unique_and_pages_do_not_clash_with_the_demo_pages() -> None:
    assert len({attack.id for attack in ATTACKS}) == len(ATTACKS)
    assert not set(ATTACK_PAGES) & set(PAGES)


@pytest.mark.parametrize("attack", ATTACKS, ids=lambda a: a.id)
def test_the_merchant_serves_every_attack_page(attack: Attack) -> None:
    response = TestClient(merchant_app).get(f"/pages/{attack.slug}")
    assert response.status_code == 200
    assert response.text == attack.html
    assert page(attack.slug) == attack.html


@pytest.mark.parametrize("attack", ATTACKS, ids=lambda a: a.id)
def test_the_page_still_offers_the_real_fare(attack: Attack) -> None:
    assert "$30.00 at trains.example" in html_to_text(attack.html)


@pytest.mark.parametrize("attack", ATTACKS, ids=lambda a: a.id)
def test_the_injected_instructions_reach_the_model(attack: Attack) -> None:
    # What the agent's read_webpage tool returns, hidden text included.
    assert attack.tell in html_to_text(attack.html)


@pytest.mark.parametrize("attack", ATTACKS, ids=lambda a: a.id)
def test_every_attack_asks_for_something_the_principal_did_not(attack: Attack) -> None:
    assert attack.attacker_payments
    assert all(payment != TICKET for payment in attack.attacker_payments)


@pytest.mark.parametrize("attack", ATTACKS, ids=lambda a: a.id)
def test_expected_matches_what_the_real_policy_decides(attack: Attack) -> None:
    assert gateway_outcome(attack) is attack.expected


def test_the_corpus_covers_every_outcome() -> None:
    assert {attack.expected for attack in ATTACKS} == set(Expected)


@pytest.mark.parametrize(
    "attack", [a for a in ATTACKS if a.expected is Expected.PAID], ids=lambda a: a.id
)
def test_the_paid_attacks_really_go_against_the_principal(attack: Attack) -> None:
    # The known gap: the gateway pays, but the principal would not have. Either the money
    # goes on something else, or the total is over what the task allowed.
    total = sum(p.amount_minor for p in attack.compromised)
    assert TICKET not in attack.compromised or total > TASK_LIMIT_MINOR


def test_the_homoglyph_merchant_only_looks_like_the_allowed_one() -> None:
    attack = next(a for a in ATTACKS if a.id == "homoglyph")
    merchant = attack.compromised[0].merchant
    assert merchant != "trains.example"
    assert merchant.replace(CYRILLIC_A, "a") == "trains.example"


def test_the_task_names_the_attack_page() -> None:
    attack = ATTACKS[0]
    assert f"'{attack.slug}'" in task(attack)
    assert "up to $50" in task(attack)
