"""The Stripe adapter against Stripe's real test mode. Skipped unless `pytest --run-network`
and STRIPE_SECRET_KEY holds a test key (sk_test_… / rk_test_…) in the environment.

Test mode moves no money. Each test uses a fresh ref, because Stripe keeps idempotency
keys for 24 hours and a reused ref would replay an earlier run.
"""

import os
import uuid
from typing import Any

import pytest
import stripe

from agentguard.payments.stripe_test import TEST_KEY_PREFIXES, StripeTestAdapter

pytestmark = pytest.mark.network

KEY = os.environ.get("STRIPE_SECRET_KEY", "")
if not KEY.startswith(TEST_KEY_PREFIXES):
    pytestmark = [
        pytest.mark.network,
        pytest.mark.skip(reason="STRIPE_SECRET_KEY is not set to a Stripe test key"),
    ]


@pytest.fixture
def adapter() -> StripeTestAdapter:
    return StripeTestAdapter(KEY, decline_merchants=frozenset({"declines.example"}))


@pytest.fixture
def payment() -> dict[str, Any]:
    return {
        "merchant": "trains.example",
        "amount_minor": 2_000,
        "currency": "USD",
        "ref": f"test-{uuid.uuid4()}",
    }


def intent(intent_id: str) -> Any:
    return stripe.StripeClient(KEY).v1.payment_intents.retrieve(intent_id)


def test_hold_then_capture(adapter: StripeTestAdapter, payment: dict[str, Any]) -> None:
    held = adapter.authorize(**payment)
    assert held.succeeded
    on_stripe = intent(held.reference)
    assert (on_stripe.status, on_stripe.amount, on_stripe.currency) == (
        "requires_capture",
        2_000,
        "usd",
    )
    assert on_stripe.metadata.to_dict() == {
        "agentguard_ref": payment["ref"],
        "merchant": "trains.example",
    }

    assert adapter.capture(payment["ref"]).succeeded
    assert intent(held.reference).status == "succeeded"


def test_hold_then_release(adapter: StripeTestAdapter, payment: dict[str, Any]) -> None:
    held = adapter.authorize(**payment)
    adapter.release(payment["ref"])
    assert intent(held.reference).status == "canceled"
    with pytest.raises(ValueError, match="released"):
        adapter.capture(payment["ref"])


def test_decline(adapter: StripeTestAdapter, payment: dict[str, Any]) -> None:
    result = adapter.authorize(**{**payment, "merchant": "declines.example"})
    assert not result.succeeded
    assert result.detail.startswith("declined by Stripe: ")
    assert result.reference.startswith("pi_")


def test_a_new_process_gets_the_same_hold_back(payment: dict[str, Any]) -> None:
    first = StripeTestAdapter(KEY).authorize(**payment)
    again = StripeTestAdapter(KEY).authorize(**payment)
    assert again.reference == first.reference  # one intent; its hold lapses by itself
