"""The Stripe test-mode adapter, offline: the real SDK talking to an in-memory Stripe.

What is checked here is what we send (parameters, idempotency keys, only test keys) and
how each Stripe answer maps onto the adapter protocol. `test_stripe_network.py` runs the
same flows against Stripe's real test mode.
"""

from typing import Any

import pytest
import stripe
from fastapi.testclient import TestClient
from sqlalchemy.orm import Session

from agentguard.audit.events import OPERATOR
from agentguard.gateway.actions import get_payment_adapter
from agentguard.gateway.app import app
from agentguard.monitor.breaker import freeze
from agentguard.payments.base import PaymentAdapter, PaymentResult
from agentguard.payments.stripe_test import StripeTestAdapter
from tests.payments.fake_stripe import FakeStripe
from tests.test_api_pay import NOW, Clock, World, decided, pay

TEST_KEY = "sk_test_offline"  # never sent anywhere: the fake is the network
PAYMENT: dict[str, Any] = {
    "merchant": "trains.example",
    "amount_minor": 2_000,
    "currency": "USD",
    "ref": "req-1",
}
CREATE = ("post", "/v1/payment_intents")


@pytest.fixture
def fake() -> FakeStripe:
    return FakeStripe()


def adapter_on(fake: FakeStripe, **options: Any) -> StripeTestAdapter:
    options.setdefault("max_network_retries", 0)
    return StripeTestAdapter(
        TEST_KEY,
        decline_merchants=frozenset({"declines.example"}),
        http_client=fake,
        **options,
    )


@pytest.fixture
def adapter(fake: FakeStripe) -> StripeTestAdapter:
    return adapter_on(fake)


def test_is_a_payment_adapter(adapter: StripeTestAdapter) -> None:
    checked: PaymentAdapter = adapter  # mypy checks the shape here
    assert isinstance(checked, PaymentAdapter)


# --- test keys only ----------------------------------------------------------------------


@pytest.mark.parametrize(
    "key", ["sk_live_abc123", "rk_live_abc123", "pk_test_abc123", "abc", "", "SK_TEST_abc"]
)
def test_only_test_secret_keys_are_accepted(key: str) -> None:
    with pytest.raises(ValueError, match="test-mode keys") as caught:
        StripeTestAdapter(key)
    if key:
        assert key not in str(caught.value)  # a key is never echoed back


@pytest.mark.parametrize("key", ["sk_test_abc123", "rk_test_abc123"])
def test_test_keys_are_accepted(key: str) -> None:
    StripeTestAdapter(key)  # no call is made until a payment


def test_the_key_is_what_authenticates(fake: FakeStripe, adapter: StripeTestAdapter) -> None:
    adapter.authorize(**PAYMENT)
    assert fake.calls[0].authorization == f"Bearer {TEST_KEY}"


# --- authorize ---------------------------------------------------------------------------


def test_authorize_creates_a_manual_capture_intent(
    fake: FakeStripe, adapter: StripeTestAdapter
) -> None:
    result = adapter.authorize(**PAYMENT)
    assert result.succeeded
    assert result.reference == "pi_fake1"
    assert fake.intents["pi_fake1"]["status"] == "requires_capture"

    [call] = fake.calls
    assert (call.method, call.path) == CREATE
    assert call.idempotency_key == "agentguard:req-1:authorize"
    assert call.params == {
        "amount": "2000",
        "currency": "usd",  # Stripe wants lower case
        "capture_method": "manual",  # hold only
        "confirm": "true",
        "payment_method": "pm_card_visa",
        "automatic_payment_methods[enabled]": "true",
        "automatic_payment_methods[allow_redirects]": "never",
        "description": "AgentGuard test payment to trains.example",
        # Only our ref and the merchant: nothing about the principal or the agent.
        "metadata[agentguard_ref]": "req-1",
        "metadata[merchant]": "trains.example",
    }


def test_declined_card_is_a_decline_not_an_error(
    fake: FakeStripe, adapter: StripeTestAdapter
) -> None:
    result = adapter.authorize(**{**PAYMENT, "merchant": "declines.example"})
    assert not result.succeeded
    assert result.reference == "pi_fake1"  # the declined intent, for reconciliation
    assert result.detail == "declined by Stripe: generic_decline"
    assert fake.calls[0].params["payment_method"] == "pm_card_visa_chargeDeclined"


def test_card_that_wants_3d_secure_is_cancelled_and_not_held(
    fake: FakeStripe, adapter: StripeTestAdapter
) -> None:
    """No customer is there to authenticate: cancel the intent, report it as not held."""
    fake.needs_action = True
    result = adapter.authorize(**PAYMENT)
    assert (result.succeeded, result.reference) == (False, "pi_fake1")
    assert result.detail == "not held by Stripe: requires_action"
    assert fake.intents["pi_fake1"]["status"] == "canceled"
    assert fake.calls[-1].idempotency_key == "agentguard:req-1:cancel"
    with pytest.raises(ValueError, match="declined, nothing to capture"):
        adapter.capture("req-1")


def test_declined_payment_cannot_be_captured_and_release_does_nothing(
    fake: FakeStripe, adapter: StripeTestAdapter
) -> None:
    adapter.authorize(**{**PAYMENT, "merchant": "declines.example"})
    with pytest.raises(ValueError, match="declined, nothing to capture"):
        adapter.capture("req-1")
    adapter.release("req-1")
    assert fake.stripe_calls == [CREATE]  # neither went to Stripe


@pytest.mark.parametrize("amount", [0, -500, True, 20.0, "2000"])
def test_bad_amount_is_refused_before_stripe(fake: FakeStripe, amount: Any) -> None:
    with pytest.raises(ValueError, match="amount_minor"):
        adapter_on(fake).authorize(**{**PAYMENT, "amount_minor": amount})
    assert fake.calls == []


def test_empty_ref_is_refused_before_stripe(fake: FakeStripe, adapter: StripeTestAdapter) -> None:
    with pytest.raises(ValueError, match="ref"):
        adapter.authorize(**{**PAYMENT, "ref": ""})
    assert fake.calls == []


# --- capture and release -----------------------------------------------------------------


def test_capture_takes_the_held_payment(fake: FakeStripe, adapter: StripeTestAdapter) -> None:
    held = adapter.authorize(**PAYMENT)
    captured = adapter.capture("req-1")
    assert captured.succeeded
    assert captured.reference == held.reference
    assert fake.intents["pi_fake1"]["status"] == "succeeded"
    assert fake.calls[-1].path == "/v1/payment_intents/pi_fake1/capture"
    assert fake.calls[-1].idempotency_key == "agentguard:req-1:capture"


def test_release_cancels_the_intent(fake: FakeStripe, adapter: StripeTestAdapter) -> None:
    adapter.authorize(**PAYMENT)
    adapter.release("req-1")
    assert fake.intents["pi_fake1"]["status"] == "canceled"
    assert fake.calls[-1].path == "/v1/payment_intents/pi_fake1/cancel"
    assert fake.calls[-1].idempotency_key == "agentguard:req-1:cancel"


def test_released_payment_cannot_be_captured(fake: FakeStripe, adapter: StripeTestAdapter) -> None:
    adapter.authorize(**PAYMENT)
    adapter.release("req-1")
    with pytest.raises(ValueError, match="released, nothing to capture"):
        adapter.capture("req-1")
    assert fake.intents["pi_fake1"]["status"] == "canceled"


def test_captured_payment_cannot_be_released(fake: FakeStripe, adapter: StripeTestAdapter) -> None:
    adapter.authorize(**PAYMENT)
    adapter.capture("req-1")
    with pytest.raises(ValueError, match="too late to release"):
        adapter.release("req-1")
    assert fake.intents["pi_fake1"]["status"] == "succeeded"


def test_hold_that_lapsed_at_stripe_is_a_failed_capture(
    fake: FakeStripe, adapter: StripeTestAdapter
) -> None:
    """Uncaptured holds expire after about 7 days: nothing taken, nothing held."""
    adapter.authorize(**PAYMENT)
    fake.lapse("pi_fake1")
    result = adapter.capture("req-1")
    assert (result.succeeded, result.reference) == (False, "pi_fake1")
    assert result.detail == "hold no longer held by Stripe"
    adapter.release("req-1")  # nothing left to release, no error


def test_capture_found_already_captured_at_stripe_is_a_success(
    fake: FakeStripe, adapter: StripeTestAdapter
) -> None:
    """E.g. captured by a retry whose answer was lost: Stripe says no, the intent says yes."""
    adapter.authorize(**PAYMENT)
    fake.intents["pi_fake1"]["status"] = "succeeded"
    assert adapter.capture("req-1").succeeded


@pytest.mark.parametrize("call", ["capture", "release"])
def test_unknown_ref_is_refused(fake: FakeStripe, adapter: StripeTestAdapter, call: str) -> None:
    with pytest.raises(ValueError, match="never authorized"):
        getattr(adapter, call)("req-1")
    assert fake.calls == []


# --- idempotency -------------------------------------------------------------------------


def test_repeated_calls_do_not_go_to_stripe_again(
    fake: FakeStripe, adapter: StripeTestAdapter
) -> None:
    first = adapter.authorize(**PAYMENT)
    assert adapter.authorize(**PAYMENT) == first
    adapter.capture("req-1")
    assert adapter.capture("req-1").succeeded
    assert adapter.authorize(**PAYMENT) == first  # not a new hold after the capture
    assert len(fake.calls) == 2  # one create, one capture
    assert len(fake.intents) == 1


@pytest.mark.parametrize(
    "change", [{"merchant": "shady.example"}, {"amount_minor": 2_001}, {"currency": "EUR"}]
)
def test_same_ref_with_different_details_is_refused(
    fake: FakeStripe, adapter: StripeTestAdapter, change: dict[str, Any]
) -> None:
    adapter.authorize(**PAYMENT)
    with pytest.raises(ValueError, match="already used"):
        adapter.authorize(**{**PAYMENT, **change})
    assert len(fake.intents) == 1


def test_after_a_restart_stripe_replays_the_same_hold(fake: FakeStripe) -> None:
    """A new process asking again for the same ref gets the first intent, not a second."""
    first = adapter_on(fake).authorize(**PAYMENT)
    again = adapter_on(fake).authorize(**PAYMENT)
    assert again == first
    assert len(fake.intents) == 1


def test_after_a_restart_stripe_refuses_the_ref_for_another_payment(fake: FakeStripe) -> None:
    adapter_on(fake).authorize(**PAYMENT)
    with pytest.raises(ValueError, match="already used"):
        adapter_on(fake).authorize(**{**PAYMENT, "amount_minor": 9_999})
    assert len(fake.intents) == 1


def test_after_a_restart_earlier_holds_cannot_be_captured(fake: FakeStripe) -> None:
    """Known limit: the ref → intent map is per process (the hold lapses by itself)."""
    adapter_on(fake).authorize(**PAYMENT)
    with pytest.raises(ValueError, match="never authorized"):
        adapter_on(fake).capture("req-1")


# --- Stripe cannot be reached ------------------------------------------------------------


def test_connection_failure_raises_so_the_outcome_is_unknown(fake: FakeStripe) -> None:
    fake.down = 1
    with pytest.raises(stripe.APIConnectionError):
        adapter_on(fake).authorize(**PAYMENT)


def test_server_error_raises_so_the_outcome_is_unknown(fake: FakeStripe) -> None:
    fake.server_error = True
    with pytest.raises(stripe.APIError):
        adapter_on(fake).authorize(**PAYMENT)


def test_sdk_retries_with_the_same_idempotency_key(
    fake: FakeStripe, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The SDK retries a dropped connection; our key makes the retry safe."""
    monkeypatch.setattr(FakeStripe, "_sleep_time_seconds", lambda self, n: 0)
    fake.down = 1
    result = adapter_on(fake, max_network_retries=2).authorize(**PAYMENT)
    assert result.succeeded
    assert [call.idempotency_key for call in fake.calls] == ["agentguard:req-1:authorize"] * 2
    assert len(fake.intents) == 1


def test_capture_failure_leaves_the_hold_for_a_retry(fake: FakeStripe) -> None:
    adapter = adapter_on(fake)
    adapter.authorize(**PAYMENT)
    fake.down = 1
    with pytest.raises(stripe.APIConnectionError):
        adapter.capture("req-1")
    assert fake.intents["pi_fake1"]["status"] == "requires_capture"
    assert adapter.capture("req-1").succeeded  # asking again with the same ref works


# --- behind the gateway ------------------------------------------------------------------


@pytest.mark.db
def test_gateway_pays_through_stripe(
    fake: FakeStripe, adapter: StripeTestAdapter, client: TestClient, world: World, clock: Clock
) -> None:
    use_adapter(adapter)
    result = decided(pay(client, world, clock))
    assert (result["status"], result["payment_reference"]) == ("executed", "pi_fake1")
    assert fake.stripe_calls == [CREATE, ("post", "/v1/payment_intents/pi_fake1/capture")]
    assert fake.calls[0].params["metadata[agentguard_ref]"] == result["id"]


@pytest.mark.db
def test_gateway_releases_the_stripe_hold_when_the_agent_is_frozen_meanwhile(
    fake: FakeStripe, client: TestClient, world: World, clock: Clock, app_session: Session
) -> None:
    """Freeze lands right after Stripe authorized: the intent is cancelled, never captured."""

    class FreezeAfterHold(StripeTestAdapter):
        def authorize(self, **payment: Any) -> PaymentResult:
            result = super().authorize(**payment)
            freeze(app_session, world.agent.id, reason="TEST", actor=OPERATOR, now=NOW)
            return result

    use_adapter(FreezeAfterHold(TEST_KEY, http_client=fake, max_network_retries=0))
    result = decided(pay(client, world, clock))
    assert (result["status"], result["detail"]) == ("cancelled", "hold released: AGENT_FROZEN")
    assert fake.intents["pi_fake1"]["status"] == "canceled"
    assert fake.stripe_calls == [CREATE, ("post", "/v1/payment_intents/pi_fake1/cancel")]


@pytest.mark.db
def test_gateway_records_a_stripe_decline_as_failed(
    fake: FakeStripe, adapter: StripeTestAdapter, client: TestClient, world: World, clock: Clock
) -> None:
    use_adapter(adapter)
    result = decided(pay(client, world, clock, merchant="declines.example"))
    assert (result["status"], result["detail"]) == (
        "failed",
        "declined by Stripe: generic_decline",
    )
    assert result["payment_reference"] == "pi_fake1"


def use_adapter(adapter: PaymentAdapter) -> None:
    app.dependency_overrides[get_payment_adapter] = lambda: adapter
