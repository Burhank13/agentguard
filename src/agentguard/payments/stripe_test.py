"""A payment adapter on Stripe, in test mode only. It refuses any key that could move money.

Each payment is one Stripe PaymentIntent, created with `capture_method=manual` and
confirmed at once with a test card: Stripe authorizes the amount and the intent waits in
`requires_capture` (the hold). `capture` takes it; `release` cancels the intent. Checked
against the Stripe docs and the `stripe` 17.2 SDK source on 2026-12-19.

- Idempotency: every call carries an idempotency key made from our `ref` and the step
  (`agentguard:<ref>:authorize`, `…:capture`, `…:cancel`), so a retry, ours or the SDK's,
  never creates or captures twice. Stripe keeps keys for at least 24 hours and refuses a
  key reused with different parameters (IdempotencyError → ValueError here).
- What Stripe sees: the amount, the currency, the merchant's name and our ref. Nothing
  about the principal or the agent.
- Declines: `decline_merchants` are paid with a test card Stripe always declines, so the
  gateway's decline path can be shown against the real API.
- The ref → PaymentIntent map lives in this process. After a restart, earlier holds can
  no longer be captured or released from here (ValueError, so the gateway records an
  unknown outcome); Stripe drops an uncaptured hold by itself after about 7 days, so the
  failure leaves the money untaken.
"""

import threading
from dataclasses import dataclass
from typing import Literal

import stripe

from agentguard.payments.base import PaymentResult

TEST_KEY_PREFIXES = ("sk_test_", "rk_test_")
# Stripe's test PaymentMethods (docs.stripe.com/testing): always authorizes / always declined.
APPROVING_CARD = "pm_card_visa"
DECLINING_CARD = "pm_card_visa_chargeDeclined"

State = Literal["declined", "held", "captured", "released"]


@dataclass
class _Payment:
    """What this adapter knows about one ref. Mutable: `state` moves on."""

    merchant: str
    amount_minor: int
    currency: str
    result: PaymentResult  # the answer to authorize; `reference` is the PaymentIntent id
    state: State


class StripeTestAdapter:
    """Holds, captures and releases payments through Stripe's test mode."""

    def __init__(
        self,
        secret_key: str,
        *,
        decline_merchants: frozenset[str] = frozenset(),
        http_client: stripe.HTTPClient | None = None,
        max_network_retries: int = 2,
    ) -> None:
        if not secret_key.startswith(TEST_KEY_PREFIXES):
            # Never echo the key: it is a secret either way.
            raise ValueError("only Stripe test-mode keys (sk_test_… or rk_test_…) are accepted")
        self._client = stripe.StripeClient(
            secret_key, http_client=http_client, max_network_retries=max_network_retries
        )
        self._decline_merchants = decline_merchants
        self._payments: dict[str, _Payment] = {}
        # Guards the map only; Stripe calls are made outside it, so payments run in parallel.
        self._lock = threading.Lock()

    def authorize(
        self, *, merchant: str, amount_minor: int, currency: str, ref: str
    ) -> PaymentResult:
        # bool is a subclass of int; True must not count as one cent.
        if type(amount_minor) is not int or amount_minor <= 0:
            raise ValueError("amount_minor must be a positive int")
        if not ref:
            raise ValueError("ref must not be empty")

        with self._lock:
            earlier = self._payments.get(ref)
        if earlier is not None:
            # Answer from memory: Stripe would replay the first response, which no longer
            # says where the payment is (e.g. captured since).
            if (earlier.merchant, earlier.amount_minor, earlier.currency) != (
                merchant,
                amount_minor,
                currency,
            ):
                raise ValueError(f"ref {ref} was already used for a different payment")
            return earlier.result

        card = DECLINING_CARD if merchant in self._decline_merchants else APPROVING_CARD
        try:
            intent = self._client.v1.payment_intents.create(
                {
                    "amount": amount_minor,
                    "currency": currency.lower(),
                    "capture_method": "manual",
                    "confirm": True,
                    "payment_method": card,
                    # No redirecting methods, so no return_url. (`error_on_requires_action`
                    # is refused by Stripe together with automatic_payment_methods; a card
                    # that wants 3-D Secure comes back `requires_action`, handled below.)
                    "automatic_payment_methods": {"enabled": True, "allow_redirects": "never"},
                    "description": f"AgentGuard test payment to {merchant}",
                    "metadata": {"agentguard_ref": ref, "merchant": merchant},
                },
                {"idempotency_key": f"agentguard:{ref}:authorize"},
            )
        except stripe.CardError as exc:
            declined = exc.error.payment_intent if exc.error is not None else None
            if declined is None:
                raise  # a card error about no intent: we cannot say what happened
            code = (exc.error.decline_code if exc.error else None) or exc.code or "card_error"
            result = PaymentResult(False, declined.id, f"declined by Stripe: {code}")
            return self._remember(ref, merchant, amount_minor, currency, result, "declined")
        except stripe.IdempotencyError as exc:
            raise ValueError(f"ref {ref} was already used for a different payment") from exc

        if intent.status != "requires_capture":
            # Not a hold, e.g. `requires_action`: the card wants 3-D Secure, and there is no
            # customer here to complete it. Make sure nothing is left pending, then report
            # it as not held.
            self._cancel(ref, intent.id)
            result = PaymentResult(False, intent.id, f"not held by Stripe: {intent.status}")
            return self._remember(ref, merchant, amount_minor, currency, result, "declined")
        result = PaymentResult(True, intent.id)
        return self._remember(ref, merchant, amount_minor, currency, result, "held")

    def capture(self, ref: str) -> PaymentResult:
        payment = self._get(ref)
        intent_id = payment.result.reference
        if payment.state == "captured":  # a repeated call
            return PaymentResult(True, intent_id)
        if payment.state != "held":
            raise ValueError(f"ref {ref} is {payment.state}, nothing to capture")

        try:
            intent = self._client.v1.payment_intents.capture(
                intent_id, options={"idempotency_key": f"agentguard:{ref}:capture"}
            )
            status = intent.status
        except stripe.InvalidRequestError:
            # Not capturable any more. Ask where it is; anything unexpected propagates.
            status = self._client.v1.payment_intents.retrieve(intent_id).status
            if status == "canceled":  # the hold lapsed (or was cancelled elsewhere)
                self._set(ref, "released")
                return PaymentResult(False, intent_id, "hold no longer held by Stripe")
        if status != "succeeded":
            raise RuntimeError(f"PaymentIntent {intent_id} is {status} after capture")
        self._set(ref, "captured")
        return PaymentResult(True, intent_id)

    def release(self, ref: str) -> None:
        payment = self._get(ref)
        if payment.state == "captured":
            raise ValueError(f"ref {ref} is already captured, too late to release")
        if payment.state == "held":
            self._cancel(ref, payment.result.reference)
            self._set(ref, "released")

    def _cancel(self, ref: str, intent_id: str) -> None:
        try:
            self._client.v1.payment_intents.cancel(
                intent_id, options={"idempotency_key": f"agentguard:{ref}:cancel"}
            )
        except stripe.InvalidRequestError:
            status = self._client.v1.payment_intents.retrieve(intent_id).status
            if status == "succeeded":
                raise ValueError(f"ref {ref} is already captured, too late to release") from None
            if status != "canceled":
                raise

    def _remember(
        self,
        ref: str,
        merchant: str,
        amount_minor: int,
        currency: str,
        result: PaymentResult,
        state: State,
    ) -> PaymentResult:
        with self._lock:
            self._payments[ref] = _Payment(merchant, amount_minor, currency, result, state)
        return result

    def _get(self, ref: str) -> _Payment:
        with self._lock:
            payment = self._payments.get(ref)
        if payment is None:
            raise ValueError(f"ref {ref} was never authorized (by this process)")
        return payment

    def _set(self, ref: str, state: State) -> None:
        with self._lock:
            self._payments[ref].state = state
