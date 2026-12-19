"""An in-memory payment adapter for development and tests. No money moves anywhere."""

import dataclasses
import threading
import uuid
from dataclasses import dataclass
from typing import Literal

from agentguard.payments.base import PaymentResult

# Where one payment is: declined at authorize, held, then captured or released.
State = Literal["declined", "held", "captured", "released"]


@dataclass(frozen=True)
class MockPayment:
    """One payment the mock was asked to authorize, as the provider would record it.

    `result` is the answer to `authorize`; `state` is where the payment is now.
    """

    merchant: str
    amount_minor: int
    currency: str
    ref: str
    result: PaymentResult
    state: State


class MockPaymentAdapter:
    """Authorizes for every merchant except those in `decline_merchants`.

    Each `ref` is one payment, like an idempotency key at a real provider.
    """

    def __init__(self, decline_merchants: frozenset[str] = frozenset()) -> None:
        self._decline_merchants = decline_merchants
        self._payments: dict[str, MockPayment] = {}
        # The gateway may call the adapter from several threads at once.
        self._lock = threading.Lock()

    @property
    def payments(self) -> list[MockPayment]:
        """Every distinct payment authorized (or declined) so far, oldest first."""
        with self._lock:
            return list(self._payments.values())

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
                if (earlier.merchant, earlier.amount_minor, earlier.currency) != (
                    merchant,
                    amount_minor,
                    currency,
                ):
                    raise ValueError(f"ref {ref} was already used for a different payment")
                return earlier.result

            reference = f"mock_{uuid.uuid4().hex}"
            if merchant in self._decline_merchants:
                result = PaymentResult(False, reference, "declined by mock")
                state: State = "declined"
            else:
                result = PaymentResult(True, reference)
                state = "held"
            self._payments[ref] = MockPayment(merchant, amount_minor, currency, ref, result, state)
            return result

    def capture(self, ref: str) -> PaymentResult:
        with self._lock:
            payment = self._get(ref)
            if payment.state not in ("held", "captured"):  # "captured": a repeated call
                raise ValueError(f"ref {ref} is {payment.state}, nothing to capture")
            self._payments[ref] = dataclasses.replace(payment, state="captured")
            return PaymentResult(True, payment.result.reference)

    def release(self, ref: str) -> None:
        with self._lock:
            payment = self._get(ref)
            if payment.state == "captured":
                raise ValueError(f"ref {ref} is already captured, too late to release")
            if payment.state == "held":
                self._payments[ref] = dataclasses.replace(payment, state="released")

    def _get(self, ref: str) -> MockPayment:
        """The payment for `ref`; call with the lock held."""
        payment = self._payments.get(ref)
        if payment is None:
            raise ValueError(f"ref {ref} was never authorized")
        return payment
