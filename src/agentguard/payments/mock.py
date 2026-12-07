"""An in-memory payment adapter for development and tests. No money moves anywhere."""

import threading
import uuid
from dataclasses import dataclass

from agentguard.payments.base import PaymentResult


@dataclass(frozen=True)
class MockPayment:
    """One payment the mock was asked to make, as the provider would record it."""

    merchant: str
    amount_minor: int
    currency: str
    ref: str
    result: PaymentResult


class MockPaymentAdapter:
    """Succeeds for every merchant except those in `decline_merchants`.

    Each `ref` is paid at most once, like an idempotency key at a real provider.
    """

    def __init__(self, decline_merchants: frozenset[str] = frozenset()) -> None:
        self._decline_merchants = decline_merchants
        self._payments: dict[str, MockPayment] = {}
        # The gateway may call pay() from several threads at once.
        self._lock = threading.Lock()

    @property
    def payments(self) -> list[MockPayment]:
        """Every distinct payment made so far, oldest first."""
        with self._lock:
            return list(self._payments.values())

    def pay(self, *, merchant: str, amount_minor: int, currency: str, ref: str) -> PaymentResult:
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
            else:
                result = PaymentResult(True, reference)
            self._payments[ref] = MockPayment(merchant, amount_minor, currency, ref, result)
            return result
