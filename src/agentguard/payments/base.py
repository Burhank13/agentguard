"""The interface every payment adapter implements.

The gateway decides whether a payment may happen; an adapter only carries it out. Adapters
live on the gateway side and hold the provider keys, so the agent never sees them.
"""

from dataclasses import dataclass
from typing import Protocol, runtime_checkable


@dataclass(frozen=True)
class PaymentResult:
    """What the provider said about one payment.

    `reference` is the provider's id for the attempt, kept for reconciliation. A decline is
    a normal result with `succeeded=False`, not an exception.
    """

    succeeded: bool
    reference: str
    detail: str = ""


@runtime_checkable
class PaymentAdapter(Protocol):
    """Carries out a payment the gateway has already allowed."""

    def pay(self, *, merchant: str, amount_minor: int, currency: str, ref: str) -> PaymentResult:
        """Pay `amount_minor` of `currency` to `merchant`.

        `ref` is the gateway's id for the request and doubles as an idempotency key: calling
        again with the same `ref` and the same details must not pay twice, and returns the
        first result. Reusing a `ref` with different details raises ValueError.

        Returns a result for a success or a decline. Raises only when the outcome is unknown
        (for example, the provider could not be reached), so the caller can retry with the
        same `ref`.
        """
        ...
