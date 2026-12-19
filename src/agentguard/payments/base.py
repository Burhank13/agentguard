"""The interface every payment adapter implements.

The gateway decides whether a payment may happen; an adapter only carries it out. Adapters
live on the gateway side and hold the provider keys, so the agent never sees them.

A payment happens in two moves, like a hotel card hold: `authorize` reserves the money on
the card, then `capture` takes it, or `release` drops the hold so nothing is taken. The
gateway uses the gap between them for a last check (is the agent frozen now?).
"""

from dataclasses import dataclass
from typing import Protocol, runtime_checkable


@dataclass(frozen=True)
class PaymentResult:
    """What the provider said about one step of a payment.

    `reference` is the provider's id for the payment, the same for every step, kept for
    reconciliation. A decline is a normal result with `succeeded=False`, not an exception.
    """

    succeeded: bool
    reference: str
    detail: str = ""


@runtime_checkable
class PaymentAdapter(Protocol):
    """Carries out a payment the gateway has already allowed.

    `ref` is the gateway's id for the request. It names the payment in every call and
    doubles as an idempotency key: repeating a call with the same `ref` never moves money
    twice and returns the first answer. So after an unknown outcome the caller can safely
    ask again with the same `ref`.

    Every method raises only when the outcome is unknown (for example, the provider could
    not be reached), or ValueError when the call makes no sense (see each method).
    """

    def authorize(
        self, *, merchant: str, amount_minor: int, currency: str, ref: str
    ) -> PaymentResult:
        """Hold `amount_minor` of `currency` for `merchant`. Nothing is taken yet.

        `succeeded=False` means declined: nothing is held. Reusing a `ref` with different
        details raises ValueError.
        """
        ...

    def capture(self, ref: str) -> PaymentResult:
        """Take the money held for `ref`.

        `succeeded=False` means the provider refused (for example, the hold had expired):
        nothing is taken and nothing stays held. Raises ValueError if nothing is held for
        `ref` (never authorized, declined, or released).
        """
        ...

    def release(self, ref: str) -> None:
        """Drop the hold for `ref`, so nothing is taken.

        Does nothing for a declined payment (nothing was held). Raises ValueError if `ref`
        was never authorized or has already been captured.
        """
        ...
