"""A mock adapter that runs test code at the two moments that matter for hold-then-capture."""

from collections.abc import Callable

from agentguard.payments.base import PaymentResult
from agentguard.payments.mock import MockPaymentAdapter


class HookedAdapter(MockPaymentAdapter):
    """`after_hold` runs once the money is held; `before_capture` just before it is taken.

    Lets a test freeze the agent or revoke the delegation in the gap between the two.
    """

    def __init__(
        self,
        *,
        after_hold: Callable[[], None] | None = None,
        before_capture: Callable[[], None] | None = None,
        release_fails: bool = False,
    ) -> None:
        super().__init__()
        self._after_hold = after_hold
        self._before_capture = before_capture
        self._release_fails = release_fails

    def authorize(
        self, *, merchant: str, amount_minor: int, currency: str, ref: str
    ) -> PaymentResult:
        result = super().authorize(
            merchant=merchant, amount_minor=amount_minor, currency=currency, ref=ref
        )
        if self._after_hold is not None:
            self._after_hold()
        return result

    def capture(self, ref: str) -> PaymentResult:
        if self._before_capture is not None:
            self._before_capture()
        return super().capture(ref)

    def release(self, ref: str) -> None:
        if self._release_fails:
            raise ConnectionError("provider timed out")
        super().release(ref)
