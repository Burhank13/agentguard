"""The mock payment adapter: hold, capture, release, idempotency, bad input, parallel calls."""

from concurrent.futures import ThreadPoolExecutor
from typing import Any

import pytest

from agentguard.payments.base import PaymentAdapter
from agentguard.payments.mock import MockPaymentAdapter

PAYMENT: dict[str, Any] = {
    "merchant": "trains.example",
    "amount_minor": 2_000,
    "currency": "USD",
    "ref": "req-1",
}


def declining() -> MockPaymentAdapter:
    return MockPaymentAdapter(decline_merchants=frozenset({"trains.example"}))


def test_mock_is_a_payment_adapter() -> None:
    adapter: PaymentAdapter = MockPaymentAdapter()  # mypy checks the shape here
    assert isinstance(adapter, PaymentAdapter)  # and the runtime check agrees


# --- authorize ---------------------------------------------------------------------------


def test_authorize_holds_with_a_reference() -> None:
    adapter = MockPaymentAdapter()
    result = adapter.authorize(**PAYMENT)
    assert result.succeeded
    assert result.reference.startswith("mock_")
    assert result.detail == ""
    [payment] = adapter.payments
    assert (payment.merchant, payment.amount_minor, payment.currency, payment.ref) == (
        "trains.example",
        2_000,
        "USD",
        "req-1",
    )
    assert payment.result == result
    assert payment.state == "held"


def test_each_payment_gets_its_own_reference() -> None:
    adapter = MockPaymentAdapter()
    first = adapter.authorize(**PAYMENT)
    second = adapter.authorize(**{**PAYMENT, "ref": "req-2"})
    assert first.reference != second.reference
    assert len(adapter.payments) == 2


def test_declined_merchant_returns_a_decline_not_an_error() -> None:
    adapter = declining()
    result = adapter.authorize(**PAYMENT)
    assert not result.succeeded
    assert result.reference.startswith("mock_")
    assert result.detail == "declined by mock"
    assert adapter.payments[0].state == "declined"


def test_result_is_immutable() -> None:
    result = MockPaymentAdapter().authorize(**PAYMENT)
    with pytest.raises(AttributeError):
        result.succeeded = False  # type: ignore[misc]


# --- capture and release -----------------------------------------------------------------


def test_capture_takes_the_held_payment() -> None:
    adapter = MockPaymentAdapter()
    held = adapter.authorize(**PAYMENT)
    captured = adapter.capture("req-1")
    assert captured.succeeded
    assert captured.reference == held.reference  # one payment, one reference
    assert adapter.payments[0].state == "captured"


def test_release_drops_the_hold() -> None:
    adapter = MockPaymentAdapter()
    adapter.authorize(**PAYMENT)
    adapter.release("req-1")
    assert adapter.payments[0].state == "released"


def test_released_payment_cannot_be_captured() -> None:
    adapter = MockPaymentAdapter()
    adapter.authorize(**PAYMENT)
    adapter.release("req-1")
    with pytest.raises(ValueError, match="released, nothing to capture"):
        adapter.capture("req-1")
    assert adapter.payments[0].state == "released"


def test_captured_payment_cannot_be_released() -> None:
    adapter = MockPaymentAdapter()
    adapter.authorize(**PAYMENT)
    adapter.capture("req-1")
    with pytest.raises(ValueError, match="too late to release"):
        adapter.release("req-1")
    assert adapter.payments[0].state == "captured"


def test_declined_payment_cannot_be_captured() -> None:
    adapter = declining()
    adapter.authorize(**PAYMENT)
    with pytest.raises(ValueError, match="declined, nothing to capture"):
        adapter.capture("req-1")


def test_releasing_a_declined_payment_does_nothing() -> None:
    adapter = declining()
    adapter.authorize(**PAYMENT)
    adapter.release("req-1")
    assert adapter.payments[0].state == "declined"


@pytest.mark.parametrize("call", ["capture", "release"])
def test_unknown_ref_is_refused(call: str) -> None:
    adapter = MockPaymentAdapter()
    with pytest.raises(ValueError, match="never authorized"):
        getattr(adapter, call)("req-1")
    assert adapter.payments == []


# --- idempotency -----------------------------------------------------------------------


def test_same_ref_authorizes_once_and_returns_the_first_result() -> None:
    adapter = MockPaymentAdapter()
    first = adapter.authorize(**PAYMENT)
    retry = adapter.authorize(**PAYMENT)
    assert retry == first
    assert len(adapter.payments) == 1


def test_retried_decline_stays_a_decline() -> None:
    adapter = declining()
    assert adapter.authorize(**PAYMENT) == adapter.authorize(**PAYMENT)
    assert len(adapter.payments) == 1


def test_authorize_after_capture_does_not_hold_again() -> None:
    adapter = MockPaymentAdapter()
    first = adapter.authorize(**PAYMENT)
    adapter.capture("req-1")
    assert adapter.authorize(**PAYMENT) == first
    assert adapter.payments[0].state == "captured"


def test_repeated_capture_returns_the_same_answer() -> None:
    adapter = MockPaymentAdapter()
    adapter.authorize(**PAYMENT)
    assert adapter.capture("req-1") == adapter.capture("req-1")
    assert adapter.payments[0].state == "captured"


def test_repeated_release_is_harmless() -> None:
    adapter = MockPaymentAdapter()
    adapter.authorize(**PAYMENT)
    adapter.release("req-1")
    adapter.release("req-1")
    assert adapter.payments[0].state == "released"


@pytest.mark.parametrize(
    "change",
    [
        {"merchant": "shady.example"},
        {"amount_minor": 2_001},
        {"currency": "EUR"},
    ],
)
def test_same_ref_with_different_details_is_refused(change: dict[str, Any]) -> None:
    adapter = MockPaymentAdapter()
    adapter.authorize(**PAYMENT)
    with pytest.raises(ValueError, match="already used"):
        adapter.authorize(**{**PAYMENT, **change})
    assert len(adapter.payments) == 1


def test_parallel_calls_with_one_ref_hold_once() -> None:
    adapter = MockPaymentAdapter()
    with ThreadPoolExecutor(max_workers=8) as pool:
        results = list(pool.map(lambda _: adapter.authorize(**PAYMENT), range(50)))
    assert len(set(results)) == 1
    assert len(adapter.payments) == 1


def test_parallel_capture_and_release_end_in_one_state() -> None:
    """A capture racing a release: exactly one wins, and the loser is told so."""
    adapter = MockPaymentAdapter()
    adapter.authorize(**PAYMENT)

    def attempt(call: str) -> str:
        try:
            getattr(adapter, call)("req-1")
        except ValueError:
            return "refused"
        return call

    with ThreadPoolExecutor(max_workers=2) as pool:
        outcomes = sorted(pool.map(attempt, ["capture", "release"]))
    state = adapter.payments[0].state
    assert (state, outcomes) in [
        ("captured", ["capture", "refused"]),
        ("released", ["refused", "release"]),
    ]


# --- bad input -------------------------------------------------------------------------


@pytest.mark.parametrize("amount", [0, -500, True, 20.0, "2000"])
def test_bad_amount_is_refused(amount: Any) -> None:
    adapter = MockPaymentAdapter()
    with pytest.raises(ValueError, match="amount_minor"):
        adapter.authorize(**{**PAYMENT, "amount_minor": amount})
    assert adapter.payments == []


def test_empty_ref_is_refused() -> None:
    adapter = MockPaymentAdapter()
    with pytest.raises(ValueError, match="ref"):
        adapter.authorize(**{**PAYMENT, "ref": ""})


def test_payments_list_is_a_copy() -> None:
    adapter = MockPaymentAdapter()
    adapter.authorize(**PAYMENT)
    adapter.payments.clear()
    assert len(adapter.payments) == 1
