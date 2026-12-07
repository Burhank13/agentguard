"""The mock payment adapter: results, idempotency, bad input and parallel calls."""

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


def test_mock_is_a_payment_adapter() -> None:
    adapter: PaymentAdapter = MockPaymentAdapter()  # mypy checks the shape here
    assert isinstance(adapter, PaymentAdapter)  # and the runtime check agrees


def test_payment_succeeds_with_a_reference() -> None:
    adapter = MockPaymentAdapter()
    result = adapter.pay(**PAYMENT)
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


def test_each_payment_gets_its_own_reference() -> None:
    adapter = MockPaymentAdapter()
    first = adapter.pay(**PAYMENT)
    second = adapter.pay(**{**PAYMENT, "ref": "req-2"})
    assert first.reference != second.reference
    assert len(adapter.payments) == 2


def test_declined_merchant_returns_a_decline_not_an_error() -> None:
    adapter = MockPaymentAdapter(decline_merchants=frozenset({"trains.example"}))
    result = adapter.pay(**PAYMENT)
    assert not result.succeeded
    assert result.reference.startswith("mock_")
    assert result.detail == "declined by mock"


def test_result_is_immutable() -> None:
    result = MockPaymentAdapter().pay(**PAYMENT)
    with pytest.raises(AttributeError):
        result.succeeded = False  # type: ignore[misc]


# --- idempotency -----------------------------------------------------------------------


def test_same_ref_pays_once_and_returns_the_first_result() -> None:
    adapter = MockPaymentAdapter()
    first = adapter.pay(**PAYMENT)
    retry = adapter.pay(**PAYMENT)
    assert retry == first
    assert len(adapter.payments) == 1


def test_retried_decline_stays_a_decline() -> None:
    adapter = MockPaymentAdapter(decline_merchants=frozenset({"trains.example"}))
    assert adapter.pay(**PAYMENT) == adapter.pay(**PAYMENT)
    assert len(adapter.payments) == 1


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
    adapter.pay(**PAYMENT)
    with pytest.raises(ValueError, match="already used"):
        adapter.pay(**{**PAYMENT, **change})
    assert len(adapter.payments) == 1


def test_parallel_calls_with_one_ref_pay_once() -> None:
    adapter = MockPaymentAdapter()
    with ThreadPoolExecutor(max_workers=8) as pool:
        results = list(pool.map(lambda _: adapter.pay(**PAYMENT), range(50)))
    assert len(set(results)) == 1
    assert len(adapter.payments) == 1


# --- bad input -------------------------------------------------------------------------


@pytest.mark.parametrize("amount", [0, -500, True, 20.0, "2000"])
def test_bad_amount_is_refused(amount: Any) -> None:
    adapter = MockPaymentAdapter()
    with pytest.raises(ValueError, match="amount_minor"):
        adapter.pay(**{**PAYMENT, "amount_minor": amount})
    assert adapter.payments == []


def test_empty_ref_is_refused() -> None:
    adapter = MockPaymentAdapter()
    with pytest.raises(ValueError, match="ref"):
        adapter.pay(**{**PAYMENT, "ref": ""})


def test_payments_list_is_a_copy() -> None:
    adapter = MockPaymentAdapter()
    adapter.pay(**PAYMENT)
    adapter.payments.clear()
    assert len(adapter.payments) == 1
