"""The spending policy: every reason code, the boundaries, and the order of checks."""

import datetime as dt
from dataclasses import replace

import pytest

from agentguard.core.policy import (
    Decision,
    DelegationLimits,
    PaymentRequest,
    Reason,
    evaluate,
    period_start,
)

LIMITS = DelegationLimits(
    spend_cap_minor=10_000,
    currency="USD",
    merchant_allowlist=frozenset({"trains.example", "hotels.example"}),
    purpose="travel",
    approval_threshold_minor=5_000,
)
REQUEST = PaymentRequest(
    merchant="trains.example", amount_minor=2_000, currency="USD", purpose="travel"
)


# --- each reason code ------------------------------------------------------------------


def test_payment_within_limits_is_allowed() -> None:
    decision = evaluate(LIMITS, 0, REQUEST)
    assert decision == Decision(Reason.OK)
    assert decision.allowed and not decision.denied and not decision.needs_approval


def test_frozen_agent_is_denied() -> None:
    decision = evaluate(LIMITS, 0, REQUEST, agent_frozen=True)
    assert decision.reason is Reason.AGENT_FROZEN
    assert decision.denied


def test_invalid_delegation_is_denied() -> None:
    assert evaluate(None, 0, REQUEST).reason is Reason.DELEGATION_INVALID


def test_other_currency_is_denied() -> None:
    decision = evaluate(LIMITS, 0, replace(REQUEST, currency="EUR"))
    assert decision.reason is Reason.CURRENCY_MISMATCH
    assert "EUR" in decision.detail


@pytest.mark.parametrize(
    "merchant",
    [
        "shady.example",
        "evil.trains.example",  # a subdomain is a different merchant
        "trains.example.evil",
        "Trains.example",  # matching is exact; the request schema lowercases
        "trains.example ",
        "",
    ],
)
def test_merchant_not_on_the_allowlist_is_denied(merchant: str) -> None:
    decision = evaluate(LIMITS, 0, replace(REQUEST, merchant=merchant))
    assert decision.reason is Reason.MERCHANT_NOT_ALLOWED


def test_every_allowlisted_merchant_is_allowed() -> None:
    for merchant in LIMITS.merchant_allowlist:
        assert evaluate(LIMITS, 0, replace(REQUEST, merchant=merchant)).allowed


def test_other_purpose_is_denied() -> None:
    decision = evaluate(LIMITS, 0, replace(REQUEST, purpose="meals"))
    assert decision.reason is Reason.PURPOSE_MISMATCH


def test_over_cap_is_denied() -> None:
    decision = evaluate(LIMITS, 9_000, REQUEST)
    assert decision.reason is Reason.OVER_CAP
    assert decision.detail == "amount 2000 exceeds remaining 1000"


def test_above_threshold_needs_approval() -> None:
    decision = evaluate(LIMITS, 0, replace(REQUEST, amount_minor=5_001))
    assert decision.reason is Reason.NEEDS_APPROVAL
    assert decision.needs_approval and not decision.allowed and not decision.denied


# --- boundaries ------------------------------------------------------------------------


def test_spending_exactly_up_to_the_cap_is_allowed() -> None:
    assert evaluate(LIMITS, 8_000, REQUEST).allowed  # 8,000 + 2,000 == 10,000


def test_one_unit_over_the_cap_is_denied() -> None:
    assert evaluate(LIMITS, 8_001, REQUEST).reason is Reason.OVER_CAP


def test_spend_already_past_the_cap_reports_zero_remaining() -> None:
    # Can happen if the cap is read after a payment landed; never report a negative.
    decision = evaluate(LIMITS, 12_000, replace(REQUEST, amount_minor=1))
    assert decision.detail == "amount 1 exceeds remaining 0"


def test_amount_equal_to_threshold_is_allowed() -> None:
    assert evaluate(LIMITS, 0, replace(REQUEST, amount_minor=5_000)).allowed


def test_zero_threshold_sends_every_payment_for_approval() -> None:
    limits = replace(LIMITS, approval_threshold_minor=0)
    assert evaluate(limits, 0, replace(REQUEST, amount_minor=1)).needs_approval


def test_threshold_equal_to_cap_never_needs_approval() -> None:
    limits = replace(LIMITS, approval_threshold_minor=LIMITS.spend_cap_minor)
    request = replace(REQUEST, amount_minor=LIMITS.spend_cap_minor)
    assert evaluate(limits, 0, request).allowed


# --- order of checks: the most fundamental reason wins ---------------------------------


def test_over_cap_beats_needs_approval() -> None:
    # Too big to ever pay: deny it rather than ask a human to approve the impossible.
    request = replace(REQUEST, amount_minor=20_000)
    assert evaluate(LIMITS, 0, request).reason is Reason.OVER_CAP


def test_frozen_beats_everything() -> None:
    bad = PaymentRequest(merchant="shady.example", amount_minor=99_999, currency="EUR", purpose="x")
    assert evaluate(None, 0, bad, agent_frozen=True).reason is Reason.AGENT_FROZEN


def test_invalid_delegation_beats_request_problems() -> None:
    bad = PaymentRequest(merchant="shady.example", amount_minor=99_999, currency="EUR", purpose="x")
    assert evaluate(None, 0, bad).reason is Reason.DELEGATION_INVALID


@pytest.mark.parametrize(
    ("changes", "expected"),
    [
        ({"currency": "EUR", "merchant": "shady.example"}, Reason.CURRENCY_MISMATCH),
        ({"merchant": "shady.example", "purpose": "meals"}, Reason.MERCHANT_NOT_ALLOWED),
        ({"purpose": "meals", "amount_minor": 20_000}, Reason.PURPOSE_MISMATCH),
    ],
)
def test_earlier_check_wins(changes: dict[str, object], expected: Reason) -> None:
    assert evaluate(LIMITS, 0, replace(REQUEST, **changes)).reason is expected  # type: ignore[arg-type]


# --- inputs that must never reach a decision -------------------------------------------


@pytest.mark.parametrize("amount", [0, -1, -10_000])
def test_request_amount_must_be_positive(amount: int) -> None:
    with pytest.raises(ValueError, match="amount_minor must be positive"):
        replace(REQUEST, amount_minor=amount)


@pytest.mark.parametrize("amount", [True, 1.0, "100", None])
def test_request_amount_must_be_an_int(amount: object) -> None:
    with pytest.raises(TypeError, match="amount_minor must be an int"):
        replace(REQUEST, amount_minor=amount)  # type: ignore[arg-type]


def test_negative_spend_so_far_is_rejected() -> None:
    # A negative spend would quietly raise the cap.
    with pytest.raises(ValueError, match="spend_so_far_minor"):
        evaluate(LIMITS, -1, REQUEST)


def test_float_spend_so_far_is_rejected() -> None:
    with pytest.raises(TypeError, match="spend_so_far_minor"):
        evaluate(LIMITS, 0.0, REQUEST)  # type: ignore[arg-type]


def test_limits_reject_zero_cap_and_negative_threshold() -> None:
    with pytest.raises(ValueError, match="spend_cap_minor"):
        replace(LIMITS, spend_cap_minor=0)
    with pytest.raises(ValueError, match="approval_threshold_minor"):
        replace(LIMITS, approval_threshold_minor=-1)


def test_decisions_are_immutable() -> None:
    decision = evaluate(LIMITS, 0, REQUEST)
    with pytest.raises(AttributeError):
        decision.reason = Reason.OVER_CAP  # type: ignore[misc]


# --- spending periods ------------------------------------------------------------------

UTC = dt.UTC
# Wednesday 2026-12-09, mid-afternoon.
WEDNESDAY = dt.datetime(2026, 12, 9, 15, 30, 45, 123_456, tzinfo=UTC)


@pytest.mark.parametrize(
    ("period", "expected"),
    [
        ("day", dt.datetime(2026, 12, 9, tzinfo=UTC)),
        ("week", dt.datetime(2026, 12, 7, tzinfo=UTC)),  # the Monday before
        ("month", dt.datetime(2026, 12, 1, tzinfo=UTC)),
    ],
)
def test_period_start(period: str, expected: dt.datetime) -> None:
    assert period_start(period, WEDNESDAY) == expected


@pytest.mark.parametrize("period", ["day", "week", "month"])
def test_period_start_at_the_exact_boundary_is_itself(period: str) -> None:
    start = period_start(period, WEDNESDAY)
    assert period_start(period, start) == start
    # One microsecond earlier belongs to the previous period.
    assert period_start(period, start - dt.timedelta(microseconds=1)) < start


def test_week_starting_on_monday_and_month_across_a_year_end() -> None:
    new_year = dt.datetime(2027, 1, 1, 0, 0, tzinfo=UTC)  # a Friday
    assert period_start("week", new_year) == dt.datetime(2026, 12, 28, tzinfo=UTC)
    assert period_start("month", new_year) == new_year


def test_period_start_works_in_utc_whatever_the_input_zone() -> None:
    # 01:00 on the 10th in UTC+5 is still the 9th in UTC.
    plus_five = dt.timezone(dt.timedelta(hours=5))
    moment = dt.datetime(2026, 12, 10, 1, 0, tzinfo=plus_five)
    assert period_start("day", moment) == dt.datetime(2026, 12, 9, tzinfo=UTC)


def test_period_start_needs_an_aware_time() -> None:
    with pytest.raises(ValueError, match="timezone-aware"):
        period_start("day", dt.datetime(2026, 12, 9))


def test_unknown_period_is_refused() -> None:
    with pytest.raises(ValueError, match="unknown period"):
        period_start("year", WEDNESDAY)
