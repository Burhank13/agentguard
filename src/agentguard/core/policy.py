"""The spending policy: a pure function that decides whether one payment may go ahead.

No I/O and no clock. The caller verifies the delegation, works out how much has been spent
this period and whether the agent is frozen, then passes plain values in. Given the same
inputs, `evaluate()` always returns the same decision.
"""

import datetime as dt
from dataclasses import dataclass
from enum import StrEnum


class Reason(StrEnum):
    """Why a payment was allowed, denied or sent for approval."""

    OK = "OK"
    NEEDS_APPROVAL = "NEEDS_APPROVAL"
    AGENT_FROZEN = "AGENT_FROZEN"
    DELEGATION_INVALID = "DELEGATION_INVALID"
    CURRENCY_MISMATCH = "CURRENCY_MISMATCH"
    MERCHANT_NOT_ALLOWED = "MERCHANT_NOT_ALLOWED"
    PURPOSE_MISMATCH = "PURPOSE_MISMATCH"
    OVER_CAP = "OVER_CAP"


def _check_minor_units(name: str, value: int, *, positive: bool) -> None:
    # bool is a subclass of int; True must not count as one cent.
    if type(value) is not int:
        raise TypeError(f"{name} must be an int, got {type(value).__name__}")
    if value < 0 or (positive and value == 0):
        raise ValueError(f"{name} must be {'positive' if positive else 'non-negative'}")


@dataclass(frozen=True)
class DelegationLimits:
    """The parts of a verified delegation that the policy needs."""

    spend_cap_minor: int
    currency: str
    merchant_allowlist: frozenset[str]
    purpose: str
    approval_threshold_minor: int

    def __post_init__(self) -> None:
        _check_minor_units("spend_cap_minor", self.spend_cap_minor, positive=True)
        _check_minor_units(
            "approval_threshold_minor", self.approval_threshold_minor, positive=False
        )


@dataclass(frozen=True)
class PaymentRequest:
    """What the agent is asking to pay."""

    merchant: str
    amount_minor: int
    currency: str
    purpose: str

    def __post_init__(self) -> None:
        _check_minor_units("amount_minor", self.amount_minor, positive=True)


@dataclass(frozen=True)
class Decision:
    reason: Reason
    detail: str = ""

    @property
    def allowed(self) -> bool:
        return self.reason is Reason.OK

    @property
    def needs_approval(self) -> bool:
        return self.reason is Reason.NEEDS_APPROVAL

    @property
    def denied(self) -> bool:
        return not (self.allowed or self.needs_approval)


def period_start(period: str, now: dt.datetime) -> dt.datetime:
    """When the spending period containing `now` began.

    Periods are calendar periods in UTC: a day starts at midnight, a week on Monday, a
    month on the 1st. Spending before this moment does not count toward the cap.
    """
    if now.tzinfo is None:
        raise ValueError("now must be timezone-aware")
    midnight = now.astimezone(dt.UTC).replace(hour=0, minute=0, second=0, microsecond=0)
    if period == "day":
        return midnight
    if period == "week":
        return midnight - dt.timedelta(days=midnight.weekday())
    if period == "month":
        return midnight.replace(day=1)
    raise ValueError(f"unknown period {period!r}")


def evaluate(
    delegation: DelegationLimits | None,
    spend_so_far_minor: int,
    request: PaymentRequest,
    *,
    agent_frozen: bool = False,
) -> Decision:
    """Decide one payment.

    `delegation` is None when the delegation failed verification. `spend_so_far_minor` is
    what this delegation has already spent in the current period, in its currency.
    The first failing check wins, so the reason is always the most fundamental one.
    """
    _check_minor_units("spend_so_far_minor", spend_so_far_minor, positive=False)

    if agent_frozen:
        return Decision(Reason.AGENT_FROZEN)
    if delegation is None:
        return Decision(Reason.DELEGATION_INVALID)
    if request.currency != delegation.currency:
        return Decision(
            Reason.CURRENCY_MISMATCH,
            f"request is in {request.currency}, delegation is in {delegation.currency}",
        )
    if request.merchant not in delegation.merchant_allowlist:
        return Decision(Reason.MERCHANT_NOT_ALLOWED, request.merchant)
    if request.purpose != delegation.purpose:
        return Decision(
            Reason.PURPOSE_MISMATCH,
            f"request is for {request.purpose}, delegation is for {delegation.purpose}",
        )

    remaining = delegation.spend_cap_minor - spend_so_far_minor
    if request.amount_minor > remaining:
        return Decision(
            Reason.OVER_CAP,
            f"amount {request.amount_minor} exceeds remaining {max(remaining, 0)}",
        )
    if request.amount_minor > delegation.approval_threshold_minor:
        return Decision(
            Reason.NEEDS_APPROVAL,
            f"amount {request.amount_minor} is above {delegation.approval_threshold_minor}",
        )
    return Decision(Reason.OK)
