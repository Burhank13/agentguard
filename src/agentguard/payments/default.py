"""The payment adapter the gateway and CLI pay through, chosen by PAYMENT_ADAPTER."""

from functools import lru_cache

from agentguard.config import get_settings
from agentguard.payments.base import PaymentAdapter
from agentguard.payments.mock import MockPaymentAdapter
from agentguard.payments.stripe_test import StripeTestAdapter


@lru_cache
def get_payment_adapter() -> PaymentAdapter:
    """The configured adapter: the mock by default, or Stripe in test mode.

    One instance per process: both keep each payment's state in memory between its hold
    and its capture, so the gateway and the CLI each have their own.
    """
    settings = get_settings()
    if settings.payment_adapter == "stripe_test":
        key = settings.stripe_secret_key
        if key is None:  # Settings refuses this already; never fall back to anything else
            raise ValueError("PAYMENT_ADAPTER=stripe_test needs STRIPE_SECRET_KEY")
        return StripeTestAdapter(key.get_secret_value())  # which again accepts test keys only
    return MockPaymentAdapter()
