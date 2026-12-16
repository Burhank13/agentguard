"""The payment adapter the gateway and CLI pay through."""

from functools import lru_cache

from agentguard.payments.base import PaymentAdapter
from agentguard.payments.mock import MockPaymentAdapter


@lru_cache
def get_payment_adapter() -> PaymentAdapter:
    """The mock until a real one is configured (Phase 7 selects it by env var).

    One instance per process: the mock keeps its payments in memory, so the gateway and
    the CLI each have their own.
    """
    return MockPaymentAdapter()
