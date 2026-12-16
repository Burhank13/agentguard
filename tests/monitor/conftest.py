"""Shared by the freeze tests: the payment test world from `tests.test_api_pay` and its
fixtures. The rule tests in this folder are pure and use none of them.

A module may override `client`, e.g. to add an operator token.
"""

from tests.test_api_pay import adapter, client, clock, world  # noqa: F401
