"""Shared by the approval tests: the payment test world from `tests.test_api_pay`
(principal, agent, 100.00 USD a week, approval above 50.00) and its fixtures.

A module may override `client`, e.g. to add an operator token.
"""

from tests.test_api_pay import adapter, client, clock, world  # noqa: F401
