"""Operator authentication: a shared bearer token from `OPERATOR_TOKEN`."""

import secrets
from typing import Annotated

from fastapi import Depends, Header, HTTPException, status

from agentguard.config import Settings, get_settings


def is_operator(
    settings: Annotated[Settings, Depends(get_settings)],
    authorization: Annotated[str | None, Header()] = None,
) -> bool:
    """True for a valid operator token, False when no `Authorization` header was sent.

    A header that is present but wrong is refused outright rather than ignored.
    """
    if authorization is None:
        return False
    expected = settings.operator_token.get_secret_value() if settings.operator_token else ""
    scheme, _, given = authorization.partition(" ")
    if (
        not expected
        or scheme.lower() != "bearer"
        or not secrets.compare_digest(given.encode(), expected.encode())
    ):
        raise HTTPException(status.HTTP_403_FORBIDDEN, "invalid operator token")
    return True


def require_operator(operator: Annotated[bool, Depends(is_operator)]) -> None:
    """Refuse the request unless it carries a valid operator token."""
    if not operator:
        raise HTTPException(
            status.HTTP_401_UNAUTHORIZED,
            "operator token required",
            headers={"WWW-Authenticate": "Bearer"},
        )
