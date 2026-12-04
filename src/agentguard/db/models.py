"""SQLAlchemy models. Import this module so every model registers on `Base.metadata`."""

import datetime as dt
import uuid
from typing import Any

from sqlalchemy import (
    BigInteger,
    CheckConstraint,
    DateTime,
    ForeignKey,
    ForeignKeyConstraint,
    String,
    Text,
    UniqueConstraint,
    func,
)
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import Mapped, mapped_column

from agentguard.db.base import Base

__all__ = ["Agent", "Base", "Delegation", "Principal"]

# base64url without padding: a 32-byte key is 43 characters, a 64-byte signature 86.
PUBLIC_KEY_LENGTH = 43
SIGNATURE_LENGTH = 86


def _created_at() -> Mapped[dt.datetime]:
    return mapped_column(DateTime(timezone=True), server_default=func.now())


class Principal(Base):
    """The human or organisation that grants spending power."""

    __tablename__ = "principals"

    id: Mapped[uuid.UUID] = mapped_column(primary_key=True, default=uuid.uuid4)
    name: Mapped[str] = mapped_column(String(200))
    public_key: Mapped[str] = mapped_column(String(PUBLIC_KEY_LENGTH), unique=True)
    created_at: Mapped[dt.datetime] = _created_at()


class Agent(Base):
    """An AI agent acting for a principal. It holds only its own request-signing key."""

    __tablename__ = "agents"
    __table_args__ = (
        CheckConstraint("status IN ('active', 'frozen')", name="status"),
        # Lets delegations reference (agent, principal) together; see Delegation below.
        UniqueConstraint("id", "principal_id", name="uq_agents_id_principal_id"),
    )

    id: Mapped[uuid.UUID] = mapped_column(primary_key=True, default=uuid.uuid4)
    principal_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("principals.id"), index=True)
    name: Mapped[str] = mapped_column(String(200))
    public_key: Mapped[str] = mapped_column(String(PUBLIC_KEY_LENGTH), unique=True)
    status: Mapped[str] = mapped_column(String(10), default="active", server_default="active")
    created_at: Mapped[dt.datetime] = _created_at()


class Delegation(Base):
    """A signed delegation.

    `payload_json` and `signature` are the source of truth: the exact canonical bytes the
    principal signed. The other columns copy values out of the payload so they can be
    queried and constrained; the service keeps them in sync and verification always
    re-reads the payload itself.
    """

    __tablename__ = "delegations"
    __table_args__ = (
        # The agent must belong to the principal who signed the delegation.
        ForeignKeyConstraint(
            ["agent_id", "principal_id"],
            ["agents.id", "agents.principal_id"],
            name="fk_delegations_agent_id_principal_id_agents",
        ),
        CheckConstraint("spend_cap_minor > 0", name="spend_cap_positive"),
        CheckConstraint(
            "approval_threshold_minor >= 0 AND approval_threshold_minor <= spend_cap_minor",
            name="approval_threshold_within_cap",
        ),
        CheckConstraint("char_length(currency) = 3", name="currency_length"),
        CheckConstraint("period IN ('day', 'week', 'month')", name="period"),
        CheckConstraint("expires_at > not_before", name="expires_after_start"),
    )

    id: Mapped[uuid.UUID] = mapped_column(primary_key=True, default=uuid.uuid4)
    principal_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("principals.id"), index=True)
    agent_id: Mapped[uuid.UUID] = mapped_column(index=True)
    # Text, never JSONB: JSONB re-orders keys and would change the signed bytes.
    payload_json: Mapped[str] = mapped_column(Text)
    signature: Mapped[str] = mapped_column(String(SIGNATURE_LENGTH))
    nonce: Mapped[str] = mapped_column(String(100), unique=True)
    spend_cap_minor: Mapped[int] = mapped_column(BigInteger)
    currency: Mapped[str] = mapped_column(String(3))
    period: Mapped[str] = mapped_column(String(5))
    merchant_allowlist: Mapped[list[Any]] = mapped_column(JSONB)
    purpose: Mapped[str] = mapped_column(String(50))
    approval_threshold_minor: Mapped[int] = mapped_column(BigInteger)
    not_before: Mapped[dt.datetime] = mapped_column(DateTime(timezone=True))
    expires_at: Mapped[dt.datetime] = mapped_column(DateTime(timezone=True))
    revoked_at: Mapped[dt.datetime | None] = mapped_column(DateTime(timezone=True))
    created_at: Mapped[dt.datetime] = _created_at()
