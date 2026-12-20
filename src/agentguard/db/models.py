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
    Index,
    String,
    Text,
    UniqueConstraint,
    func,
    text,
)
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import Mapped, mapped_column

from agentguard.core.hashchain import AuditEntry
from agentguard.db.base import Base

__all__ = [
    "ActionRequest",
    "Agent",
    "Alert",
    "Approval",
    "AuditAnchor",
    "AuditLogEntry",
    "Base",
    "Delegation",
    "Nonce",
    "Principal",
]

# base64url without padding: a 32-byte key is 43 characters, a 64-byte signature 86,
# and the longest request nonce we accept (64 bytes) is also 86.
PUBLIC_KEY_LENGTH = 43
SIGNATURE_LENGTH = 86
REQUEST_NONCE_LENGTH = 86

# The life of a payment request. The first three are where a request starts; the database
# only allows the moves listed in migrations 0004 and 0010 and never changes a final status.
ACTION_STATUSES = (
    "allowed",
    "denied",
    "pending_approval",
    "approved",
    "rejected",
    "executed",
    "failed",
    "cancelled",  # held, then released by the gateway's last check: no money taken
)
# Statuses the payment provider has answered for, so they carry its reference.
PAID_STATUSES = ("executed", "failed", "cancelled")


def _sql_list(values: tuple[str, ...]) -> str:
    return ", ".join(f"'{v}'" for v in values)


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
        CheckConstraint(
            "(status = 'frozen') = (frozen_at IS NOT NULL)", name="frozen_at_when_frozen"
        ),
        # Not required while frozen: freezes from before migration 0011 have none.
        CheckConstraint(
            "freeze_id IS NULL OR status = 'frozen'", name="freeze_id_only_when_frozen"
        ),
        # Lets delegations reference (agent, principal) together; see Delegation below.
        UniqueConstraint("id", "principal_id", name="uq_agents_id_principal_id"),
    )

    id: Mapped[uuid.UUID] = mapped_column(primary_key=True, default=uuid.uuid4)
    principal_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("principals.id"), index=True)
    name: Mapped[str] = mapped_column(String(200))
    public_key: Mapped[str] = mapped_column(String(PUBLIC_KEY_LENGTH), unique=True)
    status: Mapped[str] = mapped_column(String(10), default="active", server_default="active")
    # When the current freeze began; set exactly while frozen. See monitor.breaker.
    frozen_at: Mapped[dt.datetime | None] = mapped_column(DateTime(timezone=True))
    # Names the current freeze; the alerts that caused it carry the same id.
    freeze_id: Mapped[uuid.UUID | None]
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
        # Lets action requests reference (delegation, agent) together; see ActionRequest.
        UniqueConstraint("id", "agent_id", name="uq_delegations_id_agent_id"),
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


class Nonce(Base):
    """A request nonce the gateway has accepted. The primary key makes each one single-use."""

    __tablename__ = "nonces"

    agent_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("agents.id"), primary_key=True)
    nonce: Mapped[str] = mapped_column(String(REQUEST_NONCE_LENGTH), primary_key=True)
    seen_at: Mapped[dt.datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), index=True
    )


class ActionRequest(Base):
    """One payment an agent asked for, and what the gateway decided."""

    __tablename__ = "action_requests"
    __table_args__ = (
        # The delegation must be one granted to this same agent.
        ForeignKeyConstraint(
            ["delegation_id", "agent_id"],
            ["delegations.id", "delegations.agent_id"],
            name="fk_action_requests_delegation_id_agent_id_delegations",
        ),
        CheckConstraint("amount_minor > 0", name="amount_positive"),
        CheckConstraint("char_length(currency) = 3", name="currency_length"),
        CheckConstraint(f"status IN ({_sql_list(ACTION_STATUSES)})", name="status"),
        CheckConstraint(
            f"payment_ref IS NULL OR status IN ({_sql_list(PAID_STATUSES)})",
            name="payment_ref_after_payment",
        ),
        # Spend so far: sum one delegation's payments since the start of its period.
        Index("ix_action_requests_delegation_id_created_at", "delegation_id", "created_at"),
        # The monitor: one agent's recent requests.
        Index("ix_action_requests_agent_id_created_at", "agent_id", "created_at"),
        # The approval queue: pending requests, oldest first.
        Index(
            "ix_action_requests_pending",
            "created_at",
            postgresql_where=text("status = 'pending_approval'"),
        ),
    )

    id: Mapped[uuid.UUID] = mapped_column(primary_key=True, default=uuid.uuid4)
    agent_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("agents.id"))
    # Null when the request named no delegation the agent holds; it is still recorded.
    delegation_id: Mapped[uuid.UUID | None] = mapped_column()
    merchant: Mapped[str] = mapped_column(String(253))  # the longest DNS name
    amount_minor: Mapped[int] = mapped_column(BigInteger)
    currency: Mapped[str] = mapped_column(String(3))
    purpose: Mapped[str] = mapped_column(String(50))
    status: Mapped[str] = mapped_column(String(20))
    decision_reason: Mapped[str] = mapped_column(String(30))
    # The payment provider's id for the attempt; set once, when the payment finishes
    # (executed, failed, or cancelled: the hold that was released).
    payment_ref: Mapped[str | None] = mapped_column(String(255))
    created_at: Mapped[dt.datetime] = _created_at()


APPROVAL_DECISIONS = ("approved", "rejected")
ALERT_SEVERITIES = ("low", "medium", "high")


class Approval(Base):
    """The decision on a request that needed approval. At most one per request.

    Migration 0007 keeps this and the request's status in step: a decision can only be
    recorded while the request is pending, and the request can only become approved or
    rejected once the matching decision is recorded.
    """

    __tablename__ = "approvals"
    __table_args__ = (
        CheckConstraint(f"decision IN ({_sql_list(APPROVAL_DECISIONS)})", name="decision"),
        # A reason code says why the gateway rejected on its own (e.g. EXPIRED, OVER_CAP).
        CheckConstraint("decision = 'rejected' OR reason IS NULL", name="reason_only_on_rejection"),
    )

    id: Mapped[uuid.UUID] = mapped_column(primary_key=True, default=uuid.uuid4)
    action_request_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("action_requests.id"), unique=True
    )
    decision: Mapped[str] = mapped_column(String(10))
    decided_by: Mapped[str] = mapped_column(String(200))  # an audit actor, e.g. principal:<id>
    reason: Mapped[str | None] = mapped_column(String(30))
    # The gateway's clock, like action_requests.created_at; no database default.
    decided_at: Mapped[dt.datetime] = mapped_column(DateTime(timezone=True))


class Alert(Base):
    """Something the monitor flagged about an agent."""

    __tablename__ = "alerts"
    __table_args__ = (
        CheckConstraint("rule ~ '^[a-z][a-z_]{0,29}$'", name="rule"),
        CheckConstraint(f"severity IN ({_sql_list(ALERT_SEVERITIES)})", name="severity"),
        Index("ix_alerts_agent_id_created_at", "agent_id", "created_at"),
        Index("ix_alerts_freeze_id", "freeze_id"),
    )

    id: Mapped[uuid.UUID] = mapped_column(primary_key=True, default=uuid.uuid4)
    agent_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("agents.id"))
    rule: Mapped[str] = mapped_column(String(30))
    severity: Mapped[str] = mapped_column(String(6))
    # Never signed or hashed from here (the audit event carries its own canonical copy),
    # so JSONB is fine.
    details: Mapped[dict[str, Any]] = mapped_column(JSONB)
    # The freeze this alert caused (set on the high alerts of the pass that froze the
    # agent), else None.
    freeze_id: Mapped[uuid.UUID | None]
    created_at: Mapped[dt.datetime] = _created_at()


_HEX64 = "'^[0-9a-f]{64}$'"


class AuditLogEntry(Base):
    """One link of the hash-chained audit log. Rows are only ever added (migration 0006)."""

    __tablename__ = "audit_log"
    __table_args__ = (
        CheckConstraint("seq > 0", name="seq_positive"),
        CheckConstraint("event_type ~ '^[a-z][a-z0-9_.]{0,63}$'", name="event_type"),
        CheckConstraint("actor ~ '^[!-{}~]{1,200}$'", name="actor"),
        CheckConstraint(f"payload_hash ~ {_HEX64}", name="payload_hash"),
        CheckConstraint(f"prev_hash ~ {_HEX64}", name="prev_hash"),
        CheckConstraint(f"entry_hash ~ {_HEX64}", name="entry_hash"),
    )

    # Assigned by the audit writer, never by a sequence (see migration 0006).
    seq: Mapped[int] = mapped_column(BigInteger, primary_key=True, autoincrement=False)
    # Set by the writer, not the database: it is part of the hash, so it must be known first.
    created_at: Mapped[dt.datetime] = mapped_column(DateTime(timezone=True))
    event_type: Mapped[str] = mapped_column(String(64))
    actor: Mapped[str] = mapped_column(String(200))
    payload_json: Mapped[str] = mapped_column(Text)  # canonical JSON text, never JSONB
    payload_hash: Mapped[str] = mapped_column(String(64))
    prev_hash: Mapped[str] = mapped_column(String(64))
    entry_hash: Mapped[str] = mapped_column(String(64))

    @classmethod
    def from_entry(cls, entry: AuditEntry) -> "AuditLogEntry":
        return cls(
            seq=entry.seq,
            created_at=entry.created_at,
            event_type=entry.event_type,
            actor=entry.actor,
            payload_json=entry.payload_json,
            payload_hash=entry.payload_hash,
            prev_hash=entry.prev_hash,
            entry_hash=entry.entry_hash,
        )

    def to_entry(self) -> AuditEntry:
        return AuditEntry(
            seq=self.seq,
            created_at=self.created_at,
            event_type=self.event_type,
            actor=self.actor,
            payload_json=self.payload_json,
            payload_hash=self.payload_hash,
            prev_hash=self.prev_hash,
            entry_hash=self.entry_hash,
        )


class AuditAnchor(Base):
    """A Merkle root over audit entries from_seq..to_seq, published to a witness.

    Append-only, and each range starts right after the previous one (migration 0009).
    Our own note of what was anchored; the proof is what the witness holds.
    """

    __tablename__ = "anchors"
    __table_args__ = (
        CheckConstraint("from_seq > 0", name="from_seq_positive"),
        CheckConstraint("to_seq >= from_seq", name="range"),
        CheckConstraint(f"merkle_root ~ {_HEX64}", name="merkle_root"),
        CheckConstraint("anchor_type ~ '^[a-z][a-z0-9_]{0,29}$'", name="anchor_type"),
        CheckConstraint("length(anchor_ref) BETWEEN 1 AND 100000", name="anchor_ref"),
    )

    id: Mapped[uuid.UUID] = mapped_column(primary_key=True, default=uuid.uuid4)
    from_seq: Mapped[int] = mapped_column(BigInteger, ForeignKey("audit_log.seq"), unique=True)
    to_seq: Mapped[int] = mapped_column(BigInteger, ForeignKey("audit_log.seq"), unique=True)
    merkle_root: Mapped[str] = mapped_column(String(64))
    anchor_type: Mapped[str] = mapped_column(String(30))
    anchor_ref: Mapped[str] = mapped_column(Text)  # the witness's reference; may be long
    created_at: Mapped[dt.datetime] = _created_at()
