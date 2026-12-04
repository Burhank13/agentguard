"""principals agents delegations

Revision ID: 0002
Revises: 0001
Create Date: 2026-10-14 23:08:24.212341

"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

# revision identifiers, used by Alembic.
revision: str = "0002"
down_revision: str | Sequence[str] | None = "0001"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    """Upgrade schema."""
    op.create_table(
        "principals",
        sa.Column("id", sa.Uuid(), nullable=False),
        sa.Column("name", sa.String(length=200), nullable=False),
        sa.Column("public_key", sa.String(length=43), nullable=False),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_principals")),
        sa.UniqueConstraint("public_key", name=op.f("uq_principals_public_key")),
    )
    op.create_table(
        "agents",
        sa.Column("id", sa.Uuid(), nullable=False),
        sa.Column("principal_id", sa.Uuid(), nullable=False),
        sa.Column("name", sa.String(length=200), nullable=False),
        sa.Column("public_key", sa.String(length=43), nullable=False),
        sa.Column("status", sa.String(length=10), server_default="active", nullable=False),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.CheckConstraint("status IN ('active', 'frozen')", name=op.f("ck_agents_status")),
        sa.ForeignKeyConstraint(
            ["principal_id"], ["principals.id"], name=op.f("fk_agents_principal_id_principals")
        ),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_agents")),
        sa.UniqueConstraint("id", "principal_id", name="uq_agents_id_principal_id"),
        sa.UniqueConstraint("public_key", name=op.f("uq_agents_public_key")),
    )
    op.create_index(op.f("ix_agents_principal_id"), "agents", ["principal_id"], unique=False)
    op.create_table(
        "delegations",
        sa.Column("id", sa.Uuid(), nullable=False),
        sa.Column("principal_id", sa.Uuid(), nullable=False),
        sa.Column("agent_id", sa.Uuid(), nullable=False),
        sa.Column("payload_json", sa.Text(), nullable=False),
        sa.Column("signature", sa.String(length=86), nullable=False),
        sa.Column("nonce", sa.String(length=100), nullable=False),
        sa.Column("spend_cap_minor", sa.BigInteger(), nullable=False),
        sa.Column("currency", sa.String(length=3), nullable=False),
        sa.Column("period", sa.String(length=5), nullable=False),
        sa.Column("merchant_allowlist", postgresql.JSONB(astext_type=sa.Text()), nullable=False),
        sa.Column("purpose", sa.String(length=50), nullable=False),
        sa.Column("approval_threshold_minor", sa.BigInteger(), nullable=False),
        sa.Column("not_before", sa.DateTime(timezone=True), nullable=False),
        sa.Column("expires_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("revoked_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.CheckConstraint(
            "period IN ('day', 'week', 'month')", name=op.f("ck_delegations_period")
        ),
        sa.CheckConstraint(
            "approval_threshold_minor >= 0 AND approval_threshold_minor <= spend_cap_minor",
            name=op.f("ck_delegations_approval_threshold_within_cap"),
        ),
        sa.CheckConstraint(
            "char_length(currency) = 3", name=op.f("ck_delegations_currency_length")
        ),
        sa.CheckConstraint(
            "expires_at > not_before", name=op.f("ck_delegations_expires_after_start")
        ),
        sa.CheckConstraint("spend_cap_minor > 0", name=op.f("ck_delegations_spend_cap_positive")),
        sa.ForeignKeyConstraint(
            ["agent_id", "principal_id"],
            ["agents.id", "agents.principal_id"],
            name="fk_delegations_agent_id_principal_id_agents",
        ),
        sa.ForeignKeyConstraint(
            ["principal_id"], ["principals.id"], name=op.f("fk_delegations_principal_id_principals")
        ),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_delegations")),
        sa.UniqueConstraint("nonce", name=op.f("uq_delegations_nonce")),
    )
    op.create_index(op.f("ix_delegations_agent_id"), "delegations", ["agent_id"], unique=False)
    op.create_index(
        op.f("ix_delegations_principal_id"), "delegations", ["principal_id"], unique=False
    )


def downgrade() -> None:
    """Downgrade schema."""
    op.drop_index(op.f("ix_delegations_principal_id"), table_name="delegations")
    op.drop_index(op.f("ix_delegations_agent_id"), table_name="delegations")
    op.drop_table("delegations")
    op.drop_index(op.f("ix_agents_principal_id"), table_name="agents")
    op.drop_table("agents")
    op.drop_table("principals")
