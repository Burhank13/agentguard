"""nonces and action requests

Revision ID: 0004
Revises: 0003
Create Date: 2026-12-07 10:00:00.000000

`nonces` makes each signed request single-use: its primary key is (agent_id, nonce), so
a replayed request fails to insert. `action_requests` records every payment an agent
asked for and what the gateway decided. A trigger allows only the status moves listed
below, and a final status never changes, for every role including the owner.
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

# revision identifiers, used by Alembic.
revision: str = "0004"
down_revision: str | Sequence[str] | None = "0003"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

STATUSES = (
    "allowed",
    "denied",
    "pending_approval",
    "approved",
    "rejected",
    "executed",
    "failed",
)
STARTING_STATUSES = ("allowed", "denied", "pending_approval")
STATUS_MOVES = (
    ("allowed", "executed"),
    ("allowed", "failed"),
    ("pending_approval", "approved"),
    ("pending_approval", "rejected"),
    ("approved", "executed"),
    ("approved", "failed"),
)


def _sql_list(values: Sequence[str]) -> str:
    return ", ".join(f"'{v}'" for v in values)


def upgrade() -> None:
    op.create_table(
        "nonces",
        sa.Column("agent_id", sa.Uuid(), nullable=False),
        sa.Column("nonce", sa.String(length=86), nullable=False),
        sa.Column(
            "seen_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.ForeignKeyConstraint(
            ["agent_id"], ["agents.id"], name=op.f("fk_nonces_agent_id_agents")
        ),
        sa.PrimaryKeyConstraint("agent_id", "nonce", name=op.f("pk_nonces")),
    )
    op.create_index(op.f("ix_nonces_seen_at"), "nonces", ["seen_at"], unique=False)

    op.create_unique_constraint("uq_delegations_id_agent_id", "delegations", ["id", "agent_id"])
    op.create_table(
        "action_requests",
        sa.Column("id", sa.Uuid(), nullable=False),
        sa.Column("agent_id", sa.Uuid(), nullable=False),
        sa.Column("delegation_id", sa.Uuid(), nullable=True),
        sa.Column("merchant", sa.String(length=253), nullable=False),
        sa.Column("amount_minor", sa.BigInteger(), nullable=False),
        sa.Column("currency", sa.String(length=3), nullable=False),
        sa.Column("purpose", sa.String(length=50), nullable=False),
        sa.Column("status", sa.String(length=20), nullable=False),
        sa.Column("decision_reason", sa.String(length=30), nullable=False),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.CheckConstraint("amount_minor > 0", name=op.f("ck_action_requests_amount_positive")),
        sa.CheckConstraint(
            "char_length(currency) = 3", name=op.f("ck_action_requests_currency_length")
        ),
        sa.CheckConstraint(
            f"status IN ({_sql_list(STATUSES)})", name=op.f("ck_action_requests_status")
        ),
        sa.ForeignKeyConstraint(
            ["agent_id"], ["agents.id"], name=op.f("fk_action_requests_agent_id_agents")
        ),
        sa.ForeignKeyConstraint(
            ["delegation_id", "agent_id"],
            ["delegations.id", "delegations.agent_id"],
            name="fk_action_requests_delegation_id_agent_id_delegations",
        ),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_action_requests")),
    )
    op.create_index(
        op.f("ix_action_requests_agent_id"), "action_requests", ["agent_id"], unique=False
    )
    op.create_index(
        "ix_action_requests_delegation_id_created_at",
        "action_requests",
        ["delegation_id", "created_at"],
        unique=False,
    )

    moves = ", ".join(f"('{old}', '{new}')" for old, new in STATUS_MOVES)
    op.execute(
        f"""
        CREATE FUNCTION action_requests_check_status() RETURNS trigger
        LANGUAGE plpgsql AS $$
        BEGIN
            IF TG_OP = 'INSERT' THEN
                IF NEW.status NOT IN ({_sql_list(STARTING_STATUSES)}) THEN
                    RAISE EXCEPTION 'a new action request cannot start as %', NEW.status
                        USING ERRCODE = 'check_violation';
                END IF;
            ELSIF NEW.status IS DISTINCT FROM OLD.status
                  AND (OLD.status, NEW.status) NOT IN ({moves}) THEN
                RAISE EXCEPTION 'action request % cannot move from % to %',
                    OLD.id, OLD.status, NEW.status
                    USING ERRCODE = 'check_violation';
            END IF;
            RETURN NEW;
        END
        $$
        """
    )
    op.execute(
        """
        CREATE TRIGGER action_requests_check_status
        BEFORE INSERT OR UPDATE ON action_requests
        FOR EACH ROW EXECUTE FUNCTION action_requests_check_status()
        """
    )

    # Nonces are only ever added; old ones are cleared by the owner, not the app.
    op.execute("GRANT INSERT ON nonces TO agentguard_app")
    op.execute("GRANT SELECT, INSERT ON action_requests TO agentguard_app")
    op.execute("GRANT UPDATE (status) ON action_requests TO agentguard_app")


def downgrade() -> None:
    op.drop_table("action_requests")  # also drops its trigger
    op.execute("DROP FUNCTION action_requests_check_status()")
    op.drop_constraint("uq_delegations_id_agent_id", "delegations", type_="unique")
    op.drop_index(op.f("ix_nonces_seen_at"), table_name="nonces")
    op.drop_table("nonces")
