"""approvals, alerts and freezing agents

Revision ID: 0007
Revises: 0006
Create Date: 2026-12-14 10:00:00.000000

`approvals` records the decision on each request that needed one: who decided, and when.
`alerts` records what the monitor flagged. Both are history, so the app role may only
SELECT and INSERT them.

Two triggers keep approvals and request statuses in step, for every role:
- an approval can only be recorded for a request that is still `pending_approval`;
- a request can only leave `pending_approval` (to approved or rejected) if an approval row
  with that same decision exists. So no request is approved without a recorded approver.

The app role also gets UPDATE on `agents.status` (and nothing else on agents), so the
monitor can freeze an agent and a human can unfreeze it.
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

# revision identifiers, used by Alembic.
revision: str = "0007"
down_revision: str | Sequence[str] | None = "0006"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.create_table(
        "approvals",
        sa.Column("id", sa.Uuid(), nullable=False),
        sa.Column("action_request_id", sa.Uuid(), nullable=False),
        sa.Column("decision", sa.String(length=10), nullable=False),
        sa.Column("decided_by", sa.String(length=200), nullable=False),
        sa.Column("reason", sa.String(length=30), nullable=True),
        sa.Column("decided_at", sa.DateTime(timezone=True), nullable=False),
        sa.CheckConstraint(
            "decision IN ('approved', 'rejected')", name=op.f("ck_approvals_decision")
        ),
        sa.CheckConstraint(
            "decision = 'rejected' OR reason IS NULL",
            name=op.f("ck_approvals_reason_only_on_rejection"),
        ),
        sa.ForeignKeyConstraint(
            ["action_request_id"],
            ["action_requests.id"],
            name=op.f("fk_approvals_action_request_id_action_requests"),
        ),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_approvals")),
        sa.UniqueConstraint("action_request_id", name=op.f("uq_approvals_action_request_id")),
    )

    op.create_table(
        "alerts",
        sa.Column("id", sa.Uuid(), nullable=False),
        sa.Column("agent_id", sa.Uuid(), nullable=False),
        sa.Column("rule", sa.String(length=30), nullable=False),
        sa.Column("severity", sa.String(length=6), nullable=False),
        sa.Column("details", postgresql.JSONB(astext_type=sa.Text()), nullable=False),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.CheckConstraint("rule ~ '^[a-z][a-z_]{0,29}$'", name=op.f("ck_alerts_rule")),
        sa.CheckConstraint(
            "severity IN ('low', 'medium', 'high')", name=op.f("ck_alerts_severity")
        ),
        sa.ForeignKeyConstraint(
            ["agent_id"], ["agents.id"], name=op.f("fk_alerts_agent_id_agents")
        ),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_alerts")),
    )
    op.create_index("ix_alerts_agent_id_created_at", "alerts", ["agent_id", "created_at"])

    # The monitor looks at one agent's recent requests. (agent_id, created_at) also serves
    # every lookup by agent_id alone, so it replaces the single-column index.
    op.drop_index(op.f("ix_action_requests_agent_id"), table_name="action_requests")
    op.create_index(
        "ix_action_requests_agent_id_created_at", "action_requests", ["agent_id", "created_at"]
    )
    # The approval queue: only pending requests, oldest first. Small, since few are pending.
    op.create_index(
        "ix_action_requests_pending",
        "action_requests",
        ["created_at"],
        postgresql_where=sa.text("status = 'pending_approval'"),
    )

    op.execute(
        """
        CREATE FUNCTION approvals_check_pending() RETURNS trigger
        LANGUAGE plpgsql AS $$
        DECLARE
            current_status text;
        BEGIN
            SELECT status INTO current_status
            FROM action_requests WHERE id = NEW.action_request_id;
            IF current_status IS DISTINCT FROM 'pending_approval' THEN
                RAISE EXCEPTION 'action request % is not pending approval (status %)',
                    NEW.action_request_id, current_status
                    USING ERRCODE = 'check_violation';
            END IF;
            RETURN NEW;
        END
        $$
        """
    )
    op.execute(
        """
        CREATE TRIGGER approvals_check_pending
        BEFORE INSERT ON approvals
        FOR EACH ROW EXECUTE FUNCTION approvals_check_pending()
        """
    )

    op.execute(
        """
        CREATE FUNCTION action_requests_require_approval() RETURNS trigger
        LANGUAGE plpgsql AS $$
        BEGIN
            IF OLD.status = 'pending_approval'
               AND NEW.status IN ('approved', 'rejected')
               AND NOT EXISTS (
                   SELECT FROM approvals
                   WHERE action_request_id = NEW.id AND decision = NEW.status
               ) THEN
                RAISE EXCEPTION 'action request % cannot be % without a recorded decision',
                    NEW.id, NEW.status
                    USING ERRCODE = 'check_violation';
            END IF;
            RETURN NEW;
        END
        $$
        """
    )
    op.execute(
        """
        CREATE TRIGGER action_requests_require_approval
        BEFORE UPDATE OF status ON action_requests
        FOR EACH ROW EXECUTE FUNCTION action_requests_require_approval()
        """
    )

    op.execute("GRANT SELECT, INSERT ON approvals, alerts TO agentguard_app")
    op.execute("GRANT UPDATE (status) ON agents TO agentguard_app")


def downgrade() -> None:
    op.execute("REVOKE UPDATE (status) ON agents FROM agentguard_app")
    op.execute("DROP TRIGGER action_requests_require_approval ON action_requests")
    op.execute("DROP FUNCTION action_requests_require_approval()")
    op.drop_index("ix_action_requests_pending", table_name="action_requests")
    op.drop_index("ix_action_requests_agent_id_created_at", table_name="action_requests")
    op.create_index(
        op.f("ix_action_requests_agent_id"), "action_requests", ["agent_id"], unique=False
    )
    op.drop_table("alerts")
    op.drop_table("approvals")  # also drops its trigger and the grants on both tables
    op.execute("DROP FUNCTION approvals_check_pending()")
