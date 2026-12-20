"""freeze_id: link a freeze to the alerts that caused it

Revision ID: 0011
Revises: 0010
Create Date: 2026-12-20 10:00:00.000000

`agents.freeze_id` names the current freeze; `alerts.freeze_id` is set on the alerts that
caused one. Reading an agent shows the alerts whose freeze_id is the agent's, so the
principal sees why it was frozen before signing the unfreeze. (The unfreeze signature
still binds to `frozen_at`; freeze_id is the link inside the database.)

- agents: never set while active (CHECK). Agents frozen before this migration have none,
  and neither have their `agent.frozen` events, so it is not required while frozen; the
  breaker always sets it from now on. The app role may update it, as it may `frozen_at`.
- alerts: set when the alert is inserted (the app role cannot update alerts), indexed.

Both values go into the audit events, and the verifier compares them with the rows.
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

# revision identifiers, used by Alembic.
revision: str = "0011"
down_revision: str | Sequence[str] | None = "0010"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.add_column("agents", sa.Column("freeze_id", sa.Uuid(), nullable=True))
    op.create_check_constraint(
        "freeze_id_only_when_frozen",
        "agents",
        "freeze_id IS NULL OR status = 'frozen'",
    )
    op.execute("GRANT UPDATE (freeze_id) ON agents TO agentguard_app")

    # The app role's INSERT on alerts is table-wide, so it covers the new column.
    op.add_column("alerts", sa.Column("freeze_id", sa.Uuid(), nullable=True))
    op.create_index("ix_alerts_freeze_id", "alerts", ["freeze_id"])


def downgrade() -> None:
    op.drop_index("ix_alerts_freeze_id", table_name="alerts")
    op.drop_column("alerts", "freeze_id")
    op.execute("REVOKE UPDATE (freeze_id) ON agents FROM agentguard_app")
    op.drop_constraint(op.f("ck_agents_freeze_id_only_when_frozen"), "agents", type_="check")
    op.drop_column("agents", "freeze_id")
