"""agents.frozen_at: when the current freeze began

Revision ID: 0008
Revises: 0007
Create Date: 2026-12-16 10:00:00.000000

Each freeze needs its own identity, so that a principal's signature lifting one freeze
cannot be replayed to lift a later one. `frozen_at` is that identity: the principal signs
it together with the agent id. It is set exactly while the agent is frozen (CHECK), and
the app role may update it alongside `status` (and still nothing else on agents).
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

# revision identifiers, used by Alembic.
revision: str = "0008"
down_revision: str | Sequence[str] | None = "0007"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.add_column("agents", sa.Column("frozen_at", sa.DateTime(timezone=True), nullable=True))
    op.create_check_constraint(
        "frozen_at_when_frozen",
        "agents",
        "(status = 'frozen') = (frozen_at IS NOT NULL)",
    )
    op.execute("GRANT UPDATE (frozen_at) ON agents TO agentguard_app")


def downgrade() -> None:
    op.execute("REVOKE UPDATE (frozen_at) ON agents FROM agentguard_app")
    op.drop_constraint(op.f("ck_agents_frozen_at_when_frozen"), "agents", type_="check")
    op.drop_column("agents", "frozen_at")
