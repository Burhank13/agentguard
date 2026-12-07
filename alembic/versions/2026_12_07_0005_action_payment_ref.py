"""payment reference on action requests

Revision ID: 0005
Revises: 0004
Create Date: 2026-12-07 14:00:00.000000

`payment_ref` holds the payment provider's id for the attempt, so a request can be matched
with the provider's records. It is only set once the payment has executed or failed, and
once set it never changes, for every role including the owner.
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

# revision identifiers, used by Alembic.
revision: str = "0005"
down_revision: str | Sequence[str] | None = "0004"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.add_column("action_requests", sa.Column("payment_ref", sa.String(255), nullable=True))
    op.create_check_constraint(
        op.f("ck_action_requests_payment_ref_after_payment"),
        "action_requests",
        "payment_ref IS NULL OR status IN ('executed', 'failed')",
    )
    op.execute(
        """
        CREATE FUNCTION action_requests_keep_payment_ref() RETURNS trigger
        LANGUAGE plpgsql AS $$
        BEGIN
            IF OLD.payment_ref IS NOT NULL
               AND NEW.payment_ref IS DISTINCT FROM OLD.payment_ref THEN
                RAISE EXCEPTION 'action request % already has payment reference %',
                    OLD.id, OLD.payment_ref
                    USING ERRCODE = 'check_violation';
            END IF;
            RETURN NEW;
        END
        $$
        """
    )
    op.execute(
        """
        CREATE TRIGGER action_requests_keep_payment_ref
        BEFORE UPDATE OF payment_ref ON action_requests
        FOR EACH ROW EXECUTE FUNCTION action_requests_keep_payment_ref()
        """
    )
    op.execute("GRANT UPDATE (payment_ref) ON action_requests TO agentguard_app")


def downgrade() -> None:
    op.execute("REVOKE UPDATE (payment_ref) ON action_requests FROM agentguard_app")
    op.execute("DROP TRIGGER action_requests_keep_payment_ref ON action_requests")
    op.execute("DROP FUNCTION action_requests_keep_payment_ref()")
    op.drop_constraint(
        op.f("ck_action_requests_payment_ref_after_payment"), "action_requests", type_="check"
    )
    op.drop_column("action_requests", "payment_ref")
