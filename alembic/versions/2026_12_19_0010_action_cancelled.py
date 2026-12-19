"""cancelled action requests

Revision ID: 0010
Revises: 0009
Create Date: 2026-12-19 10:00:00.000000

A payment is now held first, then captured. If the gateway's last check before the
capture fails (the agent was frozen meanwhile), it releases the hold and the request ends
as `cancelled`: decided and held, but no money taken. So:

- `cancelled` is a status, reachable only from `allowed` or `approved` (the two statuses
  a payment is made from), and final like the others;
- a cancelled request keeps the provider's reference of the released hold, so it can be
  matched with the provider's records.
"""

from collections.abc import Sequence

from alembic import op

# revision identifiers, used by Alembic.
revision: str = "0010"
down_revision: str | Sequence[str] | None = "0009"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

OLD_STATUSES = (
    "allowed",
    "denied",
    "pending_approval",
    "approved",
    "rejected",
    "executed",
    "failed",
)
NEW_STATUSES = (*OLD_STATUSES, "cancelled")
STARTING_STATUSES = ("allowed", "denied", "pending_approval")
OLD_MOVES = (
    ("allowed", "executed"),
    ("allowed", "failed"),
    ("pending_approval", "approved"),
    ("pending_approval", "rejected"),
    ("approved", "executed"),
    ("approved", "failed"),
)
NEW_MOVES = (*OLD_MOVES, ("allowed", "cancelled"), ("approved", "cancelled"))
OLD_PAID = ("executed", "failed")
NEW_PAID = (*OLD_PAID, "cancelled")


def _sql_list(values: Sequence[str]) -> str:
    return ", ".join(f"'{v}'" for v in values)


def _set_rules(
    statuses: Sequence[str], moves: Sequence[tuple[str, str]], paid: Sequence[str]
) -> None:
    """Replace the status CHECK, the payment_ref CHECK and the status-move trigger."""
    op.drop_constraint(op.f("ck_action_requests_status"), "action_requests", type_="check")
    op.create_check_constraint(
        op.f("ck_action_requests_status"), "action_requests", f"status IN ({_sql_list(statuses)})"
    )
    op.drop_constraint(
        op.f("ck_action_requests_payment_ref_after_payment"), "action_requests", type_="check"
    )
    op.create_check_constraint(
        op.f("ck_action_requests_payment_ref_after_payment"),
        "action_requests",
        f"payment_ref IS NULL OR status IN ({_sql_list(paid)})",
    )
    # Same function as migration 0004, with the new list of moves. The trigger keeps
    # pointing at it, so replacing the function is enough.
    move_list = ", ".join(f"('{old}', '{new}')" for old, new in moves)
    op.execute(
        f"""
        CREATE OR REPLACE FUNCTION action_requests_check_status() RETURNS trigger
        LANGUAGE plpgsql AS $$
        BEGIN
            IF TG_OP = 'INSERT' THEN
                IF NEW.status NOT IN ({_sql_list(STARTING_STATUSES)}) THEN
                    RAISE EXCEPTION 'a new action request cannot start as %', NEW.status
                        USING ERRCODE = 'check_violation';
                END IF;
            ELSIF NEW.status IS DISTINCT FROM OLD.status
                  AND (OLD.status, NEW.status) NOT IN ({move_list}) THEN
                RAISE EXCEPTION 'action request % cannot move from % to %',
                    OLD.id, OLD.status, NEW.status
                    USING ERRCODE = 'check_violation';
            END IF;
            RETURN NEW;
        END
        $$
        """
    )


def upgrade() -> None:
    _set_rules(NEW_STATUSES, NEW_MOVES, NEW_PAID)


def downgrade() -> None:
    # Fails while any request is cancelled: those rows have no place in the old rules.
    _set_rules(OLD_STATUSES, OLD_MOVES, OLD_PAID)
