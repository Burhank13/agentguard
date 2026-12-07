"""restricted app role and permanent revocation

Revision ID: 0003
Revises: 0002
Create Date: 2026-12-04 10:00:00.000000

The gateway and CLI connect as a login that is a member of `agentguard_app`, never as
the owner that runs migrations. `agentguard_app` has no password and cannot log in; it
only carries the privileges. Roles belong to the whole PostgreSQL server, not one
database, so downgrade revokes the privileges but leaves the role in place for any
other database that still uses it.
"""

from collections.abc import Sequence

from alembic import op

# revision identifiers, used by Alembic.
revision: str = "0003"
down_revision: str | Sequence[str] | None = "0002"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.execute(
        """
        DO $$
        BEGIN
            IF NOT EXISTS (SELECT FROM pg_roles WHERE rolname = 'agentguard_app') THEN
                CREATE ROLE agentguard_app NOLOGIN;
            END IF;
        END
        $$
        """
    )
    op.execute("GRANT USAGE ON SCHEMA public TO agentguard_app")
    op.execute("GRANT SELECT, INSERT ON principals, agents, delegations TO agentguard_app")
    op.execute("GRANT UPDATE (revoked_at) ON delegations TO agentguard_app")

    # Applies to every role, the owner included: once set, revoked_at never changes.
    op.execute(
        """
        CREATE FUNCTION delegations_keep_revocation() RETURNS trigger
        LANGUAGE plpgsql AS $$
        BEGIN
            IF OLD.revoked_at IS NOT NULL
               AND NEW.revoked_at IS DISTINCT FROM OLD.revoked_at THEN
                RAISE EXCEPTION 'delegation % is revoked; revocation is permanent', OLD.id
                    USING ERRCODE = 'check_violation';
            END IF;
            RETURN NEW;
        END
        $$
        """
    )
    op.execute(
        """
        CREATE TRIGGER delegations_keep_revocation
        BEFORE UPDATE ON delegations
        FOR EACH ROW EXECUTE FUNCTION delegations_keep_revocation()
        """
    )


def downgrade() -> None:
    op.execute("DROP TRIGGER delegations_keep_revocation ON delegations")
    op.execute("DROP FUNCTION delegations_keep_revocation()")
    op.execute("REVOKE ALL ON principals, agents, delegations FROM agentguard_app")
    op.execute("REVOKE USAGE ON SCHEMA public FROM agentguard_app")
