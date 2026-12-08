"""audit log

Revision ID: 0006
Revises: 0005
Create Date: 2026-12-07 16:00:00.000000

`audit_log` is the hash-chained record of everything the gateway and CLI do (see
`agentguard.core.hashchain`). It is append-only:

- the app role may only SELECT and INSERT;
- a trigger refuses UPDATE, DELETE and TRUNCATE for every role, including the owner;
- a trigger refuses any new row that is not the next link of the chain: seq 1 must point
  at the genesis hash, and seq N must exist only after seq N-1 and point at its hash.
  With seq as the primary key, the chain can neither fork nor skip a number.

seq is assigned by the writer, not by a sequence: a sequence hands out a number even to a
transaction that later rolls back, and the hole it leaves would look like a deleted row.

The owner can still disable these triggers. That is the insider case the hash chain makes
visible and that external anchoring (Phase 6) proves.
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

# revision identifiers, used by Alembic.
revision: str = "0006"
down_revision: str | Sequence[str] | None = "0005"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

HEX64 = "'^[0-9a-f]{64}$'"


def upgrade() -> None:
    op.create_table(
        "audit_log",
        sa.Column("seq", sa.BigInteger(), autoincrement=False, nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("event_type", sa.String(length=64), nullable=False),
        sa.Column("actor", sa.String(length=200), nullable=False),
        sa.Column("payload_json", sa.Text(), nullable=False),
        sa.Column("payload_hash", sa.String(length=64), nullable=False),
        sa.Column("prev_hash", sa.String(length=64), nullable=False),
        sa.Column("entry_hash", sa.String(length=64), nullable=False),
        sa.CheckConstraint("seq > 0", name=op.f("ck_audit_log_seq_positive")),
        sa.CheckConstraint(
            "event_type ~ '^[a-z][a-z0-9_.]{0,63}$'", name=op.f("ck_audit_log_event_type")
        ),
        sa.CheckConstraint("actor ~ '^[!-{}~]{1,200}$'", name=op.f("ck_audit_log_actor")),
        sa.CheckConstraint(f"payload_hash ~ {HEX64}", name=op.f("ck_audit_log_payload_hash")),
        sa.CheckConstraint(f"prev_hash ~ {HEX64}", name=op.f("ck_audit_log_prev_hash")),
        sa.CheckConstraint(f"entry_hash ~ {HEX64}", name=op.f("ck_audit_log_entry_hash")),
        sa.PrimaryKeyConstraint("seq", name=op.f("pk_audit_log")),
    )

    op.execute(
        """
        CREATE FUNCTION audit_log_refuse_change() RETURNS trigger
        LANGUAGE plpgsql AS $$
        BEGIN
            RAISE EXCEPTION 'the audit log is append-only: % is not allowed', TG_OP
                USING ERRCODE = 'check_violation';
        END
        $$
        """
    )
    # Statement-level, so it fires even when no row matches (and TRUNCATE has no rows).
    op.execute(
        """
        CREATE TRIGGER audit_log_refuse_change
        BEFORE UPDATE OR DELETE OR TRUNCATE ON audit_log
        FOR EACH STATEMENT EXECUTE FUNCTION audit_log_refuse_change()
        """
    )

    op.execute(
        """
        CREATE FUNCTION audit_log_check_link() RETURNS trigger
        LANGUAGE plpgsql AS $$
        DECLARE
            expected text;
        BEGIN
            IF NEW.seq = 1 THEN
                expected := repeat('0', 64);
            ELSE
                SELECT entry_hash INTO expected FROM audit_log WHERE seq = NEW.seq - 1;
                IF NOT FOUND THEN
                    RAISE EXCEPTION 'audit entry % has no entry % before it',
                        NEW.seq, NEW.seq - 1
                        USING ERRCODE = 'check_violation';
                END IF;
            END IF;
            IF NEW.prev_hash <> expected THEN
                RAISE EXCEPTION 'audit entry % does not link to the hash of entry %',
                    NEW.seq, NEW.seq - 1
                    USING ERRCODE = 'check_violation';
            END IF;
            RETURN NEW;
        END
        $$
        """
    )
    op.execute(
        """
        CREATE TRIGGER audit_log_check_link
        BEFORE INSERT ON audit_log
        FOR EACH ROW EXECUTE FUNCTION audit_log_check_link()
        """
    )

    op.execute("GRANT SELECT, INSERT ON audit_log TO agentguard_app")


def downgrade() -> None:
    op.drop_table("audit_log")  # also drops its triggers and the grant
    op.execute("DROP FUNCTION audit_log_check_link()")
    op.execute("DROP FUNCTION audit_log_refuse_change()")
