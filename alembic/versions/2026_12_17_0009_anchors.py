"""anchors

Revision ID: 0009
Revises: 0008
Create Date: 2026-12-17 10:00:00.000000

`anchors` records each Merkle root published to an external witness: which audit entries
it covers (`from_seq`..`to_seq`), the root, which kind of witness, and the witness's
reference for it. Like the audit log it is append-only:

- the app role may only SELECT and INSERT;
- a trigger refuses UPDATE, DELETE and TRUNCATE for every role, including the owner;
- a trigger accepts a new row only if it starts right after the last anchored entry
  (the first anchor starts at seq 1). With `from_seq` unique, two anchoring runs cannot
  both anchor the same range, and no entry is skipped;
- both ends reference `audit_log.seq`, so only entries that exist can be anchored.

The table is our own note of what was anchored. The proof is held by the witness: the
verifier compares the log against what the witness says, not against this table, since
whoever can edit the log can edit this table too.
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

# revision identifiers, used by Alembic.
revision: str = "0009"
down_revision: str | Sequence[str] | None = "0008"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.create_table(
        "anchors",
        sa.Column("id", sa.Uuid(), nullable=False),
        sa.Column("from_seq", sa.BigInteger(), nullable=False),
        sa.Column("to_seq", sa.BigInteger(), nullable=False),
        sa.Column("merkle_root", sa.String(length=64), nullable=False),
        sa.Column("anchor_type", sa.String(length=30), nullable=False),
        sa.Column("anchor_ref", sa.Text(), nullable=False),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.CheckConstraint("from_seq > 0", name=op.f("ck_anchors_from_seq_positive")),
        sa.CheckConstraint("to_seq >= from_seq", name=op.f("ck_anchors_range")),
        sa.CheckConstraint("merkle_root ~ '^[0-9a-f]{64}$'", name=op.f("ck_anchors_merkle_root")),
        sa.CheckConstraint(
            "anchor_type ~ '^[a-z][a-z0-9_]{0,29}$'", name=op.f("ck_anchors_anchor_type")
        ),
        sa.CheckConstraint(
            "length(anchor_ref) BETWEEN 1 AND 100000", name=op.f("ck_anchors_anchor_ref")
        ),
        sa.ForeignKeyConstraint(
            ["from_seq"], ["audit_log.seq"], name=op.f("fk_anchors_from_seq_audit_log")
        ),
        sa.ForeignKeyConstraint(
            ["to_seq"], ["audit_log.seq"], name=op.f("fk_anchors_to_seq_audit_log")
        ),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_anchors")),
        sa.UniqueConstraint("from_seq", name=op.f("uq_anchors_from_seq")),
        sa.UniqueConstraint("to_seq", name=op.f("uq_anchors_to_seq")),
    )

    op.execute(
        """
        CREATE FUNCTION anchors_refuse_change() RETURNS trigger
        LANGUAGE plpgsql AS $$
        BEGIN
            RAISE EXCEPTION 'anchors are append-only: % is not allowed', TG_OP
                USING ERRCODE = 'check_violation';
        END
        $$
        """
    )
    op.execute(
        """
        CREATE TRIGGER anchors_refuse_change
        BEFORE UPDATE OR DELETE OR TRUNCATE ON anchors
        FOR EACH STATEMENT EXECUTE FUNCTION anchors_refuse_change()
        """
    )

    op.execute(
        """
        CREATE FUNCTION anchors_check_next_range() RETURNS trigger
        LANGUAGE plpgsql AS $$
        DECLARE
            last_anchored bigint;
        BEGIN
            SELECT coalesce(max(to_seq), 0) INTO last_anchored FROM anchors;
            IF NEW.from_seq <> last_anchored + 1 THEN
                RAISE EXCEPTION 'anchor must start at seq %, not %',
                    last_anchored + 1, NEW.from_seq
                    USING ERRCODE = 'check_violation';
            END IF;
            RETURN NEW;
        END
        $$
        """
    )
    op.execute(
        """
        CREATE TRIGGER anchors_check_next_range
        BEFORE INSERT ON anchors
        FOR EACH ROW EXECUTE FUNCTION anchors_check_next_range()
        """
    )

    op.execute("GRANT SELECT, INSERT ON anchors TO agentguard_app")


def downgrade() -> None:
    op.drop_table("anchors")  # also drops its triggers and the grant
    op.execute("DROP FUNCTION anchors_check_next_range()")
    op.execute("DROP FUNCTION anchors_refuse_change()")
