"""The identity tables: parents, staff, and the parent gate

Every constraint is named, so that a later migration has something to drop by name and so that
Postgres and SQLite produce the same schema.

**A CHECK constraint is named bare here** -- `name="status"`, not `name="ck_parents_status"` --
while a primary key, foreign key or index is given its full name. The difference is not a style
choice. `op.create_table` builds its table on the metadata `alembic/env.py` passes as
`target_metadata`, so `primer.serving.models.NAMING` is applied to whatever name it is given, and
only the CHECK pattern contains `%(constraint_name)s`. Pass the expanded name and it is expanded
twice: `ck_parents_ck_parents_status` on Postgres, which no test on SQLite can see, because SQLite
does not reflect CHECK constraints at all. The models name these the same bare way.

No column here holds a password, a hash of one, or an email address. That is the point of the ADR
this migration implements, not an accident of the first slice.

Revision ID: 0f3a21c7b9d4
Revises:
Created: 2026-12-06
"""

from __future__ import annotations

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "0f3a21c7b9d4"
down_revision: str | None = None
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

UID = sa.String(128)


def upgrade() -> None:
    op.create_table(
        "parents",
        sa.Column("uid", UID, nullable=False),
        sa.Column("status", sa.String(20), nullable=False),
        sa.Column("policy_version", sa.String(32), nullable=False),
        sa.Column("display_order", sa.JSON(), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.PrimaryKeyConstraint("uid", name="pk_parents"),
        sa.CheckConstraint("status IN ('active', 'deletion_requested', 'deleted')", name="status"),
    )
    op.create_table(
        "staff",
        sa.Column("uid", UID, nullable=False),
        sa.Column("role", sa.String(16), nullable=False),
        sa.Column("added_by", UID, nullable=True),
        sa.Column("added_at", sa.DateTime(timezone=True), nullable=False),
        sa.PrimaryKeyConstraint("uid", name="pk_staff"),
        sa.CheckConstraint("role IN ('admin', 'viewer')", name="role"),
    )
    # No foreign key from `staff.uid` to `parents.uid`. A member of this team is not required to
    # have a parent account, and the one who deletes their family's account should not thereby
    # lose their admin rights -- the two identities share a UID and nothing else.
    op.create_table(
        "gates",
        sa.Column("uid", UID, nullable=False),
        sa.Column("pin_hash", sa.String(255), nullable=True),
        sa.Column("pin_set_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("failed_attempts", sa.Integer(), nullable=False),
        sa.Column("locked_until", sa.DateTime(timezone=True), nullable=True),
        sa.Column("gate_session_ttl_s", sa.Integer(), nullable=False),
        sa.PrimaryKeyConstraint("uid", name="pk_gates"),
        sa.ForeignKeyConstraint(["uid"], ["parents.uid"], name="fk_gates_uid_parents", ondelete="CASCADE"),
    )
    op.create_table(
        "gate_sessions",
        sa.Column("sid", sa.String(64), nullable=False),
        sa.Column("uid", UID, nullable=False),
        sa.Column("expires_at", sa.DateTime(timezone=True), nullable=False),
        sa.PrimaryKeyConstraint("sid", name="pk_gate_sessions"),
        sa.ForeignKeyConstraint(
            ["uid"], ["parents.uid"], name="fk_gate_sessions_uid_parents", ondelete="CASCADE"
        ),
    )
    # Every parent endpoint asks "is this parent's gate open", and closing the gate deletes their
    # sessions; both are lookups by `uid` on a table whose primary key is the session id.
    op.create_index("ix_gate_sessions_uid", "gate_sessions", ["uid"])


def downgrade() -> None:
    op.drop_index("ix_gate_sessions_uid", table_name="gate_sessions")
    op.drop_table("gate_sessions")
    op.drop_table("gates")
    op.drop_table("staff")
    op.drop_table("parents")
