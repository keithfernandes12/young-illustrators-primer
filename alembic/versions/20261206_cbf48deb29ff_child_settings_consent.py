"""The child profile, its settings, and the consent record

`children` and `settings` cascade from `parents`, so deleting a family takes them. `consents` has
**no foreign key at all** and is reachable from no cascade: brief section 6 requires the proof that
consent was given to survive the deletion of everything it refers to, so a foreign key here would
be the bug rather than the rigour. `tests/serving/test_models.py` fails if one appears.

**CHECK constraints are named after their column alone**, as in the first migration, rather than
with the full `ck_<table>_<column>`. Alembic's `--autogenerate` writes the full name wrapped in
`op.f()`, which marks it final so the convention is not applied twice; that is also correct, and
this file was converted away from it so the repository has one convention rather than two. Writing
a full name *without* `op.f()` is the thing that breaks: `op.create_table` builds on the metadata
`env.py` passes as `target_metadata`, and of the five patterns in `models.NAMING` only the CHECK
one contains `%(constraint_name)s`, so a full name is expanded a second time and reaches Postgres
as `ck_parents_ck_parents_status`. SQLite does not reflect CHECK constraints, so no test in the
suite can see that happen; `test_check_constraints_in_migrations_are_named_bare` reads this source
instead.

Revision ID: cbf48deb29ff
Revises: 0f3a21c7b9d4
Created: 2026-12-06 12:52:02.157135
"""

from __future__ import annotations

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "cbf48deb29ff"
down_revision: str | None = "0f3a21c7b9d4"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.create_table(
        "children",
        sa.Column("child_id", sa.String(length=36), nullable=False),
        sa.Column("uid", sa.String(length=128), nullable=False),
        sa.Column("nickname", sa.String(length=24), nullable=False),
        sa.Column("avatar", sa.String(length=32), nullable=False),
        sa.Column("theme", sa.String(length=32), nullable=False),
        sa.Column("age", sa.Integer(), nullable=False),
        sa.Column("age_mode", sa.String(length=20), nullable=False),
        sa.Column("consent_state", sa.String(length=20), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.CheckConstraint("age_mode IN ('learn_to_read', 'grow_vocabulary')", name="age_mode"),
        sa.CheckConstraint(
            "consent_state IN ('pending_consent', 'active', 'withdrawn')", name="consent_state"
        ),
        sa.CheckConstraint("age >= 0 AND age <= 18", name="age"),
        sa.ForeignKeyConstraint(
            ["uid"], ["parents.uid"], name="fk_children_uid_parents", ondelete="CASCADE"
        ),
        sa.PrimaryKeyConstraint("child_id", name="pk_children"),
    )
    op.create_index("ix_children_uid", "children", ["uid"], unique=False)

    op.create_table(
        "settings",
        sa.Column("child_id", sa.String(length=36), nullable=False),
        sa.Column("pages", sa.Integer(), nullable=False),
        sa.Column("target_words", sa.JSON(), nullable=False),
        sa.Column("avoid", sa.JSON(), nullable=False),
        sa.Column("read_aloud", sa.Boolean(), nullable=False),
        sa.Column("store_narration", sa.Boolean(), nullable=False),
        sa.Column("voice", sa.String(length=32), nullable=False),
        sa.CheckConstraint("pages >= 1 AND pages <= 24", name="pages"),
        sa.ForeignKeyConstraint(
            ["child_id"],
            ["children.child_id"],
            name="fk_settings_child_id_children",
            ondelete="CASCADE",
        ),
        sa.PrimaryKeyConstraint("child_id", name="pk_settings"),
    )

    # No foreign key, by design. See this module's docstring and `models.Consent`.
    op.create_table(
        "consents",
        sa.Column("consent_id", sa.String(length=36), nullable=False),
        sa.Column("uid", sa.String(length=128), nullable=False),
        sa.Column("child_id", sa.String(length=36), nullable=False),
        sa.Column("scope", sa.String(length=32), nullable=False),
        sa.Column("state", sa.String(length=16), nullable=False),
        sa.Column("method", sa.String(length=32), nullable=False),
        sa.Column("evidence_ref", sa.String(length=255), nullable=True),
        sa.Column("actor_uid", sa.String(length=128), nullable=False),
        sa.Column("occurred_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("policy_version", sa.String(length=32), nullable=False),
        sa.CheckConstraint(
            "scope IN ('core_processing', 'store_drawings', 'store_narration', "
            "'read_aloud_audio', 'train_on_contributions')",
            name="scope",
        ),
        sa.CheckConstraint("state IN ('granted', 'withdrawn')", name="state"),
        sa.PrimaryKeyConstraint("consent_id", name="pk_consents"),
    )
    op.create_index(
        "ix_consents_child_id_scope_occurred_at",
        "consents",
        ["child_id", "scope", "occurred_at"],
        unique=False,
    )


def downgrade() -> None:
    op.drop_index("ix_consents_child_id_scope_occurred_at", table_name="consents")
    op.drop_table("consents")
    op.drop_table("settings")
    op.drop_index("ix_children_uid", table_name="children")
    op.drop_table("children")
