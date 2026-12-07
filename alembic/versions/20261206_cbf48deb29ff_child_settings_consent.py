"""The child profile, its settings, and the consent record

`children` and `settings` cascade from `parents`, so deleting a family takes them. `consents` has
**no foreign key at all** and is reachable from no cascade: brief section 6 requires the proof that
consent was given to survive the deletion of everything it refers to, so a foreign key here would
be the bug rather than the rigour. `tests/serving/test_models.py` fails if one appears.

**`downgrade()` does not drop `consents`, by the product owner's decision of 2026-12-06.** A
foreign key was not the only way to lose that evidence: a downgrade is sold as the reversible
direction, and it was the one command that could destroy it irreversibly. `models.RETAINED_TABLES`
is the list, and it will grow by one when S2b adds the deletion ledger.

That has a consequence, and it is handled here rather than discovered later: a table that survives
a downgrade is still there on the way back up, so `upgrade()` has to tolerate finding it. It does
**not** silently skip. It compares the columns it finds with the columns it would have created and
refuses to continue if they differ, because an upgrade that proceeds against a schema it did not
make is worse than one that stops. The honest limit of that check: it compares names, not types,
so a `consents` left behind by a materially different future revision is caught only if its column
*names* differ.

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

#: What `upgrade()` creates, so it can tell its own `consents` from somebody else's.
CONSENT_COLUMNS = frozenset(
    {
        "consent_id",
        "uid",
        "child_id",
        "scope",
        "state",
        "method",
        "evidence_ref",
        "actor_uid",
        "occurred_at",
        "policy_version",
    }
)


def upgrade() -> None:
    # Asked first, before any DDL. SQLite has no transactional DDL, so a refusal raised after
    # `children` and `settings` exist would leave them behind and the retry would fail on them.
    consents_survived = _already_there("consents", CONSENT_COLUMNS)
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
    # Created only if a previous downgrade did not leave it standing -- see `RETAINED_TABLES`.
    if consents_survived:
        return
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


def _already_there(table: str, columns: frozenset[str]) -> bool:
    """True if `table` survived an earlier downgrade; raises if what survived is not this table.

    Skipping silently would let an upgrade run against a schema this migration did not create,
    which is the failure mode worth being noisy about.
    """
    inspector = sa.inspect(op.get_bind())
    if not inspector.has_table(table):
        return False
    found = {column["name"] for column in inspector.get_columns(table)}
    if found != columns:
        raise RuntimeError(
            f"{table!r} is already present but its columns are not the ones this migration "
            f"creates. Missing: {sorted(columns - found)}. Unexpected: {sorted(found - columns)}. "
            f"{table!r} is in models.RETAINED_TABLES, so a downgrade leaves it standing on "
            "purpose; resolve this by hand rather than by dropping it."
        )
    return True


def downgrade() -> None:
    # `consents` is deliberately NOT dropped: it is in `models.RETAINED_TABLES`, and the module
    # docstring says why. Its index stays with it rather than being dropped -- the table is still
    # there to be read, and `upgrade()` skips the whole block on the way back up, so a dropped
    # index would never be rebuilt.
    op.drop_table("settings")
    op.drop_index("ix_children_uid", table_name="children")
    op.drop_table("children")
