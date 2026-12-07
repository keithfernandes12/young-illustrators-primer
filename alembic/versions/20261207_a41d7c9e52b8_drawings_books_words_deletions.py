"""The drawing, its private sheet, the book, its pages, the word jar, and the deletion ledger

The second half of the schema. Three of these tables are a child's own contribution and cascade
from `children` as S2a's do; one is the ledger, which does not.

**`drawing_sheets` is a separate table and not more columns on `drawings`.** The embedding is a
stable, biometric-shaped derivative of a child's own lines, so a handler that fetches a drawing
must not be able to serialise it by accident. It cannot, because that handler's row does not hold
it. Brief section 1 calls this least privilege; here it is one `CREATE TABLE` rather than a rule
somebody has to remember.

**`books.drawing_id` is `ON DELETE SET NULL`, not a cascade.** A deleted drawing leaves the book
standing with a null reference (brief section 5, option C). A cascade would delete a child's
storybook because a parent tidied up a picture, which is not what either of them asked for.

**`downgrade()` does not drop `deletions`.** It joins `consents` in `models.RETAINED_TABLES` for
the same reason S2a gives: it is the record that something was removed, the only copy of that
fact, and losing it is not an outage that migrating forward again repairs. A drawing that was
admitted to a training set and later deleted must stay out of every later freeze, and
`content_hash` is what makes that hold when the same bytes were admitted twice under different
ids. So the same consequence follows as in S2a, and the same `_already_there` guard handles it:
the table is still there on the way back up, `upgrade()` tolerates finding it, and it refuses
rather than skipping silently if what it finds is not what this migration creates. The honest
limit is unchanged -- it compares column names, not types.

**CHECK constraints are named after their column alone**, as in both earlier migrations. A full
`ck_<table>_<column>` name written without `op.f()` is expanded a second time by
`models.NAMING` and reaches Postgres as `ck_books_ck_books_status`;
`test_check_constraints_in_migrations_are_named_bare` reads this source to keep it that way.

Revision ID: a41d7c9e52b8
Revises: cbf48deb29ff
Created: 2026-12-07 10:14:51.002317
"""

from __future__ import annotations

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "a41d7c9e52b8"
down_revision: str | None = "cbf48deb29ff"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

#: What `upgrade()` creates, so it can tell its own `deletions` from somebody else's.
DELETION_COLUMNS = frozenset(
    {"entry_id", "record_id", "content_hash", "deleted_at", "reason"}
)


def upgrade() -> None:
    # Asked before any DDL, as in S2a: SQLite has no transactional DDL, so a refusal raised after
    # the other tables exist would leave them behind and the retry would fail on them.
    deletions_survived = _already_there("deletions", DELETION_COLUMNS)

    op.create_table(
        "drawings",
        sa.Column("drawing_id", sa.String(length=36), nullable=False),
        sa.Column("child_id", sa.String(length=36), nullable=False),
        sa.Column("image_object", sa.String(length=255), nullable=False),
        sa.Column("content_hash", sa.String(length=64), nullable=False),
        sa.Column("analysis", sa.JSON(), nullable=False),
        sa.Column("status", sa.String(length=16), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.CheckConstraint("status IN ('active', 'orphaned')", name="status"),
        sa.ForeignKeyConstraint(
            ["child_id"],
            ["children.child_id"],
            name="fk_drawings_child_id_children",
            ondelete="CASCADE",
        ),
        sa.PrimaryKeyConstraint("drawing_id", name="pk_drawings"),
    )
    op.create_index("ix_drawings_content_hash", "drawings", ["content_hash"], unique=False)
    op.create_index(
        "ix_drawings_child_id_created_at", "drawings", ["child_id", "created_at"], unique=False
    )

    op.create_table(
        "drawing_sheets",
        sa.Column("drawing_id", sa.String(length=36), nullable=False),
        sa.Column("characters", sa.JSON(), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.ForeignKeyConstraint(
            ["drawing_id"],
            ["drawings.drawing_id"],
            name="fk_drawing_sheets_drawing_id_drawings",
            ondelete="CASCADE",
        ),
        sa.PrimaryKeyConstraint("drawing_id", name="pk_drawing_sheets"),
    )

    op.create_table(
        "books",
        sa.Column("book_id", sa.String(length=36), nullable=False),
        sa.Column("child_id", sa.String(length=36), nullable=False),
        sa.Column("drawing_id", sa.String(length=36), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("status", sa.String(length=16), nullable=False),
        sa.Column("review_state", sa.String(length=24), nullable=False),
        sa.Column("approved_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("archived_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("revision", sa.Integer(), nullable=False),
        sa.Column("feedback", sa.Text(), nullable=True),
        sa.Column("rating", sa.Integer(), nullable=True),
        sa.Column("rated_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("model_versions", sa.JSON(), nullable=False),
        sa.Column("title", sa.String(length=255), nullable=False),
        sa.Column("cover_object", sa.String(length=255), nullable=True),
        sa.Column("thumb_object", sa.String(length=255), nullable=True),
        sa.Column("subject", sa.JSON(), nullable=False),
        sa.Column("description", sa.Text(), nullable=False),
        sa.Column("reading_level", sa.Float(), nullable=True),
        sa.Column("consistency", sa.Float(), nullable=True),
        sa.Column("safety", sa.JSON(), nullable=False),
        sa.Column("page_count", sa.Integer(), nullable=False),
        sa.Column("request_snapshot", sa.JSON(), nullable=False),
        sa.CheckConstraint(
            "status IN ('building', 'ready', 'refused', 'failed')", name="status"
        ),
        sa.CheckConstraint(
            "review_state IN ('draft', 'awaiting_review', 'changes_requested', 'approved', "
            "'archived')",
            name="review_state",
        ),
        sa.CheckConstraint(
            "status NOT IN ('failed', 'refused') OR review_state = 'draft'",
            name="review_needs_ready",
        ),
        sa.CheckConstraint("revision >= 0", name="revision"),
        sa.CheckConstraint("page_count >= 0", name="page_count"),
        sa.CheckConstraint("rating IS NULL OR (rating >= 1 AND rating <= 5)", name="rating"),
        sa.ForeignKeyConstraint(
            ["child_id"],
            ["children.child_id"],
            name="fk_books_child_id_children",
            ondelete="CASCADE",
        ),
        sa.ForeignKeyConstraint(
            ["drawing_id"],
            ["drawings.drawing_id"],
            name="fk_books_drawing_id_drawings",
            ondelete="SET NULL",
        ),
        sa.PrimaryKeyConstraint("book_id", name="pk_books"),
    )
    op.create_index(
        "ix_books_child_id_review_state_approved_at",
        "books",
        ["child_id", "review_state", "approved_at"],
        unique=False,
    )

    op.create_table(
        "pages",
        sa.Column("book_id", sa.String(length=36), nullable=False),
        sa.Column("idx", sa.Integer(), nullable=False),
        sa.Column("text", sa.Text(), nullable=False),
        sa.Column("illustration_object", sa.String(length=255), nullable=True),
        sa.Column("narration_object", sa.String(length=255), nullable=True),
        sa.Column("duration_s", sa.Float(), nullable=True),
        sa.Column("word_timings", sa.JSON(none_as_null=True), nullable=True),
        sa.Column("alt_text", sa.Text(), nullable=False),
        sa.Column("conditioned_on_sketch", sa.Boolean(), nullable=False),
        sa.CheckConstraint("idx >= 0", name="idx"),
        sa.ForeignKeyConstraint(
            ["book_id"], ["books.book_id"], name="fk_pages_book_id_books", ondelete="CASCADE"
        ),
        sa.PrimaryKeyConstraint("book_id", "idx", name="pk_pages"),
    )

    op.create_table(
        "words",
        sa.Column("child_id", sa.String(length=36), nullable=False),
        sa.Column("word", sa.String(length=64), nullable=False),
        sa.Column("list_name", sa.String(length=32), nullable=False),
        sa.Column("first_seen_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("times_seen", sa.Integer(), nullable=False),
        sa.Column("times_tapped", sa.Integer(), nullable=False),
        sa.Column("mastered_at", sa.DateTime(timezone=True), nullable=True),
        sa.CheckConstraint("times_seen >= 0", name="times_seen"),
        sa.CheckConstraint("times_tapped >= 0", name="times_tapped"),
        sa.ForeignKeyConstraint(
            ["child_id"],
            ["children.child_id"],
            name="fk_words_child_id_children",
            ondelete="CASCADE",
        ),
        sa.PrimaryKeyConstraint("child_id", "word", name="pk_words"),
    )

    if not deletions_survived:
        op.create_table(
            "deletions",
            sa.Column("entry_id", sa.String(length=36), nullable=False),
            sa.Column("record_id", sa.String(length=36), nullable=False),
            sa.Column("content_hash", sa.String(length=64), nullable=False),
            sa.Column("deleted_at", sa.DateTime(timezone=True), nullable=False),
            sa.Column("reason", sa.String(length=32), nullable=False),
            sa.CheckConstraint(
                "reason IN ('parent_delete', 'account_delete', 'consent_withdrawn', 'retention')",
                name="reason",
            ),
            sa.PrimaryKeyConstraint("entry_id", name="pk_deletions"),
        )
        op.create_index(
            "ix_deletions_content_hash", "deletions", ["content_hash"], unique=False
        )


def _already_there(table: str, columns: frozenset[str]) -> bool:
    """True if `table` survived an earlier downgrade; raises if what survived is not this table.

    The same guard S2a uses, for the same reason: skipping silently would let an upgrade run
    against a schema this migration did not create.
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
    # `deletions` is deliberately NOT dropped, and neither is its index: it is in
    # `models.RETAINED_TABLES`, the module docstring says why, and `upgrade()` skips the whole
    # block on the way back up, so an index dropped here would never be rebuilt.
    op.drop_table("words")
    op.drop_table("pages")
    op.drop_index("ix_books_child_id_review_state_approved_at", table_name="books")
    op.drop_table("books")
    op.drop_table("drawing_sheets")
    op.drop_index("ix_drawings_content_hash", table_name="drawings")
    op.drop_index("ix_drawings_child_id_created_at", table_name="drawings")
    op.drop_table("drawings")
