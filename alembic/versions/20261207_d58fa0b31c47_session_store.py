"""The sign-in session, and gate sessions keyed by a digest rather than by the token

Question 3, answered by the product owner on 2026-12-06: a session row stores the SHA-256 of a
256-bit random token and never the token. It governs **both** bearer-token tables, so this
migration adds `auth_sessions` and converts `gate_sessions` in one step rather than leaving one
of them as the odd one out.

**`gate_sessions.sid` becomes `sid_hash`, and existing rows are deleted.** The rename is not
cosmetic: the column's *meaning* changes, and a plaintext session id cannot be reinterpreted as a
digest of itself. Keeping the rows would leave entries that can never match any incoming token —
an open gate that no one can walk through and no one can close. Deleting them logs every parent
out of the gate, which costs a PIN entry and is the honest outcome.

Nothing issues either kind of session yet (`primer.serving` has no endpoints), so in every
environment that exists today both tables are empty and the delete is a no-op. That is stated
rather than relied on: the migration is written so it would still be correct if they were not.

**Why a plain SHA-256 column and not Argon2.** `primer.serving.sessions` has the argument. In
short: Argon2 slows down guessing a weak secret, and a 256-bit random token is not one — paying
that cost on every authenticated request would buy nothing.

**`auth_sessions.expires_at` is NOT NULL** though nothing yet chooses the TTL. A bearer token with
no expiry is a credential with no expiry; the column exists so that picking the number is a
decision for the slice that issues sessions rather than something nobody notices was missing.

Revision ID: d58fa0b31c47
Revises: c73b1e4f8a90
Created: 2026-12-07 19:41:12.880455
"""

from __future__ import annotations

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "d58fa0b31c47"
down_revision: str | None = "c73b1e4f8a90"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.create_table(
        "auth_sessions",
        sa.Column("sid_hash", sa.String(length=64), nullable=False),
        sa.Column("uid", sa.String(length=128), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("expires_at", sa.DateTime(timezone=True), nullable=False),
        sa.ForeignKeyConstraint(
            ["uid"], ["parents.uid"], name="fk_auth_sessions_uid_parents", ondelete="CASCADE"
        ),
        sa.PrimaryKeyConstraint("sid_hash", name="pk_auth_sessions"),
    )
    op.create_index("ix_auth_sessions_uid", "auth_sessions", ["uid"], unique=False)

    # Every row here keys on a value that is about to mean something else. See the docstring:
    # a plaintext sid cannot be read as a digest of itself, so these rows could never match.
    op.execute("DELETE FROM gate_sessions")
    with op.batch_alter_table("gate_sessions") as batch:
        batch.alter_column("sid", new_column_name="sid_hash", existing_type=sa.String(length=64))


def downgrade() -> None:
    # The same loss in the other direction, and for the same reason: a digest is not a token.
    op.execute("DELETE FROM gate_sessions")
    with op.batch_alter_table("gate_sessions") as batch:
        batch.alter_column("sid_hash", new_column_name="sid", existing_type=sa.String(length=64))

    op.drop_index("ix_auth_sessions_uid", table_name="auth_sessions")
    op.drop_table("auth_sessions")
