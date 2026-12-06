"""The app store's identity tables, as SQLAlchemy models.

`docs/adrs/app-store-postgres-and-identity-platform.md` decided the shape: Postgres holds the
app's operational data, Google Identity Platform holds the parent's credential, and schema changes
arrive as Alembic migrations rather than as something application code creates at startup.
`docs/briefs/app-database-and-bookshelf.md` section 1 is the field list; what is a parent-owned
subtree there is a table keyed on `uid` here, which is the one structural difference and the one
the demo harness already made.

Two absences are the design rather than an oversight, and `tests/serving/test_models.py` fails if
either comes back:

* **No password, and no hash of one.** The credential lives with the provider. That is the only
  reason the brief's "we never see a password" claim holds, and a column here would quietly end it.
* **No email address.** The provider stores it and is the thing that deletes it; a second copy is
  a second thing to delete and a second thing to leak. A screen that needs to show an address asks
  the provider at the moment it renders.

`gates.pin_hash` is not a counter-example. The parent gate is a PIN this product checks itself,
because no identity provider offers "prove you are the grown-up again, fifteen minutes in". The
slice that writes it hashes it with Argon2id; it is never the PIN itself.

Column types stay portable on purpose. The migration that creates these tables has to run in CI,
where there is no Postgres service, so nothing here uses a type SQLite cannot make — no `JSONB`,
no `UUID`. The cost is real and small: `display_order` is a JSON array that Postgres cannot index
as it could a `JSONB` one, and nothing reads it by content.
"""

from __future__ import annotations

import datetime as dt

from sqlalchemy import (
    CheckConstraint,
    DateTime,
    ForeignKey,
    Integer,
    MetaData,
    String,
)
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column
from sqlalchemy.types import JSON

#: Alembic names a constraint after whatever the database called it, and Postgres and SQLite do not
#: agree. Fixing the pattern here means a migration generated on one reads the same on the other,
#: and that a later `DROP CONSTRAINT` has a name to aim at.
NAMING = {
    "ix": "ix_%(table_name)s_%(column_0_N_name)s",
    "uq": "uq_%(table_name)s_%(column_0_N_name)s",
    "ck": "ck_%(table_name)s_%(constraint_name)s",
    "fk": "fk_%(table_name)s_%(column_0_N_name)s_%(referred_table_name)s",
    "pk": "pk_%(table_name)s",
}

#: An Identity Platform UID is the only identity in the system. The provider documents it as at
#: most 128 characters, so the column is sized for the provider rather than for today's values.
UID = String(128)

#: `parents.status`, exactly as the brief's §1 table defines it. `deletion_requested` is not
#: decoration: §5 marks it before the walk begins, so that a deletion which spans many rows and a
#: bucket can be resumed by something that did not start it. Dropping it would make a half-finished
#: deletion indistinguishable from a live account.
PARENT_STATUSES = ("active", "deletion_requested", "deleted")

#: `staff.role`. Two, deliberately: someone who can read the model-health and app-tracking pages,
#: and someone who can also change who else may. A third role is a decision, not a convenience.
STAFF_ROLES = ("admin", "viewer")


def _in(column: str, values: tuple[str, ...]) -> str:
    """`status IN ('active', …)`, so the closed set is the database's rule and not only Python's."""
    allowed = ", ".join(repr(value) for value in values)
    return f"{column} IN ({allowed})"


class Base(DeclarativeBase):
    metadata = MetaData(naming_convention=NAMING)


def _timestamp() -> Mapped[dt.datetime]:
    """A required instant, with no default of any kind: the caller says when.

    Named for what it is rather than for `now`, because one of its three uses is an expiry, and a
    helper called `_now_column` would invite someone to give it `func.now()` and silently set every
    gate session to expire the moment it was created.
    """
    return mapped_column(DateTime(timezone=True), nullable=False)


class Parent(Base):
    """One grown-up's account. Owns everything a family has, and holds none of their credentials."""

    __tablename__ = "parents"

    #: Not generated here. The provider issues it at sign-up and this row is created against it,
    #: which is why the two can disagree and why the slice that creates accounts needs a reconcile.
    uid: Mapped[str] = mapped_column(UID, primary_key=True)
    #: 20, not 16: `deletion_requested` is nineteen characters, and a status column too narrow for
    #: its own longest value is a deletion that fails at the first step.
    status: Mapped[str] = mapped_column(String(20), nullable=False, default="active")
    #: Which version of the privacy policy this account agreed to. Consent given under a policy is
    #: only evidence of consent to that policy, so the version is part of the record, not a config.
    policy_version: Mapped[str] = mapped_column(String(32), nullable=False)
    #: `child_id`s in the order the dashboard shows them. Without it a parent who reorders their
    #: children gets `created_at` order forever.
    display_order: Mapped[list[str] | None] = mapped_column(JSON, nullable=True)
    created_at: Mapped[dt.datetime] = _timestamp()

    __table_args__ = (CheckConstraint(_in("status", PARENT_STATUSES), name="status"),)


class Staff(Base):
    """A member of this team, which is a different thing from a customer.

    Keyed on the same provider UID as a parent, so one person signs in once; being here is a fact
    about that UID rather than a column on their parent row. That separation is the point: the
    sign-up endpoint writes `parents` and has no write access to this table, so the most public
    path in the system cannot grant privilege. No email column, for the reason the module docstring
    gives — the roles page resolves a UID to an address through the provider when it renders.
    """

    __tablename__ = "staff"

    uid: Mapped[str] = mapped_column(UID, primary_key=True)
    role: Mapped[str] = mapped_column(String(16), nullable=False)
    #: The UID of the staff member who granted this, so a role can be traced to a person. Null for
    #: the first admin of an environment, who is created by a person running a script: a roles page
    #: cannot bootstrap its own first admin.
    added_by: Mapped[str | None] = mapped_column(UID, nullable=True)
    added_at: Mapped[dt.datetime] = _timestamp()

    __table_args__ = (CheckConstraint(_in("role", STAFF_ROLES), name="role"),)


class Gate(Base):
    """The parent gate's secret and its backoff. One row per parent, and never served to a client.

    Its own table for the brief's reason: a handler that reads the parent row cannot leak a
    credential it does not hold.
    """

    __tablename__ = "gates"

    uid: Mapped[str] = mapped_column(UID, ForeignKey("parents.uid", ondelete="CASCADE"), primary_key=True)
    #: Argon2id, from a named library, never a scheme invented here. Null when the parent chose
    #: password re-entry instead of a PIN.
    pin_hash: Mapped[str | None] = mapped_column(String(255), nullable=True)
    pin_set_at: Mapped[dt.datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    #: Server-side, because a counter the client keeps is a suggestion.
    failed_attempts: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    #: Exponential backoff after repeated failures: the one thing that makes a 4-digit secret
    #: defensible at all.
    locked_until: Mapped[dt.datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    #: How long a passed gate stays open. A column rather than a constant because it is the control
    #: a parent, or a later policy, will want to shorten.
    gate_session_ttl_s: Mapped[int] = mapped_column(Integer, nullable=False, default=900)


class GateSession(Base):
    """A gate that is currently open.

    Server-side, and short-lived. A gate that only hides a page is not a gate, so this is what every
    parent endpoint checks; the row is deleted the moment a child surface is opened rather than
    being left to expire.
    """

    __tablename__ = "gate_sessions"

    sid: Mapped[str] = mapped_column(String(64), primary_key=True)
    uid: Mapped[str] = mapped_column(
        UID, ForeignKey("parents.uid", ondelete="CASCADE"), nullable=False, index=True
    )
    expires_at: Mapped[dt.datetime] = _timestamp()
