"""The app store's tables, as SQLAlchemy models.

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

**Which closed sets are the database's rule, and which are not.** Every set that decides behaviour
is a CHECK constraint: `consent_state` and the consent `scope` and `state` govern whether a child's
drawing may be processed at all, and `age_mode` picks the pipeline preset. A value outside one of
those is not a cosmetic problem, so the database refuses it even if every caller forgets to.

`avatar` and `theme` are deliberately *not* constrained here, and `consents.method` is not either.
The first two belong to the app: brief §9 makes a theme a set of static assets shipped with it, and
pinning the set in SQL would mean a migration every time somebody adds a theme — a schema change to
ship a colour. **That is a cost argument, not a safety one, and the difference matters.** An earlier
draft of this paragraph said the worst an unknown theme does is fail to find a picture. That is
wrong: `tools/demo/store.py` records that before anything read those tuples a theme could be
`javascript:alert(1)`, and brief §1 says a theme is "never a colour or a URL". So the app's
validation is load-bearing rather than tidy, and leaving the column open means **the guard lives in
exactly one place and that place is not here** — which is a thing to know, not a thing to shrug at.
A portable shape check on this column is an open question in the plan.

`method` is different again: the brief's list ends in an ellipsis and its Question 2 is open, so a
closed set invented here would be this schema answering a question the brief left to a person.
"""

from __future__ import annotations

import datetime as dt

from sqlalchemy import (
    Boolean,
    CheckConstraint,
    DateTime,
    Float,
    ForeignKey,
    Index,
    Integer,
    MetaData,
    Select,
    String,
    Text,
    case,
    select,
)
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column
from sqlalchemy.types import JSON

from primer.serving.sessions import DIGEST_CHARS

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

#: A random UUIDv4, written out. Derived from nothing -- brief §2 rejects any id computed from
#: something about the child, because a derivable id is an identifier wearing a disguise.
CHILD_ID = String(36)

#: `children.nickname`, brief §1. The cap is the brief's own, and the field is the single place in
#: the whole schema where a child may be named at all: it must never be copied into a consent
#: record, a book, an object name, a prompt or a log. Blank is allowed and means "use the avatar's
#: word", which is why there is no NOT NULL fight to have here.
NICKNAME_MAX = 24

#: `children.age_mode`, brief §1. Two values, though `primer.story.presets.MODES` builds only
#: `learn_to_read` today and `tools/demo/store.py` pins its own tuple to that one. The brief is
#: what this schema records, and `mode_for` already refuses an unbuilt mode by name, so a parent's
#: stored preference for a mode nobody has built yet is a product state and not a corrupt row.
AGE_MODES = ("learn_to_read", "grow_vocabulary")

#: `children.consent_state`, brief §6. The denormalised cache of the consent records, which stay
#: authoritative: when the two disagree the record wins. It is here so the request path can refuse
#: in one read rather than a query, and `pending_consent` is where every new profile starts.
CONSENT_STATES = ("pending_consent", "active", "withdrawn")

#: `consents.scope`, brief §6. Consent is per scope and never one boolean, because "books yes,
#: training no" is a thing a parent will say and a boolean cannot hear.
CONSENT_SCOPES = (
    "core_processing",
    "store_drawings",
    "store_narration",
    "read_aloud_audio",
    "train_on_contributions",
)

#: `consents.state`. A withdrawal is a new record, never an edit, so the history stays intact --
#: which is also why nothing in this module offers a way to update one.
CONSENT_RECORD_STATES = ("granted", "withdrawn")

#: `drawings.status`, brief §1: `active | orphaned`. An orphaned drawing is one no longer attached
#: to anything the child can see; the row stays until a deletion removes it. There is no `deleted`
#: state that keeps the bytes: deletion removes the object, deletes the row (so `books.drawing_id`
#: goes NULL by its `SET NULL`) and writes a `deletions` row.
DRAWING_STATUSES = ("active", "orphaned")

#: `books.status`, brief §1 -- **the pipeline's axis**. The reader polls this, and a refusal is a
#: `Book` rather than an error, which is why `refused` is a status and not an exception.
BOOK_STATUSES = ("building", "ready", "refused", "failed")

#: `books.review_state`, brief §1 and §8 -- **the human axis**. Two axes rather than one, because
#: merging them produces states like "failed and approved" that nobody can act on.
BOOK_REVIEW_STATES = ("draft", "awaiting_review", "changes_requested", "approved", "archived")

#: `deletions.reason`, brief §1. Closed, unlike `consents.method`, because the brief's list is
#: complete and each value changes what a later freeze must honour: "they asked" and "it expired"
#: are different facts about the same missing row.
DELETION_REASONS = ("parent_delete", "account_delete", "consent_withdrawn", "retention")

#: Tables a downgrade must **not** drop, decided by the product owner on 2026-12-06.
#:
#: Everything else in this schema is recreatable from the application's own data. These are not:
#: they are the places where *keeping* data is the privacy measure rather than a risk, and losing
#: one is not an outage that can be fixed by migrating forward again. `consents` is the proof that
#: consent was given, which COPPA asks us to be able to show and which brief section 6 puts outside
#: the parent's subtree precisely so that erasing a family does not erase it. A downgrade is sold
#: as the reversible direction; without this it was the one command that could destroy the evidence
#: irreversibly, which is a sharp edge pointing the wrong way.
#:
#: `deletions` joins this list when S2b adds it, for the same reason: the ledger outlives
#: everything it refers to.
#:
#: The cost, stated rather than hidden: a migration that creates one of these has to tolerate
#: finding it already there, so `upgrade()` is no longer a clean slate for them. The migration
#: checks the columns it finds and refuses to continue if they are not the ones it would have
#: created, because the alternative is a silent wrong schema.
RETAINED_TABLES = ("consents", "deletions")

#: The settings a child starts with, brief §1. Python-side rather than DDL defaults: a server
#: default has to be written per dialect (a SQLite boolean is an integer and a Postgres one is
#: not), and a value that differs between the two is exactly the drift the migration test exists
#: to catch. Every opt-in here is off, which is the brief's position and not a convenience.
DEFAULT_PAGES = 6
DEFAULT_VOICE = "warm"
#: How long a passed gate stays open, in seconds (brief section 7).
DEFAULT_GATE_TTL_S = 900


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
    gate_session_ttl_s: Mapped[int] = mapped_column(Integer, nullable=False, default=DEFAULT_GATE_TTL_S)


class AuthSession(Base):
    """A signed-in parent. One of this product's two bearer tokens; the gate session is the other.

    It exists because the owner chose the server-side route: the browser never talks to the
    identity provider, so there is no provider session in the page to be the source of truth
    (`docs/plans/app-database.md`, 2026-12-06). This row is what "signed in" means here.

    **The token is not in this table.** `sid_hash` is a SHA-256 of a 256-bit random token that was
    handed to the browser once and never written down — see `primer.serving.sessions` for why that
    digest is plain SHA-256 and not Argon2. A reader of this table cannot sign in as anybody.

    `expires_at` is required. A bearer token with no end is a credential with no end, and the
    column exists before anybody chooses the TTL so that choosing it is a decision rather than an
    omission; what the value should be belongs to the slice that issues these.
    """

    __tablename__ = "auth_sessions"

    #: Not `sid`. The name is the guard: a column called `sid` invites somebody to store the value
    #: they were handed, and `test_no_table_stores_a_session_token` fails if one appears.
    sid_hash: Mapped[str] = mapped_column(String(DIGEST_CHARS), primary_key=True)
    uid: Mapped[str] = mapped_column(
        UID, ForeignKey("parents.uid", ondelete="CASCADE"), nullable=False, index=True
    )
    created_at: Mapped[dt.datetime] = _timestamp()
    expires_at: Mapped[dt.datetime] = _timestamp()


class GateSession(Base):
    """A gate that is currently open.

    Server-side, and short-lived. A gate that only hides a page is not a gate, so this is what every
    parent endpoint checks; the row is deleted the moment a child surface is opened rather than
    being left to expire.

    Stored as a digest for the same reason `AuthSession` is, and the owner's 2026-12-06 answer to
    Question 3 covers both tables rather than one: anyone who can read this table could otherwise
    walk into an open gate, which is the whole thing the gate exists to stop.
    """

    __tablename__ = "gate_sessions"

    sid_hash: Mapped[str] = mapped_column(String(DIGEST_CHARS), primary_key=True)
    uid: Mapped[str] = mapped_column(
        UID, ForeignKey("parents.uid", ondelete="CASCADE"), nullable=False, index=True
    )
    expires_at: Mapped[dt.datetime] = _timestamp()


class Child(Base):
    """A child profile: a pseudonym, a presentation and a consent state. Never an account.

    Only a parent has an account (KAN-68), so this row has no credential and no provider identity.
    Everything about the child hangs off `child_id`, which is random and derived from nothing.
    """

    __tablename__ = "children"

    child_id: Mapped[str] = mapped_column(CHILD_ID, primary_key=True)
    #: Indexed because the dashboard reads every child of one parent on every load, and because
    #: the deletion walk starts here.
    uid: Mapped[str] = mapped_column(
        UID, ForeignKey("parents.uid", ondelete="CASCADE"), nullable=False, index=True
    )
    #: The one field in this schema that may hold something a person is called. Brief §1 allows it
    #: on four conditions, and the one this table can keep is the fourth: it is child data, so the
    #: deletion walk takes it. The other three live in the UI and in the rule above.
    nickname: Mapped[str] = mapped_column(String(NICKNAME_MAX), nullable=False, default="")
    #: What a three-year-old recognises their shelf by. No CHECK: see the module docstring.
    avatar: Mapped[str] = mapped_column(String(32), nullable=False)
    #: Presentation only. It never reaches the story writer and is not stored on a book, so an old
    #: book renders with whatever theme the child has now (brief §9). No CHECK: see the docstring.
    theme: Mapped[str] = mapped_column(String(32), nullable=False)
    #: Years, and never a date of birth, which would be an identifier rather than a preset input.
    #: The bound is a sanity rail, not a product rule -- `presets.mode_for` owns the real one.
    age: Mapped[int] = mapped_column(Integer, nullable=False)
    age_mode: Mapped[str] = mapped_column(String(20), nullable=False)
    #: No default on purpose. A row that reaches the database without this named is refused rather
    #: than quietly taking some value, because the value it would quietly take decides whether a
    #: child's drawing may be processed at all.
    consent_state: Mapped[str] = mapped_column(String(20), nullable=False)
    created_at: Mapped[dt.datetime] = _timestamp()

    __table_args__ = (
        CheckConstraint(_in("age_mode", AGE_MODES), name="age_mode"),
        CheckConstraint(_in("consent_state", CONSENT_STATES), name="consent_state"),
        CheckConstraint("age >= 0 AND age <= 18", name="age"),
    )


class Settings(Base):
    """What the parent chose for one child. Parent-authored, so none of it observes the child."""

    __tablename__ = "settings"

    child_id: Mapped[str] = mapped_column(
        CHILD_ID, ForeignKey("children.child_id", ondelete="CASCADE"), primary_key=True
    )
    pages: Mapped[int] = mapped_column(Integer, nullable=False, default=DEFAULT_PAGES)
    #: Words to teach, drawn from the public Dolch/Fry/Kuperman lists, so not child data.
    #: `none_as_null` is what makes `nullable=False` mean anything here. Plain `JSON` encodes a
    #: Python `None` as the JSON document `null`, which is a perfectly good non-NULL value, so the
    #: column accepted it and read it back as `None` where the annotation promises a list -- and
    #: the first caller to iterate it raises `TypeError`. With this, `None` becomes SQL NULL and
    #: the NOT NULL refuses it.
    target_words: Mapped[list[str]] = mapped_column(
        JSON(none_as_null=True), nullable=False, default=list
    )
    #: Themes to keep out, in the parent's own words. Treated as child data: "no stories about
    #: hospitals" can be about the child. Never logged, never exported.
    avoid: Mapped[list[str]] = mapped_column(
        JSON(none_as_null=True), nullable=False, default=list
    )
    #: The ASR opt-in, and whether synthesised narration is kept. Both off, and both only the UI's
    #: copy of a consent scope -- the `consents` record is what actually decides.
    read_aloud: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    store_narration: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    voice: Mapped[str] = mapped_column(String(32), nullable=False, default=DEFAULT_VOICE)

    __table_args__ = (CheckConstraint("pages >= 1 AND pages <= 24", name="pages"),)


class Consent(Base):
    """One recorded act of consent or withdrawal. Append-only, and outside the parent's subtree.

    **The two absences here are the whole design.** There is no foreign key to `parents` and none
    to `children`, so no cascade reaches this table: deleting a family removes everything about
    them *except* the proof that consent was given, which is the one thing COPPA asks us to be
    able to show afterwards. A foreign key here would be the bug, not the rigour.

    Nothing updates a row. A withdrawal is a new row with `state='withdrawn'`, so the history is
    the table and not a column. The database cannot enforce that without a trigger; the test that
    deleting a parent leaves these rows standing is what guards the part that matters.

    The price is stated rather than designed away: a surviving record keeps `uid` and `child_id`
    linked after everything else about that child is gone. That linkage is the COPPA-versus-GDPR
    tension made concrete (brief §6), and it is survivable only because the nickname is not here.
    """

    __tablename__ = "consents"

    consent_id: Mapped[str] = mapped_column(String(36), primary_key=True)
    #: Plain columns, not foreign keys. See the class docstring: this is the point of the table.
    uid: Mapped[str] = mapped_column(UID, nullable=False)
    child_id: Mapped[str] = mapped_column(CHILD_ID, nullable=False)
    scope: Mapped[str] = mapped_column(String(32), nullable=False)
    state: Mapped[str] = mapped_column(String(16), nullable=False)
    #: How the consent was verified. **No CHECK**: the brief's list ends in an ellipsis and its
    #: Question 2 -- which methods count, and who decides -- is open. A closed set invented here
    #: would be this schema answering a question the brief deliberately left to a person.
    method: Mapped[str] = mapped_column(String(32), nullable=False)
    #: The object name of the signed form, if there is one. Brief §10 makes this the single place
    #: a child's real name may legitimately exist, because a consent form normally carries one --
    #: and it is a name in a bucket, never a column here. **The write path must generate this
    #: name (a random id), never derive it from an upload's filename**: the schema cannot stop a
    #: child's name reaching this row, and the row outlives erasure (KAN-216).
    evidence_ref: Mapped[str | None] = mapped_column(String(255), nullable=True)
    #: Which parent performed it. Not a foreign key, for the same reason as `uid` above.
    actor_uid: Mapped[str] = mapped_column(UID, nullable=False)
    #: "Before any processing" is a claim about ordering, and without this it cannot be shown.
    occurred_at: Mapped[dt.datetime] = _timestamp()
    policy_version: Mapped[str] = mapped_column(String(32), nullable=False)

    __table_args__ = (
        CheckConstraint(_in("scope", CONSENT_SCOPES), name="scope"),
        CheckConstraint(_in("state", CONSENT_RECORD_STATES), name="state"),
        #: The request path asks one question: what is the latest record for this child and scope.
        Index("ix_consents_child_id_scope_occurred_at", "child_id", "scope", "occurred_at"),
    )


def latest_consent(child_id: str, scope: str) -> Select[Consent]:
    """The one question the request path asks: what is the current record for this child and scope.

    **Precedence when two records share an `occurred_at`: a withdrawal wins.** A grant and a
    withdrawal can carry the same timestamp (the column has no sub-second guarantee on every
    backend, and two writes can land in one tick), and `consent_id` is random, so without a rule
    the winner would be whichever row the planner returned first. Consent is the thing we must be
    able to show was given *before* processing, so the tie fails closed: if we cannot prove the
    grant is newer, we treat the scope as withdrawn. The cost is that a parent who withdrew and
    re-granted inside one tick must grant again, which is cheap and visible; the opposite error
    processes a child's data without consent. `consent_id` is the last key only so the order is
    total -- records tied on time *and* state say the same thing, so it never changes the answer.

    The query is `LIMIT 1` over this order. `ix_consents_child_id_scope_occurred_at` narrows it to
    this child and scope and orders by time; the withdrawn-first key then only has to separate
    the handful of rows tied at the newest instant.

    On SQLite a tie exists only if both rows were written the same way: the column is a string
    there, and the ORM writes `00:00:00.000000` where raw SQL may write `00:00:00`, so the same
    instant can sort apart. Postgres (`timestamptz`) is unaffected. Test ties through one path.

    It has no caller yet; the consent-write path (KAN-216) is the first.
    Not a person's call to change quietly: see the S2a decision in `docs/plans/app-database.md`.
    """
    withdrawn_first = case((Consent.state == "withdrawn", 0), else_=1)
    return (
        select(Consent)
        .where(Consent.child_id == child_id, Consent.scope == scope)
        .order_by(Consent.occurred_at.desc(), withdrawn_first, Consent.consent_id)
        .limit(1)
    )


class Drawing(Base):
    """One contribution by one child: the lines they drew, and what the recogniser made of them.

    The bytes are not here. `image_object` is a name in the bucket, which is what lets a deletion
    remove the picture without rewriting this row, and what keeps a child's drawing out of every
    query result that merely counts drawings.

    `analysis` holds the **projection** the API returns -- `{description, characters:[…]}` without
    the embedding, the keypoints or the crops. Everything the pipeline needs and nobody else may
    see lives in `DrawingSheet`, one table over. That split is the whole of the least-privilege
    argument in brief §1: a handler that reads this row *cannot* leak an embedding, because it
    does not have one.
    """

    __tablename__ = "drawings"

    drawing_id: Mapped[str] = mapped_column(String(36), primary_key=True)
    child_id: Mapped[str] = mapped_column(
        CHILD_ID, ForeignKey("children.child_id", ondelete="CASCADE"), nullable=False
    )
    #: A name in the drawings bucket, generated at write time. Never derived from the nickname,
    #: the label or an upload's filename: brief §2 and §10 both turn on an object name saying
    #: nothing about the child who made it.
    image_object: Mapped[str] = mapped_column(String(255), nullable=False)
    #: sha256 of the bytes, so that a later exclusion still works when the same drawing was
    #: admitted twice under different ids. Derived from the image, so it is child data.
    content_hash: Mapped[str] = mapped_column(String(64), nullable=False)
    #: The public projection. Not the sheet. `none_as_null` for the reason `Settings` gives.
    analysis: Mapped[dict[str, object]] = mapped_column(
        JSON(none_as_null=True), nullable=False, default=dict
    )
    status: Mapped[str] = mapped_column(String(16), nullable=False)
    created_at: Mapped[dt.datetime] = _timestamp()

    __table_args__ = (
        CheckConstraint(_in("status", DRAWING_STATUSES), name="status"),
        #: Access pattern: a child's drawings, newest first.
        Index("ix_drawings_child_id_created_at", "child_id", "created_at"),
        #: Duplicate detection, and the join key against the `deletions` ledger.
        Index("ix_drawings_content_hash", "content_hash"),
    )


class DrawingSheet(Base):
    """The private character sheet: everything about a drawing that only the pipeline may read.

    **Its own table for one reason, and it is not tidiness.** An embedding is a biometric-shaped
    derivative of a child's own lines, and `identity_key` makes it stable across books -- so a
    handler that accidentally serialises the drawing row would be serialising that. It cannot,
    because the embedding is not in that row. Least privilege by construction rather than by a
    reviewer noticing.

    One row per drawing, with the per-character detail as JSON rather than a second table. The
    cost is that no query can reach inside `characters`, which is right: nothing should. The
    alternative -- a row per character -- would make an embedding one `SELECT *` away from any
    join that touched the drawing, which is the thing this table exists to prevent.

    `ON DELETE CASCADE` from the drawing is deliberate and is the deletion path: removing a
    drawing removes its sheet, and brief §5's walk collects the crop, mask and reference objects
    from here before it does.
    """

    __tablename__ = "drawing_sheets"

    drawing_id: Mapped[str] = mapped_column(
        String(36), ForeignKey("drawings.drawing_id", ondelete="CASCADE"), primary_key=True
    )
    #: `[{embedding, keypoints, crop_object, mask_object, reference_object, approved}]`, brief §1.
    #: Shapeless here on purpose: the recogniser, SAM and ViTPose each decide their own field, and
    #: pinning the shape in SQL would mean a migration every time one of them changes a key.
    characters: Mapped[list[dict[str, object]]] = mapped_column(
        JSON(none_as_null=True), nullable=False, default=list
    )
    created_at: Mapped[dt.datetime] = _timestamp()


class Book(Base):
    """One story, on two axes.

    `status` is the pipeline's and `review_state` is the parent's, and they are separate columns
    because a book can be `failed` *and* `awaiting_review` -- a single enum would have to invent a
    state for that, and every caller would then have to guess which half it meant.

    The shelf sorts on `approved_at`, not `created_at`: a book joins the shelf when a grown-up
    approves it, and ordering by when the child drew it would drop a long revision round into the
    past where nobody looks.
    """

    __tablename__ = "books"

    book_id: Mapped[str] = mapped_column(String(36), primary_key=True)
    child_id: Mapped[str] = mapped_column(
        CHILD_ID, ForeignKey("children.child_id", ondelete="CASCADE"), nullable=False
    )
    #: Null once the drawing is deleted, which is why this is nullable and not a cascade: the book
    #: survives the drawing (brief §5, option C). A cascade here would delete a child's storybook
    #: because a parent tidied up a picture.
    drawing_id: Mapped[str | None] = mapped_column(
        String(36), ForeignKey("drawings.drawing_id", ondelete="SET NULL"), nullable=True
    )
    created_at: Mapped[dt.datetime] = _timestamp()
    status: Mapped[str] = mapped_column(String(16), nullable=False)
    review_state: Mapped[str] = mapped_column(String(24), nullable=False)
    #: The shelf's sort key. Null until a parent approves.
    approved_at: Mapped[dt.datetime | None] = mapped_column(
        DateTime(timezone=True), nullable=True
    )
    archived_at: Mapped[dt.datetime | None] = mapped_column(
        DateTime(timezone=True), nullable=True
    )
    #: 0 for the first build; each feedback round increments it. It caps the loop and it names the
    #: superseded objects a rebuild has to delete.
    revision: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    #: The parent's current change request, in their own words about a child's story. Child data:
    #: never logged, never exported, and dropped to NULL on approval.
    feedback: Mapped[str | None] = mapped_column(Text, nullable=True)
    #: The parent's opinion, not an observation of the child.
    rating: Mapped[int | None] = mapped_column(Integer, nullable=True)
    rated_at: Mapped[dt.datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    #: Which model builds made this book. Here only because a rating is partly for evaluation,
    #: and a rating with no record of what was rated cannot compare two models. No child data.
    model_versions: Mapped[dict[str, object]] = mapped_column(
        JSON(none_as_null=True), nullable=False, default=dict
    )
    title: Mapped[str] = mapped_column(String(255), nullable=False, default="")
    cover_object: Mapped[str | None] = mapped_column(String(255), nullable=True)
    #: Derived from the cover, never from the child's raw drawing, and named like every other
    #: object rather than after anything in the book.
    thumb_object: Mapped[str | None] = mapped_column(String(255), nullable=True)
    #: The projection of `Book.subject` -- `{label, confidence, candidates, body_type}`, not the
    #: `Character`, which would drag the embedding along with it.
    subject: Mapped[dict[str, object]] = mapped_column(
        JSON(none_as_null=True), nullable=False, default=dict
    )
    description: Mapped[str] = mapped_column(Text, nullable=False, default="")
    reading_level: Mapped[float | None] = mapped_column(Float, nullable=True)
    consistency: Mapped[float | None] = mapped_column(Float, nullable=True)
    #: `{flagged, reasons}`. For a refused book the verdict is kept and the text is not (§10).
    safety: Mapped[dict[str, object]] = mapped_column(
        JSON(none_as_null=True), nullable=False, default=dict
    )
    page_count: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    #: What was asked for, so the dashboard can show it and a rebuild can reproduce it. Carries
    #: `character_name`, so it is child data. **No theme** (§9) and **no pronoun or gender** (§1).
    request_snapshot: Mapped[dict[str, object]] = mapped_column(
        JSON(none_as_null=True), nullable=False, default=dict
    )

    __table_args__ = (
        CheckConstraint(_in("status", BOOK_STATUSES), name="status"),
        CheckConstraint(_in("review_state", BOOK_REVIEW_STATES), name="review_state"),
        #: Brief §8: a `refused` or `failed` book "never enters review at all", and the library
        #: query reads `review_state = 'approved'` with no status filter, so a failed book written
        #: as approved would reach a child's shelf. Narrow on purpose: it says nothing about
        #: `building`, so a revision's transitions stay the write path's to define.
        CheckConstraint(
            "status NOT IN ('failed', 'refused') OR review_state = 'draft'",
            name="review_needs_ready",
        ),
        CheckConstraint("revision >= 0", name="revision"),
        CheckConstraint("page_count >= 0", name="page_count"),
        #: Brief §8's scale. Null is allowed and means "not rated"; 0 is not a rating.
        CheckConstraint("rating IS NULL OR (rating >= 1 AND rating <= 5)", name="rating"),
        #: The shelf: one child, the approved books, newest approval first.
        Index("ix_books_child_id_review_state_approved_at", "child_id", "review_state",
              "approved_at"),
    )


class Page(Base):
    """One page of one book. Keyed by position, because a page has no identity of its own."""

    __tablename__ = "pages"

    book_id: Mapped[str] = mapped_column(
        String(36), ForeignKey("books.book_id", ondelete="CASCADE"), primary_key=True
    )
    idx: Mapped[int] = mapped_column(Integer, primary_key=True)
    text: Mapped[str] = mapped_column(Text, nullable=False)
    illustration_object: Mapped[str | None] = mapped_column(String(255), nullable=True)
    #: Narration, which **may** be stored under the `store_narration` consent scope. The child's
    #: own recorded voice is a different sound with a different rule and is never stored at all
    #: (brief §0, third finding).
    narration_object: Mapped[str | None] = mapped_column(String(255), nullable=True)
    #: Length of the narration in seconds, brief §1. Null while there is no narration.
    duration_s: Mapped[float | None] = mapped_column(Float, nullable=True)
    #: `[{word, start, end}, ...]`, brief §1: what read-along highlighting is driven by, which the
    #: brief calls the teaching mechanism. Null while there is no narration. `none_as_null` so a
    #: Python `None` is SQL NULL and not the JSON document `null`.
    word_timings: Mapped[list[dict[str, object]] | None] = mapped_column(
        JSON(none_as_null=True), nullable=True
    )
    alt_text: Mapped[str] = mapped_column(Text, nullable=False, default="")
    #: Whether this page's picture was conditioned on the child's sketch, which is what the
    #: consistency score is about.
    conditioned_on_sketch: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)

    __table_args__ = (CheckConstraint("idx >= 0", name="idx"),)


class Word(Base):
    """The word jar: counts of how one child is getting on with one word.

    **Counts, not events.** There is no per-tap row anywhere, so there is no behavioural timeline
    to leak, to subpoena or to forget to delete. `times_tapped` means "did not know it", which is
    the only thing the learner loop needs.

    The word itself is never something the child typed or said: brief §1 constrains it to the
    public Dolch/Fry/Kuperman lists and the parent's target words, so the jar cannot accidentally
    hold a name. **That rule is not a CHECK here** -- the lists live in `primer.story` and change
    with the curriculum, and a schema that pinned them would need a migration to teach a new word.
    The write path owns it, which means the write path is where to look when it goes wrong.
    """

    __tablename__ = "words"

    child_id: Mapped[str] = mapped_column(
        CHILD_ID, ForeignKey("children.child_id", ondelete="CASCADE"), primary_key=True
    )
    word: Mapped[str] = mapped_column(String(64), primary_key=True)
    #: Which list admitted it, mirroring `WORD_LISTS.list_name`.
    list_name: Mapped[str] = mapped_column(String(32), nullable=False)
    first_seen_at: Mapped[dt.datetime] = _timestamp()
    times_seen: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    times_tapped: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    mastered_at: Mapped[dt.datetime | None] = mapped_column(
        DateTime(timezone=True), nullable=True
    )

    __table_args__ = (
        CheckConstraint("times_seen >= 0", name="times_seen"),
        CheckConstraint("times_tapped >= 0", name="times_tapped"),
    )


class Deletion(Base):
    """The deletion ledger. Top-level, outside the parent's subtree, and safe to keep forever.

    **It holds no `child_id`, no `uid`, and nothing about a parent** -- deliberately, and this is
    the second table in this schema whose foreign keys are absent by design rather than by
    omission (`Consent` is the first). It outlives everything it refers to, which is only
    acceptable because what it refers to cannot be traced back to a person from here.

    What it is for: a drawing that was admitted to a training set and then deleted must stay out
    of every later freeze. `content_hash` is what makes that work when the same bytes were
    admitted twice under different ids -- without it, deleting one copy would leave the other
    in the corpus.

    It is in `RETAINED_TABLES` with `consents`, for the same reason: losing it is not an outage
    that migrating forward again can repair. It is the record that something was *removed*, and
    the only copy of that fact.
    """

    __tablename__ = "deletions"

    entry_id: Mapped[str] = mapped_column(String(36), primary_key=True)
    #: The `drawing_id` of the deleted contribution. A plain column, not a foreign key: the row
    #: it names is gone, which is the entire point.
    record_id: Mapped[str] = mapped_column(String(36), nullable=False)
    content_hash: Mapped[str] = mapped_column(String(64), nullable=False)
    #: Which freezes must honour it.
    deleted_at: Mapped[dt.datetime] = _timestamp()
    reason: Mapped[str] = mapped_column(String(32), nullable=False)

    __table_args__ = (
        CheckConstraint(_in("reason", DELETION_REASONS), name="reason"),
        #: The exclusion question: has anything with these bytes been deleted?
        Index("ix_deletions_content_hash", "content_hash"),
    )
