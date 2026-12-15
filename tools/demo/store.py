"""SQLite behind the demo harness. Not the production store, and not `src/primer/serving/`.

`docs/briefs/app-database-and-bookshelf.md` designs the real thing on Firestore as a tree of
parent-owned subcollections. This is a flat SQL mirror of that design, close enough that walking
through the product walks through the design: the field names below are the brief's field names,
and where the brief has a state machine this file has the same states.

Flat tables instead of subcollections is the one structural difference, and it is deliberate --
SQLite has no subcollections, and inventing a parallel naming scheme would make the two documents
disagree. A `child_id` column stands in for the path segment.

Four shortcuts matter enough to name, because each would be wrong in production:

* **A password hash exists here, in `demo_credentials`.** The brief (section 7) is explicit that
  no password hash appears anywhere in the schema, because the identity provider holds the
  credential. There is no provider in a demo, so this is the stand-in -- but it is no longer a
  column on `parents`, which now comes from `primer.serving.models` and is physically unable to
  hold one. The stand-in is quarantined in a table whose name says what it is, and it is the
  first thing to delete when `primer.serving.identity` is wired in. `scrypt` with a per-row
  salt, so the file is not a plaintext password list.
* **Deletion is a real DELETE**, and the ledger is written but nothing consumes it. The brief's
  deletion design -- expiring buckets, exclusion from future dataset versions, the two things that
  genuinely cannot be undone -- is the hard part of the whole problem and is not modelled.
* **Pseudonymity is approximated.** Ids are random UUIDv4 as the brief requires, but a SQLite file
  on a laptop is not the access-controlled subtree the design leans on.
* **There is no word jar.** `children/{cid}/words` is in the brief and no screen reads it yet.
  The table now exists, because the product's schema has it; nothing writes to it here.

**The product's tables are not defined in this file any more.** They are created by the real
Alembic migrations against this SQLite file, from `primer.serving.models` -- one schema rather
than two (`docs/plans/app-database.md` S6). What is left below is only what the demo invents to
stand in for something the product does not keep in Postgres at all: objects in a bucket, mail
that would have been sent, the one-time code, and the credential the provider would hold.

That has a consequence worth stating, because it is the reason this slice is more than a delete:
**the real schema has no DDL defaults.** The models put defaults on the Python side deliberately
(S2a's 2026-12-06 decision), so every INSERT here now names every column it needs. A row that used
to arrive half-specified and be completed by SQLite is now completed by this file, where a reader
can see what the value is.

The seed is obviously fictional (`seed.py`). No real child data belongs in this file, ever.
"""

from __future__ import annotations

import hashlib
import json
import os
import secrets
import sqlite3
import threading
import uuid
from collections.abc import Iterable, Iterator
from contextlib import closing, contextmanager
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

from primer.serving.models import DEFAULT_GATE_TTL_S, DEFAULT_PAGES, DEFAULT_VOICE
from primer.serving.sessions import digest, new_session

#: Where the demo keeps its database. `.local-data/` is git-ignored (.gitignore:87).
DB_PATH = Path(".local-data/demo/primer-demo.db")

#: The pipeline's axis (brief section 8). The reader polls it; a refusal is a Book, not an error.
STATUSES = ("building", "ready", "refused", "failed")

#: The human axis (brief section 8). Separate from `STATUSES`, because merging the two would
#: invent states like "failed and approved" and force every query to understand both.
REVIEW_STATES = ("draft", "awaiting_review", "changes_requested", "approved", "archived")

#: The product's own value for how long a passed gate stays open (brief section 7), imported so
#: the demo cannot start a gate with a different one.
GATE_TTL_S = DEFAULT_GATE_TTL_S

#: How long a sign-in lasts in the demo. The product leaves the TTL to the slice that issues
#: sessions (`AuthSession.expires_at` is required, its value is not chosen), so this is the
#: demo's own number and not a decision for the product.
AUTH_TTL_S = 24 * 60 * 60

#: The bounds the product's CHECK constraints enforce (`ck_settings_pages`, `ck_children_age`).
#: Checked here as well so a request outside them is a 400, not an `IntegrityError` and a 500.
PAGES_RANGE = (1, 24)
AGE_RANGE = (0, 18)

#: Brief section 6. "Erased" is not a value here -- the row is gone.
CONSENT_STATES = ("pending_consent", "active", "withdrawn")

#: Brief section 6's scope table. Only `core_processing` is required.
SCOPES = (
    "core_processing",
    "store_drawings",
    "store_narration",
    "read_aloud_audio",
    "train_on_contributions",
)

#: Brief section 8: three feedback rounds, then the parent is offered "start again" instead.
MAX_REVISIONS = 3

#: Brief section 9. Slugs only; the colours live in `app/css/themes.css`.
THEMES = (
    "moonrise",
    "reef",
    "fernback",
    "thistle",
    "lanternwood",
    "starfield",
    "puddleday",
    "ballroom",
    "comicboom",
)

#: Brief section 1: the thing a non-reading child recognises. A fixed set, never free text.
AVATARS = ("otter", "moth", "fox", "whale", "beetle", "owl")

#: Only `learn_to_read` is built (`story/interface.py`); `grow_vocabulary` is a label with no
#: pipeline behind it, so it must not be assignable.
AGE_MODES = ("learn_to_read",)

#: The fields a child profile carries that are enums. `create_child` checks them one by one;
#: `update_child` reads this, because a PATCH that skipped the checks was the way in.
ENUM_FIELDS = {"avatar": AVATARS, "theme": THEMES, "age_mode": AGE_MODES}

#: Brief section 1: the nickname is shown, never used as an identifier, and bounded so a profile
#: cannot carry a paragraph.
NICKNAME_MAX = 24


class NotAllowed(ValueError):
    """A value outside a declared set reached the store.

    The sets above existed from the first commit and nothing read them, so a theme could be
    `javascript:alert(1)` and a consent scope could be anything a caller invented -- written
    into `consents`, which is append-only and designed to outlive erasure. The declaration is
    the rule; this is what makes it one. Checked here rather than in `server.py` so that the
    seed and any future caller get the same answer as an HTTP request.
    """


def one_of(name: str, value: str, allowed: tuple[str, ...]) -> str:
    if value not in allowed:
        choices = ", ".join(allowed)
        raise NotAllowed(f"{name} must be one of {choices}")
    return value

SCHEMA = """
-- Only what the demo invents. Every product table comes from the migrations; see the module
-- docstring. A table here is a stand-in for something that is not in Postgres in production.

-- The identity provider's job, done badly on purpose. `parents` cannot hold these columns any
-- more: it comes from `primer.serving.models`, where their absence is enforced by a test.
-- `primer.serving.identity` is the real path, and this table is what it replaces.
CREATE TABLE IF NOT EXISTS demo_credentials (
    uid               TEXT PRIMARY KEY,
    email             TEXT NOT NULL UNIQUE,
    password_hash     TEXT NOT NULL,
    email_verified_at TEXT,
    FOREIGN KEY (uid) REFERENCES parents (uid) ON DELETE CASCADE
);

-- `verifications/{uid}`: the one-time code, hashed, with the brief's limits. The product sends
-- the provider's own verification link instead (the owner's 2026-12-06 decision), so this has no
-- counterpart in the real schema either.
CREATE TABLE IF NOT EXISTS verifications (
    uid          TEXT PRIMARY KEY,
    code_hash    TEXT NOT NULL,
    expires_at   TEXT NOT NULL,
    attempts     INTEGER NOT NULL DEFAULT 0,
    sends        INTEGER NOT NULL DEFAULT 1,
    last_sent_at TEXT NOT NULL,
    FOREIGN KEY (uid) REFERENCES parents (uid) ON DELETE CASCADE
);

-- Demo-only. Stands in for the object bucket, so a drawing is an object *name* on the book row
-- rather than a data URL pasted into it, which is how the real thing is shaped.
CREATE TABLE IF NOT EXISTS objects (
    name       TEXT PRIMARY KEY,
    media_type TEXT NOT NULL,
    bytes      BLOB NOT NULL,
    created_at TEXT NOT NULL
);

-- Demo-only. The mail that would have been sent, so a reviewer can read it and check that it
-- says nothing: no nickname, no title, no book id in the link (brief section 8).
CREATE TABLE IF NOT EXISTS outbox (
    mail_id TEXT PRIMARY KEY,
    uid     TEXT NOT NULL,
    kind    TEXT NOT NULL,
    subject TEXT NOT NULL,
    body    TEXT NOT NULL,
    sent_at TEXT NOT NULL
);
"""


def now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def later(seconds: int) -> str:
    return (datetime.now(UTC) + timedelta(seconds=seconds)).isoformat(timespec="seconds")


def is_past(stamp: str | None) -> bool:
    return stamp is None or datetime.fromisoformat(stamp) <= datetime.now(UTC)


def new_id() -> str:
    """Random UUIDv4.

    Never UUIDv7 or ULID. Those embed a timestamp, which orders a child's identifiers and leaks
    when the profile was made; the brief's section 2 forbids an id derived from anything.
    """
    return str(uuid.uuid4())


# --- credentials -----------------------------------------------------------------------------
#
# Only here because the demo has no Firebase Auth and no `argon2-cffi`. `hashlib.scrypt` is in the
# standard library and is a password hash rather than a bare digest, which is the property that
# matters; the brief names Argon2id for the real thing and this is not an argument against it.


def hash_secret(secret: str) -> str:
    salt = secrets.token_bytes(16)
    digest = hashlib.scrypt(secret.encode(), salt=salt, n=2**14, r=8, p=1, dklen=32)
    return f"{salt.hex()}${digest.hex()}"


def check_secret(secret: str, stored: str) -> bool:
    try:
        salt_hex, digest_hex = stored.split("$", 1)
        salt = bytes.fromhex(salt_hex)
    except ValueError:
        return False
    digest = hashlib.scrypt(secret.encode(), salt=salt, n=2**14, r=8, p=1, dklen=32)
    return secrets.compare_digest(digest.hex(), digest_hex)


def migrate(path: Path) -> None:
    """Create the product's tables in `path` by running the real migrations against it.

    Not `Base.metadata.create_all`. The migrations are what reach Postgres, and a demo built from
    the models would pass while a migration that disagreed with them shipped broken -- the exact
    gap `tests/serving/test_migrations.py` exists to close. Running them here makes the demo a
    second, cheap check that they produce a schema the product can actually use.

    The grants migration is a no-op on SQLite (it has no roles), so nothing here needs a role.
    """
    from alembic import command
    from alembic.config import Config

    if path.exists() and path.stat().st_size > 0:
        with closing(sqlite3.connect(path)) as probe:
            tables = {r[0] for r in probe.execute("SELECT name FROM sqlite_master")}
        if "parents" in tables and "alembic_version" not in tables:
            raise RuntimeError(
                f"{path} was made by an older demo whose tables the migrations did not create. "
                "Delete it, or run the seed with --reset, and start again."
            )

    root = Path(__file__).resolve().parents[2]
    # No ini file: `env.py` would run `fileConfig` on it and print migration logging for every
    # open of the demo's database.
    config = Config()
    config.set_main_option("script_location", str(root / "alembic"))
    # A Windows path can contain a drive letter and backslashes; a `%` in it would be read as
    # configparser interpolation.
    config.set_main_option("sqlalchemy.url", f"sqlite:///{path.as_posix()}".replace("%", "%%"))
    command.upgrade(config, "head")


class Store:
    """One connection, one lock.

    FastAPI runs sync handlers on a threadpool and the demo builds books on a background thread,
    so two threads reach SQLite at once. `check_same_thread=False` makes that legal and the lock
    makes it correct; without it a cursor can be reused mid-iteration while the library polls.
    """

    def __init__(self, path: Path = DB_PATH) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        # Re-entrant so `transaction()` can hold the lock while the helpers below take it again.
        self._lock = threading.RLock()
        self._tx_depth = 0
        self._conn = sqlite3.connect(path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        with self._lock:
            self._conn.execute("PRAGMA foreign_keys = ON")
            migrate(path)
            self._conn.executescript(SCHEMA)
            self._conn.commit()

    # -- plumbing -------------------------------------------------------------------------

    def run(self, sql: str, args: Iterable[Any] = ()) -> None:
        with self._lock:
            self._conn.execute(sql, tuple(args))
            if self._tx_depth == 0:
                self._conn.commit()

    @contextmanager
    def transaction(self) -> Iterator[None]:
        """Hold the lock and commit once at the end, or roll everything back if anything raises.

        `run()` commits per call and releases the lock between calls, so two writes that must
        agree (a consent record and the profile flag cached from it) could be split by a failure
        or seen half-done by another thread. Inside this block `run()` defers its commit and no
        other thread can read between the writes. Nesting joins the outer transaction.
        """
        with self._lock:
            self._tx_depth += 1
            try:
                yield
            except BaseException:
                if self._tx_depth == 1:
                    self._conn.rollback()
                raise
            else:
                if self._tx_depth == 1:
                    self._conn.commit()
            finally:
                self._tx_depth -= 1

    def one(self, sql: str, args: Iterable[Any] = ()) -> dict[str, Any] | None:
        with self._lock:
            row = self._conn.execute(sql, tuple(args)).fetchone()
        return dict(row) if row is not None else None

    def all(self, sql: str, args: Iterable[Any] = ()) -> list[dict[str, Any]]:
        with self._lock:
            return [dict(row) for row in self._conn.execute(sql, tuple(args))]

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    # -- parents --------------------------------------------------------------------------

    def create_parent(self, email: str, password: str, policy_version: str) -> str:
        """The parent row, its gate, and the credential the provider would hold.

        One transaction: a parent with no gate row cannot pass the gate, and a credential with no
        parent is a sign-in that leads nowhere.
        """
        uid = new_id()
        with self.transaction():
            self.run(
                "INSERT INTO parents (uid, status, policy_version, display_order, created_at)"
                " VALUES (?, ?, ?, ?, ?)",
                (uid, "active", policy_version, json.dumps([]), now()),
            )
            self.run(
                "INSERT INTO demo_credentials (uid, email, password_hash) VALUES (?, ?, ?)",
                (uid, email.strip().lower(), hash_secret(password)),
            )
            # Every column, because the real schema has no DDL defaults to fall back on.
            self.run(
                "INSERT INTO gates (uid, failed_attempts, gate_session_ttl_s) VALUES (?, ?, ?)",
                (uid, 0, GATE_TTL_S),
            )
        return uid

    def parent_by_email(self, email: str) -> dict[str, Any] | None:
        """The parent, joined to the stand-in credential, so callers see one row as before."""
        return self.one(
            "SELECT p.*, c.email, c.password_hash, c.email_verified_at"
            " FROM parents p JOIN demo_credentials c ON c.uid = p.uid"
            " WHERE c.email = ?",
            (email.strip().lower(),),
        )

    def parent(self, uid: str) -> dict[str, Any] | None:
        return self.one(
            "SELECT p.*, c.email, c.password_hash, c.email_verified_at"
            " FROM parents p JOIN demo_credentials c ON c.uid = p.uid"
            " WHERE p.uid = ?",
            (uid,),
        )

    def mark_verified(self, uid: str) -> None:
        self.run("UPDATE demo_credentials SET email_verified_at = ? WHERE uid = ?", (now(), uid))
        # The brief: on success the verification document is deleted, so one place says verified
        # and it is not the absence of a record.
        self.run("DELETE FROM verifications WHERE uid = ?", (uid,))

    def delete_parent(self, uid: str) -> None:
        self.run("DELETE FROM parents WHERE uid = ?", (uid,))

    # -- one-time codes -------------------------------------------------------------------

    def put_code(self, uid: str, code: str, ttl_s: int) -> None:
        existing = self.one("SELECT sends FROM verifications WHERE uid = ?", (uid,))
        sends = (existing["sends"] + 1) if existing else 1
        self.run("DELETE FROM verifications WHERE uid = ?", (uid,))
        self.run(
            "INSERT INTO verifications (uid, code_hash, expires_at, attempts, sends, last_sent_at)"
            " VALUES (?, ?, ?, 0, ?, ?)",
            (uid, hash_secret(code), later(ttl_s), sends, now()),
        )

    def verification(self, uid: str) -> dict[str, Any] | None:
        return self.one("SELECT * FROM verifications WHERE uid = ?", (uid,))

    def bump_attempts(self, uid: str) -> None:
        self.run("UPDATE verifications SET attempts = attempts + 1 WHERE uid = ?", (uid,))

    def kill_code(self, uid: str) -> None:
        self.run("DELETE FROM verifications WHERE uid = ?", (uid,))

    # -- sessions -------------------------------------------------------------------------

    def open_auth_session(self, uid: str) -> str:
        """Mint a token for the cookie and store only its digest, as the product does.

        `primer.serving.sessions` is the product's minting, so the demo exercises the real thing
        and cannot hold a row the product's schema would refuse (`sid_hash`, `expires_at`).
        """
        minted = new_session()
        self.run(
            "INSERT INTO auth_sessions (sid_hash, uid, created_at, expires_at)"
            " VALUES (?, ?, ?, ?)",
            (minted.sid_hash, uid, now(), later(AUTH_TTL_S)),
        )
        return minted.token

    def auth_session(self, token: str) -> dict[str, Any] | None:
        """An expired session is not a session. Deleted on sight rather than left to a sweep."""
        row = self.one("SELECT * FROM auth_sessions WHERE sid_hash = ?", (digest(token),))
        if row is None:
            return None
        if is_past(row["expires_at"]):
            self.close_auth_session(token)
            return None
        return row

    def close_auth_session(self, token: str) -> None:
        self.run("DELETE FROM auth_sessions WHERE sid_hash = ?", (digest(token),))

    def open_gate_session(self, uid: str) -> tuple[str, int]:
        gate = self.gate(uid)
        ttl = int(gate["gate_session_ttl_s"]) if gate else GATE_TTL_S
        minted = new_session()
        self.run("DELETE FROM gate_sessions WHERE uid = ?", (uid,))
        self.run(
            "INSERT INTO gate_sessions (sid_hash, uid, expires_at) VALUES (?, ?, ?)",
            (minted.sid_hash, uid, later(ttl)),
        )
        return minted.token, ttl

    def set_pin(self, uid: str, pin: str) -> None:
        """Set or replace the gate PIN, and clear the backoff with it.

        A parent who has just proved the session is not the attacker the backoff is counting.
        """
        self.run(
            "UPDATE gates SET pin_hash = ?, pin_set_at = ?, failed_attempts = 0,"
            " locked_until = NULL WHERE uid = ?",
            (hash_secret(pin), now(), uid),
        )

    def gate_session(self, token: str) -> dict[str, Any] | None:
        """An expired session is not a session. Deleted on sight rather than left to a sweep."""
        row = self.one("SELECT * FROM gate_sessions WHERE sid_hash = ?", (digest(token),))
        if row is None:
            return None
        if is_past(row["expires_at"]):
            self.close_gate_session(token)
            return None
        return row

    def close_gate_session(self, token: str) -> None:
        self.run("DELETE FROM gate_sessions WHERE sid_hash = ?", (digest(token),))

    # -- the parent gate ------------------------------------------------------------------

    def gate(self, uid: str) -> dict[str, Any] | None:
        return self.one("SELECT * FROM gates WHERE uid = ?", (uid,))

    def gate_failed(self, uid: str) -> int:
        """Exponential backoff.

        The brief calls it the one thing that makes a short secret defensible, so it is
        server-side state and not a counter the client keeps.
        """
        self.run("UPDATE gates SET failed_attempts = failed_attempts + 1 WHERE uid = ?", (uid,))
        gate = self.gate(uid) or {"failed_attempts": 1}
        attempts = int(gate["failed_attempts"])
        if attempts >= 3:
            self.run(
                "UPDATE gates SET locked_until = ? WHERE uid = ?",
                (later(min(2 ** (attempts - 2), 300)), uid),
            )
        return attempts

    def gate_passed(self, uid: str) -> None:
        self.run("UPDATE gates SET failed_attempts = 0, locked_until = NULL WHERE uid = ?", (uid,))

    # -- children -------------------------------------------------------------------------

    def create_child(
        self, uid: str, nickname: str, avatar: str, theme: str, age: int, age_mode: str
    ) -> str:
        if not AGE_RANGE[0] <= age <= AGE_RANGE[1]:
            raise NotAllowed(f"age must be between {AGE_RANGE[0]} and {AGE_RANGE[1]}")
        child_id = new_id()
        self.run(
            "INSERT INTO children (child_id, uid, nickname, avatar, theme, age, age_mode,"
            " consent_state, created_at) VALUES (?, ?, ?, ?, ?, ?, ?, 'pending_consent', ?)",
            (
                child_id,
                uid,
                nickname.strip()[:NICKNAME_MAX],
                one_of("avatar", avatar, AVATARS),
                one_of("theme", theme, THEMES),
                age,
                one_of("age_mode", age_mode, AGE_MODES),
                now(),
            ),
        )
        # Every column. The models put these defaults on the Python side (S2a, 2026-12-06), so
        # the database no longer completes a half-specified row -- this is where the starting
        # settings are now visible.
        self.run(
            "INSERT INTO settings (child_id, pages, target_words, avoid, read_aloud,"
            " store_narration, voice) VALUES (?, ?, ?, ?, ?, ?, ?)",
            (child_id, DEFAULT_PAGES, json.dumps([]), json.dumps([]), 0, 0, DEFAULT_VOICE),
        )
        return child_id

    def children(self, uid: str) -> list[dict[str, Any]]:
        return self.all("SELECT * FROM children WHERE uid = ? ORDER BY created_at", (uid,))

    def child(self, child_id: str) -> dict[str, Any] | None:
        return self.one("SELECT * FROM children WHERE child_id = ?", (child_id,))

    def update_child(self, child_id: str, **fields: Any) -> None:
        allowed = {"nickname", "avatar", "theme", "age", "age_mode"}
        sets = {k: v for k, v in fields.items() if k in allowed and v is not None}
        if not sets:
            return
        for field, values in ENUM_FIELDS.items():
            if field in sets:
                sets[field] = one_of(field, str(sets[field]), values)
        if "nickname" in sets:
            sets["nickname"] = str(sets["nickname"]).strip()[:NICKNAME_MAX]
        clause = ", ".join(f"{k} = ?" for k in sets)
        self.run(f"UPDATE children SET {clause} WHERE child_id = ?", [*sets.values(), child_id])

    def delete_child(self, child_id: str) -> None:
        """The erasure walk, in miniature.

        **The objects go first, and that ordering is the point.** `objects` has no foreign key to
        anything -- it stands in for a bucket, and a bucket is not in the database -- so the
        cascade below would delete every row that *refers* to a drawing and leave the bytes
        sitting there. A deletion that leaves the picture behind is the failure this whole design
        is about, and it would be invisible from the UI.

        Drawings are ledgered before they go, because the ledger is the only place where keeping
        data *is* the privacy measure: it is what excludes those bytes from future dataset
        versions. The consent records are left alone on purpose -- they sit outside the parent
        subtree exactly so that deleting a child does not destroy the proof.
        """
        for drawing in self.all("SELECT * FROM drawings WHERE child_id = ?", (child_id,)):
            self.ledger(drawing["drawing_id"], drawing["content_hash"], "parent_delete")
        self.drop_objects(self.objects_of(child_id))
        self.run("DELETE FROM children WHERE child_id = ?", (child_id,))

    def objects_of(self, child_id: str) -> list[str]:
        """Every object name this child's rows point at: drawings, covers, thumbs, page art."""
        names: list[str] = []
        for row in self.all("SELECT image_object FROM drawings WHERE child_id = ?", (child_id,)):
            names.append(row["image_object"])
        for row in self.all(
            "SELECT cover_object, thumb_object FROM books WHERE child_id = ?", (child_id,)
        ):
            names.extend(filter(None, (row["cover_object"], row["thumb_object"])))
        for row in self.all(
            "SELECT p.illustration_object AS name FROM pages p JOIN books b"
            " ON b.book_id = p.book_id WHERE b.child_id = ?",
            (child_id,),
        ):
            if row["name"]:
                names.append(row["name"])
        return names

    def drop_objects(self, names: Iterable[str]) -> None:
        for name in names:
            self.run("DELETE FROM objects WHERE name = ?", (name,))

    def book_objects(self, book_id: str) -> list[str]:
        """Every object name one book's rows point at.

        Needed because `objects` has no foreign key: an object nothing references is invisible
        to every walk in this file, so the moment a reference is overwritten the bytes become
        unreachable rather than deleted.
        """
        names: list[str] = []
        book = self.one(
            "SELECT cover_object, thumb_object FROM books WHERE book_id = ?", (book_id,)
        )
        if book:
            names.extend(filter(None, (book["cover_object"], book["thumb_object"])))
        for row in self.all(
            "SELECT illustration_object AS name FROM pages WHERE book_id = ?", (book_id,)
        ):
            if row["name"]:
                names.append(row["name"])
        return names

    def delete_drawing(self, drawing_id: str, reason: str) -> None:
        """Ledger it, delete the bytes, delete the row, and orphan the books that point at it.

        Orphaning rather than cascading is the brief's Option C: a book survives the deletion of
        the drawing it was made from. It just cannot be rebuilt, and `drawing_id` being null is
        how the rest of the system knows that.
        """
        drawing = self.drawing(drawing_id)
        if drawing is None:
            return
        self.ledger(drawing_id, drawing["content_hash"], reason)
        # Everything made *from* this drawing goes with it. The demo's cover is an SVG that
        # inlines the child's own PNG, so deleting the drawing row and leaving the cover behind
        # left a verbatim copy of the drawing in the store -- which is the exact hazard brief
        # section 2 names when it says a derived thumbnail "would quietly outlive its source".
        # Collected before `drawing_id` is nulled, because afterwards these books cannot be found.
        derived: list[str] = []
        for row in self.all("SELECT book_id FROM books WHERE drawing_id = ?", (drawing_id,)):
            derived.extend(self.book_objects(row["book_id"]))
        self.drop_objects([drawing["image_object"], *derived])
        self.run(
            "UPDATE pages SET illustration_object = NULL WHERE book_id IN"
            " (SELECT book_id FROM books WHERE drawing_id = ?)",
            (drawing_id,),
        )
        # Option C still holds: the book survives, and `drawing_id IS NULL` is how the rest of
        # the system knows it cannot be rebuilt. What it no longer keeps is a picture of the
        # drawing that was deleted.
        self.run(
            "UPDATE books SET drawing_id = NULL, cover_object = NULL, thumb_object = NULL"
            " WHERE drawing_id = ?",
            (drawing_id,),
        )
        self.run("DELETE FROM drawings WHERE drawing_id = ?", (drawing_id,))

    def delete_drawings_of(self, child_id: str, reason: str) -> None:
        """What withdrawing `store_drawings` has to actually do."""
        for row in self.all("SELECT drawing_id FROM drawings WHERE child_id = ?", (child_id,)):
            self.delete_drawing(row["drawing_id"], reason)

    def set_consent_state(self, child_id: str, state: str) -> None:
        self.run("UPDATE children SET consent_state = ? WHERE child_id = ?", (state, child_id))

    # -- consent --------------------------------------------------------------------------

    def record_consent(
        self,
        uid: str,
        child_id: str,
        scopes: Iterable[str],
        state: str,
        method: str,
        policy_version: str,
    ) -> None:
        """Append the records and move the flag together.

        The brief makes the record authoritative and the flag a cache, so the two must not
        diverge; here they are one call for that reason. Withdrawal is a new record, never an
        edit, so the history stays intact.
        """
        # Every scope is checked before the first INSERT, not as each row is written.
        # `consents` is append-only and designed to outlive erasure, so a row written before
        # a later scope raises is permanent -- and `server.py` passes a *set*, so which rows
        # landed first was not even the same twice. `tuple` first because an exhausted
        # generator would otherwise leave a child marked consented with no records at all.
        wanted = [one_of("scope", scope, SCOPES) for scope in tuple(scopes)]
        # One transaction: validation covers bad input, this covers a failing write. If any
        # INSERT or the state update raises, neither the records nor the flag change, and no
        # other thread sees the records without the flag.
        with self.transaction():
            for scope in wanted:
                self.run(
                    "INSERT INTO consents (consent_id, uid, child_id, scope, state, method,"
                    " evidence_ref, actor_uid, occurred_at, policy_version)"
                    " VALUES (?, ?, ?, ?, ?, ?, NULL, ?, ?, ?)",
                    (new_id(), uid, child_id, scope, state, method, uid, now(), policy_version),
                )
            self.set_consent_state(child_id, "active" if state == "granted" else "withdrawn")

    def granted_scopes(self, child_id: str) -> set[str]:
        """The latest record per scope wins, which is what makes withdrawal-then-regrant work."""
        latest: dict[str, str] = {}
        for row in self.all(
            "SELECT scope, state FROM consents WHERE child_id = ? ORDER BY occurred_at, rowid",
            (child_id,),
        ):
            latest[row["scope"]] = row["state"]
        return {scope for scope, state in latest.items() if state == "granted"}

    # -- settings -------------------------------------------------------------------------

    def settings(self, child_id: str) -> dict[str, Any]:
        row = self.one("SELECT * FROM settings WHERE child_id = ?", (child_id,)) or {}
        return {
            "pages": row.get("pages", DEFAULT_PAGES),
            "target_words": json.loads(row.get("target_words", "[]")),
            "avoid": json.loads(row.get("avoid", "[]")),
            "read_aloud": bool(row.get("read_aloud", 0)),
            "store_narration": bool(row.get("store_narration", 0)),
            "voice": row.get("voice", DEFAULT_VOICE),
        }

    def save_settings(self, child_id: str, values: dict[str, Any]) -> None:
        current = self.settings(child_id)
        merged = {**current, **{k: v for k, v in values.items() if k in current}}
        if not PAGES_RANGE[0] <= int(merged["pages"]) <= PAGES_RANGE[1]:
            raise NotAllowed(f"pages must be between {PAGES_RANGE[0]} and {PAGES_RANGE[1]}")
        self.run(
            "UPDATE settings SET pages = ?, target_words = ?, avoid = ?, read_aloud = ?,"
            " store_narration = ?, voice = ? WHERE child_id = ?",
            (
                int(merged["pages"]),
                json.dumps(list(merged["target_words"])),
                json.dumps(list(merged["avoid"])),
                int(bool(merged["read_aloud"])),
                int(bool(merged["store_narration"])),
                str(merged["voice"]),
                child_id,
            ),
        )

    # -- objects --------------------------------------------------------------------------

    def put_object(self, prefix: str, media_type: str, data: bytes) -> str:
        """Object names carry nothing: a prefix and a UUID.

        Not the label, not the nickname, not the character name, not a hash of the bytes. The
        brief's rule about paths and object names is the same rule, and this is where it is kept.
        """
        name = f"{prefix}/{new_id()}"
        self.run(
            "INSERT INTO objects (name, media_type, bytes, created_at) VALUES (?, ?, ?, ?)",
            (name, media_type, data, now()),
        )
        return name

    def object(self, name: str) -> dict[str, Any] | None:
        return self.one("SELECT * FROM objects WHERE name = ?", (name,))

    # -- drawings -------------------------------------------------------------------------

    def create_drawing(self, child_id: str, image_object: str, data: bytes, analysis: Any) -> str:
        drawing_id = new_id()
        self.run(
            "INSERT INTO drawings (drawing_id, child_id, image_object, content_hash, analysis,"
            " status, created_at) VALUES (?, ?, ?, ?, ?, 'active', ?)",
            (
                drawing_id,
                child_id,
                image_object,
                hashlib.sha256(data).hexdigest(),
                json.dumps(analysis),
                now(),
            ),
        )
        return drawing_id

    def drawing(self, drawing_id: str) -> dict[str, Any] | None:
        row = self.one("SELECT * FROM drawings WHERE drawing_id = ?", (drawing_id,))
        if row is not None:
            row["analysis"] = json.loads(row["analysis"])
        return row

    # -- books ----------------------------------------------------------------------------

    def create_book(
        self, child_id: str, drawing_id: str | None, request_snapshot: dict[str, Any]
    ) -> str:
        book_id = new_id()
        self.run(
            "INSERT INTO books (book_id, child_id, created_at, status, review_state, revision,"
            " model_versions, title, subject, description, safety, page_count, drawing_id,"
            " request_snapshot)"
            " VALUES (?, ?, ?, 'building', 'draft', 0, '{}', '', '{}', '',"
            " '{\"flagged\": false, \"reasons\": []}', 0, ?, ?)",
            (book_id, child_id, now(), drawing_id, json.dumps(request_snapshot)),
        )
        return book_id

    def book(self, book_id: str) -> dict[str, Any] | None:
        row = self.one("SELECT * FROM books WHERE book_id = ?", (book_id,))
        return self._hydrate(row) if row else None

    def _hydrate(self, row: dict[str, Any]) -> dict[str, Any]:
        row["subject"] = json.loads(row["subject"])
        row["safety"] = json.loads(row["safety"])
        row["model_versions"] = json.loads(row["model_versions"])
        row["request_snapshot"] = json.loads(row["request_snapshot"])
        row["pages"] = self.all(
            "SELECT idx, text, illustration_object, alt_text, conditioned_on_sketch"
            " FROM pages WHERE book_id = ? ORDER BY idx",
            (row["book_id"],),
        )
        return row

    def books_for(self, child_id: str, states: Iterable[str] | None = None) -> list[dict[str, Any]]:
        sql = "SELECT * FROM books WHERE child_id = ?"
        args: list[Any] = [child_id]
        if states is not None:
            states = list(states)
            sql += f" AND review_state IN ({','.join('?' * len(states))})"
            args.extend(states)
        # Approved books sort by approval; everything else has no `approved_at`, so COALESCE
        # falls back to when the child asked, which is the order a pending tile wants.
        rows = self.all(sql + " ORDER BY COALESCE(approved_at, created_at) DESC", args)
        return [self._hydrate(row) for row in rows]

    def finish_book(
        self,
        book_id: str,
        *,
        status: str,
        title: str,
        pages: list[dict[str, Any]],
        subject: dict[str, Any],
        description: str,
        safety: dict[str, Any],
        reading_level: float,
        consistency: float,
        model_versions: dict[str, Any],
        thumb_object: str | None,
    ) -> None:
        """The pipeline's half of the two axes.

        `review_state` moves to `awaiting_review` only when `status` reached `ready`. A refused or
        failed build never enters review at all: there is nothing for a parent to approve, and
        emailing a parent to review a safety refusal would be the worst notice this product could
        send. `server.py` keeps the matching rule about mail in one place.
        """
        review_state = "awaiting_review" if status == "ready" else "draft"
        # Brief section 5 orders a revision: write the new objects, swap the references, *then*
        # delete the superseded ones. Only the first two were implemented, so every revision
        # left its previous cover behind -- unreferenced, therefore invisible to `objects_of`
        # and undeletable by `delete_child`. Captured here, dropped after the swap below, and
        # in that order so a crash in between leaves bytes without a reference rather than a
        # reference without bytes.
        superseded = set(self.book_objects(book_id))
        self.run("DELETE FROM pages WHERE book_id = ?", (book_id,))
        for page in pages:
            self.run(
                "INSERT INTO pages (book_id, idx, text, illustration_object, alt_text,"
                " conditioned_on_sketch) VALUES (?, ?, ?, ?, ?, 1)",
                (
                    book_id,
                    page["index"],
                    page["text"],
                    page.get("illustration_object"),
                    page.get("alt_text", ""),
                ),
            )
        self.run(
            "UPDATE books SET status = ?, review_state = ?, title = ?, subject = ?,"
            " description = ?, safety = ?, reading_level = ?, consistency = ?,"
            " model_versions = ?, thumb_object = ?, page_count = ? WHERE book_id = ?",
            (
                status,
                review_state,
                title,
                json.dumps(subject),
                description,
                json.dumps(safety),
                reading_level,
                consistency,
                json.dumps(model_versions),
                thumb_object,
                len(pages),
                book_id,
            ),
        )
        # A page with no illustration contributes None, which is not an object name; dropping
        # the falsy entries here is what makes the set a set of names, and is clearer than
        # subtracting `{None}` afterwards and silencing the type error it leaves behind.
        kept = {name for name in (thumb_object, *(p.get("illustration_object") for p in pages)) if name}
        self.drop_objects(sorted(superseded - kept))

    def approve_book(self, book_id: str) -> None:
        """Feedback is dropped to null, not kept.

        It is a parent's free text about a child's story, and the reason to hold it ends when the
        revision it asked for is accepted.
        """
        self.run(
            "UPDATE books SET review_state = 'approved', approved_at = ?, feedback = NULL"
            " WHERE book_id = ?",
            (now(), book_id),
        )

    def request_changes(self, book_id: str, feedback: str) -> None:
        self.run(
            "UPDATE books SET review_state = 'changes_requested', feedback = ?,"
            " revision = revision + 1, status = 'building' WHERE book_id = ?",
            (feedback, book_id),
        )

    def archive_book(self, book_id: str, archived: bool) -> None:
        """`archived` is a `review_state`, not a flag, and it is reachable only from `approved`:
        a book nobody approved cannot be archived, it can only be deleted."""
        if archived:
            self.run(
                "UPDATE books SET review_state = 'archived', archived_at = ? WHERE book_id = ?"
                " AND review_state = 'approved'",
                (now(), book_id),
            )
        else:
            self.run(
                "UPDATE books SET review_state = 'approved', archived_at = NULL"
                " WHERE book_id = ? AND review_state = 'archived'",
                (book_id,),
            )

    def rate_book(self, book_id: str, rating: int | None) -> None:
        self.run(
            "UPDATE books SET rating = ?, rated_at = ? WHERE book_id = ?",
            (rating, now() if rating is not None else None, book_id),
        )

    def delete_book(self, book_id: str) -> None:
        """The book, its pages, its cover and thumbnail objects, and the drawing it came from.

        The drawing goes because the parent's confirmation says it does. The objects go because
        nothing else would ever delete them: `objects` stands in for a bucket and has no foreign
        key, so the row cascade alone would leave the pictures behind.
        """
        book = self.book(book_id)
        if book is None:
            return
        names = [name for name in (book["cover_object"], book["thumb_object"]) if name]
        names += [p["illustration_object"] for p in book["pages"] if p["illustration_object"]]
        self.drop_objects(names)
        if book["drawing_id"]:
            self.delete_drawing(book["drawing_id"], "parent_delete")
        self.run("DELETE FROM books WHERE book_id = ?", (book_id,))

    def reviews_for(self, uid: str) -> list[dict[str, Any]]:
        """Access pattern 16, "what needs me": across every child of this parent.

        Both axes, because neither alone says it. `review_state` alone let a *refused* build
        into a parent's queue, where there is no story to read. `status = "ready"` -- the
        first attempt at the other half -- was worse: `request_changes` writes
        `changes_requested` **and** `building` together, so a book being rewritten vanished
        from the queue for the whole rebuild. Four GPU-minutes by this product's own numbers,
        starting the moment the parent pressed send: they ask for a change and the item
        disappears. §8's table defines `changes_requested` as exactly that state, and access
        pattern 16 names no status at all.

        So the hazard is not "not ready", it is "nothing a person can act on": a refusal has
        its own calm screen and a failure is ours to fix. Excluding those two keeps both
        reachable pairs -- ready/awaiting_review and building/changes_requested -- which is
        what the two-axis design is for.
        """
        rows = self.all(
            "SELECT b.* FROM books b JOIN children c ON c.child_id = b.child_id"
            " WHERE c.uid = ? AND b.status NOT IN ('refused', 'failed')"
            " AND b.review_state IN ('awaiting_review', 'changes_requested')"
            " ORDER BY b.created_at",
            (uid,),
        )
        return [self._hydrate(row) for row in rows]

    # -- the ledger and the outbox --------------------------------------------------------

    def ledger(self, record_id: str, content_hash: str, reason: str) -> None:
        self.run(
            "INSERT INTO deletions (entry_id, record_id, content_hash, deleted_at, reason)"
            " VALUES (?, ?, ?, ?, ?)",
            (new_id(), record_id, content_hash, now(), reason),
        )

    def send(self, uid: str, kind: str, subject: str, body: str) -> None:
        self.run(
            "INSERT INTO outbox (mail_id, uid, kind, subject, body, sent_at)"
            " VALUES (?, ?, ?, ?, ?, ?)",
            (new_id(), uid, kind, subject, body, now()),
        )

    def mail_for(self, uid: str) -> list[dict[str, Any]]:
        return self.all("SELECT * FROM outbox WHERE uid = ? ORDER BY sent_at DESC", (uid,))


def demo_db_path() -> Path:
    """The database the demo uses. `PRIMER_DEMO_DB` lets a test point at a temporary file.

    A function rather than a constant because the variable is read per call: `seed.py` resolves
    it at the moment it deletes a file, and resolving it anywhere else meant `--reset` could
    unlink the developer's database while seeding a temporary one.
    """
    return Path(os.environ.get("PRIMER_DEMO_DB") or DB_PATH)


def open_store(path: Path | None = None) -> Store:
    return Store(path if path is not None else demo_db_path())
