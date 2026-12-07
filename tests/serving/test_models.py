"""What the app store's schema holds, and what it must never hold.

`docs/adrs/app-store-postgres-and-identity-platform.md` decided that Identity Platform is the only
place a parent credential exists and that the address lives there too. The guard is a pinned column
list per table rather than a list of forbidden words: a blacklist lets through every synonym nobody
thought of — `contact_address` is an address and `pwd` is a password — while a pinned list fails on
*any* new column until someone changes it deliberately, which is the review this rule deserves.
"""

from __future__ import annotations

import datetime as dt
from collections.abc import Iterator

import pytest
import sqlalchemy as sa
from sqlalchemy.orm import Session

from primer.serving.models import (
    AGE_MODES,
    CONSENT_RECORD_STATES,
    CONSENT_SCOPES,
    CONSENT_STATES,
    PARENT_STATUSES,
    STAFF_ROLES,
    Base,
    Child,
    Consent,
    Gate,
    GateSession,
    Parent,
    Settings,
    Staff,
    latest_consent,
)

#: Any fixed instant. These tests are about shape and constraints, never about elapsed time.
WHEN = dt.datetime(2026, 12, 6, tzinfo=dt.UTC)

#: Every column this slice owns. Adding one here is the deliberate act; adding one to the models
#: without coming here is the accident. Read the ADR before you widen it, and in particular before
#: you add anything that holds a credential or an email address.
SCHEMA: dict[str, set[str]] = {
    "parents": {"uid", "status", "policy_version", "display_order", "created_at"},
    "staff": {"uid", "role", "added_by", "added_at"},
    "gates": {
        "uid",
        "pin_hash",
        "pin_set_at",
        "failed_attempts",
        "locked_until",
        "gate_session_ttl_s",
    },
    "gate_sessions": {"sid", "uid", "expires_at"},
    "children": {
        "child_id",
        "uid",
        # The one field in the schema that may hold what a child is called, on brief section 1's
        # four conditions. It is here and nowhere else: not in `consents`, not on a book, not in
        # an object name. Copying it anywhere is what `test_no_other_table_can_hold_a_nickname`
        # is for.
        "nickname",
        "avatar",
        "theme",
        "age",
        "age_mode",
        "consent_state",
        "created_at",
    },
    "settings": {
        "child_id",
        "pages",
        "target_words",
        "avoid",
        "read_aloud",
        "store_narration",
        "voice",
    },
    "consents": {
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
    },
}


def test_the_schema_is_exactly_what_this_slice_declares() -> None:
    actual = {name: {column.name for column in table.columns} for name, table in Base.metadata.tables.items()}
    assert actual == SCHEMA


#: Every CHECK the models declare, by the name the convention gives it. Pinned for the same reason
#: `SCHEMA` is: the migration's constraints are proved by writing a forbidden value and being
#: refused, but the *models'* are proved by nothing else at all.
MODEL_CHECKS = {
    "ck_parents_status",
    "ck_staff_role",
    "ck_children_age",
    "ck_children_age_mode",
    "ck_children_consent_state",
    "ck_settings_pages",
    "ck_consents_scope",
    "ck_consents_state",
}


def test_the_models_declare_every_closed_set_the_migrations_do() -> None:
    """The one hole SQLite leaves, closed by reading the models rather than a database.

    SQLite does not reflect CHECK constraints, so `compare_metadata` cannot see one vanish from the
    models, and every insert test here runs against the *migrated* schema -- which would still have
    it. Measured: deleting `CheckConstraint(_in("consent_state", CONSENT_STATES))` from the models
    left all 45 tests passing before this one existed. The next migration generated from those
    models would then have quietly dropped the constraint from the real database.
    """
    declared = {
        str(constraint.name)
        for table in Base.metadata.tables.values()
        for constraint in table.constraints
        if isinstance(constraint, sa.CheckConstraint)
    }
    assert declared == MODEL_CHECKS


def test_the_only_hashed_secret_is_the_parent_gates_pin() -> None:
    """`pin_hash` is not a counter-example to "no credential here": no provider offers a second,
    lighter check fifteen minutes into a session, so the parent gate is this product's own."""
    hashed = [
        f"{name}.{column}"
        for name, columns in SCHEMA.items()
        for column in sorted(columns)
        if column.endswith("_hash")
    ]
    assert hashed == ["gates.pin_hash"]


def test_a_parent_row_carries_no_privilege() -> None:
    """Privilege lives in `staff`, so the sign-up path cannot grant it by writing `parents`."""
    assert not SCHEMA["parents"] & {"role", "is_admin", "admin", "is_staff", "staff"}
    assert "role" in SCHEMA["staff"]


def test_staff_do_not_depend_on_having_a_parent_account() -> None:
    """A teammate who deletes their own family's account keeps their admin rights."""
    assert not list(Staff.__table__.foreign_keys)


@pytest.mark.parametrize("model", [Gate, GateSession])
def test_what_hangs_off_a_parent_goes_when_they_do(model: type) -> None:
    [foreign_key] = list(model.__table__.foreign_keys)
    assert foreign_key.column.table.name == "parents"
    assert foreign_key.ondelete == "CASCADE"


def test_the_status_set_is_the_briefs_and_keeps_deletion_resumable() -> None:
    """`deletion_requested` is what tells a resumed run that a deletion was already under way."""
    assert PARENT_STATUSES == ("active", "deletion_requested", "deleted")
    longest = max(len(value) for value in PARENT_STATUSES)
    assert Parent.__table__.c.status.type.length >= longest
    assert STAFF_ROLES == ("admin", "viewer")


def test_sessions_are_looked_up_by_the_parent_they_belong_to() -> None:
    """Closing a gate deletes a parent's sessions, on a table keyed by the session id."""
    [index] = list(Base.metadata.tables["gate_sessions"].indexes)
    assert [column.name for column in index.columns] == ["uid"]


@pytest.mark.parametrize(
    ("table", "child"),
    [
        ("gates", Gate(uid="u1", failed_attempts=0, gate_session_ttl_s=900)),
        ("gate_sessions", GateSession(sid="s1", uid="u1", expires_at=WHEN)),
    ],
)
def test_the_cascade_is_the_databases_and_not_the_orms(sqlite_engine, migrated, table, child):
    """Against the migrated schema, not `create_all`: the deployed database is the one that counts.

    Nothing maps a relationship between these tables, so the ORM does no cleanup of its own — what
    removes the child row is the foreign key the migration wrote.
    """
    engine = sqlite_engine(migrated)
    with Session(engine) as session:
        session.add(Parent(uid="u1", policy_version="2026-11-01", status="active", created_at=WHEN))
        session.commit()
        session.add(child)
        session.commit()
        count = sa.text(f"SELECT count(*) FROM {table}")
        assert session.execute(count).scalar() == 1
        parent = session.get(Parent, "u1")
        assert parent is not None
        session.delete(parent)
        session.commit()
        assert session.execute(count).scalar() == 0


# --- the child profile -------------------------------------------------------------------------


def test_a_child_is_swept_away_with_their_parent(sqlite_engine, sqlite_url: str) -> None:
    engine = sqlite_engine(sqlite_url)
    Base.metadata.create_all(engine)
    with Session(engine) as session:
        session.add(Parent(uid="p1", status="active", policy_version="v1", created_at=WHEN))
        session.commit()
        session.add(_child("c1", "p1"))
        session.add(Settings(child_id="c1", pages=6, target_words=[], avoid=[], read_aloud=False, store_narration=False, voice="warm"))
        session.commit()
        session.execute(sa.text("DELETE FROM parents WHERE uid = 'p1'"))
        session.commit()
        assert session.execute(sa.text("SELECT count(*) FROM children")).scalar() == 0
        assert session.execute(sa.text("SELECT count(*) FROM settings")).scalar() == 0


@pytest.mark.parametrize(
    ("column", "value"),
    [
        ("age_mode", "read_the_classics"),
        ("consent_state", "probably_fine"),
        ("age", "40"),
    ],
)
def test_the_childs_closed_sets_are_the_databases_rule(migrated: str, column: str, value: str) -> None:
    """A value outside one of these is not cosmetic: two of them decide whether a child's drawing
    may be processed at all, and the third picks the pipeline preset."""
    engine = sa.create_engine(migrated)
    row = {
        "child_id": "c1",
        "uid": "p1",
        "nickname": "",
        "avatar": "otter",
        "theme": "meadow",
        "age": 4,
        "age_mode": "learn_to_read",
        "consent_state": "pending_consent",
        "created_at": "2026-12-06 00:00:00",
    } | {column: value}
    names = ", ".join(row)
    placeholders = ", ".join(f":{name}" for name in row)
    with engine.begin() as connection:
        connection.execute(sa.text("INSERT INTO parents (uid, status, policy_version, created_at) VALUES ('p1', 'active', 'v1', '2026-12-06 00:00:00')"))
    with engine.begin() as connection, pytest.raises(sa.exc.IntegrityError):
        connection.execute(sa.text(f"INSERT INTO children ({names}) VALUES ({placeholders})"), row)
    engine.dispose()


def test_a_new_profile_cannot_default_its_way_to_consented(sqlite_engine, sqlite_url: str) -> None:
    """`consent_state` has no default anywhere. A row that arrives without it is refused, rather
    than quietly taking a value that decides whether a drawing may be processed."""
    engine = sqlite_engine(sqlite_url)
    Base.metadata.create_all(engine)
    with Session(engine) as session:
        session.add(Parent(uid="p1", status="active", policy_version="v1", created_at=WHEN))
        session.commit()
        session.add(Child(child_id="c1", uid="p1", avatar="otter", theme="meadow", age=4, age_mode="learn_to_read", created_at=WHEN))
        with pytest.raises(sa.exc.IntegrityError):
            session.commit()


def test_the_nickname_column_declares_the_briefs_24_character_cap() -> None:
    """Only the *declared* length. The database enforces it (an `IntegrityError` on SQLite, a
    `DataError` on Postgres); the API is what must truncate first, as the demo does, so that a long
    nickname is a clean answer and not a 500."""
    assert Child.__table__.c.nickname.type.length == 24


def test_no_other_table_can_hold_a_nickname() -> None:
    """The whole mitigation for storing a nickname at all is that it lives in exactly one row.

    Brief §1: it must never reach a consent record, a book, an object name, a prompt or a log. A
    second column anywhere would make the surviving consent record name a child forever.
    """
    elsewhere = [
        f"{table}.{column}"
        for table, columns in SCHEMA.items()
        if table != "children"
        for column in sorted(columns)
        if "nick" in column or "name" in column.replace("list_name", "")
    ]
    assert elsewhere == []


# --- settings ----------------------------------------------------------------------------------


def test_every_opt_in_starts_off() -> None:
    """Brief §6: `read_aloud` and `store_narration` mirror consent scopes, and consent is never
    assumed. A default of `True` on either would be the product opting a child in by omission."""
    assert Settings.__table__.c.read_aloud.default.arg is False
    assert Settings.__table__.c.store_narration.default.arg is False


def test_a_book_cannot_be_asked_for_with_no_pages(migrated: str) -> None:
    engine = sa.create_engine(migrated)
    with engine.begin() as connection:
        connection.execute(sa.text("INSERT INTO parents (uid, status, policy_version, created_at) VALUES ('p1', 'active', 'v1', '2026-12-06 00:00:00')"))
        connection.execute(sa.text("INSERT INTO children (child_id, uid, nickname, avatar, theme, age, age_mode, consent_state, created_at) VALUES ('c1', 'p1', '', 'otter', 'meadow', 4, 'learn_to_read', 'pending_consent', '2026-12-06 00:00:00')"))
    with engine.begin() as connection, pytest.raises(sa.exc.IntegrityError):
        connection.execute(sa.text("INSERT INTO settings (child_id, pages, target_words, avoid, read_aloud, store_narration, voice) VALUES ('c1', 0, '[]', '[]', 0, 0, 'warm')"))
    engine.dispose()


# --- consent -----------------------------------------------------------------------------------


def test_consent_survives_the_deletion_of_everything_it_refers_to(sqlite_engine, sqlite_url: str) -> None:
    """The sharpest test in this slice. Brief §6 puts `consents` outside the parent's subtree so
    that erasing a family does not erase the proof that consent was given -- which is the one
    thing COPPA asks us to be able to show afterwards. A cascade here would be the bug.

    The delete goes **through the ORM**, and that is not incidental. Written as
    `DELETE FROM parents`, this proved only what the *database* does: a
    `relationship(..., cascade="all, delete-orphan")` added later for convenience deletes the
    consent rows at flush time with no foreign key anywhere, and the raw-SQL version of this test
    passed while the record was gone. Measured, not supposed. `session.delete` is the path an
    application actually takes, so it is the path this takes.
    """
    engine = sqlite_engine(sqlite_url)
    Base.metadata.create_all(engine)
    with Session(engine) as session:
        session.add(Parent(uid="p1", status="active", policy_version="v1", created_at=WHEN))
        session.commit()
        session.add(_child("c1", "p1"))
        session.add(
            Consent(
                consent_id="k1",
                uid="p1",
                child_id="c1",
                scope="core_processing",
                state="granted",
                method="signed_form",
                actor_uid="p1",
                occurred_at=WHEN,
                policy_version="v1",
            )
        )
        session.commit()
        parent = session.get(Parent, "p1")
        assert parent is not None
        session.delete(parent)
        session.commit()
        # `children` reaching zero is the database's `ON DELETE CASCADE` doing its job; nothing in
        # the ORM knows these two tables are related.
        assert session.execute(sa.text("SELECT count(*) FROM children")).scalar() == 0
        assert session.execute(sa.text("SELECT count(*) FROM consents")).scalar() == 1


def test_consent_is_reachable_from_no_cascade() -> None:
    """The mechanism behind the test above, checked directly so that adding a foreign key fails
    here with a sentence rather than failing there with a count."""
    assert list(Consent.__table__.foreign_keys) == []


def test_no_orm_relationship_can_delete_a_consent_record() -> None:
    """A foreign key is not the only way to cascade a delete, and the other way leaves no trace.

    `test_consent_is_reachable_from_no_cascade` reads `__table__.foreign_keys`, which is the
    *database's* view. SQLAlchemy's ORM cascades independently of it: a
    `relationship(..., cascade="all, delete-orphan")` declared on `Parent` or `Child` would make
    `session.delete(parent)` issue DELETEs for the consent rows at flush time, with no foreign key
    anywhere and the migration still looking exactly as it does now. The survival test above is the
    other half of this guard and catches it too, but only because it was rewritten to delete
    through the ORM; written with raw SQL, as it first was, it passed while the record was gone.

    These models declare no relationship at all, which is the simplest way to be sure. This is what
    keeps that true the day someone adds one for convenience.
    """
    offenders = sorted(
        f"{mapper.class_.__name__}.{relation.key} -> {relation.mapper.class_.__name__}"
        for mapper in Base.registry.mappers
        for relation in mapper.relationships
        if Consent in (relation.mapper.class_, mapper.class_)
    )
    assert offenders == []


def test_a_consent_record_never_names_the_child() -> None:
    """It outlives the profile, so a nickname in it would identify a child by name forever."""
    assert "nickname" not in SCHEMA["consents"]


def test_the_record_carries_no_parent_tracking_data() -> None:
    """Brief §6 refuses IP address, device fingerprint and user agent: they are the parent's
    personal data, they are not needed to make the record mean anything, and keeping the record
    for years would mean keeping them for years."""
    unwanted = {"ip", "ip_address", "user_agent", "device", "fingerprint", "platform"}
    assert SCHEMA["consents"] & unwanted == set()


@pytest.mark.parametrize(("column", "value"), [("scope", "everything"), ("state", "maybe")])
def test_the_consent_closed_sets_are_the_databases_rule(migrated: str, column: str, value: str) -> None:
    engine = sa.create_engine(migrated)
    row = {
        "consent_id": "k1",
        "uid": "p1",
        "child_id": "c1",
        "scope": "core_processing",
        "state": "granted",
        "method": "signed_form",
        "actor_uid": "p1",
        "occurred_at": "2026-12-06 00:00:00",
        "policy_version": "v1",
    } | {column: value}
    names = ", ".join(row)
    placeholders = ", ".join(f":{name}" for name in row)
    with engine.begin() as connection, pytest.raises(sa.exc.IntegrityError):
        connection.execute(sa.text(f"INSERT INTO consents ({names}) VALUES ({placeholders})"), row)
    engine.dispose()


def test_the_request_path_can_find_the_latest_record_in_one_index(migrated: str) -> None:
    """Brief §6's gate asks one question per request: the latest record for this child and scope."""
    engine = sa.create_engine(migrated)
    indexes = {index["name"] for index in sa.inspect(engine).get_indexes("consents")}
    engine.dispose()
    assert "ix_consents_child_id_scope_occurred_at" in indexes


@pytest.mark.parametrize("withdrawal_first", [True, False])
def test_a_grant_and_a_withdrawal_at_the_same_time_resolve_to_withdrawn(
    seeded: sa.Engine, withdrawal_first: bool
) -> None:
    """The tie rule in `latest_consent`: equal `occurred_at` means withdrawn, whichever was
    written first and whatever the random `consent_id`s sort to. Both write orders, and ids chosen
    so that the withdrawal sorts both before and after the grant, so no accident of insertion or id
    order can make this pass."""
    grant = CONSENT_ROW | {"consent_id": "k-b", "state": "granted"}
    withdrawal = CONSENT_ROW | {"consent_id": "k-a" if withdrawal_first else "k-c", "state": "withdrawn"}
    with seeded.begin() as connection:
        for row in ([withdrawal, grant] if withdrawal_first else [grant, withdrawal]):
            _write(connection, "consents", row)
    with Session(seeded) as session:
        winner = session.scalars(latest_consent("c1", "core_processing")).one()
    assert winner.state == "withdrawn"


def test_a_later_grant_beats_an_earlier_withdrawal(seeded: sa.Engine) -> None:
    """The tie rule is only a tie rule: it must not make a withdrawal permanent."""
    with seeded.begin() as connection:
        _write(connection, "consents", CONSENT_ROW | {"consent_id": "k-1", "state": "withdrawn"})
        _write(
            connection,
            "consents",
            CONSENT_ROW | {"consent_id": "k-2", "state": "granted", "occurred_at": "2026-12-06 00:00:01"},
        )
    with Session(seeded) as session:
        assert session.scalars(latest_consent("c1", "core_processing")).one().state == "granted"


def _child(child_id: str, uid: str) -> Child:
    return Child(
        child_id=child_id,
        uid=uid,
        nickname="",
        avatar="otter",
        theme="meadow",
        age=4,
        age_mode="learn_to_read",
        consent_state="pending_consent",
        created_at=WHEN,
    )


# --- every legal value, against the schema that actually ships ---------------------------------
#
# The negative tests above write junk and expect a refusal. That proves a CHECK exists; it proves
# nothing about *which* values it allows. A migration whose list disagrees with the models -- a
# typo, a value renamed on one side -- passes every one of them. Measured: changing
# `'read_aloud_audio'` to `'read_aloud'` in the migration alone left the whole suite green, and on
# Postgres every read-aloud grant would then fail and roll back the §6 grant transaction.

PARENT_ROW = {
    "uid": "p1",
    "status": "active",
    "policy_version": "v1",
    "created_at": "2026-12-06 00:00:00",
}
CHILD_ROW = {
    "child_id": "c1",
    "uid": "p1",
    "nickname": "",
    "avatar": "otter",
    "theme": "meadow",
    "age": 4,
    "age_mode": "learn_to_read",
    "consent_state": "pending_consent",
    "created_at": "2026-12-06 00:00:00",
}
CONSENT_ROW = {
    "consent_id": "k1",
    "uid": "p1",
    "child_id": "c1",
    "scope": "core_processing",
    "state": "granted",
    "method": "signed_form",
    "actor_uid": "p1",
    "occurred_at": "2026-12-06 00:00:00",
    "policy_version": "v1",
}
SETTINGS_ROW = {
    "child_id": "c1",
    "pages": 6,
    "target_words": "[]",
    "avoid": "[]",
    "read_aloud": 0,
    "store_narration": 0,
    "voice": "warm",
}


def _write(connection: sa.Connection, table: str, row: dict[str, object]) -> None:
    names = ", ".join(row)
    placeholders = ", ".join(f":{name}" for name in row)
    connection.execute(sa.text(f"INSERT INTO {table} ({names}) VALUES ({placeholders})"), row)


@pytest.fixture
def seeded(migrated: str) -> Iterator[sa.Engine]:
    """A migrated database with one parent and one child, so a row under test has somewhere to go."""
    engine = sa.create_engine(migrated)
    with engine.begin() as connection:
        _write(connection, "parents", PARENT_ROW)
        _write(connection, "children", CHILD_ROW)
    yield engine
    engine.dispose()


@pytest.mark.parametrize("value", CONSENT_STATES)
def test_every_consent_state_the_models_name_is_accepted_by_the_migration(
    seeded: sa.Engine, value: str
) -> None:
    with seeded.begin() as connection:
        _write(connection, "children", CHILD_ROW | {"child_id": f"c-{value}", "consent_state": value})


@pytest.mark.parametrize("value", AGE_MODES)
def test_every_age_mode_the_models_name_is_accepted_by_the_migration(
    seeded: sa.Engine, value: str
) -> None:
    with seeded.begin() as connection:
        _write(connection, "children", CHILD_ROW | {"child_id": f"c-{value}", "age_mode": value})


@pytest.mark.parametrize("value", CONSENT_SCOPES)
def test_every_consent_scope_the_models_name_is_accepted_by_the_migration(
    seeded: sa.Engine, value: str
) -> None:
    """The one that was actually broken in the probe: a scope the models allow and the migration
    does not is a grant that cannot be recorded, which is a §6 transaction that rolls back."""
    with seeded.begin() as connection:
        _write(connection, "consents", CONSENT_ROW | {"consent_id": f"k-{value}", "scope": value})


@pytest.mark.parametrize("value", CONSENT_RECORD_STATES)
def test_every_consent_record_state_the_models_name_is_accepted_by_the_migration(
    seeded: sa.Engine, value: str
) -> None:
    with seeded.begin() as connection:
        _write(connection, "consents", CONSENT_ROW | {"consent_id": f"k-{value}", "state": value})


@pytest.mark.parametrize(("age", "allowed"), [(-1, False), (0, True), (18, True), (19, False)])
def test_both_sides_of_the_age_bound(seeded: sa.Engine, age: int, allowed: bool) -> None:
    """Both sides, because a test that only writes 40 survives widening the bound to 50."""
    row = CHILD_ROW | {"child_id": f"c{age}", "age": age}
    if allowed:
        with seeded.begin() as connection:
            _write(connection, "children", row)
        return
    with seeded.begin() as connection, pytest.raises(sa.exc.IntegrityError):
        _write(connection, "children", row)


@pytest.mark.parametrize(("pages", "allowed"), [(0, False), (1, True), (24, True), (25, False)])
def test_both_sides_of_the_page_bound(seeded: sa.Engine, pages: int, allowed: bool) -> None:
    row = SETTINGS_ROW | {"pages": pages}
    if allowed:
        with seeded.begin() as connection:
            _write(connection, "settings", row)
        return
    with seeded.begin() as connection, pytest.raises(sa.exc.IntegrityError):
        _write(connection, "settings", row)


def test_the_migration_gives_consent_state_no_default_either(seeded: sa.Engine) -> None:
    """The models have no default for it; this is the half that ships.

    Measured: adding `server_default="active"` to the migration alone left the suite green, and on
    Postgres every insert that omitted the column would then have started a child **consented**.
    The models-side test cannot see it, because it builds the schema with `create_all`.
    """
    row = {name: value for name, value in CHILD_ROW.items() if name != "consent_state"}
    with seeded.begin() as connection, pytest.raises(sa.exc.IntegrityError):
        _write(connection, "children", row | {"child_id": "c-nodefault"})


def test_a_json_column_refuses_a_null_and_never_reads_back_none(seeded: sa.Engine) -> None:
    """`nullable=False` on a plain `JSON` column does not mean what it looks like.

    Plain `JSON` encodes a Python `None` as the JSON document `null`, which is a perfectly good
    non-NULL value: measured, the column accepted it, stored `'null'` and read back `None` where
    the annotation promises `list[str]` -- and `default=list` does **not** rescue it. The first
    caller to iterate it raises `TypeError`. `JSON(none_as_null=True)` is what makes the NOT NULL
    bite, and the Python-side default then supplies the empty list.
    """
    with seeded.begin() as connection, pytest.raises(sa.exc.IntegrityError):
        connection.execute(
            sa.text(
                "INSERT INTO settings (child_id, pages, target_words, avoid, read_aloud, "
                "store_narration, voice) VALUES ('c1', 6, NULL, '[]', 0, 0, 'warm')"
            )
        )
    with Session(seeded) as session:
        session.add(
            Settings(
                child_id="c1",
                pages=6,
                target_words=None,
                avoid=None,
                read_aloud=False,
                store_narration=False,
                voice="warm",
            )
        )
        session.commit()
        stored = session.get(Settings, "c1")
        assert stored is not None
        assert stored.target_words == []
        assert stored.avoid == []
