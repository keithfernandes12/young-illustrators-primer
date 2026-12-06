"""What the app store's schema holds, and what it must never hold.

`docs/adrs/app-store-postgres-and-identity-platform.md` decided that Identity Platform is the only
place a parent credential exists and that the address lives there too. The guard is a pinned column
list per table rather than a list of forbidden words: a blacklist lets through every synonym nobody
thought of — `contact_address` is an address and `pwd` is a password — while a pinned list fails on
*any* new column until someone changes it deliberately, which is the review this rule deserves.
"""

from __future__ import annotations

import datetime as dt

import pytest
import sqlalchemy as sa
from sqlalchemy.orm import Session

from primer.serving.models import (
    PARENT_STATUSES,
    STAFF_ROLES,
    Base,
    Gate,
    GateSession,
    Parent,
    Staff,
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
}


def test_the_schema_is_exactly_what_this_slice_declares() -> None:
    actual = {name: {column.name for column in table.columns} for name, table in Base.metadata.tables.items()}
    assert actual == SCHEMA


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
