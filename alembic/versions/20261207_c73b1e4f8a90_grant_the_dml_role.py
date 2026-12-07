"""Grant the request-serving role its rights, and set the defaults for every later table

The migration whose subject is a **role** rather than a table. `app-database`'s 2026-12-07 decision
splits the two database identities: `yip-migrate` holds DDL and runs this migration, and the
request-serving identity (`yip-api`) holds DML only, so the service answering a child's page
request cannot drop a table.

**Why a migration and not the runbook.** `docs/runbooks/app-database-identities.md` does the
one-time split by hand as `postgres`, because a migration cannot grant itself privileges it does
not have. Everything that has to happen again for *every future table* belongs here instead: a
step in a runbook is remembered, and a step in a migration is executed and testable.

**Why it refuses rather than skipping.** `PRIMER_DML_ROLE` names the grantee, and Alembic records
a revision as applied whether or not `upgrade()` did anything. A no-op on a missing variable would
therefore be permanent: the deployment that forgot it would mark this done, never run it again,
leave every later table ungranted, and say nothing -- and a `/healthz` canary touches no table as
the DML role, so the smoke test passes too. The first real request after the deploy is where it
would surface. So an unset variable is an error, and `PRIMER_NO_DML_ROLE=1` is how a caller says
the absence is deliberate.

**What it does on a database with no roles.** SQLite has no `GRANT`, so there is nothing to do and
nothing to refuse: this migration is a recorded no-op there, which is what keeps the suite and CI
on SQLite. The refusal is a Postgres rule, where roles exist and the omission is a real mistake.

**Both halves, because default privileges only reach what is created after them.** The grants are
made on the tables that exist *and* set as defaults for the ones that do not. Doing one without
the other is the trap: defaults alone leave today's tables unreachable, and grants alone leave
tomorrow's.

**`alembic_version` is excluded on purpose.** A blanket `GRANT ... ON ALL TABLES IN SCHEMA public`
would include it, and the DML role has no business writing the migration history. The grant is
made table by table for that one reason.

**Every table must be created by `yip-migrate`.** `GRANT` by a role that does not own the table,
and has no grant option, raises only a *warning* in Postgres: the migration would be recorded as
applied having granted nothing on that table. Alembic creates every table here, so the migrator
owns them all, and the runbook's database has none yet; a table made by hand as `postgres` or as
`yip-api` is outside this migration and is the way to break it (review N2, not demonstrated).

**It grants every table the same rights, on purpose.** That includes `deletions` and `consents`,
which are append-only by design: the schema does not enforce that, so the serving role can
`UPDATE` or `DELETE` them. Tightening it (`SELECT, INSERT` only on those two) is owned by KAN-217
and KAN-221, not decided here (review N1).

**No `FOR ROLE`.** `ALTER DEFAULT PRIVILEGES` with no `FOR ROLE` applies to the role executing it,
which is `yip-migrate` -- exactly the role whose future `CREATE TABLE`s need covering. The `FOR
ROLE` form would need the executor to be a member of that role, which on Cloud SQL means granting
the role to `postgres` first. Avoided rather than solved.

Revision ID: c73b1e4f8a90
Revises: a41d7c9e52b8
Created: 2026-12-07 12:08:44.713902
"""

from __future__ import annotations

import os
from collections.abc import Mapping, Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "c73b1e4f8a90"
down_revision: str | None = "a41d7c9e52b8"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

#: Names the role that serves requests. Set by the deployed migration job; unset everywhere else.
ROLE_ENV = "PRIMER_DML_ROLE"

#: Says that the absence of `PRIMER_DML_ROLE` is deliberate. A developer migrating a compose
#: database sets it by hand; CI migrates SQLite, where there is nothing to grant, so it needs none.
OPT_OUT_ENV = "PRIMER_NO_DML_ROLE"

#: What the request-serving role may do to a row. Not `ALL`: that also carries `TRUNCATE`,
#: `TRIGGER` and `REFERENCES`, and two of those undo the point of the split.
TABLE_PRIVILEGES = "SELECT, INSERT, UPDATE, DELETE"

#: Sequences are not covered by privileges `ON TABLES`, so they are named separately. Nothing uses
#: an identity column today, which is exactly why this is here before something does.
SEQUENCE_PRIVILEGES = "USAGE, SELECT"

#: The migration history. The DML role must not be able to write it.
EXCLUDED = frozenset({"alembic_version"})


def grantee(dialect: str, environ: Mapping[str, str]) -> str | None:
    """The role to grant to, or None when there is nothing to grant.

    Pure, and public, so that every branch can be tested without a database: the decision is the
    part worth proving, and the part a reviewer should be able to read in one place.

    * A dialect without roles (SQLite) → None. Nothing to grant and nothing to get wrong.
    * `PRIMER_DML_ROLE` set → that role.
    * Unset, with `PRIMER_NO_DML_ROLE=1` → None, deliberately.
    * Unset, without the opt-out → **raises**. See the module docstring: a silent no-op here is
      recorded as applied and never runs again.
    """
    if dialect != "postgresql":
        return None
    raw = environ.get(ROLE_ENV, "")
    role = raw.strip()
    if role:
        return role
    if raw and environ.get(OPT_OUT_ENV, "").strip() == "1":
        # Set, but to spaces: somebody meant to name a role and did not. The opt-out must not
        # quietly absorb that, because it is the opposite of "this database has no such role".
        raise RuntimeError(
            f"{ROLE_ENV} is set but blank. Name the role, or unset it and set {OPT_OUT_ENV}=1."
        )
    if environ.get(OPT_OUT_ENV, "").strip() == "1":
        return None
    raise RuntimeError(
        f"{ROLE_ENV} is not set, so this migration does not know which role serves requests. "
        "Alembic would record it as applied even though it granted nothing, and every table "
        "created afterwards would be unreachable by the application -- which surfaces as the "
        "first real request failing after a deployment that looked clean. Set "
        f"{ROLE_ENV} to the database user of the request-serving service account (for example "
        "'yip-api@young-illustrators-primer.iam'), or set "
        f"{OPT_OUT_ENV}=1 to say that this database has no such role on purpose."
    )


def _role() -> str | None:
    """`grantee`, asked about the database this migration is running against.

    The dialect comes from the migration context and not from the connection, because offline
    mode (`alembic upgrade head --sql`) has no connection to ask.
    """
    return grantee(op.get_context().dialect.name, os.environ)


def _refuse_offline() -> None:
    """`--sql` cannot enumerate the tables that exist, so it cannot make the grants.

    Emitting `GRANT ... ON ALL TABLES` instead would hand the DML role `alembic_version`, which is
    the one thing this migration is written not to do. So offline mode is refused where there is a
    role to grant to, with a message that says why, rather than failing inside the inspector with
    a `NoInspectionAvailable` that points at the wrong thing.
    """
    if op.get_context().as_sql:
        raise RuntimeError(
            "The grants migration cannot be rendered with --sql: it reads the tables that exist "
            "in order to grant on each one and leave out alembic_version. Run it online, or set "
            f"{OPT_OUT_ENV}=1 to render a database that has no request-serving role."
        )


def _quoted(role: str) -> str:
    """A role name with `@` and `.` in it has to be quoted, and a quote in it has to be doubled."""
    return '"' + role.replace('"', '""') + '"'


def _tables() -> list[str]:
    inspector = sa.inspect(op.get_bind())
    return sorted(set(inspector.get_table_names()) - EXCLUDED)


def _sequences() -> list[str]:
    inspector = sa.inspect(op.get_bind())
    return sorted(inspector.get_sequence_names())


def upgrade() -> None:
    role = _role()
    if role is None:
        return
    _refuse_offline()
    grantee = _quoted(role)
    for table in _tables():
        op.execute(f'GRANT {TABLE_PRIVILEGES} ON TABLE "{table}" TO {grantee}')
    for sequence in _sequences():
        op.execute(f'GRANT {SEQUENCE_PRIVILEGES} ON SEQUENCE "{sequence}" TO {grantee}')
    # Everything created after this point, by the role running this migration.
    op.execute(
        f"ALTER DEFAULT PRIVILEGES IN SCHEMA public GRANT {TABLE_PRIVILEGES} ON TABLES "
        f"TO {grantee}"
    )
    op.execute(
        f"ALTER DEFAULT PRIVILEGES IN SCHEMA public GRANT {SEQUENCE_PRIVILEGES} ON SEQUENCES "
        f"TO {grantee}"
    )


def downgrade() -> None:
    role = _role()
    if role is None:
        return
    _refuse_offline()
    grantee = _quoted(role)
    # The defaults first: a later `CREATE TABLE` must not keep granting after this is reversed.
    op.execute(
        f"ALTER DEFAULT PRIVILEGES IN SCHEMA public REVOKE {SEQUENCE_PRIVILEGES} ON SEQUENCES "
        f"FROM {grantee}"
    )
    op.execute(
        f"ALTER DEFAULT PRIVILEGES IN SCHEMA public REVOKE {TABLE_PRIVILEGES} ON TABLES "
        f"FROM {grantee}"
    )
    for sequence in _sequences():
        op.execute(f'REVOKE {SEQUENCE_PRIVILEGES} ON SEQUENCE "{sequence}" FROM {grantee}')
    for table in _tables():
        op.execute(f'REVOKE {TABLE_PRIVILEGES} ON TABLE "{table}" FROM {grantee}')
