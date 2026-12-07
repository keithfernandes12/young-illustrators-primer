"""The grants migration: who it grants to, what it refuses to guess, and what the grants do.

Two layers, because they prove different things and only one of them can run in CI.

`grantee` is pure, so every branch of the decision is tested here with no database at all. That is
the part a mistake would be silent in: a wrong answer does not raise, it records a revision as
applied and leaves a later table unreachable.

The privileges themselves need a database with roles, which CI does not have. Those tests are
skipped unless `PRIMER_TEST_POSTGRES_URL` names one -- `infra/app/docker-compose.yml` brings a
suitable one up, and the URL must be of a role that may create databases and roles, for example
`postgresql+psycopg://primer:primer@127.0.0.1:5432/primer` (the compose superuser; use `127.0.0.1`,
because `localhost` can hang on Windows). A skipped test
proves nothing, so the run against a real Postgres is recorded in the pull request, and the tests
below are written to be re-run: each makes its own database and its own roles, with names that
cannot collide, and removes them afterwards. Nothing in the named database is touched.
"""

from __future__ import annotations

import os
import uuid
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import pytest
import sqlalchemy as sa
from alembic import command
from alembic.config import Config

MIGRATION = "alembic/versions/20261207_c73b1e4f8a90_grant_the_dml_role.py"
PREVIOUS_REVISION = "a41d7c9e52b8"
GRANTS_REVISION = "c73b1e4f8a90"
ROOT = Path(__file__).resolve().parents[2]

#: Names a Postgres the privilege tests may create databases and roles in. Unset in CI.
POSTGRES_ENV = "PRIMER_TEST_POSTGRES_URL"


@pytest.fixture(scope="module")
def grants(load_script):
    """The migration module, loaded by path: it is not importable as part of the package."""
    return load_script(MIGRATION, "primer_grants_migration")


def test_a_database_without_roles_grants_nothing(grants) -> None:
    """SQLite has no `GRANT`, so there is nothing to do -- and nothing to refuse either.

    This is what keeps the whole suite and CI on SQLite while the refusal below still protects
    the only database where the omission would matter.
    """
    assert grants.grantee("sqlite", {}) is None


def test_the_named_role_is_the_grantee(grants) -> None:
    assert grants.grantee("postgresql", {grants.ROLE_ENV: "yip-api@example.iam"}) == (
        "yip-api@example.iam"
    )


def test_surrounding_whitespace_does_not_make_a_role(grants) -> None:
    """A variable set to spaces is a variable somebody meant to set and did not."""
    with pytest.raises(RuntimeError, match=grants.ROLE_ENV):
        grants.grantee("postgresql", {grants.ROLE_ENV: "   "})


def test_a_blank_role_is_not_absorbed_by_the_opt_out(grants) -> None:
    """The opt-out says "no such role on purpose"; a blank role says the opposite."""
    with pytest.raises(RuntimeError, match="blank"):
        grants.grantee("postgresql", {grants.ROLE_ENV: "  ", grants.OPT_OUT_ENV: "1"})


def test_the_opt_out_says_the_absence_is_deliberate(grants) -> None:
    assert grants.grantee("postgresql", {grants.OPT_OUT_ENV: "1"}) is None
    assert grants.grantee("postgresql", {grants.ROLE_ENV: "", grants.OPT_OUT_ENV: "1"}) is None


def test_a_missing_role_is_an_error_and_not_a_no_op(grants) -> None:
    """The finding this migration is shaped by.

    Alembic records a revision as applied whether or not `upgrade()` did anything, so a no-op
    here would never run again: every later table would stay ungranted, and a `/healthz` canary
    touches no table as the DML role, so nothing would notice until the first real request.
    """
    with pytest.raises(RuntimeError) as raised:
        grants.grantee("postgresql", {})
    message = str(raised.value)
    assert grants.ROLE_ENV in message
    assert grants.OPT_OUT_ENV in message


def test_the_opt_out_must_be_exactly_one(grants) -> None:
    """`PRIMER_NO_DML_ROLE=0` is somebody turning it off, not somebody opting out."""
    with pytest.raises(RuntimeError):
        grants.grantee("postgresql", {grants.OPT_OUT_ENV: "0"})


def test_a_role_name_is_quoted_and_a_quote_in_it_is_doubled(grants) -> None:
    """The grantee reaches SQL as an identifier, and it contains `@` and `.` by construction."""
    assert grants._quoted("yip-api@example.iam") == '"yip-api@example.iam"'
    assert grants._quoted('odd"name') == '"odd""name"'


def test_the_migration_history_is_not_granted(grants) -> None:
    """`alembic_version` is excluded, which is why the grant is table by table and not blanket.

    A `GRANT ... ON ALL TABLES IN SCHEMA public` would hand the DML role the migration history.
    """
    assert "alembic_version" in grants.EXCLUDED


def test_the_privileges_are_named_rather_than_all(grants) -> None:
    """`ALL` also carries TRUNCATE, TRIGGER and REFERENCES, two of which undo the split."""
    assert grants.TABLE_PRIVILEGES == "SELECT, INSERT, UPDATE, DELETE"
    for forbidden in ("ALL", "TRUNCATE", "TRIGGER", "REFERENCES"):
        assert forbidden not in grants.TABLE_PRIVILEGES


# --- the privileges themselves, on a database that has roles -----------------------------

postgres_only = pytest.mark.skipif(
    not os.environ.get(POSTGRES_ENV),
    reason=f"{POSTGRES_ENV} is unset: these need a database with roles, which CI has none of",
)


@dataclass
class Cluster:
    """What one test is given: a database nobody else has, and the two roles that use it.

    `migrator` owns the database and is **not** a superuser, which is the shape of `yip-migrate`:
    a superuser would pass tests the real identity fails. `dml` is the request-serving role, named
    with an `@` and a `.` in it as `yip-api@<project>.iam` is, so quoting is exercised for real.
    """

    admin: sa.URL
    database: str
    migrator: str
    dml: str
    password: str = "x"

    def url(self, role: str) -> sa.URL:
        return self.admin.set(username=role, password=self.password, database=self.database)

    def engine(self, role: str) -> sa.Engine:
        return sa.create_engine(self.url(role))


@pytest.fixture
def cluster() -> Iterator[Cluster]:
    admin = sa.make_url(os.environ[POSTGRES_ENV])
    tag = uuid.uuid4().hex[:10]
    found = Cluster(
        admin=admin,
        database=f"grants_{tag}",
        migrator=f"migrator_{tag}",
        dml=f"api_{tag}@test.iam",
    )
    maintenance = sa.create_engine(admin, isolation_level="AUTOCOMMIT")
    try:
        with maintenance.connect() as connection:
            connection.execute(sa.text(f'CREATE ROLE "{found.migrator}" LOGIN PASSWORD \'x\''))
            connection.execute(sa.text(f'CREATE ROLE "{found.dml}" LOGIN PASSWORD \'x\''))
            connection.execute(
                sa.text(f'CREATE DATABASE "{found.database}" OWNER "{found.migrator}"')
            )
        yield found
    finally:
        with maintenance.connect() as connection:
            connection.execute(sa.text(f'DROP DATABASE IF EXISTS "{found.database}" WITH (FORCE)'))
            connection.execute(sa.text(f'DROP ROLE IF EXISTS "{found.dml}"'))
            connection.execute(sa.text(f'DROP ROLE IF EXISTS "{found.migrator}"'))
        maintenance.dispose()


def _config(url: sa.URL) -> Config:
    config = Config(str(ROOT / "alembic.ini"))
    config.set_main_option("script_location", str(ROOT / "alembic"))
    # A `%` has to be doubled to survive ConfigParser; a role named `x@y.iam` is encoded as `%40`.
    rendered = url.render_as_string(hide_password=False)
    config.set_main_option("sqlalchemy.url", rendered.replace("%", "%%"))
    return config


@pytest.fixture
def migrate(cluster: Cluster, monkeypatch: pytest.MonkeyPatch):
    """Run an Alembic command as the migrator, with the environment this test chose."""
    monkeypatch.delenv("PRIMER_DML_ROLE", raising=False)
    monkeypatch.delenv("PRIMER_NO_DML_ROLE", raising=False)

    def run(action: str, target: str, *, role: str | None = None, opt_out: bool = False) -> None:
        if role is not None:
            monkeypatch.setenv("PRIMER_DML_ROLE", role)
        if opt_out:
            monkeypatch.setenv("PRIMER_NO_DML_ROLE", "1")
        getattr(command, action)(_config(cluster.url(cluster.migrator)), target)

    return run


def _tables(cluster: Cluster) -> set[str]:
    engine = cluster.engine(cluster.migrator)
    with engine.connect() as connection:
        names = set(sa.inspect(connection).get_table_names())
    engine.dispose()
    return names


def _can(cluster: Cluster, table: str, privilege: str) -> bool:
    engine = cluster.engine(cluster.migrator)
    with engine.connect() as connection:
        answer = connection.execute(
            sa.text("SELECT has_table_privilege(:role, :table, :privilege)"),
            {"role": cluster.dml, "table": table, "privilege": privilege},
        ).scalar_one()
    engine.dispose()
    return bool(answer)


PARENT = {"uid": "p1", "status": "active", "policy_version": "v1"}
INSERT_PARENT = (
    "INSERT INTO parents (uid, status, policy_version, created_at) "
    "VALUES (:uid, :status, :policy_version, now())"
)


@postgres_only
def test_the_dml_role_may_write_rows_and_may_not_drop_the_table(
    cluster: Cluster, migrate
) -> None:
    """The two-role test the plan names as S7's acceptance: an INSERT works and a DROP does not.

    Both halves matter. A grant that is too narrow breaks the product, and one that is too wide is
    the thing the split exists to prevent -- and `has_table_privilege` cannot see `DROP`, which is
    an ownership right and not a privilege, so the only honest test of it is to try.
    """
    migrate("upgrade", "head", role=cluster.dml)

    engine = cluster.engine(cluster.dml)
    with engine.begin() as connection:
        connection.execute(sa.text(INSERT_PARENT), PARENT)
        assert connection.execute(sa.text("SELECT count(*) FROM parents")).scalar_one() == 1
        connection.execute(sa.text("UPDATE parents SET status = 'active'"))
        connection.execute(sa.text("DELETE FROM parents"))
    for statement in ("DROP TABLE parents", "TRUNCATE parents", "ALTER TABLE parents ADD x int"):
        with pytest.raises(sa.exc.ProgrammingError), engine.begin() as connection:
            connection.execute(sa.text(statement))
    engine.dispose()


@postgres_only
def test_the_dml_role_cannot_touch_the_migration_history(cluster: Cluster, migrate) -> None:
    migrate("upgrade", "head", role=cluster.dml)

    engine = cluster.engine(cluster.dml)
    for statement in (
        "SELECT * FROM alembic_version",
        "UPDATE alembic_version SET version_num = 'x'",
    ):
        with pytest.raises(sa.exc.ProgrammingError), engine.begin() as connection:
            connection.execute(sa.text(statement))
    engine.dispose()
    for privilege in ("TRUNCATE", "REFERENCES", "TRIGGER"):
        assert not _can(cluster, "parents", privilege), privilege


@postgres_only
def test_a_table_created_later_is_reachable_without_a_new_grant(
    cluster: Cluster, migrate
) -> None:
    """What proves the default privileges, as opposed to the explicit ones.

    The table is created after the migration, by the migrator, and has a serial column, so the
    INSERT also needs `USAGE` on a sequence that did not exist when the migration ran.
    """
    migrate("upgrade", "head", role=cluster.dml)

    migrator = cluster.engine(cluster.migrator)
    with migrator.begin() as connection:
        connection.execute(sa.text("CREATE TABLE later (id serial PRIMARY KEY, note text)"))
    migrator.dispose()

    engine = cluster.engine(cluster.dml)
    with engine.begin() as connection:
        connection.execute(sa.text("INSERT INTO later (note) VALUES ('hello')"))
        assert connection.execute(sa.text("SELECT count(*) FROM later")).scalar_one() == 1
    engine.dispose()
    assert not _can(cluster, "later", "TRUNCATE")


@postgres_only
def test_the_session_tables_are_reachable_by_the_dml_role(cluster: Cluster, migrate) -> None:
    """`auth_sessions` and `gate_sessions` are made by a migration that runs *after* the grants.

    The per-table `GRANT` loop never saw `auth_sessions`; only the default privileges reach it, so
    this is the real-table proof of them. If they did not apply, every sign-in would fail with
    "permission denied" in production and SQLite CI could not say so.
    """
    migrate("upgrade", "head", role=cluster.dml)

    engine = cluster.engine(cluster.dml)
    with engine.begin() as connection:
        connection.execute(sa.text(INSERT_PARENT), PARENT)
        connection.execute(
            sa.text(
                "INSERT INTO auth_sessions (sid_hash, uid, created_at, expires_at) "
                "VALUES (:h, 'p1', now(), now() + interval '1 hour')"
            ),
            {"h": "a" * 64},
        )
        connection.execute(
            sa.text(
                "INSERT INTO gate_sessions (sid_hash, uid, expires_at) "
                "VALUES (:h, 'p1', now() + interval '1 hour')"
            ),
            {"h": "b" * 64},
        )
        for table in ("auth_sessions", "gate_sessions"):
            assert connection.execute(sa.text(f"SELECT count(*) FROM {table}")).scalar_one() == 1
            connection.execute(sa.text(f"UPDATE {table} SET uid = uid"))
            connection.execute(sa.text(f"DELETE FROM {table}"))
    with pytest.raises(sa.exc.ProgrammingError), engine.begin() as connection:
        connection.execute(sa.text("TRUNCATE auth_sessions"))
    engine.dispose()


@postgres_only
def test_a_sequence_that_already_exists_is_granted(cluster: Cluster, migrate) -> None:
    """The existing-object half of the sequence rule, which the defaults cannot reach."""
    migrate("upgrade", PREVIOUS_REVISION)
    migrator = cluster.engine(cluster.migrator)
    with migrator.begin() as connection:
        connection.execute(sa.text("CREATE SEQUENCE before_the_grants"))
    migrator.dispose()

    migrate("upgrade", "head", role=cluster.dml)

    engine = cluster.engine(cluster.dml)
    with engine.begin() as connection:
        assert connection.execute(sa.text("SELECT nextval('before_the_grants')")).scalar_one() == 1
    engine.dispose()


@postgres_only
def test_a_missing_role_refuses_and_leaves_nothing_behind(cluster: Cluster, migrate) -> None:
    """Neither variable set: the migration fails, and there is no half-migrated database.

    Alembic records a revision as applied whether or not it did anything, so the refusal has to
    leave **no** `alembic_version` row -- otherwise the next run would skip the migration and the
    deployment that forgot the variable would be marked done for good.
    """
    with pytest.raises(RuntimeError, match="PRIMER_DML_ROLE"):
        migrate("upgrade", "head")

    assert _tables(cluster) == set()


@postgres_only
def test_the_opt_out_is_a_recorded_no_op(cluster: Cluster, migrate) -> None:
    migrate("upgrade", GRANTS_REVISION, opt_out=True)

    migrator = cluster.engine(cluster.migrator)
    with migrator.connect() as connection:
        version = connection.execute(sa.text("SELECT version_num FROM alembic_version")).scalar_one()
    migrator.dispose()
    assert version == GRANTS_REVISION
    assert not _can(cluster, "parents", "SELECT")


@postgres_only
def test_a_downgrade_takes_the_rights_away_and_the_defaults_with_them(
    cluster: Cluster, migrate
) -> None:
    migrate("upgrade", "head", role=cluster.dml)
    assert _can(cluster, "parents", "INSERT")

    migrate("downgrade", PREVIOUS_REVISION, role=cluster.dml)
    assert not _can(cluster, "parents", "SELECT")

    migrator = cluster.engine(cluster.migrator)
    with migrator.begin() as connection:
        connection.execute(sa.text("CREATE TABLE after_downgrade (id int)"))
    migrator.dispose()
    assert not _can(cluster, "after_downgrade", "SELECT")


@postgres_only
def test_a_hostile_role_name_is_an_identifier_and_nothing_else(cluster: Cluster, migrate) -> None:
    """The role comes from the environment, so it must not be able to carry a statement."""
    with pytest.raises(sa.exc.ProgrammingError, match="does not exist"):
        migrate("upgrade", "head", role='x"; DROP TABLE parents; --')

    assert _tables(cluster) == set()


@postgres_only
def test_offline_mode_is_refused_where_a_role_is_named(
    cluster: Cluster, migrate, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`--sql` has no tables to enumerate; it says so, and does not crash inside the inspector."""
    migrate("upgrade", PREVIOUS_REVISION)
    monkeypatch.setenv("PRIMER_DML_ROLE", cluster.dml)

    with pytest.raises(RuntimeError, match="--sql"):
        command.upgrade(
            _config(cluster.url(cluster.migrator)), f"{PREVIOUS_REVISION}:head", sql=True
        )
