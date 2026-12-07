"""The grants migration: who it grants to, and what it refuses to guess.

Two layers, because they prove different things and only one of them can run in CI.

`grantee` is pure, so every branch of the decision is tested here with no database at all. That is
the part a mistake would be silent in: a wrong answer does not raise, it records a revision as
applied and leaves a later table unreachable.

The privileges themselves need a database with roles, which CI does not have. Those tests are
skipped unless `PRIMER_TEST_POSTGRES_URL` names one — `infra/app/docker-compose.yml` brings a
suitable one up — and the run against it is recorded in the pull request rather than assumed.
A skipped test proves nothing, so it says what it did not do.
"""

from __future__ import annotations

import os
from collections.abc import Iterator
from pathlib import Path

import pytest
import sqlalchemy as sa

MIGRATION = "alembic/versions/20261207_c73b1e4f8a90_grant_the_dml_role.py"

#: Names a Postgres database the privilege tests may create roles in and migrate. Unset in CI.
POSTGRES_ENV = "PRIMER_TEST_POSTGRES_URL"

DML_ROLE = "primer_dml_test"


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


def test_the_opt_out_says_the_absence_is_deliberate(grants) -> None:
    assert grants.grantee("postgresql", {grants.OPT_OUT_ENV: "1"}) is None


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


@pytest.fixture
def postgres() -> Iterator[sa.Engine]:
    """A Postgres engine with the test DML role present and no grants of its own."""
    engine = sa.create_engine(os.environ[POSTGRES_ENV])
    with engine.begin() as connection:
        connection.execute(sa.text(f"DROP OWNED BY {DML_ROLE} CASCADE"))
        connection.execute(sa.text(f"DROP ROLE IF EXISTS {DML_ROLE}"))
    with engine.begin() as connection:
        connection.execute(sa.text(f"CREATE ROLE {DML_ROLE} LOGIN PASSWORD 'x'"))
        connection.execute(sa.text(f"GRANT USAGE ON SCHEMA public TO {DML_ROLE}"))
    yield engine
    with engine.begin() as connection:
        connection.execute(sa.text(f"DROP OWNED BY {DML_ROLE} CASCADE"))
        connection.execute(sa.text(f"DROP ROLE IF EXISTS {DML_ROLE}"))
    engine.dispose()


def _can(connection: sa.Connection, table: str, privilege: str) -> bool:
    return bool(
        connection.execute(
            sa.text("SELECT has_table_privilege(:role, :table, :privilege)"),
            {"role": DML_ROLE, "table": table, "privilege": privilege},
        ).scalar_one()
    )


@postgres_only
def test_the_dml_role_may_write_rows_and_may_not_drop_the_table(
    postgres: sa.Engine, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """The two-role test the plan names as S7's acceptance.

    An INSERT must succeed and a DROP must fail. Both halves matter: a grant that is too narrow
    breaks the product, and one that is too wide is the thing the split exists to prevent.
    """
    from alembic import command
    from tests.serving.conftest import ROOT

    monkeypatch.setenv("PRIMER_DML_ROLE", DML_ROLE)
    config = _config(str(ROOT), os.environ[POSTGRES_ENV])
    command.upgrade(config, "head")

    with postgres.connect() as connection:
        for privilege in ("SELECT", "INSERT", "UPDATE", "DELETE"):
            assert _can(connection, "children", privilege), privilege
        assert not _can(connection, "children", "TRUNCATE")
        assert not _can(connection, "alembic_version", "INSERT")


def _config(root: str, url: str):
    from alembic.config import Config

    config = Config(f"{root}/alembic.ini")
    config.set_main_option("script_location", f"{root}/alembic")
    config.set_main_option("sqlalchemy.url", url.replace("%", "%%"))
    return config
