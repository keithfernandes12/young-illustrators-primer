"""The migrations apply, reverse, and leave exactly the schema the models describe.

The drift test is the one that matters. A migration and a model file are two statements of the same
schema, and the way they fail is that someone edits the models and ships without a migration: the
rest of the suite passes against `Base.metadata.create_all`, and the deployed database is the one
that is wrong. Here the schema under test is built by Alembic alone and compared with the models by
Alembic's own comparator — the same one `--autogenerate` uses, so "no differences" means
"autogenerate would write an empty migration", which is the real question.

Comparing by hand is what this did first, and it read stronger than it was: column names,
nullability and primary keys only. A migration that narrowed a column, dropped an index, dropped a
CHECK constraint or created a table the models never declared passed all of it.
"""

from __future__ import annotations

import ast
import re
from collections.abc import Callable
from pathlib import Path

import pytest
import sqlalchemy as sa
from alembic import command
from alembic.autogenerate import compare_metadata
from alembic.config import Config
from alembic.migration import MigrationContext
from alembic.script import ScriptDirectory

from primer.serving.models import (
    AGE_MODES,
    BOOK_REVIEW_STATES,
    BOOK_STATUSES,
    CONSENT_RECORD_STATES,
    CONSENT_SCOPES,
    CONSENT_STATES,
    DELETION_REASONS,
    DRAWING_STATUSES,
    PARENT_STATUSES,
    RETAINED_TABLES,
    STAFF_ROLES,
    Base,
)

ROOT = Path(__file__).resolve().parents[2]


def test_there_is_exactly_one_head(alembic_config: Callable[[str], Config]) -> None:
    """Two heads mean two people added a migration without reading each other's."""
    assert len(ScriptDirectory.from_config(alembic_config("sqlite://")).get_heads()) == 1


def test_the_migrated_schema_matches_the_models(migrated: str) -> None:
    """Alembic's own comparator: a difference here is a migration someone did not write."""
    engine = sa.create_engine(migrated)
    with engine.connect() as connection:
        context = MigrationContext.configure(
            connection,
            opts={"compare_type": True, "compare_server_default": True, "target_metadata": Base.metadata},
        )
        differences = compare_metadata(context, Base.metadata)
    engine.dispose()
    assert differences == [], f"the models and the migrations disagree: {differences}"


def test_upgrade_creates_the_models_tables_and_nothing_else(migrated: str) -> None:
    engine = sa.create_engine(migrated)
    tables = set(sa.inspect(engine).get_table_names())
    engine.dispose()
    # `alembic_version` is Alembic's own bookkeeping, not part of the schema under test.
    assert tables - {"alembic_version"} == set(Base.metadata.tables)


def test_downgrade_removes_everything_it_made_except_what_must_outlive_it(
    sqlite_url: str, alembic_config: Callable[[str], Config]
) -> None:
    """Everything goes but `RETAINED_TABLES`, which is the owner's decision of 2026-12-06.

    This test used to assert that nothing at all remained, and that was the finding: a downgrade is
    sold as the reversible direction, and it was the one command that could irreversibly destroy
    the proof that consent was given.
    """
    cfg = alembic_config(sqlite_url)
    command.upgrade(cfg, "head")
    command.downgrade(cfg, "base")
    engine = sa.create_engine(sqlite_url)
    remaining = set(sa.inspect(engine).get_table_names()) - {"alembic_version"}
    engine.dispose()
    assert remaining == set(RETAINED_TABLES)


def test_a_consent_record_survives_a_downgrade_and_the_upgrade_after_it(
    sqlite_url: str, alembic_config: Callable[[str], Config]
) -> None:
    """The whole point, end to end: the row is still readable with no schema left around it.

    The second half matters as much as the first. A table that survives a downgrade is still there
    on the way back up, so `upgrade()` has to tolerate finding it -- and if it did not, the
    exemption would turn every re-upgrade into a crash instead of a lost record.
    """
    cfg = alembic_config(sqlite_url)
    command.upgrade(cfg, "head")
    engine = sa.create_engine(sqlite_url)
    with engine.begin() as connection:
        connection.execute(
            sa.text(
                "INSERT INTO consents (consent_id, uid, child_id, scope, state, method, "
                "actor_uid, occurred_at, policy_version) VALUES ('k1','p1','c1',"
                "'core_processing','granted','signed_form','p1','2026-12-06 00:00:00','v1')"
            )
        )

    command.downgrade(cfg, "base")
    with engine.connect() as connection:
        assert connection.execute(sa.text("SELECT count(*) FROM consents")).scalar() == 1

    command.upgrade(cfg, "head")
    with engine.connect() as connection:
        assert connection.execute(sa.text("SELECT count(*) FROM consents")).scalar() == 1
        # The index is not dropped on the way down, so nothing has to rebuild it on the way up.
        assert "ix_consents_child_id_scope_occurred_at" in {
            index["name"] for index in sa.inspect(engine).get_indexes("consents")
        }
    engine.dispose()


def test_an_unrecognised_consents_table_stops_the_upgrade(
    sqlite_url: str, alembic_config: Callable[[str], Config]
) -> None:
    """Tolerating an existing table must not mean trusting it.

    Skipping silently would let the upgrade run against a schema this migration did not create,
    and the rest of it would then be built around columns nobody checked.
    """
    engine = sa.create_engine(sqlite_url)
    with engine.begin() as connection:
        connection.execute(
            sa.text("CREATE TABLE consents (consent_id TEXT PRIMARY KEY, something_else TEXT)")
        )
    engine.dispose()
    with pytest.raises(RuntimeError, match="RETAINED_TABLES"):
        command.upgrade(alembic_config(sqlite_url), "head")
    # SQLite has no transactional DDL, so a refusal that came after `children` and `settings` were
    # created would leave them behind and the retry would die on "table children already exists".
    engine = sa.create_engine(sqlite_url)
    left = set(sa.inspect(engine).get_table_names())
    engine.dispose()
    assert not {"children", "settings"} & left, f"the refusal left tables behind: {left}"


def test_a_ledger_entry_survives_a_downgrade_and_the_upgrade_after_it(
    sqlite_url: str, alembic_config: Callable[[str], Config]
) -> None:
    """`deletions` is the second retained table, and it needs its own proof rather than S2a's.

    The ledger is the only record that something was removed. A freeze that honours deletions
    reads `content_hash` from here, so losing this table silently re-admits a contribution a
    parent asked us to forget -- which is the failure a downgrade must not be able to cause.
    """
    cfg = alembic_config(sqlite_url)
    command.upgrade(cfg, "head")
    engine = sa.create_engine(sqlite_url)
    with engine.begin() as connection:
        connection.execute(
            sa.text(
                "INSERT INTO deletions (entry_id, record_id, content_hash, deleted_at, reason) "
                "VALUES ('x1','d1','" + "a" * 64 + "','2026-12-07 00:00:00','parent_delete')"
            )
        )

    command.downgrade(cfg, "base")
    with engine.connect() as connection:
        assert connection.execute(sa.text("SELECT count(*) FROM deletions")).scalar() == 1

    command.upgrade(cfg, "head")
    with engine.connect() as connection:
        assert connection.execute(sa.text("SELECT count(*) FROM deletions")).scalar() == 1
        # Not dropped on the way down, so nothing has to rebuild it on the way up.
        assert "ix_deletions_content_hash" in {
            index["name"] for index in sa.inspect(engine).get_indexes("deletions")
        }
    engine.dispose()


def test_an_unrecognised_deletions_table_stops_the_upgrade(
    sqlite_url: str, alembic_config: Callable[[str], Config]
) -> None:
    """The same refusal as S2a's, asked again because S2b has its own guard and its own order.

    The ordering is the part worth testing twice: the check runs before any DDL, so a refusal
    cannot leave `drawings` or `books` behind for the retry to die on.
    """
    engine = sa.create_engine(sqlite_url)
    engine.dispose()
    cfg = alembic_config(sqlite_url)
    command.upgrade(cfg, "cbf48deb29ff")
    engine = sa.create_engine(sqlite_url)
    with engine.begin() as connection:
        connection.execute(
            sa.text("CREATE TABLE deletions (entry_id TEXT PRIMARY KEY, something_else TEXT)")
        )
    engine.dispose()
    with pytest.raises(RuntimeError, match="RETAINED_TABLES"):
        command.upgrade(alembic_config(sqlite_url), "head")
    engine = sa.create_engine(sqlite_url)
    left = set(sa.inspect(engine).get_table_names())
    engine.dispose()
    assert not {"drawings", "books", "pages", "words"} & left, (
        f"the refusal left tables behind: {left}"
    )


def _columns(url: str, table: str) -> set[str]:
    engine = sa.create_engine(url)
    names = {column["name"] for column in sa.inspect(engine).get_columns(table)}
    engine.dispose()
    return names


def test_the_session_migration_deletes_plaintext_gate_rows(
    sqlite_url: str, alembic_config: Callable[[str], Config]
) -> None:
    """A plaintext session id cannot be read as a digest of itself, so the rows must not survive.

    Kept rows would key on a value no incoming token can ever hash to: a gate nobody can walk
    through and nobody can close. Mutating the migration to keep them must fail here.
    """
    config = alembic_config(sqlite_url)
    command.upgrade(config, "c73b1e4f8a90")
    engine = sa.create_engine(sqlite_url)
    with engine.begin() as connection:
        connection.execute(
            sa.text(
                "INSERT INTO parents (uid, status, policy_version, created_at) "
                "VALUES ('p1', 'active', 'v1', '2026-12-07 00:00:00')"
            )
        )
        connection.execute(
            sa.text(
                "INSERT INTO gate_sessions (sid, uid, expires_at) "
                "VALUES ('plaintext-session-id', 'p1', '2026-12-08 00:00:00')"
            )
        )
    engine.dispose()

    command.upgrade(config, "head")

    engine = sa.create_engine(sqlite_url)
    with engine.connect() as connection:
        assert connection.execute(sa.text("SELECT count(*) FROM gate_sessions")).scalar_one() == 0
    engine.dispose()
    assert "sid_hash" in _columns(sqlite_url, "gate_sessions")
    assert "sid" not in _columns(sqlite_url, "gate_sessions")


def test_the_session_migration_downgrades_one_step(
    sqlite_url: str, alembic_config: Callable[[str], Config]
) -> None:
    """The rename goes back and the new table goes away. The head-to-base downgrade cannot see this.

    An earlier migration drops `gate_sessions` whatever its columns are called, so only a
    one-step downgrade proves this migration put the old column back.
    """
    config = alembic_config(sqlite_url)
    command.upgrade(config, "head")
    engine = sa.create_engine(sqlite_url)
    with engine.begin() as connection:
        connection.execute(
            sa.text(
                "INSERT INTO parents (uid, status, policy_version, created_at) "
                "VALUES ('p1', 'active', 'v1', '2026-12-07 00:00:00')"
            )
        )
        connection.execute(
            sa.text(
                "INSERT INTO gate_sessions (sid_hash, uid, expires_at) "
                f"VALUES ('{'a' * 64}', 'p1', '2026-12-08 00:00:00')"
            )
        )
    engine.dispose()

    command.downgrade(config, "c73b1e4f8a90")

    # A digest is not a token: left in a `sid` column the old code could never match it.
    engine = sa.create_engine(sqlite_url)
    with engine.connect() as connection:
        assert connection.execute(sa.text("SELECT count(*) FROM gate_sessions")).scalar_one() == 0
    engine.dispose()
    assert _columns(sqlite_url, "gate_sessions") == {"sid", "uid", "expires_at"}
    engine = sa.create_engine(sqlite_url)
    assert "auth_sessions" not in sa.inspect(engine).get_table_names()
    engine.dispose()


def test_the_foreign_keys_cascade(migrated: str) -> None:
    """A migration that forgot ON DELETE CASCADE would orphan a gate when a family leaves."""
    engine = sa.create_engine(migrated)
    inspector = sa.inspect(engine)
    for table in ("gates", "gate_sessions", "auth_sessions"):
        [key] = inspector.get_foreign_keys(table)
        assert key["referred_table"] == "parents", table
        assert key["options"].get("ondelete") == "CASCADE", table
    engine.dispose()


@pytest.mark.parametrize(
    ("table", "column", "value"),
    [("parents", "status", "banana"), ("staff", "role", "superuser")],
)
def test_the_closed_sets_are_the_databases_rule(migrated: str, table: str, column: str, value: str) -> None:
    """Against the migrated schema, because a CHECK constraint only in the models ships nothing.

    SQLite does not reflect CHECK constraints, so the comparator above cannot see one go missing.
    Writing a forbidden value and being refused can.
    """
    engine = sa.create_engine(migrated)
    row = {
        "parents": {"uid": "u1", "policy_version": "p", "created_at": "2026-12-06 00:00:00"},
        "staff": {"uid": "u1", "added_at": "2026-12-06 00:00:00"},
    }[table] | {column: value}
    names = ", ".join(row)
    placeholders = ", ".join(f":{name}" for name in row)
    with engine.begin() as connection, pytest.raises(sa.exc.IntegrityError):
        connection.execute(sa.text(f"INSERT INTO {table} ({names}) VALUES ({placeholders})"), row)
    engine.dispose()


@pytest.mark.parametrize(
    ("table", "column", "values"),
    [
        ("parents", "status", PARENT_STATUSES),
        ("staff", "role", STAFF_ROLES),
        ("children", "age_mode", AGE_MODES),
        ("children", "consent_state", CONSENT_STATES),
        ("consents", "scope", CONSENT_SCOPES),
        ("consents", "state", CONSENT_RECORD_STATES),
        ("drawings", "status", DRAWING_STATUSES),
        ("books", "status", BOOK_STATUSES),
        ("books", "review_state", BOOK_REVIEW_STATES),
        ("deletions", "reason", DELETION_REASONS),
    ],
)
def test_each_closed_set_in_the_migration_is_exactly_the_models(
    migrated: str, table: str, column: str, values: tuple[str, ...]
) -> None:
    """The migrated CHECK admits these values and no others.

    Writing one junk value proves a CHECK exists, not that it is the right one: a set widened in
    the migration alone (`'banana'` added to a state list) refuses the junk the test happened to
    pick and admits the rest, and `compare_metadata` cannot see it because SQLite does not reflect
    CHECK constraints. So read the constraint's own text from the database and compare the set.
    """
    engine = sa.create_engine(migrated)
    with engine.connect() as connection:
        ddl = connection.execute(
            sa.text("SELECT sql FROM sqlite_master WHERE type = 'table' AND name = :t"), {"t": table}
        ).scalar_one()
    engine.dispose()
    match = re.search(rf"CHECK \(\s*{column} IN \(([^)]*)\)\s*\)", ddl)
    assert match, f"no `{column} IN (...)` CHECK found in the migrated {table}: {ddl}"
    assert set(re.findall(r"'([^']*)'", match.group(1))) == set(values)


def test_a_url_with_a_percent_in_it_still_migrates(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A Cloud SQL password is percent-encoded in its DSN, and `%` is ConfigParser's escape.

    Storing such a URL in Alembic's config raises `ValueError: invalid interpolation syntax` before
    anything connects, which would break `alembic upgrade head` on deploy and nowhere else — no
    local URL and no other test URL here contains a `%`. The environment variable is the path a
    deploy takes, so it is the path this exercises.
    """
    database = tmp_path / "100%25 sure.db"
    monkeypatch.setenv("PRIMER_DATABASE_URL", f"sqlite+pysqlite:///{database.as_posix()}")
    cfg = Config(str(ROOT / "alembic.ini"))
    cfg.set_main_option("script_location", str(ROOT / "alembic"))
    command.upgrade(cfg, "head")
    engine = sa.create_engine(f"sqlite+pysqlite:///{database.as_posix()}")
    assert "parents" in sa.inspect(engine).get_table_names()
    engine.dispose()


def test_the_checked_in_config_names_no_database() -> None:
    """`alembic.ini` promises it chooses no database; this is what keeps the promise true."""
    assert "sqlalchemy.url" not in (ROOT / "alembic.ini").read_text(encoding="utf-8")


def test_check_constraints_in_migrations_are_named_bare() -> None:
    """`ck_parents_status` written here becomes `ck_parents_ck_parents_status` on Postgres.

    `op.create_table` builds on the metadata `env.py` passes as `target_metadata`, so
    `models.NAMING` is applied to the name given — and of the five patterns only the CHECK one
    contains `%(constraint_name)s`, so only CHECK names are expanded a second time. Nothing in the
    suite can see it happen: SQLite does not reflect CHECK constraints, so the migrated database
    looks identical and only Postgres carries the doubled name, where a later `DROP CONSTRAINT`
    would then miss. Reading the source is the only check available, so it is the one here.
    """
    # Parsed, not matched with a regex: a CHECK's SQL string contains `)`, which stopped an earlier
    # `[^)]*` pattern before it reached `name=`, so it found nothing and the test could not fail.
    found = 0
    for path in sorted((ROOT / "alembic" / "versions").glob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if not (isinstance(node, ast.Call) and _called(node) == "CheckConstraint"):
                continue
            for keyword in node.keywords:
                if keyword.arg == "name" and isinstance(keyword.value, ast.Constant):
                    found += 1
                    name = keyword.value.value
                    assert not str(name).startswith("ck_"), (
                        f"{path.name}: CHECK named {name!r} becomes 'ck_<table>_{name}'. Name it "
                        "after the column alone and let the convention expand it, as the models do."
                    )
    # A positive control: if the walk ever stops seeing the migration's CHECKs it must fail loudly.
    assert found >= 1, "no named CheckConstraint found in alembic/versions; this test checks nothing"


def _called(node: ast.Call) -> str:
    function = node.func
    return function.attr if isinstance(function, ast.Attribute) else getattr(function, "id", "")
