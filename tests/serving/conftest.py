"""A throwaway database for the store's tests, and the guarantee that it is the only one they see.

SQLite rather than Postgres, because CI installs no database service and a test that only runs on
one laptop proves nothing on the branch. What that buys and what it does not is written down in
`docs/plans/app-database.md`: it proves the migration applies, reverses and matches the models, and
it proves nothing Postgres does differently. Keeping every column type portable
(`primer.serving.models`) is what makes the two the same schema in the first place.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator
from pathlib import Path

import pytest
from alembic import command
from alembic.config import Config
from sqlalchemy import Engine, create_engine, event

ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture(autouse=True)
def _no_ambient_database(monkeypatch: pytest.MonkeyPatch) -> None:
    """No test here reaches whatever database the developer running it has configured.

    `primer.serving.db` falls back to the local compose URL when `PRIMER_DATABASE_URL` is unset, and
    `alembic/env.py` follows it. Without this, a test that forgot to name its own database would
    migrate, and could truncate, a real one on the machine running the suite.
    """
    monkeypatch.delenv("PRIMER_DATABASE_URL", raising=False)
    # The connector's three variables too: with an instance exported in the shell a bare `engine()`
    # would take the connector path, and with the user as well it would build a real `Connector`
    # on the developer's own Google credentials.
    for name in (
        "PRIMER_CLOUD_SQL_INSTANCE",
        "PRIMER_CLOUD_SQL_IAM_USER",
        "PRIMER_CLOUD_SQL_DATABASE",
    ):
        monkeypatch.delenv(name, raising=False)


@pytest.fixture(autouse=True)
def _no_shared_engine() -> Iterator[None]:
    """No test inherits, or leaves behind, the process-wide engine that `db.engine()` caches.

    A bare `db.engine()` keeps one engine per process on purpose (`primer.serving.db`). Without
    this it would outlive the environment of the test that built it and hand the next test a
    connection to a database it never named -- the same accident `_no_ambient_database` prevents
    for the URL, arriving by a different road.
    """
    from primer.serving import db

    db.reset()
    yield
    db.reset()


@pytest.fixture(autouse=True)
def _no_ambient_identity(monkeypatch: pytest.MonkeyPatch) -> None:
    """No test here picks up a real Identity Platform key, or a tenant, from the environment.

    `primer.serving.identity.identity()` raises when the key is unset, and tests here depend on
    that being what happens. Once somebody finishes the person-run setup the key *will* be exported
    on their machine, so without this those tests would pass everywhere except there -- and any
    call that slipped through a fake would go to Google from a test run.
    """
    monkeypatch.delenv("PRIMER_IDENTITY_API_KEY", raising=False)
    monkeypatch.delenv("PRIMER_IDENTITY_TENANT", raising=False)


@pytest.fixture
def sqlite_url(tmp_path: Path) -> str:
    """A file rather than `:memory:`, so Alembic's own connection sees the same database."""
    return f"sqlite+pysqlite:///{(tmp_path / 'app.db').as_posix()}"


@pytest.fixture
def sqlite_engine() -> Iterator[Callable[[str], Engine]]:
    """A factory for engines that enforce foreign keys, and dispose of them afterwards.

    SQLite leaves foreign keys off unless asked, which would make every `ON DELETE CASCADE` in the
    schema a decoration and every test of one pass for the wrong reason.
    """
    made: list[Engine] = []

    def make(url: str) -> Engine:
        engine = create_engine(url)

        @event.listens_for(engine, "connect")
        def _enforce_foreign_keys(connection, _record) -> None:
            cursor = connection.cursor()
            cursor.execute("PRAGMA foreign_keys=ON")
            cursor.close()

        made.append(engine)
        return engine

    yield make
    for engine in made:
        engine.dispose()


@pytest.fixture
def alembic_config() -> Callable[[str], Config]:
    def make(url: str) -> Config:
        cfg = Config(str(ROOT / "alembic.ini"))
        cfg.set_main_option("script_location", str(ROOT / "alembic"))
        # `alembic/env.py` falls back to the environment through `primer.serving.db`; naming the
        # URL here means a test can never reach a developer's own database.
        cfg.set_main_option("sqlalchemy.url", url)
        return cfg

    return make


@pytest.fixture
def migrated(sqlite_url: str, alembic_config: Callable[[str], Config]) -> str:
    """A database whose schema Alembic built, which is the one the deployed environment gets."""
    command.upgrade(alembic_config(sqlite_url), "head")
    return sqlite_url
