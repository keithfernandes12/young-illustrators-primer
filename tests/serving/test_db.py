"""Which database the store connects to, and that nothing else gets to decide."""

from __future__ import annotations

import time

import pytest

from primer.serving import db


def test_the_environment_wins_over_the_local_default(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(db.ENV_VAR, "postgresql+psycopg://someone@db.example:5432/app")
    assert db.database_url() == "postgresql+psycopg://someone@db.example:5432/app"


def test_an_unset_variable_means_the_local_compose_database() -> None:
    """The autouse fixture has already removed it, which is the state this documents."""
    assert db.database_url() == db.LOCAL_URL


def test_an_empty_variable_is_treated_as_unset(monkeypatch: pytest.MonkeyPatch) -> None:
    """A shell that exports an unset variable sends "", and "" is not a database."""
    monkeypatch.setenv(db.ENV_VAR, "")
    assert db.database_url() == db.LOCAL_URL


def test_the_local_default_is_the_port_the_compose_file_publishes() -> None:
    """5433, not 5432: the Airflow stack at the repository root already has 5432."""
    compose = (db_root() / "infra" / "app" / "docker-compose.yml").read_text(encoding="utf-8")
    assert "5433:5432" in compose
    assert ":5433/" in db.LOCAL_URL


def db_root():
    from pathlib import Path

    return Path(__file__).resolve().parents[2]


def test_an_engine_is_made_for_the_url_it_is_given_without_connecting() -> None:
    """`create_engine` is lazy, so this makes no connection and needs no database."""
    engine = db.engine("sqlite+pysqlite:///:memory:")
    assert engine.url.drivername == "sqlite+pysqlite"
    # The deployed instance is small and idles for days between demos: a pooled connection may have
    # been closed at the other end, and the first request after a quiet night should not find out.
    assert engine.pool._pre_ping is True
    engine.dispose()


# --- the deployed path: the Cloud SQL connector, with IAM authentication ------------------

INSTANCE = "young-illustrators-primer:us-central1:yip-db"
IAM_USER = "yip-api@young-illustrators-primer.iam"


class _Opener:
    """Stands in for `Connector().connect`, recording what it was asked for."""

    def __init__(self) -> None:
        self.calls: list[tuple[tuple, dict]] = []

    def __call__(self, *args, **kwargs):
        self.calls.append((args, kwargs))
        raise AssertionError("the creator must not run until something connects")


class _Asked:
    """What `create_engine` was asked for, without a driver being installed to answer.

    `create_engine` imports the DBAPI while it builds the engine, so a test that builds a real
    Postgres engine needs `psycopg` or `pg8000` present. CI installs `.[dev,demo]` and neither is
    in those extras, so such a test passes on a developer's machine and fails in CI -- which is
    how this class came to exist. These tests are about the *configuration* handed to SQLAlchemy,
    not about connecting, so they read the call rather than the engine it would return. The one
    test that does want a real engine uses SQLite, whose driver is in the standard library.
    """

    def __init__(self) -> None:
        self.calls: list[tuple[tuple, dict]] = []

    def __call__(self, *args, **kwargs):
        self.calls.append((args, kwargs))
        return _NotAnEngine(len(self.calls))

    @property
    def url(self) -> str:
        return self.calls[-1][0][0]

    @property
    def options(self) -> dict:
        return self.calls[-1][1]


class _NotAnEngine:
    """Stands where an Engine would be. Distinct per call, so identity tests still mean something."""

    def __init__(self, nth: int) -> None:
        self.nth = nth
        self.disposed = 0

    def dispose(self) -> None:
        self.disposed += 1


@pytest.fixture
def asked(monkeypatch: pytest.MonkeyPatch) -> _Asked:
    """Record what `primer.serving.db` asks `create_engine` for, and build nothing."""
    recorder = _Asked()
    monkeypatch.setattr(db, "create_engine", recorder)
    return recorder


def _deployed(**extra: str) -> dict[str, str]:
    return {db.INSTANCE_ENV: INSTANCE, db.IAM_USER_ENV: IAM_USER, **extra}


def test_a_configured_instance_takes_the_connector_path(asked: _Asked) -> None:
    """`postgresql+pg8000` with no host: every connection comes from the creator, not the URL."""
    db.engine(connect=_Opener(), environ=_deployed())
    assert asked.url == "postgresql+pg8000://"
    assert callable(asked.options["creator"])


def test_the_pool_is_the_size_the_decision_names(asked: _Asked) -> None:
    """25 connections on a db-f1-micro, about 20 for the application: see decision 2's arithmetic.

    Asserted here because the numbers are a decision, not a default — raise them and the sizing
    stops being true while every docstring still claims it.
    """
    db.engine(connect=_Opener(), environ=_deployed())
    assert asked.options["pool_size"] == db.POOL_SIZE == 2
    assert asked.options["max_overflow"] == db.MAX_OVERFLOW == 0
    assert asked.options["pool_recycle"] == db.POOL_RECYCLE_S
    assert asked.options["pool_pre_ping"] is True
    assert db.POOL_RECYCLE_S < 3600, "an IAM token lasts an hour; a pooled connection must not"


def test_the_creator_asks_for_iam_authentication(asked: _Asked) -> None:
    """The property the whole decision rests on: no password is read, because the token is one."""
    opener = _Opener()
    db.engine(connect=opener, environ=_deployed())
    with pytest.raises(AssertionError):
        asked.options["creator"]()
    (args, kwargs) = opener.calls[0]
    assert args == (INSTANCE, "pg8000")
    assert kwargs == {"user": IAM_USER, "db": db.DEFAULT_DATABASE, "enable_iam_auth": True}


def test_the_database_can_be_named(asked: _Asked) -> None:
    opener = _Opener()
    db.engine(connect=opener, environ=_deployed(**{db.DATABASE_ENV: "other"}))
    with pytest.raises(AssertionError):
        asked.options["creator"]()
    assert opener.calls[0][1]["db"] == "other"


def test_an_instance_without_a_user_refuses_rather_than_falling_back() -> None:
    """The failure this prevents is silent: a deployed revision aimed at `localhost`, looking
    healthy because `/healthz` touches no database, until the first real request."""
    with pytest.raises(RuntimeError, match=db.IAM_USER_ENV):
        db.engine(environ={db.INSTANCE_ENV: INSTANCE})


def test_an_explicit_url_wins_over_a_configured_instance() -> None:
    """`alembic/env.py` and every test name a database, and naming one must mean that one."""
    made = db.engine("sqlite+pysqlite:///:memory:", environ=_deployed())
    assert made.url.drivername == "sqlite+pysqlite"
    made.dispose()


def test_no_instance_means_the_url_path(asked: _Asked) -> None:
    db.engine(environ={})
    assert asked.url == db.LOCAL_URL
    assert asked.options == {"pool_pre_ping": True}


def test_an_empty_instance_is_treated_as_unset() -> None:
    assert db.cloud_sql_instance({db.INSTANCE_ENV: "   "}) is None


def test_importing_the_module_needs_no_google_package() -> None:
    """The connector is imported inside `_connector`, so `primer.serving.db` stays importable in
    CI and in the drawing and illustration images, which never install it."""
    import ast
    from pathlib import Path

    tree = ast.parse(Path(db.__file__).read_text(encoding="utf-8"))
    top_level = {
        name.name.split(".")[0]
        for node in tree.body
        if isinstance(node, ast.Import)
        for name in node.names
    } | {
        (node.module or "").split(".")[0] for node in tree.body if isinstance(node, ast.ImportFrom)
    }
    assert "google" not in top_level


# --- one engine per process, which is what makes the pool arithmetic true -------------------


def test_a_bare_call_gives_the_same_engine_every_time(asked: _Asked) -> None:
    """`accounts.register` and `gate.register` each call this, each memoising in its own closure.

    Two engines would mean two pools, and decision 2's budget counts one: `pool_size` 2 across
    `max_instances` 4 and two revisions reaches 16 of about 20, and a second pool makes it 32.
    Revert the cache and this fails, which is the only place that arithmetic is checked.
    """
    assert db.engine() is db.engine()


def test_both_registrations_fall_back_to_this_module() -> None:
    """The two callers reach the cache only because neither keeps a factory of its own.

    Asserted on the default rather than through a request, because reaching the engine the way a
    handler does would need a live database. What this cannot see is a caller that passes its own
    `engine=`; `register`'s own tests do that deliberately, and a *deployed* one would be the bug.
    """
    import inspect

    from primer.serving import accounts, gate

    for register in (accounts.register, gate.register):
        assert inspect.signature(register).parameters["engine"].default is None
        # Loose on purpose: the point is that the fallback is *this* module's `engine`, not the
        # exact expression, so reformatting the line does not fail the test.
        assert "db_module.engine" in inspect.getsource(register)


def test_a_named_url_is_never_the_shared_engine(asked: _Asked) -> None:
    """A caller that names a database means that database -- Alembic and every test rely on it."""
    named = db.engine("sqlite+pysqlite:///:memory:")
    assert named is not db.engine()


def test_an_injected_connector_is_never_the_shared_engine(asked: _Asked) -> None:
    """Otherwise a test's fake opener would be cached into the next test's engine."""
    made = db.engine(connect=_Opener(), environ=_deployed())
    assert made is not db.engine()


def test_two_first_requests_at_once_still_build_one_engine(
    asked: _Asked, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The shape a cold instance actually meets, and the one a single-threaded test cannot see.

    Both callers reach `engine()` from `run_in_threadpool`, so the first requests after a cold
    start race. Without the lock each thread sees `_shared is None`, each builds, and each
    closure keeps its own engine for the life of the process -- the two-pool bug, back again and
    only under load. The build is slowed here so the race is certain rather than lucky.
    """
    import threading

    real = db._build
    builds: list[object] = []

    def slow_build(url, connect, environ):
        made = real(url, connect, environ)
        builds.append(made)
        time.sleep(0.05)
        return made

    monkeypatch.setattr(db, "_build", slow_build)

    threads_n = 8
    # A timeout, so that a barrier that never fills fails the run instead of hanging CI.
    start = threading.Barrier(threads_n, timeout=30)
    got: list[object] = []
    seen = threading.Lock()

    def ask() -> None:
        start.wait()
        made = db.engine()
        with seen:
            got.append(made)

    threads = [threading.Thread(target=ask) for _ in range(threads_n)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=30)
        assert not thread.is_alive()

    assert len(builds) == 1, f"built {len(builds)} engines for {threads_n} concurrent callers"
    assert len(got) == threads_n
    assert all(made is got[0] for made in got)


def test_reset_drops_the_shared_engine(asked: _Asked) -> None:
    first = db.engine()
    db.reset()
    assert first.disposed == 1, "reset must dispose the engine it drops, not only forget it"
    assert db.engine() is not first
