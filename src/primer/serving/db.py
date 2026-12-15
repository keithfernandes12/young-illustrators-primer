"""Where the app store's connection comes from.

One module, so that no other module decides what "the database" means. There are two ways to reach
it, and this file is the only place that knows the difference.

**On a developer's machine: a URL.** `PRIMER_DATABASE_URL`, falling back to the compose database,
over TCP with a password. That is what `infra/app/docker-compose.yml` publishes and what every
test uses.

**In the deployed product: the Cloud SQL Python Connector, with IAM database authentication**
(`docs/plans/app-database.md`, decision 2 as revised on 2026-12-07). The service account *is* the
database user, so **the application holds no database password at all** — the connector fetches an
OAuth token and refreshes it, which is why choosing IAM decided the connector with it: an IAM
login's password is a token valid for one hour, and something has to replace it before it expires.

**The fallback is the thing to know about.** A misspelled `PRIMER_DATABASE_URL` does not fail; it
quietly means "the one on my laptop". That is harmless where it is wrong — nothing listens on
`localhost:5433` in a deployed environment, so the connection refuses rather than succeeding
against something unexpected — but on a developer's machine with compose up it means
`alembic upgrade head` can report success for a database they did not mean. The tests are held away
from it by an autouse fixture (`tests/serving/conftest.py`) rather than by trusting the name.

**A half-configured instance is an error, not a fallback, in both directions.**
`PRIMER_CLOUD_SQL_INSTANCE` without `PRIMER_CLOUD_SQL_IAM_USER`, or a user or database named with no
instance, raises rather than quietly connecting to the laptop. Both would fail in
a deployed revision — nothing listens on `localhost:5433` there either — so what this buys is the
message: "the instance is set and the user is not" sends the next person to the deployment, while
"connection refused to localhost:5433" sends them to the network. Note **when** it is found: the
engine is built on the first call that needs it, by the inherited laziness of
`accounts.register`'s `engine` argument, and `/healthz` touches no database. So the startup probe
passes and a parent's first request is what discovers it, which is why the message has to carry
the answer.

**That laziness is inherited, and its stated reason does not hold.** `accounts.register` (#144)
explains it as letting a revision start before its database is ready. `create_engine` does not
connect — it parses the URL, imports the driver and builds a pool — so building eagerly would not
have needed the database up either; it would only have moved *this* refusal to startup. And the
same package argues the other way for its other dependencies: `app.py` builds the recogniser and
the story writer eagerly, precisely so that a bad variable fails the startup probe rather than
every request (review of #139, F1). One package, two rules. **KAN-256** settles it for all three,
by giving the engine an owner — a lifespan hook — which is also where the connector gets closed.

**Two drivers, which is a real cost and is deliberate.** The connector path uses `pg8000` — the
driver Google documents for IAM authentication — while the local path keeps `psycopg`. Nothing
above this module sees the difference, because everything speaks SQLAlchemy Core and the schema
keeps every column type portable (`primer.serving.models`). The cost is that a driver-specific bug
would appear in only one of the two, which is an argument for KAN-228: run the migrations against
real Postgres.

**The pool is small on purpose.** `db-f1-micro` reports 25 connections and the application's share
is about 20, once Postgres's reserved superuser connections and Cloud SQL's own agents come off.
`pool_size` 2 with `max_overflow` 0, across `max_instances` 4 and two revisions during a rollout,
is 16 — decision 2 has the arithmetic and says what the remainder is spoken for.
"""

from __future__ import annotations

import os
import threading
from collections.abc import Callable, Mapping
from typing import Any

from sqlalchemy import Engine, create_engine

#: What `infra/app/docker-compose.yml` publishes. Port 5433, not 5432, so that bringing the app's
#: database up does not collide with the Airflow stack's Postgres in `docker-compose.yaml`.
LOCAL_URL = "postgresql+psycopg://primer:primer@localhost:5433/primer"

ENV_VAR = "PRIMER_DATABASE_URL"

#: `project:region:instance` — Cloud SQL's own name for the instance, as `gcloud sql instances
#: describe` prints it under `connectionName`. Set in the deployed revision and nowhere else.
INSTANCE_ENV = "PRIMER_CLOUD_SQL_INSTANCE"

#: The database user to authenticate as. For IAM that is the service account's address with
#: `.gserviceaccount.com` removed — `yip-api@young-illustrators-primer.iam`. Correct, not a typo.
IAM_USER_ENV = "PRIMER_CLOUD_SQL_IAM_USER"

#: The database inside the instance. Named rather than assumed: an instance can hold more than
#: one, and reaching the wrong one is a silent kind of wrong.
DATABASE_ENV = "PRIMER_CLOUD_SQL_DATABASE"
DEFAULT_DATABASE = "primer"

#: Connections per instance, and no overflow. An overflow connection is the pool quietly exceeding
#: the cap the sizing exists to enforce; a request that waits is better than an instance that
#: cannot connect at all.
POOL_SIZE = 2
MAX_OVERFLOW = 0

#: How long a request waits for one of those connections before failing, instead of SQLAlchemy's
#: default 30 s -- which Cloud Run's 300 s request timeout would happily allow, leaving a parent
#: signing in with half a minute of spinner and then a 500. The wait is short in practice: the
#: routes that fill `containerConcurrency` 8 (`/v1/drawings`, sized for upload memory) check out a
#: connection three times, each for a single short statement -- the session lookup the gate does
#: first, whose child is yours and consenting, and the insert of the `drawings` row -- and none is
#: held across the worker call or the upload to the bucket, so eight at once queue on two
#: connections for milliseconds. A checkout lasts milliseconds -- the PIN check
#: and sign-in run Argon2 outside any transaction. The exceptions are changing a PIN and an Argon2
#: rehash after a correct one (`gate.set_pin_now` and the rehash branch of the check), which hash
#: while holding a connection for tens of milliseconds; they are rare, and two of them at once still
#: clear well inside the timeout. Five seconds rides out a brief stall and fails fast on an outage.
#: Mapping the resulting `TimeoutError` to a 503 belongs with KAN-256.
POOL_TIMEOUT_S = 5

#: Under an hour, because an IAM credential is an OAuth token valid for one hour. The connector
#: refreshes it for *new* connections; a pool that holds one open indefinitely is the shape in
#: which that expiry is found in production rather than here.
POOL_RECYCLE_S = 1800


def database_url(environ: Mapping[str, str] | None = None) -> str:
    """The URL to connect to, from `environ` (default: the process's), else the compose database."""
    source = os.environ if environ is None else environ
    return source.get(ENV_VAR) or LOCAL_URL


def cloud_sql_instance(environ: Mapping[str, str] | None = None) -> str | None:
    """The instance to reach through the connector, or None for the URL path."""
    source = os.environ if environ is None else environ
    return (source.get(INSTANCE_ENV) or "").strip() or None


#: What a bare `engine()` returns, built once and kept. `engine()` says why that matters, and why
#: the lock beside it is load-bearing rather than defensive.
_shared: Engine | None = None
_lock = threading.Lock()


def engine(
    url: str | None = None,
    *,
    connect: Callable[..., Any] | None = None,
    environ: Mapping[str, str] | None = None,
) -> Engine:
    """An engine for the deployed instance, for `url`, or for what `database_url()` resolves to.

    `url` wins over everything: a caller that names a database means that database, and both the
    tests and `alembic/env.py` rely on that. Otherwise a configured Cloud SQL instance takes the
    connector path, and anything else takes the URL path. **The instance outranks
    `PRIMER_DATABASE_URL`**: with both set, the URL is ignored, because a deployed revision that
    carries both has been told to use the connector and a stray URL must not override it.

    `connect` is the connector's `connect`, injectable so the deployed path can be exercised
    without Google credentials or a network.

    **A bare call returns one engine per process, and that is load-bearing.** `accounts.register`
    and `gate.register` each memoise what they are given, but each in its own closure, so two bare
    calls meant two pools, two sets of connections and two connectors inside one process. The
    sizing in `app-database` decision 2 counts one pool per instance: `pool_size` 2 across
    `max_instances` 4 and two revisions during a rollout is 16 of about 20, and a second pool makes
    it 32 — over the instance's budget, and found as refused connections under load rather than
    here. Caching here rather than in each caller is also what keeps this file's first promise,
    that one module decides what "the database" means.

    **The lock is not decoration.** Both callers reach this from `run_in_threadpool`, so the first
    two requests to a cold instance run it on different threads at the same moment. Unlocked, both
    would see `_shared is None`, both would build, and each closure would keep its own result for
    the life of the process — the two-pool bug again, arriving only under the concurrency that
    makes it matter and never in a test that calls this once. A failed build is not cached, so a
    misconfigured instance refuses every request rather than only the first.

    An argument means a caller naming what it wants, so it is built fresh and never cached: `url`
    for a test's own database or Alembic's, `connect` and `environ` for exercising the deployed
    path without credentials. `reset()` drops the cache between tests.
    """
    if url is not None or connect is not None or environ is not None:
        return _build(url, connect, environ)

    global _shared
    if _shared is not None:
        return _shared
    with _lock:
        # Checked again inside the lock: another thread may have built it while this one waited.
        if _shared is None:
            _shared = _build(None, None, None)
        return _shared


def reset() -> None:
    """Drop and dispose the process-wide engine, so the next bare call builds a new one.

    For tests: `tests/serving/conftest.py` calls it around every test, so that one test's
    environment cannot reach another through the cache.
    """
    global _shared
    with _lock:
        if _shared is not None:
            _shared.dispose()
            _shared = None


def _build(
    url: str | None,
    connect: Callable[..., Any] | None,
    environ: Mapping[str, str] | None,
) -> Engine:
    if url is not None:
        return create_engine(url, pool_pre_ping=True)

    source = os.environ if environ is None else environ
    instance = cloud_sql_instance(source)
    if instance is None:
        # The reverse half-configuration: a user or database named for a connector that was never
        # asked for. Quietly taking the URL path would send a deployed revision to `psycopg`, which
        # its image does not install, and the message would blame the driver, not the manifest.
        named = [name for name in (IAM_USER_ENV, DATABASE_ENV) if (source.get(name) or "").strip()]
        if named:
            raise RuntimeError(
                f"{', '.join(named)} is set but {INSTANCE_ENV} is not, so there is no instance to "
                "reach through the connector. Set the instance, or unset these to use "
                f"{ENV_VAR}."
            )
        return create_engine(database_url(source), pool_pre_ping=True)

    user = (source.get(IAM_USER_ENV) or "").strip()
    if not user:
        raise RuntimeError(
            f"{INSTANCE_ENV} is set but {IAM_USER_ENV} is not, so there is no database user to "
            "authenticate as. With IAM database authentication the service account is the user: "
            "set it to the account's address with '.gserviceaccount.com' removed."
        )
    database = (source.get(DATABASE_ENV) or "").strip() or DEFAULT_DATABASE
    return _connector_engine(instance, user, database, connect)


def _connector_engine(
    instance: str, user: str, database: str, connect: Callable[..., Any] | None
) -> Engine:
    """An engine whose connections come from the Cloud SQL connector, authenticated by IAM."""
    opener = connect if connect is not None else _connector().connect

    def creator() -> Any:
        # `enable_iam_auth` is what makes the token the password, so no secret is read or stored.
        return opener(instance, "pg8000", user=user, db=database, enable_iam_auth=True)

    return create_engine(
        "postgresql+pg8000://",
        creator=creator,
        pool_pre_ping=True,
        pool_size=POOL_SIZE,
        max_overflow=MAX_OVERFLOW,
        pool_recycle=POOL_RECYCLE_S,
        pool_timeout=POOL_TIMEOUT_S,
    )


def _connector() -> Any:
    """The connector, imported here so that nothing else pays for it.

    `tests/` and CI never reach this line, and the drawing and illustration images never install
    the package: a module-level import would make `primer.serving.db` unimportable without it.
    """
    from google.cloud.sql.connector import Connector

    return Connector()
