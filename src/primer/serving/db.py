"""Where the app store's connection comes from.

One function, so that no other module decides what "the database" means. `PRIMER_DATABASE_URL` is
the only control: the deployed environment passes a Cloud SQL URL, and when nothing is set the
local compose database is assumed, because asking every developer to export a variable before every
command buys nothing that the variable's absence does not already say.

**The fallback is the thing to know about.** A misspelled `PRIMER_DATABASE_URL` does not fail; it
quietly means "the one on my laptop". That is harmless where it is wrong — nothing listens on
`localhost:5433` in a deployed environment, so the connection refuses rather than succeeding
against something unexpected — but on a developer's machine with compose up it means
`alembic upgrade head` can report success for a database they did not mean. The tests are held away
from it by an autouse fixture (`tests/serving/conftest.py`) rather than by trusting the name.
"""

from __future__ import annotations

import os

from sqlalchemy import Engine, create_engine

#: What `infra/app/docker-compose.yml` publishes. Port 5433, not 5432, so that bringing the app's
#: database up does not collide with the Airflow stack's Postgres in `docker-compose.yaml`.
LOCAL_URL = "postgresql+psycopg://primer:primer@localhost:5433/primer"

ENV_VAR = "PRIMER_DATABASE_URL"


def database_url() -> str:
    """The URL to connect to, from the environment, falling back to the local compose database."""
    return os.environ.get(ENV_VAR) or LOCAL_URL


def engine(url: str | None = None) -> Engine:
    """An engine for `url`, or for whatever `database_url()` resolves to.

    `pool_pre_ping` because the deployed instance is small and idles for days between demos: a
    connection that was fine when it was pooled may have been closed at the other end since, and
    the first request after a quiet night should not be the one that discovers it.
    """
    return create_engine(url or database_url(), pool_pre_ping=True)
