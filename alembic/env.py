"""How Alembic reaches the database and what it compares against.

The URL comes from `primer.serving.db`, never from `alembic.ini`, so `alembic upgrade head` and the
application always agree about which database they mean. `target_metadata` is the models' metadata,
which is what makes `alembic revision --autogenerate` and the drift test in
`tests/serving/test_migrations.py` see the same thing.
"""

from __future__ import annotations

from logging.config import fileConfig

from alembic import context
from sqlalchemy import create_engine, pool

from primer.serving.db import database_url
from primer.serving.models import Base

config = context.config
if config.config_file_name is not None:
    # Keep the loggers that exist already: an in-process upgrade must not silence `primer.*`.
    fileConfig(config.config_file_name, disable_existing_loggers=False)

target_metadata = Base.metadata


def url() -> str:
    """The database to migrate: the caller's choice, else the environment's.

    A caller that set `sqlalchemy.url` keeps it — that is how the tests migrate a throwaway database
    and how a one-off migration can name its target without editing the environment it runs in.

    Read through `get_section`, and never written back with `set_main_option`, because ConfigParser
    interpolates `%` in a value it stores. A Cloud SQL password is percent-encoded in a DSN, so
    `p@ss` arrives as `p%40ss` and storing it raises `ValueError: invalid interpolation syntax`
    before anything connects. That would break `alembic upgrade head` on deploy and nowhere else:
    no local URL and no test URL in this repository contains a `%`.
    """
    chosen = config.get_section(config.config_ini_section, {}).get("sqlalchemy.url")
    return chosen or database_url()


def run_migrations_offline() -> None:
    """Emit SQL to stdout instead of running it, for a reviewer who wants to read the statements."""
    context.configure(
        url=url(),
        target_metadata=target_metadata,
        literal_binds=True,
        dialect_opts={"paramstyle": "named"},
        # Only affects how `--autogenerate` renders a new script: SQLite cannot ALTER a column in
        # place, so a change to one has to be written as a table rebuild, and this makes Alembic
        # write it that way. It does not change how an existing migration runs.
        render_as_batch=True,
    )
    with context.begin_transaction():
        context.run_migrations()


def run_migrations_online() -> None:
    connectable = create_engine(url(), poolclass=pool.NullPool)
    with connectable.connect() as connection:
        context.configure(
            connection=connection,
            target_metadata=target_metadata,
            render_as_batch=True,
        )
        with context.begin_transaction():
            context.run_migrations()


if context.is_offline_mode():
    run_migrations_offline()
else:
    run_migrations_online()
