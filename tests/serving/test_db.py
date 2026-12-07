"""Which database the store connects to, and that nothing else gets to decide."""

from __future__ import annotations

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
