"""The parent's account routes, and the promise that paid for taking the password at all.

Every test here runs against a migrated SQLite database and `FakeIdentity`, so nothing reaches
Google and nothing needs a tenant. What that cannot prove is in the pull request: the real
provider's refusals are mapped from its documented codes, not from a round trip.
"""

from __future__ import annotations

import ast
import datetime as dt
import json
from collections.abc import Iterator
from pathlib import Path

import pytest
import sqlalchemy as sa
from fastapi import FastAPI
from fastapi.testclient import TestClient

from primer.serving import accounts, sessions
from primer.serving.identity import FakeIdentity
from primer.serving.models import AuthSession

EMAIL = "parent@example.test"
PASSWORD = "correct horse"
WHEN = dt.datetime(2026, 12, 7, tzinfo=dt.UTC)


@pytest.fixture
def engine(migrated: str) -> Iterator[sa.Engine]:
    made = sa.create_engine(migrated)
    yield made
    made.dispose()


@pytest.fixture
def provider() -> FakeIdentity:
    return FakeIdentity()


@pytest.fixture
def client(engine: sa.Engine, provider: FakeIdentity) -> Iterator[TestClient]:
    app = FastAPI()
    accounts.register(
        app,
        provider=lambda: provider,
        engine=lambda: engine,
        now=lambda: WHEN,
        # The test client speaks http, and a Secure cookie is dropped on it. The deployed app
        # keeps the default; `test_the_cookie_is_secure_by_default` is what holds that.
        secure_cookie=False,
    )
    with TestClient(app) as made:
        yield made


def _sign_up(client: TestClient) -> None:
    assert client.post("/v1/accounts", json={"email": EMAIL, "password": PASSWORD}).status_code == 201


def _verify(provider: FakeIdentity) -> None:
    """Click the link, as far as the fake is concerned."""
    for uid in list(provider._uids.values()):
        provider.verify(uid)


# --- the promise that paid for the server-side route ------------------------------------


def test_no_route_here_logs_a_request_body() -> None:
    """The acceptance from the owner's 2026-12-06 decision, held by a test rather than a comment.

    The browser talks to nothing but us, and the price is that a password crosses this process.
    What keeps that honest is that the password is read, handed to the identity client, and never
    written anywhere -- so this module must not import a logger at all, exactly as `identity.py`
    does not. `app.py`'s middleware logs the route template, status and latency, never the body.
    """
    tree = ast.parse(Path(accounts.__file__).read_text(encoding="utf-8"))

    imported = {
        name.name.split(".")[0]
        for node in ast.walk(tree)
        if isinstance(node, ast.Import)
        for name in node.names
    } | {
        (node.module or "").split(".")[0]
        for node in ast.walk(tree)
        if isinstance(node, ast.ImportFrom)
    }
    assert "logging" not in imported, "accounts.py imports logging"

    called = {
        node.func.id
        for node in ast.walk(tree)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
    }
    assert "print" not in called, "accounts.py prints"

    # Read from the parsed tree rather than the text, because this module's own docstring uses
    # the word "logger" to explain why there is none -- and an earlier version of this test
    # failed on its own prose, which is a test checking the wrong thing.
    attributes = {
        node.attr for node in ast.walk(tree) if isinstance(node, ast.Attribute)
    } | {node.id for node in ast.walk(tree) if isinstance(node, ast.Name)}
    assert not {"logger", "log", "getLogger"} & attributes, "accounts.py reaches a logger"


def test_a_refusal_never_carries_the_providers_text(provider: FakeIdentity) -> None:
    """The messages come from a table in this module, never from the exception.

    `InvalidCredentials` carries a constant string precisely so a log cannot become an
    address-confirmation oracle; a message built from `str(error)` would undo that quietly.
    """
    source = Path(accounts.__file__).read_text(encoding="utf-8")
    assert "str(error)" not in source
    assert "{error}" not in source


def test_a_bad_body_is_refused_without_quoting_it(client: TestClient) -> None:
    """Pydantic's own report quotes the input, and the input is a password."""
    answer = client.post("/v1/accounts", json={"email": EMAIL, "password": "short"})
    assert answer.status_code == 400
    assert PASSWORD not in answer.text
    assert "short" not in answer.text


# --- signing up --------------------------------------------------------------------------


def test_signing_up_makes_the_account_the_row_and_the_gate(
    client: TestClient, engine: sa.Engine, provider: FakeIdentity
) -> None:
    answer = client.post("/v1/accounts", json={"email": EMAIL, "password": PASSWORD})
    assert answer.status_code == 201
    assert answer.json() == {"verification_sent": True}
    with engine.begin() as connection:
        parents = connection.execute(sa.text("SELECT uid, status FROM parents")).all()
        gates = connection.execute(sa.text("SELECT uid FROM gates")).all()
    assert len(parents) == 1
    assert parents[0].status == "active"
    assert [row.uid for row in gates] == [parents[0].uid]


def test_a_refused_sign_up_leaves_no_row(client: TestClient, engine: sa.Engine) -> None:
    """The provider is asked first for exactly this reason: a refusal has nothing to undo."""
    _sign_up(client)
    again = client.post("/v1/accounts", json={"email": EMAIL, "password": PASSWORD})
    assert again.status_code == 409
    assert again.json()["error"] == "email_taken"
    with engine.begin() as connection:
        assert connection.execute(sa.text("SELECT count(*) FROM parents")).scalar_one() == 1


def test_a_weak_password_is_refused_by_us_before_the_provider(client: TestClient) -> None:
    answer = client.post("/v1/accounts", json={"email": EMAIL, "password": "abc"})
    assert answer.status_code == 400


def test_an_extra_field_is_refused_rather_than_ignored(client: TestClient) -> None:
    answer = client.post(
        "/v1/accounts", json={"email": EMAIL, "password": PASSWORD, "uid": "someone-elses"}
    )
    assert answer.status_code == 400


# --- signing in --------------------------------------------------------------------------


def test_an_unverified_account_cannot_sign_in(client: TestClient, engine: sa.Engine) -> None:
    """Refused here rather than at every endpoint behind it."""
    _sign_up(client)
    answer = client.post("/v1/sessions", json={"email": EMAIL, "password": PASSWORD})
    assert answer.status_code == 403
    assert answer.json()["error"] == "not_verified"
    with engine.begin() as connection:
        assert connection.execute(sa.text("SELECT count(*) FROM auth_sessions")).scalar_one() == 0


def test_signing_in_stores_the_digest_and_hands_out_the_token(
    client: TestClient, engine: sa.Engine, provider: FakeIdentity
) -> None:
    """The property the whole design rests on: what the browser carries is not what we keep."""
    _sign_up(client)
    _verify(provider)
    answer = client.post("/v1/sessions", json={"email": EMAIL, "password": PASSWORD})
    assert answer.status_code == 200

    token = answer.cookies[accounts.AUTH_COOKIE]
    with engine.begin() as connection:
        stored = connection.execute(sa.text("SELECT sid_hash FROM auth_sessions")).scalar_one()
    assert stored != token
    assert stored == sessions.digest(token)


def test_the_cookie_cannot_be_read_by_script(client: TestClient, provider: FakeIdentity) -> None:
    _sign_up(client)
    _verify(provider)
    answer = client.post("/v1/sessions", json={"email": EMAIL, "password": PASSWORD})
    header = answer.headers["set-cookie"].lower()
    assert "httponly" in header
    assert "samesite=strict" in header


def test_the_cookie_is_secure_by_default(engine: sa.Engine, provider: FakeIdentity) -> None:
    """The fixture turns it off so the http test client keeps the cookie; the default must not be."""
    app = FastAPI()
    accounts.register(app, provider=lambda: provider, engine=lambda: engine, now=lambda: WHEN)
    with TestClient(app) as bare:
        bare.post("/v1/accounts", json={"email": EMAIL, "password": PASSWORD})
        _verify(provider)
        answer = bare.post("/v1/sessions", json={"email": EMAIL, "password": PASSWORD})
    assert "secure" in answer.headers["set-cookie"].lower()


def test_the_wrong_password_is_refused_and_says_nothing_about_which_half(
    client: TestClient, provider: FakeIdentity
) -> None:
    _sign_up(client)
    _verify(provider)
    answer = client.post("/v1/sessions", json={"email": EMAIL, "password": "not the password"})
    assert answer.status_code == 401
    assert answer.json() == {
        "error": "bad_credentials",
        "message": "That email and password do not match.",
    }

    unknown = client.post("/v1/sessions", json={"email": "nobody@example.test", "password": PASSWORD})
    assert unknown.json() == answer.json(), "a different answer here is an address oracle"


def test_a_verified_provider_user_with_no_row_gets_one(
    client: TestClient, engine: sa.Engine, provider: FakeIdentity
) -> None:
    """The create-on-first-request path: an account that predates this product's tables still works."""
    _sign_up(client)
    _verify(provider)
    with engine.begin() as connection:
        connection.execute(sa.text("DELETE FROM parents"))

    assert client.post("/v1/sessions", json={"email": EMAIL, "password": PASSWORD}).status_code == 200
    with engine.begin() as connection:
        assert connection.execute(sa.text("SELECT count(*) FROM parents")).scalar_one() == 1
        assert connection.execute(sa.text("SELECT count(*) FROM gates")).scalar_one() == 1


def test_signing_in_twice_does_not_collide(client: TestClient, engine: sa.Engine, provider: FakeIdentity) -> None:
    """Two tabs, two sessions, one parent -- and the second must not fail on the existing row."""
    _sign_up(client)
    _verify(provider)
    first = client.post("/v1/sessions", json={"email": EMAIL, "password": PASSWORD})
    second = client.post("/v1/sessions", json={"email": EMAIL, "password": PASSWORD})
    assert (first.status_code, second.status_code) == (200, 200)
    with engine.begin() as connection:
        assert connection.execute(sa.text("SELECT count(*) FROM auth_sessions")).scalar_one() == 2


# --- who is here, and leaving ------------------------------------------------------------


def test_me_refuses_without_a_session(client: TestClient) -> None:
    answer = client.get("/v1/me")
    assert answer.status_code == 401
    assert answer.json()["error"] == "not_signed_in"


def test_me_answers_for_a_signed_in_parent(client: TestClient, provider: FakeIdentity) -> None:
    _sign_up(client)
    _verify(provider)
    client.post("/v1/sessions", json={"email": EMAIL, "password": PASSWORD})
    answer = client.get("/v1/me")
    assert answer.status_code == 200
    assert answer.json()["gate_open"] is False


def test_me_carries_no_email_address(client: TestClient, provider: FakeIdentity) -> None:
    """The provider holds the address. A copy here would be a second thing to delete and leak."""
    _sign_up(client)
    _verify(provider)
    client.post("/v1/sessions", json={"email": EMAIL, "password": PASSWORD})
    assert EMAIL not in client.get("/v1/me").text


def test_an_expired_session_signs_nobody_in(
    client: TestClient, engine: sa.Engine, provider: FakeIdentity
) -> None:
    """Checked on the way in, not by a sweep: a row waiting to be deleted must not still work."""
    _sign_up(client)
    _verify(provider)
    client.post("/v1/sessions", json={"email": EMAIL, "password": PASSWORD})
    with engine.begin() as connection:
        # Typed, like the module under test: a raw statement hands SQLite a datetime through the
        # adapter Python 3.12 deprecated, and a warning in a test is a warning nobody reads.
        connection.execute(
            sa.update(AuthSession).values(expires_at=WHEN - dt.timedelta(seconds=1))
        )
    assert client.get("/v1/me").status_code == 401


def test_signing_out_deletes_the_row_and_not_only_the_cookie(
    client: TestClient, engine: sa.Engine, provider: FakeIdentity
) -> None:
    """A cleared cookie with a surviving row is a session that still works for whoever kept it."""
    _sign_up(client)
    _verify(provider)
    client.post("/v1/sessions", json={"email": EMAIL, "password": PASSWORD})
    assert client.delete("/v1/sessions").status_code == 204
    with engine.begin() as connection:
        assert connection.execute(sa.text("SELECT count(*) FROM auth_sessions")).scalar_one() == 0
    assert client.get("/v1/me").status_code == 401


def test_signing_out_without_a_session_is_not_an_error(client: TestClient) -> None:
    assert client.delete("/v1/sessions").status_code == 204


def test_a_made_up_cookie_signs_nobody_in(client: TestClient) -> None:
    client.cookies.set(accounts.AUTH_COOKIE, "not-a-real-token")
    assert client.get("/v1/me").status_code == 401


def test_deleting_a_parent_takes_the_sessions(
    client: TestClient, engine: sa.Engine, provider: FakeIdentity
) -> None:
    """The cascade S1 built, reaching the table S3b fills."""
    _sign_up(client)
    _verify(provider)
    client.post("/v1/sessions", json={"email": EMAIL, "password": PASSWORD})
    with engine.begin() as connection:
        connection.execute(sa.text("PRAGMA foreign_keys = ON"))
        connection.execute(sa.text("DELETE FROM parents"))
        left = connection.execute(sa.text("SELECT count(*) FROM auth_sessions")).scalar_one()
    assert left == 0


def test_the_routes_answer_the_paths_the_app_calls() -> None:
    """`app/js/api.js` names these four; a rename here is a silent break there."""
    app = FastAPI()
    accounts.register(app, provider=FakeIdentity, engine=lambda: sa.create_engine("sqlite://"))
    found = {(route.path, method) for route in app.routes for method in getattr(route, "methods", [])}
    assert ("/v1/accounts", "POST") in found
    assert ("/v1/sessions", "POST") in found
    assert ("/v1/sessions", "DELETE") in found
    assert ("/v1/me", "GET") in found


def test_the_session_lifetime_is_the_one_the_module_documents() -> None:
    """14 days is a decision, not an accident; shrink it and the docstring stops being true."""
    assert accounts.SESSION_TTL == dt.timedelta(days=14)
    assert json.dumps(accounts.POLICY_VERSION) == '"v1"'
