"""The parent's account routes, and the promise that paid for taking the password at all.

Every test here runs against a migrated SQLite database and `FakeIdentity`, so nothing reaches
Google and nothing needs a tenant. What that cannot prove is in the pull request: the real
provider's refusals are mapped from its documented codes, not from a round trip.
"""

from __future__ import annotations

import ast
import asyncio
import datetime as dt
import json
from collections.abc import Iterator
from pathlib import Path

import pytest
import sqlalchemy as sa
from fastapi import FastAPI
from fastapi.testclient import TestClient

from primer.serving import accounts, sessions
from primer.serving.identity import (
    AccountDisabled,
    EmailAlreadyRegistered,
    FakeIdentity,
    IdentityError,
    IdentityNotConfigured,
    IdentityUnavailable,
    InvalidCredentials,
    InvalidEmail,
    SignUpNotAllowed,
    TooManyAttempts,
    UnknownIdentityError,
    WeakPassword,
)
from primer.serving.models import AuthSession, Parent

EMAIL = "parent@example.test"
PASSWORD = "correct horse"
WHEN = dt.datetime(2026, 12, 7, tzinfo=dt.UTC)
#: Text a provider might put in an exception, and that must never reach a response or a log.
SENTINEL = "SENTINEL-FROM-THE-PROVIDER"


class _Refusing(FakeIdentity):
    """A provider that refuses one call with a chosen error, to read the table in `accounts`."""

    def __init__(self, error: IdentityError, *, on: str = "sign_up") -> None:
        super().__init__()
        self.error = error
        self.on = on

    def sign_up(self, email: str, password: str):  # type: ignore[no-untyped-def]
        if self.on == "sign_up":
            raise self.error
        return super().sign_up(email, password)

    def sign_in(self, email: str, password: str):  # type: ignore[no-untyped-def]
        if self.on == "sign_in":
            raise self.error
        return super().sign_in(email, password)

    def send_verification_link(self, id_token: str) -> None:
        if self.on == "mail":
            raise self.error
        super().send_verification_link(id_token)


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


def test_a_refusal_never_carries_the_providers_text(engine: sa.Engine) -> None:
    """The messages come from a table in this module, never from the exception.

    `InvalidCredentials` carries a constant string precisely so a log cannot become an
    address-confirmation oracle. Behavioural, not a grep of the source: `repr(error)`,
    `error.args` and `f"{error!s}"` would all have passed a search for `str(error)`.
    """
    app = FastAPI()
    accounts.register(app, provider=lambda: _Refusing(WeakPassword(SENTINEL)), engine=lambda: engine)
    with TestClient(app) as client:
        answer = client.post("/v1/accounts", json={"email": EMAIL, "password": PASSWORD})
    assert answer.status_code == 400
    assert SENTINEL not in answer.text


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
    # `verification` says which instrument this server uses, because the harness issues a
    # code and this one emails a link, and `app/js/account.js` shows the screen it is told.
    assert answer.json() == {"verification_sent": True, "verification": "link"}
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


def test_verified_is_true_only_because_an_unverified_account_gets_no_session(
    client: TestClient, provider: FakeIdentity
) -> None:
    """`verified: true` is a constant in two answers. It is true *by construction*: sign-in
    refuses an unverified account, so a session -- and so `/v1/me` -- exists only for a verified
    one. If that refusal were ever relaxed the constant would become a lie, so this ties the two
    together: before the link is clicked there is no session and `/v1/me` refuses; after, both
    answer `verified`."""
    _sign_up(client)
    refused = client.post("/v1/sessions", json={"email": EMAIL, "password": PASSWORD})
    assert refused.status_code == 403
    assert "verified" not in refused.json()
    assert accounts.AUTH_COOKIE not in refused.cookies
    assert client.get("/v1/me").status_code == 401

    _verify(provider)
    assert client.post("/v1/sessions", json={"email": EMAIL, "password": PASSWORD}).json()["verified"] is True
    assert client.get("/v1/me").json()["verified"] is True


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


def test_signing_in_twice_does_not_collide(
    client: TestClient, engine: sa.Engine, provider: FakeIdentity
) -> None:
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


def test_the_real_app_serves_the_paths_the_client_calls() -> None:
    """`app/js/api.js` names these four. Asked of `create_app()` itself, so that dropping the
    registration in `app.py` fails here and not only in production."""
    from primer.serving.app import create_app

    app = create_app(recognizer=lambda: None)
    found = {(route.path, method) for route in app.routes for method in getattr(route, "methods", [])}
    assert ("/v1/accounts", "POST") in found
    assert ("/v1/sessions", "POST") in found
    assert ("/v1/sessions", "DELETE") in found
    assert ("/v1/me", "GET") in found


# --- the contract `app/js` reads ----------------------------------------------------------


def test_the_answers_carry_every_field_the_client_reads(
    client: TestClient, provider: FakeIdentity
) -> None:
    """`account.js` reads `verified` from sign-in and from `/v1/me`; `dashboard.js` reads
    `verified` and `gate_open`. A missing key is `undefined`, which is falsy: the parent signs in
    and is sent straight back to the sign-in screen."""
    _sign_up(client)
    _verify(provider)
    signed = client.post("/v1/sessions", json={"email": EMAIL, "password": PASSWORD}).json()
    assert signed["verified"] is True
    who = client.get("/v1/me").json()
    assert who["verified"] is True
    assert who["gate_open"] is False
    assert "uid" in who


def test_sign_in_and_me_are_not_cacheable(client: TestClient, provider: FakeIdentity) -> None:
    _sign_up(client)
    _verify(provider)
    signed = client.post("/v1/sessions", json={"email": EMAIL, "password": PASSWORD})
    assert signed.headers["cache-control"] == "no-store"
    assert client.get("/v1/me").headers["cache-control"] == "no-store"


# --- reading the body ---------------------------------------------------------------------


@pytest.mark.parametrize("path", ["/v1/accounts", "/v1/sessions"])
def test_a_text_plain_post_is_refused_and_sets_no_cookie(
    client: TestClient, engine: sa.Engine, provider: FakeIdentity, path: str
) -> None:
    """Login CSRF: an HTML form on another site can post `text/plain` with no preflight. If the
    JSON inside were read anyway, the victim's browser would be signed in as the attacker."""
    _sign_up(client)
    _verify(provider)
    raw = json.dumps({"email": EMAIL, "password": PASSWORD})
    answer = client.post(
        path,
        content=raw,
        headers={"content-type": "text/plain", "origin": "https://evil.test"},
    )
    assert answer.status_code == 415
    assert "set-cookie" not in answer.headers
    assert PASSWORD not in answer.text
    with engine.begin() as connection:
        assert connection.execute(sa.text("SELECT count(*) FROM auth_sessions")).scalar_one() == 0


@pytest.mark.parametrize("path", ["/v1/accounts", "/v1/sessions"])
@pytest.mark.parametrize("raw", [b"{nope", b"\xff\xfe\x00 not utf-8", b"", b"[1, 2]", b"null"])
def test_a_malformed_body_is_a_400_and_is_not_quoted(
    client: TestClient, path: str, raw: bytes
) -> None:
    answer = client.post(path, content=raw, headers={"content-type": "application/json"})
    assert answer.status_code == 400
    assert answer.json()["error"] == "bad_body"
    assert "nope" not in answer.text


# --- the provider's refusals --------------------------------------------------------------


@pytest.mark.parametrize(
    ("error", "status", "code"),
    [
        (EmailAlreadyRegistered(SENTINEL), 409, "email_taken"),
        (InvalidEmail(SENTINEL), 400, "bad_email"),
        (WeakPassword(SENTINEL), 400, "weak_password"),
        (SignUpNotAllowed(SENTINEL), 403, "signup_closed"),
        (IdentityUnavailable(SENTINEL), 503, "unavailable"),
        (IdentityNotConfigured(SENTINEL), 503, "unavailable"),
        (UnknownIdentityError(SENTINEL), 503, "unavailable"),
    ],
)
def test_every_sign_up_refusal_is_answered_from_the_table(
    engine: sa.Engine, error: IdentityError, status: int, code: str
) -> None:
    app = FastAPI()
    accounts.register(app, provider=lambda: _Refusing(error), engine=lambda: engine)
    with TestClient(app) as client:
        answer = client.post("/v1/accounts", json={"email": EMAIL, "password": PASSWORD})
    assert (answer.status_code, answer.json()["error"]) == (status, code)
    assert SENTINEL not in answer.text


@pytest.mark.parametrize(
    ("error", "status", "code"),
    [
        (InvalidCredentials(SENTINEL), 401, "bad_credentials"),
        (AccountDisabled(SENTINEL), 403, "account_disabled"),
        (TooManyAttempts(SENTINEL), 429, "too_many"),
    ],
)
def test_every_sign_in_refusal_is_answered_from_the_table(
    engine: sa.Engine, error: IdentityError, status: int, code: str
) -> None:
    app = FastAPI()
    accounts.register(app, provider=lambda: _Refusing(error, on="sign_in"), engine=lambda: engine)
    with TestClient(app) as client:
        answer = client.post("/v1/sessions", json={"email": EMAIL, "password": PASSWORD})
    assert (answer.status_code, answer.json()["error"]) == (status, code)
    assert SENTINEL not in answer.text


def test_a_failed_verification_mail_still_answers_201_and_says_so(engine: sa.Engine) -> None:
    """The account and its row exist; only the mail failed. A 500 would hide which half happened."""
    app = FastAPI()
    accounts.register(
        app,
        provider=lambda: _Refusing(IdentityUnavailable(SENTINEL), on="mail"),
        engine=lambda: engine,
    )
    with TestClient(app) as client:
        answer = client.post("/v1/accounts", json={"email": EMAIL, "password": PASSWORD})
    assert answer.status_code == 201
    assert answer.json() == {"verification_sent": False, "verification": "link"}
    with engine.begin() as connection:
        assert connection.execute(sa.text("SELECT count(*) FROM parents")).scalar_one() == 1


# --- the event loop and the operator ----------------------------------------------------


class _Watching(FakeIdentity):
    """Records whether each provider call ran on the event loop's own thread."""

    def __init__(self) -> None:
        super().__init__()
        self.on_the_loop: list[bool] = []

    def _note(self) -> None:
        try:
            asyncio.get_running_loop()
        except RuntimeError:
            self.on_the_loop.append(False)
        else:
            self.on_the_loop.append(True)

    def sign_up(self, email: str, password: str):  # type: ignore[no-untyped-def]
        self._note()
        return super().sign_up(email, password)

    def sign_in(self, email: str, password: str):  # type: ignore[no-untyped-def]
        self._note()
        return super().sign_in(email, password)


def test_the_provider_is_never_called_on_the_event_loop(engine: sa.Engine) -> None:
    """A slow provider on the loop would stall `/healthz` and the Cloud Run probe with it."""
    watching = _Watching()
    app = FastAPI()
    accounts.register(app, provider=lambda: watching, engine=lambda: engine, secure_cookie=False)
    with TestClient(app) as client:
        client.post("/v1/accounts", json={"email": EMAIL, "password": PASSWORD})
        _verify(watching)
        client.post("/v1/sessions", json={"email": EMAIL, "password": PASSWORD})
    assert watching.on_the_loop == [False, False]


def test_a_provider_failure_is_logged_by_type_and_never_by_text(engine: sa.Engine) -> None:
    """An operator must be able to tell a misconfigured key from a weak password."""
    from primer.serving.app import create_app

    records: list[dict[str, object]] = []
    app = create_app(
        recognizer=lambda: None,
        log=records.append,
        accounts=lambda made: accounts.register(
            made,
            provider=lambda: _Refusing(IdentityNotConfigured(SENTINEL)),
            engine=lambda: engine,
        ),
    )
    with TestClient(app) as client:
        client.post("/v1/accounts", json={"email": EMAIL, "password": PASSWORD})
    assert records[-1]["error"] == "IdentityNotConfigured"
    assert SENTINEL not in json.dumps(records, default=str)


# --- nothing reaches a log ----------------------------------------------------------------


def test_no_password_or_address_reaches_the_request_log(
    engine: sa.Engine, provider: FakeIdentity
) -> None:
    """The behavioural half of the promise: run the routes through the real app and read every
    record its middleware emitted. The AST test above cannot see `sys.stdout` or `_stdout_log`."""
    from primer.serving.app import create_app

    records: list[dict[str, object]] = []
    app = create_app(
        recognizer=lambda: None,
        log=records.append,
        accounts=lambda made: accounts.register(
            made, provider=lambda: provider, engine=lambda: engine, secure_cookie=False
        ),
    )
    with TestClient(app) as client:
        client.post("/v1/accounts", json={"email": EMAIL, "password": PASSWORD})
        _verify(provider)
        client.post("/v1/sessions", json={"email": EMAIL, "password": PASSWORD})
        client.post("/v1/sessions", content=b"{nope", headers={"content-type": "application/json"})
        client.post("/v1/accounts", json={"email": EMAIL, "password": "wrong-but-long"})
    assert records, "the middleware logged nothing, so this test proves nothing"
    dumped = json.dumps(records, default=str)
    assert PASSWORD not in dumped
    assert EMAIL not in dumped
    assert "wrong-but-long" not in dumped


# --- a parent whose account is going away -------------------------------------------------


def _set_status(engine: sa.Engine, status: str) -> None:
    with engine.begin() as connection:
        connection.execute(sa.update(Parent).values(status=status))


@pytest.mark.parametrize("status", ["deletion_requested", "deleted"])
def test_a_parent_mid_erasure_has_no_working_session(
    client: TestClient, engine: sa.Engine, provider: FakeIdentity, status: str
) -> None:
    _sign_up(client)
    _verify(provider)
    client.post("/v1/sessions", json={"email": EMAIL, "password": PASSWORD})
    assert client.get("/v1/me").status_code == 200

    _set_status(engine, status)
    assert client.get("/v1/me").status_code == 401

    again = client.post("/v1/sessions", json={"email": EMAIL, "password": PASSWORD})
    assert again.status_code == 403
    assert again.json()["error"] == "account_disabled"
    with engine.begin() as connection:
        assert connection.execute(sa.text("SELECT count(*) FROM auth_sessions")).scalar_one() == 0


# --- creating the parent row --------------------------------------------------------------


class _Blind:
    """A connection that answers its first presence check "absent" although the row exists,
    which is what two tabs signing in at the same instant look like from inside one of them."""

    def __init__(self, connection: sa.Connection) -> None:
        self.connection = connection
        self.calls = 0

    def execute(self, *args: object, **kwargs: object):  # type: ignore[no-untyped-def]
        self.calls += 1
        if self.calls == 1:
            return self.connection.execute(sa.select(sa.literal(1)).where(sa.literal(False)))
        return self.connection.execute(*args, **kwargs)  # type: ignore[arg-type]

    def begin_nested(self) -> object:
        return self.connection.begin_nested()


def test_losing_the_race_for_the_row_is_not_an_error(engine: sa.Engine) -> None:
    with engine.begin() as connection:
        accounts._ensure_parent(connection, "uid-1", WHEN)
        accounts._ensure_parent(_Blind(connection), "uid-1", WHEN)  # type: ignore[arg-type]
        count = connection.execute(sa.text("SELECT count(*) FROM parents")).scalar_one()
    assert count == 1


def test_an_integrity_failure_that_is_not_the_race_surfaces(
    engine: sa.Engine, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A NOT NULL failing leaves no row behind. Swallowing it would answer 201 with nothing
    created, and the first sign-in would then fail on a foreign key."""
    monkeypatch.setattr(accounts, "POLICY_VERSION", None)
    with pytest.raises(sa.exc.IntegrityError), engine.begin() as connection:
        accounts._ensure_parent(connection, "uid-1", WHEN)


# --- review round 2 ---------------------------------------------------------------------


def test_the_session_lasts_fourteen_days_and_the_cookie_says_so(
    client: TestClient, engine: sa.Engine, provider: FakeIdentity
) -> None:
    """The decision the PR body names, pinned where it reaches the browser and the table: the
    old test compared the constant to itself, which would pass at fourteen years."""
    _sign_up(client)
    _verify(provider)
    answer = client.post("/v1/sessions", json={"email": EMAIL, "password": PASSWORD})
    assert "max-age=1209600" in answer.headers["set-cookie"].lower()
    with engine.begin() as connection:
        created, expires = connection.execute(
            sa.text("SELECT created_at, expires_at FROM auth_sessions")
        ).one()
    assert dt.datetime.fromisoformat(str(expires)) - dt.datetime.fromisoformat(str(created)) == (
        dt.timedelta(days=14)
    )


def test_an_erased_parent_is_not_given_rows_back_by_signing_in(
    client: TestClient, engine: sa.Engine, provider: FakeIdentity
) -> None:
    """The refusal used to run after `_ensure_parent` and then commit what it had written."""
    _sign_up(client)
    _verify(provider)
    _set_status(engine, "deleted")
    with engine.begin() as connection:
        connection.execute(sa.text("DELETE FROM gates"))
    answer = client.post("/v1/sessions", json={"email": EMAIL, "password": PASSWORD})
    assert answer.status_code == 403
    assert answer.headers["cache-control"] == "no-store"
    with engine.begin() as connection:
        assert connection.execute(sa.text("SELECT count(*) FROM gates")).scalar_one() == 0
        assert connection.execute(sa.text("SELECT count(*) FROM auth_sessions")).scalar_one() == 0


@pytest.mark.parametrize(
    "content_type",
    ["application/json; charset=utf-8", "Application/JSON", "application/json;charset=UTF-8"],
)
def test_the_json_content_type_is_matched_by_its_media_type(
    client: TestClient, content_type: str
) -> None:
    raw = json.dumps({"email": EMAIL, "password": PASSWORD})
    answer = client.post("/v1/accounts", content=raw, headers={"content-type": content_type})
    assert answer.status_code == 201


def test_signing_out_clears_the_cookie_with_its_attributes_and_is_not_cacheable(
    client: TestClient, provider: FakeIdentity
) -> None:
    _sign_up(client)
    _verify(provider)
    client.post("/v1/sessions", json={"email": EMAIL, "password": PASSWORD})
    answer = client.delete("/v1/sessions")
    header = answer.headers["set-cookie"].lower()
    assert "httponly" in header
    assert "samesite=strict" in header
    assert answer.headers["cache-control"] == "no-store"


def test_a_refused_erased_parent_is_logged_by_reason_for_the_operator(
    engine: sa.Engine, provider: FakeIdentity
) -> None:
    """The refusal is ours, not the provider's, so the log must be able to tell them apart."""
    from primer.serving.app import create_app

    records: list[dict[str, object]] = []
    app = create_app(
        recognizer=lambda: None,
        log=records.append,
        accounts=lambda made: accounts.register(
            made, provider=lambda: provider, engine=lambda: engine, secure_cookie=False
        ),
    )
    with TestClient(app) as client:
        _sign_up(client)
        _verify(provider)
        _set_status(engine, "deletion_requested")
        client.post("/v1/sessions", json={"email": EMAIL, "password": PASSWORD})
    assert records[-1]["status"] == 403
    assert records[-1]["error"] == "ParentNotActive"
