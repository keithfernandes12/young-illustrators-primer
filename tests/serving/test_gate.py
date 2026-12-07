"""The parent gate: the PIN, the backoff, the lockout, and whose gate it is.

The gate is the one part of authentication no provider does for us, and the only one where a
four-digit secret is on purpose. So the tests here are mostly about the things that make four
digits defensible: that guessing gets slower, that a lock is real, and that an open gate belongs
to the parent who opened it.
"""

from __future__ import annotations

import datetime as dt
from collections.abc import Iterator

import pytest
import sqlalchemy as sa
from fastapi import FastAPI
from fastapi.testclient import TestClient

from primer.serving import accounts, gate, sessions
from primer.serving.identity import FakeIdentity
from primer.serving.models import AuthSession, Gate, GateSession

EMAIL = "parent@example.test"
PASSWORD = "correct horse"
PIN = "2468"
WHEN = dt.datetime(2026, 12, 7, 12, 0, tzinfo=dt.UTC)


@pytest.fixture
def engine(migrated: str) -> Iterator[sa.Engine]:
    made = sa.create_engine(migrated)
    yield made
    made.dispose()


@pytest.fixture
def provider() -> FakeIdentity:
    return FakeIdentity()


@pytest.fixture
def clock() -> list[dt.datetime]:
    """A clock a test can move, so a lock can be waited out without waiting."""
    return [WHEN]


@pytest.fixture
def client(engine: sa.Engine, provider: FakeIdentity, clock: list[dt.datetime]) -> Iterator[TestClient]:
    app = FastAPI()
    accounts.register(
        app, provider=lambda: provider, engine=lambda: engine,
        now=lambda: clock[0], secure_cookie=False,
    )
    gate.register(app, engine=lambda: engine, now=lambda: clock[0], secure_cookie=False)
    with TestClient(app) as made:
        yield made


@pytest.fixture
def signed_in(client: TestClient, provider: FakeIdentity) -> TestClient:
    client.post("/v1/accounts", json={"email": EMAIL, "password": PASSWORD})
    for uid in list(provider._uids.values()):
        provider.verify(uid)
    assert client.post("/v1/sessions", json={"email": EMAIL, "password": PASSWORD}).status_code == 200
    return client


@pytest.fixture
def gated(signed_in: TestClient) -> TestClient:
    assert signed_in.put("/v1/gate/pin", json={"pin": PIN}).status_code == 204
    return signed_in


# --- setting the PIN ---------------------------------------------------------------------


def test_the_pin_is_stored_hashed_and_never_as_itself(gated: TestClient, engine: sa.Engine) -> None:
    with engine.begin() as connection:
        stored = connection.execute(sa.select(Gate.pin_hash)).scalar_one()
    assert PIN not in stored
    assert stored.startswith("$argon2id$"), "a four-digit secret needs a deliberately slow hash"


def test_setting_a_pin_needs_a_recent_sign_in(signed_in: TestClient, clock: list[dt.datetime]) -> None:
    """An open gate must not be enough to change the secret that guards it, and neither is a
    session from last week: the recovery path is "prove it with the password, then set a new PIN"."""
    clock[0] = WHEN + gate.RECENT_SIGN_IN + dt.timedelta(seconds=1)
    answer = signed_in.put("/v1/gate/pin", json={"pin": "1357"})
    assert answer.status_code == 403
    assert answer.json()["error"] == "sign_in_again"


def test_a_pin_must_be_four_digits(signed_in: TestClient) -> None:
    for bad in ("123", "12345", "abcd", "12 4", ""):
        answer = signed_in.put("/v1/gate/pin", json={"pin": bad})
        assert answer.status_code == 400, bad
        assert bad not in answer.text or bad == ""


def test_a_stranger_cannot_set_a_pin(client: TestClient) -> None:
    assert client.put("/v1/gate/pin", json={"pin": PIN}).status_code == 403


# --- opening the gate --------------------------------------------------------------------


def test_the_right_pin_opens_the_gate(gated: TestClient, engine: sa.Engine) -> None:
    answer = gated.post("/v1/gate:check", json={"pin": PIN})
    assert answer.status_code == 200
    assert answer.json()["ttl_s"] == 900
    token = answer.cookies[gate.GATE_COOKIE]
    with engine.begin() as connection:
        stored = connection.execute(sa.select(GateSession.sid_hash)).scalar_one()
    assert stored == sessions.digest(token), "the gate cookie is stored as a digest, like the session"


def test_the_gate_cookie_cannot_be_read_by_script(gated: TestClient) -> None:
    header = gated.post("/v1/gate:check", json={"pin": PIN}).headers["set-cookie"].lower()
    assert "httponly" in header
    assert "samesite=strict" in header


def test_checking_before_a_pin_exists_says_so(signed_in: TestClient) -> None:
    answer = signed_in.post("/v1/gate:check", json={"pin": PIN})
    assert answer.status_code == 409
    assert answer.json()["error"] == "no_pin"


def test_a_stranger_cannot_open_a_gate(client: TestClient) -> None:
    assert client.post("/v1/gate:check", json={"pin": PIN}).status_code == 401


# --- the backoff, which is what makes four digits defensible -----------------------------


def test_two_wrong_tries_do_not_lock(gated: TestClient, engine: sa.Engine) -> None:
    """Two slips are a person. The third is something else."""
    for _ in range(gate.FREE_ATTEMPTS):
        assert gated.post("/v1/gate:check", json={"pin": "0000"}).status_code == 401
    with engine.begin() as connection:
        locked = connection.execute(sa.select(Gate.locked_until)).scalar_one()
    assert locked is None
    assert gated.post("/v1/gate:check", json={"pin": PIN}).status_code == 200


def test_the_third_wrong_try_locks_the_gate(gated: TestClient) -> None:
    for _ in range(gate.FREE_ATTEMPTS + 1):
        gated.post("/v1/gate:check", json={"pin": "0000"})
    answer = gated.post("/v1/gate:check", json={"pin": PIN})
    assert answer.status_code == 429, "a lock that the right PIN walks through is not a lock"
    assert answer.json()["error"] == "gate_locked"


def test_the_lock_doubles_and_then_stops_doubling(
    gated: TestClient, engine: sa.Engine, clock: list[dt.datetime]
) -> None:
    """Doubling is what makes ten thousand guesses impractical; the cap is what stops a child's
    curiosity locking a parent out for a day."""
    seen: list[float] = []
    for _ in range(12):
        # Wait the current lock out before guessing again. A guess made *during* a lock is
        # refused without ever being checked, so it does not count -- which is deliberate: an
        # attacker who could extend the lock by guessing could keep a parent out of their own
        # dashboard forever. The first version of this test hammered through the lock and saw
        # the delay stuck at two seconds, which is the code being right and the test being wrong.
        now = clock[0]
        gated.post("/v1/gate:check", json={"pin": "0000"})
        with engine.begin() as connection:
            locked = connection.execute(sa.select(Gate.locked_until)).scalar_one()
        if locked is None:
            continue
        if isinstance(locked, str):
            locked = dt.datetime.fromisoformat(locked)
        if locked.tzinfo is None:
            locked = locked.replace(tzinfo=dt.UTC)
        seen.append((locked - now).total_seconds())
        clock[0] = locked + dt.timedelta(seconds=1)

    assert seen[:4] == [2, 4, 8, 16], seen
    assert seen[-1] == gate.MAX_LOCK_S, seen
    assert max(seen) == gate.MAX_LOCK_S


def test_the_lock_lifts_on_its_own(gated: TestClient, clock: list[dt.datetime]) -> None:
    for _ in range(gate.FREE_ATTEMPTS + 1):
        gated.post("/v1/gate:check", json={"pin": "0000"})
    assert gated.post("/v1/gate:check", json={"pin": PIN}).status_code == 429
    clock[0] = WHEN + dt.timedelta(seconds=gate.MAX_LOCK_S + 1)
    assert gated.post("/v1/gate:check", json={"pin": PIN}).status_code == 200


def test_a_good_pin_clears_the_count(gated: TestClient, engine: sa.Engine) -> None:
    gated.post("/v1/gate:check", json={"pin": "0000"})
    gated.post("/v1/gate:check", json={"pin": PIN})
    with engine.begin() as connection:
        attempts = connection.execute(sa.select(Gate.failed_attempts)).scalar_one()
    assert attempts == 0


def test_a_new_pin_clears_the_lock(gated: TestClient) -> None:
    """The recovery path has to work while locked out; that is when it is needed."""
    for _ in range(gate.FREE_ATTEMPTS + 1):
        gated.post("/v1/gate:check", json={"pin": "0000"})
    assert gated.post("/v1/gate:check", json={"pin": PIN}).status_code == 429
    assert gated.put("/v1/gate/pin", json={"pin": "1357"}).status_code == 204
    assert gated.post("/v1/gate:check", json={"pin": "1357"}).status_code == 200


def test_a_refusal_does_not_say_how_many_tries_are_left(gated: TestClient) -> None:
    """The count tells whoever is guessing how close the lock is. The parent already knows."""
    answer = gated.post("/v1/gate:check", json={"pin": "0000"})
    assert answer.json() == {"error": "bad_pin", "message": "That is not the PIN."}


# --- whose gate is it --------------------------------------------------------------------


def test_an_open_gate_belongs_to_the_parent_who_opened_it(
    gated: TestClient, engine: sa.Engine, provider: FakeIdentity
) -> None:
    """A real defect in the demo: checking only that *a* gate session existed let a second parent
    on the same device, or anyone who kept the cookie, walk through someone else's gate."""
    gated.post("/v1/gate:check", json={"pin": PIN})
    stolen = gated.cookies[gate.GATE_COOKIE]

    gated.delete("/v1/sessions")
    gated.post("/v1/accounts", json={"email": "other@example.test", "password": PASSWORD})
    for uid in list(provider._uids.values()):
        provider.verify(uid)
    gated.post("/v1/sessions", json={"email": "other@example.test", "password": PASSWORD})
    gated.cookies.set(gate.GATE_COOKIE, stolen)

    request = _request(gated, gate.GATE_COOKIE, stolen)
    assert gate.open_for(request, engine, WHEN) is None


def test_open_for_says_no_without_a_cookie(engine: sa.Engine) -> None:
    assert gate.open_for(_request(None, None, None), engine, WHEN) is None


def test_an_expired_gate_is_closed(gated: TestClient, engine: sa.Engine, clock: list[dt.datetime]) -> None:
    """Enforced on the way in, not by a sweep: a row waiting to be deleted must not still open."""
    gated.post("/v1/gate:check", json={"pin": PIN})
    token = gated.cookies[gate.GATE_COOKIE]
    request = _request(gated, gate.GATE_COOKIE, token, auth=gated.cookies[accounts.AUTH_COOKIE])
    assert gate.open_for(request, engine, WHEN) is not None
    assert gate.open_for(request, engine, WHEN + dt.timedelta(seconds=901)) is None


def test_closing_the_gate_deletes_the_row(gated: TestClient, engine: sa.Engine) -> None:
    gated.post("/v1/gate:check", json={"pin": PIN})
    assert gated.delete("/v1/gate").status_code == 204
    with engine.begin() as connection:
        assert connection.execute(sa.select(sa.func.count()).select_from(GateSession)).scalar_one() == 0


def test_closing_the_gate_leaves_the_parent_signed_in(gated: TestClient) -> None:
    """Leaving for a child surface drops the gate, not the session."""
    gated.post("/v1/gate:check", json={"pin": PIN})
    gated.delete("/v1/gate")
    assert gated.get("/v1/me").status_code == 200


def test_deleting_a_parent_takes_the_gate_sessions(
    gated: TestClient, engine: sa.Engine
) -> None:
    gated.post("/v1/gate:check", json={"pin": PIN})
    with engine.begin() as connection:
        connection.execute(sa.text("PRAGMA foreign_keys = ON"))
        connection.execute(sa.delete(AuthSession))
        connection.execute(sa.text("DELETE FROM parents"))
        left = connection.execute(sa.select(sa.func.count()).select_from(GateSession)).scalar_one()
    assert left == 0


def _request(client: TestClient | None, name: str | None, value: str | None, auth: str | None = None):
    """A bare request carrying the cookies `open_for` reads, so it can be called as a route would."""
    from starlette.datastructures import Headers
    from starlette.requests import Request

    jar: list[str] = []
    if name and value:
        jar.append(f"{name}={value}")
    if auth:
        jar.append(f"{accounts.AUTH_COOKIE}={auth}")
    elif client is not None and accounts.AUTH_COOKIE in client.cookies:
        jar.append(f"{accounts.AUTH_COOKIE}={client.cookies[accounts.AUTH_COOKIE]}")
    headers = Headers({"cookie": "; ".join(jar)}) if jar else Headers({})
    return Request({"type": "http", "headers": headers.raw, "method": "GET", "path": "/"})
