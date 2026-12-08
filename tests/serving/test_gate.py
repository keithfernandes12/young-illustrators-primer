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
    # The last is four Arabic-Indic digits: `\d` matched them, and they hash differently from
    # the same-looking ASCII PIN, so a PIN set on one keyboard would fail on another.
    for bad in ("123", "12345", "abcd", "12 4", "", "\u0662\u0664\u0666\u0668"):
        answer = signed_in.put("/v1/gate/pin", json={"pin": bad})
        assert answer.status_code == 400, bad
        if bad:
            assert bad not in answer.text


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
    assert gate.open_for(request, engine, WHEN) == _uid(engine)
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


# --- review round 1 (G1-G13) ----------------------------------------------------------------


class _Hasher:
    """The real hasher with chosen methods replaced. `PasswordHasher` refuses attribute
    assignment, so a test swaps the module's whole `HASHER` instead."""

    def __init__(self, **replaced: object) -> None:
        self._real = gate.HASHER
        self._replaced = replaced

    def __getattr__(self, name: str) -> object:
        return self._replaced.get(name, getattr(self._real, name))


def _uid(engine: sa.Engine) -> str:
    with engine.begin() as connection:
        return str(connection.execute(sa.select(Gate.uid)).scalar_one())


def _gate_row(engine: sa.Engine) -> sa.Row[tuple[int, dt.datetime | None]]:
    with engine.begin() as connection:
        return connection.execute(sa.select(Gate.failed_attempts, Gate.locked_until)).one()


def _count(engine: sa.Engine, table: type) -> int:
    with engine.begin() as connection:
        return int(connection.execute(sa.select(sa.func.count()).select_from(table)).scalar_one())


def test_a_lock_another_request_wrote_survives_a_failed_guess(
    gated: TestClient, engine: sa.Engine, monkeypatch: pytest.MonkeyPatch
) -> None:
    """G1: the lost update. A guess is checked while a parallel request (another Cloud Run
    instance) writes a count of ten and a five-minute lock. The miss used to write `count + 1`
    and a recomputed lock over the top, erasing both."""
    locked = WHEN + dt.timedelta(seconds=gate.MAX_LOCK_S)
    real = gate.HASHER.verify

    def rival_then_miss(hashed: str, pin: str) -> bool:
        with engine.begin() as connection:
            connection.execute(sa.update(Gate).values(failed_attempts=10, locked_until=locked))
        return real(hashed, pin)

    monkeypatch.setattr(gate, "HASHER", _Hasher(verify=rival_then_miss))
    answer = gated.post("/v1/gate:check", json={"pin": "0000"})
    assert answer.status_code == 401
    attempts, until = _gate_row(engine)
    assert attempts == 10, "the rival's count was overwritten"
    assert until is not None, "the rival's lock was erased"


def test_a_guess_that_loses_the_race_is_charged_on_top_not_instead(
    gated: TestClient, engine: sa.Engine, monkeypatch: pytest.MonkeyPatch
) -> None:
    """G1: two guesses read the same count. The second must find the row moved and be charged
    after the first, so two guesses cost two attempts and not one."""
    real = gate._locked
    state = {"rival": True}

    def rival_between_read_and_claim(*args: object) -> bool:
        if state["rival"]:
            state["rival"] = False
            with engine.begin() as connection:
                connection.execute(sa.update(Gate).values(failed_attempts=Gate.failed_attempts + 1))
        return real(*args)  # type: ignore[arg-type]

    monkeypatch.setattr(gate, "_locked", rival_between_read_and_claim)
    assert gated.post("/v1/gate:check", json={"pin": "0000"}).status_code == 401
    assert _gate_row(engine).failed_attempts == 2


def test_a_guess_during_a_lock_changes_nothing_and_says_how_long(
    gated: TestClient, engine: sa.Engine
) -> None:
    for _ in range(3):
        gated.post("/v1/gate:check", json={"pin": "0000"})
    before = _gate_row(engine)
    answer = gated.post("/v1/gate:check", json={"pin": "0000"})
    assert answer.status_code == 429
    assert int(answer.headers["retry-after"]) >= 1
    assert _gate_row(engine) == before


def test_a_good_guess_is_charged_first_and_then_cleared(
    gated: TestClient, engine: sa.Engine, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The charge precedes the check, so a check that crashes still cost an attempt."""

    def boom(hashed: str, pin: str) -> bool:
        raise RuntimeError("verifier down")

    monkeypatch.setattr(gate, "HASHER", _Hasher(verify=boom))
    with pytest.raises(RuntimeError):
        gated.post("/v1/gate:check", json={"pin": PIN})
    assert _gate_row(engine).failed_attempts == 1


def test_changing_the_pin_closes_every_open_gate(gated: TestClient, engine: sa.Engine) -> None:
    """G3: a changed PIN usually means the old one leaked."""
    gated.post("/v1/gate:check", json={"pin": PIN})
    assert _count(engine, GateSession) == 1
    assert gated.put("/v1/gate/pin", json={"pin": "1357"}).status_code == 204
    assert _count(engine, GateSession) == 0


def test_the_per_parent_ttl_is_read(gated: TestClient, engine: sa.Engine) -> None:
    """G4: the column is the control the brief promises; hard-coding 900 used to pass."""
    with engine.begin() as connection:
        connection.execute(sa.update(Gate).values(gate_session_ttl_s=60))
    answer = gated.post("/v1/gate:check", json={"pin": PIN})
    assert answer.json()["ttl_s"] == 60
    assert "max-age=60" in answer.headers["set-cookie"].lower()
    request = _request(gated, gate.GATE_COOKIE, gated.cookies[gate.GATE_COOKIE])
    assert gate.open_for(request, engine, WHEN + dt.timedelta(seconds=59)) is not None
    assert gate.open_for(request, engine, WHEN + dt.timedelta(seconds=61)) is None


def test_a_ttl_of_zero_is_not_replaced_by_the_default(gated: TestClient, engine: sa.Engine) -> None:
    with engine.begin() as connection:
        connection.execute(sa.update(Gate).values(gate_session_ttl_s=0))
    assert gated.post("/v1/gate:check", json={"pin": PIN}).json()["ttl_s"] == 0


def test_the_production_cookies_are_secure_and_http_only(
    engine: sa.Engine, provider: FakeIdentity
) -> None:
    """G5: every fixture passes `secure_cookie=False`; this one leaves the defaults alone."""
    app = FastAPI()
    accounts.register(app, provider=lambda: provider, engine=lambda: engine, now=lambda: WHEN)
    gate.register(app, engine=lambda: engine, now=lambda: WHEN)
    with TestClient(app, base_url="https://testserver") as client:
        client.post("/v1/accounts", json={"email": EMAIL, "password": PASSWORD})
        for uid in list(provider._uids.values()):
            provider.verify(uid)
        signed = client.post("/v1/sessions", json={"email": EMAIL, "password": PASSWORD})
        assert client.put("/v1/gate/pin", json={"pin": PIN}).status_code == 204
        opened = client.post("/v1/gate:check", json={"pin": PIN})
    for answer in (signed, opened):
        header = answer.headers["set-cookie"].lower()
        assert "secure" in header
        assert "httponly" in header
        assert "samesite=strict" in header


def test_signing_out_closes_the_gate(gated: TestClient, engine: sa.Engine) -> None:
    """G7: otherwise a password alone, inside the TTL, walks through the door the PIN guards."""
    gated.post("/v1/gate:check", json={"pin": PIN})
    gated.delete("/v1/sessions")
    assert _count(engine, GateSession) == 0


def test_signing_in_again_closes_an_earlier_gate(
    gated: TestClient, engine: sa.Engine
) -> None:
    gated.post("/v1/gate:check", json={"pin": PIN})
    old_gate = gated.cookies[gate.GATE_COOKIE]
    gated.post("/v1/sessions", json={"email": EMAIL, "password": PASSWORD})
    request = _request(gated, gate.GATE_COOKIE, old_gate)
    assert gate.open_for(request, engine, WHEN) is None
    assert _count(engine, GateSession) == 0


def test_a_parent_mid_erasure_cannot_set_a_pin_or_open_a_gate(
    gated: TestClient, engine: sa.Engine
) -> None:
    from primer.serving.models import Parent

    with engine.begin() as connection:
        connection.execute(sa.update(Parent).values(status="deletion_requested"))
    assert gated.post("/v1/gate:check", json={"pin": PIN}).status_code == 401
    assert gated.put("/v1/gate/pin", json={"pin": PIN}).status_code == 403


def test_lapsed_gates_are_swept_when_a_new_one_opens(
    gated: TestClient, engine: sa.Engine, clock: list[dt.datetime]
) -> None:
    """G8: one row per successful check, never deleted, was a table that only grew."""
    for _ in range(3):
        gated.post("/v1/gate:check", json={"pin": PIN})
        clock[0] += dt.timedelta(seconds=1000)
    assert _count(engine, GateSession) == 1


@pytest.mark.parametrize("path", ["/v1/gate/pin", "/v1/gate:check"])
def test_a_malformed_body_is_a_400_and_not_quoted(signed_in: TestClient, path: str) -> None:
    """G9."""
    send = signed_in.put if path.endswith("pin") else signed_in.post
    answer = send(path, content=b"{nope", headers={"content-type": "application/json"})
    assert answer.status_code == 400
    assert "nope" not in answer.text


@pytest.mark.parametrize("path", ["/v1/gate/pin", "/v1/gate:check"])
def test_a_text_plain_body_is_refused(signed_in: TestClient, path: str) -> None:
    send = signed_in.put if path.endswith("pin") else signed_in.post
    answer = send(path, content=b'{"pin": "2468"}', headers={"content-type": "text/plain"})
    assert answer.status_code == 415


def test_a_stale_hash_is_upgraded_on_a_good_check(
    gated: TestClient, engine: sa.Engine, monkeypatch: pytest.MonkeyPatch
) -> None:
    """G10: the docstring says the library keeps parameters current; that only holds if a hash
    made under older ones is rewritten when its owner proves the PIN."""
    with engine.begin() as connection:
        before = connection.execute(sa.select(Gate.pin_hash)).scalar_one()
    monkeypatch.setattr(gate, "HASHER", _Hasher(check_needs_rehash=lambda hashed: True))
    assert gated.post("/v1/gate:check", json={"pin": PIN}).status_code == 200
    with engine.begin() as connection:
        after = connection.execute(sa.select(Gate.pin_hash)).scalar_one()
    assert after != before
    gate.HASHER.verify(after, PIN)


def test_setting_a_pin_with_no_gate_row_is_not_a_silent_204(
    signed_in: TestClient, engine: sa.Engine
) -> None:
    """G12: an UPDATE that matched nothing used to answer 204."""
    with engine.begin() as connection:
        connection.execute(sa.delete(Gate))
    assert signed_in.put("/v1/gate/pin", json={"pin": PIN}).status_code == 409


def test_the_pin_check_never_runs_on_the_event_loop(
    gated: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    """G2: Argon2 is 64 MiB and tens of milliseconds; on the loop it stalls every request."""
    import asyncio

    seen: list[bool] = []
    real = gate.HASHER.verify

    def watching(hashed: str, pin: str) -> bool:
        try:
            asyncio.get_running_loop()
        except RuntimeError:
            seen.append(False)
        else:
            seen.append(True)
        return real(hashed, pin)

    monkeypatch.setattr(gate, "HASHER", _Hasher(verify=watching))
    assert gated.post("/v1/gate:check", json={"pin": PIN}).status_code == 200
    assert seen == [False]


def test_a_burst_that_keeps_losing_the_race_is_busy_not_locked(
    gated: TestClient, engine: sa.Engine, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Contention is not a lockout: it must not say "too many tries", and it must not charge."""
    real = gate._locked

    def always_a_rival(*args: object) -> bool:
        with engine.begin() as connection:
            connection.execute(sa.update(Gate).values(failed_attempts=Gate.failed_attempts + 1))
        return real(*args)  # type: ignore[arg-type]

    monkeypatch.setattr(gate, "_locked", always_a_rival)
    answer = gated.post("/v1/gate:check", json={"pin": PIN})
    assert answer.status_code == 429
    assert answer.json()["error"] == "gate_busy"


def test_a_pin_changed_during_the_check_is_not_undone_or_bypassed(
    gated: TestClient, engine: sa.Engine, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A rival (a PIN change on another instance) commits while Argon2 verifies the old PIN. The
    success write used to be `WHERE uid`, so an upgraded old hash overwrote the new PIN and the
    old PIN still opened a gate inserted after the change had deleted them all."""
    real = gate.HASHER.verify
    new_hash = gate.HASHER.hash("1357")

    def change_pin_mid_verify(hashed: str, pin: str) -> bool:
        result = real(hashed, pin)
        with engine.begin() as connection:
            connection.execute(sa.update(Gate).values(pin_hash=new_hash))
            connection.execute(sa.delete(GateSession))
        return result

    monkeypatch.setattr(
        gate,
        "HASHER",
        _Hasher(verify=change_pin_mid_verify, check_needs_rehash=lambda hashed: True),
    )
    answer = gated.post("/v1/gate:check", json={"pin": PIN})
    assert answer.status_code == 429
    assert answer.json()["error"] == "gate_busy"
    assert gate.GATE_COOKIE not in answer.cookies
    assert _count(engine, GateSession) == 0
    with engine.begin() as connection:
        assert connection.execute(sa.select(Gate.pin_hash)).scalar_one() == new_hash


def test_setting_a_pin_never_runs_on_the_event_loop(
    signed_in: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`HASHER.hash` is as heavy as `verify`."""
    import asyncio

    seen: list[bool] = []
    real = gate.HASHER.hash

    def watching(pin: str) -> str:
        try:
            asyncio.get_running_loop()
        except RuntimeError:
            seen.append(False)
        else:
            seen.append(True)
        return real(pin)

    monkeypatch.setattr(gate, "HASHER", _Hasher(hash=watching))
    assert signed_in.put("/v1/gate/pin", json={"pin": PIN}).status_code == 204
    assert seen == [False]


def test_a_new_pin_clears_the_count_as_well_as_the_lock(
    gated: TestClient, engine: sa.Engine
) -> None:
    """A parent who recovers while locked at five must not be locked again by their first typo."""
    for _ in range(5):
        gated.post("/v1/gate:check", json={"pin": "0000"})
    assert _gate_row(engine).failed_attempts >= 3
    assert gated.put("/v1/gate/pin", json={"pin": "1357"}).status_code == 204
    row = _gate_row(engine)
    assert row.failed_attempts == 0
    assert row.locked_until is None


def test_a_lock_written_without_moving_the_count_still_stops_the_charge(
    gated: TestClient, engine: sa.Engine, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The claim's `locked_until` predicate: a lock appears between the read and the claim while
    the count stays put. The claim must lose, the retry must see the lock, and nothing is charged."""
    real = gate._locked
    state = {"rival": True}
    until = WHEN + dt.timedelta(seconds=120)

    def lock_between_read_and_claim(
        locked_until: dt.datetime | str | None, moment: dt.datetime
    ) -> bool:
        if state["rival"]:
            state["rival"] = False
            with engine.begin() as connection:
                connection.execute(sa.update(Gate).values(locked_until=until))
        return real(locked_until, moment)

    monkeypatch.setattr(gate, "_locked", lock_between_read_and_claim)
    answer = gated.post("/v1/gate:check", json={"pin": "0000"})
    assert answer.status_code == 429
    assert answer.json()["error"] == "gate_locked"
    assert _gate_row(engine).failed_attempts == 0


def test_a_correct_pin_rehashed_by_another_request_is_busy_not_wrong(
    gated: TestClient, engine: sa.Engine, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Two requests verify against the same stale hash; the first upgrades it. The second must not
    call a correct PIN wrong, and must not open a gate on a row that moved."""
    real = gate.HASHER.verify

    def rival_rehashes_same_pin(hashed: str, pin: str) -> bool:
        result = real(hashed, pin)
        with engine.begin() as connection:
            connection.execute(sa.update(Gate).values(pin_hash=gate.HASHER.hash(PIN)))
        return result

    monkeypatch.setattr(gate, "HASHER", _Hasher(verify=rival_rehashes_same_pin))
    answer = gated.post("/v1/gate:check", json={"pin": PIN})
    assert answer.json()["error"] == "gate_busy"
    assert _count(engine, GateSession) == 0


def test_a_parent_refused_for_erasure_loses_the_gate_they_had_open(
    gated: TestClient, engine: sa.Engine
) -> None:
    from primer.serving.models import Parent

    gated.post("/v1/gate:check", json={"pin": PIN})
    assert _count(engine, GateSession) == 1
    with engine.begin() as connection:
        connection.execute(sa.update(Parent).values(status="deleted"))
    assert gated.post("/v1/sessions", json={"email": EMAIL, "password": PASSWORD}).status_code == 403
    assert _count(engine, GateSession) == 0
