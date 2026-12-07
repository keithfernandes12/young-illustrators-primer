"""The parent gate: a four-digit PIN, checked by us, and the short-lived session it issues.

**The one part of authentication no identity provider does for us.** A provider answers "is this
the account holder?" once, at sign-in. The gate answers "is the grown-up holding the tablet right
now?", repeatedly, in front of a child — a different question with a different instrument.

**Why a PIN and not the password**, decided by the product owner on 2026-12-07 after the brief's
argument: a family tablet autofills the password, so *saved password plus one tap* is a button a
six-year-old can press, and that is the normal case rather than the edge case. Typing a full
password in front of a child several times a day teaches them the password. Four digits are weak
against an attacker with unlimited guesses and strong enough against the real threat model — a
curious seven-year-old with a few minutes — **and the backoff is what converts the first clause
into the second**. That is why `failed_attempts` and `locked_until` are columns here and not state
the client keeps.

**Why the work factor matters more here than anywhere.** Four digits are ten thousand guesses. A
fast hash would make a stolen `gates` table trivially reversible, so the PIN is hashed with
Argon2id from a maintained library — the opposite case to `sessions.py`, where a 256-bit random
token makes a deliberately slow hash pointless. The two live side by side and use different
algorithms on purpose; `tests/serving/test_models.py` keeps the distinction written down.

**The gate session is its own credential.** `auth_time` on a provider token is the obvious
mechanism and does not work: it records a *provider* sign-in, and a PIN checked here does not move
it, so every parent action would demand a full password re-authentication — exactly what the PIN
exists to avoid. So this issues a short-lived cookie of its own, with the TTL read from
`gates.gate_session_ttl_s` because brief §1 makes it a per-parent control rather than a constant.

**Setting a PIN needs a recent password sign-in**, not an open gate. Otherwise a gate that is open
for fifteen minutes is enough to change the secret that guards it, and the recovery path — a parent
who forgot the PIN re-authenticates and sets a new one — becomes a way to keep an open gate forever.

**What is not here.** `app/js/api.js` still sends a password to `/v1/gate:check`, because the demo
harness is still the thing being shown and it is the provider there. Switching the client and the
demo to a PIN is one function and the field it reads, and it belongs with the slice that does both
together rather than half of it here.
"""

from __future__ import annotations

import datetime as dt
from collections.abc import Callable

import sqlalchemy as sa
from argon2 import PasswordHasher
from argon2.exceptions import InvalidHashError, VerifyMismatchError
from fastapi import FastAPI, Request, Response
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from primer.serving import sessions
from primer.serving.accounts import AUTH_COOKIE, fail
from primer.serving.models import AuthSession, Gate, GateSession

#: The gate's own cookie, separate from the sign-in one: they have different lifetimes and a
#: child surface drops this one without signing the parent out.
GATE_COOKIE = "yip_gate"

#: Exactly four digits. A longer PIN is not the defence — the backoff is — and a parent typing a
#: long number in front of an impatient child will pick a worse one.
PIN_LENGTH = 4

#: Failures before the lock starts. Two slips are a person; the third is something else.
FREE_ATTEMPTS = 2

#: The lock, in seconds: 2 ** (attempts - 2), capped. Doubling is what makes ten thousand guesses
#: impractical; the cap is what stops a parent being locked out for a day by a child who tried.
MAX_LOCK_S = 300

#: How recent a sign-in must be to set or change the PIN. Short enough that a borrowed tablet does
#: not qualify, long enough to sign in and find the setting.
RECENT_SIGN_IN = dt.timedelta(minutes=10)

#: Argon2id with the library's own defaults, which it keeps current; naming parameters here would
#: pin them to what was sensible on the day this was written.
HASHER = PasswordHasher()


class Pin(BaseModel):
    model_config = ConfigDict(extra="forbid")

    pin: str = Field(min_length=PIN_LENGTH, max_length=PIN_LENGTH, pattern=r"^\d{4}$")


def _pin(raw: object) -> Pin | JSONResponse:
    try:
        return Pin.model_validate(raw)
    except ValidationError:
        # Not Pydantic's report: it quotes the input, and the input is the PIN.
        return fail(400, "bad_pin", "A PIN is four digits.")


def register(
    app: FastAPI,
    *,
    engine: Callable[[], sa.Engine] | None = None,
    now: Callable[[], dt.datetime] = lambda: dt.datetime.now(dt.UTC),
    secure_cookie: bool = True,
) -> None:
    """Add the gate routes to `app`."""
    from primer.serving import db as db_module

    make_engine = engine or db_module.engine
    held: dict[str, sa.Engine] = {}

    def database() -> sa.Engine:
        if "engine" not in held:
            held["engine"] = make_engine()
        return held["engine"]

    @app.put("/v1/gate/pin")
    async def set_pin(request: Request) -> Response:
        """Set or replace the PIN. Requires a recent password sign-in, never an open gate."""
        body = _pin(await request.json())
        if isinstance(body, JSONResponse):
            return body
        moment = now()
        uid = _recently_signed_in(request, database(), moment)
        if uid is None:
            return fail(403, "sign_in_again", "Sign in again to change the PIN.")
        with database().begin() as connection:
            connection.execute(
                sa.update(Gate)
                .where(Gate.uid == uid)
                .values(
                    pin_hash=HASHER.hash(body.pin),
                    pin_set_at=moment,
                    # A new PIN clears the lock: the parent has just proved who they are with the
                    # stronger credential, and leaving them locked out would make the recovery
                    # path useless exactly when it is needed.
                    failed_attempts=0,
                    locked_until=None,
                )
            )
        return Response(status_code=204)

    @app.post("/v1/gate:check")
    async def check(request: Request) -> Response:
        """Check the PIN and open the gate."""
        body = _pin(await request.json())
        if isinstance(body, JSONResponse):
            return body
        moment = now()
        uid = _signed_in(request, database(), moment)
        if uid is None:
            return fail(401, "not_signed_in", "Sign in to continue.")

        with database().begin() as connection:
            row = connection.execute(
                sa.select(Gate.pin_hash, Gate.failed_attempts, Gate.locked_until).where(
                    Gate.uid == uid
                )
            ).one_or_none()
        if row is None or row.pin_hash is None:
            return fail(409, "no_pin", "Set a PIN first.")
        if _locked(row.locked_until, moment):
            return fail(429, "gate_locked", "Too many tries. Wait a moment and try again.")

        try:
            HASHER.verify(row.pin_hash, body.pin)
        except (VerifyMismatchError, InvalidHashError):
            attempts = (row.failed_attempts or 0) + 1
            with database().begin() as connection:
                connection.execute(
                    sa.update(Gate)
                    .where(Gate.uid == uid)
                    .values(failed_attempts=attempts, locked_until=_lock(attempts, moment))
                )
            # The count is not returned. It tells whoever is guessing how close the lock is, and
            # the parent already knows how many times they have tried.
            return fail(401, "bad_pin", "That is not the PIN.")

        ttl = _ttl(database(), uid)
        session = sessions.new_session()
        with database().begin() as connection:
            connection.execute(
                sa.update(Gate)
                .where(Gate.uid == uid)
                .values(failed_attempts=0, locked_until=None)
            )
            connection.execute(
                sa.insert(GateSession).values(
                    sid_hash=session.sid_hash, uid=uid, expires_at=moment + ttl
                )
            )
        answer = JSONResponse({"open": True, "ttl_s": int(ttl.total_seconds())})
        answer.set_cookie(
            GATE_COOKIE,
            session.token,
            httponly=True,
            secure=secure_cookie,
            samesite="strict",
            path="/",
            max_age=int(ttl.total_seconds()),
        )
        return answer

    @app.delete("/v1/gate")
    def close(request: Request) -> Response:
        """Close the gate. Called when a child surface opens, and on the way out.

        The row goes before the cookie, for the reason sign-out gives: a cleared cookie over a
        surviving row is a gate that is still open for whoever kept the token.
        """
        token = request.cookies.get(GATE_COOKIE)
        if token:
            with database().begin() as connection:
                connection.execute(
                    sa.delete(GateSession).where(
                        GateSession.sid_hash == sessions.digest(token)
                    )
                )
        answer = Response(status_code=204)
        answer.delete_cookie(GATE_COOKIE, path="/")
        return answer


def open_for(request: Request, engine: sa.Engine, moment: dt.datetime) -> str | None:
    """The uid whose gate is open on this request, or None.

    **This is what a parent endpoint must call.** Brief §7: the gate is an authentication step,
    not a navigation step — protecting the route while leaving the endpoints behind it open is the
    failure worth naming. It is deliberately a plain function rather than a FastAPI dependency, so
    that it reads the same from a route, a background task or a test.

    The gate must belong to the signed-in parent. Checking only that *a* gate session exists was a
    real defect in the demo: a second parent on the same device, or anyone who kept the cookie,
    walked through a gate that was not theirs.
    """
    token = request.cookies.get(GATE_COOKIE)
    if not token:
        return None
    signed_in = _signed_in(request, engine, moment)
    if signed_in is None:
        return None
    with engine.begin() as connection:
        row = connection.execute(
            sa.select(GateSession.uid, GateSession.expires_at).where(
                GateSession.sid_hash == sessions.digest(token)
            )
        ).one_or_none()
    if row is None or str(row.uid) != signed_in:
        return None
    if _expired(row.expires_at, moment):
        return None
    return signed_in


def _ttl(engine: sa.Engine, uid: str) -> dt.timedelta:
    """How long this parent's gate stays open. A column, because brief §1 makes it the control a
    parent or a future policy will want to shorten."""
    with engine.begin() as connection:
        seconds = connection.execute(
            sa.select(Gate.gate_session_ttl_s).where(Gate.uid == uid)
        ).scalar_one_or_none()
    return dt.timedelta(seconds=int(seconds or 900))


def _lock(attempts: int, moment: dt.datetime) -> dt.datetime | None:
    """When the lock lifts, or None while the parent still has free attempts."""
    if attempts <= FREE_ATTEMPTS:
        return None
    return moment + dt.timedelta(seconds=min(2 ** (attempts - FREE_ATTEMPTS), MAX_LOCK_S))


def _locked(locked_until: dt.datetime | None, moment: dt.datetime) -> bool:
    return locked_until is not None and not _expired(locked_until, moment)


def _expired(when: dt.datetime | str | None, moment: dt.datetime) -> bool:
    """Whether `when` has passed. SQLite hands back a string where Postgres hands back a datetime,
    and a naive value is read as UTC rather than guessed at."""
    if when is None:
        return True
    if isinstance(when, str):
        when = dt.datetime.fromisoformat(when)
    if when.tzinfo is None:
        when = when.replace(tzinfo=dt.UTC)
    return when <= moment


def _signed_in(request: Request, engine: sa.Engine, moment: dt.datetime) -> str | None:
    token = request.cookies.get(AUTH_COOKIE)
    if not token:
        return None
    with engine.begin() as connection:
        row = connection.execute(
            sa.select(AuthSession.uid, AuthSession.expires_at).where(
                AuthSession.sid_hash == sessions.digest(token)
            )
        ).one_or_none()
    if row is None or _expired(row.expires_at, moment):
        return None
    return str(row.uid)


def _recently_signed_in(request: Request, engine: sa.Engine, moment: dt.datetime) -> str | None:
    """Signed in, and signed in *recently* — the stronger credential the PIN's recovery path needs.

    Read from `auth_sessions.created_at` rather than from a provider token's `auth_time`: this
    product holds no provider token, and the row it does hold knows when the password was typed.
    """
    token = request.cookies.get(AUTH_COOKIE)
    if not token:
        return None
    with engine.begin() as connection:
        row = connection.execute(
            sa.select(AuthSession.uid, AuthSession.created_at, AuthSession.expires_at).where(
                AuthSession.sid_hash == sessions.digest(token)
            )
        ).one_or_none()
    if row is None or _expired(row.expires_at, moment):
        return None
    created = row.created_at
    if isinstance(created, str):
        created = dt.datetime.fromisoformat(created)
    if created.tzinfo is None:
        created = created.replace(tzinfo=dt.UTC)
    if moment - created > RECENT_SIGN_IN:
        return None
    return str(row.uid)
