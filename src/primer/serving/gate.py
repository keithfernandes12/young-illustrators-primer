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

**That recovery path is a demo-only compromise, by the owner's dated decision of 2026-12-07 in
`docs/plans/app-database.md`.** On a family tablet with an autofilled password a child can sign
in, set a PIN of their own and open the gate. Before a family who is not in the room uses this,
changing an established PIN must require the old PIN, and forgetting it must go out of band
through the provider's email, never through "sign in again". The next slice inherits that.

**What is not here.** `app/js/api.js` still sends a password to `/v1/gate:check`, because the demo
harness is still the thing being shown and it is the provider there. Switching the client and the
demo to a PIN is one function and the field it reads, and it belongs with the slice that does both
together rather than half of it here.
"""

from __future__ import annotations

import datetime as dt
import math
from collections.abc import Callable

import sqlalchemy as sa
from argon2 import PasswordHasher
from argon2.exceptions import InvalidHashError, VerifyMismatchError
from fastapi import FastAPI, Request, Response
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field
from starlette.concurrency import run_in_threadpool

from primer.serving import sessions
from primer.serving.accounts import session_of, signed_in
from primer.serving.answers import fail, read_json
from primer.serving.models import DEFAULT_GATE_TTL_S, Gate, GateSession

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

#: How many times a guess re-reads the counter after another request moved it first. Each retry
#: is a guess that is still charged exactly once; running out means a burst of simultaneous
#: guesses, answered as `gate_busy` and not as `gate_locked`: it is contention, not a lockout, and
#: a parent double-tapping must not be told they have been locked out.
CLAIM_TRIES = 3

#: Argon2id with the library's own defaults, which it keeps current; naming parameters here would
#: pin them to what was sensible on the day this was written.
HASHER = PasswordHasher()


class Pin(BaseModel):
    model_config = ConfigDict(extra="forbid")

    # `[0-9]`, not `\d`: `\d` accepts Arabic-Indic and other Unicode digits, which hash to
    # different bytes than the same-looking PIN typed on another keyboard.
    pin: str = Field(min_length=PIN_LENGTH, max_length=PIN_LENGTH, pattern=r"^[0-9]{4}$")


async def _pin(request: Request) -> Pin | JSONResponse:
    # Not Pydantic's report: it quotes the input, and the input is the PIN.
    return await read_json(request, Pin, refusal=("bad_pin", "A PIN is four digits."))


def register(
    app: FastAPI,
    *,
    engine: Callable[[], sa.Engine] | None = None,
    now: Callable[[], dt.datetime] = lambda: dt.datetime.now(dt.UTC),
    secure_cookie: bool = True,
) -> None:
    """Add the gate routes to `app`.

    The handlers read their body on the event loop and do the rest in a worker thread: Argon2 is
    tens of milliseconds and 64 MiB, and a synchronous database call is a stall, and neither
    should sit in front of a child's drawing request.
    """
    from primer.serving import db as db_module

    make_engine = engine or db_module.engine
    held: dict[str, sa.Engine] = {}

    def database() -> sa.Engine:
        if "engine" not in held:
            held["engine"] = make_engine()
        return held["engine"]

    def set_pin_now(request: Request, body: Pin) -> Response:
        moment = now()
        row = session_of(request, database(), moment)
        if row is None or not _recent(row.created_at, moment):
            return fail(403, "sign_in_again", "Sign in again to change the PIN.")
        uid = str(row.uid)
        with database().begin() as connection:
            changed = connection.execute(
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
            ).rowcount
            if changed == 0:
                return fail(409, "no_gate", "Sign in again to change the PIN.")
            # A PIN change usually means the old PIN leaked: a gate it opened dies with it.
            connection.execute(sa.delete(GateSession).where(GateSession.uid == uid))
        return Response(status_code=204)

    @app.put("/v1/gate/pin")
    async def set_pin(request: Request) -> Response:
        """Set or replace the PIN. Requires a recent password sign-in, never an open gate."""
        body = await _pin(request)
        if isinstance(body, JSONResponse):
            return body
        return await run_in_threadpool(set_pin_now, request, body)

    def charge(uid: str, moment: dt.datetime) -> tuple[str | None, JSONResponse | None]:
        """Take one attempt from the counter, *before* the guess is checked.

        Returns the stored hash to check against, or the answer to send instead. The charge is a
        compare-and-swap on the count that was read, so two requests that read the same count
        cannot both pass: the second finds the row moved, re-reads, and is charged on top. The
        earlier version read the count, ran Argon2 outside any transaction and then wrote
        `count + 1`, so concurrent guesses were all checked and the counter went up by one, and a
        lock another request had just written was overwritten.
        """
        for _ in range(CLAIM_TRIES):
            with database().begin() as connection:
                row = connection.execute(
                    sa.select(Gate.pin_hash, Gate.failed_attempts, Gate.locked_until).where(
                        Gate.uid == uid
                    )
                ).one_or_none()
                if row is None or row.pin_hash is None:
                    return None, fail(409, "no_pin", "Set a PIN first.")
                if _locked(row.locked_until, moment):
                    return None, _locked_answer(row.locked_until, moment)
                seen = row.failed_attempts or 0
                taken = connection.execute(
                    sa.update(Gate)
                    .where(
                        Gate.uid == uid,
                        Gate.failed_attempts == seen,
                        sa.or_(Gate.locked_until.is_(None), Gate.locked_until <= moment),
                    )
                    .values(failed_attempts=seen + 1, locked_until=_lock(seen + 1, moment))
                ).rowcount
            if taken:
                return str(row.pin_hash), None
        return None, fail(429, "gate_busy", "That was a lot at once. Try again in a moment.")

    def check_now(request: Request, body: Pin) -> Response:
        moment = now()
        uid = signed_in(request, database(), moment)
        if uid is None:
            return fail(401, "not_signed_in", "Sign in to continue.")

        pin_hash, refusal = charge(uid, moment)
        if refusal is not None or pin_hash is None:
            return refusal or fail(409, "no_pin", "Set a PIN first.")

        try:
            HASHER.verify(pin_hash, body.pin)
        except (VerifyMismatchError, InvalidHashError):
            # Already charged above. The count is not returned: it tells whoever is guessing how
            # close the lock is, and the parent already knows how many times they have tried.
            return fail(401, "bad_pin", "That is not the PIN.")

        ttl = _ttl(database(), uid)
        session = sessions.new_session()
        with database().begin() as connection:
            values: dict[str, object] = {"failed_attempts": 0, "locked_until": None}
            if HASHER.check_needs_rehash(pin_hash):
                values["pin_hash"] = HASHER.hash(body.pin)
            # For the hash that was *verified*, not for the row: Argon2 runs between the charge
            # and here, outside any transaction, and a PIN changed in that window must neither be
            # overwritten by an upgrade of the old one nor let the old PIN open a gate (the change
            # deleted every gate session, and this one would be inserted after it).
            stale = connection.execute(
                sa.update(Gate).where(Gate.uid == uid, Gate.pin_hash == pin_hash).values(**values)
            ).rowcount
            if stale == 0:
                # The row moved while Argon2 ran (a PIN change, or another request upgrading the
                # same hash). Nothing is opened and nothing written; the answer is contention,
                # not "wrong PIN", because the PIN this request checked may well have been right.
                return fail(429, "gate_busy", "That was a lot at once. Try again in a moment.")
            # Bound the table: this parent's gates that have already lapsed are dead weight.
            connection.execute(
                sa.delete(GateSession).where(
                    GateSession.uid == uid, GateSession.expires_at <= moment
                )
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

    @app.post("/v1/gate:check")
    async def check(request: Request) -> Response:
        """Check the PIN and open the gate."""
        body = await _pin(request)
        if isinstance(body, JSONResponse):
            return body
        return await run_in_threadpool(check_now, request, body)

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
        answer.delete_cookie(
            GATE_COOKIE, path="/", httponly=True, secure=secure_cookie, samesite="strict"
        )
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
    parent = signed_in(request, engine, moment)
    if parent is None:
        return None
    with engine.begin() as connection:
        row = connection.execute(
            sa.select(GateSession.uid, GateSession.expires_at).where(
                GateSession.sid_hash == sessions.digest(token)
            )
        ).one_or_none()
    if row is None or str(row.uid) != parent:
        return None
    if _expired(row.expires_at, moment):
        return None
    return parent


def _ttl(engine: sa.Engine, uid: str) -> dt.timedelta:
    """How long this parent's gate stays open. A column, because brief §1 makes it the control a
    parent or a future policy will want to shorten. Only a missing value takes the default: a
    stored 0 is a parent who wants no gate time, not an unset field."""
    with engine.begin() as connection:
        seconds = connection.execute(
            sa.select(Gate.gate_session_ttl_s).where(Gate.uid == uid)
        ).scalar_one_or_none()
    return dt.timedelta(seconds=DEFAULT_GATE_TTL_S if seconds is None else int(seconds))


def _lock(attempts: int, moment: dt.datetime) -> dt.datetime | None:
    """When the lock lifts, or None while the parent still has free attempts."""
    if attempts <= FREE_ATTEMPTS:
        return None
    return moment + dt.timedelta(seconds=min(2 ** (attempts - FREE_ATTEMPTS), MAX_LOCK_S))


def _locked(locked_until: dt.datetime | str | None, moment: dt.datetime) -> bool:
    return locked_until is not None and not _expired(locked_until, moment)


def _locked_answer(locked_until: dt.datetime | str | None, moment: dt.datetime) -> JSONResponse:
    """429, with how long to wait: a screen can tell a child the gate is closed for a few seconds
    instead of leaving a parent to guess."""
    answer = fail(429, "gate_locked", "Too many tries. Wait a moment and try again.")
    if locked_until is not None:
        when = _aware(locked_until)
        answer.headers["Retry-After"] = str(max(1, math.ceil((when - moment).total_seconds())))
    return answer


def _aware(when: dt.datetime | str) -> dt.datetime:
    """SQLite hands back a string where Postgres hands back a datetime, and a naive value is read
    as UTC rather than guessed at."""
    if isinstance(when, str):
        when = dt.datetime.fromisoformat(when)
    if when.tzinfo is None:
        when = when.replace(tzinfo=dt.UTC)
    return when


def _expired(when: dt.datetime | str | None, moment: dt.datetime) -> bool:
    """Whether `when` has passed."""
    if when is None:
        return True
    return _aware(when) <= moment


def _recent(created: dt.datetime | str, moment: dt.datetime) -> bool:
    """Whether a sign-in at `created` is recent enough to change the PIN -- the stronger
    credential the PIN's recovery path needs.

    Read from `auth_sessions.created_at` rather than from a provider token's `auth_time`: this
    product holds no provider token, and the row it does hold knows when the password was typed.
    """
    return moment - _aware(created) <= RECENT_SIGN_IN
