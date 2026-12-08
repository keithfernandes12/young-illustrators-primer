"""The parent's account: signing up, signing in, signing out, and who is here.

These are the first routes that take a password, and the whole of the cost the owner accepted on
2026-12-06 when they chose the server-side route over the provider's web SDK: the browser talks to
nothing but us, and in exchange a password crosses this process on its way to Google.

**What that obliges, and what holds it.** The password is read from the request body, handed to
`primer.serving.identity`, and goes out of scope. It is never logged, never put in an error, never
copied into a variable that outlives the call. `app.py`'s middleware logs the route template, the
status and the latency and never the body, so there is no body-logging to switch off here — and
`test_no_route_here_logs_a_request_body` is what keeps it that way rather than a comment saying so.
This module imports no logger at all, exactly as `identity.py` does not.

**Why a separate module.** `app.py` belongs to the gateway's own concerns — the dry run, drawings,
the recogniser. Account routes are a different subject with a different threat model, and keeping
them apart means the file holding passwords is small enough to read in one sitting.

**The session is this product's own**, not the provider's. `sessions.new_session()` mints a
256-bit token; the digest goes in `auth_sessions` and the token goes to the browser in an HttpOnly
cookie. The provider's `id_token` is used for the one call it is needed for and then dropped: it is
a bearer credential, and keeping it would mean storing one (plan, Question 3's reasoning).

**What is deliberately not here yet.** The verification *link* round trip. Identity Platform's
action handler still lives on its own domain, and moving it onto ours needs a production domain
that does not exist until `yip-api` is deployed (plan, S3b's second-origin note). Sign-up asks the
provider to send its own link; clicking it is between the parent and the provider until then, and
sign-in is where this product learns it happened.
"""

from __future__ import annotations

import datetime as dt
from collections.abc import Callable

import sqlalchemy as sa
from fastapi import FastAPI, Request, Response
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field
from starlette.concurrency import run_in_threadpool

from primer.serving import identity as identity_module
from primer.serving import sessions
from primer.serving.answers import fail, read_json
from primer.serving.identity import (
    AccountDisabled,
    EmailAlreadyRegistered,
    Identity,
    IdentityError,
    IdentityUnavailable,
    InvalidCredentials,
    InvalidEmail,
    SignUpNotAllowed,
    TooManyAttempts,
    WeakPassword,
)
from primer.serving.models import DEFAULT_GATE_TTL_S, AuthSession, Gate, GateSession, Parent

#: The cookie the browser carries. Named for what it is; `app/js/api.js` never reads it, because it
#: cannot: HttpOnly is the point.
AUTH_COOKIE = "yip_session"

#: How long a sign-in lasts. A parent's own device, used for a few minutes every few days, so a
#: short session would mean typing a password to look at a bookshelf; an endless one would mean a
#: stolen laptop is an open account forever. Fourteen days is the compromise, and it is a constant
#: here rather than a column because nothing yet asks for it to differ per parent -- unlike the
#: gate's TTL, which brief §1 makes a `gates` column precisely because a parent will want it shorter.
SESSION_TTL = dt.timedelta(days=14)

#: The provider refuses shorter, and saying so before the round trip costs nothing.
MIN_PASSWORD_LENGTH = 6

#: Provider failures a caller can act on, mapped to the shape `app/js/api.js` reads. Anything not
#: here is a 500 through `app.py`'s middleware, which logs the exception's *type* and never its text.
REFUSALS: dict[type[IdentityError], tuple[int, str, str]] = {
    EmailAlreadyRegistered: (409, "email_taken", "That address already has an account."),
    InvalidEmail: (400, "bad_email", "That does not look like an email address."),
    WeakPassword: (400, "weak_password", "Use at least six characters."),
    SignUpNotAllowed: (403, "signup_closed", "New accounts are not being created right now."),
    InvalidCredentials: (401, "bad_credentials", "That email and password do not match."),
    AccountDisabled: (403, "account_disabled", "That account has been turned off."),
    TooManyAttempts: (429, "too_many", "Too many tries. Wait a little and try again."),
    IdentityUnavailable: (503, "unavailable", "We could not reach the sign-in service."),
}


def _refuse(request: Request, error: IdentityError) -> JSONResponse:
    """A provider refusal, as an answer.

    The message comes from the table above and never from the exception: `InvalidCredentials`
    carries a constant string on purpose (one address-confirmation oracle is enough), and the rest
    may one day carry provider text that nobody has read.
    """
    status, code, message = REFUSALS.get(type(error), (503, "unavailable", "Try again soon."))
    # The exception's *type*, never its text: `app.py`'s middleware logs this, so an operator can
    # tell a misconfigured key from a weak password without a password ever reaching a log.
    request.state.error = type(error).__name__
    return fail(status, code, message)


class Sign(BaseModel):
    """An address and a password, and nothing else.

    `extra="forbid"` so a body with a stray field is refused rather than ignored: a client sending
    `{"email", "password", "uid"}` has a misunderstanding worth failing on.
    """

    model_config = ConfigDict(extra="forbid")

    email: str = Field(min_length=3, max_length=254)
    password: str = Field(min_length=MIN_PASSWORD_LENGTH, max_length=1024)


async def _body(request: Request) -> Sign | JSONResponse:
    """The request's `Sign`, or the refusal to send (see `answers.read_json`)."""
    return await read_json(
        request,
        Sign,
        refusal=("bad_body", "Send an email address and a password of six or more."),
    )


def _private(answer: Response) -> Response:
    """Nothing here is for a shared cache: it carries or describes a session."""
    answer.headers["Cache-Control"] = "no-store"
    return answer


def register(
    app: FastAPI,
    *,
    provider: Callable[[], Identity] = identity_module.identity,
    engine: Callable[[], sa.Engine] | None = None,
    now: Callable[[], dt.datetime] = lambda: dt.datetime.now(dt.UTC),
    secure_cookie: bool = True,
) -> None:
    """Add the account routes to `app`.

    `provider` and `engine` are callables so that neither is built at import time: a test supplies
    a fake and a temporary database, and the deployed app builds the real ones on first use rather
    than failing its startup probe because an environment variable is missing.
    """
    from primer.serving import db as db_module

    make_engine = engine or db_module.engine
    held: dict[str, sa.Engine] = {}

    def database() -> sa.Engine:
        if "engine" not in held:
            held["engine"] = make_engine()
        return held["engine"]

    def sign_up_now(request: Request, body: Sign) -> Response:
        """The blocking half of sign-up: two provider calls and a database write."""
        try:
            credential = provider().sign_up(body.email, body.password)
        except IdentityError as error:
            return _refuse(request, error)

        with database().begin() as connection:
            _ensure_parent(connection, credential.uid, now())

        try:
            provider().send_verification_link(credential.id_token)
        except IdentityError as error:
            # The account exists and the row exists; only the mail failed. Saying "account made,
            # ask for the link again" is more use than a 500 that hides which half happened.
            request.state.error = type(error).__name__
            return JSONResponse(
                {"verification_sent": False, "verification": "link"}, status_code=201
            )
        # `verification` says which instrument this server uses, because the two differ and the
        # page cannot guess: Identity Platform emails a link, and the demo harness issues a
        # six-digit code. Without it `app/js/account.js` showed a code box to a parent who was
        # sent a link, and the box had nothing to submit to.
        return JSONResponse(
            {"verification_sent": True, "verification": "link"}, status_code=201
        )

    @app.post("/v1/accounts")
    async def sign_up(request: Request) -> Response:
        """Create an account with the provider, then the row that says it is ours.

        The provider is asked first. If it refuses -- the address is taken, the password is weak --
        there is no row to undo, which is why the order is this way round and not the other. The
        provider and the database are synchronous, so they run in a worker thread: a slow provider
        must not stall `/healthz` or the drawing route on the event loop.
        """
        body = await _body(request)
        if isinstance(body, JSONResponse):
            return body
        return await run_in_threadpool(sign_up_now, request, body)

    def sign_in_now(request: Request, body: Sign) -> Response:
        """The blocking half of sign-in."""
        try:
            credential = provider().sign_in(body.email, body.password)
            account = provider().account(credential.id_token)
        except IdentityError as error:
            return _refuse(request, error)

        if not account.email_verified:
            return fail(403, "not_verified", "Open the link we emailed you, then sign in again.")

        session = sessions.new_session()
        moment = now()
        with database().begin() as connection:
            status = connection.execute(
                sa.select(Parent.status).where(Parent.uid == account.uid)
            ).scalar_one_or_none()
            if status is not None and status != "active":
                # Mid-erasure or erased: no session, none left over from before, and -- because
                # this is checked *before* `_ensure_parent` -- no row written back for a parent
                # whose rows are being removed. The delete below is all this transaction commits.
                connection.execute(
                    sa.delete(AuthSession).where(AuthSession.uid == account.uid)
                )
                connection.execute(sa.delete(GateSession).where(GateSession.uid == account.uid))
                request.state.error = "ParentNotActive"
                return _private(fail(*REFUSALS[AccountDisabled]))
            # The create-on-first-request path: a verified provider user with no row of ours gets
            # one. It is how an account made before this product's tables existed still works.
            _ensure_parent(connection, account.uid, moment)
            # A password sign-in is a new start: a gate the PIN opened earlier must not carry
            # over, or a password alone would walk through the one door the PIN exists for.
            connection.execute(sa.delete(GateSession).where(GateSession.uid == account.uid))
            connection.execute(
                sa.insert(AuthSession).values(
                    sid_hash=session.sid_hash,
                    uid=account.uid,
                    created_at=moment,
                    expires_at=moment + SESSION_TTL,
                )
            )

        # Verified by construction: a session exists only for a verified account, and `app/js`
        # reads this field to decide between the dashboard and the code screen.
        answer = JSONResponse({"ok": True, "verified": True})
        answer.set_cookie(
            AUTH_COOKIE,
            session.token,
            httponly=True,
            secure=secure_cookie,
            samesite="strict",
            path="/",
            max_age=int(SESSION_TTL.total_seconds()),
        )
        return _private(answer)

    @app.post("/v1/sessions")
    async def sign_in(request: Request) -> Response:
        """Sign in, and hand the browser this product's own session.

        An unverified account is refused here rather than at every endpoint behind it, and this is
        the moment the server learns the link was clicked -- the provider does not tell us.
        """
        body = await _body(request)
        if isinstance(body, JSONResponse):
            return body
        return await run_in_threadpool(sign_in_now, request, body)

    @app.delete("/v1/sessions")
    def sign_out(request: Request) -> Response:
        """Delete the row, then the cookie. The row first: a cookie cleared on a device whose row
        survived is a session that still works for anyone who kept the token."""
        token = request.cookies.get(AUTH_COOKIE)
        if token:
            with database().begin() as connection:
                uid = connection.execute(
                    sa.select(AuthSession.uid).where(AuthSession.sid_hash == sessions.digest(token))
                ).scalar_one_or_none()
                connection.execute(
                    sa.delete(AuthSession).where(
                        AuthSession.sid_hash == sessions.digest(token)
                    )
                )
                if uid is not None:
                    # Signing out closes the gate too: the gate is a step above the session.
                    connection.execute(sa.delete(GateSession).where(GateSession.uid == uid))
        answer = Response(status_code=204)
        # The attributes the cookie was set with, so a browser that matches on them still clears it.
        answer.delete_cookie(
            AUTH_COOKIE, path="/", httponly=True, secure=secure_cookie, samesite="strict"
        )
        return _private(answer)

    @app.get("/v1/me")
    def who(request: Request) -> Response:
        """Who is signed in, as far as this product knows.

        **No email address.** The provider holds it (`app-store-postgres-and-identity-platform`),
        and reading it back would need the parent's `id_token`, which this product deliberately
        does not keep. The demo returns one because it *is* the provider there. A screen that must
        show the address is an open question for the slice that builds it, not something to solve
        by storing a second copy.

        `verified` is `True` because sign-in refuses an unverified account: a session existing is
        the answer, and `app/js` reads the field.
        """
        parent = signed_in(request, database(), now())
        if parent is None:
            return _private(fail(401, "not_signed_in", "Sign in to continue."))
        return _private(JSONResponse({"uid": parent, "verified": True, "gate_open": False}))


#: The policy version in force when the row was made. **Not a record that the parent agreed to
#: it**: nothing in sign-up shows a policy or asks for consent yet, and `parents.policy_version` is
#: NOT NULL, so the column cannot stay empty. The slice that shows the policy and records the
#: agreement overwrites this at that moment; until then this answers "which text was current".
POLICY_VERSION = "v1"


def session_of(
    request: Request, engine: sa.Engine, moment: dt.datetime
) -> sa.Row[str, dt.datetime, dt.datetime] | None:
    """The live session behind the cookie (`uid`, `created_at`), or None.

    Public because the gate needs the same answer: a second copy of "is this session still good"
    drifts the first time one of them learns a new rule (an expiry, a status).

    Expiry is checked here rather than by a sweep: a row that outlives its `expires_at` must not
    sign anybody in while it waits to be deleted. So is the parent's status: a parent whose
    deletion has been requested has no working session, whatever rows remain.
    """
    token = request.cookies.get(AUTH_COOKIE)
    if not token:
        return None
    with engine.begin() as connection:
        row = connection.execute(
            sa.select(AuthSession.uid, AuthSession.created_at, AuthSession.expires_at)
            .join(Parent, Parent.uid == AuthSession.uid)
            .where(AuthSession.sid_hash == sessions.digest(token), Parent.status == "active")
        ).one_or_none()
    if row is None:
        return None
    expires = row.expires_at
    if isinstance(expires, str):
        expires = dt.datetime.fromisoformat(expires)
    if expires.tzinfo is None:
        expires = expires.replace(tzinfo=dt.UTC)
    if expires <= moment:
        return None
    return row


def signed_in(request: Request, engine: sa.Engine, moment: dt.datetime) -> str | None:
    """The uid behind the cookie, or None."""
    row = session_of(request, engine, moment)
    return None if row is None else str(row.uid)


def _ensure_parent(connection: sa.Connection, uid: str, moment: dt.datetime) -> None:
    """The parent row and its gate row, made once and never twice.

    Written as a read followed by a write rather than an upsert, because `ON CONFLICT` is spelled
    per dialect and this has to run on the Postgres the product deploys to *and* the SQLite the
    tests use. Two tabs signing in at the same instant can still both see "absent" and both
    insert; the second raises, and that is caught here rather than surfacing as a 500 on a
    perfectly ordinary second tab.
    """
    for table, values in (
        (
            Parent,
            {
                "uid": uid,
                "status": "active",
                "policy_version": POLICY_VERSION,
                "display_order": [],
                "created_at": moment,
            },
        ),
        (Gate, {"uid": uid, "failed_attempts": 0, "gate_session_ttl_s": DEFAULT_GATE_TTL_S}),
    ):
        present = connection.execute(
            sa.select(table.uid).where(table.uid == uid)
        ).one_or_none()
        if present is not None:
            continue
        savepoint = connection.begin_nested()
        try:
            connection.execute(sa.insert(table).values(**values))
        except sa.exc.IntegrityError:
            savepoint.rollback()
            # Another request got there between the read and the write, and its row is as good
            # as the one this request would have made -- but only if it is there. Any other
            # integrity failure (a CHECK, a NOT NULL, a missing parent) leaves the row absent and
            # must surface rather than become a 201 with nothing behind it.
            present = connection.execute(
                sa.select(table.uid).where(table.uid == uid)
            ).one_or_none()
            if present is None:
                raise
        else:
            savepoint.commit()
