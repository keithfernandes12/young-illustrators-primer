"""Children and their books: the routes between signing in and reading a story.

`app/js/api.js` has called these since the web app was written against the demo harness, and the
gateway has never had them — which is why a deployed `yip-api` cannot serve the app end to end.
The contract here is the one the harness already implements (`tools/demo/server.py`), because the
front end is written to it; this is not a new API.

**What each route needs, and why they differ.** Listing children needs only a session: the child's
own library has to find the profile it belongs to, and a list of nicknames is not a control.
Creating one needs the **parent gate** as well, because it is a change a child should not be able
to make by picking up the tablet. That split is the harness's and it is deliberate.

**Ownership is checked on every path that names a child.** A `child_id` in a query string is a
claim, not a fact: a session says *a* parent is here, never that this child is theirs. Every route
below resolves the child against the signed-in parent's own rows and answers 404 when it does not
match, so a wrong id and an absent id are indistinguishable.

This module never imports `tools/` (KAN-227), and it reaches the database only through
`db.engine()`.
"""

from __future__ import annotations

import datetime as dt
import uuid
from collections.abc import Callable
from typing import Any

import sqlalchemy as sa
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, Response
from pydantic import BaseModel, ConfigDict, Field, ValidationError
from starlette.concurrency import run_in_threadpool

from primer.serving.accounts import signed_in
from primer.serving.gate import open_for
from primer.serving.models import (
    AGE_MODES,
    DEFAULT_PAGES,
    NICKNAME_MAX,
    Child,
    Settings,
)

#: The only age mode that is built. `story/interface.py` says `grow_vocabulary` is not, and
#: `parent.html` ships it disabled, so an older child gets the mode that exists rather than a
#: setting nothing can honour. The age is still stored; the day the second mode lands it can be
#: offered instead of assumed.
BUILT_AGE_MODE = "learn_to_read"


def fail(status: int, code: str, message: str) -> JSONResponse:
    """The error shape every route in this service uses."""
    return JSONResponse({"error": code, "message": message}, status_code=status)


class NewChild(BaseModel):
    """What `parent.html` sends to add a profile."""

    model_config = ConfigDict(extra="ignore")

    nickname: str = Field(default="", max_length=NICKNAME_MAX)
    avatar: str = Field(default="otter", max_length=32)
    theme: str = Field(default="moonrise", max_length=32)
    age: int = Field(default=5, ge=2, le=12)


def child_view(row: Any) -> dict[str, object]:
    """The public projection of a profile.

    Deliberately not every column: `uid` is the parent's identifier and belongs to nobody but the
    server, and nothing here is derived from it.
    """
    return {
        "child_id": row.child_id,
        "nickname": row.nickname,
        "avatar": row.avatar,
        "theme": row.theme,
        "age": row.age,
        "age_mode": row.age_mode,
        "consent_state": row.consent_state,
    }


def register(
    app: FastAPI,
    *,
    engine: Callable[[], sa.Engine] | None = None,
    now: Callable[[], dt.datetime] = lambda: dt.datetime.now(dt.UTC),
) -> None:
    """Add the children routes to `app`.

    `engine` is a callable so nothing is built at import time, as `accounts.register` and
    `gate.register` do. Since `db.engine()` caches one engine per process, this adds no second
    pool: it is the same object those two receive.
    """
    from primer.serving import db as db_module

    make_engine = engine or db_module.engine

    def parent_of(request: Request) -> str | None:
        return signed_in(request, make_engine(), now())

    def behind_the_gate(request: Request) -> str | None:
        """The uid, but only when the parent gate is open as well as signed in."""
        moment = now()
        uid = signed_in(request, make_engine(), moment)
        if uid is None:
            return None
        return uid if open_for(request, make_engine(), moment) == uid else None

    def list_now(request: Request) -> Response:
        uid = parent_of(request)
        if uid is None:
            return fail(401, "not_signed_in", "Sign in to continue.")
        with make_engine().begin() as connection:
            rows = connection.execute(
                sa.select(Child).where(Child.uid == uid).order_by(Child.created_at)
            ).all()
        return JSONResponse({"children": [child_view(row) for row in rows]})

    @app.get("/v1/children")
    async def list_children(request: Request) -> Response:
        """Readable with a session alone: the child's own screens need their profile."""
        return await run_in_threadpool(list_now, request)

    def add_now(request: Request, body: NewChild) -> Response:
        uid = behind_the_gate(request)
        if uid is None:
            return fail(403, "gate_closed", "Ask a grown-up to unlock this.")
        child_id = str(uuid.uuid4())
        with make_engine().begin() as connection:
            connection.execute(
                sa.insert(Child).values(
                    child_id=child_id,
                    uid=uid,
                    nickname=body.nickname,
                    avatar=body.avatar,
                    theme=body.theme,
                    age=body.age,
                    age_mode=BUILT_AGE_MODE,
                    # A profile starts without consent. Nothing may be generated for this child
                    # until a parent grants it, and that is a separate, deliberate act.
                    consent_state="pending_consent",
                    created_at=now(),
                )
            )
            # The settings row is written with the profile rather than lazily, so every child has
            # one and no route has to cope with its absence.
            connection.execute(
                sa.insert(Settings).values(child_id=child_id, pages=DEFAULT_PAGES)
            )
        return JSONResponse({"child_id": child_id}, status_code=201)

    @app.post("/v1/children")
    async def add_child(request: Request) -> Response:
        """Behind the gate: adding a profile is a parent's act, not a child's."""
        try:
            body = NewChild.model_validate_json(await request.body())
        except ValidationError:
            return fail(400, "bad_request", "That is not a profile.")
        return await run_in_threadpool(add_now, request, body)


__all__ = ["AGE_MODES", "BUILT_AGE_MODE", "child_view", "register"]
