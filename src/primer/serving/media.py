"""Serving a child's own drawing back to their own screen.

`/v1/drawings` stores the bytes in a bucket and the name in a row (S9f). A browser cannot read a
`gs://` name, so until this module there was no way for a child to see their drawing again: the
reader hid the picture, and the only thing on the page was an invented backdrop that the Primer
had drawn for them. This is the route that makes the picture theirs.

**It is the one route that hands out a child's own contribution, so ownership is the whole job.**
The id in the path is a claim. Every answer here resolves it against the signed-in parent's own
children and treats "not yours" and "does not exist" as the same 404: a caller who may not read a
drawing must not be able to learn that it exists, which a 403 would tell them.

**The object store is asked for bytes only after that check passes.** A store cannot know whose
drawing it holds — `ObjectStore.get` takes a plain name and says so — so the question is settled
in the database first, every time, and the name never comes from the request.

**No name, no id and no bytes are logged.** The object name is derived from nothing about the
child, but it is still the handle to their picture; `app.py` logs the route template, not the URL.

This module never imports `tools/` (KAN-227) and reaches the database only through `db.engine()`.
"""

from __future__ import annotations

import datetime as dt
from collections.abc import Callable
from typing import Any

import sqlalchemy as sa
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, Response
from starlette.concurrency import run_in_threadpool

from primer.serving.accounts import signed_in
from primer.serving.models import Child, Drawing
from primer.serving.objects import ObjectStore, StorageFailed, media_type_for

#: Where `library.py` points a book's `drawing_ref`. One place, so the route and the reference
#: cannot drift apart.
DRAWING_MEDIA_PREFIX = "/v1/media/drawings"

#: What a browser is told the bytes are when sniffing fails. It will not render as an image, which
#: is the point: better a picture that does not appear than bytes a browser decides to treat as
#: something else. `media_type_for` only recognises the formats the upload route accepts.
FALLBACK_MEDIA_TYPE = "application/octet-stream"


def drawing_ref(drawing_id: str | None) -> str | None:
    """The URL a page loads a drawing from, or None when the book has no drawing.

    Same-origin and relative on purpose: the CSP is `img-src 'self'` (`primer._webheaders`), so a
    bucket URL would be refused by the browser even if one were safe to hand out, which it is not.
    """
    return f"{DRAWING_MEDIA_PREFIX}/{drawing_id}" if drawing_id else None


def fail(status: int, code: str, message: str) -> JSONResponse:
    """The error shape every route in this service uses."""
    return JSONResponse({"error": code, "message": message}, status_code=status)


def register(
    app: FastAPI,
    *,
    engine: Callable[[], sa.Engine] | None = None,
    store: Callable[[], ObjectStore | None] | None = None,
    now: Callable[[], dt.datetime] = lambda: dt.datetime.now(dt.UTC),
) -> None:
    """Add the media routes to `app`.

    `store` is a callable for the same reason `engine` is: nothing is built at import time, and a
    deployment with no bucket answers 503 on this route rather than failing to start.
    """
    from primer.serving import db as db_module

    make_engine = engine or db_module.engine
    make_store = store or (lambda: None)

    def drawing_now(request: Request, drawing_id: str) -> Response:
        uid = signed_in(request, make_engine(), now())
        if uid is None:
            return fail(401, "not_signed_in", "Sign in to continue.")
        objects = make_store()
        if objects is None:
            return fail(503, "media_unavailable", "Pictures are not switched on.")
        with make_engine().begin() as connection:
            # Joined on the parent's own children. Another parent's drawing is a 404, the same
            # answer as an id that was never issued.
            name = connection.execute(
                sa.select(Drawing.image_object)
                .join(Child, Child.child_id == Drawing.child_id)
                .where(Drawing.drawing_id == drawing_id, Child.uid == uid)
            ).scalar_one_or_none()
        if name is None:
            return fail(404, "no_drawing", "No such drawing.")
        try:
            data = objects.get(str(name))
        except StorageFailed as error:
            # The store's own message carries nothing about the object, and nothing more is added.
            request.state.error = type(error).__name__
            return fail(502, "media_error", "That picture could not be fetched.")
        if data is None:
            # The row outlives the object: a withdrawn drawing leaves the book standing, and the
            # page it was on simply has no picture. Not an error.
            return fail(404, "no_drawing", "No such drawing.")
        return Response(
            content=data,
            media_type=media_type_for(data) or FALLBACK_MEDIA_TYPE,
            headers={
                # A child's own drawing. It may sit in that child's browser for the length of the
                # story they are reading, and nowhere else: never in a shared cache, and not on
                # disk after the tab closes.
                "Cache-Control": "private, no-store",
                "X-Content-Type-Options": "nosniff",
            },
        )

    @app.get(DRAWING_MEDIA_PREFIX + "/{drawing_id}")
    async def read_drawing(drawing_id: str, request: Request) -> Response:
        return await run_in_threadpool(drawing_now, request, drawing_id)


def owned_drawing(connection: Any, uid: str, child_id: str, drawing_id: str) -> bool:
    """Whether `drawing_id` is a drawing of `child_id`, and `child_id` is this parent's.

    Here rather than in `library.py` because it is the same ownership rule the route above
    enforces, and a second copy of that rule is how the two come to disagree.
    """
    found = connection.execute(
        sa.select(Drawing.drawing_id)
        .join(Child, Child.child_id == Drawing.child_id)
        .where(
            Drawing.drawing_id == drawing_id,
            Drawing.child_id == child_id,
            Child.uid == uid,
        )
    ).scalar_one_or_none()
    return found is not None


__all__ = ["DRAWING_MEDIA_PREFIX", "drawing_ref", "owned_drawing", "register"]
