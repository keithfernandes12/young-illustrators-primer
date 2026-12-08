"""A book's pictures: made one page at a time while a parent reviews it, served once it is approved.

`yip-illustrate` draws one page per request -- about 7 s on its GPU revision, about ten minutes on
its CPU one -- so a whole book drawn in `library.py`'s build thread would outlive the instance it
runs on (`min-instances 0`, CPU throttled outside a request). A single page inside a request keeps
its CPU for as long as the request lasts. So pictures are made **on demand**, one route call per
page, and stored; every later look reads the stored one (owner, 2026-12-08, `mvp-cloud-deploy`
Decisions).

**Who may make a picture: a parent, behind the gate, for a book still in review.** The generated-
image safety check (KAN-94) is not built, and the decision that stands in for it is the one #169
made for text: nothing generated reaches a child until a parent has seen it. Pictures are made
while the parent reviews the book, and approving the book approves its pictures with it. So:

- ``POST /v1/books/{book_id}/pages/{idx}:illustrate`` needs the gate, and refuses a book that is
  approved, building, failed or archived. The child's screen has no way to ask for a picture.
- ``GET /v1/media/pages/{book_id}/{idx}`` serves an approved book's pictures to the signed-in
  family, and anything else only behind the gate -- the same rule ``GET /v1/books/{id}`` applies to
  the words.
- A picture that finishes *after* the parent approved, or after a rewrite replaced the page, is
  dropped rather than attached (`_attach`): the write is conditional on the book being the one the
  picture was drawn for.

**The database is not held across the worker call.** The pool is two connections per instance
(`db.POOL_SIZE`) and a page can take minutes, so the route reads, lets go, calls the worker, and
writes in a second transaction.

**Pages live in their own bucket.** The drawings bucket holds what a child made; generated images
go to a separate one (owner, 2026-12-08), named by ``ILLUSTRATIONS_BUCKET``. A worker answer that
points anywhere else is refused, so a misconfigured worker cannot make this service hand out an
object from a bucket nobody meant it to read.

**Settings** -- #150's names, so the two factories can become one when both are merged:

- ``ILLUSTRATION_WORKER_URL``, ``ILLUSTRATION_WORKER_AUDIENCE``, ``ILLUSTRATION_CONFIG_SHA256``,
  ``ILLUSTRATION_TIMEOUT_S`` (default 240, under this service's 300 s request timeout);
- ``ILLUSTRATIONS_BUCKET`` -- where the worker stores pages; ``DRAWINGS_BUCKET`` -- where the
  drawing it conditions on lives.

Off (503) unless all of them are set but the audience. A malformed setting fails at registration,
so the revision fails its startup probe instead of every page failing.

Nothing about the child is logged: not the page text, the subject, the drawing's name or the
page's. A failure logs a fixed label (`Failure.logged`), as `app.py`'s middleware expects.
"""

from __future__ import annotations

import datetime as dt
import http.client
import os
import re
import urllib.error
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any, Protocol
from urllib.parse import urlparse

import sqlalchemy as sa
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, Response
from starlette.concurrency import run_in_threadpool

from primer.illustration.client import PageClient
from primer.illustration.interface import Illustration
from primer.serving.accounts import AUTH_COOKIE, signed_in
from primer.serving.answers import fail
from primer.serving.book import STYLES
from primer.serving.gate import open_for
from primer.serving.media import FALLBACK_MEDIA_TYPE
from primer.serving.models import Book, Child, Drawing, Page
from primer.serving.objects import ObjectStore, StorageFailed, media_type_for, store_from

#: Where a page's picture is served from. One place, so `library.book_view` and the route agree.
PAGE_MEDIA_PREFIX = "/v1/media/pages"

#: Under `infra/serving/service.yaml`'s 300 s request timeout, so a slow page is answered as a
#: timeout by this service rather than cut off by Cloud Run with no answer at all (#150's value).
DEFAULT_TIMEOUT_S = 240
GATEWAY_TIMEOUT_S = 300

#: The states in which a parent is looking at the book and a picture may still change.
IN_REVIEW = ("awaiting_review", "changes_requested")

#: `pages.illustration_object` is a `String(255)`.
OBJECT_NAME_MAX = 255

_SHA256 = re.compile(r"[0-9a-f]{64}")


class PageMaker(Protocol):
    """What the route needs from the worker client: one page, conditioned on a stored drawing."""

    def illustrate(
        self, page_index: int, page_text: str, style: str, *, drawing_ref: str, subject: str | None = None
    ) -> Illustration: ...


def page_ref(book_id: str, idx: int) -> str:
    """The same-origin URL a page's picture loads from. Never a `gs://` name (CSP `img-src 'self'`)."""
    return f"{PAGE_MEDIA_PREFIX}/{book_id}/{idx}"


def page_client_from(
    environ: Mapping[str, str],
    *,
    token: Callable[[str], str] | None = None,
    transport: Callable[..., Any] | None = None,
) -> PageClient | None:
    """A `PageClient` for ``ILLUSTRATION_WORKER_URL``, or None when it is unset.

    The same rules as #150's `remote_illustrator_from`: a 64-hex config hash, a timeout under the
    gateway's own, and an explicit audience when the URL is a Cloud Run tag URL, whose own origin
    is not an audience Cloud Run accepts.
    """
    url = environ.get("ILLUSTRATION_WORKER_URL", "").strip()
    if not url:
        return None
    config_sha256 = environ.get("ILLUSTRATION_CONFIG_SHA256", "").strip()
    if not _SHA256.fullmatch(config_sha256):
        raise ValueError("ILLUSTRATION_CONFIG_SHA256 must be the worker config's 64-hex SHA-256")
    raw_timeout = environ.get("ILLUSTRATION_TIMEOUT_S", "").strip()
    try:
        timeout = int(raw_timeout) if raw_timeout else DEFAULT_TIMEOUT_S
    except ValueError:
        raise ValueError("ILLUSTRATION_TIMEOUT_S must be a whole number of seconds") from None
    if not 1 <= timeout < GATEWAY_TIMEOUT_S:
        raise ValueError(
            f"ILLUSTRATION_TIMEOUT_S must be 1 to {GATEWAY_TIMEOUT_S - 1}, under the gateway's timeout"
        )
    audience = environ.get("ILLUSTRATION_WORKER_AUDIENCE", "").strip() or None
    if audience is None and "---" in (urlparse(url).hostname or ""):
        raise ValueError("ILLUSTRATION_WORKER_AUDIENCE is required when ILLUSTRATION_WORKER_URL is a tag URL")
    seams: dict[str, Any] = {}
    if token is not None:
        seams["token"] = token
    if transport is not None:
        seams["transport"] = transport
    return PageClient(url, config_sha256, timeout=timeout, audience=audience, **seams)


@dataclass(frozen=True)
class Failure:
    """A fixed answer for a worker failure, and the label the request log records for it."""

    status: int
    error: str
    message: str
    logged: str


def failure_for(error: Exception) -> Failure | None:
    """The answer for an error from the worker call, or None if it is not the worker's answer.

    #150's mapping, so a parent and an operator see the same thing for the same fault. Never
    retried here: a timed-out page may already be stored, and a retry would pay for it twice.
    Anything else -- a bug in this service, a credentials error minting the token -- is left to the
    request-log middleware as a 500, logged by type only.
    """
    if isinstance(error, urllib.error.HTTPError):
        logged = f"HTTPError {error.code}"
        if error.code in (401, 403):
            return Failure(502, "illustrator_denied", "The illustrator refused this service.", logged)
        if error.code in (429, 503):
            return Failure(503, "illustrator_unavailable", "The illustrator is busy. Try again soon.", logged)
        return Failure(502, "illustrator_error", "The illustrator could not draw that page.", logged)
    reason = getattr(error, "reason", None)
    if isinstance(error, TimeoutError) or isinstance(reason, TimeoutError):
        return Failure(504, "illustrator_timeout", "The illustrator took too long.", type(error).__name__)
    if isinstance(error, (urllib.error.URLError, OSError, http.client.HTTPException)):
        kind = type(error).__name__
        return Failure(503, "illustrator_unavailable", "The illustrator is not answering.", kind)
    if isinstance(error, ValueError):
        kind = type(error).__name__
        return Failure(502, "illustrator_error", "The illustrator could not draw that page.", kind)
    return None


def stored_name(image_ref: str, bucket: str) -> str | None:
    """The object name inside `bucket` that `image_ref` names, or None if it names anything else."""
    uri = urlparse(image_ref)
    name = uri.path.lstrip("/")
    if uri.scheme != "gs" or uri.netloc != bucket or not name or uri.query or uri.fragment:
        return None
    if len(name) > OBJECT_NAME_MAX:
        return None
    return name


@dataclass(frozen=True)
class _Job:
    """What one page request read, so the write can check the book is still the one it read."""

    revision: int
    text: str
    drawing_object: str
    subject: str | None


def register(
    app: FastAPI,
    *,
    environ: Mapping[str, str] | None = None,
    engine: Callable[[], sa.Engine] | None = None,
    painter: Callable[[], PageMaker | None] | None = None,
    pages: Callable[[], ObjectStore | None] | None = None,
    now: Callable[[], dt.datetime] = lambda: dt.datetime.now(dt.UTC),
) -> None:
    """Add the picture routes to `app`.

    `painter` and `pages` default to the worker client and the pages bucket named in `environ`;
    both are seams so a test needs no worker, token or bucket. Both are resolved here, once, so a
    malformed setting fails registration (the startup probe) rather than the first page.
    """
    from primer.serving import db as db_module

    settings = os.environ if environ is None else environ
    make_engine = engine or db_module.engine
    worker = painter() if painter is not None else page_client_from(settings)
    page_store = pages() if pages is not None else store_from(settings, "ILLUSTRATIONS_BUCKET")
    drawings_bucket = settings.get("DRAWINGS_BUCKET", "").strip()
    pages_bucket = settings.get("ILLUSTRATIONS_BUCKET", "").strip()
    style = STYLES[0]

    def parent(request: Request, moment: dt.datetime) -> str | None:
        """The signed-in parent, looking at the cookie before the database (`library.uid_of`)."""
        if not request.cookies.get(AUTH_COOKIE):
            return None
        return signed_in(request, make_engine(), moment)

    def gate_open(request: Request, uid: str, moment: dt.datetime) -> bool:
        return open_for(request, make_engine(), moment) == uid

    def owned_book(connection: Any, uid: str, book_id: str) -> Any:
        return connection.execute(
            sa.select(Book)
            .join(Child, Child.child_id == Book.child_id)
            .where(Book.book_id == book_id, Child.uid == uid)
        ).one_or_none()

    def read_job(uid: str, book_id: str, idx: int) -> _Job | Response:
        """Everything the worker call needs, read in one short transaction, or the refusal."""
        with make_engine().begin() as connection:
            book = owned_book(connection, uid, book_id)
            if book is None:
                return fail(404, "no_book", "No such book.")
            if book.status != "ready" or book.review_state not in IN_REVIEW:
                # An approved book's pictures are what the parent approved; nothing changes them.
                return fail(409, "not_in_review", "Pictures are made while a story is being reviewed.")
            page = connection.execute(
                sa.select(Page).where(Page.book_id == book_id, Page.idx == idx)
            ).one_or_none()
            if page is None:
                return fail(404, "no_page", "No such page.")
            if page.illustration_object is not None:
                # Already drawn: answered from the row, so a reload of the review screen is free.
                return _picture(book_id, idx, page.alt_text)
            if book.drawing_id is None:
                return fail(409, "no_drawing", "This story has no drawing to draw from.")
            drawing = connection.execute(
                sa.select(Drawing.image_object).where(
                    Drawing.drawing_id == book.drawing_id, Drawing.child_id == book.child_id
                )
            ).scalar_one_or_none()
            if drawing is None:
                return fail(409, "no_drawing", "This story has no drawing to draw from.")
            label = book.subject.get("label") if isinstance(book.subject, dict) else None
            return _Job(book.revision, page.text, str(drawing), str(label) if label else None)

    def _attach(book_id: str, idx: int, job: _Job, name: str, alt_text: str, sketched: bool) -> Response:
        """Record the picture, but only on the book and page it was drawn for.

        Conditional on the page still being empty and holding the same words, and on the book
        still being in review at the same revision. A picture that lands after the parent approved
        or after a rewrite replaced the page is not attached: attaching it would put a picture
        nobody reviewed in front of a child, or beside words it was not drawn for.
        """
        still_in_review = sa.exists().where(
            Book.book_id == book_id,
            Book.status == "ready",
            Book.revision == job.revision,
            Book.review_state.in_(IN_REVIEW),
        )
        with make_engine().begin() as connection:
            written = connection.execute(
                sa.update(Page)
                .where(
                    Page.book_id == book_id,
                    Page.idx == idx,
                    Page.illustration_object.is_(None),
                    Page.text == job.text,
                    still_in_review,
                )
                .values(illustration_object=name, alt_text=alt_text, conditioned_on_sketch=sketched)
            )
            if written.rowcount == 1:
                return _picture(book_id, idx, alt_text)
            # Lost a race. If another request drew this page for this same book, theirs stands.
            row = connection.execute(
                sa.select(Page.illustration_object, Page.alt_text, Page.text).where(
                    Page.book_id == book_id, Page.idx == idx
                )
            ).one_or_none()
            in_review = connection.execute(sa.select(still_in_review)).scalar()
        if row is not None and row.illustration_object is not None and row.text == job.text and in_review:
            return _picture(book_id, idx, row.alt_text)
        return fail(409, "book_changed", "This story changed while its picture was being made.")

    @app.post("/v1/books/{book_id}/pages/{idx}:illustrate")
    async def illustrate_page(book_id: str, idx: int, request: Request) -> Response:
        moment = now()
        uid = await run_in_threadpool(parent, request, moment)
        if uid is None:
            return fail(401, "not_signed_in", "Sign in to continue.")
        if not await run_in_threadpool(gate_open, request, uid, moment):
            return fail(403, "gate_closed", "Enter your PIN to reach the parent pages.")
        if worker is None or page_store is None or not drawings_bucket or not pages_bucket:
            return fail(503, "illustrator_unavailable", "Pictures are not switched on.")
        if idx < 0:
            return fail(404, "no_page", "No such page.")
        job = await run_in_threadpool(read_job, uid, book_id, idx)
        if isinstance(job, Response):
            return job
        try:
            page = await run_in_threadpool(
                worker.illustrate,
                idx,
                job.text,
                style,
                drawing_ref=f"gs://{drawings_bucket}/{job.drawing_object}",
                subject=job.subject,
            )
        except Exception as error:
            failure = failure_for(error)
            if failure is None:
                raise
            request.state.error = failure.logged
            return fail(failure.status, failure.error, failure.message)
        name = stored_name(page.image_ref, pages_bucket)
        if name is None:
            request.state.error = "PageOutsideBucket"
            return fail(502, "illustrator_error", "The illustrator could not draw that page.")
        return await run_in_threadpool(
            _attach, book_id, idx, job, name, page.alt_text, page.conditioned_on_sketch
        )

    def picture_now(request: Request, book_id: str, idx: int) -> Response:
        moment = now()
        uid = parent(request, moment)
        if uid is None:
            return fail(401, "not_signed_in", "Sign in to continue.")
        with make_engine().begin() as connection:
            book = owned_book(connection, uid, book_id)
            if book is None:
                return fail(404, "no_picture", "No such picture.")
            approved = book.review_state == "approved"
            name = connection.execute(
                sa.select(Page.illustration_object).where(Page.book_id == book_id, Page.idx == idx)
            ).scalar_one_or_none()
        # Outside the transaction above: two lookups in sequence, never nested (`library`).
        if not approved and not gate_open(request, uid, moment):
            # The words of an unreviewed book are refused to the child; so are its pictures.
            return fail(403, "gate_closed", "A grown-up is still reading this one.")
        if name is None:
            return fail(404, "no_picture", "No such picture.")
        if page_store is None:
            return fail(503, "media_unavailable", "Pictures are not switched on.")
        try:
            data = page_store.get(str(name))
        except StorageFailed as error:
            request.state.error = type(error).__name__
            return fail(502, "media_error", "That picture could not be fetched.")
        if data is None:
            return fail(404, "no_picture", "No such picture.")
        return Response(
            content=data,
            media_type=media_type_for(data) or FALLBACK_MEDIA_TYPE,
            # As `media.py`: derived from a child's drawing, so never in a shared cache.
            headers={"Cache-Control": "private, no-store", "X-Content-Type-Options": "nosniff"},
        )

    @app.get(PAGE_MEDIA_PREFIX + "/{book_id}/{idx}")
    async def read_picture(book_id: str, idx: int, request: Request) -> Response:
        return await run_in_threadpool(picture_now, request, book_id, idx)


def _picture(book_id: str, idx: int, alt_text: str) -> JSONResponse:
    return JSONResponse({"page_index": idx, "image_ref": page_ref(book_id, idx), "alt_text": alt_text})


__all__ = [
    "PAGE_MEDIA_PREFIX",
    "Failure",
    "PageMaker",
    "failure_for",
    "page_client_from",
    "page_ref",
    "register",
    "stored_name",
]
