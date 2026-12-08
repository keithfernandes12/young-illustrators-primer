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
import os
import threading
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
    CONSENT_SCOPES,
    DEFAULT_PAGES,
    NICKNAME_MAX,
    Book,
    Child,
    Consent,
    Page,
    Settings,
)
from primer.story.client import story_writer_from
from primer.story.interface import FakeStoryWriter, StoryRequest, StoryWriter

#: The only age mode that is built. `story/interface.py` says `grow_vocabulary` is not, and
#: `parent.html` ships it disabled, so an older child gets the mode that exists rather than a
#: setting nothing can honour. The age is still stored; the day the second mode lands it can be
#: offered instead of assumed.
BUILT_AGE_MODE = "learn_to_read"

#: Always recorded, whatever else is asked for: without it there is no lawful basis to make a book
#: at all, so a grant that omitted it would be a grant to do nothing.
REQUIRED_SCOPE = "core_processing"

#: What the record says about **how** consent was taken. A tickbox in a browser proves that
#: somebody clicked a box. It does not prove they are this child's parent, that they are an adult,
#: or that they read anything. Saying so in the record is better than a record that claims more
#: than happened, and the column has no CHECK precisely because which methods count is a question
#: the brief left open for a person (`models.py`, `Consent.method`).
DEMO_METHOD = "demo_checkbox_not_verifiable"

#: Three rounds of changes, then "start again". The harness's cap, and `app/js/dashboard.js`
#: reads `revisions_left` to disable its button on the last one.
MAX_REVISIONS = 3

#: The policy the parent agreed to. Stored per record so a later change to the wording cannot
#: rewrite what somebody actually agreed to.
POLICY_VERSION = "demo-2026-12-05"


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
    writer: Callable[[], StoryWriter] | None = None,
    background: Callable[[Callable[[], None]], None] | None = None,
) -> None:
    """Add the children routes to `app`.

    `engine` is a callable so nothing is built at import time, as `accounts.register` and
    `gate.register` do. Since `db.engine()` caches one engine per process, this adds no second
    pool: it is the same object those two receive.
    """
    from primer.serving import db as db_module

    make_engine = engine or db_module.engine
    # The real `yip-story` when `STORY_WORKER_URL` is set, the Fake otherwise. Resolved once, at
    # registration, for #139 F1's reason: a malformed URL should fail the revision's startup probe
    # rather than every book.
    make_writer = writer or (lambda: story_writer_from(os.environ) or FakeStoryWriter())
    # A seam, so a test runs the build inline and deterministically instead of racing a thread.
    run_in_background = background or (
        lambda work: threading.Thread(target=work, daemon=True).start()
    )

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

    def grant_now(request: Request, child_id: str, scopes: frozenset[str]) -> Response:
        uid = behind_the_gate(request)
        if uid is None:
            return fail(403, "gate_closed", "Ask a grown-up to unlock this.")
        moment = now()
        with make_engine().begin() as connection:
            owned = connection.execute(
                sa.select(Child.child_id).where(
                    Child.child_id == child_id, Child.uid == uid
                )
            ).scalar_one_or_none()
            if owned is None:
                # The same answer as for a profile that does not exist, so a wrong id cannot be
                # used to discover that somebody else's child is real.
                return fail(404, "no_child", "No such profile.")
            for scope in sorted(scopes):
                connection.execute(
                    sa.insert(Consent).values(
                        consent_id=str(uuid.uuid4()),
                        uid=uid,
                        child_id=child_id,
                        scope=scope,
                        state="granted",
                        method=DEMO_METHOD,
                        evidence_ref=None,
                        actor_uid=uid,
                        occurred_at=moment,
                        policy_version=POLICY_VERSION,
                    )
                )
            # The flag and the record move together. The flag is what every other route reads;
            # the records are the history, and a withdrawal later is a new record, never an edit.
            connection.execute(
                sa.update(Child)
                .where(Child.child_id == child_id)
                .values(consent_state="active")
            )
        return JSONResponse({"ok": True, "consent_state": "active"})

    @app.post("/v1/children/{child_id}:grantConsent")
    async def grant_consent(child_id: str, request: Request) -> Response:
        """A one-time code proved somebody controls a mailbox. This is the separate, later act.

        It does not show they are the child's parent, it does not show they are an adult, and it
        is not consent to anything, which is why a profile starts `pending_consent` and the draw
        page stays locked until this runs.
        """
        try:
            asked = (await request.json()).get("scopes") or []
        except ValueError:
            asked = []
        unknown = {str(s) for s in asked} - set(CONSENT_SCOPES)
        if unknown:
            # Refuse rather than silently drop: a caller asking for a scope we do not have is
            # confused about what it is granting, and recording a subset would hide that.
            return fail(400, "unknown_scope", "That is not something to agree to.")
        scopes = frozenset({REQUIRED_SCOPE, *(str(s) for s in asked)})
        return await run_in_threadpool(grant_now, request, child_id, scopes)

    @app.post("/v1/children")
    async def add_child(request: Request) -> Response:
        """Behind the gate: adding a profile is a parent's act, not a child's."""
        try:
            body = NewChild.model_validate_json(await request.body())
        except ValidationError:
            return fail(400, "bad_request", "That is not a profile.")
        return await run_in_threadpool(add_now, request, body)


    # --- books --------------------------------------------------------------------------

    def owned_child(connection: Any, uid: str, child_id: str) -> Any:
        """The child row, but only if this parent owns it. `None` means "answer 404"."""
        return connection.execute(
            sa.select(Child).where(Child.child_id == child_id, Child.uid == uid)
        ).one_or_none()

    def build(book_id: str, request: StoryRequest) -> None:
        """Write the story and finish the book. Runs off the request, so it may take minutes.

        Every exit updates the row: a book left `building` for ever is worse than one that failed,
        because the page polls until the status changes and would spin without end.
        """
        try:
            story = make_writer().write(request)
        except Exception:  # noqa: BLE001 - the row must move whatever went wrong
            # Deliberately nothing from the exception: a writer's message can quote the prompt,
            # which is a child's words (`story/client.py`).
            with make_engine().begin() as connection:
                connection.execute(
                    sa.update(Book).where(Book.book_id == book_id).values(status="failed")
                )
            return
        with make_engine().begin() as connection:
            for index, text in enumerate(story.pages):
                connection.execute(
                    sa.insert(Page).values(book_id=book_id, idx=index, text=text, alt_text="")
                )
            connection.execute(
                sa.update(Book)
                .where(Book.book_id == book_id)
                .values(
                    status="ready",
                    # Left at `draft` the book is finished and invisible: `/v1/reviews` lists
                    # neither `draft` nor anything a person cannot act on, and `library.js`
                    # refuses to open a book that is not `approved`. So a build that never
                    # reaches here reaches nobody.
                    review_state="awaiting_review",
                    title=story.title,
                    page_count=len(story.pages),
                )
            )

    def start_now(request: Request, child_id: str, body: dict[str, Any]) -> Response:
        uid = parent_of(request)
        if uid is None:
            return fail(401, "not_signed_in", "Sign in to continue.")
        with make_engine().begin() as connection:
            child = owned_child(connection, uid, child_id)
            if child is None:
                return fail(404, "no_child", "No such profile.")
            if child.consent_state != "active":
                return fail(403, "no_consent", "A grown-up has not finished setting this up yet.")
            settings = connection.execute(
                sa.select(Settings).where(Settings.child_id == child_id)
            ).one()
            book_id = str(uuid.uuid4())
            connection.execute(
                sa.insert(Book).values(
                    book_id=book_id,
                    child_id=child_id,
                    drawing_id=None,
                    created_at=now(),
                    status="building",
                    # `draft` until a parent reviews it. Also what the schema requires of a book
                    # that later fails: `review_needs_ready` says a failed or refused book must
                    # be `draft`, so that one cannot reach a shelf through the approved query.
                    review_state="draft",
                    # A projection, not a string: the column documents
                    # `{label, confidence, candidates, body_type}`. Only the label is known here,
                    # because `POST /v1/drawings` returns the candidates to the child and the
                    # child picks one; the rest arrives with the slice that stores the drawing.
                    subject={"label": str(body.get("subject") or "")},
                    revision=0,
                    model_versions={},
                    title="",
                )
            )
        story_request = StoryRequest(
            prompt=str(body.get("prompt") or ""),
            age=int(child.age),
            target_words=tuple(settings.target_words or ()),
            # What the child drew. The story is about the drawing, which is the whole product.
            subject=str(body.get("subject") or "") or None,
        )
        # Started only after the row exists, so a poll can never arrive before the book it names.
        run_in_background(lambda: build(book_id, story_request))
        return JSONResponse({"book_id": book_id}, status_code=202)

    @app.post("/v1/books")
    async def start_book(request: Request) -> Response:
        """Returns `{book_id}` at once; the page polls `GET /v1/books/{id}`.

        It cannot be awaited: a story is a generation on a busy worker, and the browser gives up
        long before. `app/js/api.js` is written to this shape already.
        """
        child_id = request.query_params.get("child_id", "")
        try:
            body = await request.json()
        except ValueError:
            body = {}
        if not isinstance(body, dict):
            return fail(400, "bad_request", "That is not a book request.")
        return await run_in_threadpool(start_now, request, child_id, body)

    def session_and_gate(request: Request) -> tuple[str | None, bool]:
        """The uid, and whether the parent gate is open for it.

        Two sequential lookups, never nested: holding a connection while asking for a second one
        would take two of the pool's two (`db.POOL_SIZE`) for one request.
        """
        moment = now()
        uid = signed_in(request, make_engine(), moment)
        if uid is None:
            return None, False
        return uid, open_for(request, make_engine(), moment) == uid

    def when(moment: dt.datetime | None) -> str | None:
        return moment.isoformat() if moment is not None else None

    def pages_of(connection: Any, book_id: str) -> list[str]:
        return list(
            connection.execute(
                sa.select(Page.text).where(Page.book_id == book_id).order_by(Page.idx)
            ).scalars()
        )

    def book_view(row: Any, pages: list[str], *, with_feedback: bool) -> dict[str, object]:
        """The shape `app/js` reads, which is the harness's `book_view`.

        `story.title` and `story.pages` are what `kid.js` renders, and `pages` there are plain
        strings: a flat list of objects renders an empty reader and raises nothing.
        """
        return {
            "book_id": row.book_id,
            "child_id": row.child_id,
            "status": row.status,
            "review_state": row.review_state,
            "revision": row.revision,
            "revisions_left": max(0, MAX_REVISIONS - row.revision),
            "subject": row.subject,
            "description": row.description,
            "story": {"title": row.title, "pages": pages},
            # Neither is built yet. Present and empty, because `api.js` reads the keys.
            "illustrations": [],
            "audio": None,
            # A parent's free text about their child's story, so it is stripped for anyone who
            # is not behind the gate -- which, on a family tablet, is the child.
            "feedback": row.feedback if with_feedback else None,
            "approved_at": when(row.approved_at),
            "rating": row.rating,
        }

    def book_now(request: Request, book_id: str) -> Response:
        uid, gate_open = session_and_gate(request)
        if uid is None:
            return fail(401, "not_signed_in", "Sign in to continue.")
        with make_engine().begin() as connection:
            # Joined on the parent's own children, so another parent's book is a 404 rather than
            # a book they cannot read: the two must be indistinguishable.
            row = connection.execute(
                sa.select(Book)
                .join(Child, Child.child_id == Book.child_id)
                .where(Book.book_id == book_id, Child.uid == uid)
            ).one_or_none()
            if row is None:
                return fail(404, "no_book", "No such book.")
            # An approved book is readable signed in; anything else needs the gate. The child's
            # shelf is handed the `book_id` of its pending tiles, so without this the only thing
            # keeping unreviewed generated text away from a child is a check in the browser.
            if row.review_state != "approved" and not gate_open:
                return fail(403, "gate_closed", "A grown-up is still reading this one.")
            pages = pages_of(connection, book_id)
        return JSONResponse(book_view(row, pages, with_feedback=gate_open))

    @app.get("/v1/books/{book_id}")
    async def read_book(book_id: str, request: Request) -> Response:
        return await run_in_threadpool(book_now, request, book_id)

    def shelf_now(request: Request, child_id: str) -> Response:
        uid = parent_of(request)
        if uid is None:
            return fail(401, "not_signed_in", "Sign in to continue.")
        with make_engine().begin() as connection:
            if owned_child(connection, uid, child_id) is None:
                return fail(404, "no_child", "No such profile.")
            rows = connection.execute(
                sa.select(Book)
                .where(Book.child_id == child_id)
                .order_by(Book.created_at.desc())
            ).all()
        books = []
        for row in rows:
            # A pending entry carries no title and no page count, only the child's own drawing:
            # the whole point of the gate is that unreviewed text does not reach a child, and a
            # generated title is generated text.
            pending = row.review_state in ("draft", "awaiting_review", "changes_requested")
            books.append(
                {
                    "book_id": row.book_id,
                    "review_state": row.review_state,
                    "status": row.status,
                    "title": None if pending else row.title,
                    # Both need the drawing and the cover to be stored objects, which is the
                    # upload slice. `library.js` renders a tile without either.
                    "thumb_ref": None,
                    "drawing_ref": None,
                    "approved_at": when(row.approved_at),
                    "page_count": 0 if pending else row.page_count,
                    "rating": row.rating,
                }
            )
        return JSONResponse({"books": books})

    @app.get("/v1/children/{child_id}/books")
    async def shelf(child_id: str, request: Request) -> Response:
        return await run_in_threadpool(shelf_now, request, child_id)

    # --- the parent's review queue -------------------------------------------------------
    #
    # Without these a book is written, stored, and unreadable for ever: `library.js` opens only
    # an `approved` book, and nothing else can approve one.

    def reviews_now(request: Request) -> Response:
        uid, gate_open = session_and_gate(request)
        if uid is None:
            return fail(401, "not_signed_in", "Sign in to continue.")
        if not gate_open:
            return fail(403, "gate_closed", "Enter your PIN to reach the parent pages.")
        with make_engine().begin() as connection:
            rows = connection.execute(
                # Labelled columns, not `select(Book, Child)`: a Core execute flattens two
                # entities into one row, and unpacking it raises at request time.
                sa.select(
                    Book,
                    Child.nickname.label("child_nickname"),
                    Child.avatar.label("child_avatar"),
                )
                .join(Child, Child.child_id == Book.child_id)
                .where(
                    Child.uid == uid,
                    # Both axes, because neither alone says it. `review_state` alone lets a
                    # refused build into the queue, where there is no story to read; `status`
                    # alone drops a book out of the queue for the whole of its rebuild.
                    Book.status.notin_(("refused", "failed")),
                    Book.review_state.in_(("awaiting_review", "changes_requested")),
                )
                .order_by(Book.created_at)
            ).all()
            items = []
            for row in rows:
                view = book_view(row, pages_of(connection, row.book_id), with_feedback=True)
                view["child"] = {
                    "child_id": row.child_id,
                    "nickname": row.child_nickname,
                    "avatar": row.child_avatar,
                }
                items.append(view)
        return JSONResponse({"reviews": items})

    @app.get("/v1/reviews")
    async def review_queue(request: Request) -> Response:
        return await run_in_threadpool(reviews_now, request)

    def owned_book(connection: Any, uid: str, book_id: str) -> Any:
        return connection.execute(
            sa.select(Book)
            .join(Child, Child.child_id == Book.child_id)
            .where(Book.book_id == book_id, Child.uid == uid)
        ).one_or_none()

    def approve_now(request: Request, book_id: str) -> Response:
        uid, gate_open = session_and_gate(request)
        if uid is None:
            return fail(401, "not_signed_in", "Sign in to continue.")
        if not gate_open:
            return fail(403, "gate_closed", "Enter your PIN to reach the parent pages.")
        with make_engine().begin() as connection:
            row = owned_book(connection, uid, book_id)
            if row is None:
                return fail(404, "no_book", "No such book.")
            if row.status != "ready":
                return fail(409, "not_ready", "This story is not finished yet.")
            connection.execute(
                sa.update(Book)
                .where(Book.book_id == book_id)
                .values(
                    review_state="approved",
                    approved_at=now(),
                    # Dropped, not kept: the reason to hold a parent's words about their child's
                    # story ends when the round they asked for is accepted.
                    feedback=None,
                )
            )
        return JSONResponse({"ok": True, "review_state": "approved"})

    @app.post("/v1/books/{book_id}:approve")
    async def approve(book_id: str, request: Request) -> Response:
        return await run_in_threadpool(approve_now, request, book_id)

    def changes_now(request: Request, book_id: str, feedback: str) -> Response:
        uid, gate_open = session_and_gate(request)
        if uid is None:
            return fail(401, "not_signed_in", "Sign in to continue.")
        if not gate_open:
            return fail(403, "gate_closed", "Enter your PIN to reach the parent pages.")
        if not feedback:
            return fail(400, "no_feedback", "Say what you would like changed.")
        with make_engine().begin() as connection:
            row = owned_book(connection, uid, book_id)
            if row is None:
                return fail(404, "no_book", "No such book.")
            if row.status != "ready" or row.review_state not in (
                "awaiting_review",
                "changes_requested",
            ):
                return fail(409, "not_in_review", "This story is not waiting for you.")
            if row.revision >= MAX_REVISIONS:
                # The cap is the point: three rounds, then "start again" rather than a loop a
                # child is waiting at the end of.
                return fail(409, "revision_cap", "Three rounds is the limit. Start again instead.")
            child = connection.execute(
                sa.select(Child).where(Child.child_id == row.child_id)
            ).one()
            settings = connection.execute(
                sa.select(Settings).where(Settings.child_id == row.child_id)
            ).one()
            # The old pages go now, not when the rewrite lands: a half-replaced book read in
            # between would be two stories at once.
            connection.execute(sa.delete(Page).where(Page.book_id == book_id))
            connection.execute(
                sa.update(Book)
                .where(Book.book_id == book_id)
                .values(
                    status="building",
                    review_state="changes_requested",
                    revision=row.revision + 1,
                    feedback=feedback,
                    page_count=0,
                    title="",
                )
            )
        subject = row.subject.get("label") if isinstance(row.subject, dict) else None
        story_request = StoryRequest(
            # What the parent asked for in their own words. It reaches the writer because that
            # is what a rewrite is; it is never logged.
            prompt=feedback,
            age=int(child.age),
            target_words=tuple(settings.target_words or ()),
            subject=str(subject) if subject else None,
        )
        run_in_background(lambda: build(book_id, story_request))
        return JSONResponse({"ok": True, "review_state": "changes_requested"})

    @app.post("/v1/books/{book_id}:requestChanges")
    async def request_changes(book_id: str, request: Request) -> Response:
        try:
            body = await request.json()
        except ValueError:
            body = {}
        feedback = str(body.get("feedback", "")).strip() if isinstance(body, dict) else ""
        return await run_in_threadpool(changes_now, request, book_id, feedback)


__all__ = ["AGE_MODES", "BUILT_AGE_MODE", "MAX_REVISIONS", "child_view", "register"]
