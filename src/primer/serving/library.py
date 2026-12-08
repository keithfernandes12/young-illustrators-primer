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

**Every route answers 401 to a caller with no session before it does anything else**: before it
reads a body, before it reaches for the database (`uid_of` looks at the cookie first, as
`app.signed_in_parent` does), and before it says anything about the gate.

**Nothing generated reaches a child unreviewed, and nothing unsafe is generated.** A book request
is judged by the same policy and label list the dry run uses (`primer.safety`) before the writer is
called, and the story is judged again before it is kept; a request or story that is flagged ends the
book `refused`, with no text kept. A parent's own free text (`feedback`, which becomes the prompt of
a rewrite) is judged too.

This module never imports `tools/` (KAN-227), and it reaches the database only through
`db.engine()`.
"""

from __future__ import annotations

import datetime as dt
import os
import threading
import uuid
from collections import defaultdict
from collections.abc import Callable, Sequence
from typing import Any

import sqlalchemy as sa
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, Response
from pydantic import BaseModel, ConfigDict, Field, field_validator
from starlette.concurrency import run_in_threadpool

from primer.drawing.worker import _stdout_log  # a private name, borrowed: see `app.py` (#113)
from primer.safety.interface import SafetyClassifier
from primer.safety.labels import LabelGuard
from primer.safety.model import SafetyClassifierModel
from primer.serving import sessions
from primer.serving.accounts import AUTH_COOKIE, signed_in
from primer.serving.answers import fail, read_json
from primer.serving.gate import GATE_COOKIE, open_for
from primer.serving.media import drawing_ref, owned_drawing
from primer.serving.models import (
    AGE_MODES,
    CONSENT_SCOPES,
    DEFAULT_PAGES,
    NICKNAME_MAX,
    Book,
    Child,
    Consent,
    GateSession,
    Page,
    Settings,
)
from primer.serving.pictures import page_ref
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

#: Brief section 9, the harness's `store.THEMES`: slugs only, the colours live in `themes.css`. The
#: app's own validation is where this is enforced (`models.py` says the guard lives in exactly one
#: place and that place is not the schema), and `dashboard.js` renders an unknown theme raw.
THEMES = (
    "moonrise",
    "reef",
    "fernback",
    "thistle",
    "lanternwood",
    "starfield",
    "puddleday",
    "ballroom",
    "comicboom",
)

#: Brief section 1, the harness's `store.AVATARS`: a fixed set, never free text.
AVATARS = ("otter", "moth", "fox", "whale", "beetle", "owl")

#: Bounds chosen **here**, not the harness's (which has none): a profile count a family could not
#: reach, and lengths no honest request needs. They exist so that a session alone cannot store an
#: arbitrary amount of text, or spend an arbitrary amount of GPU.
MAX_CHILDREN = 8
SUBJECT_MAX = 64
PROMPT_MAX = 500
FEEDBACK_MAX = 500
#: Books a child may start in a day. A child making books is the product, and this is far above a
#: family's use; it is the ceiling on what a stolen session can cost.
MAX_BOOKS_PER_DAY = 20
#: `books.title` is `String(255)`; a longer title would raise inside the transaction.
TITLE_MAX = 255


class NewChild(BaseModel):
    """What `parent.html` sends to add a profile."""

    model_config = ConfigDict(extra="ignore")

    nickname: str = Field(default="", max_length=NICKNAME_MAX)
    avatar: str = Field(default="otter", max_length=32)
    theme: str = Field(default="moonrise", max_length=32)
    age: int = Field(default=5, ge=2, le=12)

    @field_validator("avatar")
    @classmethod
    def _avatar_is_known(cls, value: str) -> str:
        if value not in AVATARS:
            raise ValueError("unknown avatar")
        return value

    @field_validator("theme")
    @classmethod
    def _theme_is_known(cls, value: str) -> str:
        if value not in THEMES:
            raise ValueError("unknown theme")
        return value


class Grant(BaseModel):
    """What `grantConsent` is asked for: a list of scope names, and nothing else."""

    model_config = ConfigDict(extra="ignore")

    scopes: list[str] = Field(default_factory=list, max_length=len(CONSENT_SCOPES) + 1)


class NewBook(BaseModel):
    """What `kid.js` sends to start a book.

    `drawing_id` is **a claim**, not a fact: it arrives in a request body, so it is checked
    against this child before it is written. `character_name`, `pages` and the rest of what the
    harness reads are still ignored.
    """

    model_config = ConfigDict(extra="ignore")

    subject: str = Field(default="", max_length=SUBJECT_MAX)
    prompt: str = Field(default="", max_length=PROMPT_MAX)
    #: A uuid4 hex digest, which is what `/v1/drawings` returns. Bounded so a long string never
    #: reaches the query.
    drawing_id: str = Field(default="", max_length=64)


class Changes(BaseModel):
    model_config = ConfigDict(extra="ignore")

    feedback: str = Field(default="", max_length=FEEDBACK_MAX)


def book_counts(rows: Sequence[Any]) -> dict[str, int]:
    """`child_view`'s `books`, which `dashboard.js` reads: the harness's counting rule."""
    counts = {"approved": 0, "pending": 0, "archived": 0}
    for row in rows:
        if row.review_state == "approved":
            counts["approved"] += 1
        elif row.review_state == "archived":
            counts["archived"] += 1
        elif row.status == "ready" or row.review_state != "draft":
            counts["pending"] += 1
    return counts


def child_view(row: Any, counts: dict[str, int] | None = None) -> dict[str, object]:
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
        "books": counts if counts is not None else book_counts([]),
    }


def register(
    app: FastAPI,
    *,
    engine: Callable[[], sa.Engine] | None = None,
    now: Callable[[], dt.datetime] = lambda: dt.datetime.now(dt.UTC),
    writer: Callable[[], StoryWriter] | None = None,
    background: Callable[[Callable[[], None]], None] | None = None,
    classifier: SafetyClassifier | None = None,
    log: Callable[[dict[str, Any]], None] = _stdout_log,
    secure_cookie: bool = True,
) -> None:
    """Add the children routes to `app`.

    `engine` is a callable so nothing is built at import time, as `accounts.register` and
    `gate.register` do. Since `db.engine()` caches one engine per process, this adds no second
    pool: it is the same object those two receive.
    """
    from primer.serving import db as db_module

    make_engine = engine or db_module.engine
    # Resolved once, here, for #139 F1's reason: a malformed `STORY_WORKER_URL` should fail the
    # revision's startup probe rather than every book. The real `yip-story` when the variable is
    # set, the Fake otherwise.
    if writer is not None:
        make_writer = writer
    else:
        configured = story_writer_from(os.environ) or FakeStoryWriter()

        def make_writer() -> StoryWriter:
            return configured

    # The policy the dry run uses, built at registration so a malformed `policy.yaml` also fails the
    # startup probe, and a label list for the subject, which reaches the writer as a label.
    policy = classifier or SafetyClassifierModel()
    label_guard = LabelGuard()
    # A seam, so a test runs the build inline and deterministically instead of racing a thread.
    run_in_background = background or (
        lambda work: threading.Thread(target=work, daemon=True).start()
    )

    def uid_of(request: Request, moment: dt.datetime) -> str | None:
        """The signed-in parent, looking at the cookie **before** the database.

        `signed_in(request, make_engine(), ...)` evaluates `make_engine()` first, so without this a
        signed-out request on a container with no database configured is a 500 and not the 401
        every check in the runbook waits for (the same fix as `app.signed_in_parent`).
        """
        if not request.cookies.get(AUTH_COOKIE):
            return None
        return signed_in(request, make_engine(), moment)

    def parent_of(request: Request) -> str | None:
        return uid_of(request, now())

    def session_and_gate(request: Request) -> tuple[str | None, bool]:
        """The uid, and whether the parent gate is open for it.

        Two sequential lookups, never nested: holding a connection while asking for a second one
        would take two of the pool's two (`db.POOL_SIZE`) for one request.
        """
        moment = now()
        uid = uid_of(request, moment)
        if uid is None:
            return None, False
        return uid, open_for(request, make_engine(), moment) == uid

    async def need_session(request: Request) -> str | JSONResponse:
        """The uid, or the 401 to send. Nothing is read from the request before this."""
        uid = await run_in_threadpool(parent_of, request)
        return uid if uid is not None else fail(401, "not_signed_in", "Sign in to continue.")

    async def need_gate(request: Request) -> str | JSONResponse:
        """The uid behind an open gate, or the refusal to send: 401 signed out, 403 gate shut."""
        uid, gate_open = await run_in_threadpool(session_and_gate, request)
        if uid is None:
            return fail(401, "not_signed_in", "Sign in to continue.")
        if not gate_open:
            return fail(403, "gate_closed", "Enter your PIN to reach the parent pages.")
        return uid

    def counts_for(connection: Any, child_ids: list[str]) -> dict[str, dict[str, int]]:
        grouped: dict[str, list[Any]] = defaultdict(list)
        if child_ids:
            for row in connection.execute(
                sa.select(Book.child_id, Book.review_state, Book.status).where(
                    Book.child_id.in_(child_ids)
                )
            ):
                grouped[row.child_id].append(row)
        return {child_id: book_counts(grouped[child_id]) for child_id in child_ids}

    def list_now(uid: str) -> Response:
        with make_engine().begin() as connection:
            rows = connection.execute(
                sa.select(Child).where(Child.uid == uid).order_by(Child.created_at)
            ).all()
            counts = counts_for(connection, [row.child_id for row in rows])
        return JSONResponse(
            {"children": [child_view(row, counts[row.child_id]) for row in rows]}
        )

    @app.get("/v1/children")
    async def list_children(request: Request) -> Response:
        """Readable with a session alone: the child's own screens need their profile."""
        uid = await need_session(request)
        if isinstance(uid, JSONResponse):
            return uid
        return await run_in_threadpool(list_now, uid)

    def add_now(uid: str, body: NewChild) -> Response:
        child_id = str(uuid.uuid4())
        with make_engine().begin() as connection:
            held = connection.execute(
                sa.select(sa.func.count()).select_from(Child).where(Child.uid == uid)
            ).scalar_one()
            if held >= MAX_CHILDREN:
                return fail(409, "too_many_children", "That is as many profiles as fit.")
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

    def grant_now(uid: str, child_id: str, scopes: frozenset[str]) -> Response:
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
        uid = await need_gate(request)
        if isinstance(uid, JSONResponse):
            return uid
        # An unreadable body is a refusal, never "grant the default": a request that cannot be
        # read has not asked for anything, and `core_processing` is not a default to hand out.
        grant = await read_json(
            request, Grant, refusal=("bad_request", "That is not something to agree to.")
        )
        if isinstance(grant, JSONResponse):
            return grant
        unknown = set(grant.scopes) - set(CONSENT_SCOPES)
        if unknown:
            # Refuse rather than silently drop: a caller asking for a scope we do not have is
            # confused about what it is granting, and recording a subset would hide that.
            return fail(400, "unknown_scope", "That is not something to agree to.")
        scopes = frozenset({REQUIRED_SCOPE, *grant.scopes})
        return await run_in_threadpool(grant_now, uid, child_id, scopes)

    @app.post("/v1/children")
    async def add_child(request: Request) -> Response:
        """Behind the gate: adding a profile is a parent's act, not a child's."""
        uid = await need_gate(request)
        if isinstance(uid, JSONResponse):
            return uid
        body = await read_json(
            request, NewChild, refusal=("bad_request", "That is not a profile.")
        )
        if isinstance(body, JSONResponse):
            return body
        return await run_in_threadpool(add_now, uid, body)

    # --- books --------------------------------------------------------------------------

    def owned_child(connection: Any, uid: str, child_id: str) -> Any:
        """The child row, but only if this parent owns it. `None` means "answer 404"."""
        return connection.execute(
            sa.select(Child).where(Child.child_id == child_id, Child.uid == uid)
        ).one_or_none()

    def request_is_unsafe(prompt: str, subject: str, target_words: tuple[str, ...]) -> bool:
        """Whether the request may not be made into a story: the dry run's checks, in the dry run's way.

        Each client string is judged on its own, because joining them would let a phrase match
        across the seam between two unrelated strings. The subject is a label, so it also goes
        past the short label list (`primer.safety.labels`), exactly as a recogniser's labels do.
        """
        if subject and label_guard.check(subject).flagged:
            return True
        return any(
            policy.check(text).flagged for text in (prompt, subject, *target_words) if text
        )

    def settle(book_id: str, **values: Any) -> None:
        with make_engine().begin() as connection:
            connection.execute(sa.update(Book).where(Book.book_id == book_id).values(**values))

    #: What a first build that did not finish looks like. `review_state` goes back to `draft` because
    #: the `review_needs_ready` CHECK admits a failed or refused book in no other state.
    unfinished = {"review_state": "draft", "title": "", "page_count": 0}

    def build(book_id: str, story_request: StoryRequest, *, rewrite_of: int | None = None) -> None:
        """Write the story and finish the book. Runs off the request, so it may take minutes.

        **Every exit updates the row**: a book left `building` for ever is worse than one that
        failed, because the page polls until the status changes and would spin without end. That
        includes a failure after the writer answered (the page insert, a title the column cannot
        hold, a database that is briefly away), so the whole of it is inside the `try`.

        **A rewrite keeps the old story until the new one lands.** `rewrite_of` is the revision
        before the parent asked, and a rewrite that fails, is refused or comes back empty gives the
        book back as it was -- `ready`, `awaiting_review`, the old pages, the round not spent --
        because `failed` is only ever a first build's outcome: the CHECK wants a failed book in
        `draft`, and a parent who asked for one change should not lose the story they had. On
        success the pages are swapped in the same transaction that finishes the book.

        Nothing from an exception goes anywhere but its type: a writer's message can quote the
        prompt, which is a child's words (`story/client.py`), and SQLAlchemy's own text carries the
        statement's parameters, which here are the story.
        """

        def give_up(outcome: str) -> None:
            if rewrite_of is None:
                settle(book_id, status=outcome, **unfinished)
            else:
                settle(
                    book_id,
                    status="ready",
                    review_state="awaiting_review",
                    revision=rewrite_of,
                    feedback=None,
                )

        try:
            story = make_writer().write(story_request)
            title = (story.title or "").replace("\x00", "")[:TITLE_MAX]
            pages = [str(text).replace("\x00", "") for text in story.pages]
            if not any(page.strip() for page in pages):
                # An empty story is not a finished book: it would read as `ready` with no pages.
                give_up("failed")
                return
            if any(policy.check(text).flagged for text in (title, *pages) if text):
                # The request was harmless and the output was not, which is why the story is
                # judged after as well as the request before. Nothing of it is kept.
                give_up("refused")
                return
            with make_engine().begin() as connection:
                if rewrite_of is not None:
                    connection.execute(sa.delete(Page).where(Page.book_id == book_id))
                for index, text in enumerate(pages):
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
                        # refuses to open a book that is not `approved`.
                        review_state="awaiting_review",
                        title=title,
                        page_count=len(pages),
                    )
                )
        except Exception as error:  # noqa: BLE001 - the row must move whatever went wrong
            log({"message": "book_build_failed", "error": type(error).__name__})
            try:
                give_up("failed")
            except Exception as again:  # noqa: BLE001 - nothing more can be done; say so
                log({"message": "book_build_unsettled", "error": type(again).__name__})

    def start_now(uid: str, child_id: str, body: NewBook) -> Response:
        moment = now()
        with make_engine().begin() as connection:
            child = owned_child(connection, uid, child_id)
            if child is None:
                return fail(404, "no_child", "No such profile.")
            if child.consent_state != "active":
                return fail(403, "no_consent", "A grown-up has not finished setting this up yet.")
            if body.drawing_id and not owned_drawing(connection, uid, child_id, body.drawing_id):
                # Another child's drawing, or one that was never issued. The same answer either
                # way: being refused differently would tell a caller that a drawing exists.
                return fail(404, "no_drawing", "No such drawing.")
            building = connection.execute(
                sa.select(sa.func.count())
                .select_from(Book)
                .where(Book.child_id == child_id, Book.status == "building")
            ).scalar_one()
            if building:
                # One at a time per child: a session alone can start a book, so this and the daily
                # cap are what keep a tablet in the wrong hands from queueing GPU work.
                return fail(429, "already_building", "A story is being made. Wait for it.")
            today = connection.execute(
                sa.select(sa.func.count())
                .select_from(Book)
                .where(Book.child_id == child_id, Book.created_at >= moment - dt.timedelta(days=1))
            ).scalar_one()
            if today >= MAX_BOOKS_PER_DAY:
                return fail(429, "too_many_books", "That is enough stories for today.")
            settings = connection.execute(
                sa.select(Settings).where(Settings.child_id == child_id)
            ).one_or_none()
            target_words = tuple(settings.target_words or ()) if settings is not None else ()
            # Judged before anything is generated, and before the writer is ever called. A refused
            # request is still a book row, so the page that polls it learns the answer in the same
            # way as for a later refusal, and the 202 reveals nothing about the verdict.
            refused = request_is_unsafe(body.prompt, body.subject, target_words)
            book_id = str(uuid.uuid4())
            connection.execute(
                sa.insert(Book).values(
                    book_id=book_id,
                    child_id=child_id,
                    # Checked against this child above. Null when the page sent none, which
                    # is a legal book: a drawing is what a book is *about*, and a book
                    # outlives its drawing being withdrawn.
                    drawing_id=body.drawing_id or None,
                    created_at=moment,
                    status="refused" if refused else "building",
                    # `draft` until a parent reviews it. Also what the schema requires of a book
                    # that fails or is refused (`review_needs_ready`).
                    review_state="draft",
                    # A projection, not a string: the column documents
                    # `{label, confidence, candidates, body_type}`. Only the label is known here,
                    # because `POST /v1/drawings` returns the candidates to the child and the
                    # child picks one; the rest arrives with the slice that links the drawing.
                    subject={"label": body.subject},
                    revision=0,
                    # Which writer made it: a Fake's book is otherwise indistinguishable from a
                    # real one, and the Fake does not write about the drawing.
                    model_versions={"story_writer": type(make_writer()).__name__},
                    title="",
                )
            )
        if refused:
            return JSONResponse({"book_id": book_id}, status_code=202)
        story_request = StoryRequest(
            prompt=body.prompt,
            age=int(child.age),
            target_words=target_words,
            # What the child drew. The story is about the drawing, which is the whole product.
            subject=body.subject or None,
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
        uid = await need_session(request)
        if isinstance(uid, JSONResponse):
            return uid
        body = await read_json(
            request, NewBook, refusal=("bad_request", "That is not a book request.")
        )
        if isinstance(body, JSONResponse):
            return body
        child_id = request.query_params.get("child_id", "")
        return await run_in_threadpool(start_now, uid, child_id, body)

    def when(moment: dt.datetime | None) -> str | None:
        return moment.isoformat() if moment is not None else None

    def pages_of(connection: Any, book_id: str) -> list[str]:
        return list(
            connection.execute(
                sa.select(Page.text).where(Page.book_id == book_id).order_by(Page.idx)
            ).scalars()
        )

    def pictures_of(connection: Any, book_id: str) -> list[dict[str, object]]:
        """The pages that have a picture, as same-origin URLs (`pictures.py`), in page order."""
        return [
            {"page_index": row.idx, "image_ref": page_ref(book_id, row.idx), "alt_text": row.alt_text}
            for row in connection.execute(
                sa.select(Page.idx, Page.alt_text)
                .where(Page.book_id == book_id, Page.illustration_object.is_not(None))
                .order_by(Page.idx)
            )
        ]

    def book_view(
        row: Any,
        pages: list[str],
        *,
        with_feedback: bool,
        pictures: list[dict[str, object]] | None = None,
    ) -> dict[str, object]:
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
            # Made one page at a time while the parent reviews (`pictures.py`). Present even when
            # empty, because `api.js` reads the key. Narration is not built.
            "illustrations": pictures or [],
            "narration": [],
            "reading_level": row.reading_level,
            "consistency": row.consistency,
            "drawing_ref": drawing_ref(row.drawing_id),
            "created_at": when(row.created_at),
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
            pictures = pictures_of(connection, book_id)
        return JSONResponse(book_view(row, pages, with_feedback=gate_open, pictures=pictures))

    @app.get("/v1/books/{book_id}")
    async def read_book(book_id: str, request: Request) -> Response:
        return await run_in_threadpool(book_now, request, book_id)

    def shelf_now(request: Request, uid: str, child_id: str, everything: bool) -> Response:
        with make_engine().begin() as connection:
            child = owned_child(connection, uid, child_id)
            if child is None:
                return fail(404, "no_child", "No such profile.")
            query = sa.select(Book).where(Book.child_id == child_id)
            if not everything:
                # The child's shelf: archived books are off it. `?all=1` is the parent's view of the
                # same shelf, behind the gate, and a child's surface cannot ask for it.
                query = query.where(
                    Book.review_state.in_(
                        ("approved", "draft", "awaiting_review", "changes_requested")
                    )
                )
            # By approval (`ix_books_child_id_review_state_approved_at`), then by when it began.
            rows = connection.execute(
                query.order_by(
                    sa.func.coalesce(Book.approved_at, Book.created_at).desc(), Book.created_at.desc()
                )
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
                    # A cover is still nobody's job to generate; the drawing is the child's
                    # own, served back by `media.py`.
                    "thumb_ref": None,
                    "drawing_ref": drawing_ref(row.drawing_id),
                    "approved_at": when(row.approved_at),
                    "page_count": 0 if pending else row.page_count,
                    "rating": row.rating,
                }
            )
        # `library.js` destructures `{child, books}` and reads `child.theme` first, so a shelf
        # without the profile throws before it draws anything.
        answer = JSONResponse({"child": child_view(child, book_counts(rows)), "books": books})
        if not everything:
            # **The child's shelf closes the gate**, server-side. Brief section 7 says the gate is
            # dropped the moment a child surface opens, and that was a `DELETE /v1/gate` from the
            # browser whose failure `library.js` swallows -- so one failed request left the gate
            # open on a tablet now in a child's hands, where `GET /v1/books/{id}` serves a draft.
            # The row goes before the cookie, as `DELETE /v1/gate` does it.
            token = request.cookies.get(GATE_COOKIE)
            if token:
                with make_engine().begin() as connection:
                    connection.execute(
                        sa.delete(GateSession).where(
                            GateSession.sid_hash == sessions.digest(token)
                        )
                    )
            answer.delete_cookie(
                GATE_COOKIE, path="/", httponly=True, secure=secure_cookie, samesite="strict"
            )
        return answer

    @app.get("/v1/children/{child_id}/books")
    async def shelf(child_id: str, request: Request) -> Response:
        everything = request.query_params.get("all") == "1"
        uid = await (need_gate(request) if everything else need_session(request))
        if isinstance(uid, JSONResponse):
            return uid
        return await run_in_threadpool(shelf_now, request, uid, child_id, everything)

    # --- the parent's review queue -------------------------------------------------------
    #
    # Without these a book is written, stored, and unreadable for ever: `library.js` opens only
    # an `approved` book, and nothing else can approve one.

    def reviews_now(uid: str) -> Response:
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
                view = book_view(
                    row,
                    pages_of(connection, row.book_id),
                    with_feedback=True,
                    pictures=pictures_of(connection, row.book_id),
                )
                view["child"] = {
                    "child_id": row.child_id,
                    "nickname": row.child_nickname,
                    "avatar": row.child_avatar,
                }
                items.append(view)
        return JSONResponse({"reviews": items})

    @app.get("/v1/reviews")
    async def review_queue(request: Request) -> Response:
        uid = await need_gate(request)
        if isinstance(uid, JSONResponse):
            return uid
        return await run_in_threadpool(reviews_now, uid)

    def owned_book(connection: Any, uid: str, book_id: str) -> Any:
        return connection.execute(
            sa.select(Book)
            .join(Child, Child.child_id == Book.child_id)
            .where(Book.book_id == book_id, Child.uid == uid)
        ).one_or_none()

    def approve_now(uid: str, book_id: str) -> Response:
        with make_engine().begin() as connection:
            row = owned_book(connection, uid, book_id)
            if row is None:
                return fail(404, "no_book", "No such book.")
            if row.review_state == "approved":
                # Already done, and said so without stamping it again: a second approve must not
                # move the book in the shelf order by re-writing `approved_at`.
                return JSONResponse({"ok": True, "review_state": "approved"})
            # One conditional UPDATE rather than a read and a write, so an approve cannot land
            # on a book that began a rewrite in between (`gate.charge` is the house pattern).
            approved = connection.execute(
                sa.update(Book)
                .where(
                    Book.book_id == book_id,
                    Book.status == "ready",
                    Book.review_state.in_(("awaiting_review", "changes_requested")),
                )
                .values(
                    review_state="approved",
                    approved_at=now(),
                    # Dropped, not kept: the reason to hold a parent's words about their child's
                    # story ends when the round they asked for is accepted.
                    feedback=None,
                )
            )
            if approved.rowcount != 1:
                return fail(409, "not_ready", "This story is not finished yet.")
        return JSONResponse({"ok": True, "review_state": "approved"})

    @app.post("/v1/books/{book_id}:approve")
    async def approve(book_id: str, request: Request) -> Response:
        uid = await need_gate(request)
        if isinstance(uid, JSONResponse):
            return uid
        return await run_in_threadpool(approve_now, uid, book_id)

    def changes_now(uid: str, book_id: str, feedback: str) -> Response:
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
            ).one_or_none()
            # Conditional on the state read above, so two requests racing for the same round cannot
            # both win: the second finds the book already `building` and gets a 409, and neither
            # can push `revision` past the cap.
            claimed = connection.execute(
                sa.update(Book)
                .where(
                    Book.book_id == book_id,
                    Book.status == "ready",
                    Book.revision == row.revision,
                )
                .values(
                    status="building",
                    review_state="changes_requested",
                    revision=row.revision + 1,
                    feedback=feedback,
                )
            )
            if claimed.rowcount != 1:
                return fail(409, "not_in_review", "This story is not waiting for you.")
            # The old pages and title stay: `build` swaps them in the transaction that finishes the
            # rewrite, and a rewrite that fails gives the book back as it was.
        subject = row.subject.get("label") if isinstance(row.subject, dict) else None
        story_request = StoryRequest(
            # What the parent asked for in their own words, judged above because it is free text
            # that reaches the writer. It is never logged.
            prompt=feedback,
            age=int(child.age),
            target_words=tuple(settings.target_words or ()) if settings is not None else (),
            subject=str(subject) if subject else None,
        )
        revision_before = row.revision
        run_in_background(
            lambda: build(book_id, story_request, rewrite_of=revision_before)
        )
        return JSONResponse({"ok": True, "review_state": "changes_requested"})

    @app.post("/v1/books/{book_id}:requestChanges")
    async def request_changes(book_id: str, request: Request) -> Response:
        uid = await need_gate(request)
        if isinstance(uid, JSONResponse):
            return uid
        body = await read_json(
            request, Changes, refusal=("bad_request", "Say what you would like changed.")
        )
        if isinstance(body, JSONResponse):
            return body
        feedback = body.feedback.strip()
        if not feedback:
            return fail(400, "no_feedback", "Say what you would like changed.")
        # A parent's free text becomes the prompt of a rewrite, so it is judged like any other
        # prompt, before the book is touched: a refusal here leaves the book exactly as it was.
        if policy.check(feedback).flagged:
            return fail(422, "feedback_refused", "That cannot be made into a story.")
        return await run_in_threadpool(changes_now, uid, book_id, feedback)


__all__ = ["AGE_MODES", "BUILT_AGE_MODE", "MAX_REVISIONS", "child_view", "register"]
