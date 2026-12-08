"""`yip-api`: the FastAPI gateway in front of `build_book` (mvp-cloud-deploy S9a, KAN-136).

    uvicorn primer.serving.app:app --host 0.0.0.0 --port 8080 --no-access-log

Three routes in this slice:

- ``GET /healthz`` -- liveness, for Cloud Run and `smoke_test.sh`.
- ``POST /v1/books:dryRun`` -- `build_book` on the six areas' Fakes: the whole path, with no weights,
  no network and no child data. The body is `tests/fixtures/smoke_book_request.json`'s shape. It
  proves the gateway composes a book, and it is what `deploy-cloud-run`'s smoke test calls.
  **Exception:** with ``STORY_WORKER_URL`` set the story comes from `yip-story` (a network call and
  a model), and the answer's ``writer`` field says ``remote``. That story is about the prompt, not
  the drawing: the worker has no field for the drawing's subject or description (KAN-136
  follow-up).
- ``POST /v1/drawings?child_id=`` -- the child's drawing (``{"image": <data URL>}``, `app/js/api.js`)
  to the drawing worker (S6m) through `RemoteRecognizer`. It returns the public projection of the
  analysis: ``{drawing_id, description, characters: [{label, confidence, body_type, candidates}]}``.
  The embedding, keypoints, crops and masks are the private sheet and never leave the server. Off
  (503) unless ``DRAWING_WORKER_URL`` **and** ``DRAWINGS_BUCKET`` are both set.

  The drawing is now **kept**: the bytes go to the drawings bucket under a generated name and the
  `drawings` row records that name, the full sha256 and the public projection. ``drawing_id`` is
  the row's uuid and is opaque -- it was a truncated content hash before this slice. The child is
  checked against the signed-in parent first, and a child that is not theirs is answered exactly
  as one that does not exist. **Consent to *store* is not checked** and is waived for the demo:
  KAN-260.

**The service is public, and the session is the boundary** (2026-12-08). It serves `app/` from
this origin, so a browser reaches it, and a browser cannot present a Google identity token --
Cloud Run's invoker check therefore cannot be what protects it. ``/v1/drawings`` and
``/v1/books:dryRun`` both require a signed-in parent for that reason, and the gating landed before
the public binding did. **If either route is ever opened again, this service must go private with
it** (`infra/serving/service.yaml`, `mvp-cloud-deploy`).

**Not yet**: consent, the book job flow (``POST /v1/books`` 202 + polling), and media. Sessions and
Postgres arrived with app-database S3b and the Cloud SQL connector. ``child_id`` is required, as
the app sends it, and is still not checked against the signed-in parent's children -- a session
says *a* parent is here, not that this child is theirs. Only synthetic or consented drawings should
reach the drawing worker (KAN-94).

**Media is the next gap and two stages want it.** Narration must stream from this origin, because
the CSP is ``media-src 'self'`` (`primer._webheaders`), and the illustrator needs the same route to
serve image bytes without a ``gs://`` URL reaching the page.

**Never logged** (`AGENTS.md` here): request or response bodies, the drawing, labels, descriptions,
the prompt, the story, ``child_id`` or any query string. The one log line per request is method,
route template, status, latency and, on failure, the exception's type, as JSON on stdout.
uvicorn's access log, which prints the query string, is off.
"""

from __future__ import annotations

import base64
import binascii
import datetime as dt
import hashlib
import json
import os
import time
import urllib.error
import uuid
from collections.abc import Awaitable, Callable, Mapping
from dataclasses import asdict
from pathlib import Path
from typing import Any, Final

import sqlalchemy as sa
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator
from starlette.concurrency import run_in_threadpool
from starlette.requests import ClientDisconnect

from primer._webheaders import SECURITY_HEADERS
from primer.drawing.interface import Character, DrawingAnalysis, DrawingRecognizer, FakeDrawingRecognizer

# `_stdout_log` is the drawing worker's one-line JSON logger, borrowed (a private name) so a third
# copy does not appear. A shared logger module is a follow-up, not a reason to depend on the worker.
from primer.drawing.worker import MAX_BODY_BYTES as WORKER_MAX_BODY_BYTES
from primer.drawing.worker import _stdout_log
from primer.illustration.interface import FakeIllustrator
from primer.readability.interface import FakeReadabilityScorer
from primer.safety.interface import SafetyClassifier
from primer.safety.model import SafetyClassifierModel
from primer.serving.accounts import register as register_accounts
from primer.serving.answers import fail
from primer.serving.book import STYLES, Book, build_book
from primer.serving.gate import register as register_gate
from primer.serving.library import register as register_library
from primer.serving.media import register as register_media
from primer.serving.models import Drawing
from primer.serving.objects import ObjectStore, StorageFailed, media_type_for, store_from
from primer.serving.pictures import register as register_pictures
from primer.speech.interface import FakeSpeechSynthesizer
from primer.story.client import (
    StoryGenerationFailed,
    StoryRefused,
    StoryUnavailable,
    StoryUnsupported,
    story_writer_from,
)
from primer.story.interface import FakeStoryWriter, StoryRequest, StoryWriter
from primer.story.writer import StoryGenerationError

#: The drawing worker's own cap on raw bytes, imported so the rule lives in one place (the worker
#: module is standard-library only). Base64 in a data URL adds a third, so the request body is
#: capped a little above that.
MAX_DRAWING_BYTES = WORKER_MAX_BODY_BYTES
MAX_BODY_BYTES = 21 * 1024 * 1024
DRY_RUN_DRAWING_REF = "fixture://dry-run"

Log = Callable[[dict[str, Any]], None]


# ------------------------------------------------------------------------------- dry run


class _Child(BaseModel):
    model_config = ConfigDict(extra="ignore")
    age: int = Field(ge=2, le=12)


class _Drawing(BaseModel):
    model_config = ConfigDict(extra="ignore")
    expected_label: str = Field(default="cat", min_length=1, max_length=64)


class _Story(BaseModel):
    model_config = ConfigDict(extra="ignore")
    prompt: str = Field(min_length=1, max_length=500)
    target_words: list[str] = Field(default_factory=list, max_length=20)


class _Options(BaseModel):
    model_config = ConfigDict(extra="ignore")
    style: str = Field(default="crayon", max_length=32)
    pages: int = Field(default=3, ge=1, le=12)

    @field_validator("style")
    @classmethod
    def _known_style(cls, value: str) -> str:
        if value not in STYLES:
            raise ValueError(f"style must be one of {STYLES}")
        return value


class DryRunRequest(BaseModel):
    """`tests/fixtures/smoke_book_request.json`'s shape; extra fields are ignored."""

    model_config = ConfigDict(extra="ignore")
    request_id: str = Field(default="", max_length=64)
    child: _Child
    drawing: _Drawing = Field(default_factory=_Drawing)
    story: _Story
    options: _Options = Field(default_factory=_Options)


def character_view(character: Character) -> dict[str, Any]:
    """What a parent and the shelf may see of a character: never the embedding, keypoints, crop or mask."""
    return {
        "label": character.label,
        "confidence": character.confidence,
        "body_type": str(character.body_type),
        "candidates": [asdict(candidate) for candidate in character.candidates],
    }


def analysis_view(analysis: DrawingAnalysis) -> dict[str, Any]:
    return {
        "description": analysis.description,
        "characters": [character_view(c) for c in analysis.characters],
    }


def book_view(book: Book) -> dict[str, Any]:
    return {
        "complete": book.complete,
        "pages": book.pages,
        "subject": character_view(book.subject),
        "description": book.description,
        "story": {"title": book.story.title, "pages": list(book.story.pages)},
        "illustrations": [asdict(i) for i in book.illustrations],
        "narration": [asdict(a) for a in book.narration],
        "reading_level": book.reading_level,
        "consistency": book.consistency,
        "safety": asdict(book.safety),
    }


def dry_run_book(
    body: DryRunRequest,
    writer: StoryWriter | None = None,
    classifier: SafetyClassifier | None = None,
) -> Book:
    """`build_book` on the areas' Fakes, except the writer when one is configured.

    The composition is the point, and it does not change: the same six stages in the same order.
    What changed on 2026-12-07 is that `STORY_WORKER_URL` can put the real `yip-story` in the
    writer's place (`mvp-cloud-deploy` S9c), because a story needs only text — no bucket and no
    durable reference, which is what still blocks the illustrator.

    The other five stay Fakes, and two of them have no real counterpart at all: `primer.safety`
    and `primer.readability` are stubs. A dry run is therefore never evidence that a story is
    safe or at the right reading level.
    """
    return build_book(
        request=StoryRequest(
            prompt=body.story.prompt, age=body.child.age, target_words=tuple(body.story.target_words)
        ),
        drawing=b"dry-run",
        drawing_ref=DRY_RUN_DRAWING_REF,
        recognizer=FakeDrawingRecognizer(label=body.drawing.expected_label),
        writer=writer or FakeStoryWriter(pages=body.options.pages),
        scorer=FakeReadabilityScorer(),
        # The real policy blocklist, not a Fake. Until this line the deployed demo ran
        # `FakeSafetyClassifier()` with no markers -- a classifier that flags nothing -- so the
        # safety check in `build_book` was a no-op in the one place it mattered (KAN-41).
        classifier=classifier or SafetyClassifierModel(),
        illustrator=FakeIllustrator(),
        synthesizer=FakeSpeechSynthesizer(),
        style=body.options.style,
    )


# ------------------------------------------------------------------------------- drawings


def decode_data_url(value: str) -> bytes | None:
    """The bytes of a ``data:image/...;base64,`` URL, or None if it is not one."""
    if not value.startswith("data:image/") or ";base64," not in value:
        return None
    try:
        data = base64.b64decode(value.split(",", 1)[1], validate=True)
    except (binascii.Error, ValueError):
        return None
    return data or None


def remote_recognizer_from(environ: Mapping[str, str]) -> DrawingRecognizer | None:
    """`RemoteRecognizer` for ``DRAWING_WORKER_URL``, or None when it is unset (the route is off)."""
    url = environ.get("DRAWING_WORKER_URL", "").strip()
    if not url:
        return None
    from primer.drawing.client import RemoteRecognizer

    return RemoteRecognizer(url, expected_model=environ.get("DRAWING_EXPECTED_MODEL") or None)


# ------------------------------------------------------------------------------------- app


#: Names where `app/` lives. The image sets it (`infra/serving/Dockerfile`) because `pip install`
#: puts this module in site-packages, where no number of `parents` reaches the copy of `app/`.
APP_ROOT_VARIABLE: Final[str] = "PRIMER_APP_ROOT"


def app_root_from(environ: Mapping[str, str], here: Path | None = None) -> Path | None:
    """Where the web app is, or None when this process is not meant to serve it.

    **Set, it must be right.** `PRIMER_APP_ROOT` naming a directory with no `index.html` raises, so
    the revision never passes its startup probe, rather than serving an API whose `/` is a 404 --
    the failure this replaced: the image's non-editable install put this file in site-packages, the
    old `parents[3]` guess landed nowhere, and the mount was skipped without a word (review of #167,
    F2).

    **Unset, it is the source tree**, where `app/` is three directories above this file, and None
    if that has no `index.html` either (tests, an image that does not copy `app/`).
    """
    named = environ.get(APP_ROOT_VARIABLE)
    if named:
        root = Path(named)
        if not (root / "index.html").is_file():
            raise RuntimeError(
                f"{APP_ROOT_VARIABLE}={named!r} has no index.html, so the web app would not be "
                "served; fix the path or unset the variable"
            )
        return root
    guess = (here or Path(__file__)).resolve().parents[3] / "app"
    return guess if (guess / "index.html").is_file() else None


#: Serving the web app from the gateway is what gives the browser one origin: `app/js/api.js`
#: fetches `/v1/...` relative, and the session cookie is `SameSite=Strict`, so a separately hosted
#: front end could not authenticate at all (`mvp-cloud-deploy`, decision of 2026-12-08). Resolved
#: at import, so a wrong `PRIMER_APP_ROOT` fails the startup probe.
APP_ROOT: Final[Path | None] = app_root_from(os.environ)


def signed_in_parent(request: Request) -> str | None:
    """The uid of the signed-in parent, or None, read from the session cookie.

    Imported inside the function because it is the only thing in this module that needs a database:
    `primer.serving.db` is cheap to import but builds an engine on first use, and nothing on the
    `/healthz` path should pay for that.
    """
    from primer.serving import db as db_module
    from primer.serving.accounts import AUTH_COOKIE, signed_in

    # No cookie is "nobody", answered before anything reaches for the database: `db.engine()` below
    # is evaluated before `signed_in` runs, so without this line a signed-out caller on a container
    # with no database configured got a 500 instead of the 401 the runbook's checks wait for.
    if not request.cookies.get(AUTH_COOKIE):
        return None
    return signed_in(request, db_module.engine(), dt.datetime.now(dt.UTC))


#: The prefix every drawing object is stored under. `objects.name_under` adds the uuid.
DRAWINGS_PREFIX: Final = "drawings"


def _default_engine() -> sa.Engine:
    """The app database. Imported inside, for the reason `signed_in_parent` gives."""
    from primer.serving import db as db_module

    return db_module.engine()


def child_consent(engine: sa.Engine, uid: str, child_id: str) -> str | None:
    """The consent state of `child_id` **if it belongs to `uid`**, else None.

    One query answers both questions on purpose. A child of another parent and a child that does
    not exist must be indistinguishable to the caller, and the surest way to keep two answers
    identical is to have only one of them: both arrive here as None. Were this two calls -- "does
    it exist", then "is it yours" -- the first would answer for every parent's children, which is
    exactly the cross-parent read the media route is built to prevent, moved to the write side.
    """
    with engine.begin() as connection:
        row = connection.execute(
            sa.text("SELECT consent_state FROM children WHERE child_id = :child_id AND uid = :uid"),
            {"child_id": child_id, "uid": uid},
        ).first()
    return str(row[0]) if row is not None else None


def record_drawing(
    engine: sa.Engine,
    *,
    drawing_id: str,
    child_id: str,
    image_object: str,
    content_hash: str,
    analysis: dict[str, Any],
    moment: dt.datetime,
) -> None:
    """Write the `drawings` row for an object already in the bucket.

    Deliberately the last step, and deliberately its own function: the route has to survive this
    failing after a successful upload, and a named function is something a test can make raise
    without a broken database or a mock of SQLAlchemy.

    `analysis` is the **public projection** only -- what `/v1/drawings` returns. The embedding,
    keypoints, crops and masks belong in `drawing_sheets`, which this slice does not write.
    """
    # `sa.insert` on the mapped table, not `sa.text`, and `analysis` as a dict: the column is
    # `JSON`, so SQLAlchemy serialises it for the dialect in hand. Passing a `json.dumps` string
    # instead would be stored as a JSON *string* by Postgres while looking right on SQLite, which
    # is the sort of difference a green test run here would not show. `accounts.py` writes
    # `parents.display_order` the same way.
    with engine.begin() as connection:
        connection.execute(
            sa.insert(Drawing).values(
                drawing_id=drawing_id,
                child_id=child_id,
                image_object=image_object,
                content_hash=content_hash,
                analysis=analysis,
                status="active",
                created_at=moment,
            )
        )


def create_app(
    *,
    recognizer: Callable[[], DrawingRecognizer | None] | None = None,
    dry_run_writer: Callable[[], StoryWriter | None] = lambda: story_writer_from(os.environ),
    log: Log = _stdout_log,
    clock: Callable[[], float] = time.perf_counter,
    accounts: Callable[[FastAPI], None] | None = register_accounts,
    parent_gate: Callable[[FastAPI], None] | None = register_gate,
    library: Callable[[FastAPI], None] | None = register_library,
    media: Callable[..., None] | None = register_media,
    pictures: Callable[[FastAPI], None] | None = register_pictures,
    session: Callable[[Request], str | None] = signed_in_parent,
    store: Callable[[], ObjectStore | None] = lambda: store_from(os.environ),
    engine: Callable[[], sa.Engine] | None = None,
    now: Callable[[], dt.datetime] = lambda: dt.datetime.now(dt.UTC),
    web_root: Path | None = APP_ROOT,
) -> FastAPI:
    """The app. ``recognizer`` builds the drawing recogniser (default: from ``DRAWING_WORKER_URL``).

    The recogniser is built here, once, not on the first request: a malformed ``DRAWING_WORKER_URL``
    then fails the import, so the revision never passes its startup probe, instead of every drawing
    answering 500 (review of #139, F1).

    ``session`` says who is signed in, and the default reads the cookie against the database. It is
    a parameter so a test can stand in for it without a database, **not** so a deployment can turn
    it off: every caller that leaves it alone gets the real check. `/v1/drawings` and
    `/v1/books:dryRun` both require it, which is what makes the service safe to expose to a
    browser -- see the note on the gate below.

    ``store`` is where a drawing's bytes go (default: the bucket in ``DRAWINGS_BUCKET``), and
    ``engine`` is the database its row is written to. Both are seams for the same reason
    ``session`` is: the drawing route is now testable with no credentials, no network and no
    bucket. An **unset** ``DRAWINGS_BUCKET`` makes the route answer 503, exactly as an unset
    ``DRAWING_WORKER_URL`` does -- it never means "recognise the drawing but keep no copy", which
    would be a gateway that looks healthy while losing every picture a child draws.

    Like the recogniser, the store is built once here; unlike it, its *client* is built on the
    first request (`objects.GcsObjectStore`), so absent credentials are a 503 rather than a
    revision that fails its startup probe.
    """
    make_recognizer = recognizer or (lambda: remote_recognizer_from(os.environ))
    drawing_recognizer = make_recognizer()
    drawing_store = store()
    # The engine is built on first use, not here, and `held` keeps it to one. A signed-out caller
    # must still get its 401 without the database being touched at all -- that is what `8d5a06a`
    # fixed for the cookie check, and the drawing route must not undo it. `gate.register` holds
    # its engine the same way.
    make_engine = engine or _default_engine
    held: dict[str, sa.Engine] = {}

    def database() -> sa.Engine:
        if "engine" not in held:
            held["engine"] = make_engine()
        return held["engine"]
    # Built once, for the reason the recogniser is: a malformed `STORY_WORKER_URL` then fails the
    # revision's startup probe instead of answering every dry run with a 500 (review of #139, F1).
    story_writer = dry_run_writer()
    # Built here, not per request: a malformed policy.yaml must fail the revision's startup probe,
    # as a bad writer configuration does, and not the first child's request (KAN-41).
    safety_classifier = SafetyClassifierModel()
    app = FastAPI(title="yip-api", docs_url=None, redoc_url=None, openapi_url=None)

    @app.middleware("http")
    async def request_log(request: Request, call_next: Callable[[Request], Awaitable[Response]]) -> Response:
        started = clock()
        # A route may name why it failed (`request.state.error`): the exception's type, never its
        # text, so a person can tell a TLS or DNS fault from a sleeping worker (F10).
        try:
            response = await call_next(request)
        except ClientDisconnect:
            # The caller hung up mid-upload: nobody is left to answer, and it is not a server fault, so
            # it is logged as 499 (the usual code for it) and not as a 500 that would trip an alert.
            request.state.error = "ClientDisconnect"
            response = Response(status_code=499)
        except Exception as error:  # noqa: BLE001 - the last line of defence; see below
            # Anything a route did not handle (a google.auth credentials error, say) would otherwise
            # reach uvicorn, which answers in plain text and logs the traceback with the exception's
            # text, which can hold a child's data. Here it is the app's error shape and one log line
            # that names only the type (F1).
            request.state.error = type(error).__name__
            response = fail(500, "server_error", "Something went wrong. Try again soon.")
        route = request.scope.get("route")
        record: dict[str, Any] = {
            "message": "request",
            "method": request.method,
            # The route template, never the path or query: either can carry an id.
            "route": getattr(route, "path", "unmatched"),
            "status": response.status_code,
            "latency_ms": round((clock() - started) * 1000),
        }
        error_type = getattr(request.state, "error", None)
        if error_type:
            record["error"] = error_type
        log(record)
        return response

    @app.get("/healthz")
    def healthz() -> dict[str, str]:
        return {"status": "ok"}

    @app.post("/v1/books:dryRun")
    async def books_dry_run(request: Request) -> JSONResponse:
        # Signed in first, before the body is even parsed. The service is reachable from a browser,
        # so Cloud Run's IAM is no longer the boundary and this is (KAN-136). A dry run costs CPU
        # and, when `STORY_WORKER_URL` is set, GPU time on `yip-story`.
        if await run_in_threadpool(session, request) is None:
            return fail(401, "not_signed_in", "Sign in to continue.")
        try:
            body = DryRunRequest.model_validate_json(await request.body())
        except ValidationError:
            return fail(400, "bad_request", "That request is not a dry-run book request.")
        try:
            # A remote writer blocks on a network call for up to 75 s; off the event loop, as
            # `/v1/drawings` does, so `/healthz` and other requests are not stalled behind it.
            book = await run_in_threadpool(dry_run_book, body, story_writer, safety_classifier)
        except (StoryGenerationError, StoryGenerationFailed) as error:
            request.state.error = type(error).__name__
            # KAN-121: no attempt passed the writer's checks. Generic outward; the report stays inside.
            return fail(502, "story_failed", "No story could be written for that request.")
        except StoryRefused as error:
            request.state.error = type(error).__name__
            # The worker's own guard said no before generating. A product state, not a fault. The
            # category stays in `error.category` and is not logged or returned (the response is
            # generic, the log line is the exception's type); the triggering words never travel.
            return fail(422, "story_refused", "That request cannot be made into a story.")
        except StoryUnsupported as error:
            request.state.error = type(error).__name__
            # The worker's range (age 3-5, 10 target words) is narrower than the product's, which
            # this gateway's model states. Not clamped (that changes what was asked) and not the
            # caller's error: the writer cannot serve it, and a retry cannot succeed, so 422.
            return fail(422, "story_unsupported", "We cannot write a story for that age or length yet.")
        except StoryUnavailable as error:
            # The class name of the cause too, when there is one: a closed vocabulary of exception
            # types, never a message, so a credentials fault reads differently from a sleeping worker.
            request.state.error = type(error).__name__ + (f":{error.reason}" if error.reason else "")
            return fail(503, "story_unavailable", "The story service is not answering just now.")
        return JSONResponse(
            {
                "request_id": body.request_id,
                "dry_run": True,
                # Which writer produced it. `story_serve.yaml` labels the served model "best
                # available, demo only, not gate-passing", and `serve.py` puts that label on every
                # answer so no response reads as a gated model. The label itself is serving
                # metadata and stays out of `Story`; this flag is the gateway's equivalent, so a
                # caller can still tell a real generation from the Fake.
                "writer": "remote" if story_writer is not None else "fake",
                "book": book_view(book),
            }
        )

    @app.post("/v1/drawings")
    async def drawings(request: Request, child_id: str = "") -> JSONResponse:
        # Before anything else, including the 503: an unauthenticated caller should not even learn
        # whether the recogniser is switched on. This route forwards a child's drawing to a paid
        # GPU worker, and it is the route every "never add allUsers" warning in this repository was
        # written about.
        parent = await run_in_threadpool(session, request)
        if parent is None:
            return fail(401, "not_signed_in", "Sign in to continue.")
        recognizer = drawing_recognizer
        if recognizer is None:
            return fail(503, "recogniser_unavailable", "Drawing recognition is not switched on.")
        if drawing_store is None:
            # No bucket configured. The same answer as no recogniser, and for the same reason: the
            # route cannot do its job. It must not fall back to recognising and storing nothing.
            # The *log* says which of the two it was, because "the recogniser is off" would send
            # an operator to the worker when the fix is one environment variable here.
            request.state.error = "NoDrawingsBucket"
            return fail(503, "recogniser_unavailable", "Drawing recognition is not switched on.")
        if not child_id:
            return fail(400, "no_child", "Say which child this drawing is for.")
        try:
            declared = int(request.headers.get("content-length") or 0)
        except ValueError:
            declared = 0
        if declared > MAX_BODY_BYTES:
            # A header, so it costs nothing; checked before the database so an obviously oversized
            # request is refused without a query.
            return fail(413, "too_large", "That drawing is too large.")
        # Whose child this is: before a single byte of the body is read, and before the paid GPU
        # worker is called. A child of another parent and a child that does not exist get the
        # *same* answer, which is the write-side half of the rule the media route turns on.
        try:
            consent = await run_in_threadpool(child_consent, database(), parent, child_id)
        except sa.exc.SQLAlchemyError as error:
            # Only SQLAlchemy's own errors are 503 here. A fault raised by the Cloud SQL connector
            # (`db.py` builds the engine with `creator=`) arrives unwrapped and is a 500, at this
            # call and at `record_drawing` alike, until KAN-256 gives the engine an owner and maps
            # them. Nothing is stored yet at this point, so nothing is left behind.
            request.state.error = type(error).__name__
            return fail(503, "storage_unavailable", "That drawing could not be saved. Try again soon.")
        if consent is None:
            return fail(404, "no_child", "Say which child this drawing is for.")
        if consent != "active":
            # The parent's own child, so saying so leaks nothing to anyone else, and the app needs
            # to tell them apart: this one is answered by finishing consent, not by trying again.
            return fail(403, "no_consent", "That child's grown-up has not finished setting things up.")
        # ---------------------------------------------------------------------------------
        # CONSENT-TO-STORE IS WAIVED HERE -- KAN-260, a decision of 2026-12-08, not an oversight.
        #
        # `children.consent_state` is checked above; the `store_drawings` **scope** in `consents`
        # is not, so a drawing is kept in the bucket even for a child whose parent allowed
        # processing but not storage. Enforcing it is not a conditional around the upload: with
        # the scope off, the brief requires the object to be deleted when the *review* is
        # resolved -- approved or abandoned -- which needs a review lifecycle, a deletion worker
        # and different consent copy. That is KAN-260, and none of it is needed for a demo whose
        # drawings are synthetic or consented.
        # ---------------------------------------------------------------------------------
        # Read in pieces and stop at the cap: a chunked upload declares no length, and `request.body()`
        # would buffer all of it before the check (review of #139, follow-up).
        pieces: list[bytes] = []
        read = 0
        async for piece in request.stream():
            read += len(piece)
            if read > MAX_BODY_BYTES:
                return fail(413, "too_large", "That drawing is too large.")
            pieces.append(piece)
        raw = b"".join(pieces)
        try:
            body = json.loads(raw or b"{}")
            image = decode_data_url(str(body.get("image", ""))) if isinstance(body, dict) else None
        except ValueError:
            image = None
        if image is None:
            return fail(400, "bad_image", "That drawing did not arrive properly.")
        if len(image) > MAX_DRAWING_BYTES:
            # Over the worker's own cap: the same answer the worker's 413 gets below.
            return fail(413, "too_large", "That drawing is too large.")
        # What the bytes *are*, by their magic numbers, never by what the data URL claimed. The
        # media route will hand this back to a browser as the object's content type, so a type
        # taken on trust here becomes a type a browser is told to believe later.
        media_type = media_type_for(image)
        if media_type is None:
            return fail(400, "bad_image", "That drawing did not arrive properly.")
        try:
            # The call blocks on the network; in the thread pool, a slow worker stalls only this request.
            analysis = await run_in_threadpool(recognizer.analyse, image)
        except urllib.error.HTTPError as error:
            request.state.error = f"HTTPError {error.code}"
            # The worker answered but refused. What that means for the caller depends on why:
            # - 422: the bytes are not an image it can read (or too large to decode safely). That is
            #   the upload's fault, the same as a bad data URL here, so the app can ask for it again.
            # - 413: over the worker's size cap, which this route's own cap matches; the upload's too.
            # - 503: the worker is still loading its models; try again later.
            # - anything else, a 401 above all: this service's identity or audience is wrong, which
            #   retrying will not fix.
            if error.code == 422:
                return fail(400, "bad_image", "That drawing did not arrive properly.")
            if error.code == 413:
                return fail(413, "too_large", "That drawing is too large.")
            if error.code == 503:
                return fail(503, "recogniser_unavailable", "Drawing recognition is resting. Try again soon.")
            return fail(502, "recogniser_error", "The drawing could not be recognised.")
        except (urllib.error.URLError, TimeoutError, OSError) as error:
            # The worker is down, asleep or unreachable (it runs on a member's laptop). Retry later.
            # URLError also covers DNS and TLS faults that retrying will not fix; the logged type
            # (and the wrapped reason's type) lets a person tell those from a sleeping laptop.
            reason = getattr(error, "reason", None)
            request.state.error = type(error).__name__ + (
                f"({type(reason).__name__})" if isinstance(reason, BaseException) else ""
            )
            return fail(503, "recogniser_unavailable", "Drawing recognition is resting. Try again soon.")
        except ValueError as error:
            request.state.error = type(error).__name__
            return fail(502, "recogniser_error", "The drawing could not be recognised.")
        view = analysis_view(analysis)
        # **Recognise, then store, then record.** Nothing needs the bytes durable before
        # recognition -- `analyse` takes them in memory -- and the recogniser runs on a member's
        # laptop, so its 503 is the failure this route meets most often. Uploading first would
        # open an orphan window on every one of those. This order leaves one window, the insert
        # below, and a failure there is cleaned up on a best-effort basis (see the `finally`):
        # best effort, because the delete can fail too and nothing here can fix that.
        try:
            image_object = await run_in_threadpool(drawing_store.put, DRAWINGS_PREFIX, media_type, image)
        except StorageFailed as error:
            # One named exception, because the store translates the client's own (`objects`).
            request.state.error = type(error).__name__
            return fail(503, "storage_unavailable", "That drawing could not be saved. Try again soon.")
        drawing_id = str(uuid.uuid4())
        # "We saw the insert return", not "the row is certainly committed": if a COMMIT's
        # acknowledgement is lost the driver raises after the server committed, and cleanup would
        # then remove an object behind a real row. That is the right side to err on -- a drawing
        # that will not load is recoverable, and a later delete of a name already gone is quiet --
        # where an object no row names is the one case nothing can ever find.
        recorded = False
        try:
            await run_in_threadpool(
                record_drawing,
                database(),
                drawing_id=drawing_id,
                child_id=child_id,
                image_object=image_object,
                # The **full** 64-character digest, which is what `drawings.content_hash` is
                # specified as. The route used to answer with a 32-character truncation of this
                # as the drawing's id; the row's uuid replaces it, and the id is now opaque.
                content_hash=hashlib.sha256(image).hexdigest(),
                analysis=view,
                moment=now(),
            )
            recorded = True
        except sa.exc.SQLAlchemyError as error:
            request.state.error = type(error).__name__
            return fail(503, "storage_unavailable", "That drawing could not be saved. Try again soon.")
        finally:
            if not recorded:
                # In a `finally`, so it runs whatever *exception* the insert raised: a SQLAlchemy
                # error, or the Cloud SQL connector's own faults (an `OSError` raised inside
                # `creator=` is not wrapped by SQLAlchemy). The bytes are in the bucket and no row
                # names them -- a child's drawing the deletion walk, which starts at `children`,
                # could never reach. Best effort: the caller's answer is what the exception already
                # decided, and a raise here would replace it. The tuple is what
                # `GcsObjectStore.delete` can let out; the object name is deliberately *not*
                # logged, as the one string that finds a drawing in the bucket.
                #
                # **What this does not cover:** a *cancellation* of the request task (a shutdown
                # timeout, an enclosing scope). The `await` below is cancelled before it starts,
                # and a cancel during `put` leaves an object this function never learned the name
                # of. A client disconnect is not one: in Starlette it is only a message to
                # `receive`, and does not cancel the handler. Those windows are the orphan
                # sweeper's to close, and it does not exist yet (the follow-up in the plan).
                try:
                    await run_in_threadpool(drawing_store.delete, image_object)
                except (StorageFailed, OSError, ImportError) as cleanup:
                    first = getattr(request.state, "error", "Unrecorded")
                    request.state.error = f"{first}+{type(cleanup).__name__}"
        return JSONResponse({"drawing_id": drawing_id, **view})

    # The account routes live in their own module: they are the only ones that handle a password,
    # and keeping that file small enough to read in one sitting is worth an import. `accounts`
    # builds its provider and engine lazily, so a missing environment variable fails the first
    # request that needs one rather than the startup probe for every route.
    @app.middleware("http")
    async def _security_headers(request: Request, call_next: Any) -> Response:
        """The same headers nginx and the demo harness send, from one source.

        Applied to every response, API included: `connect-src 'self'` is the runtime half of the
        privacy rule, and a JSON error page is as good a place to start a leak as an HTML one.
        """
        response = await call_next(request)
        if request.url.path.startswith("/v1/"):
            # Every API answer carries or describes a parent's session, a child's drawing or a
            # story, and `accounts._private` already says so; a route that chose a value keeps it.
            response.headers.setdefault("Cache-Control", "no-store")
        for name, value in SECURITY_HEADERS.items():
            response.headers.setdefault(name, value)
        return response

    if accounts is not None:
        accounts(app)
    if parent_gate is not None:
        parent_gate(app)
    # After the gate, because adding a profile needs it open, and before any catch-all mount.
    if library is not None:
        library(app)
    # The drawing a book was built from, served back to the child's own screen. Given the same
    # store the upload route uses, so one bucket setting governs both halves.
    if media is not None:
        media(app, store=lambda: drawing_store)
    # A book's pictures: made page by page behind the gate while a parent reviews, served once the
    # book is approved (`pictures.py`). Off (503) unless the worker and both buckets are set.
    if pictures is not None:
        pictures(app)

    # Mounted LAST, and that is load-bearing: a mount at "/" matches anything no earlier route
    # claimed, so registering it before the API would shadow /v1/... and /healthz. html=True makes
    # a directory request serve index.html, which is what the app's multi-page links expect.
    if web_root is not None:
        app.mount("/", StaticFiles(directory=web_root, html=True), name="app")

    return app


app = create_app()
