"""`yip-api`: the FastAPI gateway in front of `build_book` (mvp-cloud-deploy S9a, KAN-136).

    uvicorn primer.serving.app:app --host 0.0.0.0 --port 8080 --no-access-log

Three routes in this slice:

- ``GET /healthz`` -- liveness, for Cloud Run and `smoke_test.sh`.
- ``POST /v1/books:dryRun`` -- `build_book` on the six areas' Fakes: the whole path, with no weights,
  no network and no child data. The body is `tests/fixtures/smoke_book_request.json`'s shape. It
  proves the gateway composes a book, and it is what `deploy-cloud-run`'s smoke test calls.
- ``POST /v1/drawings?child_id=`` -- the child's drawing (``{"image": <data URL>}``, `app/js/api.js`)
  to the drawing worker (S6m) through `RemoteRecognizer`. It returns the public projection of the
  analysis: ``{drawing_id, description, characters: [{label, confidence, body_type, candidates}]}``.
  The embedding, keypoints, crops and masks are the private sheet and never leave the server. Off
  (503) unless ``DRAWING_WORKER_URL`` is set.

**Not yet** (later S9 slices and app-database S2b/S3b/S4): sessions, consent, Postgres, the book job
flow (``POST /v1/books`` 202 + polling), media. Until sessions and consent exist, nothing here can
tell whose drawing it is or whether a parent agreed. So **this service deploys private** (no public
invoker; `infra/serving/service.yaml`), and only synthetic or consented drawings reach it (KAN-94).
``child_id`` is required, as the app sends it, but cannot be checked yet.

**Never logged** (`AGENTS.md` here): request or response bodies, the drawing, labels, descriptions,
the prompt, the story, ``child_id`` or any query string. The one log line per request is method,
route template, status and latency, as JSON on stdout. uvicorn's access log, which prints the query
string, is off.
"""

from __future__ import annotations

import base64
import binascii
import hashlib
import json
import os
import time
import urllib.error
from collections.abc import Awaitable, Callable, Mapping
from dataclasses import asdict
from typing import Any

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, Response
from pydantic import BaseModel, ConfigDict, Field, ValidationError
from starlette.concurrency import run_in_threadpool

from primer.drawing.interface import Character, DrawingAnalysis, DrawingRecognizer, FakeDrawingRecognizer
from primer.illustration.interface import FakeIllustrator
from primer.readability.interface import FakeReadabilityScorer
from primer.safety.interface import FakeSafetyClassifier
from primer.serving.book import Book, build_book
from primer.speech.interface import FakeSpeechSynthesizer
from primer.story.interface import FakeStoryWriter, StoryRequest, StoryWriter
from primer.story.writer import StoryGenerationError

#: The drawing worker caps raw bytes at 15 MiB (`primer.drawing.worker`); base64 in a data URL adds
#: a third, so the request body is capped a little above that.
MAX_DRAWING_BYTES = 15 * 1024 * 1024
MAX_BODY_BYTES = 21 * 1024 * 1024
DRY_RUN_DRAWING_REF = "fixture://dry-run"

Log = Callable[[dict[str, Any]], None]


def _stdout_log(record: dict[str, Any]) -> None:
    print(json.dumps(record), flush=True)


def fail(status: int, error: str, message: str) -> JSONResponse:
    """The error shape `app/js/api.js` reads: ``{error, message}`` plus the status."""
    return JSONResponse({"error": error, "message": message}, status_code=status)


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


def dry_run_book(body: DryRunRequest, writer: StoryWriter | None = None) -> Book:
    """`build_book` on every area's Fake: the composition, never a model."""
    return build_book(
        request=StoryRequest(
            prompt=body.story.prompt, age=body.child.age, target_words=tuple(body.story.target_words)
        ),
        drawing=b"dry-run",
        drawing_ref=DRY_RUN_DRAWING_REF,
        recognizer=FakeDrawingRecognizer(label=body.drawing.expected_label),
        writer=writer or FakeStoryWriter(pages=body.options.pages),
        scorer=FakeReadabilityScorer(),
        classifier=FakeSafetyClassifier(),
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


def drawing_id_for(image: bytes) -> str:
    """A content hash: it names the drawing without saying anything about the child.

    Not persisted in this slice (no database yet); app-database S2b gives drawings real ids.
    """
    return hashlib.sha256(image).hexdigest()[:32]


def remote_recognizer_from(environ: Mapping[str, str]) -> DrawingRecognizer | None:
    """`RemoteRecognizer` for ``DRAWING_WORKER_URL``, or None when it is unset (the route is off)."""
    url = environ.get("DRAWING_WORKER_URL", "").strip()
    if not url:
        return None
    from primer.drawing.client import RemoteRecognizer

    return RemoteRecognizer(url, expected_model=environ.get("DRAWING_EXPECTED_MODEL") or None)


# ------------------------------------------------------------------------------------- app


def create_app(
    *,
    recognizer: Callable[[], DrawingRecognizer | None] | None = None,
    dry_run_writer: Callable[[], StoryWriter | None] = lambda: None,
    log: Log = _stdout_log,
    clock: Callable[[], float] = time.perf_counter,
) -> FastAPI:
    """The app. ``recognizer`` builds the drawing recogniser (default: from ``DRAWING_WORKER_URL``)."""
    make_recognizer = recognizer or (lambda: remote_recognizer_from(os.environ))
    app = FastAPI(title="yip-api", docs_url=None, redoc_url=None, openapi_url=None)
    built: dict[str, DrawingRecognizer | None] = {}

    def drawing_recognizer() -> DrawingRecognizer | None:
        if "recognizer" not in built:
            built["recognizer"] = make_recognizer()
        return built["recognizer"]

    @app.middleware("http")
    async def request_log(request: Request, call_next: Callable[[Request], Awaitable[Response]]) -> Response:
        started = clock()
        response = await call_next(request)
        route = request.scope.get("route")
        # The route template, never the path or query: either can carry an id.
        log(
            {
                "message": "request",
                "method": request.method,
                "route": getattr(route, "path", "unmatched"),
                "status": response.status_code,
                "latency_ms": round((clock() - started) * 1000),
            }
        )
        return response

    @app.get("/healthz")
    def healthz() -> dict[str, str]:
        return {"status": "ok"}

    @app.post("/v1/books:dryRun")
    async def books_dry_run(request: Request) -> JSONResponse:
        try:
            body = DryRunRequest.model_validate_json(await request.body())
        except ValidationError:
            return fail(400, "bad_request", "That request is not a dry-run book request.")
        try:
            book = dry_run_book(body, dry_run_writer())
        except StoryGenerationError:
            # KAN-121: no attempt passed the writer's checks. Generic outward; the report stays inside.
            return fail(502, "story_failed", "No story could be written for that request.")
        return JSONResponse({"request_id": body.request_id, "dry_run": True, "book": book_view(book)})

    @app.post("/v1/drawings")
    async def drawings(request: Request, child_id: str = "") -> JSONResponse:
        recognizer = drawing_recognizer()
        if recognizer is None:
            return fail(503, "recogniser_unavailable", "Drawing recognition is not switched on.")
        if not child_id:
            return fail(400, "no_child", "Say which child this drawing is for.")
        try:
            declared = int(request.headers.get("content-length") or 0)
        except ValueError:
            declared = 0
        if declared > MAX_BODY_BYTES:
            return fail(413, "too_large", "That drawing is too large.")
        raw = await request.body()
        if len(raw) > MAX_BODY_BYTES:
            return fail(413, "too_large", "That drawing is too large.")
        try:
            body = json.loads(raw or b"{}")
            image = decode_data_url(str(body.get("image", ""))) if isinstance(body, dict) else None
        except ValueError:
            image = None
        if image is None or len(image) > MAX_DRAWING_BYTES:
            return fail(400, "bad_image", "That drawing did not arrive properly.")
        try:
            # The call blocks on the network; in the thread pool, a slow worker stalls only this request.
            analysis = await run_in_threadpool(recognizer.analyse, image)
        except urllib.error.HTTPError as error:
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
        except (urllib.error.URLError, TimeoutError, OSError):
            # The worker is down, asleep or unreachable (it runs on a member's laptop). Retry later.
            return fail(503, "recogniser_unavailable", "Drawing recognition is resting. Try again soon.")
        except ValueError:
            return fail(502, "recogniser_error", "The drawing could not be recognised.")
        return JSONResponse({"drawing_id": drawing_id_for(image), **analysis_view(analysis)})

    return app


app = create_app()
