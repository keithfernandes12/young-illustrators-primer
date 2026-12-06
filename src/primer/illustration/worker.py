"""The illustration GPU worker: S7a's model behind HTTP, for Cloud Run (mvp-cloud-deploy S7b).

    pip install -e ".[illustration]"
    python -m primer.illustration.worker --output-uri gs://<bucket>/pages     # Cloud Run
    python -m primer.illustration.worker --output-uri .local-data/pages --allow-file-refs   # locally

Without an NVIDIA GPU, a local run also needs ``--allow-cpu``: by default the worker refuses to load
on anything but CUDA, so a Cloud Run instance that lost its GPU fails instead of serving at CPU speed.

``yip-illustrate`` is private: ``yip-api`` (or a Pub/Sub push subscription) calls it with an identity
token, one page per request, and puts the returned ``Illustration`` into the ``Book``. The frontend
never calls it. Three routes:

- ``GET /healthz`` -- liveness. 200 while the process is usable, 503 once the weights failed to load,
  so Cloud Run replaces the instance instead of routing to it forever.
- ``GET /readyz`` -- readiness, for the startup probe. 503 while the weights load (tens of seconds),
  200 with the ``ModelVersion`` once a page can be generated.
- ``POST /v1/pages:illustrate`` -- one page. The body names the drawing by ``drawing_ref``; image
  bytes never travel in a request, so a retry or a queue holds a reference, not a child's drawing.

Standard library HTTP, not FastAPI: the worker serves one page at a time on one GPU (Cloud Run
concurrency 1), and CI can then test the real routes without a web stack in the dev extra. The public
API with FastAPI is ``yip-api`` (KAN-136).

Every request writes one JSON line to stdout, which Cloud Logging parses: route, status, latency and
the model's config hash -- never the page text, the subject or the drawing reference.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import threading
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from PIL import Image

from primer.illustration.model import (
    CONFIG_PATH,
    DiffusersPipeline,
    IllustrationConfig,
    IllustratorModel,
    ModelVersion,
)
from primer.illustration.quality import page_quality
from primer.illustration.sketch import DrawingError

ROUTE_ILLUSTRATE = "/v1/pages:illustrate"
#: A page request is a few short strings; anything bigger is not one, and is refused before parsing.
MAX_BODY_BYTES = 16 * 1024
#: How much of a refused body is read and discarded before the 413, so the caller sees the answer.
MAX_DRAIN_BYTES = 1024 * 1024
#: Seconds a socket read may wait (see ``make_server``).
SOCKET_TIMEOUT_S = 60.0
MAX_PAGE_INDEX = 31
MAX_TEXT_CHARS = 1000
MAX_LABEL_CHARS = 64
#: ``build_book``'s default style, so a caller that omits it gets the same page as the in-process path.
DEFAULT_STYLE = "crayon"
#: The fields of a page request, in the order the refusal lists them.
PAGE_FIELDS = ("page_index", "page_text", "drawing_ref", "style", "subject")


class RequestError(ValueError):
    """The request is not a page request. The message goes back to the caller, so it never echoes input."""


@dataclass(frozen=True)
class PageRequest:
    """The body of ``POST /v1/pages:illustrate``: ``Illustrator.illustrate``'s arguments, by reference."""

    page_index: int
    page_text: str
    drawing_ref: str
    style: str = DEFAULT_STYLE
    subject: str | None = None

    @classmethod
    def from_json(cls, body: object, allowed_schemes: tuple[str, ...]) -> PageRequest:
        if not isinstance(body, dict):
            raise RequestError("the body must be a JSON object")
        if set(body) - set(PAGE_FIELDS):
            # The accepted fields are listed, not the caller's: a caller sending `sketch` bytes still
            # learns that the worker never takes them, and nothing the caller chose comes back.
            raise RequestError(
                f"the body has fields the worker does not take; it accepts {', '.join(PAGE_FIELDS)}"
            )

        page_index = body.get("page_index")
        # bool is an int in Python; `true` is not a page number.
        if not isinstance(page_index, int) or isinstance(page_index, bool):
            raise RequestError("page_index must be an integer")
        if not 0 <= page_index <= MAX_PAGE_INDEX:
            raise RequestError(f"page_index must be between 0 and {MAX_PAGE_INDEX}")

        page_text = _text(body, "page_text", MAX_TEXT_CHARS, required=True)
        style = _text(body, "style", MAX_LABEL_CHARS, required=False) or DEFAULT_STYLE
        subject = _text(body, "subject", MAX_LABEL_CHARS, required=False)

        drawing_ref = _text(body, "drawing_ref", MAX_TEXT_CHARS, required=True)
        assert drawing_ref is not None and page_text is not None
        # file:// would let any caller make the worker read a path inside the container, so it is
        # refused unless the worker was started for local development.
        scheme: str | None
        try:
            scheme = urlparse(drawing_ref).scheme
        except ValueError:
            # `gs://[x` and the like: urlparse refuses a malformed host. Refused here, so the caller
            # is told which field is wrong rather than that the whole body is not JSON.
            scheme = None
        if scheme is None:
            raise RequestError("drawing_ref is not a valid URI")
        if scheme not in allowed_schemes:
            raise RequestError(f"drawing_ref must use one of {allowed_schemes}")
        return cls(page_index, page_text, drawing_ref, style, subject)


def _text(body: dict[str, Any], key: str, limit: int, *, required: bool) -> str | None:
    value = body.get(key)
    if value is None and not required:
        return None
    if not isinstance(value, str) or not value.strip():
        raise RequestError(f"{key} must be a non-empty string")
    if len(value) > limit:
        raise RequestError(f"{key} is longer than {limit} characters")
    return value


@dataclass(frozen=True)
class Response:
    status: int
    body: dict[str, Any]
    #: The exception type behind a 500, for the log only; the caller sees a generic message.
    error_type: str | None = None


def _stdout_log(record: dict[str, Any]) -> None:
    print(json.dumps(record), flush=True)


class Worker:
    """The routes, without the HTTP server, so tests drive them directly.

    ``load`` brings the weights onto the GPU; ``start`` runs it in the background so ``/healthz``
    answers while it does. Pages are generated one at a time behind a lock: there is one GPU.
    """

    def __init__(
        self,
        model: IllustratorModel,
        version: ModelVersion,
        load: Callable[[], None],
        *,
        allowed_schemes: tuple[str, ...] = ("gs",),
        device: Callable[[], str | None] = lambda: None,
        log: Callable[[dict[str, Any]], None] = _stdout_log,
        clock: Callable[[], float] = time.perf_counter,
    ) -> None:
        self.model = model
        self.version = version
        self.allowed_schemes = allowed_schemes
        self._load = load
        self._device = device
        self._log = log
        self._clock = clock
        self._gpu = threading.Lock()
        self.state = "loading"

    def load(self) -> None:
        started = self._clock()
        try:
            self._load()
        # A snapshot missing from the cache (OSError), no usable GPU (RuntimeError), an image built
        # without the illustration extra (ImportError), or diffusers refusing incomplete weights
        # (ValueError): this instance can never serve.
        except (OSError, RuntimeError, ImportError, ValueError) as error:
            self._failed(error)
            return
        # Anything else is a bug, so it is re-raised, but only after marking the worker failed. The load
        # runs on a background thread, and an exception left alone would end it silently, leave the
        # worker "loading" with /healthz at 200, and wait for the startup probe to give up.
        except Exception as error:
            self._failed(error)
            raise
        self.state = "ready"
        self._log(
            {
                "severity": "INFO",
                "message": "weights loaded",
                "load_ms": round((self._clock() - started) * 1000),
                "model_config": self.version.config_sha256[:12],
            }
        )

    def _failed(self, error: Exception) -> None:
        self.state = "failed"
        self._log({"severity": "ERROR", "message": "weights failed to load", "error": type(error).__name__})

    def start(self) -> threading.Thread:
        thread = threading.Thread(target=self.load, name="load-weights", daemon=True)
        thread.start()
        return thread

    def handle(self, method: str, path: str, body: bytes = b"", *, length: int | None = None) -> Response:
        """One request. ``length`` is the declared Content-Length when the body was not read."""
        started = self._clock()
        response = self._route(method, urlparse(path).path, body, len(body) if length is None else length)
        record: dict[str, Any] = {
            "severity": "ERROR" if response.status >= 500 else "INFO",
            "message": "request",
            "route": urlparse(path).path,
            "status": response.status,
            "latency_ms": round((self._clock() - started) * 1000),
            "model_config": self.version.config_sha256[:12],
        }
        if response.error_type:
            record["error"] = response.error_type
        # Probes are polled every few seconds, and answer 503 for the whole of a normal startup;
        # logging each would bury the page requests. A failed load is logged once, by load().
        if record["route"] == ROUTE_ILLUSTRATE or response.status == 500:
            self._log(record)
        return response

    def _route(self, method: str, path: str, body: bytes, length: int) -> Response:
        routes = {"/healthz": "GET", "/readyz": "GET", ROUTE_ILLUSTRATE: "POST"}
        if path not in routes:
            return Response(404, {"error": "not found"})
        if method != routes[path]:
            return Response(405, {"error": f"use {routes[path]}"})
        if path == "/healthz":
            if self.state == "failed":
                return Response(503, {"status": "failed"})
            return Response(200, {"status": "ok"})
        if path == "/readyz":
            if self.state != "ready":
                return Response(503, {"status": self.state})
            # The device too, so a revision that came up without its GPU is visible from one probe.
            return Response(200, {"status": "ready", "model": asdict(self.version), "device": self._device()})
        return self._illustrate(body, length)

    def _log_quality(self, control: Image.Image, image: Image.Image) -> None:
        """The page's monitoring signals, best effort: the page is already generated and stored, so a
        failure here is logged by type and never turns that page into an error."""
        try:
            quality = page_quality(control, image).as_dict()
        except (ValueError, TypeError, OSError) as error:
            self._log(
                {"severity": "WARNING", "message": "page quality failed", "error": type(error).__name__}
            )
            return
        # The same 12-character config prefix as the request log, so the two can be joined.
        self._log(
            {
                "severity": "INFO",
                "message": "page quality",
                **quality,
                "model_config": self.version.config_sha256[:12],
            }
        )

    def _illustrate(self, body: bytes, length: int) -> Response:
        if self.state != "ready":
            return Response(503, {"error": f"the model is {self.state}"})
        if length > MAX_BODY_BYTES:
            return Response(413, {"error": f"the body is larger than {MAX_BODY_BYTES} bytes"})
        try:
            request = PageRequest.from_json(json.loads(body or b"null"), self.allowed_schemes)
        except RequestError as error:
            return Response(400, {"error": str(error)})
        # Not only JSONDecodeError: bytes that are not UTF-8 raise UnicodeDecodeError, a number past
        # Python's 4300-digit limit raises ValueError, and deep nesting raises RecursionError. Each is
        # the caller's malformed body, and left uncaught it would drop the connection with no answer.
        except (ValueError, RecursionError):
            return Response(400, {"error": "the body is not JSON"})

        started = self._clock()
        try:
            with self._gpu:
                rendered = self.model.render(
                    request.page_index,
                    request.page_text,
                    request.style,
                    request.subject,
                    drawing_ref=request.drawing_ref,
                )
        except DrawingError as error:
            # load_drawing and prepare_sketch raise it for an unreadable or unusable drawing, with
            # messages written to be shown (they never contain the drawing or its reference). Any other
            # ValueError, from diffusers say, is the server's and falls through to the 500 below, as
            # does DrawingReadError: a read that failed on the server's side (a 403, a timeout).
            return Response(422, {"error": str(error)})
        except Exception as error:  # noqa: BLE001 -- uncaught, it drops the connection and logs nothing
            # CUDA out of memory is a RuntimeError; a failed write to the pages bucket is an OSError.
            # Anything else is caught too: left to the HTTP server, it would drop the connection with
            # no answer and no request log line, so the caller could not tell a server error from a
            # network fault and the log-based 5xx alert would miss it. Generic outward, the type inward.
            return Response(500, {"error": "the page could not be generated"}, type(error).__name__)
        self._log_quality(rendered.control_image, rendered.image)
        return Response(
            200,
            {
                "illustration": asdict(rendered.illustration),
                "model": asdict(self.version),
                "generate_ms": round((self._clock() - started) * 1000),
            },
        )


def hash_checked(
    weights_dir: Path, load: Callable[[], None], check_device: Callable[[], None] = lambda: None
) -> Callable[[], None]:
    """``load``, after checking every file of the package against its manifest's SHA-256.

    It runs in ``Worker.load``, on the background thread, so ``/healthz`` answers while the weights are
    read, and a mismatch (a ``ValueError``) fails the instance instead of loading the wrong weights.
    ``check_device`` runs first, so an instance without its GPU fails before reading gigabytes.
    """

    def checked() -> None:
        from primer.illustration.artifact import open_model

        check_device()
        open_model(weights_dir, check_hashes=True)
        load()

    return checked


def make_server(
    worker: Worker, host: str, port: int, *, socket_timeout: float = SOCKET_TIMEOUT_S
) -> ThreadingHTTPServer:
    class Handler(BaseHTTPRequestHandler):
        # A read that waits longer than this gives up and closes the connection, so a caller that
        # declares a body and never sends it cannot hold a handler thread forever. Page generation is
        # not socket I/O, so a long page is unaffected.
        timeout = socket_timeout

        def _send(self, response: Response) -> None:
            payload = json.dumps(response.body).encode("utf-8")
            self.send_response(response.status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        def _discard(self, remaining: int) -> None:
            while remaining > 0:
                chunk = self.rfile.read(min(remaining, 64 * 1024))
                if not chunk:
                    return
                remaining -= len(chunk)

        def do_GET(self) -> None:
            self._send(worker.handle("GET", self.path))

        def do_POST(self) -> None:
            try:
                length = int(self.headers.get("Content-Length") or 0)
            except ValueError:
                length = -1
            if length < 0:
                self._send(Response(400, {"error": "Content-Length must be a byte count"}))
            elif length > MAX_BODY_BYTES:
                # Refused by its declared length, so an oversized body is never held in memory. Up to
                # MAX_DRAIN_BYTES of it is read and thrown away first, in chunks: closing a socket with
                # unread data resets the connection, and the caller would see the reset, not the 413.
                self._discard(min(length, MAX_DRAIN_BYTES))
                self._send(worker.handle("POST", self.path, length=length))
                self.close_connection = True
            else:
                self._send(worker.handle("POST", self.path, self.rfile.read(length)))

        def log_message(self, format: str, *args: Any) -> None:
            # The default writes every request line to stderr; Worker.handle already logs, without paths.
            pass

    return ThreadingHTTPServer((host, port), Handler)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--weights-dir", type=Path, help="read-only base/ and controlnet/ snapshots")
    parser.add_argument("--config", type=Path, default=CONFIG_PATH)
    parser.add_argument("--config-sha256", help="required hash of an externally selected config")
    parser.add_argument("--host", default="0.0.0.0")
    # Cloud Run sets PORT.
    parser.add_argument("--port", type=int, default=int(os.environ.get("PORT", "8080")))
    parser.add_argument(
        "--output-uri",
        default=os.environ.get("ILLUSTRATION_OUTPUT_URI"),
        help="gs:// prefix (or a local folder) the pages are written under; env ILLUSTRATION_OUTPUT_URI",
    )
    parser.add_argument(
        "--allow-file-refs",
        action="store_true",
        help="accept file:// drawing_refs too; local development only, never on Cloud Run",
    )
    parser.add_argument(
        "--allow-cpu",
        action="store_true",
        help="load without a CUDA GPU (MPS or CPU); local development only, never on Cloud Run",
    )
    args = parser.parse_args(argv)
    if not args.output_uri:
        parser.error("--output-uri (or ILLUSTRATION_OUTPUT_URI) is required")

    version = ModelVersion.from_yaml(args.config)
    if args.config != CONFIG_PATH and not args.config_sha256:
        parser.error("an external config requires --config-sha256")
    if args.config_sha256 and version.config_sha256 != args.config_sha256:
        parser.error("config hash does not match selected release")
    config = IllustrationConfig.from_yaml(args.config)
    pipeline = DiffusersPipeline(config, weights_dir=args.weights_dir, require_gpu=not args.allow_cpu)
    load: Callable[[], None] = pipeline.load
    if args.weights_dir:
        from primer.illustration.artifact import open_model

        # The cheap checks (manifest, config, file sizes) refuse the wrong package before the server
        # starts. Hashing every file reads all of the weights, so it runs in the background load step.
        _, packaged_version = open_model(args.weights_dir, check_hashes=False)
        if packaged_version.config_sha256 != version.config_sha256:
            parser.error("weights package does not match the selected config")
        load = hash_checked(args.weights_dir, pipeline.load, pipeline.check_device)
    worker = Worker(
        IllustratorModel(args.output_uri, config, pipeline=pipeline),
        version,
        load,
        allowed_schemes=("gs", "file") if args.allow_file_refs else ("gs",),
        device=lambda: pipeline.device,
    )
    server = make_server(worker, args.host, args.port)
    worker.start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
