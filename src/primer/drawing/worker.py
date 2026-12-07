"""The drawing recogniser behind HTTP, served from a member's GPU (mvp-cloud-deploy S6m).

    python -m primer.drawing.worker --audience https://<the tunnel's address> \\
        --artifact-uri .local-data/drawing-worker-artifacts

**Where it runs.** The KAN-38 owner decided on 2026-12-07 to serve it from the member's laptop GPU,
after the project's one RTX PRO 6000 went to `yip-illustrate` and L4 quota was denied. A tunnel
(Cloudflare Tunnel or ngrok, `docs/runbooks/drawing-worker-setup.md`) gives the laptop a public
HTTPS address with no open port. Crops and masks of children's drawings stay on the laptop
(``--artifact-uri`` a local folder) until an approved uploads bucket exists. On Cloud Run, if GPU
quota is granted, the same module runs with ``--host 0.0.0.0`` and ``--audience`` set to the
service's own URL.

**Who may call it.** A laptop has no Cloud Run invoker check in front of it, so the worker checks
every request itself: a Google-signed identity token, for ``--audience``, whose email is one of
``--allowed-caller`` (default ``yip-api``'s service account), or whose unique account id (``sub``) is
one of ``--allowed-caller-id`` (default ``yip-api``'s): the id is present even in a token minted
without its email. Anyone else gets 401, whatever the URL.
``/healthz`` is the only unauthenticated route, and says only ``ok``.

Three routes, as the illustration worker's:

- ``GET /healthz`` -- liveness: 200, or 503 once the weights failed to load.
- ``GET /readyz`` -- 503 while the weights load; then 200 with which model answers (the ``baseline``
  alias's model id and weights hash). Authenticated.
- ``POST /v1/drawings:analyse`` -- the drawing's bytes as the body (``DrawingRecognizer.analyse``
  takes bytes); the ``DrawingAnalysis`` as JSON (`wire.py`). Authenticated.

**The model** is the character sheet (`sheet.py`: SigLIP 2 for the label, Florence-2, SAM 2.1,
ViTPose), measured on an RTX 4060 at 2.00 GiB of VRAM and 0.82 s a drawing. The SigLIP weights are
the ones the ``baseline`` alias names in ``gs://yip-models/models/drawing/aliases.json`` (S6h),
downloaded once and checked against their sha256, or ``--weights-folder`` for a local folder.

**Privacy.** One JSON line per request, to stdout: route, status, latency, the model id and how
many characters were found -- never the drawing, a label, a description or a reference. Crops and
masks go to ``--artifact-uri`` under content-hash names, which say nothing about the child.

Standard library HTTP, like the illustration worker: one drawing at a time on one GPU.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
import threading
import time
from collections.abc import Callable, Mapping
from dataclasses import asdict, dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from primer.drawing.interface import DrawingRecognizer
from primer.drawing.wire import to_wire

ROUTE_ANALYSE = "/v1/drawings:analyse"
#: A phone photo of a drawing is a few MB; anything this large is not one.
MAX_BODY_BYTES = 15 * 1024 * 1024
MAX_DRAIN_BYTES = 1024 * 1024
SOCKET_TIMEOUT_S = 30.0
DEFAULT_CALLER = "yip-api@young-illustrators-primer.iam.gserviceaccount.com"
#: The same account's unique id: the token's ``sub``, present whether or not the token carries an
#: email. Read 2026-12-07 with ``gcloud iam service-accounts describe … --format='value(uniqueId)'``.
#: A token minted without its email (``gcloud auth print-identity-token --impersonate-service-account``
#: without ``--include-email``) is still recognised by it.
DEFAULT_CALLER_ID = "100198409963848080841"
DEFAULT_MODELS_URI = "gs://yip-models"
KNOWN_ROUTES = {"/healthz": "GET", "/readyz": "GET", ROUTE_ANALYSE: "POST"}


class Unauthorized(Exception):
    """The request carries no acceptable identity. The message is for the log, never the caller."""


class Unavailable(Exception):
    """The check itself could not run (Google's keys could not be fetched): 503, not a verdict on the caller."""


Verifier = Callable[[str], None]


def google_token_verifier(
    audience: str, allowed: tuple[str, ...], allowed_ids: tuple[str, ...] = ()
) -> Verifier:
    """Accept only a Google-signed identity token for ``audience`` from an allowed caller.

    The signature, issuer, expiry and audience are checked by ``google.oauth2.id_token``. The caller
    is then recognised by either claim:
    - its unique account id, the token's ``sub``, if listed in ``allowed_ids``; or
    - its ``email``, if listed in ``allowed`` and ``email_verified``.

    The id is always in the token; the email only when the token was minted in the full format.
    `RemoteRecognizer`'s `fetch_id_token` asks the metadata server for ``format=full``, but a token
    impersonated with gcloud lacks the email unless ``--include-email`` is passed. A Cloud Run service
    gets this check from IAM; a laptop must do it itself.
    """

    def verify(header: str) -> None:
        from google.auth.exceptions import GoogleAuthError, TransportError
        from google.auth.transport.requests import Request
        from google.oauth2 import id_token

        if not header.startswith("Bearer "):
            raise Unauthorized("no bearer token")
        try:
            claims = id_token.verify_oauth2_token(
                header.removeprefix("Bearer "), Request(), audience=audience
            )
        except ValueError as error:  # bad signature, wrong audience, expired, malformed
            raise Unauthorized(type(error).__name__) from error
        except TransportError as error:  # Google's public keys could not be fetched
            raise Unavailable(type(error).__name__) from error
        except GoogleAuthError as error:  # e.g. a wrong issuer
            raise Unauthorized(type(error).__name__) from error
        by_id = claims.get("sub") in allowed_ids
        by_email = claims.get("email_verified") is True and claims.get("email") in allowed
        if not (by_id or by_email):
            raise Unauthorized("caller not allowed")

    return verify


@dataclass(frozen=True)
class ModelInfo:
    """Which model answers, for ``/readyz`` and every response.

    ``weights_sha256`` is the record's, and `resolve_baseline` has checked the file against it."""

    model: str
    pretrained: bool
    weights_sha256: str | None
    encoder_revision: str


class StoreArtifactStore:
    """Crops and masks under ``<uri>/<kind>/<sha256>.png``: content hashes, no names (`sheet.py`)."""

    def __init__(self, uri: str) -> None:
        from primer.data.storage import Store

        self.store = Store(uri)

    def put(self, data: bytes, kind: str) -> str:
        if not re.fullmatch(r"[a-z]+", kind):
            raise ValueError(f"kind is a plain word like 'crop', not {kind!r}")
        rel = f"{kind}/{hashlib.sha256(data).hexdigest()}.png"
        if not self.store.exists(rel):
            self.store.write_bytes(rel, data)
        return self.store.url(rel)


def resolve_baseline(
    models_uri: str, cache_dir: Path, encoder_revision: str
) -> tuple[Path | None, ModelInfo]:
    """The ``baseline`` alias's weights, downloaded into ``cache_dir`` once; None for the pretrained one.

    Reads only: the alias file and the model's folder. The weights file is hashed and compared with
    the record's ``weights_sha256`` here, a cache hit included; a mismatch is fetched once more and
    refused if it still differs, so stale, corrupt or swapped weights never load under the record's name.
    """
    from primer.data.storage import Store
    from primer.drawing.model import file_sha256
    from primer.drawing.register import MODELS, read_aliases, read_record
    from primer.drawing.train import MANIFEST

    store = Store(models_uri)
    baseline = read_aliases(store)["aliases"]["baseline"]
    if not baseline:
        raise ValueError(f"{store.url('models/drawing/aliases.json')} has no baseline alias")
    record = read_record(store, baseline)
    if record is None:
        raise ValueError(f"the baseline alias names {baseline}, which has no record")
    if record.get("pretrained"):
        return None, ModelInfo(baseline, True, None, encoder_revision)
    identity = record["candidate"]
    folder = cache_dir / baseline
    folder.mkdir(parents=True, exist_ok=True)

    def fetch(name: str) -> None:
        target = folder / name
        partial = target.with_suffix(target.suffix + ".partial")
        store.fs.get_file(store.path(f"{MODELS}/{baseline}/{name}"), str(partial))
        partial.replace(target)

    weights = folder / identity["weights"]
    for name in (identity["weights"], MANIFEST):
        if not (folder / name).is_file():
            fetch(name)
    if file_sha256(weights) != identity["weights_sha256"]:
        fetch(identity["weights"])
        if file_sha256(weights) != identity["weights_sha256"]:
            # Not left in the cache: the next start would only hash it again and fail the same way.
            weights.unlink(missing_ok=True)
            raise ValueError(f"the weights of {baseline} do not match the sha256 in its record")
    return folder, ModelInfo(baseline, False, identity["weights_sha256"], encoder_revision)


@dataclass
class Response:
    status: int
    body: dict[str, Any]
    #: The exception type behind a 500, for the log only; the caller sees a generic message.
    error_type: str | None = None


def _stdout_log(record: dict[str, Any]) -> None:
    print(json.dumps(record), flush=True)


class Worker:
    """The routes, without the HTTP server, so tests drive them directly."""

    def __init__(
        self,
        load: Callable[[], tuple[DrawingRecognizer, ModelInfo]],
        verify: Verifier,
        *,
        log: Callable[[dict[str, Any]], None] = _stdout_log,
        clock: Callable[[], float] = time.perf_counter,
    ) -> None:
        self._load = load
        self._verify = verify
        self._log = log
        self._clock = clock
        self._gpu = threading.Lock()
        self.state = "loading"
        self.recognizer: DrawingRecognizer | None = None
        self.info: ModelInfo | None = None

    def load(self) -> None:
        started = self._clock()
        try:
            self.recognizer, self.info = self._load()
        except Exception as error:  # noqa: BLE001 -- on a background thread; anything uncaught is lost
            self.state = "failed"
            self._log(
                {
                    "severity": "ERROR",
                    "message": "weights failed to load",
                    "error": type(error).__name__,
                    # Weights, bucket and cache paths only: nothing a child drew has been read yet.
                    "detail": str(error)[:300],
                }
            )
            return
        self.state = "ready"
        self._log(
            {
                "severity": "INFO",
                "message": "weights loaded",
                "load_ms": round((self._clock() - started) * 1000),
                "model": self.info.model,
            }
        )

    def start(self) -> threading.Thread:
        thread = threading.Thread(target=self.load, name="load-weights", daemon=True)
        thread.start()
        return thread

    def handle(
        self,
        method: str,
        path: str,
        body: bytes = b"",
        *,
        headers: Mapping[str, str] | None = None,
        length: int | None = None,
        preauthorised: bool = False,
    ) -> Response:
        """``preauthorised`` is for the HTTP layer alone: it has already run `authorise` before reading
        the body. Nothing else may pass it."""
        started = self._clock()
        route = urlparse(path).path
        response, found = self._route(
            method,
            route,
            body,
            headers or {},
            len(body) if length is None else length,
            preauthorised,
        )
        record: dict[str, Any] = {
            "severity": "ERROR" if response.status >= 500 else "INFO",
            "message": "request",
            "route": route if route in KNOWN_ROUTES else "unknown",
            "status": response.status,
            "latency_ms": round((self._clock() - started) * 1000),
            "model": self.info.model if self.info else None,
        }
        if found is not None:
            record["characters"] = found
        if response.error_type:
            record["error"] = response.error_type
        if route != "/healthz" or response.status >= 500:
            self._log(record)
        return response

    def log_refusal(self, route: str, response: Response) -> None:
        """The log line for a request refused before its body was read."""
        self._log(
            {
                "severity": "ERROR" if response.status >= 500 else "INFO",
                "message": "request",
                "route": route,
                "status": response.status,
                "error": response.error_type,
                "model": self.info.model if self.info else None,
            }
        )

    def authorise(self, headers: Mapping[str, str]) -> Response | None:
        """None if the caller may proceed, else the refusal. The caller logs it (`log_refusal`, `handle`)."""
        try:
            self._verify(headers.get("authorization", ""))
        except Unauthorized as error:
            response = Response(401, {"error": "unauthorized"}, f"Unauthorized: {error}")
        except Unavailable as error:
            response = Response(503, {"error": "the caller could not be checked"}, f"Unavailable: {error}")
        except Exception as error:  # noqa: BLE001 -- uncaught, it drops the connection and logs nothing
            response = Response(
                503, {"error": "the caller could not be checked"}, f"Unavailable: {type(error).__name__}"
            )
        else:
            return None
        return response

    def _route(
        self,
        method: str,
        path: str,
        body: bytes,
        headers: Mapping[str, str],
        length: int,
        preauthorised: bool = False,
    ) -> tuple[Response, int | None]:
        routes = KNOWN_ROUTES
        if path not in routes:
            return Response(404, {"error": "not found"}), None
        if method != routes[path]:
            return Response(405, {"error": f"use {routes[path]}"}), None
        if path == "/healthz":
            return (
                Response(503, {"status": "failed"})
                if self.state == "failed"
                else Response(200, {"status": "ok"})
            ), None
        denied = None if preauthorised else self.authorise(headers)
        if denied is not None:
            return denied, None
        if path == "/readyz":
            if self.state != "ready" or self.info is None:
                return Response(503, {"status": self.state}), None
            return Response(200, {"status": "ready", "model": asdict(self.info)}), None
        return self._analyse(body, length)

    def _analyse(self, body: bytes, length: int) -> tuple[Response, int | None]:
        if self.state != "ready" or self.recognizer is None or self.info is None:
            return Response(503, {"error": f"the model is {self.state}"}), None
        if length > MAX_BODY_BYTES:
            return Response(413, {"error": f"the body is larger than {MAX_BODY_BYTES} bytes"}), None
        if not body:
            return Response(400, {"error": "the body must be the drawing's bytes"}), None
        from PIL import Image, UnidentifiedImageError

        started = self._clock()
        try:
            with self._gpu:
                analysis = self.recognizer.analyse(body)
        except (ValueError, UnidentifiedImageError, Image.DecompressionBombError) as error:
            # The caller's bytes: not an image PIL can read (`sheet.decode` raises
            # UnidentifiedImageError, an OSError -- so OSError itself is not caught, which would make a
            # real I/O failure the caller's fault), an image too large to decode safely, or a drawing
            # the sheet cannot use. The message is generic: the error's own text could describe it.
            return Response(422, {"error": "the drawing could not be analysed"}, type(error).__name__), None
        except Exception as error:  # noqa: BLE001 -- uncaught, it drops the connection and logs nothing
            return Response(500, {"error": "the drawing could not be analysed"}, type(error).__name__), None
        return (
            Response(
                200,
                {
                    "analysis": to_wire(analysis),
                    "model": asdict(self.info),
                    "analyse_ms": round((self._clock() - started) * 1000),
                },
            ),
            len(analysis.characters),
        )


def make_server(
    worker: Worker, host: str, port: int, *, socket_timeout: float = SOCKET_TIMEOUT_S
) -> ThreadingHTTPServer:
    class Handler(BaseHTTPRequestHandler):
        timeout = socket_timeout

        def _headers(self) -> dict[str, str]:
            return {"authorization": self.headers.get("Authorization", "")}

        def _send(self, response: Response) -> None:
            payload = json.dumps(response.body).encode("utf-8")
            self.send_response(response.status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        def _discard(self, remaining: int) -> None:
            try:
                while remaining > 0:
                    chunk = self.rfile.read(min(remaining, 64 * 1024))
                    if not chunk:
                        return
                    remaining -= len(chunk)
            except OSError:  # a caller that stopped sending: the answer goes out regardless
                return

        def do_GET(self) -> None:
            self._send(worker.handle("GET", self.path, headers=self._headers()))

        def _refuse_unread(self, length: int, limit: int) -> None:
            """Read and discard up to ``limit`` bytes of the body, then close.

            Unread bytes at close make the operating system reset the connection, and the caller
            then loses the answer; discarding them chunk by chunk lets the refusal arrive. Nothing is
            held in memory. A body longer than ``limit`` is closed on, and its sender may see a reset
            instead of the status:

            - a refused caller (no or wrong token, unknown route) gets up to `MAX_BODY_BYTES`, so a
              misconfigured ``yip-api`` sending a whole drawing sees its 401 rather than a reset it
              would report as "worker unreachable";
            - an authorised caller over the cap gets `MAX_BODY_BYTES` + `MAX_DRAIN_BYTES`, so one
              just over it reliably sees its 413; a body larger still may see a reset.

            The cost is that a stranger can make a handler thread read up to 15 MiB; capping threads
            or connections is a tracked follow-up.
            """
            self._discard(min(max(length, 0), limit))
            self.close_connection = True

        def do_POST(self) -> None:
            try:
                length = int(self.headers.get("Content-Length") or 0)
            except ValueError:
                length = -1
            if length < 0:
                self._send(Response(400, {"error": "Content-Length must be a byte count"}))
                self.close_connection = True
                return
            if urlparse(self.path).path != ROUTE_ANALYSE:
                self._refuse_unread(length, MAX_BODY_BYTES)
                self._send(worker.handle("POST", self.path, headers=self._headers()))
                return
            denied = worker.authorise(self._headers())
            if denied is not None:
                self._refuse_unread(length, MAX_BODY_BYTES)
                worker.log_refusal(ROUTE_ANALYSE, denied)
                self._send(denied)
                return
            if length > MAX_BODY_BYTES:
                # Refused by its declared length, so an oversized body is never held in memory.
                self._refuse_unread(length, MAX_BODY_BYTES + MAX_DRAIN_BYTES)
                self._send(
                    worker.handle(
                        "POST", self.path, headers=self._headers(), length=length, preauthorised=True
                    )
                )
            else:
                self._send(
                    worker.handle(
                        "POST",
                        self.path,
                        self.rfile.read(length),
                        headers=self._headers(),
                        preauthorised=True,
                    )
                )

        def log_message(self, format: str, *args: Any) -> None:
            # The default writes request lines to stderr; Worker.handle logs, without content.
            pass

    return ThreadingHTTPServer((host, port), Handler)


def load_sheet(
    *,
    models_uri: str,
    weights_folder: str | None,
    cache_dir: Path,
    artifact_uri: str | None,
    device: str | None,
) -> Callable[[], tuple[DrawingRecognizer, ModelInfo]]:
    """The real model: the character sheet over the ``baseline`` (or ``weights_folder``) SigLIP weights."""

    def load() -> tuple[DrawingRecognizer, ModelInfo]:
        from primer.drawing.model import DrawingConfig, DrawingRecognizerModel, SiglipEncoder, read_candidate
        from primer.drawing.sheet import (
            CharacterSheetRecognizer,
            HuggingFaceSheetModels,
            MemoryArtifactStore,
            default_sheet_config,
        )

        config = DrawingConfig.from_yaml()
        if weights_folder == "pretrained":
            folder, info = None, ModelInfo("pretrained", True, None, config.encoder_revision)
        elif weights_folder:
            folder = Path(weights_folder)
            identity = read_candidate(folder, config)
            info = ModelInfo(folder.name, False, identity["weights_sha256"], config.encoder_revision)
        else:
            folder, info = resolve_baseline(models_uri, cache_dir, config.encoder_revision)
        encoder = SiglipEncoder(config, device=device, candidate=folder)
        sheet_config = default_sheet_config()
        recognizer = CharacterSheetRecognizer(
            recognizer=DrawingRecognizerModel(config, encoder=encoder),
            models=HuggingFaceSheetModels(sheet_config, device=device),
            store=StoreArtifactStore(artifact_uri) if artifact_uri else MemoryArtifactStore(),
            config=sheet_config,
        )
        # Warm every model now, so the first child's drawing does not pay for loading them. A blank
        # page may find no character, which the sheet may refuse; the models are loaded either way.
        try:
            recognizer.analyse(_blank_png())
        except ValueError:
            pass
        return recognizer, info

    return load


def _blank_png(size: int = 64) -> bytes:
    import io

    from PIL import Image

    buffer = io.BytesIO()
    Image.new("RGB", (size, size), "white").save(buffer, format="PNG")
    return buffer.getvalue()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--audience", required=True, help="the URL callers use (the tunnel's https address)")
    parser.add_argument(
        "--allowed-caller",
        action="append",
        default=None,
        help=f"an email allowed to call (default {DEFAULT_CALLER}; naming any caller replaces both defaults)",
    )
    parser.add_argument(
        "--allowed-caller-id",
        action="append",
        default=None,
        help=(
            f"a unique account id (the token's sub) allowed to call (default {DEFAULT_CALLER_ID}, yip-api's; "
            "naming any caller, by email or id, replaces both defaults)"
        ),
    )
    # Loopback by default: the tunnel connects from this machine, and nothing else should.
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=int(os.environ.get("PORT", "8080")))
    parser.add_argument(
        "--models-uri", default=DEFAULT_MODELS_URI, help="where models/drawing/aliases.json lives"
    )
    parser.add_argument(
        "--weights-folder", help="a local S6d candidate folder, or 'pretrained', instead of the alias"
    )
    parser.add_argument("--cache-dir", type=Path, default=Path(".local-data/drawing-worker-cache"))
    parser.add_argument(
        "--artifact-uri", help="where crops and masks go (gs:// or a folder); default in memory"
    )
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    args = parser.parse_args(argv)
    audience = urlparse(args.audience)
    if audience.scheme != "https" or not audience.hostname:
        parser.error("--audience must be the https address callers use")
    if args.allowed_caller or args.allowed_caller_id:
        # Naming any caller replaces the defaults entirely: yip-api is never admitted by the other list.
        allowed = tuple(args.allowed_caller or ())
        allowed_ids = tuple(args.allowed_caller_id or ())
    else:
        allowed, allowed_ids = (DEFAULT_CALLER,), (DEFAULT_CALLER_ID,)

    worker = Worker(
        load_sheet(
            models_uri=args.models_uri,
            weights_folder=args.weights_folder,
            cache_dir=args.cache_dir,
            artifact_uri=args.artifact_uri,
            device=args.device,
        ),
        google_token_verifier(args.audience.rstrip("/"), allowed, allowed_ids),
    )
    server = make_server(worker, args.host, args.port)
    worker.start()
    print(
        json.dumps({"severity": "INFO", "message": "listening", "host": args.host, "port": args.port}),
        flush=True,
    )
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
