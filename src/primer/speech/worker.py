"""The read-aloud worker: the selected recogniser behind HTTP, for Cloud Run (KAN-194).

    pip install -e ".[speech-serve]"
    python -m primer.speech.worker --config <run>/recognizer.json                        # Hub or HF cache
    python -m primer.speech.worker --config /models/recognizer.json --model-dir /models/weights   # offline
    python -m primer.speech.worker --config /models/recognizer.json --model-dir /models/weights \\
        --manifest /models/manifest.json                    # offline, checked against the package

``yip-asr`` is private: ``yip-api`` calls it with an identity token, one page per request, and hands
the result to the learner profile. The frontend never calls it. Three routes, the same shape as the
illustration worker (``primer.illustration.worker``), except that the health routes do not end in
"z": Cloud Run's frontend reserves such paths and answers ``/healthz`` with its own 404, so a
smoke test from outside could never reach it.

- ``GET /health`` -- liveness. 200 while the process is usable, 503 once the weights failed to load,
  so Cloud Run replaces the instance instead of routing to it forever.
- ``GET /ready`` -- readiness, for the startup probe. 503 while the weights load, 200 with the
  SHA-256 of ``recognizer.json``, the configuration's name and the device once a clip can be scored.
- ``POST /v1/readings:score`` -- one page read aloud: ``page_index``, ``page_text`` and the clip as
  ``audio_wav_base64``. The answer is which page words were misread or skipped. The words the
  recogniser heard never leave the worker: no transcript is returned, logged or kept.

**The audio travels in the request body.** That is a deliberate exception to the team's rule that
inputs travel by reference (the illustration worker's ``drawing_ref``). A reference needs the clip
stored somewhere first, and a child's voice must never be stored (``privacy-guard``; the owner's
decision for KAN-194). In the body, the clip exists only in this request's memory: it is decoded,
scored and dropped when the response is sent, and nothing here writes it anywhere. The price is a
larger body, so the caps below are tighter than a reference would need: a body of at most
``MAX_BODY_BYTES``, a clip of at most ``MAX_AUDIO_BYTES`` and ``MAX_AUDIO_S`` seconds.

Standard library HTTP, not FastAPI, for the reasons the illustration worker gives (team decision
2026-12-05, ``docs/plans/mvp-cloud-deploy.md``): one clip at a time on one model, and CI tests the
real routes without a web stack.

Every scored request writes one JSON line to stdout, which Cloud Logging parses: route, status,
latency, the config hash, and counts for the drift monitor (KAN-196) -- clip length, page and heard
word counts, the misread rate and a runaway flag. Never the audio, the page text, or any word.
"""

from __future__ import annotations

import argparse
import base64
import binascii
import hashlib
import io
import json
import os
import sys
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import numpy as np

from primer.speech.alignment import align, normalize
from primer.speech.evaluate import WordErrors, is_runaway
from primer.speech.interface import SAMPLE_RATE, SpeechRecognizer
from primer.speech.manifest import ManifestError

ROUTE_SCORE = "/v1/readings:score"
#: The largest clip, as decoded bytes. Thirty seconds of 16 kHz 16-bit mono WAV is about 0.96 MB.
MAX_AUDIO_BYTES = 1024 * 1024
#: A page is read in well under this; a longer clip is not one page, and costs a minute of CPU.
MAX_AUDIO_S = 30.0
#: The sample rates a clip may declare. Resampling's filter grows with the rate, so a few KB whose
#: header claims a million Hz would take gigabytes to resample (#113-F1); real recorders use 8-48 kHz.
MIN_SAMPLE_RATE = 8_000
MAX_SAMPLE_RATE = 48_000
MAX_TEXT_CHARS = 2000
MAX_PAGE_INDEX = 31
#: Base64 of the largest clip (4/3 of it) plus the page text, even if every character is a JSON escape.
MAX_BODY_BYTES = 1536 * 1024
#: How much of a refused body is read and discarded before the 413, so the caller sees the answer.
MAX_DRAIN_BYTES = 2 * 1024 * 1024
#: Seconds a socket read may wait (see ``make_server``).
SOCKET_TIMEOUT_S = 60.0
#: Half a second of silence, transcribed once at startup: it loads the weights (they load lazily, on
#: the first ``transcribe``) and proves inference runs before the startup probe reports ready.
WARMUP_SAMPLES = SAMPLE_RATE // 2
#: What scoring a clip can raise that is the server's fault, answered with a generic 500: out of memory
#: or a torch failure (RuntimeError, MemoryError), a tensor shape or dtype the model refuses
#: (ValueError, TypeError, LookupError, ArithmeticError, AttributeError), a weights file gone from the
#: mount (OSError). Anything else is a bug and reaches the server's ``handle_error``.
SCORING_ERRORS = (
    RuntimeError,
    MemoryError,
    ValueError,
    TypeError,
    LookupError,
    ArithmeticError,
    AttributeError,
    OSError,
)
#: The fields of a score request, in the order the refusal lists them.
SCORE_FIELDS = ("page_index", "page_text", "audio_wav_base64")


class RequestError(ValueError):
    """The body is not a score request. The message goes back to the caller, so it never echoes input.

    `status` is 400 when the body cannot be read at all (not a JSON object, not base64), 413 when the
    clip is too big, and 422 when it reads but is not a request this worker can score.
    """

    def __init__(self, message: str, status: int = 422) -> None:
        super().__init__(message)
        self.status = status


class AudioError(ValueError):
    """The clip decodes to nothing usable. A decoder raises it; its message is shown to the caller."""


class ConfigMismatch(ValueError):
    """``recognizer.json`` is not the configuration the release selected (``--expect-config-sha256``)."""


@dataclass(frozen=True)
class ScoreRequest:
    """The body of ``POST /v1/readings:score``, with the clip already base64-decoded."""

    page_index: int
    page_text: str
    audio: bytes

    @classmethod
    def from_json(cls, body: object) -> ScoreRequest:
        if not isinstance(body, dict):
            raise RequestError("the body must be a JSON object", 400)
        if set(body) - set(SCORE_FIELDS):
            # The accepted fields are listed, not the caller's, so nothing the caller chose comes back.
            raise RequestError(
                f"the body has fields the worker does not take; it accepts {', '.join(SCORE_FIELDS)}"
            )
        page_index = body.get("page_index")
        # bool is an int in Python; `true` is not a page number.
        if not isinstance(page_index, int) or isinstance(page_index, bool):
            raise RequestError("page_index must be an integer")
        if not 0 <= page_index <= MAX_PAGE_INDEX:
            raise RequestError(f"page_index must be between 0 and {MAX_PAGE_INDEX}")

        page_text = body.get("page_text")
        if not isinstance(page_text, str) or not page_text.strip():
            raise RequestError("page_text must be a non-empty string")
        if len(page_text) > MAX_TEXT_CHARS:
            raise RequestError(f"page_text is longer than {MAX_TEXT_CHARS} characters")
        if not normalize(page_text):
            raise RequestError("page_text has no words to read")

        encoded = body.get("audio_wav_base64")
        if not isinstance(encoded, str) or not encoded:
            raise RequestError("audio_wav_base64 must be a non-empty string")
        # Checked before decoding, so an oversized clip is never decoded into memory.
        if len(encoded) > 4 * -(-MAX_AUDIO_BYTES // 3):
            raise RequestError(f"the audio is larger than {MAX_AUDIO_BYTES} bytes", 413)
        try:
            audio = base64.b64decode(encoded, validate=True)
        except (binascii.Error, ValueError):
            raise RequestError("audio_wav_base64 is not valid base64", 400) from None
        if len(audio) > MAX_AUDIO_BYTES:
            raise RequestError(f"the audio is larger than {MAX_AUDIO_BYTES} bytes", 413)
        return cls(page_index, page_text, audio)


def decode_clip(data: bytes) -> np.ndarray:
    """Mono float32 samples at 16 kHz from a WAV or FLAC file, in memory; stereo is mixed to mono.

    The header is read first, so a small compressed file that would decode to an hour of audio, or
    one whose sample rate would make resampling take gigabytes, is refused before it is decoded.
    ``soundfile`` comes from the ``speech-serve`` extra and is imported here, so the tests that inject
    a decoder need none.
    """
    import soundfile

    from primer.speech.data import decode_audio

    try:
        info = soundfile.info(io.BytesIO(data))
    except (RuntimeError, TypeError, ValueError):  # soundfile.LibsndfileError is a RuntimeError
        raise AudioError("the audio is not a readable WAV or FLAC file") from None
    if not MIN_SAMPLE_RATE <= info.samplerate <= MAX_SAMPLE_RATE:
        raise AudioError(
            f"the audio's sample rate must be between {MIN_SAMPLE_RATE} and {MAX_SAMPLE_RATE} Hz"
        )
    if info.duration > MAX_AUDIO_S:
        raise AudioError(f"the audio is longer than {MAX_AUDIO_S:g} seconds")
    try:
        return decode_audio(data)
    except (RuntimeError, TypeError, ValueError):
        raise AudioError("the audio is not a readable WAV or FLAC file") from None


def config_sha256(data: bytes) -> str:
    """The model version: the SHA-256 of ``recognizer.json`` as stored, the file ``register.py`` registers."""
    return hashlib.sha256(data).hexdigest()


@dataclass(frozen=True)
class Response:
    status: int
    body: dict[str, Any]
    #: The exception type behind a 500, for the log only; the caller sees a generic message.
    error_type: str | None = None
    #: Label-free counts for the drift monitor, for the log only. Never words.
    quality: dict[str, Any] | None = None


def _stdout_log(record: dict[str, Any]) -> None:
    print(json.dumps(record), flush=True)


def reading_quality(
    audio_s: float, page_words: int, heard_words: int, misread: int, inserted: int
) -> dict[str, Any]:
    """The drift monitor's signals for one clip, from counts alone.

    `runaway` is ``evaluate.is_runaway`` with the page standing in for the human reference: in
    production nobody transcribes the clip, so "far more inserted words than the page has" is the
    signal that Whisper looped. It is computed on counts, so it holds no word.
    """
    return {
        "audio_s": round(audio_s, 2),
        "page_words": page_words,
        "heard_words": heard_words,
        "heard_to_page_ratio": round(heard_words / page_words, 4) if page_words else None,
        "misread_count": misread,
        "misread_rate": round(misread / page_words, 4) if page_words else None,
        "runaway": is_runaway(WordErrors(insertions=inserted, reference_words=page_words)),
    }


class Worker:
    """The routes, without the HTTP server, so tests drive them directly.

    `load` builds the recogniser (``model.build`` in production, a ``FakeSpeechRecognizer`` in tests);
    ``Worker.load`` calls it and warms it up, and ``start`` does that in the background so ``/health``
    answers while it does. Clips are scored one at a time behind a lock: there is one model.
    `decode` turns the clip's bytes into mono 16 kHz samples; tests inject one so they need no
    ``soundfile``.
    """

    def __init__(
        self,
        load: Callable[[], SpeechRecognizer],
        config_sha256: str,
        name: str,
        *,
        decode: Callable[[bytes], np.ndarray] = decode_clip,
        log: Callable[[dict[str, Any]], None] = _stdout_log,
        clock: Callable[[], float] = time.perf_counter,
    ) -> None:
        self.config_sha256 = config_sha256
        self.name = name
        self._load = load
        self._decode = decode
        self._log = log
        self._clock = clock
        self._model = threading.Lock()
        self.recognizer: SpeechRecognizer | None = None
        self.state = "loading"

    def load(self) -> None:
        started = self._clock()
        try:
            recognizer = self._load()
            recognizer.transcribe(np.zeros(WARMUP_SAMPLES, dtype=np.float32), SAMPLE_RATE)
        # A snapshot missing from the mount (OSError), no usable device (RuntimeError), an image built
        # without the speech extra (ImportError), or transformers refusing the files (ValueError):
        # this instance can never serve.
        except (OSError, RuntimeError, ImportError, ValueError) as error:
            self._failed(error)
            return
        # Anything else is a bug, so it is re-raised, but only after marking the worker failed: on the
        # background thread an exception left alone would end it silently and leave /health at 200.
        except Exception as error:
            self._failed(error)
            raise
        self.recognizer = recognizer
        self.state = "ready"
        self._log(
            {
                "severity": "INFO",
                "message": "weights loaded",
                "load_ms": round((self._clock() - started) * 1000),
                "model_config": self.config_sha256[:12],
            }
        )

    def _failed(self, error: Exception) -> None:
        self.state = "failed"
        record = {"severity": "ERROR", "message": "weights failed to load", "error": type(error).__name__}
        # Only the package checks' own messages, which name a package file at most. Any other error's
        # message comes from a library and is left out, as every other log line leaves it out.
        if isinstance(error, (ManifestError, ConfigMismatch)):
            record["reason"] = str(error)
        self._log(record)

    def start(self) -> threading.Thread:
        thread = threading.Thread(target=self.load, name="load-weights", daemon=True)
        thread.start()
        return thread

    @property
    def device(self) -> str | None:
        # The fake has no device; the real recognisers report theirs once loaded.
        return getattr(self.recognizer, "device", None)

    def handle(self, method: str, path: str, body: bytes = b"", *, length: int | None = None) -> Response:
        """One request. ``length`` is the declared Content-Length when the body was not read."""
        started = self._clock()
        route = urlparse(path).path
        response = self._route(method, route, body, len(body) if length is None else length)
        record: dict[str, Any] = {
            "severity": "ERROR" if response.status >= 500 else "INFO",
            "message": "request",
            "route": route,
            "status": response.status,
            "latency_ms": round((self._clock() - started) * 1000),
            "model_config": self.config_sha256[:12],
        }
        if response.error_type:
            record["error"] = response.error_type
        if response.quality:
            record.update(response.quality)
        # Probes are polled every few seconds and answer 503 for the whole of a normal startup; logging
        # each would bury the scored requests. A failed load is logged once, by load().
        if route == ROUTE_SCORE or response.status == 500:
            self._log(record)
        return response

    def _route(self, method: str, path: str, body: bytes, length: int) -> Response:
        routes = {"/health": "GET", "/ready": "GET", ROUTE_SCORE: "POST"}
        if path not in routes:
            return Response(404, {"error": "not found"})
        if method != routes[path]:
            return Response(405, {"error": f"use {routes[path]}"})
        if path == "/health":
            if self.state == "failed":
                return Response(503, {"status": "failed"})
            return Response(200, {"status": "ok"})
        if path == "/ready":
            if self.state != "ready":
                return Response(503, {"status": self.state})
            return Response(
                200,
                {
                    "status": "ready",
                    "model_config_sha256": self.config_sha256,
                    "name": self.name,
                    # So a revision that came up on the wrong device is visible from one probe.
                    "device": self.device,
                },
            )
        return self._score(body, length)

    def _score(self, body: bytes, length: int) -> Response:
        recognizer = self.recognizer
        if self.state != "ready" or recognizer is None:
            return Response(503, {"error": f"the model is {self.state}"})
        if length > MAX_BODY_BYTES:
            return Response(413, {"error": f"the body is larger than {MAX_BODY_BYTES} bytes"})
        try:
            request = ScoreRequest.from_json(json.loads(body or b"null"))
        except RequestError as error:
            return Response(error.status, {"error": str(error)})
        # Not only JSONDecodeError: bytes that are not UTF-8 raise UnicodeDecodeError, a number past
        # Python's 4300-digit limit raises ValueError, and deep nesting raises RecursionError. Each is
        # the caller's malformed body, and left uncaught it would drop the connection with no answer.
        except (ValueError, RecursionError):
            return Response(400, {"error": "the body is not JSON"})

        try:
            samples = np.asarray(self._decode(request.audio), dtype=np.float32)
        except AudioError as error:
            return Response(422, {"error": str(error)})
        except MemoryError as error:
            # Left to the server, it would drop the connection and write no request line for the 5xx
            # alert. The header checks in decode_clip should make it unreachable; this is the backstop.
            return Response(500, {"error": "the reading could not be scored"}, type(error).__name__)
        if samples.ndim != 1:
            return Response(422, {"error": "the audio must be mono"})
        if not len(samples):
            return Response(422, {"error": "the audio is empty"})
        audio_s = len(samples) / SAMPLE_RATE
        if audio_s > MAX_AUDIO_S:
            return Response(422, {"error": f"the audio is longer than {MAX_AUDIO_S:g} seconds"})

        try:
            with self._model:
                # The recogniser decides whether to use the page as a prompt (``prompt_with_page``).
                heard = recognizer.transcribe(samples, SAMPLE_RATE, prompt=request.page_text)
            result = align(request.page_index, request.page_text, heard)
        except SCORING_ERRORS as error:
            # The caller gets an answer and the 5xx alert sees a request line. Generic outward, the
            # exception type inward: its message could hold the page text.
            return Response(500, {"error": "the reading could not be scored"}, type(error).__name__)

        page_words = sum(1 for w in result.words if w.expected is not None)
        inserted = sum(1 for w in result.words if w.status == "inserted")
        misread = result.misread_words
        quality = reading_quality(audio_s, page_words, len(normalize(heard.text)), len(misread), inserted)
        # The heard words are deliberately left out: only the verdict on each page word goes back.
        # `samples`, `heard` and `result` go out of scope with this call; nothing keeps them.
        return Response(
            200,
            {
                "page_index": result.page_index,
                "misread_words": list(misread),
                "words": [{"expected": w.expected, "status": w.status} for w in result.words],
                "model_config_sha256": self.config_sha256,
            },
            quality=quality,
        )


def make_server(
    worker: Worker, host: str, port: int, *, socket_timeout: float = SOCKET_TIMEOUT_S
) -> ThreadingHTTPServer:
    class Handler(BaseHTTPRequestHandler):
        # A read that waits longer than this gives up and closes the connection, so a caller that
        # declares a body and never sends it cannot hold a handler thread forever. Scoring is not
        # socket I/O, so a slow clip is unaffected.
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

    class Server(ThreadingHTTPServer):
        def handle_error(self, request: Any, client_address: Any) -> None:
            # The default prints the traceback to stderr, and an exception's message can hold the page
            # text. An error outside SCORING_ERRORS is a bug: logged by type only, like every other.
            worker._log(
                {"severity": "ERROR", "message": "unhandled error", "error": type(sys.exc_info()[1]).__name__}
            )

    return Server((host, port), Handler)


def build_worker(
    config_path: Path,
    model_dir: Path | None = None,
    *,
    manifest: Path | None = None,
    expect_config_sha256: str | None = None,
) -> Worker:
    """The production worker: the recogniser ``recognizer.json`` names, built lazily by ``model.build``.

    The package checks run in the background load, before the model loads, so ``/health`` answers
    while every weights file is hashed, and a failed check leaves the worker failed (``/ready`` 503)
    instead of serving other weights under this configuration's hash: `expect_config_sha256` refuses a
    different ``recognizer.json``, and `manifest` (``manifest.verify``) a package whose weights or
    configuration are not the ones it lists.
    """
    from primer.speech import manifest as package
    from primer.speech.model import RecognizerConfig, build

    data = config_path.read_bytes()
    config = RecognizerConfig.from_dict(json.loads(data))
    sha = config_sha256(data)
    weights = str(model_dir) if model_dir else None

    def load() -> SpeechRecognizer:
        if expect_config_sha256 is not None and sha != expect_config_sha256.lower():
            raise ConfigMismatch("recognizer.json does not have the expected SHA-256")
        if manifest is not None:
            package.verify(manifest.parent, sha)
        return build(config, weights)

    return Worker(load, sha, config.name)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--config", type=Path, required=True, help="recognizer.json, as train.py writes it for a candidate"
    )
    parser.add_argument(
        "--model-dir",
        type=Path,
        default=os.environ.get("SPEECH_MODEL_DIR") or None,
        help="local snapshot of the checkpoint, read instead of the Hub; env SPEECH_MODEL_DIR",
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        help="the package's manifest.json; every weights file is checked against it before loading",
    )
    parser.add_argument(
        "--expect-config-sha256",
        help="the SHA-256 the release selected; a different recognizer.json fails the load",
    )
    parser.add_argument("--host", default="0.0.0.0")
    # Cloud Run sets PORT.
    parser.add_argument("--port", type=int, default=int(os.environ.get("PORT", "8080")))
    args = parser.parse_args(argv)
    if not args.config.is_file():
        parser.error("--config must be a recognizer.json file")
    if args.model_dir is not None and not args.model_dir.is_dir():
        parser.error("--model-dir must be a directory holding the checkpoint snapshot")
    if args.manifest is not None:
        if not args.manifest.is_file():
            parser.error("--manifest must be the package's manifest.json")
        # The manifest checks <package>/weights; weights read from anywhere else would go unchecked.
        if args.model_dir is None or args.model_dir.resolve() != (args.manifest.parent / "weights").resolve():
            parser.error("--manifest needs --model-dir to be the weights/ folder beside it")
    try:
        worker = build_worker(
            args.config,
            args.model_dir,
            manifest=args.manifest,
            expect_config_sha256=args.expect_config_sha256,
        )
    except (ValueError, TypeError) as error:
        parser.error(f"--config is not a recogniser configuration ({type(error).__name__})")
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
