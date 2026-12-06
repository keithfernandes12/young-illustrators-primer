"""Smoke-test a deployed read-aloud worker: both probes and one scored clip of a synthetic tone.

    python -m primer.speech.release --url https://<tagged canary origin> --expect-sha <sha256>
    python -m primer.speech.release --url http://127.0.0.1:8080 --expect-sha <sha256> --allow-http

Prints ``SMOKE_RESULT: PASS`` and exits 0 only if ``/healthz`` and ``/readyz`` answer 200, a clip
scores with a well-formed response, and both ``/readyz`` and the score carry ``--expect-sha`` (the
SHA-256 of the ``recognizer.json`` that was selected). A probe alone cannot prove that inference
works, and a matching hash on only one of them would not prove the scored clip came from that model.

The clip is a generated tone, never speech, and the page is a fixed synthetic sentence, so a smoke
run sends no child's voice and no story. The identity token comes from
``gcloud auth print-identity-token``, run only from the command line (tests inject a token); it is
sent only to the given origin, over HTTPS, and never across a redirect. ``--allow-http`` is for a
worker on this machine, so it is accepted only for a loopback host.

It creates no cloud resource. Deploying, promoting and rolling back are the ``deploy-cloud-run``
skill's, which a person runs.
"""

from __future__ import annotations

import argparse
import base64
import io
import json
import subprocess
import sys
import wave
from collections.abc import Callable
from typing import Any
from urllib.error import HTTPError
from urllib.parse import urlparse
from urllib.request import HTTPRedirectHandler, Request, build_opener

import numpy as np

from primer.speech.interface import SAMPLE_RATE

ROUTE_SCORE = "/v1/readings:score"
#: A synthetic page: no child, no story.
SMOKE_PAGE = "The red ball is on the mat."
SMOKE_PAGE_INDEX = 0
STATUSES = frozenset({"correct", "misread", "skipped", "inserted"})
LOOPBACK = frozenset({"127.0.0.1", "localhost", "::1"})


class SmokeFailure(Exception):
    """The worker answered, but not as a healthy worker of the expected model would."""


class _NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def tone_wav(seconds: float = 1.0, hz: float = 440.0) -> bytes:
    """A mono 16 kHz 16-bit WAV of a sine tone, built in memory with the standard library."""
    t = np.arange(int(seconds * SAMPLE_RATE)) / SAMPLE_RATE
    pcm = (0.3 * np.sin(2 * np.pi * hz * t) * 32767).astype("<i2")
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as out:
        out.setnchannels(1)
        out.setsampwidth(2)
        out.setframerate(SAMPLE_RATE)
        out.writeframes(pcm.tobytes())
    return buffer.getvalue()


def check_origin(url: str, *, allow_http: bool = False) -> str:
    """`url` without a trailing slash, if it is a bare origin the token may be sent to."""
    target = urlparse(url)
    schemes = ("https", "http") if allow_http else ("https",)
    if (
        target.scheme not in schemes
        or not target.hostname
        or target.path not in ("", "/")
        or target.query
        or target.fragment
        or target.username
        or target.password
    ):
        raise ValueError("the worker URL must be an HTTPS origin")
    if target.scheme == "http" and target.hostname not in LOOPBACK:
        raise ValueError("--allow-http is for a worker on this machine: the host must be loopback")
    return url.rstrip("/")


def verify_score(ready: dict[str, Any], score: dict[str, Any], expected: str) -> dict[str, Any]:
    """The checks on the two answers that matter; raises ``SmokeFailure`` naming the first that fails."""
    if ready.get("model_config_sha256") != expected:
        raise SmokeFailure("readiness reports a different model_config_sha256")
    if score.get("model_config_sha256") != expected:
        raise SmokeFailure("the score reports a different model_config_sha256")
    if score.get("page_index") != SMOKE_PAGE_INDEX:
        raise SmokeFailure("the score is for a different page")
    words = score.get("words")
    misread = score.get("misread_words")
    if not isinstance(words, list) or not isinstance(misread, list):
        raise SmokeFailure("the score has no words or misread_words list")
    for word in words:
        if not isinstance(word, dict) or set(word) != {"expected", "status"}:
            # A `heard` key here would mean a transcript leaves the worker.
            raise SmokeFailure("a word is not exactly {expected, status}")
        if word["status"] not in STATUSES or not (
            word["expected"] is None or isinstance(word["expected"], str)
        ):
            raise SmokeFailure("a word has an unknown status or a non-string expected")
    if not all(isinstance(w, str) for w in misread):
        raise SmokeFailure("misread_words holds a non-string")
    page_words = [w for w in words if w["expected"] is not None]
    if len(page_words) != len(SMOKE_PAGE.split()):
        raise SmokeFailure("the score does not cover every word of the page")
    return {
        "result": "PASS",
        "model_config": expected[:12],
        "name": ready.get("name"),
        "device": ready.get("device"),
        "page_words": len(page_words),
    }


def smoke(
    url: str,
    token: str,
    expected: str,
    *,
    allow_http: bool = False,
    timeout: int = 300,
    opener: Callable[..., Any] | None = None,
) -> dict[str, Any]:
    """Both probes and one scored tone against `url`; the result, or ``SmokeFailure``."""
    base = check_origin(url, allow_http=allow_http)
    if not token.strip():
        raise ValueError("an identity token is required")
    if isinstance(timeout, bool) or not isinstance(timeout, int) or not 1 <= timeout <= 900:
        raise ValueError("timeout must be an integer from 1 to 900 seconds")
    send = opener or build_opener(_NoRedirect()).open
    headers = {"Authorization": f"Bearer {token.strip()}", "Content-Type": "application/json"}

    def call(path: str, body: dict[str, Any] | None = None) -> dict[str, Any]:
        request = Request(
            base + path, headers=headers, data=json.dumps(body).encode() if body is not None else None
        )
        try:
            with send(request, timeout=timeout) as response:
                status, payload = response.status, response.read()
        except HTTPError as error:  # every non-2xx, a refused redirect included
            raise SmokeFailure(f"{path} answered {error.code}") from None
        if status != 200:
            raise SmokeFailure(f"{path} answered {status}")
        try:
            parsed = json.loads(payload)
        except ValueError:
            raise SmokeFailure(f"{path} did not answer JSON") from None
        if not isinstance(parsed, dict):
            raise SmokeFailure(f"{path} did not answer a JSON object")
        return parsed

    call("/healthz")
    ready = call("/readyz")
    score = call(
        ROUTE_SCORE,
        {
            "page_index": SMOKE_PAGE_INDEX,
            "page_text": SMOKE_PAGE,
            "audio_wav_base64": base64.b64encode(tone_wav()).decode("ascii"),
        },
    )
    return verify_score(ready, score, expected)


def gcloud_identity_token(audience: str, run: Callable[..., Any] = subprocess.run) -> str:
    """An identity token from the caller's gcloud login, for `audience`. Never runs gcloud in tests.

    ``--audiences`` works only for a service account (CI, KAN-197). A person signed in to gcloud is
    refused it, and Cloud Run accepts their plain identity token instead -- the shared
    ``smoke_test.sh`` relies on that -- so the plain form is the fallback.
    """
    for extra in ([f"--audiences={audience}"], []):
        completed = run(
            ["gcloud", "auth", "print-identity-token", *extra], check=False, capture_output=True, text=True
        )
        if completed.returncode == 0 and completed.stdout.strip():
            return str(completed.stdout.strip())
    raise ValueError("gcloud could not mint an identity token: sign in to gcloud first")


def main(argv: list[str] | None = None, *, token: Callable[[str], str] = gcloud_identity_token) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--url", required=True, help="the worker's origin, e.g. a tagged canary URL")
    parser.add_argument("--expect-sha", required=True, help="SHA-256 of the selected recognizer.json")
    parser.add_argument("--allow-http", action="store_true", help="plain HTTP to a loopback worker only")
    parser.add_argument("--timeout", type=int, default=300, help="seconds per request, 1 to 900")
    args = parser.parse_args(argv)
    try:
        base = check_origin(args.url, allow_http=args.allow_http)
        result = smoke(base, token(base), args.expect_sha, allow_http=args.allow_http, timeout=args.timeout)
    except (SmokeFailure, ValueError, OSError, subprocess.CalledProcessError) as error:
        # OSError covers a refused or timed-out connection. The reason is the worker's or ours, never
        # the request: nothing here holds a child's content to leak.
        print(json.dumps({"result": "FAIL", "reason": str(error) or type(error).__name__}))
        print("SMOKE_RESULT: FAIL")
        return 1
    print(json.dumps(result))
    print("SMOKE_RESULT: PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
