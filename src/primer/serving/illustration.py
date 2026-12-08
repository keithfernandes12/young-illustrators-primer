"""`yip-api`'s side of the illustration worker: building `RemoteIllustrator` and the one-page check.

`illustration/client.py` holds the calling convention (an identity token per call for the service's
canonical audience, redirects refused, a `gs://` page reference back instead of bytes). This module
is the gateway's half: which settings choose the worker, and a bounded way to prove that `yip-api`'s
own identity reaches it through `build_book` (mvp-cloud-deploy S7b-4).

**Why a check and not the book route.** `RemoteIllustrator` refuses anything but a durable `gs://`
drawing, and the gateway has no upload bucket yet (mvp-cloud-deploy S9b, KAN-136). Until it does, the
only drawing a page can be conditioned on is a synthetic sketch the deployer names in
``ILLUSTRATION_CHECK_DRAWING_REF``. The caller never chooses the drawing, the worker or the page count.

**Every call can start paid GPU time.** The check is one page, never retried: a timed-out generation
may already have stored its image. `deploy-cloud-run`'s smoke test calls `/v1/books:dryRun`, never this.

Settings (all deployment configuration, none from a request):

- ``ILLUSTRATION_WORKER_URL`` -- the origin requests go to: the service URL, or a tagged revision's.
- ``ILLUSTRATION_WORKER_AUDIENCE`` -- the service's canonical URL. Cloud Run refuses a token minted for
  a tag URL, so it is required when the request URL is a tag (``tag---service...``); otherwise it
  defaults to the request URL.
- ``ILLUSTRATION_CONFIG_SHA256`` -- the model config the worker must answer with; any other is refused.
- ``ILLUSTRATION_TIMEOUT_S`` -- per page, 1 to 299; default 240, under this service's 300 s request
  timeout. It covers a warm worker: a scale-from-zero start (the worker's startup probe allows 240 s)
  can outlast it, so warm the worker before the check (runbook).
- ``ILLUSTRATION_CHECK_DRAWING_REF`` -- the synthetic ``gs://`` sketch the check conditions on.
- ``ILLUSTRATION_CHECK_CALLERS`` -- who may call the check: comma-separated emails or numeric account
  ids (a token's ``sub``). Required once the check is configured.
- ``ILLUSTRATION_CHECK_AUDIENCE`` -- the ``aud`` the caller's token must carry: this service's own
  canonical URL for a service-account caller, or, for a person, the OAuth client id their own
  identity token from gcloud carries. Required once the check is configured.
- ``ILLUSTRATION_CHECK_MAX_CALLS`` -- worker calls this instance may make, default 1, at most 3.

**What protects the check, and how far each layer reaches.**

1. Off unless every setting above is present; `infra/serving/service.yaml` ships them empty, so any
   deployment must preserve the identity secret; never apply the incomplete service template.
2. Named callers. The deployed gateway bypasses Cloud Run invoker IAM. Application token verification is
   therefore the operator boundary. Project IAM also grants invocation to
   wider than the operators: every project Owner and Editor, the default compute service account
   among them. The route therefore verifies the ``Authorization: Bearer`` token itself (signature,
   issuer, expiry, audience; `drawing.worker.google_token_verifier`) and admits only the listed
   callers. Cloud Run passes that header through with its signature (it strips only
   ``X-Serverless-Authorization``), so the check also holds if `yip-api` is later made public.
3. One call at a time, **per instance**: a second request while a page is in flight gets 429.
4. A call budget, **per instance**: after ``ILLUSTRATION_CHECK_MAX_CALLS`` worker calls (a timed-out
   call counts: its page may still be generated), every request gets 429.

Layers 3 and 4 are in memory. They do not add up to a global limit: each `yip-api` instance has its
own lock and budget, and an instance that starts after scale-down starts with a fresh budget.
There is no hard global spend bound. Operator discipline requires a revision with
``--max-instances 1``: make the
call, then remove the settings. The worker's own limits (concurrency 1, max 1 instance) bound
concurrent GPU work, not the number of pages: Cloud Run queues extra requests and each one generates.
"""

from __future__ import annotations

import http.client
import importlib.util
import os
import re
import threading
import urllib.error
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any
from urllib.parse import unquote, urlparse

from primer._http import authenticated_transport, https_origin, identity_token
from primer.drawing.interface import Character, FakeDrawingRecognizer
from primer.drawing.worker import Verifier, google_token_verifier
from primer.illustration.client import PageClient, RemoteIllustrator
from primer.illustration.interface import Illustration
from primer.readability.interface import FakeReadabilityScorer
from primer.safety.interface import FakeSafetyClassifier
from primer.serving.book import Book, build_book
from primer.speech.interface import FakeSpeechSynthesizer
from primer.story.interface import FakeStoryWriter, StoryRequest

#: Under `infra/serving/service.yaml`'s 300 s request timeout, so a slow page is answered as a timeout
#: by this service rather than cut off by Cloud Run with no answer at all.
DEFAULT_TIMEOUT_S = 240
#: `infra/serving/service.yaml`'s `timeoutSeconds`. A page timeout at or above it would let Cloud Run
#: cut the request off, with no answer from this service and no request-log line.
GATEWAY_TIMEOUT_S = 300
_SHA256 = re.compile(r"[0-9a-f]{64}")

Consistency = Callable[[list[Illustration], tuple[Character, ...]], float]


#: What scoring a judged book imports: the `consistency` extra. `yip-api`'s image installs only `serving`.
SCORING_MODULES = ("torch", "transformers")


def book_consistency(
    environ: Mapping[str, str] = os.environ,
    find_spec: Callable[[str], object | None] = importlib.util.find_spec,
) -> Consistency:
    """KAN-105's book score, from a scoring-only `IllustratorModel`: it renders nothing here.

    It owns the approved-reference rule and the one monitoring record. A book with no parent-approved
    reference is not judged (0.0) and loads no embedder, which is every book until the approval step
    exists, and needs only PIL and YAML. A judged book imports torch and transformers, whichever
    scorer it uses: ``$PRIMER_CONSISTENCY_SCORER``'s or, when that is unset, the CLIP B/32 baseline.

    The guard below covers only the explicit case: a deployer who sets ``$PRIMER_CONSISTENCY_SCORER``
    without the `consistency` extra is refused at startup. With it unset, an image without torch still
    fails on its first *approved* book. Nothing produces one yet (`Character.approve` has no caller);
    whoever adds that step must add the extra, or this guard's condition, too.
    """
    from primer.illustration.consistency.embedders import SCORER_ENV
    from primer.illustration.model import IllustratorModel

    if environ.get(SCORER_ENV, "").strip():
        missing = [name for name in SCORING_MODULES if find_spec(name) is None]
        if missing:
            raise RuntimeError(
                f"{SCORER_ENV} is set but {', '.join(missing)} is not installed; "
                "install the `consistency` extra to judge books"
            )
    return IllustratorModel("/tmp/yip-api-unused-illustration-output").consistency


def remote_illustrator_from(
    environ: Mapping[str, str],
    *,
    consistency: Callable[[], Consistency] = book_consistency,
    token: Callable[[str], str] = identity_token,
    transport: Callable[..., Any] = authenticated_transport,
) -> RemoteIllustrator | None:
    """`RemoteIllustrator` for ``ILLUSTRATION_WORKER_URL``, or None when it is unset.

    A malformed setting raises here, at startup, so the revision fails its probe instead of every
    request failing. `token` and `transport` are for tests; the defaults are the client's own.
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
        # A Cloud Run tag URL. A token minted for it is refused (401) on every call.
        raise ValueError("ILLUSTRATION_WORKER_AUDIENCE is required when ILLUSTRATION_WORKER_URL is a tag URL")
    client = PageClient(
        url,
        config_sha256,
        token=token,
        transport=transport,
        timeout=timeout,
        audience=audience,
    )
    return RemoteIllustrator(client, consistency=consistency())


#: A hard ceiling on ``ILLUSTRATION_CHECK_MAX_CALLS``: the check is a smoke test, not a load test.
MAX_CALLS_CEILING = 3


class CheckRefused(Exception):
    """The check will not call the worker now: busy (one in flight) or spent (budget used)."""

    def __init__(self, reason: str) -> None:
        super().__init__(reason)
        self.reason = reason


class CallGate:
    """One worker call at a time and at most ``max_calls`` per process. In memory: see the module notes."""

    def __init__(self, max_calls: int) -> None:
        self.max_calls = max_calls
        self.calls = 0
        self._busy = threading.Lock()
        self._count = threading.Lock()

    def enter(self) -> None:
        """Claim the single slot and one unit of budget, or raise `CheckRefused` without waiting."""
        if not self._busy.acquire(blocking=False):
            raise CheckRefused("busy")
        with self._count:
            if self.calls >= self.max_calls:
                self._busy.release()
                raise CheckRefused("spent")
            # Counted before the call, so a call that times out still uses budget: its page may
            # still be generated and billed after the gateway has given up.
            self.calls += 1

    def leave(self) -> None:
        self._busy.release()


@dataclass(frozen=True)
class IllustrationCheck:
    """A configured worker, the synthetic sketch, who may call it, and how often."""

    illustrator: RemoteIllustrator
    drawing_ref: str
    verify: Verifier
    gate: CallGate


STAGING_INPUT_PREFIX = "gs://yip-models/illustration-staging/input/"

_OAUTH_CLIENT_ID = re.compile(r"[0-9a-z-]+\.apps\.googleusercontent\.com")


def _check_audience_ok(audience: str) -> bool:
    """An https origin (a service account's token, minted for this service), or an OAuth client id.

    A person's own identity token cannot be minted for an arbitrary audience: gcloud gives a user
    a token whose ``aud`` is gcloud's OAuth client id, which Cloud Run accepts. So the check also
    takes a client id; the caller list still names the person.
    """
    if _OAUTH_CLIENT_ID.fullmatch(audience):
        return True
    try:
        https_origin(audience, "ILLUSTRATION_CHECK_AUDIENCE")
    except ValueError:
        return False
    return True


def check_callers(raw: str) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """``ILLUSTRATION_CHECK_CALLERS`` split into (emails, numeric account ids)."""
    entries = [entry.strip().casefold() for entry in raw.split(",") if entry.strip()]
    ids = tuple(entry for entry in entries if entry.isdigit())
    emails = tuple(entry for entry in entries if not entry.isdigit())
    if any("@" not in email for email in emails):
        raise ValueError("ILLUSTRATION_CHECK_CALLERS entries must be emails or numeric account ids")
    return emails, ids


def illustration_check_from(
    environ: Mapping[str, str],
    illustrator: RemoteIllustrator | None,
    *,
    verifier: Callable[[str, tuple[str, ...], tuple[str, ...]], Verifier] = google_token_verifier,
) -> IllustrationCheck | None:
    """The check, when both a worker and ``ILLUSTRATION_CHECK_DRAWING_REF`` are set; otherwise None."""
    ref = environ.get("ILLUSTRATION_CHECK_DRAWING_REF", "").strip()
    if not ref:
        return None
    parsed = urlparse(ref)
    if (
        not ref.startswith(STAGING_INPUT_PREFIX)
        or not ref[len(STAGING_INPUT_PREFIX) :]
        or any(part in {".", ".."} for part in unquote(parsed.path).split("/"))
        or "\\" in unquote(parsed.path)
        or parsed.scheme != "gs"
        or not parsed.netloc
        or not parsed.path.strip("/")
        or parsed.query
        or parsed.fragment
    ):
        raise ValueError(
            "ILLUSTRATION_CHECK_DRAWING_REF must be under gs://yip-models/illustration-staging/input/"
        )
    if illustrator is None:
        raise ValueError("ILLUSTRATION_CHECK_DRAWING_REF is set but ILLUSTRATION_WORKER_URL is not")
    emails, ids = check_callers(environ.get("ILLUSTRATION_CHECK_CALLERS", ""))
    if not emails and not ids:
        raise ValueError("ILLUSTRATION_CHECK_CALLERS must name who may call the check")
    audience = environ.get("ILLUSTRATION_CHECK_AUDIENCE", "").strip().rstrip("/")
    if not _check_audience_ok(audience):
        raise ValueError(
            "ILLUSTRATION_CHECK_AUDIENCE must be this service's https:// origin or an OAuth client id"
        )
    raw_max = environ.get("ILLUSTRATION_CHECK_MAX_CALLS", "").strip() or "1"
    if not raw_max.isdigit() or not 1 <= int(raw_max) <= MAX_CALLS_CEILING:
        raise ValueError(f"ILLUSTRATION_CHECK_MAX_CALLS must be 1 to {MAX_CALLS_CEILING}")
    # Same worker and client, but a book score of its own: the check's book is synthetic and has no
    # approved reference, so KAN-105's callback would only write an unjudged "book consistency"
    # record. That would be a second log line per request (serving/AGENTS.md allows one) and a
    # synthetic row in the drift monitor's unjudged share.
    return IllustrationCheck(
        illustrator=RemoteIllustrator(illustrator.client, consistency=not_scored),
        drawing_ref=ref,
        verify=verifier(audience, emails, ids),
        gate=CallGate(int(raw_max)),
    )


def not_scored(illustrations: list[Illustration], characters: tuple[Character, ...]) -> float:
    """The check's book score: 0.0, unjudged, and no monitoring record. Real books never use this."""
    return 0.0


def check_book(check: IllustrationCheck) -> Book:
    """One page through `build_book` with the real illustrator and every other stage a Fake.

    The Fake recogniser's character has no approved reference, so consistency is not judged and no
    embedder loads: the check proves the gateway-to-worker call, not the book's quality.
    """
    return build_book(
        request=StoryRequest(prompt="A synthetic illustration check.", age=5),
        drawing=b"synthetic-illustration-check",
        drawing_ref=check.drawing_ref,
        recognizer=FakeDrawingRecognizer(label="house"),
        writer=FakeStoryWriter(pages=1),
        scorer=FakeReadabilityScorer(),
        classifier=FakeSafetyClassifier(),
        illustrator=check.illustrator,
        synthesizer=FakeSpeechSynthesizer(),
    )


@dataclass(frozen=True)
class Failure:
    """How a failed page call is answered outward (fixed text) and logged inward (a type, a code)."""

    status: int
    error: str
    message: str
    logged: str


def failure_for(error: Exception) -> Failure | None:
    """The answer for an error from the worker call, or None if it is not one this route expects.

    - 401/403: `yip-api`'s identity or audience is wrong. Retrying will not fix it: 502.
    - 429/503: the one-instance worker is busy or still loading: 503, try later.
    - a timeout: 504, and never retried here, because the page may already be stored.
    - unreachable (DNS, TLS, refused) or a broken response (`http.client.HTTPException`): 503.
    - `ValueError`: the worker answered with another model, no page, an unconditioned page, unknown
      fields or a bad reference, all of which `PageClient` refuses, or a body that is not JSON: 502.

    Anything else (a `TypeError` in this service, a credentials error minting the token) is not the
    worker's answer, so it is left to the request-log middleware: 500, logged by type only.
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
        suffix = f"({type(reason).__name__})" if isinstance(reason, BaseException) else ""
        return Failure(
            503, "illustrator_unavailable", "The illustrator is not answering.", type(error).__name__ + suffix
        )
    if isinstance(error, ValueError):
        return Failure(
            502, "illustrator_error", "The illustrator could not draw that page.", type(error).__name__
        )
    return None
