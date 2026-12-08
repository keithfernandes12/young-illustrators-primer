"""Call `yip-story` from the gateway: the `StoryWriter` contract over HTTP.

`src/primer/story/serve.py` runs the writer on Cloud Run and answers `POST /story`. This is the
other end — a `StoryWriter` the gateway can hand to `build_book` in place of the Fake, so the
composition does not know whether the words came from a model or from a stand-in.

**The transport is `primer._http`'s**, not a third copy: an identity token for the service's
canonical audience, redirects refused, and a bare HTTPS origin. The reasons are written there.

**What this adapter deliberately does not do.**

* **It does not retry.** The worker already retries internally (its `attempts` are in the
  response), and a second request would start a second generation while the first is still
  running. A caller that wants another story asks for one.
* **It does not interpret a refusal.** `yip-story` answers 422 `refused_input` when its own
  avoid-list guard refuses the request's free text, and that is a real product state, not a
  transport failure: `StoryRefused` carries the **category** and never the text, in the same way
  the worker's own log does.
* **It keeps no `request_id`, label or model name.** They are in the worker's log, which is where
  a run is traced from. Carrying them into `Story` would put serving metadata in the object the
  reader renders.

**Nothing here logs.** The gateway's middleware records the route, status and latency; a request
body on this path carries a child's prompt, which is why `serving/AGENTS.md` forbids it.
"""

from __future__ import annotations

import http.client
import json
from collections.abc import Callable
from typing import Any
from urllib.error import HTTPError
from urllib.request import Request

from primer._http import authenticated_transport, https_origin, identity_token
from primer.story.interface import Story, StoryRequest

#: The route `story/serve.py` serves. One place, so a rename there is one change here.
ROUTE = "/story"

#: `StoryIn.prompt` in `story/serve.py`. Over this the worker answers 422, which the gateway
#: would report as the story being refused rather than as a prompt this service built too long.
PROMPT_MAX = 500

#: Long enough for a cold Cloud Run instance to load the model and generate.
#:
#: **Was 75**, chosen to stay under the browser's own 90-second limit (`app/js/api.js`). That
#: constraint has gone: `POST /v1/books` answers 202 and builds in a background thread, so no
#: browser is waiting on this call and Cloud Run's request timeout (300 s on `yip-api`, 600 s on
#: `yip-story`) never applies to the generation either. What is left is the generation itself,
#: which the service's author measures at about 70 seconds on CPU -- so a 75-second budget failed
#: close to half of them.
#:
#: **Was 180**, and that lost a finished story on 2026-12-08: `yip-story` scales to zero, a cold
#: start took 61 s before the model could begin, and the generation then took about 120 s, so the
#: story came back 180.4 s after the call -- 0.3 s after this client had given up and the book was
#: marked failed (Cloud Logging, `yip-api` and `yip-story`, 17:10:07-17:13:07 UTC). 420 covers a
#: cold start of up to ~90 s plus about five minutes of generation, and stays under `yip-story`'s
#: own 600 s request timeout so that this client, not Cloud Run, is the one that says when to stop.
TIMEOUT_S = 420


def _prompt_for(request: StoryRequest) -> str:
    """The prompt the worker generates from, carrying what the child drew.

    **`yip-story` has no field for the subject.** Its `StoryIn` (`story/serve.py`) takes `age`,
    `target_words`, `prompt`, `character_name`, `setting` and `reading_level`, and Pydantic drops
    anything else in silence. So a `StoryRequest.subject` set by the gateway reached this method
    and went no further: a child drew an apple and got a story about a mouse, with nothing in any
    log to say why.

    `prompt` is the one free-text field the model writes from, so the subject goes there. The
    worker's own input guard checks that text before generating, and the gateway has already
    checked the subject by the time it arrives.

    Bounded at the worker's own limit, because a 422 for a long prompt would read as a refusal.
    """
    about = f"a story about {request.subject}".strip() if request.subject else ""
    asked = request.prompt.strip()
    if about and asked:
        return f"{about}. {asked}"[:PROMPT_MAX]
    return (about or asked)[:PROMPT_MAX]


class StoryUnavailable(RuntimeError):
    """The worker could not be reached, or answered in a way that is not a story.

    One type for every transport failure, carrying no response text: a worker's body can echo the
    prompt, and the prompt is a child's words.

    `reason` is the *class name* of the underlying failure, when there is one, and nothing else: it
    is what lets a broken service-account setup (`DefaultCredentialsError`) be told apart in the
    gateway's log from a worker that is asleep, while a credential message, which can hold
    secrets, never travels.
    """

    def __init__(self, message: str, reason: str | None = None) -> None:
        super().__init__(message)
        self.reason = reason


class StoryGenerationFailed(RuntimeError):
    """The worker generated, and no attempt passed its checks (`generation_failed`, KAN-121).

    The gateway answers 502 `story_failed` for this, the same as the in-process writer's
    `StoryGenerationError`. It is not "the service is down", so a caller should not retry blindly.
    """


class StoryUnsupported(RuntimeError):
    """The worker's own validation rejected a request the gateway accepted (FastAPI's 422 `detail`).

    The gateway's age and word ranges are the product's; the worker's (age 3-5, at most 10 target
    words) describe the one preset built today. The request is not invalid, the writer we have
    cannot serve it, and a retry fails identically. The gateway says so as `story_unsupported`.
    """


class StoryRefused(RuntimeError):
    """The worker's own guard refused the request before generating.

    A product state rather than a fault — the caller shows a refusal screen. The category is the
    worker's own (`avoid_list`, and whatever it grows); the free text that triggered it is never
    carried here.
    """

    def __init__(self, category: str) -> None:
        super().__init__(f"the story service refused the request: {category}")
        self.category = category


class RemoteStoryWriter:
    """A `StoryWriter` that calls `yip-story`. Token and transport are injectable for tests."""

    def __init__(
        self,
        url: str,
        *,
        token: Callable[[str], str] = identity_token,
        transport: Callable[..., Any] = authenticated_transport,
        timeout_s: int = TIMEOUT_S,
        audience: str | None = None,
    ) -> None:
        self.url = https_origin(url, "story worker URL")
        # A tag changes the request URL, not Cloud Run's canonical token audience.
        self.audience = self.url if audience is None else https_origin(audience, "token audience")
        self._token = token
        self._transport = transport
        self._timeout_s = timeout_s

    def write(self, request: StoryRequest) -> Story:
        """The `StoryWriter` contract: a request in, a `Story` out, or one of two exceptions."""
        body = json.dumps(
            {
                "age": request.age,
                "target_words": list(request.target_words),
                "prompt": _prompt_for(request),
                "character_name": request.character_name,
                "setting": request.setting,
            }
        ).encode("utf-8")
        try:
            # Inside a `try`: a credentials or refresh failure is "the service is not answering",
            # not a raw RuntimeError the gateway turns into a 500.
            authorization = f"Bearer {self._token(self.audience)}"
        except Exception as error:  # noqa: BLE001 - google-auth raises several unrelated types
            raise StoryUnavailable(
                "the story service could not be authenticated", reason=type(error).__name__
            ) from None
        call = Request(
            f"{self.url}{ROUTE}",
            data=body,
            method="POST",
            headers={"content-type": "application/json", "authorization": authorization},
        )
        try:
            with self._transport(call, timeout=self._timeout_s) as answer:
                payload = json.loads(answer.read().decode("utf-8"))
        except HTTPError as error:
            raise _from_status(error) from None
        except (OSError, http.client.HTTPException, ValueError):
            # Raised outside the `except` block would chain the original, whose text can quote the
            # request. `from None` keeps the cause out of a traceback that may be logged.
            raise StoryUnavailable("the story service could not be reached") from None

        story = payload.get("story") if isinstance(payload, dict) else None
        if not isinstance(story, dict) or not isinstance(story.get("pages"), list):
            raise StoryUnavailable("the story service answered without a story")
        return Story(
            pages=tuple(str(page) for page in story["pages"]),
            title=str(story.get("title", "")),
        )


def _from_status(error: HTTPError) -> RuntimeError:
    """A refusal or a fault, decided by the status and the one field we trust in the body."""
    if error.code == 422:
        try:
            payload = json.loads(error.read().decode("utf-8"))
        except (ValueError, UnicodeDecodeError, OSError):
            # A malformed body is a fault, not a refusal. `json.JSONDecodeError` is a ValueError;
            # a half-sent body raises OSError when read.
            return StoryUnavailable("the story service answered 422 without a reason")
        if not isinstance(payload, dict):
            return StoryUnavailable("the story service answered 422 without a reason")
        if payload.get("status") == "refused_input":
            # The category only. `serve.py` is careful never to log the word; so is this.
            return StoryRefused(str(payload.get("category") or "unknown"))
        if payload.get("status") == "generation_failed":
            return StoryGenerationFailed("the story service could not generate a story")
        if "detail" in payload:
            # FastAPI's own validation answer. Its `detail` quotes the offending input, so it is
            # never carried.
            return StoryUnsupported("the story service rejected the request's shape")
        return StoryUnavailable("the story service could not generate a story")
    return StoryUnavailable(f"the story service answered {error.code}")


def story_writer_from(environ: dict[str, str] | Any) -> RemoteStoryWriter | None:
    """The writer named by `STORY_WORKER_URL`, or None when it is unset.

    Built once, at startup, so a malformed URL fails the revision's startup probe rather than
    every request (the lesson of #139's F1). None means "use the Fake", which is the default and
    is what keeps `tests/` and CI free of a worker.
    """
    url = (environ.get("STORY_WORKER_URL") or "").strip()
    if not url:
        return None
    audience = (environ.get("STORY_WORKER_AUDIENCE") or "").strip() or None
    return RemoteStoryWriter(url, audience=audience)
