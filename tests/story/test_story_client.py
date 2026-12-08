"""The gateway's end of `yip-story`: what it sends, what it refuses to carry back, and when.

Nothing here reaches a network. The transport is injected, so every test reads the request that
*would* have been sent — which is the only way to check an `Authorization` header without a
service to send it to.
"""

from __future__ import annotations

import json
from io import BytesIO
from typing import Any, Self
from urllib.error import HTTPError

import pytest

from primer.story.client import (
    ROUTE,
    RemoteStoryWriter,
    StoryGenerationFailed,
    StoryRefused,
    StoryUnavailable,
    StoryUnsupported,
    story_writer_from,
)
from primer.story.interface import StoryRequest

URL = "https://yip-story-abc123-uc.a.run.app"
REQUEST = StoryRequest(prompt="a dragon who is shy", age=4, target_words=("the", "and"))


class _Answer:
    """What `urlopen` returns: a context manager with `read()`."""

    def __init__(self, payload: dict[str, Any]) -> None:
        self._body = json.dumps(payload).encode("utf-8")

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_: object) -> None:
        return None

    def read(self) -> bytes:
        return self._body


def _writer(payload: dict[str, Any] | Exception, sent: list[Any] | None = None) -> RemoteStoryWriter:
    def transport(request: Any, *, timeout: int) -> Any:
        if sent is not None:
            sent.append((request, timeout))
        if isinstance(payload, Exception):
            raise payload
        return _Answer(payload)

    return RemoteStoryWriter(URL, token=lambda audience: f"token-for-{audience}", transport=transport)


OK = {"status": "ok", "story": {"title": "Pip", "pages": ["one", "two"]}, "request_id": "r1"}


def _sent_body(request: StoryRequest) -> dict[str, Any]:
    sent: list[Any] = []
    _writer(OK, sent).write(request)
    return json.loads(sent[0][0].data.decode("utf-8"))


def test_what_the_child_drew_reaches_the_worker() -> None:
    """The product's whole premise, and it was silently dropped.

    `yip-story`'s `StoryIn` has no `subject` field and Pydantic ignores extras, so setting
    `StoryRequest.subject` changed nothing on the wire: a child drew an apple and read a story
    about a mouse. `prompt` is the only free-text field the model writes from.
    """
    assert "apple" in _sent_body(StoryRequest(prompt="", age=5, subject="apple"))["prompt"]


def test_the_parents_words_survive_the_subject() -> None:
    """A rewrite puts the parent's request in `prompt`; it must not be thrown away."""
    body = _sent_body(StoryRequest(prompt="make it kinder", age=5, subject="apple"))
    assert "apple" in body["prompt"] and "make it kinder" in body["prompt"]


def test_a_prompt_with_no_drawing_is_unchanged() -> None:
    assert _sent_body(StoryRequest(prompt="a rainy day", age=5))["prompt"] == "a rainy day"


def test_the_prompt_stays_inside_the_workers_limit() -> None:
    """Over 500 the worker answers 422, which the gateway reports as a refusal."""
    body = _sent_body(StoryRequest(prompt="x" * 900, age=5, subject="apple"))
    assert len(body["prompt"]) == 500


def test_the_timeout_leaves_room_for_the_measured_generation() -> None:
    """The service's author measures ~70 s on CPU, so the old 75 s budget was a coin flip.

    Pinned because the number looks arbitrary and is not: nothing else in the request path
    would fail if someone lowered it, until a demo lost half its stories.
    """
    sent: list[Any] = []
    _writer(OK, sent).write(StoryRequest(prompt="a cat", age=5))
    assert sent[0][1] >= 150


def test_the_timeout_covers_a_cold_start_and_stays_under_the_workers_own() -> None:
    """2026-12-08: a 61 s cold start plus ~120 s of generation answered at 180.4 s.

    The old 180 s budget gave up 0.3 s before the story arrived, and the book was marked failed
    with its story already written. The ceiling is `yip-story`'s 600 s request timeout: past it,
    Cloud Run cuts the call off and this client never gets to say what happened.
    """
    sent: list[Any] = []
    _writer(OK, sent).write(StoryRequest(prompt="a cat", age=5))
    assert 181 + 120 <= sent[0][1] < 600


# --- what it sends -----------------------------------------------------------------------


def test_the_request_carries_an_identity_token_for_the_canonical_audience() -> None:
    sent: list[Any] = []
    _writer(OK, sent).write(REQUEST)
    request, _ = sent[0]
    assert request.full_url == f"{URL}{ROUTE}"
    assert request.get_header("Authorization") == f"Bearer token-for-{URL}"


def test_a_tagged_url_still_asks_for_the_services_own_audience() -> None:
    """Cloud Run mints for the service origin; a token for a tag is refused by the service."""
    tagged = "https://green---yip-story-abc.a.run.app"
    sent: list[Any] = []

    def transport(request: Any, *, timeout: int) -> Any:
        sent.append(request)
        return _Answer(OK)

    writer = RemoteStoryWriter(
        tagged, audience=URL, token=lambda audience: f"token-for-{audience}", transport=transport
    )
    writer.write(REQUEST)
    # The request goes to the tag; the token is minted for the canonical origin. Using the
    # request URL as the audience (the mutation this test exists to catch) would fail here.
    assert sent[0].full_url == f"{tagged}{ROUTE}"
    assert sent[0].get_header("Authorization") == f"Bearer token-for-{URL}"


def test_a_token_failure_is_unavailable_and_not_a_raw_error() -> None:
    """google-auth raises its own types (and ImportError when absent); the gateway must answer 503."""

    def broken(audience: str) -> str:
        raise RuntimeError(f"no credentials for {audience}")

    writer = RemoteStoryWriter(URL, token=broken, transport=lambda request, *, timeout: _Answer(OK))
    with pytest.raises(StoryUnavailable) as raised:
        writer.write(REQUEST)
    assert raised.value.__suppress_context__ is True
    # The class name is kept for the log; the message, which can hold credentials, is not.
    assert raised.value.reason == "RuntimeError"
    assert "no credentials" not in str(raised.value)


def test_the_body_is_the_request_and_nothing_else() -> None:
    sent: list[Any] = []
    _writer(OK, sent).write(REQUEST)
    body = json.loads(sent[0][0].data.decode("utf-8"))
    assert body == {
        "age": 4,
        "target_words": ["the", "and"],
        "prompt": "a dragon who is shy",
        "character_name": None,
        "setting": None,
    }


@pytest.mark.parametrize(
    "url", ["http://yip-story.a.run.app", f"{URL}/story", f"{URL}?x=1", "https://u:p@yip.a.run.app"]
)
def test_the_worker_url_must_be_a_bare_https_origin(url: str) -> None:
    with pytest.raises(ValueError, match="story worker URL"):
        RemoteStoryWriter(url)


# --- what it brings back -----------------------------------------------------------------


def test_a_story_comes_back_as_the_contract_says() -> None:
    story = _writer(OK).write(REQUEST)
    assert story.pages == ("one", "two")
    assert story.title == "Pip"


def test_an_answer_without_a_story_is_a_fault_and_not_an_empty_book() -> None:
    with pytest.raises(StoryUnavailable):
        _writer({"status": "ok"}).write(REQUEST)


# --- refusals and faults, and what they are allowed to carry -----------------------------


def _http_error(code: int, payload: dict[str, Any] | None) -> HTTPError:
    body = json.dumps(payload).encode("utf-8") if payload is not None else b"not json"
    return HTTPError(f"{URL}{ROUTE}", code, "", {}, BytesIO(body))


def test_a_refused_request_is_its_own_type_and_carries_only_the_category() -> None:
    """The worker refuses on its avoid-list. That is a product state, not a transport failure."""
    with pytest.raises(StoryRefused) as raised:
        _writer(_http_error(422, {"status": "refused_input", "category": "avoid_list"})).write(REQUEST)
    assert raised.value.category == "avoid_list"
    assert "dragon" not in str(raised.value), "the free text that triggered it must not travel"


def test_a_generation_failure_is_its_own_type_and_not_a_refusal() -> None:
    """422 `generation_failed` means the model could not produce one, not that we said no.

    The gateway already answers 502 `story_failed` for that outcome (KAN-121); it must not become
    a retryable "service unavailable".
    """
    with pytest.raises(StoryGenerationFailed) as raised:
        _writer(_http_error(422, {"status": "generation_failed"})).write(REQUEST)
    assert not isinstance(raised.value, StoryRefused | StoryUnavailable)


def test_the_workers_own_validation_is_the_callers_request_and_not_a_fault() -> None:
    """FastAPI's 422 (`detail`) is a request the worker can never accept, e.g. age 6."""
    detail = {"detail": [{"loc": ["body", "age"], "msg": "less than or equal to 5", "input": 6}]}
    with pytest.raises(StoryUnsupported) as raised:
        _writer(_http_error(422, detail)).write(REQUEST)
    assert "6" not in str(raised.value), "`detail` quotes the input; it must not travel"


def test_a_422_with_an_unreadable_body_is_a_fault() -> None:
    with pytest.raises(StoryUnavailable):
        _writer(_http_error(422, None)).write(REQUEST)


@pytest.mark.parametrize("payload", [[1], "text", 7, None])
def test_a_422_whose_body_is_not_an_object_is_a_fault_and_not_an_attribute_error(payload: Any) -> None:
    with pytest.raises(StoryUnavailable):
        _writer(_http_error(422, payload)).write(REQUEST)


@pytest.mark.parametrize("code", [401, 403, 500, 503])
def test_every_other_status_is_unavailable(code: int) -> None:
    with pytest.raises(StoryUnavailable):
        _writer(_http_error(code, None)).write(REQUEST)


def test_a_transport_failure_does_not_chain_the_original() -> None:
    """A chained exception's text can quote the request, and a traceback can be logged.

    The assertion is `__suppress_context__`, which is what `raise ... from None` sets and what
    decides whether Python renders "During handling of the above exception" with the original's
    message underneath. Two earlier versions of this test were weaker:

    * `__cause__ is None` — raising inside an `except` block sets `__context__`, not `__cause__`,
      so a mutation that dropped `from None` passed.
    * formatting the traceback and searching it for the original's text — the rendered traceback
      includes the *test's own source line*, which contains that text as a literal, so it failed
      on correct code.
    """
    with pytest.raises(StoryUnavailable) as raised:
        _writer(OSError("connection refused to 10.0.0.1")).write(REQUEST)

    assert raised.value.__suppress_context__ is True
    assert raised.value.__cause__ is None
    assert "10.0.0.1" not in str(raised.value)


# --- how the gateway builds one ----------------------------------------------------------


def test_no_url_means_no_writer_which_is_how_the_fake_stays_the_default() -> None:
    assert story_writer_from({}) is None
    assert story_writer_from({"STORY_WORKER_URL": "   "}) is None


def test_the_url_builds_a_writer() -> None:
    writer = story_writer_from({"STORY_WORKER_URL": URL})
    assert writer is not None
    assert writer.url == URL
    assert writer.audience == URL


def test_an_audience_can_be_set_apart_from_the_url() -> None:
    writer = story_writer_from(
        {"STORY_WORKER_URL": "https://green---yip-story.a.run.app", "STORY_WORKER_AUDIENCE": URL}
    )
    assert writer is not None
    assert writer.audience == URL


def test_a_malformed_url_raises_at_build_time_not_at_the_first_request() -> None:
    """#139's F1: a bad variable must fail the startup probe, not every request after it."""
    with pytest.raises(ValueError, match="story worker URL"):
        story_writer_from({"STORY_WORKER_URL": "not-a-url"})
