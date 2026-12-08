"""`yip-api` to `yip-illustrate`: the gateway's illustrator wiring and its one-page check route.

**Mocked coverage, not deployed verification.** Everything below runs the gateway's real code -- the
settings factory, `RemoteIllustrator`, `PageClient`, `build_book` and the FastAPI route -- and replaces
only the two things that would leave the machine: minting a Google identity token and the HTTPS call.
So these tests prove what the gateway sends, to which audience, and what it does with each answer. They
cannot prove that Cloud Run accepts `yip-api@`'s token, that the worker is reachable, or that a page is
actually stored; only a bounded call to the deployed gateway does that (runbook: illustration-deployment).
"""

from __future__ import annotations

import io
import json
import re
import urllib.error

import pytest
from fastapi.testclient import TestClient

from primer.illustration.client import RemoteIllustrator
from primer.serving import app as app_module
from primer.serving.illustration import (
    DEFAULT_TIMEOUT_S,
    book_consistency,
    illustration_check_from,
    remote_illustrator_from,
)

SHA = "24a20f3ffe0e7e26881952b3e4bb2fe0d2f761058997eb1cb78cb749859cedc5"
SERVICE = "https://yip-illustrate-test.a.run.app"
TAGGED = "https://check---yip-illustrate-test.a.run.app"
DRAWING = "gs://synthetic-models/illustration-staging/inputs/house.png"
PAGE = "gs://synthetic-models/illustration-staging/pages/0f1e2d3c.png"
TOKEN = "synthetic-identity-token"
ENV = {
    "ILLUSTRATION_WORKER_URL": TAGGED,
    "ILLUSTRATION_WORKER_AUDIENCE": SERVICE,
    "ILLUSTRATION_CONFIG_SHA256": SHA,
    "ILLUSTRATION_TIMEOUT_S": "120",
    "ILLUSTRATION_CHECK_DRAWING_REF": DRAWING,
}


def worker_answer(page_index=0, image_ref=PAGE, config_sha256=SHA, conditioned=True):
    """The worker's `/v1/pages:illustrate` body (`illustration/worker.py`), as `PageClient` reads it."""
    return {
        "model": {"config_sha256": config_sha256},
        "illustration": {
            "page_index": page_index,
            "image_ref": image_ref,
            "alt_text": "a house",
            "subject": "house",
            "conditioned_on_sketch": conditioned,
        },
    }


class Worker:
    """Stands in for the network: records each request and answers, or raises, as told."""

    def __init__(self, answer=None, error=None, token_error=None):
        self.answer = worker_answer() if answer is None else answer
        self.error = error
        self.token_error = token_error
        self.requests = []
        self.audiences = []

    def token(self, audience):
        self.audiences.append(audience)
        if self.token_error is not None:
            raise self.token_error
        return TOKEN

    def transport(self, request, *, timeout):
        self.requests.append((request, timeout))
        if self.error is not None:
            raise self.error
        return io.BytesIO(json.dumps(self.answer).encode())


def scored(record):
    def consistency(illustrations, characters):
        record.append((list(illustrations), characters))
        return 0.0

    return consistency


def gateway(worker, env=ENV, logs=None, consistency_calls=None):
    calls = [] if consistency_calls is None else consistency_calls

    def check():
        illustrator = remote_illustrator_from(
            env, consistency=lambda: scored(calls), token=worker.token, transport=worker.transport
        )
        return illustration_check_from(env, illustrator)

    made = app_module.create_app(
        recognizer=lambda: None,
        illustration_check=check,
        log=(logs.append if logs is not None else lambda record: None),
    )
    return TestClient(made)


# ------------------------------------------------------------------------ request and audience


def test_the_check_sends_one_page_request_to_the_worker_with_the_canonical_audience():
    worker = Worker()
    response = gateway(worker).post("/v1/illustrations:check")
    assert response.status_code == 200
    [(request, timeout)] = worker.requests
    assert request.full_url == TAGGED + "/v1/pages:illustrate"
    assert request.get_method() == "POST"
    # Cloud Run refuses a token minted for the tag URL; it must be the service's own.
    assert worker.audiences == [SERVICE]
    assert request.get_header("Authorization") == "Bearer " + TOKEN
    assert request.get_header("Content-type") == "application/json"
    assert timeout == 120
    body = json.loads(request.data)
    assert body == {
        "page_index": 0,
        "page_text": body["page_text"],
        "style": "crayon",
        "drawing_ref": DRAWING,
        "subject": "house",
    }


def test_no_sketch_bytes_or_embedding_cross_to_the_worker():
    worker = Worker()
    gateway(worker).post("/v1/illustrations:check")
    sent = worker.requests[0][0].data.decode()
    assert "synthetic-illustration-check" not in sent
    assert "embedding" not in sent and "keypoints" not in sent


def test_the_audience_defaults_to_the_request_url_for_an_untagged_service():
    worker = Worker()
    env = {**ENV, "ILLUSTRATION_WORKER_URL": SERVICE, "ILLUSTRATION_WORKER_AUDIENCE": ""}
    gateway(worker, env).post("/v1/illustrations:check")
    assert worker.audiences == [SERVICE]
    assert worker.requests[0][0].full_url == SERVICE + "/v1/pages:illustrate"


# --------------------------------------------------------------------------- returned reference


def test_the_stored_page_reference_comes_back_in_a_complete_one_page_book():
    response = gateway(Worker()).post("/v1/illustrations:check")
    payload = response.json()
    assert payload["model_config_sha256"] == SHA
    assert payload["complete"] is True
    [page] = payload["illustrations"]
    assert (page["page_index"], page["image_ref"], page["conditioned_on_sketch"]) == (0, PAGE, True)


def test_the_check_writes_no_book_record_and_never_calls_the_real_book_scorer(capsys):
    """A synthetic, unjudged book must not reach the drift monitor or add a second log line (F4)."""
    calls = []
    gateway(Worker(), consistency_calls=calls).post("/v1/illustrations:check")
    assert calls == []
    assert "book consistency" not in capsys.readouterr().out


def test_the_book_illustrator_keeps_the_real_book_scorer():
    """What a future book consumer gets from the factory scores through KAN-105's callback."""
    calls = []
    illustrator = remote_illustrator_from(
        {"ILLUSTRATION_WORKER_URL": SERVICE, "ILLUSTRATION_CONFIG_SHA256": SHA},
        consistency=lambda: scored(calls),
    )
    assert isinstance(illustrator, RemoteIllustrator)
    illustrator.consistency([], ())
    assert calls == [([], ())]


@pytest.mark.parametrize(
    "answer",
    [
        worker_answer(config_sha256="0" * 64),  # another model answered
        worker_answer(image_ref="https://storage.example/page.png"),  # not a stored gs:// page
        worker_answer(image_ref="gs://bucket-only"),
        worker_answer(conditioned=False),  # the sketch never reached the model
        worker_answer(page_index=3),  # the wrong page
        {"model": {"config_sha256": SHA}},  # no page at all
        {"model": None, "illustration": None},  # parts that are not objects
        {"model": {"config_sha256": SHA}, "illustration": None},
        ["not", "an", "object"],
        {**worker_answer(), "illustration": {**worker_answer()["illustration"], "added_by_newer_worker": 1}},
    ],
)
def test_a_page_the_client_cannot_trust_is_502_and_never_returned(answer):
    response = gateway(Worker(answer=answer)).post("/v1/illustrations:check")
    assert response.status_code == 502
    assert response.json()["error"] == "illustrator_error"
    assert "gs://" not in response.text


# ------------------------------------------------------------------------- timeouts and refusals


@pytest.mark.parametrize(
    "error, logged",
    [
        (TimeoutError("read timed out"), "TimeoutError"),
        (urllib.error.URLError(TimeoutError("connect timed out")), "URLError"),
    ],
)
def test_a_timeout_is_504_and_is_not_retried(error, logged):
    worker = Worker(error=error)
    logs = []
    response = gateway(worker, logs=logs).post("/v1/illustrations:check")
    assert (response.status_code, response.json()["error"]) == (504, "illustrator_timeout")
    # One call only: a timed-out generation may already have stored its image and billed its GPU time.
    assert len(worker.requests) == 1
    assert logs[-1]["error"] == logged


@pytest.mark.parametrize(
    "code, status, error",
    [
        (401, 502, "illustrator_denied"),  # the token's audience or identity is wrong
        (403, 502, "illustrator_denied"),  # yip-api@ lacks run.invoker
        (429, 503, "illustrator_unavailable"),  # the one instance is busy
        (503, 503, "illustrator_unavailable"),  # still loading
        (500, 502, "illustrator_error"),
    ],
)
def test_worker_refusals_map_to_fixed_answers(code, status, error):
    refusal = urllib.error.HTTPError(TAGGED, code, "SECRET reason text", hdrs=None, fp=None)
    logs = []
    response = gateway(Worker(error=refusal), logs=logs).post("/v1/illustrations:check")
    assert (response.status_code, response.json()["error"]) == (status, error)
    assert "SECRET" not in response.text and "SECRET" not in json.dumps(logs)
    assert logs[-1]["error"] == f"HTTPError {code}"


def test_a_broken_http_response_is_503():
    import http.client

    response = gateway(Worker(error=http.client.IncompleteRead(b"partial"))).post("/v1/illustrations:check")
    assert (response.status_code, response.json()["error"]) == (503, "illustrator_unavailable")


def test_a_token_that_cannot_be_minted_is_a_500_logged_by_type_only():
    """Not the worker's answer, so the middleware answers it: generic 500, the type, never the text (F7)."""
    logs = []
    worker = Worker(token_error=RuntimeError("SECRET credential detail"))
    response = gateway(worker, logs=logs).post("/v1/illustrations:check")
    assert (response.status_code, response.json()["error"]) == (500, "server_error")
    assert logs[-1]["error"] == "RuntimeError"
    assert worker.requests == []
    assert "SECRET" not in response.text and "SECRET" not in json.dumps(logs)


def test_an_unreachable_worker_is_503_with_the_reason_type_logged():
    logs = []
    error = urllib.error.URLError(ConnectionRefusedError("refused"))
    response = gateway(Worker(error=error), logs=logs).post("/v1/illustrations:check")
    assert (response.status_code, response.json()["error"]) == (503, "illustrator_unavailable")
    assert logs[-1]["error"] == "URLError(ConnectionRefusedError)"


def test_the_log_line_holds_no_token_drawing_or_page_reference():
    logs = []
    gateway(Worker(), logs=logs).post("/v1/illustrations:check")
    line = json.dumps(logs)
    [record] = logs
    assert record.keys() == {"message", "method", "route", "status", "latency_ms"}
    assert (record["route"], record["status"]) == ("/v1/illustrations:check", 200)
    for secret in (TOKEN, DRAWING, PAGE, SHA):
        assert secret not in line


# ----------------------------------------------------------------------------------- settings


def test_without_settings_the_check_is_off_and_calls_nothing(monkeypatch):
    for name in ENV:
        monkeypatch.delenv(name, raising=False)
    c = TestClient(app_module.create_app(recognizer=lambda: None))
    response = c.post("/v1/illustrations:check")
    assert (response.status_code, response.json()["error"]) == (503, "illustrator_unavailable")
    assert remote_illustrator_from({}) is None
    assert illustration_check_from({}, None) is None


@pytest.mark.parametrize(
    "override, match",
    [
        ({"ILLUSTRATION_CONFIG_SHA256": ""}, "64-hex"),
        ({"ILLUSTRATION_CONFIG_SHA256": "not-a-sha"}, "64-hex"),
        ({"ILLUSTRATION_TIMEOUT_S": "soon"}, "whole number"),
        ({"ILLUSTRATION_TIMEOUT_S": "300"}, "1 to 299"),  # Cloud Run would cut it off first
        ({"ILLUSTRATION_TIMEOUT_S": "0"}, "1 to 299"),
        ({"ILLUSTRATION_WORKER_AUDIENCE": ""}, "required when ILLUSTRATION_WORKER_URL is a tag"),
        ({"ILLUSTRATION_WORKER_URL": "http://yip-illustrate-test.a.run.app"}, "HTTPS origin"),
        ({"ILLUSTRATION_WORKER_AUDIENCE": "https://svc.example/path"}, "HTTPS origin"),
        ({"ILLUSTRATION_CHECK_DRAWING_REF": "file:///tmp/house.png"}, "gs://bucket/object"),
        ({"ILLUSTRATION_CHECK_DRAWING_REF": "gs://bucket-only"}, "gs://bucket/object"),
        ({"ILLUSTRATION_WORKER_URL": ""}, "ILLUSTRATION_WORKER_URL is not"),
    ],
)
def test_a_malformed_setting_fails_at_startup_not_per_request(monkeypatch, override, match):
    monkeypatch.delenv("PRIMER_CONSISTENCY_SCORER", raising=False)
    for name, value in {**ENV, **override}.items():
        monkeypatch.setenv(name, value)
    with pytest.raises(ValueError, match=match):
        app_module.create_app(recognizer=lambda: None)


def test_the_default_timeout_stays_under_the_gateways_request_timeout():
    illustrator = remote_illustrator_from(
        {"ILLUSTRATION_WORKER_URL": SERVICE, "ILLUSTRATION_CONFIG_SHA256": SHA},
        consistency=lambda: scored([]),
    )
    assert isinstance(illustrator, RemoteIllustrator)
    assert illustrator.client.timeout == DEFAULT_TIMEOUT_S < 300


def test_the_default_book_scorer_leaves_an_unapproved_book_unjudged_without_loading_weights(monkeypatch):
    """The check's character has no approved reference, so KAN-105's scorer must not load an embedder."""
    from primer.illustration.consistency import embedders
    from primer.illustration.interface import Illustration

    def no_weights():
        raise AssertionError("an embedder was loaded for a book with nothing to judge against")

    monkeypatch.setattr(embedders, "default_scorer", no_weights)
    monkeypatch.delenv("PRIMER_CONSISTENCY_SCORER", raising=False)
    from primer.drawing.interface import FakeDrawingRecognizer

    characters = FakeDrawingRecognizer(label="house").analyse(b"synthetic").characters
    page = Illustration(page_index=0, image_ref=PAGE, alt_text="a house", conditioned_on_sketch=True)
    assert book_consistency()([page], characters) == 0.0


def test_a_configured_scorer_without_the_consistency_extra_is_refused_at_startup():
    """`yip-api`'s image installs `serving` only; a judged book would fail on its first approved page."""
    env = {"PRIMER_CONSISTENCY_SCORER": "/models/scorer.json"}
    with pytest.raises(RuntimeError, match="torch, transformers is not installed"):
        book_consistency(env, find_spec=lambda name: None)
    assert callable(book_consistency(env, find_spec=lambda name: object()))
    # No scorer configured: unjudged books only, which need neither module.
    assert callable(book_consistency({}, find_spec=lambda name: None))


def test_the_serving_extra_names_the_token_libraries_the_client_imports():
    """`identity_token` imports google.auth and its requests transport; neither may arrive by accident."""
    import tomllib
    from pathlib import Path

    project = tomllib.loads(
        (Path(__file__).resolve().parents[2] / "pyproject.toml").read_text(encoding="utf-8")
    )
    names = {
        re.split(r"[<>=\[ ]", spec, maxsplit=1)[0]
        for spec in project["project"]["optional-dependencies"]["serving"]
    }
    assert {"fastapi", "uvicorn", "google-auth", "requests"} <= names


def test_the_service_template_offers_every_setting_the_gateway_reads():
    """`infra/serving/service.yaml` ships each `ILLUSTRATION_*` name the code reads, and ships it empty."""
    from pathlib import Path

    import yaml

    template = yaml.safe_load(
        (Path(__file__).resolve().parents[2] / "infra/serving/service.yaml").read_text()
    )
    env = {e["name"]: e["value"] for e in template["spec"]["template"]["spec"]["containers"][0]["env"]}
    read = {name for name in ENV} - {"ILLUSTRATION_TIMEOUT_S"}  # the timeout has a default
    assert read <= env.keys()
    assert all(env[name] == "" for name in read)
