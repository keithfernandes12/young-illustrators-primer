"""S6m: the drawing worker, its client and the wire between them. Hermetic: a fake recogniser, a fake
token verifier, a local folder for the bucket; no torch, no GPU, no network."""

from __future__ import annotations

import io
import json
import threading
import urllib.error
import urllib.request
from contextlib import contextmanager

import pytest

from primer.drawing import client as client_module
from primer.drawing import register
from primer.drawing import worker as worker_module
from primer.drawing.client import RemoteRecognizer, https_origin
from primer.drawing.interface import FakeDrawingRecognizer
from primer.drawing.wire import from_wire, to_wire
from primer.drawing.worker import ROUTE_ANALYSE, ModelInfo, Unauthorized, Worker

GOOD = "Bearer good"
INFO = ModelInfo("f2660d22b006c292", False, "ab" * 32, "r")
SECRET_LABEL = "dragon"


def verify(header: str) -> None:
    if header != GOOD:
        raise Unauthorized("bad token")


def ready_worker(recognizer=None, logs=None):
    worker = Worker(
        lambda: (recognizer or FakeDrawingRecognizer(label=SECRET_LABEL, also=("tree",)), INFO),
        verify,
        log=(logs.append if logs is not None else lambda record: None),
    )
    worker.load()
    return worker


def post(worker, body=b"png-bytes", auth=GOOD):
    return worker.handle("POST", ROUTE_ANALYSE, body, headers={"authorization": auth})


# ------------------------------------------------------------------------------------ routes


def test_an_authorised_drawing_returns_the_analysis_and_the_model():
    response = post(ready_worker())
    assert response.status == 200
    analysis = from_wire(response.body["analysis"])
    assert analysis.main.label == SECRET_LABEL and len(analysis.characters) == 2
    assert response.body["model"]["model"] == INFO.model


@pytest.mark.parametrize("auth", ["", "Bearer nope", "Basic good"])
def test_anyone_without_the_gateways_token_is_refused(auth):
    worker = ready_worker()
    assert post(worker, auth=auth).status == 401
    assert worker.handle("GET", "/readyz", headers={"authorization": auth}).status == 401


def test_healthz_needs_no_token_and_says_only_ok():
    response = ready_worker().handle("GET", "/healthz")
    assert (response.status, response.body) == (200, {"status": "ok"})


def test_readyz_names_the_model_once_loaded_and_503_before():
    loading = Worker(lambda: (FakeDrawingRecognizer(), INFO), verify)
    assert loading.handle("GET", "/readyz", headers={"authorization": GOOD}).status == 503
    loading.load()
    response = loading.handle("GET", "/readyz", headers={"authorization": GOOD})
    assert response.status == 200 and response.body["model"]["weights_sha256"] == INFO.weights_sha256


def test_a_failed_load_fails_healthz_so_the_instance_is_replaced():
    logs = []

    def broken():
        raise OSError("no weights")

    worker = Worker(broken, verify, log=logs.append)
    worker.load()
    assert logs[0] == {"severity": "ERROR", "message": "weights failed to load", "error": "OSError"}
    assert worker.handle("GET", "/healthz").status == 503


@pytest.mark.parametrize(
    ("body", "length", "status"),
    [(b"", None, 400), (b"x", worker_module.MAX_BODY_BYTES + 1, 413)],
)
def test_an_empty_or_oversized_body_is_refused(body, length, status):
    response = ready_worker().handle(
        "POST", ROUTE_ANALYSE, body, headers={"authorization": GOOD}, length=length
    )
    assert response.status == status


@pytest.mark.parametrize(
    ("error", "status"), [(ValueError("the dragon is unreadable"), 422), (RuntimeError("cuda"), 500)]
)
def test_a_failed_analysis_says_nothing_about_the_drawing(error, status):
    class Broken:
        def analyse(self, image):
            raise error

    response = post(ready_worker(Broken()))
    assert response.status == status
    assert response.body == {"error": "the drawing could not be analysed"}


def test_unknown_routes_and_methods():
    worker = ready_worker()
    assert worker.handle("GET", "/nope").status == 404
    assert worker.handle("GET", ROUTE_ANALYSE, headers={"authorization": GOOD}).status == 405


# ----------------------------------------------------------------------------------- privacy


def test_the_request_log_holds_no_drawing_label_description_or_reference():
    logs = []
    worker = ready_worker(logs=logs)
    post(worker, body=b"the-childs-drawing")
    request_line = json.dumps(logs[-1])
    assert logs[-1]["route"] == ROUTE_ANALYSE and logs[-1]["characters"] == 2
    for secret in (SECRET_LABEL, "tree", "the-childs-drawing", "mem://", "description"):
        assert secret not in request_line


def test_a_refused_callers_reason_is_logged_but_not_returned():
    logs = []
    worker = ready_worker(logs=logs)
    response = post(worker, auth="Bearer nope")
    assert response.body == {"error": "unauthorized"}
    assert logs[-1]["error"].startswith("Unauthorized")


# -------------------------------------------------------------------------------------- wire


def test_the_wire_round_trips_every_field():
    analysis = FakeDrawingRecognizer(label="person", also=("cat",), approved=True).analyse(b"x")
    assert from_wire(json.loads(json.dumps(to_wire(analysis)))) == analysis


def test_a_body_type_the_client_does_not_know_is_refused():
    body = to_wire(FakeDrawingRecognizer().analyse(b"x"))
    body["characters"][0]["body_type"] = "spaceship"
    with pytest.raises(ValueError):
        from_wire(body)


# ------------------------------------------------------------------------------------ client


class FakeResponse(io.BytesIO):
    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()


def fake_transport(answer, seen):
    def transport(request, *, timeout):
        seen.update(
            url=request.full_url, headers=dict(request.header_items()), data=request.data, timeout=timeout
        )
        return FakeResponse(json.dumps(answer).encode())

    return transport


def answer_for(model="f2660d22b006c292"):
    return {"analysis": to_wire(FakeDrawingRecognizer(label="cat").analyse(b"x")), "model": {"model": model}}


def test_the_client_posts_the_bytes_with_a_token_for_the_audience():
    seen = {}
    tokens = []
    remote = RemoteRecognizer(
        "https://draw.example.com/",
        token=lambda audience: tokens.append(audience) or "tok",
        transport=fake_transport(answer_for(), seen),
    )
    analysis = remote.analyse(b"png-bytes")
    assert analysis.main.label == "cat" and remote.last_model == {"model": "f2660d22b006c292"}
    assert seen["url"] == "https://draw.example.com" + ROUTE_ANALYSE
    assert seen["data"] == b"png-bytes" and seen["headers"]["Authorization"] == "Bearer tok"
    assert seen["headers"]["Content-type"] == "application/octet-stream"
    assert tokens == ["https://draw.example.com"]


def test_the_client_refuses_another_model_when_pinned():
    remote = RemoteRecognizer(
        "https://draw.example.com",
        token=lambda audience: "tok",
        transport=fake_transport(answer_for("other"), {}),
        expected_model="f2660d22b006c292",
    )
    with pytest.raises(ValueError, match="different model"):
        remote.analyse(b"png")


@pytest.mark.parametrize(
    "url",
    ["http://draw.example.com", "https://draw.example.com/v1", "https://u:p@draw.example.com", "ftp://x"],
)
def test_the_worker_url_must_be_a_bare_https_origin(url):
    with pytest.raises(ValueError, match="HTTPS origin"):
        https_origin(url, "worker URL")


def test_the_client_reuses_the_no_redirect_transport():
    from primer.illustration import client as illustration_client

    assert client_module.authenticated_transport is illustration_client.authenticated_transport


# ------------------------------------------------------------------------- the real HTTP path


@contextmanager
def serving(worker):
    server = worker_module.make_server(worker, "127.0.0.1", 0)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_address[1]}"
    finally:
        server.shutdown()
        server.server_close()


def test_the_http_server_carries_the_token_and_the_body_end_to_end():
    with serving(ready_worker()) as base:
        request = urllib.request.Request(
            base + ROUTE_ANALYSE,
            data=b"png",
            headers={"Authorization": GOOD, "Content-Type": "application/octet-stream"},
        )
        with urllib.request.urlopen(request, timeout=10) as response:
            body = json.load(response)
        assert from_wire(body["analysis"]).main.label == SECRET_LABEL
        with pytest.raises(urllib.error.HTTPError) as refused:
            urllib.request.urlopen(urllib.request.Request(base + ROUTE_ANALYSE, data=b"png"), timeout=10)
        assert refused.value.code == 401


# ------------------------------------------------------------------- the token verifier


@pytest.mark.parametrize(
    ("claims", "header", "ok"),
    [
        ({"email": worker_module.DEFAULT_CALLER, "email_verified": True}, "Bearer t", True),
        ({"email": "someone@example.com", "email_verified": True}, "Bearer t", False),
        ({"email": worker_module.DEFAULT_CALLER, "email_verified": False}, "Bearer t", False),
        ({"email": worker_module.DEFAULT_CALLER, "email_verified": True}, "t", False),
        # A token minted without its email (gcloud impersonation without --include-email): no
        # `email` claim at all, so only the unique account id can recognise the caller.
        ({"sub": worker_module.DEFAULT_CALLER_ID}, "Bearer t", True),
        ({"sub": "999"}, "Bearer t", False),
        ({"sub": "999", "email": "someone@example.com", "email_verified": True}, "Bearer t", False),
    ],
)
def test_only_a_verified_listed_identity_passes(monkeypatch, claims, header, ok):
    from google.oauth2 import id_token

    seen = {}
    monkeypatch.setattr(
        id_token,
        "verify_oauth2_token",
        lambda token, request, audience: seen.update(audience=audience) or claims,
    )
    verify_real = worker_module.google_token_verifier(
        "https://draw.example.com", (worker_module.DEFAULT_CALLER,), (worker_module.DEFAULT_CALLER_ID,)
    )
    if ok:
        verify_real(header)
        assert seen["audience"] == "https://draw.example.com"
    else:
        with pytest.raises(Unauthorized):
            verify_real(header)


def test_the_cli_recognises_yip_api_by_id_by_default(monkeypatch):
    """The default wiring, not only the function: a token with only `sub` from yip-api passes."""
    built = {}
    real = worker_module.google_token_verifier

    def capture(audience, allowed, allowed_ids=()):
        built.update(audience=audience, allowed=allowed, allowed_ids=allowed_ids)
        return real(audience, allowed, allowed_ids)

    monkeypatch.setattr(worker_module, "google_token_verifier", capture)
    monkeypatch.setattr(
        worker_module, "make_server", lambda *a, **k: (_ for _ in ()).throw(KeyboardInterrupt)
    )
    with pytest.raises(KeyboardInterrupt):
        worker_module.main(["--audience", "https://draw.example.com/"])
    assert built == {
        "audience": "https://draw.example.com",
        "allowed": (worker_module.DEFAULT_CALLER,),
        "allowed_ids": (worker_module.DEFAULT_CALLER_ID,),
    }


def test_a_token_google_rejects_is_unauthorised(monkeypatch):
    from google.oauth2 import id_token

    def reject(token, request, audience):
        raise ValueError("Token has wrong audience")

    monkeypatch.setattr(id_token, "verify_oauth2_token", reject)
    with pytest.raises(Unauthorized, match="ValueError"):
        worker_module.google_token_verifier("https://a.example.com", ("x",))("Bearer t")


# --------------------------------------------------------------------------- weights and artifacts


def seeded_bucket(tmp_path, pretrained):
    store = register.artifact_store((tmp_path / "bucket").as_posix(), {})
    model = "pretrained-75de2d55ec2d" if pretrained else "f2660d22b006c292"
    data = register.empty_aliases()
    data["aliases"]["baseline"] = model
    store.write_json(register.ALIASES, data)
    record = {"model": model, "pretrained": pretrained}
    if not pretrained:
        record["candidate"] = {"weights": "vision.safetensors", "weights_sha256": "cd" * 32}
        store.write_bytes(f"{register.MODELS}/{model}/vision.safetensors", b"weights")
        store.write_bytes(f"{register.MODELS}/{model}/manifest.json", b"{}")
    store.write_json(f"{register.MODELS}/{model}/record.json", record)
    return store


def test_the_baseline_alias_resolves_to_downloaded_weights(tmp_path):
    store = seeded_bucket(tmp_path, pretrained=False)
    folder, info = worker_module.resolve_baseline(store.uri, tmp_path / "cache", "r")
    assert (folder / "vision.safetensors").read_bytes() == b"weights" and (folder / "manifest.json").is_file()
    assert info == ModelInfo("f2660d22b006c292", False, "cd" * 32, "r")
    assert not list(folder.glob("*.partial"))


def test_a_pretrained_baseline_needs_no_download(tmp_path):
    store = seeded_bucket(tmp_path, pretrained=True)
    folder, info = worker_module.resolve_baseline(store.uri, tmp_path / "cache", "r")
    assert folder is None and info.pretrained and info.model == "pretrained-75de2d55ec2d"


def test_no_baseline_alias_fails_the_load(tmp_path):
    store = register.artifact_store((tmp_path / "bucket").as_posix(), {})
    store.write_json(register.ALIASES, register.empty_aliases())
    with pytest.raises(ValueError, match="no baseline"):
        worker_module.resolve_baseline(store.uri, tmp_path / "cache", "r")


def test_crops_and_masks_are_stored_under_content_hashes(tmp_path):
    artifacts = worker_module.StoreArtifactStore((tmp_path / "art").as_posix())
    ref = artifacts.put(b"crop-bytes", "crop")
    assert ref.endswith(".png") and "/crop/" in ref and SECRET_LABEL not in ref
    assert artifacts.put(b"crop-bytes", "crop") == ref
    with pytest.raises(ValueError):
        artifacts.put(b"x", "../escape")


def test_the_cli_refuses_an_audience_that_is_not_https():
    with pytest.raises(SystemExit):
        worker_module.main(["--audience", "http://draw.example.com"])
