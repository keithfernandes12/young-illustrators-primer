"""S6m: the drawing worker, its client and the wire between them. Hermetic: a fake recogniser, a fake
token verifier, a local folder for the bucket; no torch, no GPU, no network."""

from __future__ import annotations

import hashlib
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
    assert logs[0] == {
        "severity": "ERROR",
        "message": "weights failed to load",
        "error": "OSError",
        "detail": "no weights",
    }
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

    logs = []
    response = post(ready_worker(Broken(), logs=logs))
    assert response.status == status
    assert response.body == {"error": "the drawing could not be analysed"}
    assert logs and "dragon" not in json.dumps(logs) and "cuda" not in json.dumps(logs)
    assert logs[-1]["error"] == type(error).__name__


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
def serving(worker, socket_timeout=worker_module.SOCKET_TIMEOUT_S):
    server = worker_module.make_server(worker, "127.0.0.1", 0, socket_timeout=socket_timeout)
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


def seeded_bucket(tmp_path, pretrained, weights=b"weights", sha=None):
    store = register.artifact_store((tmp_path / "bucket").as_posix(), {})
    model = "pretrained-75de2d55ec2d" if pretrained else "f2660d22b006c292"
    data = register.empty_aliases()
    data["aliases"]["baseline"] = model
    store.write_json(register.ALIASES, data)
    record = {"model": model, "pretrained": pretrained}
    if not pretrained:
        record["candidate"] = {
            "weights": "vision.safetensors",
            "weights_sha256": sha or hashlib.sha256(weights).hexdigest(),
        }
        store.write_bytes(f"{register.MODELS}/{model}/vision.safetensors", weights)
        store.write_bytes(f"{register.MODELS}/{model}/manifest.json", b"{}")
    store.write_json(f"{register.MODELS}/{model}/record.json", record)
    return store


def test_the_baseline_alias_resolves_to_downloaded_weights(tmp_path):
    store = seeded_bucket(tmp_path, pretrained=False)
    folder, info = worker_module.resolve_baseline(store.uri, tmp_path / "cache", "r")
    assert (folder / "vision.safetensors").read_bytes() == b"weights" and (folder / "manifest.json").is_file()
    assert info == ModelInfo("f2660d22b006c292", False, hashlib.sha256(b"weights").hexdigest(), "r")
    assert not list(folder.glob("*.partial"))


def test_weights_that_differ_from_the_record_are_refused(tmp_path):
    store = seeded_bucket(tmp_path, pretrained=False, sha="cd" * 32)
    with pytest.raises(ValueError, match="do not match the sha256"):
        worker_module.resolve_baseline(store.uri, tmp_path / "cache", "r")
    assert not (tmp_path / "cache" / "f2660d22b006c292" / "vision.safetensors").exists(), "not left cached"


def _png(size=64):
    from PIL import Image

    buffer = io.BytesIO()
    # Noise, so the compressed data is long enough that half of it is a real truncation.
    Image.frombytes("RGB", (size, size), bytes(range(256)) * (size * size * 3 // 256)).save(buffer, "PNG")
    return buffer.getvalue()


@pytest.mark.parametrize(
    "body",
    [
        pytest.param(b"this is not an image at all", id="not-an-image"),
        pytest.param(_png()[: len(_png()) // 2], id="png-cut-in-half"),
        pytest.param(_png()[:33], id="png-header-only"),
    ],
)
def test_bytes_that_are_not_a_readable_image_are_the_callers_422_not_a_500(body):
    """Through `sheet.decode`, the real decoder: PIL raises OSError subclasses for all three
    (UnidentifiedImageError, "image file is truncated"), and decode turns them into ValueError."""
    from primer.drawing.sheet import decode

    class Decodes:
        def analyse(self, image):
            decode(image, 255)
            raise AssertionError("not reached")

    response = post(ready_worker(Decodes()), body=body)
    assert response.status == 422 and response.body == {"error": "the drawing could not be analysed"}


def test_decode_reads_a_whole_png():
    from primer.drawing.sheet import decode

    assert decode(_png(), 255).shape == (64, 64, 3)


def test_a_real_io_failure_stays_a_500():
    class Disk:
        def analyse(self, image):
            raise OSError("disk full")

    assert post(ready_worker(Disk())).status == 500


def test_an_image_too_large_to_decode_safely_is_422():
    from PIL import Image

    class Bomb:
        def analyse(self, image):
            raise Image.DecompressionBombError("too many pixels")

    assert post(ready_worker(Bomb())).status == 422


@pytest.mark.parametrize(
    "answer",
    [["not", "an", "object"], {"model": {"model": "m"}}, {"analysis": "x"}, {"analysis": {}, "model": "m"}],
)
def test_a_malformed_answer_is_a_value_error_not_a_key_or_attribute_error(answer):
    remote = RemoteRecognizer(
        "https://draw.example.com", token=lambda audience: "tok", transport=fake_transport(answer, {})
    )
    with pytest.raises(ValueError):
        remote.analyse(b"png")


def test_a_stale_cached_file_is_replaced_by_the_registered_one(tmp_path):
    store = seeded_bucket(tmp_path, pretrained=False)
    stale = tmp_path / "cache" / "f2660d22b006c292"
    stale.mkdir(parents=True)
    (stale / "vision.safetensors").write_bytes(b"old weights")
    folder, _ = worker_module.resolve_baseline(store.uri, tmp_path / "cache", "r")
    assert (folder / "vision.safetensors").read_bytes() == b"weights"


def test_a_cached_file_that_matches_is_not_downloaded_again(tmp_path):
    store = seeded_bucket(tmp_path, pretrained=False)
    worker_module.resolve_baseline(store.uri, tmp_path / "cache", "r")
    store.write_bytes(f"{register.MODELS}/f2660d22b006c292/vision.safetensors", b"changed in bucket")
    folder, _ = worker_module.resolve_baseline(store.uri, tmp_path / "cache", "r")
    assert (folder / "vision.safetensors").read_bytes() == b"weights"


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


# ------------------------------------------------- the check before the body, and the defaults


def raw_post(base, headers, body=b""):
    """A POST over a bare socket, so the declared Content-Length can differ from what is sent."""
    import socket

    host, port = base.removeprefix("http://").split(":")
    head = "".join(f"{k}: {v}\r\n" for k, v in headers.items())
    with socket.create_connection((host, int(port)), timeout=5) as sock:
        sock.sendall(f"POST {ROUTE_ANALYSE} HTTP/1.1\r\nHost: x\r\n{head}\r\n".encode() + body)
        return sock.recv(4096).split(b"\r\n", 1)[0].decode()


def test_an_unauthenticated_huge_body_is_refused_without_being_held():
    """Content-Length claims 15 MB and none is sent: the 401 still comes, after the socket timeout."""
    with serving(ready_worker(), socket_timeout=1) as base:
        status = raw_post(base, {"Content-Length": str(worker_module.MAX_BODY_BYTES)})
        assert " 401 " in status


def test_an_authorised_oversized_body_gets_413_over_http():
    with serving(ready_worker(), socket_timeout=1) as base:
        status = raw_post(
            base, {"Authorization": GOOD, "Content-Length": str(worker_module.MAX_BODY_BYTES + 1)}
        )
        assert " 413 " in status


def test_an_authorised_body_just_over_the_cap_reliably_reads_its_413():
    """The body is actually sent, not only declared. Draining up to cap + MAX_DRAIN_BYTES means the
    worker has read it all before answering, so the caller sees 413, never a reset. Five runs, because
    the earlier under-drain passed only some of the time."""
    size = worker_module.MAX_BODY_BYTES + worker_module.MAX_DRAIN_BYTES // 2
    body = b"\0" * size
    with serving(ready_worker(), socket_timeout=5) as base:
        for _ in range(5):
            status = raw_post(base, {"Authorization": GOOD, "Content-Length": str(size)}, body)
            assert " 413 " in status


def test_a_bad_content_length_gets_400_over_http():
    with serving(ready_worker()) as base:
        assert " 400 " in raw_post(base, {"Authorization": GOOD, "Content-Length": "lots"})


def test_a_refusal_before_the_body_is_logged():
    logs = []
    with serving(ready_worker(logs=logs)) as base:
        raw_post(base, {"Content-Length": "5"}, b"12345")
    assert logs[-1]["status"] == 401 and logs[-1]["route"] == ROUTE_ANALYSE


def test_a_check_that_cannot_run_is_a_503_and_logged_not_a_dropped_connection(monkeypatch):
    from google.auth.exceptions import TransportError
    from google.oauth2 import id_token

    def no_keys(token, request, audience):
        raise TransportError("certs unreachable")

    monkeypatch.setattr(id_token, "verify_oauth2_token", no_keys)
    logs = []
    worker = Worker(
        lambda: (FakeDrawingRecognizer(), INFO),
        worker_module.google_token_verifier("https://draw.example.com", ("x",)),
        log=logs.append,
    )
    worker.load()
    assert post(worker, auth="Bearer t").status == 503
    assert logs[-1]["status"] == 503 and logs[-1]["error"].startswith("Unavailable")
    with serving(worker) as base:
        req = urllib.request.Request(base + ROUTE_ANALYSE, data=b"png", headers={"Authorization": "Bearer t"})
        with pytest.raises(urllib.error.HTTPError) as refused:
            urllib.request.urlopen(req, timeout=10)
        assert refused.value.code == 503


def test_another_google_auth_error_is_unauthorised(monkeypatch):
    from google.auth.exceptions import GoogleAuthError
    from google.oauth2 import id_token

    def wrong_issuer(token, request, audience):
        raise GoogleAuthError("wrong issuer")

    monkeypatch.setattr(id_token, "verify_oauth2_token", wrong_issuer)
    with pytest.raises(Unauthorized, match="GoogleAuthError"):
        worker_module.google_token_verifier("https://a.example.com", ("x",))("Bearer t")


def test_a_string_false_does_not_verify_an_email(monkeypatch):
    from google.oauth2 import id_token

    claims = {"email": worker_module.DEFAULT_CALLER, "email_verified": "false"}
    monkeypatch.setattr(id_token, "verify_oauth2_token", lambda token, request, audience: claims)
    with pytest.raises(Unauthorized):
        worker_module.google_token_verifier("https://a.example.com", (worker_module.DEFAULT_CALLER,))(
            "Bearer t"
        )


def run_cli(monkeypatch, *argv):
    built = {}
    real = worker_module.google_token_verifier

    def capture(audience, allowed, allowed_ids=()):
        built.update(allowed=allowed, allowed_ids=allowed_ids)
        return real(audience, allowed, allowed_ids)

    def stop(worker, host, port, **kwargs):
        built.update(host=host)
        raise KeyboardInterrupt

    monkeypatch.setattr(worker_module, "google_token_verifier", capture)
    monkeypatch.setattr(worker_module, "make_server", stop)
    with pytest.raises(KeyboardInterrupt):
        worker_module.main(["--audience", "https://draw.example.com", *argv])
    return built


def test_the_server_listens_on_loopback_unless_told_otherwise(monkeypatch):
    assert run_cli(monkeypatch)["host"] == "127.0.0.1"
    assert run_cli(monkeypatch, "--host", "0.0.0.0")["host"] == "0.0.0.0"


def test_naming_a_caller_replaces_both_defaults(monkeypatch):
    built = run_cli(monkeypatch, "--allowed-caller", "other@example.com")
    assert built["allowed"] == ("other@example.com",) and built["allowed_ids"] == ()
    built = run_cli(monkeypatch, "--allowed-caller-id", "42")
    assert built["allowed"] == () and built["allowed_ids"] == ("42",)


def test_every_route_but_the_liveness_probe_is_logged():
    logs = []
    worker = ready_worker(logs=logs)
    logs.clear()  # the load line
    worker.handle("GET", "/healthz")
    worker.handle("GET", "/readyz", headers={"authorization": "Bearer nope"})
    assert [r["route"] for r in logs] == ["/readyz"] and logs[0]["status"] == 401


def test_the_gpu_serves_one_drawing_at_a_time():
    active, peak = [0], [0]
    lock = threading.Lock()

    class Slow:
        def analyse(self, image):
            with lock:
                active[0] += 1
                peak[0] = max(peak[0], active[0])
            import time

            time.sleep(0.05)
            with lock:
                active[0] -= 1
            return FakeDrawingRecognizer().analyse(image)

    worker = ready_worker(Slow())
    threads = [threading.Thread(target=post, args=(worker,)) for _ in range(4)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert peak[0] == 1


def test_the_default_caller_is_pinned_to_yip_api_and_nobody_else_passes(monkeypatch):
    """One careless edit to the defaults must fail here, not admit another caller."""
    from google.oauth2 import id_token

    assert worker_module.DEFAULT_CALLER == "yip-api@young-illustrators-primer.iam.gserviceaccount.com"
    assert worker_module.DEFAULT_CALLER_ID == "100198409963848080841"
    claims = {}
    monkeypatch.setattr(id_token, "verify_oauth2_token", lambda token, request, audience: claims)
    verify_default = worker_module.google_token_verifier(
        "https://draw.example.com", (worker_module.DEFAULT_CALLER,), (worker_module.DEFAULT_CALLER_ID,)
    )
    for other in (
        {"sub": "1", "email": "attacker@example.com", "email_verified": True},
        {"email": "yip-illustrate@young-illustrators-primer.iam.gserviceaccount.com", "email_verified": True},
        {},
    ):
        claims.clear()
        claims.update(other)
        with pytest.raises(Unauthorized):
            verify_default("Bearer t")


def test_an_unauthenticated_two_megabyte_body_still_gets_its_401():
    """The body is sent in full: the caller must see the 401, not a connection reset."""
    import socket

    with serving(ready_worker()) as base:
        host, port = base.removeprefix("http://").split(":")
        size = 2 * 1024 * 1024
        with socket.create_connection((host, int(port)), timeout=10) as sock:
            sock.sendall(
                f"POST {ROUTE_ANALYSE} HTTP/1.1\r\nHost: x\r\nContent-Length: {size}\r\n\r\n".encode()
            )
            try:
                sock.sendall(b"x" * size)
            except OSError:
                pass  # the server stopped reading after its bounded drain; the answer is what matters
            assert b" 401 " in sock.recv(4096).split(b"\r\n", 1)[0] + b" "


def test_a_verifier_that_crashes_is_a_503_not_a_dropped_connection():
    def crash(header):
        raise KeyError("boom")

    worker = Worker(lambda: (FakeDrawingRecognizer(), INFO), crash, log=lambda record: None)
    worker.load()
    assert post(worker).status == 503


def test_an_unknown_path_is_logged_as_unknown_not_verbatim():
    logs = []
    worker = ready_worker(logs=logs)
    logs.clear()
    worker.handle("GET", "/wp-admin/" + "a" * 500)
    assert logs[-1]["route"] == "unknown" and "wp-admin" not in json.dumps(logs)
