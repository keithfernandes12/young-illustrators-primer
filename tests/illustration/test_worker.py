"""The illustration worker: its routes, its refusals, and what it logs.

A recording pipeline stands in for diffusers, so nothing here loads weights. One test runs the real
HTTP server on a loopback port; the rest drive ``Worker.handle`` directly.
"""

import json
import threading
import urllib.error
import urllib.request
from io import BytesIO
from pathlib import Path

import pytest
from PIL import Image

from primer.illustration.model import (
    CONFIG_PATH,
    GenerationRequest,
    IllustratorModel,
    ModelVersion,
)
from primer.illustration.worker import (
    MAX_BODY_BYTES,
    ROUTE_ILLUSTRATE,
    PageRequest,
    RequestError,
    Worker,
    make_server,
)

PAGE_TEXT = "Ziggy sees a pancake on the hill."


class RecordingPipeline:
    def __init__(self) -> None:
        self.requests: list[GenerationRequest] = []

    def __call__(self, request: GenerationRequest) -> Image.Image:
        self.requests.append(request)
        return Image.new("RGB", (request.size, request.size), (200, 220, 255))


class ExplodingPipeline:
    def __call__(self, request: GenerationRequest) -> Image.Image:
        raise RuntimeError(f"CUDA out of memory while drawing {request.prompt}")


@pytest.fixture
def logs() -> list[dict]:
    return []


@pytest.fixture
def pipeline() -> RecordingPipeline:
    return RecordingPipeline()


@pytest.fixture
def upload(tmp_path, child_style_sketch) -> str:
    path = tmp_path / "upload.png"
    path.write_bytes(child_style_sketch)
    return path.as_uri()


def _worker(tmp_path: Path, logs: list[dict], pipeline=None, *, load=lambda: None, **kwargs) -> Worker:
    model = IllustratorModel(
        tmp_path / "pages", pipeline=pipeline or RecordingPipeline(), new_id=lambda: "fixed"
    )
    return Worker(model, ModelVersion.from_yaml(), load, log=logs.append, **kwargs)


@pytest.fixture
def ready(tmp_path, logs, pipeline) -> Worker:
    worker = _worker(tmp_path, logs, pipeline, allowed_schemes=("gs", "file"))
    worker.load()
    return worker


def _post(worker: Worker, body: object) -> tuple[int, dict]:
    response = worker.handle("POST", ROUTE_ILLUSTRATE, json.dumps(body).encode())
    return response.status, response.body


def _page(drawing_ref: str, /, **overrides) -> dict:
    return {
        "page_index": 2,
        "page_text": PAGE_TEXT,
        "drawing_ref": drawing_ref,
        "subject": "dragon",
    } | overrides


# --- health and readiness -------------------------------------------------------------------------


def test_while_the_weights_load_the_worker_is_alive_but_not_ready(tmp_path, logs, upload):
    worker = _worker(tmp_path, logs)

    assert worker.handle("GET", "/healthz").status == 200
    assert worker.handle("GET", "/readyz").body == {"status": "loading"}
    assert worker.handle("GET", "/readyz").status == 503
    assert _post(worker, _page(upload))[0] == 503


def test_once_loaded_readyz_names_the_exact_model(ready):
    response = ready.handle("GET", "/readyz")

    assert response.status == 200
    assert response.body["model"]["config_sha256"] == ModelVersion.from_yaml().config_sha256
    assert response.body["model"]["base_revision"] == "451f4fe16113bff5a5d2269ed5ad43b0592e9a14"


def test_weights_that_fail_to_load_fail_liveness_so_cloud_run_replaces_the_instance(tmp_path, logs):
    def broken() -> None:
        raise OSError("snapshot missing from /hf")

    worker = _worker(tmp_path, logs, load=broken)
    worker.load()

    assert worker.handle("GET", "/healthz").status == 503
    assert worker.handle("GET", "/readyz").body == {"status": "failed"}
    assert [record["error"] for record in logs] == ["OSError"], "logged once, not on every probe"


def test_any_load_failure_fails_liveness_even_off_the_main_thread(tmp_path, logs):
    """diffusers raises ValueError for missing fp16 files; that must not leave the worker 'loading'."""

    def incomplete() -> None:
        raise ValueError("no fp16 variant files in /models/base/unet")

    worker = _worker(tmp_path, logs, load=incomplete)
    worker.start().join(timeout=5)

    assert worker.state == "failed"
    assert worker.handle("GET", "/healthz").status == 503
    assert [record["error"] for record in logs] == ["ValueError"]


def test_a_bug_in_loading_is_raised_but_still_fails_liveness(tmp_path, logs):
    def buggy() -> None:
        raise KeyError("unet")

    worker = _worker(tmp_path, logs, load=buggy)
    with pytest.raises(KeyError):
        worker.load()

    assert worker.handle("GET", "/healthz").status == 503
    assert [record["error"] for record in logs] == ["KeyError"]


def test_start_loads_in_the_background(tmp_path, logs):
    loaded = threading.Event()
    worker = _worker(tmp_path, logs, load=loaded.set)

    worker.start().join(timeout=5)

    assert loaded.is_set() and worker.state == "ready"


# --- one page --------------------------------------------------------------------------------------


def test_a_page_comes_back_as_an_illustration_with_its_model(ready, pipeline, upload, tmp_path):
    status, body = _post(ready, _page(upload))

    assert status == 200
    illustration = body["illustration"]
    assert illustration["page_index"] == 2
    assert illustration["conditioned_on_sketch"] is True
    assert illustration["image_ref"] == (tmp_path / "pages" / "page-002-fixed.png").resolve().as_uri()
    assert (tmp_path / "pages" / "page-002-fixed.png").exists()
    assert body["model"] == ready.handle("GET", "/readyz").body["model"]
    [request] = pipeline.requests
    assert "dragon" in request.prompt and PAGE_TEXT in request.prompt


def test_style_defaults_to_build_books_default(ready, pipeline, upload):
    _post(ready, _page(upload))

    assert "crayon style" in pipeline.requests[0].prompt


def test_pages_go_to_a_gs_prefix_when_the_worker_writes_to_one(tmp_path, logs, upload):
    written: dict[str, bytes] = {}
    model = IllustratorModel(
        "gs://yip-pages/books/",
        pipeline=RecordingPipeline(),
        gs_writer=lambda uri, data: written.__setitem__(uri, data),
        new_id=lambda: "fixed",
    )
    worker = Worker(
        model, ModelVersion.from_yaml(), lambda: None, allowed_schemes=("gs", "file"), log=logs.append
    )
    worker.load()

    status, body = _post(worker, _page(upload))

    assert status == 200
    assert body["illustration"]["image_ref"] == "gs://yip-pages/books/page-002-fixed.png"
    assert Image.open(BytesIO(written["gs://yip-pages/books/page-002-fixed.png"])).size == (512, 512)


def test_an_unusable_drawing_is_the_callers_problem_not_a_server_error(ready, tmp_path):
    blank = tmp_path / "blank.png"
    Image.new("RGB", (64, 64), "white").save(blank)

    status, body = _post(ready, _page(blank.as_uri()))

    assert status == 422
    assert body == {"error": "no strokes found in the drawing"}


def test_a_generation_failure_is_a_generic_500_and_logs_only_the_type(tmp_path, logs, upload):
    worker = _worker(tmp_path, logs, ExplodingPipeline(), allowed_schemes=("gs", "file"))
    worker.load()

    status, body = _post(worker, _page(upload))

    assert status == 500
    assert body == {"error": "the page could not be generated"}
    assert logs[-1]["error"] == "RuntimeError"
    assert logs[-1]["severity"] == "ERROR"


class SurprisingPipeline:
    def __call__(self, request: GenerationRequest) -> Image.Image:
        raise KeyError(f"unexpected failure while drawing {request.prompt}")


def test_an_unexpected_failure_is_still_a_generic_500_that_hides_the_prompt(tmp_path, logs, upload):
    worker = _worker(tmp_path, logs, SurprisingPipeline(), allowed_schemes=("gs", "file"))
    worker.load()

    status, body = _post(worker, _page(upload))

    assert status == 500
    assert body == {"error": "the page could not be generated"}
    assert logs[-1]["error"] == "KeyError"
    assert PAGE_TEXT not in json.dumps(logs)


# --- refusals --------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"page_index": True}, "page_index must be an integer"),
        ({"page_index": -1}, "page_index must be between"),
        ({"page_index": 32}, "page_index must be between"),
        ({"page_text": "   "}, "page_text must be a non-empty string"),
        ({"page_text": "a" * 1001}, "page_text is longer than"),
        ({"subject": 7}, "subject must be a non-empty string"),
        ({"sketch": "iVBORw0KGgo="}, "the body has fields the worker does not take; it accepts page_index"),
        ({"drawing_ref": "https://example.com/d.png"}, "drawing_ref must use one of"),
        ({"drawing_ref": "gs://[drawings/a.png"}, "drawing_ref is not a valid URI"),
    ],
)
def test_a_malformed_page_request_is_refused_with_a_reason(overrides, message):
    with pytest.raises(RequestError, match=message):
        PageRequest.from_json(_page("gs://drawings/a.png", **overrides), ("gs",))


@pytest.mark.parametrize(
    ("overrides", "echoed"),
    [
        ({"maya_secret_note": "x"}, "maya_secret_note"),
        ({"drawing_ref": "https://example.com/d.png"}, "https"),
        ({"drawing_ref": "ftp-of-maya://drawings/d.png"}, "ftp-of-maya"),
    ],
)
def test_a_refusal_never_repeats_what_the_caller_sent(overrides, echoed):
    """RequestError's message goes back to the caller and promises never to echo the request."""
    with pytest.raises(RequestError) as refused:
        PageRequest.from_json(_page("gs://drawings/a.png", **overrides), ("gs",))

    assert echoed not in str(refused.value)


def test_a_missing_drawing_ref_is_refused():
    body = _page("gs://drawings/a.png")
    del body["drawing_ref"]

    with pytest.raises(RequestError, match="drawing_ref must be a non-empty string"):
        PageRequest.from_json(body, ("gs",))


def test_file_refs_are_refused_unless_the_worker_was_started_for_local_development(tmp_path, logs, upload):
    """On Cloud Run a file:// ref would make the worker read a path inside its own container."""
    worker = _worker(tmp_path, logs)  # the default: gs:// only
    worker.load()

    status, body = _post(worker, _page(upload))

    assert status == 400
    assert "drawing_ref must use one of" in body["error"]


@pytest.mark.parametrize(
    ("method", "path", "body", "status"),
    [
        ("POST", ROUTE_ILLUSTRATE, b"{not json", 400),
        ("POST", ROUTE_ILLUSTRATE, b"[1, 2]", 400),
        ("GET", ROUTE_ILLUSTRATE, b"", 405),
        ("POST", "/healthz", b"", 405),
        ("GET", "/v1/books", b"", 404),
    ],
)
def test_wrong_shapes_methods_and_routes(ready, method, path, body, status):
    assert ready.handle(method, path, body).status == status


def test_an_oversized_body_is_refused_by_its_declared_length(ready):
    assert ready.handle("POST", ROUTE_ILLUSTRATE, length=MAX_BODY_BYTES + 1).status == 413


# --- logging ---------------------------------------------------------------------------------------


def test_a_page_request_logs_outcome_and_latency_but_no_child_content(ready, logs, upload):
    _post(ready, _page(upload))

    record = logs[-1]
    assert record["route"] == ROUTE_ILLUSTRATE
    assert record["status"] == 200
    assert isinstance(record["latency_ms"], int)
    assert record["model_config"] == ModelVersion.from_yaml().config_sha256[:12]
    logged = json.dumps(logs)
    for content in (PAGE_TEXT, upload, "dragon"):
        assert content not in logged


def test_probes_are_not_logged_even_while_they_answer_503(tmp_path, logs, ready):
    loading = _worker(tmp_path, logs)
    before = len(logs)
    for worker in (ready, loading):
        worker.handle("GET", "/healthz")
        worker.handle("GET", "/readyz")

    assert len(logs) == before


# --- the model version ------------------------------------------------------------------------------


def test_the_model_version_changes_with_any_change_to_the_config(tmp_path):
    changed = tmp_path / "illustration.yaml"
    changed.write_text(
        CONFIG_PATH.read_text(encoding="utf-8").replace("steps: 25", "steps: 4"), encoding="utf-8"
    )

    assert ModelVersion.from_yaml(changed).config_sha256 != ModelVersion.from_yaml().config_sha256
    assert ModelVersion.from_yaml(changed).base_revision == ModelVersion.from_yaml().base_revision


# --- the HTTP server -------------------------------------------------------------------------------


def test_the_http_server_serves_the_same_routes(ready, upload):
    server = make_server(ready, "127.0.0.1", 0)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    base = f"http://127.0.0.1:{server.server_address[1]}"
    try:
        with urllib.request.urlopen(f"{base}/healthz", timeout=5) as response:
            assert json.load(response) == {"status": "ok"}

        request = urllib.request.Request(
            f"{base}{ROUTE_ILLUSTRATE}",
            data=json.dumps(_page(upload)).encode(),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(request, timeout=5) as response:
            assert json.load(response)["illustration"]["page_index"] == 2

        oversized = urllib.request.Request(
            f"{base}{ROUTE_ILLUSTRATE}", data=b"x" * (MAX_BODY_BYTES + 1), method="POST"
        )
        with pytest.raises(urllib.error.HTTPError) as refused:
            urllib.request.urlopen(oversized, timeout=5)
        assert refused.value.code == 413
    finally:
        server.shutdown()
        server.server_close()


def test_a_value_error_from_the_model_is_a_server_error_not_the_callers(tmp_path, logs, upload):
    """Only a bad drawing is a 422; a ValueError from diffusers must reach the 5xx error alert."""

    class Refusing:
        def __call__(self, request: GenerationRequest) -> Image.Image:
            raise ValueError("Cannot generate: unet config is missing a key")

    worker = _worker(tmp_path, logs, Refusing(), allowed_schemes=("gs", "file"))
    worker.load()

    status, body = _post(worker, _page(upload))

    assert status == 500
    assert body == {"error": "the page could not be generated"}
    assert logs[-1]["severity"] == "ERROR"


def test_a_storage_failure_reading_the_drawing_is_a_server_error(tmp_path, logs):
    """A 403 or an outage reading the drawing is the worker's fault: 500 and the 5xx alert, never 422."""

    def forbidden(ref: str) -> bytes:
        raise PermissionError(f"403 Forbidden: {ref}")

    model = IllustratorModel(tmp_path / "pages", pipeline=RecordingPipeline(), readers={"gs": forbidden})
    worker = Worker(model, ModelVersion.from_yaml(), lambda: None, log=logs.append)
    worker.load()

    status, body = _post(worker, _page("gs://drawings/zip-the-dragon-by-maya.png"))

    assert status == 500
    assert body == {"error": "the page could not be generated"}
    assert logs[-1]["error"] == "DrawingReadError"
    assert "maya" not in json.dumps(logs)


@pytest.mark.parametrize(
    "body",
    [
        b'{"page_text": "\xff\xfe not utf-8"}',
        b'{"page_index": ' + b"9" * 5000 + b"}",
        b"[" * 15000,
    ],
    ids=["not-utf-8", "huge-integer", "deep-nesting"],
)
def test_every_malformed_body_is_a_400_not_a_dropped_connection(ready, logs, body):
    """Bad bytes, a number past the 4300-digit limit and deep nesting each raised past the JSON guard."""
    assert len(body) <= MAX_BODY_BYTES

    response = ready.handle("POST", ROUTE_ILLUSTRATE, body)

    assert response.status == 400
    assert logs[-1]["status"] == 400


@pytest.fixture
def started(monkeypatch, tmp_path):
    """Run ``main`` up to serving, and hand back the worker it built instead of serving forever."""
    from primer.illustration import worker as worker_module

    built: list[Worker] = []

    class Server:
        def serve_forever(self) -> None:
            pass

        def server_close(self) -> None:
            pass

    def fake_make_server(worker: Worker, host: str, port: int, **kwargs: object) -> Server:
        built.append(worker)
        return Server()

    monkeypatch.setattr(worker_module, "make_server", fake_make_server)
    monkeypatch.setattr(Worker, "start", lambda self: None)

    def start(*flags: str) -> Worker:
        assert worker_module.main(["--output-uri", str(tmp_path / "pages"), *flags]) == 0
        return built[-1]

    return start


def test_the_worker_requires_a_gpu_unless_started_with_allow_cpu(started):
    """On Cloud Run a lost GPU must fail the load, not serve every page at CPU speed."""
    assert started().model.pipeline().require_gpu is True
    assert started("--allow-cpu").model.pipeline().require_gpu is False


def test_the_worker_reports_its_pipelines_device_on_readyz(started):
    worker = started()
    worker.model.pipeline().device = "cuda"
    worker.state = "ready"

    assert worker.handle("GET", "/readyz").body["device"] == "cuda"


def test_an_oversized_drawing_is_the_callers_problem_not_a_server_error(ready, tmp_path, png_header):
    """Pillow's DecompressionBombError is not an OSError; it used to reach the catch-all as a 500."""
    huge = tmp_path / "huge.png"
    huge.write_bytes(png_header(20_000, 20_000))

    status, body = _post(ready, _page(huge.as_uri()))

    assert status == 422
    assert "larger than" in body["error"]


def test_readyz_names_the_device_so_a_lost_gpu_is_visible(tmp_path, logs):
    worker = _worker(tmp_path, logs, device=lambda: "cuda")
    worker.load()

    assert worker.handle("GET", "/readyz").body["device"] == "cuda"


def test_a_caller_that_never_sends_its_body_is_cut_off(ready):
    import socket
    import time

    server = make_server(ready, "127.0.0.1", 0, socket_timeout=0.5)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        with socket.create_connection(server.server_address, timeout=5) as client:
            client.sendall(
                f"POST {ROUTE_ILLUSTRATE} HTTP/1.1\r\nHost: x\r\nContent-Length: "
                f"{MAX_BODY_BYTES * 2}\r\n\r\n".encode()
            )
            started = time.monotonic()
            try:
                client.recv(1024)
            except ConnectionResetError:
                pass
            assert time.monotonic() - started < 4, "the handler waited for a body that never came"
    finally:
        server.shutdown()
        server.server_close()


# --- page quality ----------------------------------------------------------------------------------


def test_a_quality_signal_failure_never_fails_a_generated_page(ready, logs, upload, monkeypatch):
    from primer.illustration import worker as worker_module

    def broken(control, image):
        raise ValueError("operands could not be broadcast together")

    monkeypatch.setattr(worker_module, "page_quality", broken)

    status, body = _post(ready, _page(upload))

    assert status == 200
    assert body["illustration"]["page_index"] == 2
    assert {"severity": "WARNING", "message": "page quality failed", "error": "ValueError"} in logs


def test_the_quality_record_joins_the_request_record_on_the_same_config_prefix(ready, logs, upload):
    _post(ready, _page(upload))

    [quality] = [record for record in logs if record["message"] == "page quality"]
    [request] = [record for record in logs if record["message"] == "request"]
    assert quality["model_config"] == request["model_config"]
