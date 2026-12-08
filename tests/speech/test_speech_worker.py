"""The read-aloud worker: its routes, its refusals, and what it logs.

A ``FakeSpeechRecognizer`` stands in for Whisper and a standard-library WAV reader for soundfile, so
nothing here loads weights or needs the speech extra, except the few tests of the real decoder, which
skip without ``soundfile``. Every clip is a synthetic tone or silence. One
test runs the real HTTP server on a loopback port; the rest drive ``Worker.handle`` directly.
"""

import base64
import io
import json
import threading
import urllib.error
import urllib.request
import wave

import numpy as np
import pytest

from primer.speech.interface import SAMPLE_RATE, FakeSpeechRecognizer, SpeechRecognizer
from primer.speech.worker import (
    MAX_AUDIO_BYTES,
    MAX_BODY_BYTES,
    ROUTE_SCORE,
    AudioError,
    RequestError,
    ScoreRequest,
    Worker,
    build_worker,
    config_sha256,
    make_server,
)

PAGE_TEXT = "Ziggy the dragon flew over the hill."
HEARD = "ziggy the wagon flew over the hill"
SHA = "c0ffee" + "0" * 58


def wav(samples: np.ndarray, channels: int = 1) -> bytes:
    """16-bit PCM WAV bytes of `samples` (float, -1 to 1), written with the standard library."""
    pcm = (np.clip(samples, -1, 1) * 32767).astype("<i2")
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as out:
        out.setnchannels(channels)
        out.setsampwidth(2)
        out.setframerate(SAMPLE_RATE)
        out.writeframes(pcm.tobytes())
    return buffer.getvalue()


def tone(seconds: float) -> np.ndarray:
    t = np.arange(int(seconds * SAMPLE_RATE)) / SAMPLE_RATE
    return (0.2 * np.sin(2 * np.pi * 330 * t)).astype(np.float32)


def read_wav(data: bytes) -> np.ndarray:
    """The worker's decoder for tests: 16 kHz 16-bit WAV only, channels kept as a second axis."""
    try:
        with wave.open(io.BytesIO(data), "rb") as clip:
            channels = clip.getnchannels()
            frames = np.frombuffer(clip.readframes(clip.getnframes()), dtype="<i2")
    except (wave.Error, EOFError):
        raise AudioError("the audio is not a readable WAV or FLAC file") from None
    samples = frames.astype(np.float32) / 32767
    return samples if channels == 1 else samples.reshape(-1, channels)


class RecordingRecognizer(FakeSpeechRecognizer):
    """The fake, remembering what each call was given."""

    def __init__(self, heard: str = HEARD) -> None:
        super().__init__(heard)
        self.calls: list[tuple[int, str | None]] = []

    def transcribe(self, samples, sample_rate=SAMPLE_RATE, prompt=None):
        self.calls.append((len(samples), prompt))
        return super().transcribe(samples, sample_rate, prompt)


class ExplodingRecognizer(FakeSpeechRecognizer):
    def __init__(self) -> None:
        super().__init__()
        self.warm = False

    def transcribe(self, samples, sample_rate=SAMPLE_RATE, prompt=None):
        if not self.warm:  # the warm-up at load succeeds; the first real clip fails
            self.warm = True
            return super().transcribe(samples, sample_rate, prompt)
        raise RuntimeError(f"out of memory while reading {prompt}")


@pytest.fixture
def logs() -> list[dict]:
    return []


@pytest.fixture
def recognizer() -> RecordingRecognizer:
    return RecordingRecognizer()


def _worker(logs: list[dict], load=None, **kwargs) -> Worker:
    return Worker(
        load or RecordingRecognizer, SHA, "whisper-small-en", decode=read_wav, log=logs.append, **kwargs
    )


@pytest.fixture
def ready(logs, recognizer) -> Worker:
    worker = _worker(logs, lambda: recognizer)
    worker.load()
    return worker


def _body(audio: bytes | None = None, /, **overrides) -> dict:
    clip = wav(tone(2.0)) if audio is None else audio
    body = {"page_index": 3, "page_text": PAGE_TEXT, "audio_wav_base64": base64.b64encode(clip).decode()}
    return body | overrides


def _post(worker: Worker, body: object) -> tuple[int, dict]:
    response = worker.handle("POST", ROUTE_SCORE, json.dumps(body).encode())
    return response.status, response.body


# --- health and readiness -------------------------------------------------------------------------


def test_while_the_weights_load_the_worker_is_alive_but_not_ready(logs):
    worker = _worker(logs)

    assert worker.handle("GET", "/health").status == 200
    assert worker.handle("GET", "/ready").status == 503
    assert worker.handle("GET", "/ready").body == {"status": "loading"}
    assert _post(worker, _body())[0] == 503


def test_once_loaded_ready_names_the_exact_configuration(ready):
    response = ready.handle("GET", "/ready")

    assert response.status == 200
    assert response.body == {
        "status": "ready",
        "model_config_sha256": SHA,
        "name": "whisper-small-en",
        "device": None,  # the fake has no device
    }


def test_loading_warms_the_recogniser_so_the_weights_are_in_memory_before_ready(ready, recognizer):
    assert recognizer.calls == [(SAMPLE_RATE // 2, None)]


def test_weights_that_fail_to_load_fail_liveness_so_cloud_run_replaces_the_instance(logs):
    def broken() -> SpeechRecognizer:
        raise OSError("snapshot missing from /models/weights")

    worker = _worker(logs, broken)
    worker.load()

    assert worker.handle("GET", "/health").status == 503
    assert worker.handle("GET", "/ready").body == {"status": "failed"}
    assert _post(worker, _body())[0] == 503
    assert [record["error"] for record in logs if "error" in record] == ["OSError"]


def test_a_bug_in_loading_is_raised_but_still_fails_liveness(logs):
    def buggy() -> SpeechRecognizer:
        raise KeyError("model.encoder")

    worker = _worker(logs, buggy)
    with pytest.raises(KeyError):
        worker.load()

    assert worker.handle("GET", "/health").status == 503
    assert logs[0]["error"] == "KeyError"


def test_start_loads_in_the_background(logs):
    worker = _worker(logs)

    worker.start().join(timeout=5)

    assert worker.state == "ready"


def test_probes_are_not_logged_even_while_they_answer_503(logs, ready):
    loading = _worker(logs)
    before = len(logs)
    for worker in (ready, loading):
        worker.handle("GET", "/health")
        worker.handle("GET", "/ready")

    assert len(logs) == before


# --- scoring a clip --------------------------------------------------------------------------------


def test_a_clip_comes_back_as_misread_words_and_never_the_heard_words(ready, recognizer):
    status, body = _post(ready, _body())

    assert status == 200
    assert body["page_index"] == 3
    assert body["misread_words"] == ["dragon"]
    assert body["model_config_sha256"] == SHA
    assert {"expected": "dragon", "status": "misread"} in body["words"]
    assert all(set(word) == {"expected", "status"} for word in body["words"])
    assert "wagon" not in json.dumps(body), "the heard word must not leave the worker"
    assert set(body) == {"page_index", "misread_words", "words", "model_config_sha256"}
    assert recognizer.calls[-1] == (2 * SAMPLE_RATE, PAGE_TEXT), "the page goes as the prompt"


def test_skipped_and_inserted_words_are_reported_by_status_only(logs):
    worker = _worker(logs, lambda: FakeSpeechRecognizer("ziggy the um dragon flew over"))
    worker.load()

    status, body = _post(worker, _body())

    assert status == 200
    assert body["misread_words"] == ["the", "hill"]
    assert {"expected": None, "status": "inserted"} in body["words"]
    assert "um" not in json.dumps(body)


def test_a_stereo_clip_is_refused_unless_the_decoder_mixed_it(ready):
    stereo = np.stack([tone(1.0), tone(1.0)], axis=1).reshape(-1)

    status, body = _post(ready, _body(wav(stereo, channels=2)))

    assert status == 422
    assert body == {"error": "the audio must be mono"}


def test_a_recogniser_failure_is_a_generic_500_that_logs_only_the_type(logs):
    worker = _worker(logs, ExplodingRecognizer)
    worker.load()

    status, body = _post(worker, _body())

    assert status == 500
    assert body == {"error": "the reading could not be scored"}
    assert logs[-1]["error"] == "RuntimeError"
    assert logs[-1]["severity"] == "ERROR"
    assert "Ziggy" not in json.dumps(logs)


def test_running_out_of_memory_while_decoding_is_a_generic_500_with_a_request_line(logs):
    def exhausted(data: bytes) -> np.ndarray:
        raise MemoryError

    worker = Worker(RecordingRecognizer, SHA, "whisper-small-en", decode=exhausted, log=logs.append)
    worker.load()

    status, body = _post(worker, _body())

    assert status == 500
    assert body == {"error": "the reading could not be scored"}
    assert logs[-1]["message"] == "request" and logs[-1]["error"] == "MemoryError"
    assert logs[-1]["severity"] == "ERROR"


def test_running_out_of_memory_while_scoring_is_a_generic_500_with_a_request_line(logs):
    class Exhausted(ExplodingRecognizer):
        def transcribe(self, samples, sample_rate=SAMPLE_RATE, prompt=None):
            if self.warm:
                raise MemoryError
            return super().transcribe(samples, sample_rate, prompt)

    worker = _worker(logs, Exhausted)
    worker.load()

    status, body = _post(worker, _body())

    assert status == 500
    assert body == {"error": "the reading could not be scored"}
    assert logs[-1]["message"] == "request" and logs[-1]["error"] == "MemoryError"


# --- the real decoder (needs soundfile, from the speech-serve extra) ---------------------------------


def _wav_at(rate: int, frames: int) -> bytes:
    """A silent 16-bit WAV whose header declares `rate`; the standard library writes any rate."""
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as out:
        out.setnchannels(1)
        out.setsampwidth(2)
        out.setframerate(rate)
        out.writeframes(b"\0\0" * frames)
    return buffer.getvalue()


def test_a_tiny_clip_claiming_a_huge_sample_rate_is_refused_before_it_is_resampled(logs, monkeypatch):
    """#113-F1: 2,000 frames at 1,000,003 Hz took 3.8 s and 1 GiB to resample before the check."""
    import time

    pytest.importorskip("soundfile")
    from primer.speech import data
    from primer.speech.worker import decode_clip

    def never(*args, **kwargs):
        raise AssertionError("the clip was resampled")

    monkeypatch.setattr(data, "resample", never)
    clip = _wav_at(1_000_003, 2_000)
    started = time.perf_counter()
    with pytest.raises(AudioError, match="sample rate must be between 8000 and 48000 Hz"):
        decode_clip(clip)
    assert time.perf_counter() - started < 0.5

    worker = Worker(RecordingRecognizer, SHA, "whisper-small-en", decode=decode_clip, log=logs.append)
    worker.load()
    status, body = _post(worker, _body(clip))
    assert status == 422
    assert "sample rate" in body["error"]


@pytest.mark.parametrize("rate", [7_999, 48_001])
def test_a_sample_rate_just_outside_the_range_is_refused(rate):
    pytest.importorskip("soundfile")
    from primer.speech.worker import decode_clip

    with pytest.raises(AudioError, match="sample rate"):
        decode_clip(_wav_at(rate, 2_000))


def test_a_sixteen_kilohertz_wav_decodes_to_mono_float32_samples():
    pytest.importorskip("soundfile")
    from primer.speech.worker import decode_clip

    samples = decode_clip(wav(tone(2.0)))

    assert samples.dtype == np.float32 and samples.ndim == 1
    assert len(samples) == 2 * SAMPLE_RATE
    assert np.allclose(samples, tone(2.0), atol=1e-3)


def test_a_forty_eight_kilohertz_wav_is_resampled_to_sixteen():
    pytest.importorskip("soundfile")
    from primer.speech.worker import decode_clip

    assert len(decode_clip(_wav_at(48_000, 48_000))) == SAMPLE_RATE


# --- refusals --------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"page_index": True}, "page_index must be an integer"),
        ({"page_index": -1}, "page_index must be between"),
        ({"page_index": 32}, "page_index must be between"),
        ({"page_text": "   "}, "page_text must be a non-empty string"),
        ({"page_text": "!?!"}, "page_text has no words"),
        ({"page_text": "a " * 1001}, "page_text is longer than 2000"),
        ({"audio_wav_base64": 7}, "audio_wav_base64 must be a non-empty string"),
        ({"audio_ref": "gs://x/a.wav"}, "the body has fields the worker does not take"),
    ],
)
def test_a_malformed_request_is_refused_with_a_reason(overrides, message):
    with pytest.raises(RequestError, match=message) as refused:
        ScoreRequest.from_json(_body(**overrides))

    assert refused.value.status == 422


@pytest.mark.parametrize("field", ["page_index", "page_text", "audio_wav_base64"])
def test_a_missing_field_is_a_422(ready, field):
    body = _body()
    del body[field]

    status, answer = _post(ready, body)

    assert status == 422
    assert field in answer["error"]


def test_a_refusal_never_repeats_what_the_caller_sent(ready):
    status, body = _post(ready, _body(maya_secret_note="x"))

    assert status == 422
    assert "maya_secret_note" not in body["error"]


@pytest.mark.parametrize(
    "body",
    [b"{not json", b"[1, 2]", b'{"page_text": "\xff\xfe"}', b"[" * 15000],
    ids=["not-json", "not-an-object", "not-utf-8", "deep-nesting"],
)
def test_a_body_that_is_not_a_json_object_is_a_400(ready, body):
    assert ready.handle("POST", ROUTE_SCORE, body).status == 400


def test_audio_that_is_not_base64_is_a_400(ready):
    status, body = _post(ready, _body(audio_wav_base64="not base64 at all!"))

    assert status == 400
    assert body == {"error": "audio_wav_base64 is not valid base64"}


def test_audio_that_is_not_a_wav_file_is_a_422(ready):
    status, body = _post(ready, _body(b"RIFF but not really a wave file"))

    assert status == 422
    assert body == {"error": "the audio is not a readable WAV or FLAC file"}


def test_a_clip_longer_than_thirty_seconds_is_a_422(ready, recognizer):
    clip = wav(tone(31.0))
    assert len(clip) <= MAX_AUDIO_BYTES, "under the byte cap, so the duration is what refuses it"

    status, body = _post(ready, _body(clip))

    assert status == 422
    assert body == {"error": "the audio is longer than 30 seconds"}
    assert len(recognizer.calls) == 1, "only the warm-up: the long clip never reached the model"


def test_an_empty_clip_is_a_422(ready):
    assert _post(ready, _body(wav(np.zeros(0, dtype=np.float32))))[0] == 422


def test_audio_over_the_byte_cap_is_a_413(ready):
    status, body = _post(ready, _body(b"\0" * (MAX_AUDIO_BYTES + 1)))

    assert status == 413
    assert "larger than" in body["error"]


def test_an_oversized_body_is_refused_by_its_declared_length(ready):
    assert ready.handle("POST", ROUTE_SCORE, length=MAX_BODY_BYTES + 1).status == 413


def test_the_largest_clip_fits_the_body_cap():
    body = json.dumps(_body(b"\0" * MAX_AUDIO_BYTES, page_text="é" * 2000))

    assert len(body.encode()) <= MAX_BODY_BYTES


@pytest.mark.parametrize(
    ("method", "path", "status"),
    [("GET", ROUTE_SCORE, 405), ("POST", "/health", 405), ("GET", "/v1/readings", 404)],
)
def test_wrong_methods_and_routes(ready, method, path, status):
    assert ready.handle(method, path).status == status


def test_health_routes_avoid_the_paths_cloud_run_reserves(ready):
    """Cloud Run's frontend answers paths ending in "z" itself (``/healthz`` got its 404 on 6 Dec)."""
    assert ready.handle("GET", "/health").status == 200
    assert ready.handle("GET", "/ready").status == 200
    assert ready.handle("GET", "/healthz").status == 404
    assert ready.handle("GET", "/readyz").status == 404


# --- logging ---------------------------------------------------------------------------------------


def test_a_scored_request_logs_counts_for_the_drift_monitor_and_no_words(ready, logs):
    _post(ready, _body())

    record = logs[-1]
    assert record["severity"] == "INFO"
    assert record["route"] == ROUTE_SCORE
    assert record["status"] == 200
    assert isinstance(record["latency_ms"], int)
    assert record["model_config"] == SHA[:12]
    assert record["audio_s"] == 2.0
    assert record["page_words"] == 7
    assert record["heard_words"] == 7
    assert record["heard_to_page_ratio"] == 1.0
    assert record["misread_count"] == 1
    assert record["misread_rate"] == round(1 / 7, 4)
    assert record["runaway"] is False
    logged = json.dumps(logs)
    for word in {*PAGE_TEXT.lower().strip(".").split(), *HEARD.split()} - {"the"}:
        assert word not in logged, f"{word!r} reached the log"
    assert _body()["audio_wav_base64"][:40] not in logged


def test_a_recogniser_that_loops_is_flagged_as_a_runaway(logs):
    worker = _worker(logs, lambda: FakeSpeechRecognizer("ziggy " + "ni " * 40))
    worker.load()

    _post(worker, _body())

    assert logs[-1]["runaway"] is True
    assert logs[-1]["heard_words"] == 41
    assert "ni" not in [value for value in logs[-1].values() if isinstance(value, str)]


def test_a_refused_request_is_logged_without_counts(ready, logs):
    _post(ready, _body(page_index=-1))

    assert logs[-1]["status"] == 422
    assert "page_words" not in logs[-1]


# --- building from recognizer.json ----------------------------------------------------------------


def test_the_production_worker_is_versioned_by_the_config_files_bytes(tmp_path, monkeypatch):
    from primer.speech import model

    config = tmp_path / "recognizer.json"
    config.write_text(
        json.dumps({"name": "whisper-small-en", "family": "whisper", "checkpoint": "openai/whisper-small.en"})
    )
    built = []
    monkeypatch.setattr(model, "build", lambda settings, weights: built.append((settings, weights)) or "r")

    worker = build_worker(config, tmp_path / "weights")

    assert worker.config_sha256 == config_sha256(config.read_bytes())
    assert worker.name == "whisper-small-en"
    assert built == [], "nothing is built until the background load"
    assert worker._load() == "r"
    [(settings, weights)] = built
    assert settings.checkpoint == "openai/whisper-small.en", "the Hub id stays: it decides the language flags"
    assert weights == str(tmp_path / "weights")


def test_a_local_snapshot_replaces_where_the_weights_are_read_from_and_nothing_else():
    from primer.speech.model import RecognizerConfig, _source, build

    config = RecognizerConfig("w", "whisper", "openai/whisper-tiny.en", revision="abc123")

    assert _source(config, None) == {
        "pretrained_model_name_or_path": "openai/whisper-tiny.en",
        "revision": "abc123",
    }
    assert _source(config, "/models/weights") == {"pretrained_model_name_or_path": "/models/weights"}
    recognizer = build(config, "/models/weights")
    assert recognizer.weights_dir == "/models/weights" and recognizer.device is None
    assert recognizer._loaded is None, "building loads nothing"


def test_main_refuses_a_missing_config_or_weights_dir(tmp_path):
    from primer.speech.worker import main

    with pytest.raises(SystemExit):
        main(["--config", str(tmp_path / "missing.json")])
    config = tmp_path / "recognizer.json"
    config.write_text(json.dumps({"name": "w", "family": "whisper", "checkpoint": "openai/whisper-tiny.en"}))
    with pytest.raises(SystemExit):
        main(["--config", str(config), "--model-dir", str(tmp_path / "nowhere")])
    config.write_text(json.dumps({"name": "w", "family": "whisper", "checkpoint": "x", "speed": 2}))
    with pytest.raises(SystemExit):
        main(["--config", str(config)])


# --- the package manifest (#113-F2) ----------------------------------------------------------------

WEIGHTS = {
    "weights/config.json": b'{"model_type": "whisper"}',
    "weights/preprocessor_config.json": b'{"sampling_rate": 16000}',
    "weights/model.safetensors": b"not real weights, but bytes to hash",
    "weights/tokenizer.json": b"{}",
}
RECOGNIZER = {"name": "whisper-small-en", "family": "whisper", "checkpoint": "openai/whisper-small.en"}


def _package(root, *, files=WEIGHTS, config_sha=None) -> tuple:
    """A package with fake weights: recognizer.json, weights/ and a manifest that matches them."""
    from primer.speech.manifest import sha256_file

    config = root / "recognizer.json"
    config.write_text(json.dumps(RECOGNIZER))
    for name, data in files.items():
        (root / name).parent.mkdir(parents=True, exist_ok=True)
        (root / name).write_bytes(data)
    manifest = root / "manifest.json"
    listed = {name: {"sha256": sha256_file(root / name), "bytes": len(data)} for name, data in files.items()}
    manifest.write_text(
        json.dumps(
            {
                "model_config_sha256": config_sha or config_sha256(config.read_bytes()),
                "checkpoint": RECOGNIZER["checkpoint"],
                "revision": "abc123",
                "files": listed,
            }
        )
    )
    return config, manifest


@pytest.fixture
def fake_build(monkeypatch):
    from primer.speech import model

    built: list[str | None] = []

    def build(settings, weights):
        built.append(weights)
        return FakeSpeechRecognizer(HEARD)

    monkeypatch.setattr(model, "build", build)
    return built


def _loaded(config, manifest=None, expect=None, logs=None):
    worker = build_worker(config, config.parent / "weights", manifest=manifest, expect_config_sha256=expect)
    if logs is not None:
        worker._log = logs.append
    worker.load()
    return worker


def test_a_package_that_matches_its_manifest_becomes_ready(tmp_path, fake_build, logs):
    config, manifest = _package(tmp_path)

    worker = _loaded(config, manifest, expect=config_sha256(config.read_bytes()), logs=logs)

    assert worker.handle("GET", "/ready").status == 200
    assert fake_build == [str(tmp_path / "weights")]


def test_a_changed_weights_file_fails_the_load_before_the_model_loads(tmp_path, fake_build, logs):
    config, manifest = _package(tmp_path)
    weights = tmp_path / "weights" / "model.safetensors"
    weights.write_bytes(weights.read_bytes().upper())  # same size, other bytes

    worker = _loaded(config, manifest, logs=logs)

    assert worker.handle("GET", "/ready").body == {"status": "failed"}
    assert worker.handle("GET", "/ready").status == 503
    assert worker.handle("GET", "/health").status == 503
    assert fake_build == [], "the model was never loaded"
    assert logs == [
        {
            "severity": "ERROR",
            "message": "weights failed to load",
            "error": "ManifestError",
            "reason": "weights/model.safetensors does not match its SHA-256 in the manifest",
        }
    ]


def test_a_manifest_written_for_another_config_fails_the_load(tmp_path, fake_build, logs):
    config, manifest = _package(tmp_path, config_sha="ab" * 32)

    worker = _loaded(config, manifest, logs=logs)

    assert worker.handle("GET", "/ready").status == 503
    assert worker.handle("GET", "/health").status == 503
    assert logs[-1]["error"] == "ManifestError" and "different recognizer.json" in logs[-1]["reason"]
    assert fake_build == []


def test_a_config_other_than_the_expected_one_fails_the_load(tmp_path, fake_build, logs):
    config, _ = _package(tmp_path)

    worker = _loaded(config, expect="ab" * 32, logs=logs)

    assert worker.handle("GET", "/ready").body == {"status": "failed"}
    assert worker.handle("GET", "/health").status == 503
    assert logs[-1]["error"] == "ConfigMismatch"
    assert fake_build == []


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (lambda m: m["files"].pop("weights/model.safetensors"), "does not list weights/model.safetensors"),
        (lambda m: m["files"]["weights/config.json"].update(bytes=1), "not the size"),
        (lambda m: m["files"].update({"weights/gone.bin": {"sha256": "0" * 64, "bytes": 1}}), "missing"),
        (
            lambda m: m["files"].update({"weights/../recognizer.json": {"sha256": "0" * 64, "bytes": 1}}),
            "under",
        ),
        (lambda m: m["files"]["weights/config.json"].update(sha256="short"), "no SHA-256"),
    ],
)
def test_the_manifest_refuses_a_package_that_is_not_the_one_it_lists(tmp_path, change, message):
    from primer.speech.manifest import ManifestError, verify

    config, manifest = _package(tmp_path)
    data = json.loads(manifest.read_text())
    change(data)
    manifest.write_text(json.dumps(data))

    with pytest.raises(ManifestError, match=message):
        verify(tmp_path, config_sha256(config.read_bytes()))


def test_a_file_added_under_weights_after_packaging_fails_the_load(tmp_path, fake_build, logs):
    """#113-F10: model.build would read an unlisted file (here a generation config), so it must not pass."""
    config, manifest = _package(tmp_path)
    (tmp_path / "weights" / "generation_config.json").write_text("{}")

    worker = _loaded(config, manifest, logs=logs)

    assert worker.handle("GET", "/ready").status == 503
    assert logs[-1]["reason"] == "weights/ holds files manifest.json does not list: weights/generation_config.json"
    assert fake_build == []


def test_the_manifest_named_by_the_flag_is_the_one_checked(tmp_path, fake_build, logs):
    """#113-F10: --manifest names a file; a manifest.json beside it must not be read instead."""
    config, manifest = _package(tmp_path)
    named = tmp_path / "release-manifest.json"
    named.write_text(manifest.read_text())
    manifest.write_text("{}")  # the default name now holds nothing usable

    worker = _loaded(config, named, logs=logs)

    assert worker.handle("GET", "/ready").status == 200


def test_a_refused_manifest_is_named_in_the_reason_by_the_file_that_was_read(tmp_path, fake_build, logs):
    """#113-F11: with --manifest release-manifest.json, the reason must not name manifest.json."""
    config, manifest = _package(tmp_path, config_sha="ab" * 32)
    named = tmp_path / "release-manifest.json"
    named.write_text(manifest.read_text())
    manifest.unlink()

    worker = _loaded(config, named, logs=logs)

    assert worker.handle("GET", "/ready").status == 503
    assert logs[-1]["reason"] == "release-manifest.json was written for a different recognizer.json"
    assert fake_build == []


def test_main_refuses_a_manifest_that_does_not_cover_the_weights_it_would_read(tmp_path, monkeypatch):
    from primer.speech import worker
    from primer.speech.worker import main

    def never(*args, **kwargs):
        raise AssertionError("the server started")

    monkeypatch.setattr(worker, "make_server", never)
    config, manifest = _package(tmp_path)
    elsewhere = tmp_path / "other"
    elsewhere.mkdir()
    for model_dir in ([], ["--model-dir", str(elsewhere)]):
        with pytest.raises(SystemExit):
            main(["--config", str(config), "--manifest", str(manifest), *model_dir])


# --- the HTTP server -------------------------------------------------------------------------------


@pytest.fixture
def serving(ready):
    server = make_server(ready, "127.0.0.1", 0)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_address[1]}"
    finally:
        server.shutdown()
        server.server_close()


def test_the_http_server_serves_the_same_routes(serving):
    with urllib.request.urlopen(f"{serving}/health", timeout=5) as response:
        assert json.load(response) == {"status": "ok"}

    request = urllib.request.Request(
        f"{serving}{ROUTE_SCORE}",
        data=json.dumps(_body()).encode(),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(request, timeout=5) as response:
        assert json.load(response)["misread_words"] == ["dragon"]

    oversized = urllib.request.Request(
        f"{serving}{ROUTE_SCORE}", data=b"x" * (MAX_BODY_BYTES + 1), method="POST"
    )
    with pytest.raises(urllib.error.HTTPError) as refused:
        urllib.request.urlopen(oversized, timeout=5)
    assert refused.value.code == 413


class ModelBug(Exception):
    """Not one of the worker's SCORING_ERRORS: a bug nobody anticipated."""


class BuggyRecognizer(ExplodingRecognizer):
    def transcribe(self, samples, sample_rate=SAMPLE_RATE, prompt=None):
        try:
            return super().transcribe(samples, sample_rate, prompt)
        except RuntimeError:
            raise ModelBug(f"a bug while reading {prompt}") from None


def test_a_bug_outside_the_scoring_errors_is_logged_by_type_and_never_printed(logs, capsys):
    """The server's default handle_error prints the traceback, whose message could hold the page."""
    worker = _worker(logs, BuggyRecognizer)
    worker.load()
    server = make_server(worker, "127.0.0.1", 0)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    request = urllib.request.Request(
        f"http://127.0.0.1:{server.server_address[1]}{ROUTE_SCORE}", data=json.dumps(_body()).encode()
    )
    try:
        with pytest.raises((urllib.error.URLError, ConnectionError)):
            urllib.request.urlopen(request, timeout=5)
    finally:
        server.shutdown()
        server.server_close()

    assert {"severity": "ERROR", "message": "unhandled error", "error": "ModelBug"} in logs
    captured = capsys.readouterr()
    assert "Ziggy" not in captured.out + captured.err + json.dumps(logs)


def test_a_caller_that_never_sends_its_body_is_cut_off(ready):
    import socket
    import time

    server = make_server(ready, "127.0.0.1", 0, socket_timeout=0.5)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        with socket.create_connection(server.server_address, timeout=5) as client:
            client.sendall(f"POST {ROUTE_SCORE} HTTP/1.1\r\nHost: x\r\nContent-Length: 1000\r\n\r\n".encode())
            started = time.monotonic()
            try:
                client.recv(1024)
            except ConnectionResetError:
                pass
            assert time.monotonic() - started < 4, "the handler waited for a body that never came"
    finally:
        server.shutdown()
        server.server_close()
