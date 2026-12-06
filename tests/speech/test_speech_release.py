"""The read-aloud smoke client: what it sends, what it checks, and that it never reaches the network.

The worker it talks to is a real loopback server around a ``FakeSpeechRecognizer``; the token is
injected, so no gcloud runs.
"""

import base64
import io
import json
import threading
import types
import wave

import numpy as np
import pytest

from primer.speech import release
from primer.speech.interface import SAMPLE_RATE, FakeSpeechRecognizer
from primer.speech.worker import AudioError, Worker, make_server

SHA = "5eed" + "0" * 60


def read_wav(data: bytes) -> np.ndarray:
    try:
        with wave.open(io.BytesIO(data), "rb") as clip:
            frames = np.frombuffer(clip.readframes(clip.getnframes()), dtype="<i2")
    except (wave.Error, EOFError):
        raise AudioError("the audio is not a readable WAV or FLAC file") from None
    return frames.astype(np.float32) / 32767


@pytest.fixture
def worker_url():
    # A tone has no words in it; the fake hears nothing, so every page word comes back skipped.
    worker = Worker(FakeSpeechRecognizer, SHA, "fake", decode=read_wav, log=lambda record: None)
    worker.load()
    server = make_server(worker, "127.0.0.1", 0)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_address[1]}"
    finally:
        server.shutdown()
        server.server_close()


def test_the_smoke_passes_against_a_local_worker(worker_url, capsys):
    audiences = []

    def token(audience: str) -> str:
        audiences.append(audience)
        return "synthetic-token"

    code = release.main(["--url", worker_url, "--expect-sha", SHA, "--allow-http"], token=token)

    out = capsys.readouterr().out
    assert code == 0
    assert out.strip().endswith("SMOKE_RESULT: PASS")
    assert json.loads(out.splitlines()[0])["page_words"] == 7
    assert audiences == [worker_url], "the token's audience is the worker's own origin"


def test_the_smoke_fails_when_the_worker_serves_another_model(worker_url, capsys):
    code = release.main(["--url", worker_url, "--expect-sha", "f" * 64, "--allow-http"], token=lambda _: "t")

    out = capsys.readouterr().out
    assert code == 1
    assert out.strip().endswith("SMOKE_RESULT: FAIL")
    assert "model_config_sha256" in out


def test_the_smoke_fails_when_the_worker_is_still_loading(capsys):
    worker = Worker(FakeSpeechRecognizer, SHA, "fake", decode=read_wav, log=lambda record: None)
    server = make_server(worker, "127.0.0.1", 0)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        url = f"http://127.0.0.1:{server.server_address[1]}"
        code = release.main(["--url", url, "--expect-sha", SHA, "--allow-http"], token=lambda _: "t")
    finally:
        server.shutdown()
        server.server_close()

    assert code == 1
    assert "/readyz answered 503" in capsys.readouterr().out


@pytest.mark.parametrize(
    ("url", "allow_http"),
    [
        ("http://worker.example", False),
        ("http://worker.example", True),  # plain HTTP only to this machine
        ("https://worker.example/v1", False),
        ("https://user:pw@worker.example", False),
        ("https://worker.example?x=1", False),
    ],
)
def test_the_token_goes_only_to_an_https_origin(url, allow_http):
    with pytest.raises(ValueError):
        release.check_origin(url, allow_http=allow_http)


def test_an_https_origin_is_accepted():
    assert release.check_origin("https://yip-asr-abc.a.run.app/") == "https://yip-asr-abc.a.run.app"


def test_the_smoke_never_sends_the_token_to_a_bad_origin(capsys):
    def token(audience: str) -> str:
        raise AssertionError("a token was requested for a refused URL")

    assert release.main(["--url", "http://worker.example", "--expect-sha", SHA], token=token) == 1
    assert "SMOKE_RESULT: FAIL" in capsys.readouterr().out


def test_the_synthetic_clip_is_a_short_mono_tone():
    with wave.open(io.BytesIO(release.tone_wav()), "rb") as clip:
        assert (clip.getnchannels(), clip.getframerate(), clip.getnframes()) == (1, SAMPLE_RATE, SAMPLE_RATE)


def _score(**overrides) -> dict:
    words = [{"expected": w, "status": "skipped"} for w in release.SMOKE_PAGE.lower().strip(".").split()]
    return {"page_index": 0, "misread_words": [], "words": words, "model_config_sha256": SHA} | overrides


@pytest.mark.parametrize(
    "score",
    [
        _score(model_config_sha256="other"),
        _score(page_index=1),
        _score(words=[{"expected": "the", "heard": "the", "status": "correct"}]),
        _score(words=[{"expected": "the", "status": "great"}]),
        _score(words=[]),
        _score(misread_words=None),
    ],
    ids=["other-model", "other-page", "heard-leaks", "unknown-status", "missing-words", "no-misreads"],
)
def test_a_malformed_score_fails_the_smoke(score):
    with pytest.raises(release.SmokeFailure):
        release.verify_score({"model_config_sha256": SHA}, score, SHA)


def test_the_readiness_hash_is_checked_as_well_as_the_scores():
    with pytest.raises(release.SmokeFailure, match="readiness"):
        release.verify_score({"model_config_sha256": "other"}, _score(), SHA)


def test_the_request_sends_a_tone_and_the_synthetic_page_with_the_token():
    sent = []

    class Answer(io.BytesIO):
        status = 200

    def opener(request, *, timeout):
        sent.append(request)
        if request.full_url.endswith("/readyz"):
            return Answer(json.dumps({"model_config_sha256": SHA}).encode())
        if request.data:
            return Answer(json.dumps(_score()).encode())
        return Answer(b'{"status": "ok"}')

    result = release.smoke("https://worker.example", "tok", SHA, opener=opener)

    assert result["result"] == "PASS"
    assert [r.full_url for r in sent] == [
        "https://worker.example/healthz",
        "https://worker.example/readyz",
        "https://worker.example/v1/readings:score",
    ]
    assert all(r.get_header("Authorization") == "Bearer tok" for r in sent)
    body = json.loads(sent[-1].data)
    assert body["page_text"] == release.SMOKE_PAGE
    assert base64.b64decode(body["audio_wav_base64"]) == release.tone_wav()


# ------------------------------------------------------------------------------- smoke identity


def test_the_smoke_token_falls_back_to_a_persons_plain_identity_token():
    calls = []

    def run(command, **kwargs):
        calls.append(command[3:])
        refused = any(arg.startswith("--audiences") for arg in command)
        return types.SimpleNamespace(returncode=1 if refused else 0, stdout="" if refused else "tok\n")

    assert release.gcloud_identity_token("https://yip-asr.run.app", run=run) == "tok"
    assert calls == [["--audiences=https://yip-asr.run.app"], []]


def test_no_token_at_all_is_a_clear_failure():
    def run(command, **kwargs):
        return types.SimpleNamespace(returncode=1, stdout="")

    with pytest.raises(ValueError, match="sign in"):
        release.gcloud_identity_token("https://yip-asr.run.app", run=run)
