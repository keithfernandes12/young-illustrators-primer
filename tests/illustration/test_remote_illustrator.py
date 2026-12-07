"""The gateway's Illustrator adapter uses the page worker and an explicit book scorer."""

import io
import json

import pytest

from primer.illustration.client import PageClient, RemoteIllustrator
from primer.illustration.interface import Illustrator


def test_tagged_canary_mints_a_token_for_the_canonical_service_audience():
    audiences = []

    def token(audience):
        audiences.append(audience)
        return "synthetic-token"

    def send(request, *, timeout):
        assert request.full_url == "https://canary---worker.example/v1/pages:illustrate"
        return io.BytesIO(
            json.dumps(
                {
                    "model": {"config_sha256": "selected"},
                    "illustration": {
                        "page_index": 0,
                        "image_ref": "gs://synthetic/page.png",
                        "alt_text": "house",
                        "conditioned_on_sketch": True,
                    },
                }
            ).encode()
        )

    client = PageClient(
        "https://canary---worker.example",
        "selected",
        audience="https://worker.example",
        token=token,
        transport=send,
    )
    client.illustrate(0, "A house", "crayon", drawing_ref="gs://synthetic/sketch.png")
    assert audiences == ["https://worker.example"]
    with pytest.raises(ValueError, match="audience"):
        PageClient("https://worker.example", "selected", audience="https://other.example/path")


def test_remote_illustrator_completes_the_book_contract_without_sending_raw_sketch_or_embeddings():
    from primer.drawing.interface import FakeDrawingRecognizer
    from primer.readability.interface import FakeReadabilityScorer
    from primer.safety.interface import FakeSafetyClassifier
    from primer.serving.book import build_book
    from primer.speech.interface import FakeSpeechSynthesizer
    from primer.story.interface import FakeStoryWriter, StoryRequest

    sent = []
    scored = []

    def send(request, *, timeout):
        payload = json.loads(request.data)
        sent.append(payload)
        index = payload["page_index"]
        return io.BytesIO(
            json.dumps(
                {
                    "model": {"config_sha256": "selected"},
                    "illustration": {
                        "page_index": index,
                        "image_ref": f"gs://synthetic/page-{index}.png",
                        "alt_text": "A house",
                        "conditioned_on_sketch": True,
                    },
                }
            ).encode()
        )

    def consistency(pages, characters):
        scored.append((pages, characters))
        return 0.73

    remote = RemoteIllustrator(
        PageClient("https://worker.example", "selected", token=lambda _: "fake", transport=send),
        consistency=consistency,
    )
    assert isinstance(remote, Illustrator)
    book = build_book(
        request=StoryRequest(prompt="A house", age=5, target_words=("house",)),
        drawing=b"synthetic sketch",
        drawing_ref="gs://synthetic/sketch.png",
        recognizer=FakeDrawingRecognizer(label="house"),
        writer=FakeStoryWriter(pages=3),
        scorer=FakeReadabilityScorer(),
        classifier=FakeSafetyClassifier(),
        synthesizer=FakeSpeechSynthesizer(),
        illustrator=remote,
    )
    assert book.complete and book.consistency == 0.73
    assert [p["page_index"] for p in sent] == [0, 1, 2]
    assert all(p["drawing_ref"] == "gs://synthetic/sketch.png" for p in sent)
    assert all(set(p) == {"page_index", "page_text", "style", "subject", "drawing_ref"} for p in sent)
    assert len(scored) == 1
    assert tuple(scored[0][0]) == book.illustrations
    assert scored[0][1][0].label == "house"


def test_remote_illustrator_requires_a_durable_upload_before_any_request():
    calls = []

    def send(*args, **kwargs):
        calls.append(args)
        raise AssertionError("invalid upload must be refused before transport")

    remote = RemoteIllustrator(
        PageClient("https://worker.example", "selected", transport=send),
        consistency=lambda pages, characters: 0.0,
    )
    for ref in (None, "", "file:///tmp/local.png", "https://example.com/sketch.png"):
        with pytest.raises(ValueError, match="gs://"):
            remote.illustrate(0, "house", "crayon", drawing_ref=ref, sketch=b"synthetic")
    assert calls == []
