"""`IllustratorModel.consistency()` runs the stage 6 scorer on a finished book (KAN-105).

The books are `synthetic_books` (PR #20): rendered pages and references whose right answer is known
by construction. Two embedders:

- ``RecordingEmbedder`` -- what reached the scorer, for the plumbing (which references, page order,
  one batch per book). It cannot tell Pip from Zog.
- ``CharacterEmbedder`` -- decodes the PNG and measures how much of each character's colours it shows,
  so the verdicts depend on the characters, not on compressed bytes. A stand-in for CLIP that needs
  no weights and no network; the real embedder is exercised in `tests/models/test_consistency.py`
  and by the smoke run recorded in `docs/plans/character-consistency.md`.
"""

import io

import numpy as np
import pytest
from PIL import Image

from primer.illustration.consistency import ConsistencyScorer, FakeEmbedder, embedders
from primer.illustration.model import IllustratorModel

THRESHOLD = 0.9


class RecordingEmbedder(FakeEmbedder):
    """FakeEmbedder that also keeps every batch it was asked to embed."""

    def __init__(self) -> None:
        super().__init__()
        self.batches: list[list[bytes]] = []

    def embed(self, images):
        self.batches.append(list(images))
        return super().embed(images)


class CharacterEmbedder:
    """Share of the image in each character's body and accent colours: Pip red/orange, Zog blue/yellow."""

    name = "character-colours"

    def __init__(self, looks) -> None:
        self.colours = [colour for look in looks for colour in (look.body, look.accent)]

    def embed(self, images):
        rows = []
        for data in images:
            pixels = np.asarray(Image.open(io.BytesIO(data)).convert("RGB"), dtype=int)
            rows.append([float((np.abs(pixels - colour).sum(axis=2) < 30).mean()) for colour in self.colours])
        vectors = np.array(rows)
        norms = np.linalg.norm(vectors, axis=1, keepdims=True)
        return np.divide(vectors, norms, out=np.zeros_like(vectors), where=norms > 0)


def _model(tmp_path, embedder, threshold=THRESHOLD):
    return IllustratorModel(
        tmp_path / "out",
        pipeline=lambda request: None,
        scorer=ConsistencyScorer(embedder, threshold=threshold),
    )


@pytest.mark.parametrize(
    ("book", "verdict"), [("consistent", True), ("wrong_character", False), ("one_page_drifts", False),
                          ("two_characters", True)]
)
def test_each_judged_book_gets_the_verdict_it_was_built_for(synthetic_books, looks, tmp_path, book, verdict):
    case = synthetic_books[book]
    assert case.expect_pass is verdict  # the fixture and this test agree on the answer
    result = _model(tmp_path, CharacterEmbedder(looks)).consistency_result(
        case.illustrations, case.characters
    )
    assert result.consistent is verdict
    if case.weakest_page is not None:
        assert result.weakest_page == case.weakest_page


def test_the_wrong_character_fails_even_though_its_pages_agree(synthetic_books, looks, tmp_path):
    """The failure the metric exists for: perfect cohesion, wrong identity."""
    case = synthetic_books["wrong_character"]
    result = _model(tmp_path, CharacterEmbedder(looks)).consistency_result(
        case.illustrations, case.characters
    )
    assert result.cohesion is not None and result.cohesion > 0.99
    assert result.score < 0.5


@pytest.mark.parametrize("book", ["unapproved_reference", "no_reference"])
def test_a_book_without_an_approved_reference_is_not_judged(synthetic_books, tmp_path, book):
    case = synthetic_books[book]
    assert case.expect_pass is None
    embedder = RecordingEmbedder()
    model = _model(tmp_path, embedder)
    result = model.consistency_result(case.illustrations, case.characters)
    assert (result.score, result.consistent, result.cohesion) == (0.0, None, None)
    assert result.identity == (0.0,) * len(case.illustrations)
    assert result.judged is False
    # Adit's #111-F1: nothing was scored, so no page is "the one to regenerate".
    assert result.weakest_page is None
    assert model.consistency(case.illustrations, case.characters) == 0.0
    assert embedder.batches == []  # nothing is embedded, and no weights would load, for such a book


def test_only_approved_references_reach_the_scorer_in_one_batch_with_pages_in_order(
    synthetic_books, tmp_path
):
    case = synthetic_books["two_characters"]
    embedder = RecordingEmbedder()
    shuffled = list(reversed(case.illustrations))
    _model(tmp_path, embedder).consistency(shuffled, case.characters)
    assert len(embedder.batches) == 1
    references = [c.reference_image_ref for c in case.characters if c.has_approved_reference]
    expected = [_read(ref) for ref in references] + [_read(page.image_ref) for page in case.illustrations]
    assert embedder.batches[0] == expected


def test_an_unapproved_reference_alongside_an_approved_one_is_left_out(synthetic_books, tmp_path):
    approved = synthetic_books["consistent"].characters[0]
    unapproved = synthetic_books["unapproved_reference"].characters[0]
    pages = synthetic_books["consistent"].illustrations
    # The two renders are byte-identical (both Pip), so watch which refs are read, not what came back.
    read: list[str] = []

    def recording_reader(ref: str) -> bytes:
        read.append(ref)
        return _read(ref)

    embedder = RecordingEmbedder()
    model = IllustratorModel(
        tmp_path / "out",
        pipeline=lambda request: None,
        readers={"file": recording_reader},
        scorer=ConsistencyScorer(embedder),
    )
    model.consistency(pages, (unapproved, approved))
    assert unapproved.reference_image_ref not in read
    assert read == [approved.reference_image_ref] + [page.image_ref for page in pages]
    assert len(embedder.batches[0]) == 1 + len(pages)


def test_consistency_returns_the_results_score(synthetic_books, looks, tmp_path):
    case = synthetic_books["one_page_drifts"]
    model = _model(tmp_path, CharacterEmbedder(looks))
    assert model.consistency(case.illustrations, case.characters) == model.consistency_result(
        case.illustrations, case.characters).score


def test_without_a_scorer_the_model_uses_the_default_lazily(synthetic_books, tmp_path, monkeypatch):
    built = []

    def fake_default(**options):
        built.append(options)
        return ConsistencyScorer(RecordingEmbedder())

    monkeypatch.setattr(embedders, "default_scorer", fake_default)
    model = IllustratorModel(tmp_path / "out", pipeline=lambda request: None)
    case = synthetic_books["consistent"]
    model.consistency(case.illustrations, case.characters)
    model.consistency(case.illustrations, case.characters)
    assert len(built) == 1  # built on the first judged book, then reused


def test_default_scorer_reads_the_registered_file_when_configured(tmp_path, monkeypatch):
    import json

    monkeypatch.delenv(embedders.SCORER_ENV, raising=False)
    baseline = embedders.default_scorer()
    assert baseline.threshold is None
    assert (baseline.embedder.name, baseline.embedder.revision) == (
        "clip-vit-b32",
        embedders.BASELINE_SCORER["revision"],
    )

    registered = tmp_path / "scorer.json"
    registered.write_text(json.dumps({"embedder": "clip-vit-l14", "revision": "abc1234", "threshold": 0.93}))
    monkeypatch.setenv(embedders.SCORER_ENV, str(registered))
    scorer = embedders.default_scorer()
    assert (scorer.embedder.name, scorer.embedder.revision, scorer.threshold) == (
        "clip-vit-l14",
        "abc1234",
        0.93,
    )


def _read(ref: str) -> bytes:
    from urllib.parse import urlparse
    from urllib.request import url2pathname

    with open(url2pathname(urlparse(ref).path), "rb") as handle:
        return handle.read()


def test_consistency_logs_one_monitoring_record_per_book(synthetic_books, looks, tmp_path, capsys):
    """#111-F2: the record is written where the full result exists, not by build_book's float."""
    import json

    from primer.illustration.consistency.monitor import RECORD_MESSAGE

    model = _model(tmp_path, CharacterEmbedder(looks))
    judged, unjudged = synthetic_books["one_page_drifts"], synthetic_books["no_reference"]
    model.consistency(judged.illustrations, judged.characters)
    model.consistency(unjudged.illustrations, unjudged.characters)
    lines = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    assert [line["message"] for line in lines] == [RECORD_MESSAGE, RECORD_MESSAGE]
    assert (lines[0]["judged"], lines[0]["consistent"]) == (True, False)
    assert (lines[1]["judged"], lines[1]["score"]) == (False, 0.0)
    # Numbers only: nothing that names the child, the drawing or a page.
    assert all(
        set(line) == {"message", "score", "judged", "consistent", "pages", "weakest_identity"}
        for line in lines
    )
