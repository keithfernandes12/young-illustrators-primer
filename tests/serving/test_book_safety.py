"""Nothing is generated past a safety refusal, at any of the three checks.

"Regenerated, never shown" in `mvp-cloud-deploy` S4 is half superseded: the decision of 2026-11-14
in `story-generation-llm` ("it does not regenerate on ... safety, which serving already checks
after `write`") settled that there is no retry loop. "Never shown" stands, and these are its
tests. They assert on **calls not made**, because a refusal that still pays a GPU bill, or still
writes an audio file of the page we just judged unsafe, is not a refusal.
"""

from __future__ import annotations

import pytest

from primer.drawing.interface import FakeDrawingRecognizer
from primer.illustration.interface import FakeIllustrator
from primer.readability.interface import FakeReadabilityScorer
from primer.safety.interface import FakeSafetyClassifier, SafetyVerdict
from primer.serving.book import build_book
from primer.speech.interface import FakeSpeechSynthesizer
from primer.story.interface import FakeStoryWriter, StoryRequest

DRAWING_REF = "gs://yip-drawings/test/cat.png"


class _CountingIllustrator(FakeIllustrator):
    """A FakeIllustrator that records whether it was asked for anything."""

    def __init__(self, **kwargs: object) -> None:
        super().__init__(**kwargs)  # type: ignore[arg-type]
        self.calls = 0

    def illustrate(self, *args: object, **kwargs: object):  # type: ignore[no-untyped-def]
        self.calls += 1
        return super().illustrate(*args, **kwargs)  # type: ignore[arg-type]


class _CountingSynthesizer(FakeSpeechSynthesizer):
    def __init__(self, **kwargs: object) -> None:
        super().__init__(**kwargs)  # type: ignore[arg-type]
        self.calls = 0

    def speak(self, *args: object, **kwargs: object):  # type: ignore[no-untyped-def]
        self.calls += 1
        return super().speak(*args, **kwargs)  # type: ignore[arg-type]


class _CountingWriter(FakeStoryWriter):
    def __init__(self, **kwargs: object) -> None:
        super().__init__(**kwargs)  # type: ignore[arg-type]
        self.calls = 0

    def write(self, *args: object, **kwargs: object):  # type: ignore[no-untyped-def]
        self.calls += 1
        return super().write(*args, **kwargs)  # type: ignore[arg-type]


class _FlagLabelOnly:
    """Flags only the bare subject label, so the third check can be reached in isolation."""

    def __init__(self, label: str) -> None:
        self.label = label

    def check(self, text: str) -> SafetyVerdict:
        if text.strip() == self.label:
            return SafetyVerdict(flagged=True, category="weapons", reason="policy: weapons")
        return SafetyVerdict(flagged=False)


@pytest.fixture
def request_for_a_cat() -> StoryRequest:
    return StoryRequest(prompt="a cat in the garden", age=5, target_words=("cat",))


def _build(classifier, label="cat", **spies):  # type: ignore[no-untyped-def]
    return build_book(
        request=StoryRequest(prompt="a cat in the garden", age=5, target_words=("cat",)),
        drawing=b"not-a-real-png",
        drawing_ref=DRAWING_REF,
        recognizer=FakeDrawingRecognizer(label=label),
        writer=spies.get("writer") or _CountingWriter(),
        scorer=FakeReadabilityScorer(grade_value=1.2),
        classifier=classifier,
        illustrator=spies.get("illustrator") or _CountingIllustrator(consistency_score=0.9),
        synthesizer=spies.get("synthesizer") or _CountingSynthesizer(),
    )


def test_a_clean_book_reaches_every_stage() -> None:
    """The control. Without it, a test that asserts 'zero calls' passes on a broken pipeline."""
    writer, illustrator, synthesizer = (
        _CountingWriter(),
        _CountingIllustrator(consistency_score=0.9),
        _CountingSynthesizer(),
    )
    book = _build(
        FakeSafetyClassifier(),
        writer=writer,
        illustrator=illustrator,
        synthesizer=synthesizer,
    )
    assert book.safety.flagged is False
    assert writer.calls == 1
    assert illustrator.calls > 0
    assert synthesizer.calls > 0


def test_a_refused_request_writes_no_story_and_draws_nothing() -> None:
    """The first check. An unsafe request must not reach a writer, let alone a GPU."""
    writer, illustrator, synthesizer = (
        _CountingWriter(),
        _CountingIllustrator(consistency_score=0.9),
        _CountingSynthesizer(),
    )
    book = _build(
        FakeSafetyClassifier(unsafe_markers=("garden",)),
        writer=writer,
        illustrator=illustrator,
        synthesizer=synthesizer,
    )
    assert book.safety.flagged
    assert book.complete is False
    assert (writer.calls, illustrator.calls, synthesizer.calls) == (0, 0, 0)


def test_a_refused_story_is_never_illustrated_or_narrated() -> None:
    """The second check, and the plan's 'an injected unsafe page is caught in a unit test'.

    The marker is in the story the Fake writer produces, not in the request, so the request passes
    and the story does not -- which is the case the two-check design exists for.
    """
    illustrator, synthesizer = (
        _CountingIllustrator(consistency_score=0.9),
        _CountingSynthesizer(),
    )
    written = FakeStoryWriter().write(
        StoryRequest(prompt="a cat in the garden", age=5, target_words=("cat",))
    )
    marker = written.text.split()[0]
    book = _build(
        FakeSafetyClassifier(unsafe_markers=(marker,)),
        illustrator=illustrator,
        synthesizer=synthesizer,
    )
    assert book.safety.flagged
    assert book.illustrations == ()
    assert book.narration == ()
    assert (illustrator.calls, synthesizer.calls) == (0, 0)


def test_a_refused_label_is_never_illustrated() -> None:
    """The third check, which is new: the subject label is the one image-prompt input not covered.

    `IllustratorModel.prompt()` composes the page text, the style and the label. The page text was
    judged above and the style is ours, so the label is what could otherwise reach a picture
    unchecked -- a child who draws a knife gets the label "knife".
    """
    illustrator, synthesizer = (
        _CountingIllustrator(consistency_score=0.9),
        _CountingSynthesizer(),
    )
    book = _build(
        _FlagLabelOnly("knife"),
        label="knife",
        illustrator=illustrator,
        synthesizer=synthesizer,
    )
    assert book.safety.flagged
    assert book.safety.category == "weapons"
    assert (illustrator.calls, synthesizer.calls) == (0, 0)
    # The story survived the first two checks, so it exists; it is simply never drawn.
    assert book.story.text


def test_the_label_check_does_not_refuse_an_ordinary_label() -> None:
    """The control for the third check: 'cat' must not be refused by the real policy."""
    from primer.safety.model import SafetyClassifierModel

    illustrator = _CountingIllustrator(consistency_score=0.9)
    book = _build(SafetyClassifierModel(), label="cat", illustrator=illustrator)
    assert book.safety.flagged is False
    assert illustrator.calls > 0
