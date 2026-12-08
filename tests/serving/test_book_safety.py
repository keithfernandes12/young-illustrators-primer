"""Nothing is generated past a safety refusal, at any of the three checks.

"Regenerated, never shown" in `mvp-cloud-deploy` S4 is half superseded: the decision of 2026-11-14
in `story-generation-llm` ("it does not regenerate on ... safety, which serving already checks
after `write`") settled that there is no retry loop. "Never shown" stands, and these are its
tests. They assert on **calls not made**, because a refusal that still pays a GPU bill, or still
writes an audio file of the page we just judged unsafe, is not a refusal.
"""

from __future__ import annotations

from typing import Any

import pytest

from primer.drawing.interface import FakeDrawingRecognizer
from primer.illustration.interface import FakeIllustrator
from primer.readability.interface import FakeReadabilityScorer
from primer.safety.interface import FakeSafetyClassifier
from primer.safety.model import SafetyClassifierModel
from primer.serving.book import build_book
from primer.speech.interface import FakeSpeechSynthesizer
from primer.story.interface import FakeStoryWriter, StoryRequest

DRAWING_REF = "gs://yip-drawings/test/cat.png"


class _CountingIllustrator(FakeIllustrator):
    """A FakeIllustrator that records whether it was asked for anything."""

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.calls = 0

    def illustrate(self, *args: Any, **kwargs: Any) -> Any:
        self.calls += 1
        return super().illustrate(*args, **kwargs)


class _CountingSynthesizer(FakeSpeechSynthesizer):
    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.calls = 0

    def speak(self, *args: Any, **kwargs: Any) -> Any:
        self.calls += 1
        return super().speak(*args, **kwargs)


class _CountingWriter(FakeStoryWriter):
    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.calls = 0

    def write(self, *args: Any, **kwargs: Any) -> Any:
        self.calls += 1
        return super().write(*args, **kwargs)


def _story_only_word(story_text: str) -> str:
    """A word the story has and the request ("a cat in the garden", target "cat") does not.

    The first word of the story would be "the", which is also in the request, so the request check
    would refuse first and the story check would never run.
    """
    request_words = {"a", "cat", "in", "the", "garden"}
    return next(w.lower().strip(".") for w in story_text.split() if w.lower().strip(".") not in request_words)


@pytest.fixture
def request_for_a_cat() -> StoryRequest:
    return StoryRequest(prompt="a cat in the garden", age=5, target_words=("cat",))


def _build(classifier: Any, label: str = "cat", **spies: Any) -> Any:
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
    writer, illustrator, synthesizer = (
        _CountingWriter(),
        _CountingIllustrator(consistency_score=0.9),
        _CountingSynthesizer(),
    )
    written = FakeStoryWriter().write(
        StoryRequest(prompt="a cat in the garden", age=5, target_words=("cat",))
    )
    marker = _story_only_word(written.text)
    book = _build(
        FakeSafetyClassifier(unsafe_markers=(marker,)),
        writer=writer,
        illustrator=illustrator,
        synthesizer=synthesizer,
    )
    assert book.safety.flagged
    assert writer.calls == 1, "the story check refused, not the request check"
    assert book.story.pages == ()
    assert book.illustrations == ()
    assert book.narration == ()
    assert (illustrator.calls, synthesizer.calls) == (0, 0)


def test_a_refused_label_writes_nothing_and_draws_nothing() -> None:
    """The label is judged with the request, before any writer call.

    `IllustratorModel.prompt()` composes the page text, the style and the label, so a child who
    draws a knife (label "knife") would otherwise reach "featuring a knife". The label is known
    right after recognition, so a refusal costs no writer call either.
    """
    writer, illustrator, synthesizer = (
        _CountingWriter(),
        _CountingIllustrator(consistency_score=0.9),
        _CountingSynthesizer(),
    )
    book = _build(
        FakeSafetyClassifier(),
        label="knife",
        writer=writer,
        illustrator=illustrator,
        synthesizer=synthesizer,
    )
    assert book.safety.flagged
    assert book.safety.category == "weapons"
    assert (writer.calls, illustrator.calls, synthesizer.calls) == (0, 0, 0)


def test_a_refused_target_word_is_judged_before_the_writer() -> None:
    """`target_words` are client strings that reach the writer; each is judged on its own."""
    writer = _CountingWriter()
    book = build_book(
        request=StoryRequest(prompt="a cat in the garden", age=5, target_words=("cat", "sword")),
        drawing=b"not-a-real-png",
        drawing_ref=DRAWING_REF,
        recognizer=FakeDrawingRecognizer(label="cat"),
        writer=writer,
        scorer=FakeReadabilityScorer(grade_value=1.2),
        classifier=FakeSafetyClassifier(unsafe_markers=("sword",)),
        illustrator=_CountingIllustrator(consistency_score=0.9),
        synthesizer=_CountingSynthesizer(),
    )
    assert book.safety.flagged
    assert writer.calls == 0


def test_a_refusal_carries_none_of_what_was_refused() -> None:
    """Whichever check refused, the Book's story is empty: nothing refused can be serialised."""
    written = FakeStoryWriter().write(
        StoryRequest(prompt="a cat in the garden", age=5, target_words=("cat",))
    )
    marker = _story_only_word(written.text)
    for classifier, label in (
        (FakeSafetyClassifier(unsafe_markers=("garden",)), "cat"),  # the request
        (FakeSafetyClassifier(unsafe_markers=(marker,)), "cat"),  # the story
        (FakeSafetyClassifier(), "knife"),  # the label
    ):
        book = _build(classifier, label=label)
        assert book.safety.flagged
        assert book.story.pages == ()
        assert book.story.text == ""
        assert (book.illustrations, book.narration) == ((), ())


class _NeutralCaption(FakeDrawingRecognizer):
    """A recogniser whose caption names nothing, so only the label can matter."""

    def analyse(self, drawing: bytes) -> Any:
        from dataclasses import replace

        return replace(super().analyse(drawing), description="a drawing")


class _EchoingWriter(_CountingWriter):
    """Writes the way the real worker's prompt does: the label is the story's subject."""

    def write(self, request: StoryRequest) -> Any:
        from primer.story.interface import Story

        self.calls += 1
        return Story(title="t", pages=(f"The {request.subject} was kind.",))


def test_a_sword_label_is_not_refused_by_the_label_guard() -> None:
    """The owner's decision of 2026-12-08, as far as this check goes.

    There is no regeneration, so a refused label is a child with no book; the label is judged by
    its own short list (`safety/labels.py`), not by the policy, which lists `sword` for open text.
    This is what fails if the label check is ever pointed back at the full policy. It is NOT a claim
    that a sword drawing gets a book: see the next test.
    """
    from primer.safety.labels import LabelGuard

    assert LabelGuard().check("sword").flagged is False
    assert LabelGuard().check("knife").flagged is True


@pytest.mark.parametrize(
    ("label", "complete"),
    [("skeleton", True), ("ghost", True), ("cat", True), ("sword", False), ("bomb", False)],
)
def test_what_a_label_gets_when_the_story_is_about_it(label: str, complete: bool) -> None:
    """The measured limit, with a neutral caption so the story check is the one that decides.

    The label is spoken into the story as its subject (`story/prompts.py`), and the story is judged
    as free text, so only a skeleton and a ghost are guaranteed a book. A sword passes the label
    list and is refused by the story that names it; `story/configs/avoid_list.yaml` and this policy
    both list the word. Whether a drawn subject may be named is the story area's decision (plan,
    Decisions, 2026-12-08). The caption is neutral on purpose: a caption naming the word is refused
    earlier, by the description check (next test), and would hide the story check from this one.
    """
    writer = _EchoingWriter()
    book = build_book(
        request=StoryRequest(prompt="a cat in the garden", age=5, target_words=("cat",)),
        drawing=b"x",
        drawing_ref=DRAWING_REF,
        recognizer=_NeutralCaption(label=label),
        writer=writer,
        scorer=FakeReadabilityScorer(),
        classifier=SafetyClassifierModel(),
        illustrator=_CountingIllustrator(consistency_score=0.9),
        synthesizer=_CountingSynthesizer(),
    )
    assert book.complete is complete
    assert book.safety.flagged is (not complete)
    assert writer.calls == 1, "the caption check did not refuse first"
    if not complete:
        assert book.illustrations == () and book.narration == () and book.story.pages == ()


def test_a_revolver_drawn_beside_a_cat_is_refused_by_the_label_list() -> None:
    """Every label the recogniser found reaches the illustrator, not only the main one.

    `revolver` is on the label list and not in the policy, and the caption is neutral, so only the
    loop over `analysis.characters` can refuse it: the fake caption "a cat and a knife" would be
    refused by the description check and hide a missing loop.
    """
    writer, illustrator = _CountingWriter(), _CountingIllustrator(consistency_score=0.9)
    book = build_book(
        request=StoryRequest(prompt="a cat in the garden", age=5, target_words=("cat",)),
        drawing=b"x",
        drawing_ref=DRAWING_REF,
        recognizer=_NeutralCaption(label="cat", also=("revolver",)),
        writer=writer,
        scorer=FakeReadabilityScorer(),
        classifier=SafetyClassifierModel(),
        illustrator=illustrator,
        synthesizer=_CountingSynthesizer(),
    )
    assert book.safety.flagged and book.safety.reason.startswith("label_list@1")
    assert (writer.calls, illustrator.calls) == (0, 0)


def test_a_flagged_description_is_refused_before_the_writer() -> None:
    from dataclasses import replace

    class _Describes(FakeDrawingRecognizer):
        def analyse(self, drawing: bytes) -> Any:
            return replace(super().analyse(drawing), description="a man holding a dagger-sharp knife")

    writer = _CountingWriter()
    book = build_book(
        request=StoryRequest(prompt="a cat in the garden", age=5, target_words=("cat",)),
        drawing=b"x",
        drawing_ref=DRAWING_REF,
        recognizer=_Describes(label="cat"),
        writer=writer,
        scorer=FakeReadabilityScorer(),
        classifier=SafetyClassifierModel(),
        illustrator=_CountingIllustrator(consistency_score=0.9),
        synthesizer=_CountingSynthesizer(),
    )
    assert book.safety.flagged and writer.calls == 0
    assert book.description == "", "the refused caption is not carried"


def test_a_style_outside_the_allowlist_is_refused_by_build_book() -> None:
    with pytest.raises(ValueError):
        build_book(
            request=StoryRequest(prompt="a cat in the garden", age=5, target_words=("cat",)),
            drawing=b"x",
            drawing_ref=DRAWING_REF,
            recognizer=FakeDrawingRecognizer(label="cat"),
            writer=FakeStoryWriter(),
            scorer=FakeReadabilityScorer(),
            classifier=FakeSafetyClassifier(),
            illustrator=FakeIllustrator(),
            synthesizer=FakeSpeechSynthesizer(),
            style="watercolour",
        )


@pytest.mark.parametrize("label", ["knife", "gun", "pirate knife", "Knives"])
def test_a_knife_or_a_gun_is_refused_by_the_label_list(label: str) -> None:
    book = _build(SafetyClassifierModel(), label=label)
    assert book.safety.flagged is True
    assert book.safety.category == "weapons"
    assert "knife" not in book.safety.reason and "gun" not in book.safety.reason
    assert book.complete is False
