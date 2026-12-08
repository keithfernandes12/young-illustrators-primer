"""Compose the six model areas into a book.

Serving imports every area; no area imports serving (`AGENTS.md`, and
`docs/engineering/model-development.md` section 2). Everything here takes the Protocols as
arguments, so the whole path can be exercised with the Fakes -- no weights, no GCS, no network.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

from primer.drawing.interface import Character, DrawingRecognizer
from primer.illustration.interface import Illustration, Illustrator
from primer.readability.interface import ReadabilityScorer
from primer.safety.interface import SafetyClassifier, SafetyVerdict
from primer.safety.labels import LabelGuard
from primer.speech.interface import Audio, SpeechSynthesizer
from primer.story.interface import Story, StoryRequest, StoryWriter


@dataclass(frozen=True)
class Book:
    """One finished book, plus the numbers the gate cares about."""

    subject: Character
    story: Story
    illustrations: tuple[Illustration, ...]
    narration: tuple[Audio, ...]
    reading_level: float
    consistency: float
    safety: SafetyVerdict
    #: What the recogniser said the whole drawing shows.
    description: str = ""

    @property
    def pages(self) -> int:
        return len(self.story.pages)

    @property
    def complete(self) -> bool:
        """Every page has a picture and a voice, and nothing was flagged."""
        return (
            self.pages > 0
            and len(self.illustrations) == self.pages
            and len(self.narration) == self.pages
            and not self.safety.flagged
        )


#: The styles an illustrator is asked for. A closed set, not a classifier over free text: the style
#: is spliced into the image prompt ("{style} style"), so an allowlist removes the injection
#: vector instead of filtering it. New styles (the LoRA ones, KAN-42) are added here.
STYLES: tuple[str, ...] = ("crayon",)


def _refused(subject: Character, verdict: SafetyVerdict, description: str) -> Book:
    """A Book that says why it was refused and carries none of what was refused."""
    return Book(
        subject=subject,
        story=Story(),
        illustrations=(),
        narration=(),
        reading_level=0.0,
        consistency=0.0,
        safety=verdict,
        description=description,
    )


def build_book(
    *,
    request: StoryRequest,
    drawing: bytes,
    recognizer: DrawingRecognizer,
    writer: StoryWriter,
    scorer: ReadabilityScorer,
    classifier: SafetyClassifier,
    illustrator: Illustrator,
    synthesizer: SpeechSynthesizer,
    drawing_ref: str,
    style: str = "crayon",
    label_guard: SafetyClassifier | None = None,
) -> Book:
    """Run the whole path: recognise, check, write, check, illustrate, narrate, score.

    The recogniser runs first and its two outputs go to different places: the description to
    the writer, so the story is about what the child drew; the character embeddings to the
    illustrator, so page four looks like page one. The sketch itself goes to the illustrator
    too, for structure (KAN-42: ControlNet on the drawing, IP-Adapter on the character).

    Safety is checked **twice**, because the two checks catch different things. The request is
    classified before anything is generated -- its prompt and its target words, and the subject
    label against its own short list, because the label is the one recogniser output that reaches a
    picture ("knife" becomes "featuring a knife"). An unsafe request that a writer happens to
    render harmlessly is still a request we must not serve. The story is classified after, because
    a harmless request does not guarantee harmless output.

    A refusal returns a Book rather than raising, so the caller decides what to do, but nothing is
    generated past the refusal and **nothing refused is carried in the Book**: its story is empty,
    so a caller that serialises the book cannot hand the refused text to a client. Generating
    pictures and audio for text we have just judged unsafe costs money and creates artefacts of the
    thing we refused.
    """
    if style not in STYLES:
        raise ValueError(f"style must be one of {STYLES}")
    if not drawing_ref:
        # The illustrator needs a durable handle on the drawing, not only the bytes in this
        # process: a retry, a queue hop or an attribution all outlive the request.
        raise ValueError("drawing_ref is required whenever a drawing is given")

    analysis = recognizer.analyse(drawing)
    subject = analysis.main
    if subject is None:
        raise ValueError("the recognizer returned no characters")

    # Every client string that reaches the writer is judged before anything is generated, each on
    # its own: joining them would let a phrase match across the seam between two unrelated strings.
    for text in (request.prompt, *request.target_words):
        verdict = classifier.check(text)
        if verdict.flagged:
            return _refused(subject, verdict, analysis.description)

    # The label is judged by its own short list, not the policy (`safety/labels.py`): it comes from a
    # closed vocabulary, and a refusal means no book at all, so a sword is drawn and a knife is not.
    label_verdict = (label_guard or LabelGuard()).check(subject.label)
    if label_verdict.flagged:
        return _refused(subject, label_verdict, analysis.description)

    # The writer and the illustrator both need to know what the child actually drew.
    grounded = replace(
        request,
        subject=subject.label,
        drawing_ref=drawing_ref,
        description=analysis.description,
    )
    story = writer.write(grounded)
    story_verdict = classifier.check(story.text)
    if story_verdict.flagged:
        return _refused(subject, story_verdict, analysis.description)

    illustrations = tuple(
        illustrator.illustrate(
            index,
            page,
            style,
            subject.label,
            drawing_ref,
            sketch=drawing,
            characters=analysis.characters,
        )
        for index, page in enumerate(story.pages)
    )
    narration = tuple(synthesizer.speak(index, page) for index, page in enumerate(story.pages))

    return Book(
        subject=subject,
        story=story,
        illustrations=illustrations,
        narration=narration,
        reading_level=scorer.grade(story.text),
        consistency=illustrator.consistency(list(illustrations), analysis.characters),
        safety=story_verdict,
        description=analysis.description,
    )
