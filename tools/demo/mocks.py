"""Stand-ins for the four model stages, so the whole product can be walked through today.

None of this is a model. Every function here is a deterministic function of its inputs, written to
have the *shape* and the *failure modes* of the stage it replaces, not its quality:

| Stage | Real thing | Here |
|---|---|---|
| Recogniser (S6) | the fine-tuned classifier, top-5 0.9249 on Quick, Draw! | a hash of the PNG bytes picks a label and a plausible ranked candidate list |
| Writer (S4) | the story LLM with the readability and sight-word constraints | sentence templates per age mode, with the target word placed |
| Illustrator (S5) | diffusion + ControlNet on the child's own lines | an SVG that composites the child's drawing onto a flat backdrop |
| Narrator (S7) | TTS, which has no owner (KAN-43) | nothing, which is what the fixture already says |

Three behaviours are modelled on purpose because the UI has to render them and would otherwise
never be exercised:

* **The recogniser is unsure.** Top-1 confidence is deliberately below 0.5 much of the time, which
  is what makes the confirm step's chips the point rather than decoration.
* **A build can be refused.** `build` returns `status="refused"` with the verdict and no pages when
  the subject or the parent's avoid list trips a word. The real `build_book` checks safety twice.
* **A build takes time.** Finding 8 measured 39-44 s a page against a 90 s client limit, so the
  real path is minutes. The demo compresses that to seconds, but it is never instant, because a
  UI that only ever sees an instant answer has never shown its waiting state to anyone.

**The theme is not an argument to anything in this file**, and that is a rule rather than an
oversight: brief section 9 makes the theme a presentation setting that never reaches the writer or
the illustrator. If a theme slug ever appears below, the boundary has been broken.
"""  # noqa: E501

from __future__ import annotations

import base64
import hashlib
import random
from typing import Any

#: What the recogniser can say. A subset of the Quick, Draw! classes the real candidate was
#: trained on, chosen for things a four-year-old actually draws.
LABELS = (
    "dragon",
    "cat",
    "dog",
    "house",
    "tree",
    "fish",
    "bird",
    "rocket",
    "butterfly",
    "octopus",
    "snowman",
    "crab",
    "elephant",
    "owl",
    "robot",
)

#: Rough body types, which the illustrator stage uses to decide whether a character can be
#: reposed. Mirrors `Character.body_type`.
BODY_TYPES = {
    "dragon": "creature",
    "cat": "creature",
    "dog": "creature",
    "fish": "creature",
    "bird": "creature",
    "butterfly": "creature",
    "octopus": "creature",
    "crab": "creature",
    "elephant": "creature",
    "owl": "creature",
    "snowman": "humanoid",
    "robot": "humanoid",
    "house": "object",
    "tree": "object",
    "rocket": "object",
}

#: The safety classifier's stand-in. A refusal must be possible or the refusal screen is dead
#: code; these are words that would plausibly trip a real child-safety classifier.
UNSAFE = ("gun", "knife", "blood", "weapon", "kill", "fire", "drown", "war")


def _rng(seed_material: bytes) -> random.Random:
    """Deterministic per drawing: the same bytes always give the same answer.

    This matters more than it looks. A demo that returns a different label each time you press the
    same button cannot be used to show anybody anything.
    """
    return random.Random(int.from_bytes(hashlib.sha256(seed_material).digest()[:8], "big"))


def recognise(image: bytes) -> dict[str, Any]:
    """The `DrawingAnalysis` projection: what the parent and the shelf see.

    Deliberately *not* confident. The real recogniser is measured on top-5 precisely because the
    child picks from a handful, and the top-5 number does not transfer to children's drawings
    anyway: 0.9249 on Quick, Draw! measured 0.5679 on real children's drawings (KAN-111). A mock
    that always returned the right answer at 0.99 would hide the UI this project actually needs.

    The embedding and the keypoints -- the private sheet -- are not produced here and have no
    place in a response object, which is the brief's reason for splitting them out at all.
    """
    rng = _rng(image)
    ranked = rng.sample(LABELS, 5)
    top = round(rng.uniform(0.28, 0.58), 2)
    remaining = 1.0 - top
    confidences = [top]
    for _ in range(4):
        share = round(remaining * rng.uniform(0.25, 0.55), 2)
        confidences.append(max(0.02, share))
        remaining = max(0.04, remaining - share)
    candidates = [
        {"label": label, "confidence": confidence}
        for label, confidence in zip(ranked, confidences, strict=True)
    ]
    label = candidates[0]["label"]
    return {
        "description": _describe(label, rng),
        "characters": [
            {
                "label": label,
                "confidence": candidates[0]["confidence"],
                "body_type": BODY_TYPES.get(label, "object"),
                "candidates": candidates,
            }
        ],
    }


def _describe(label: str, rng: random.Random) -> str:
    colour = rng.choice(("green", "blue", "orange", "purple", "yellow", "red"))
    manner = rng.choice(
        (
            "drawn in thick crayon with a wobbly outline",
            "drawn in one long line without lifting the pen",
            "drawn small in the middle of the page",
            "drawn big, filling most of the page",
        )
    )
    return f"a {colour} {label}, {manner}"


# --- the writer ------------------------------------------------------------------------------

#: Sentences per age mode, about five words each with Dolch sight words. The real presets live
#: in `src/primer/story/presets.py`.
#:
#: Only built modes belong here. `grow_vocabulary` had an entry no caller could reach --
#: `store.AGE_MODES` refuses the mode, so `SHAPES.get(age_mode, ...)` always took the fallback.
#: It read as a second voice the demo could speak in, and the demo cannot. It comes back when
#: the mode does.
SHAPES = {
    "learn_to_read": [
        "This is {name} the {label}.",
        "{name} can run and jump.",
        # The one sentence carrying the parent's target word. Without it `target_words` --
        # which the settings screen collects and the seed fills in -- reached no story text
        # anywhere, because the only templates that used `{{target}}` were the unreachable
        # `grow_vocabulary` ones. Nothing flagged it: `target` was still passed to `.format`.
        "Look! {name} sees something {target}.",
        "They go up the big hill.",
        "{name} is not afraid.",
        "Now {name} can rest. Good night.",
        "The sun is warm and yellow.",
        "{name} says hello to the tree.",
    ],
}

TITLES = (
    "{name} and the Enormous Pancake",
    "{name} Goes Over the Hill",
    "The Day {name} Found a Door",
    "{name} and the Loud Frogs",
    "{name} Is Not Afraid",
)


def write_story(
    *,
    label: str,
    name: str,
    age_mode: str,
    pages: int,
    target_words: list[str],
    feedback: str | None,
    seed: str,
) -> dict[str, Any]:
    """Title and page texts.

    `feedback` is the parent's change request from the review gate. It reaches the prompt for this
    book and is dropped on approval; here it rotates the template set and is reflected in the
    opening line, so a revision is visibly a *different* story rather than the same one returned
    twice. A parent who asks for a change and gets the same text back has no reason to trust the
    gate.
    """
    rng = _rng(f"{seed}|{feedback or ''}".encode())
    shapes = list(SHAPES.get(age_mode, SHAPES["learn_to_read"]))
    rng.shuffle(shapes)
    target = (target_words or ["curious"])[0]
    count = max(2, min(pages, len(shapes)))
    chosen = shapes[:count]
    # The shuffle is what makes a revision visibly a different story, and it is kept. But it
    # also decided whether the parent's target word appeared at all: the one shape carrying
    # `{target}` landed inside a six-page book about three times in four and a four-page book
    # about half the time. `presets.LEARN_TO_READ` guarantees the target word, so "sometimes
    # omits it" is not one of the real writer's failure modes, and a stand-in that invents a
    # failure mode teaches the wrong thing about the stage it stands in for.
    #
    # A revision overwrites page one with its own opening line, so page one is not a slot the
    # carrier can use. Placing it there and then writing over it put the first fix only half
    # in: guaranteed on a first build, dropped from 11% of eight-page revisions and 49% of
    # two-page ones. `locked` keeps the carrier out of the slot that is about to be replaced.
    locked = 1 if feedback else 0
    carrier = next(shape for shape in shapes if "{target}" in shape)
    if carrier not in chosen[locked:]:
        chosen[rng.randrange(locked, count)] = carrier
    texts = [shape.format(name=name, label=label, target=target) for shape in chosen]
    if feedback:
        texts[0] = f"{name} the {label} began again, a little differently this time."
    return {"title": rng.choice(TITLES).format(name=name), "pages": texts}


# --- the illustrator -------------------------------------------------------------------------

#: Backdrops are keyed off the *page index*, never off the child's theme. See the module
#: docstring: brief section 9 keeps the theme out of this stage entirely.
BACKDROPS = (
    ("#f3ead8", "#d8c9a8"),
    ("#e4edf3", "#b9cfdd"),
    ("#f1e6ee", "#d6bdcd"),
    ("#e8f0e6", "#c2d5bd"),
    ("#f5eadf", "#dcc4ab"),
    ("#e9e6f2", "#c3bcd9"),
)


def illustrate(*, drawing_png: bytes, page_index: int, text: str) -> tuple[str, str]:
    """One page image, and its alt text.

    An SVG that composites the child's own drawing onto a flat backdrop. It is not what diffusion
    plus ControlNet produces, but it is honest about the one property that matters to the product:
    **the page is conditioned on the child's lines**, and what is on the page is recognisably the
    thing they drew. A generic stock illustration would demo better and would be a lie.
    """
    light, dark = BACKDROPS[page_index % len(BACKDROPS)]
    encoded = base64.b64encode(drawing_png).decode("ascii")
    horizon = 300 + (page_index % 3) * 40
    svg = (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 640 480" width="640" height="480">'
        f'<rect width="640" height="480" fill="{light}"/>'
        f'<ellipse cx="320" cy="{horizon + 150}" rx="520" ry="200" fill="{dark}"/>'
        f'<circle cx="{90 + (page_index % 4) * 150}" cy="90" r="38" fill="#ffffff" '
        'opacity="0.65"/>'
        '<image href="data:image/png;base64,' + encoded + '" x="140" y="60" width="360" '
        'height="360" preserveAspectRatio="xMidYMid meet"/>'
        "</svg>"
    )
    opening = text.split(".")[0].strip() or text.strip()
    return svg, f"The child's drawing on a painted background. The page reads: {opening}."


# --- safety ----------------------------------------------------------------------------------


def safety_verdict(*, label: str, name: str, avoid: list[str]) -> dict[str, Any]:
    """The verdict only, never the refused text.

    Brief section 10: for a refused book the verdict is kept and the generated text is not, so
    there is nothing for anyone to read later. The refusal reason given to the parent names the
    rule, not the words.
    """
    haystack = f"{label} {name}".lower()
    for word in UNSAFE:
        if word in haystack:
            return {"flagged": True, "reasons": ["the character does not suit a picture book"]}
    for phrase in avoid:
        cleaned = phrase.strip().lower()
        if cleaned and cleaned in haystack:
            return {"flagged": True, "reasons": ["a grown-up asked us to keep this out"]}
    return {"flagged": False, "reasons": []}


#: Names for the drawn character.
#:
#: The child names their own character in the real design (brief section 1, option B) -- and the
#: nickname must never be wired to it for convenience, because the nickname never leaves the
#: profile document. A naming step for a pre-reader cannot be a text field, so until there is a
#: tappable one the demo picks from this list, seeded by the drawing. Nonsense words on purpose:
#: nothing here is a plausible real child's name.
NAMES = (
    "Ziggy",
    "Thimble",
    "Marmalade",
    "Quill",
    "Pennywhistle",
    "Bobbin",
    "Fennel",
    "Waffle",
    "Juniper",
    "Pocket",
    "Tangle",
    "Nutmeg",
)


def name_for(seed: str) -> str:
    return _rng(seed.encode()).choice(NAMES)


#: What `model_versions` would carry. Fake run ids, labelled as fake, because a rating is useless
#: for evaluation without knowing what produced the book (brief section 8).
MODEL_VERSIONS = {
    "drawing": "demo-mock (no model)",
    "story": "demo-mock (no model)",
    "illustration": "demo-mock (no model)",
    "safety": "demo-mock (no model)",
}
