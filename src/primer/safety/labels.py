"""The labels that are never illustrated: a short list, and not the policy.

**This is a different instrument from `policy.py`, on purpose.** The policy is a floor for open
text -- a child's request and a model's story -- where the set of bad things is unbounded, so it
lists categories of words and phrases. The subject label is not open text: it comes from the
recogniser's closed vocabulary, so the set of values that must not become a picture is small,
known and enumerable, and an explicit list is the right shape.

It is narrow because of what a refusal costs. There is no regeneration (`story-generation-llm`,
2026-11-14), so a refused label means the child gets no book, before a story is even written, and is
not told why. A four-year-old who draws a pirate's sword, a skeleton or a ghost and gets a blank
screen is a worse outcome than a cartoon sword. The owner's decision of 2026-12-08: a sword, a
skeleton and a ghost are illustrated; a knife or a gun is not.

Pointing the label check back at the whole policy would refuse "sword" (a weapons word there), which
is exactly what `tests/serving/test_book_safety.py` pins the other way.
"""

from __future__ import annotations

from primer.safety.interface import SafetyVerdict
from primer.safety.policy import words

#: Words that, anywhere in a label, mean it is never illustrated. Blades used as weapons and
#: firearms; deliberately not `sword`, `bow`, `skeleton`, `ghost` or `bomb` (a cartoon one).
NEVER_ILLUSTRATED: frozenset[str] = frozenset(
    {
        "knife", "knives", "dagger", "machete",
        "gun", "guns", "pistol", "revolver", "rifle", "shotgun", "grenade",
    }
)  # fmt: skip

LABEL_LIST_VERSION = "label_list@1"


class LabelGuard:
    """Judges a recogniser label against `NEVER_ILLUSTRATED`. Satisfies `SafetyClassifier`."""

    def check(self, text: str) -> SafetyVerdict:
        for word in words(text):
            if word.lower() in NEVER_ILLUSTRATED:
                # Names the category and the list's version, never the label's word: verdicts reach logs.
                return SafetyVerdict(
                    flagged=True,
                    category="weapons",
                    reason=f"{LABEL_LIST_VERSION}: weapons",
                )
        return SafetyVerdict(flagged=False)
