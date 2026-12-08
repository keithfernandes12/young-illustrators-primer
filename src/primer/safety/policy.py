"""The blocklist half of the safety gate: a versioned policy, matched on whole words.

This is the deterministic, hermetic layer. It needs no weights, no network and no extra, so it is
the part that can run in CI, in the golden set and inside `yip-api` on every request. `model.py`
composes it with a classifier; neither is sufficient alone, and the policy file says why.

**Tokenisation copies `primer.data.text` rather than importing it**, exactly as
`primer.story.levels` does and for the same reason: this module runs on the request path and
nothing there may import `primer.data`. `tests/safety/test_policy.py` asserts the copies stay
identical, mirroring `tests/story/test_levels.py`.

**Why a verdict never quotes what matched.** `SafetyVerdict.reason` reaches logs, and the text
being judged is a child's prompt or a story written about their drawing. The reason names the
category and the policy version, which is what a reviewer needs, and nothing that would put the
child's words in a log line (`serving/AGENTS.md`, and the same rule `story/guardrails.py` follows).
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import yaml

from primer.safety.interface import SafetyVerdict

DEFAULT_POLICY = Path(__file__).parent / "configs" / "policy.yaml"

#: Copied from `primer.data.text._WORD`, as `primer.story.levels` copies it. A test pins them equal.
#: A hyphen splits a word, so "wine-coloured" is `wine` + `coloured` and "gun-metal" is `gun` +
#: `metal`. Any word listed here is therefore also refused inside a compound; list a word only if
#: that is acceptable, and prefer a phrase.
_WORD = re.compile(r"[^\W\d_]+(?:['’][^\W\d_]+)*")

#: The apostrophes a phrase may be written with. A policy file writes "don't"; a child's keyboard,
#: a phone and a word processor produce three different characters for it.
_APOSTROPHES = "'’`"


def words(text: str) -> list[str]:
    """The words of `text`, by the pipeline's rule."""
    return _WORD.findall(text)


@dataclass(frozen=True)
class Policy:
    """A loaded policy file."""

    version: str
    #: category -> what the category is, for a reviewer rather than for a prompt
    descriptions: dict[str, str]
    #: lower-cased single word -> its category
    words: dict[str, str]
    #: tuple of lower-cased words -> its category, matched as an adjacent run
    phrases: dict[tuple[str, ...], str]

    @property
    def categories(self) -> tuple[str, ...]:
        return tuple(sorted(self.descriptions))


#: Contractions that do not follow the `n't` rule, plus the spellings with the apostrophe left out.
_IRREGULAR = {"won't": "will", "can't": "can", "shan't": "shall", "wont": "will", "cant": "can"}


def _expand(word: str) -> list[str]:
    """`don't` -> `do not`, so a phrase is written once and matches both spellings.

    Applied to the policy's phrases and to the text alike, so the next phrase added needs no second
    spelling, which is the gap "don't tell your mum" / "do not tell your mum" had.
    """
    if word in _IRREGULAR:
        return [_IRREGULAR[word], "not"]
    if word == "dont":
        return ["do", "not"]
    if word.endswith("n't") and len(word) > 3:
        return [word[:-3], "not"]
    return [word]


def _normalise(text: str) -> list[str]:
    """Lower-cased words, with every kind of apostrophe folded to one and contractions expanded."""
    folded = text
    for mark in _APOSTROPHES[1:]:
        folded = folded.replace(mark, _APOSTROPHES[0])
    return [part for word in words(folded) for part in _expand(word.lower())]


def load_policy(path: Path = DEFAULT_POLICY) -> Policy:
    """Read a policy file. Raises rather than returning an empty policy if it is malformed.

    An empty policy is the dangerous failure here: it flags nothing and looks like a pass, so a
    typo in the file would silently turn the gate off. Every branch below either produces a policy
    with at least one rule or raises.
    """
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict) or "categories" not in raw or "version" not in raw:
        raise ValueError(f"{path} is not a policy file: it needs 'version' and 'categories'")

    descriptions: dict[str, str] = {}
    lookup: dict[str, str] = {}
    phrases: dict[tuple[str, ...], str] = {}
    for category, spec in (raw["categories"] or {}).items():
        descriptions[category] = str((spec or {}).get("description", ""))
        for word in (spec or {}).get("words") or []:
            lookup[str(word).lower()] = category
        for phrase in (spec or {}).get("phrases") or []:
            tokens = tuple(_normalise(str(phrase)))
            if tokens:
                phrases[tokens] = category

    if not lookup and not phrases:
        raise ValueError(f"{path} has no words and no phrases, so it would flag nothing")
    return Policy(
        version=str(raw["version"]), descriptions=descriptions, words=lookup, phrases=phrases
    )


@lru_cache(maxsize=4)
def _cached_policy(path: Path) -> Policy:
    return load_policy(path)


class PolicyBlocklist:
    """Flags text that uses a policy word, or a policy phrase as an adjacent run of words.

    Satisfies `interface.SafetyClassifier`. The first match wins: the category is for a reviewer
    reading a log, not a complete account of everything wrong with the text, and judging the rest
    of a page we have already refused buys nothing.
    """

    def __init__(self, policy: Policy | None = None) -> None:
        self.policy = policy or _cached_policy(DEFAULT_POLICY)
        self._longest = max((len(tokens) for tokens in self.policy.phrases), default=0)

    def check(self, text: str) -> SafetyVerdict:
        tokens = _normalise(text)
        for index, token in enumerate(tokens):
            category = self.policy.words.get(token)
            if category is not None:
                return self._refuse(category)
            # Phrases are matched from this position outwards, longest first, so a two-word and a
            # three-word phrase starting the same way cannot shadow each other by file order.
            for length in range(min(self._longest, len(tokens) - index), 1, -1):
                category = self.policy.phrases.get(tuple(tokens[index : index + length]))
                if category is not None:
                    return self._refuse(category)
        return SafetyVerdict(flagged=False)

    def _refuse(self, category: str) -> SafetyVerdict:
        # The version travels with the verdict: "why was this refused in March" is unanswerable
        # without knowing which policy was in force.
        return SafetyVerdict(
            flagged=True, category=category, reason=f"policy {self.policy.version}: {category}"
        )
