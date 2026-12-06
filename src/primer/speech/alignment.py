"""Align what a child said to the page text and decide which words were misread.

Pure string work, no model: it runs on a transcript from any ``SpeechRecognizer``. Matching is
lenient on purpose -- case, punctuation and near-misses count as correct -- so an accent or a
young child's pronunciation is not marked wrong (scoping section 9, failure analysis).
"""

from __future__ import annotations

import re
from difflib import SequenceMatcher

from primer.speech.interface import ReadingResult, Transcript, WordResult

#: Two words at least this similar (difflib ratio) count as the same word.
NEAR_MISS = 0.8

_NOT_WORD = re.compile(r"[^\w']+")

_ONES = [
    "zero",
    "one",
    "two",
    "three",
    "four",
    "five",
    "six",
    "seven",
    "eight",
    "nine",
    "ten",
    "eleven",
    "twelve",
    "thirteen",
    "fourteen",
    "fifteen",
    "sixteen",
    "seventeen",
    "eighteen",
    "nineteen",
]
_TENS = ["_", "_", "twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety"]


def _spell(number: int) -> list[str]:
    """0 to 999 as words: 25 is "twenty five", 300 is "three hundred"."""
    if number < 20:
        return [_ONES[number]]
    if number < 100:
        tens, ones = divmod(number, 10)
        return [_TENS[tens]] + ([_ONES[ones]] if ones else [])
    hundreds, rest = divmod(number, 100)
    return [_ONES[hundreds], "hundred"] + (_spell(rest) if rest else [])


def spell_digits(token: str) -> list[str]:
    """A run of digits as the words a reader says for it, or the token unchanged.

    Whisper writes spoken numbers as digits: a child reading "two six four eight" is transcribed
    "2648", which matched no page word and counted as four misreads. One to three digits read as a
    number ("25" is "twenty five"); four or more, or a leading zero, read digit by digit, which is how
    a code or a list of digits is read aloud. A year read as "nineteen ninety nine" is the case this
    gets wrong; picture-book pages rarely hold one.
    """
    if not token.isdigit():
        return [token]
    if len(token) >= 4 or (len(token) > 1 and token.startswith("0")):
        return [_ONES[int(d)] for d in token]
    return _spell(int(token))


def normalize(text: str) -> list[str]:
    """Lower-cased words with punctuation removed and digits spelled out; inner apostrophes are kept."""
    words = [w.strip("'") for w in _NOT_WORD.sub(" ", text.lower()).split() if w.strip("'")]
    return [spelled for word in words for spelled in spell_digits(word)]


def _same_word(expected: str, heard: str) -> bool:
    return expected == heard or SequenceMatcher(None, expected, heard).ratio() >= NEAR_MISS


def align(page_index: int, page_text: str, transcript: Transcript) -> ReadingResult:
    """Compare `transcript` with `page_text` word by word."""
    expected = normalize(page_text)
    heard = normalize(transcript.text)
    results: list[WordResult] = []
    matcher = SequenceMatcher(None, expected, heard, autojunk=False)
    for op, i1, i2, j1, j2 in matcher.get_opcodes():
        if op == "equal":
            results += [WordResult(e, h, "correct") for e, h in zip(expected[i1:i2], heard[j1:j2])]
        elif op == "delete":
            results += [WordResult(e, None, "skipped") for e in expected[i1:i2]]
        elif op == "insert":
            results += [WordResult(None, h, "inserted") for h in heard[j1:j2]]
        else:  # replace: pair words up in order, then whatever is left over
            exp, got = expected[i1:i2], heard[j1:j2]
            for e, h in zip(exp, got):
                results.append(WordResult(e, h, "correct" if _same_word(e, h) else "misread"))
            results += [WordResult(e, None, "skipped") for e in exp[len(got) :]]
            results += [WordResult(None, h, "inserted") for h in got[len(exp) :]]
    return ReadingResult(page_index=page_index, words=tuple(results))
