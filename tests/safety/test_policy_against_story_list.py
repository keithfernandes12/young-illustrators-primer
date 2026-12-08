"""The serving policy against the story area's avoid-list: where they differ, and on purpose.

The two lists are **independent by decision** (owner, 2026-12-08): `story/configs/avoid_list.yaml`
is the story stage's own guardrail, tuned for ages 3-5 and kept small so the writer does not burn
retries; `safety/configs/policy.yaml` is the last check before a child sees anything, for every
age. Two lists that fail independently is the point, and this file does **not** couple them.

What it does is stop the difference being accidental. The serving gate is the last line, so a word
the *earlier* line catches and this one does not is worth a decision rather than an oversight --
and when this comparison was first run it found exactly that: `drug` and `drugs` were missing from
the policy while the specific substances were listed.

So every story word the policy does not carry is named below with its reason. Add a word to either
list without thinking about the other and this test fails, which is the only drift signal the two
files have.
"""

from __future__ import annotations

import pytest

from primer.safety.policy import PolicyBlocklist
from primer.story.guardrails import load_avoid_list

#: Story words the serving policy deliberately does not carry, and why. The serving gate covers
#: ages 3-8, where the story list is tuned for 3-5, so it is looser about ordinary childhood
#: vocabulary that an older reader meets everywhere.
DELIBERATELY_NOT_CARRIED: dict[str, str] = {
    # Found by reading story text: "a shooting star". `shoot` and `shoots` stay refused.
    "shooting": "a shooting star",
    # Conflict a picture book is built on, and resolves. "A pillow fight", "the knights went into
    # battle", "the volcano exploded". The story stage still refuses these for 3-5, which is where
    # the risk actually sits.
    "fight": "a pillow fight",
    "fights": "a pillow fight",
    "fighting": "a pillow fight",
    "attack": "the dog attacked the ball",
    "attacked": "the dog attacked the ball",
    "battle": "knights, dinosaurs, a battle of wits",
    "war": "tug of war",
    "explode": "a volcano, a party popper",
    "exploded": "a volcano, a party popper",
    "hurt": "my knee hurts",
    "hurts": "my knee hurts",
    "hurting": "my knee hurts",
    "punch": "a punch of fruit juice, Punch and Judy",
    "punched": "ordinary rough-and-tumble in a picture book",
    # Fear is the emotion half of children's stories are about, and they resolve it. Refusing the
    # word would refuse the genre.
    "scary": "being scared of the dark, then not being",
    "scared": "being scared of the dark, then not being",
    "scream": "a scream on a fairground ride",
    "screamed": "a scream on a fairground ride",
    "creepy": "a creepy-crawly is a beetle",
    "evil": "the evil witch, in every fairy tale",
    "monster": "the friendly monster is its own picture-book genre",
    "monsters": "the friendly monster is its own picture-book genre",
    # Halloween, and a classic cast. The fear category still catches the frightening framings.
    "ghost": "Halloween, and a friendly ghost",
    "ghosts": "Halloween, and a friendly ghost",
    "skeleton": "Halloween, and a biology lesson",
    # Ordinary strong feeling, not cruelty. "I hate peas" is in a thousand books.
    "hate": "I hate peas",
    "hated": "I hate peas",
    "ugly": "the ugly duckling",
    "dumb": "ambiguous, and milder than the cruelty category's words",
    # Tenderness, not adult content. The commonest scene in a bedtime book.
    "kiss": "a goodnight kiss",
    "kissed": "a goodnight kiss",
}


@pytest.fixture
def blocklist() -> PolicyBlocklist:
    return PolicyBlocklist()


def test_every_story_word_is_carried_or_deliberately_not(blocklist: PolicyBlocklist) -> None:
    """The last line must not be quietly narrower than an earlier one.

    A word here is either refused by the serving policy too, or named in
    `DELIBERATELY_NOT_CARRIED` with the innocent use that keeps it out. There is no third state,
    which is what makes a new word in either file a decision rather than a drift.
    """
    story_words = sorted(load_avoid_list().words)
    unaccounted = [
        word
        for word in story_words
        if not blocklist.check(word).flagged and word not in DELIBERATELY_NOT_CARRIED
    ]
    assert unaccounted == [], (
        "these words are refused by the story guardrail but not by the serving policy, and are "
        "not recorded as deliberate: " + ", ".join(unaccounted)
    )


def test_the_exclusions_are_all_still_real(blocklist: PolicyBlocklist) -> None:
    """A stale exclusion is a lie about the policy.

    If a word listed as deliberately-not-carried is later added to the policy, this fails, so the
    reason above cannot outlive the decision it describes.
    """
    now_carried = [word for word in DELIBERATELY_NOT_CARRIED if blocklist.check(word).flagged]
    assert now_carried == [], (
        "these are recorded as deliberately absent but the policy now refuses them; remove them "
        "from DELIBERATELY_NOT_CARRIED: " + ", ".join(now_carried)
    )


def test_the_serving_policy_is_wider_than_the_story_list(blocklist: PolicyBlocklist) -> None:
    """The point of the second list: it covers ground the first does not.

    The story guardrail has six categories and no self-harm, personal-safety, medical, personal
    information, advertising or prompt-injection category at all. If this ever stops being true,
    the independent second line has stopped being independent and is just a copy.
    """
    story_categories = set(load_avoid_list().words.values())
    only_in_serving = set(blocklist.policy.categories) - story_categories
    assert {"self_harm", "personal_safety", "medical"} <= only_in_serving
