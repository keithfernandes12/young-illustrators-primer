"""The rules in `.claude/skills/kids-ux/SKILL.md`, enforced rather than described.

There is no Node toolchain on this project, so the frontend has no unit test runner of its own.
These tests read the shipped files directly, which is enough for the rules that actually bite:
a touch target shrunk to make a layout fit, an icon button that lost its label, a font CDN added
for convenience. Each of those is a quiet regression that review misses and a four-year-old does
not.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

APP = Path(__file__).resolve().parents[2] / "app"
PAGES = sorted(APP.glob("*.html"))
STYLES = sorted((APP / "css").glob("*.css"))
SCRIPTS = sorted((APP / "js").glob("*.js"))
FIXTURES = sorted((APP / "fixtures").glob("*.json"))

#: The one http(s) string that is not a network request: SVG's namespace, which is an identifier.
SVG_NS = "http://www.w3.org/2000/svg"
URL = re.compile(r"https?://[^\s\"')]+")


def read(path: Path) -> str:
    return path.read_text(encoding="utf-8")


def test_the_app_is_where_the_tests_think_it_is():
    assert PAGES, "no pages found under app/"
    assert {path.name for path in PAGES} >= {"index.html", "parent.html", "dev.html"}


# --- Nothing is fetched from another origin ----------------------------------------------


@pytest.mark.parametrize(
    "path", PAGES + STYLES + SCRIPTS, ids=lambda p: f"{p.parent.name}/{p.name}"
)
def test_no_request_leaves_our_own_origin(path: Path):
    """A font host or a CDN on a child's screen is a disclosure, not a convenience.

    `privacy-guard` says it, `kids-ux` repeats it, and the deployed CSP refuses it -- but the CSP
    only protects the deployment, so the rule is checked here too.
    """
    offenders = [url for url in URL.findall(read(path)) if not url.startswith(SVG_NS)]
    assert not offenders, f"{path.name} reaches another origin: {offenders}"


# --- Touch targets -------------------------------------------------------------------------


def test_the_touch_floor_matches_the_measured_guidance():
    """2cm physical, converted at a tablet's CSS px per inch; see kids-ux for the arithmetic.

    Written as a test because the failure mode is someone shaving 20px off to fit a layout.
    """
    tokens = read(APP / "css" / "tokens.css")
    floor = int(re.search(r"--tap-min:\s*(\d+)px", tokens).group(1))
    primary = int(re.search(r"--tap-primary:\s*(\d+)px", tokens).group(1))
    assert floor >= 104, f"--tap-min is {floor}px; 2cm is about 104px on a standard iPad"
    assert primary >= 120, f"--tap-primary is {primary}px, below the 120px the skill sets"
    assert primary >= floor


#: Selectors on the child surface that a finger lands on. Layout boxes are deliberately absent:
#: a max-width on the page or a min-height on the canvas is not a touch target.
KID_CONTROLS = (".crayon", ".tool", ".back", ".go", ".chip", ".reader-btn", ".reader-play")

RULE = re.compile(r"(?P<selector>[^{}]+)\{(?P<body>[^{}]*)\}", re.DOTALL)


def test_no_child_control_is_sized_below_the_floor():
    """A child control may be bigger than the floor; it may never be smaller.

    The failure this catches is someone shaving pixels off a control to make a row fit, which
    moves it under the floor without anyone noticing it was a floor. A literal *above* the floor
    is fine -- `min-width: 300px` on the refusal button makes it larger, not smaller.
    """
    floor = int(re.search(r"--tap-min:\s*(\d+)px", read(APP / "css" / "tokens.css")).group(1))
    offenders: list[str] = []
    for rule in RULE.finditer(read(APP / "css" / "kid.css")):
        selector = rule.group("selector").strip().splitlines()[-1].strip()
        if not any(control in selector for control in KID_CONTROLS):
            continue
        for prop, value in re.findall(
            r"((?:min-)?(?:width|height)):\s*([^;]+);", rule.group("body")
        ):
            value = value.strip()
            if re.fullmatch(r"\d+px", value) and int(value.rstrip("px")) < floor:
                offenders.append(f"{selector} {{ {prop}: {value} }}")
    assert not offenders, (
        f"a child control is sized below the {floor}px floor: {offenders}; size it from "
        f"var(--tap-min) or var(--tap-primary)"
    )


def test_story_words_keep_the_full_touch_height():
    """The one place the floor is relaxed, and only in one dimension.

    `kids-ux` allows a story word its natural width so the sentence still reads as a sentence,
    but never its height: a short target is the one that gets missed. Pinned here so "relax the
    width" cannot quietly become "relax the rule".
    """
    kid = read(APP / "css" / "kid.css")
    rule = next(r for r in RULE.finditer(kid) if r.group("selector").strip().endswith(".word"))
    body = rule.group("body")
    assert "min-height: var(--tap-min)" in body, (
        ".word must keep the full --tap-min height; only its width may be natural"
    )
    gap = re.search(r"\.page-text\s*\{[^}]*gap:\s*([^;]+);", kid, re.DOTALL)
    assert gap and "--tap-gap" in gap.group(1), (
        "words need --tap-gap between them so a fist-grip tap cannot land on two"
    )


# --- Accessibility -------------------------------------------------------------------------


BUTTON = re.compile(r"<button\b(?P<attrs>[^>]*)>(?P<body>.*?)</button>", re.DOTALL)
TAG = re.compile(r"<[^>]+>")


@pytest.mark.parametrize("path", PAGES, ids=lambda p: p.name)
def test_every_button_says_what_it_does(path: Path):
    """This UI navigates by icon, so a button whose only child is an SVG needs an aria-label."""
    for match in BUTTON.finditer(read(path)):
        words = TAG.sub("", match.group("body")).strip()
        has_label = "aria-label=" in match.group("attrs")
        assert words or has_label, (
            f"{path.name}: a button has no words and no aria-label: "
            f"<button{match.group('attrs')[:90]}>"
        )


@pytest.mark.parametrize("path", PAGES, ids=lambda p: p.name)
def test_decorative_pictures_are_hidden_from_screen_readers(path: Path):
    """An SVG inside a labelled button is decoration; read aloud it is noise."""
    for svg in re.finditer(r"<svg\b([^>]*)>", read(path)):
        attrs = svg.group(1)
        labelled = "aria-label=" in attrs or 'role="img"' in attrs
        assert 'aria-hidden="true"' in attrs or labelled, (
            f"{path.name}: an <svg> is neither aria-hidden nor labelled: {attrs[:90]}"
        )


@pytest.mark.parametrize("path", PAGES, ids=lambda p: p.name)
def test_each_page_has_one_h1_and_a_working_skip_link(path: Path):
    text = read(path)
    assert text.count("<h1") == 1, (
        f"{path.name} has {text.count('<h1')} h1 elements; the child flow's steps are screens "
        f"within one document, so they are h2 under a single h1"
    )
    links = re.findall(r'class="skip-link"\s+href="#([^"]+)"', text)
    assert links, f"{path.name} has no skip link"
    for href in links:
        assert f'id="{href}"' in text, f"{path.name}: skip link points at missing #{href}"
        # A plain section is not focusable, so the skip would move the viewport but not focus.
        target = re.search(rf'<[^>]*id="{href}"([^>]*)>', text)
        assert 'tabindex="-1"' in target.group(1), (
            f"{path.name}: skip target #{href} needs tabindex=\"-1\" to actually take focus"
        )


@pytest.mark.parametrize("path", PAGES, ids=lambda p: p.name)
def test_images_declare_their_size(path: Path):
    """Without intrinsic dimensions the page jumps as the drawing arrives (CLS)."""
    for img in re.finditer(r"<img\b([^>]*)>", read(path)):
        attrs = img.group(1)
        assert "width=" in attrs and "height=" in attrs, (
            f"{path.name}: <img> has no width/height: {attrs[:80]}"
        )


# --- Anti-patterns the guidelines call out -------------------------------------------------


@pytest.mark.parametrize("path", STYLES, ids=lambda p: p.name)
def test_no_blanket_transitions(path: Path):
    assert "transition: all" not in read(path), f"{path.name}: list the properties explicitly"


@pytest.mark.parametrize("path", STYLES, ids=lambda p: p.name)
def test_focus_is_never_removed_without_a_replacement(path: Path):
    text = read(path)
    if "outline: none" in text or "outline:none" in text:
        assert "focus-visible" in text, f"{path.name} removes focus without replacing it"


def test_motion_stops_for_anyone_who_asked_it_to():
    """Every keyframe animation needs a reduced-motion escape; a child's screen especially."""
    for path in STYLES:
        text = read(path)
        if "animation:" in text:
            assert "prefers-reduced-motion" in text, (
                f"{path.name} animates without a prefers-reduced-motion branch"
            )


# --- Child data ----------------------------------------------------------------------------


@pytest.mark.parametrize("path", SCRIPTS, ids=lambda p: p.name)
def test_nothing_about_the_child_is_put_in_the_address_bar(path: Path):
    """`Character` and `StoryRequest` both say their fields are child data; a URL outlives the tab.

    The flow is step-based in memory precisely so there is no router to leak into.
    """
    text = read(path)
    for forbidden in ("history.pushState", "history.replaceState", "location.hash =", "URLSearchParams"):
        assert forbidden not in text, (
            f"{path.name} writes to the URL ({forbidden}); keep child state in the session"
        )


# --- Fixtures ------------------------------------------------------------------------------


@pytest.mark.parametrize("path", FIXTURES, ids=lambda p: p.name)
def test_fixtures_parse_and_say_what_they_mirror(path: Path):
    data = json.loads(read(path))
    assert "_note" in data or "_shape" in data, (
        f"{path.name} should say which dataclass it mirrors, or where its numbers came from"
    )


def test_every_dev_number_names_its_source():
    """The dev page's whole claim is that its figures are measured. Each one cites where from."""
    stages = json.loads(read(APP / "fixtures" / "stages.json"))["stages"]
    for stage in stages:
        assert stage["source"], f"stage {stage['id']} has no source"
        if stage["value"] is not None:
            assert any(
                mark in stage["source"] for mark in ("CARD.md", "docs/", "src/", "PR #")
            ), f"stage {stage['id']} quotes a number but not a committed file"
