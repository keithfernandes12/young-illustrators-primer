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

REPO_ROOT = Path(__file__).resolve().parents[2]
APP = REPO_ROOT / "app"
PAGES = sorted(APP.glob("*.html"))
STYLES = sorted((APP / "css").glob("*.css"))
SCRIPTS = sorted((APP / "js").glob("*.js"))
FIXTURES = sorted((APP / "fixtures").glob("*.json"))

#: Stage ids whose figure was measured in a pull request this branch does not carry yet, each
#: with the PR that closes the exemption. Here rather than read out of `stages.json`, because a
#: number must not be able to excuse itself. **Empty, and that is the goal** -- `drawing` sat here
#: for PR #89 and came off when the merge brought the card in, which the test demanded rather than
#: waited for: it fails while an entry claims a figure that is in the tree.
AWAITING_MERGE: dict[str, str] = {}

#: The one http(s) string that is not a network request: SVG's namespace, which is an identifier.
SVG_NS = "http://www.w3.org/2000/svg"
URL = re.compile(r"https?://[^\s\"')]+")


def read(path: Path) -> str:
    return path.read_text(encoding="utf-8")


def test_the_app_is_where_the_tests_think_it_is():
    assert PAGES, "no pages found under app/"
    assert {path.name for path in PAGES} >= {
        "account.html",
        "dashboard.html",
        "dev.html",
        "index.html",
        "library.html",
        "parent.html",
    }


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


#: Controls the owner has taken below the floor, with the date and the smallest size allowed.
#:
#: **An entry here is a decision, not a workaround.** Adding one weakens a rule drawn from
#: measurements of children missing small targets, so it carries who decided and why, and the
#: test still holds every other control to the floor. Removing an entry is always safe.
FLOOR_EXCEPTIONS = {
    # The owner asked for the crayon row 10% smaller to give the drawing table more room
    # (2026-12-08). Allowed here and not for the other six controls because a crayon is the most
    # forgiving target on the screen: the colours sit in a row 12px apart, so a miss lands on a
    # neighbouring colour rather than on nothing, and one stroke undoes it. The buttons that
    # leave the screen or send the story keep the floor.
    ".crayon": 94,
}


def test_no_child_control_is_sized_below_the_floor():
    """A child control may be bigger than the floor; it may never be smaller.

    The failure this catches is someone shaving pixels off a control to make a row fit, which
    moves it under the floor without anyone noticing it was a floor. A literal *above* the floor
    is fine -- `min-width: 300px` on the refusal button makes it larger, not smaller.

    An owner may still decide to go under, and `FLOOR_EXCEPTIONS` is where that is written down.
    The exception is a floor of its own: a control listed there may not drift further down
    either, so this keeps biting after the decision.
    """
    floor = int(re.search(r"--tap-min:\s*(\d+)px", read(APP / "css" / "tokens.css")).group(1))
    offenders: list[str] = []
    for rule in RULE.finditer(read(APP / "css" / "kid.css")):
        selector = rule.group("selector").strip().splitlines()[-1].strip()
        matched = [control for control in KID_CONTROLS if control in selector]
        if not matched:
            continue
        allowed = min((FLOOR_EXCEPTIONS.get(control, floor) for control in matched), default=floor)
        for prop, value in re.findall(
            r"((?:min-)?(?:width|height)):\s*([^;]+);", rule.group("body")
        ):
            value = value.strip()
            if re.fullmatch(r"\d+px", value) and int(value.rstrip("px")) < allowed:
                offenders.append(f"{selector} {{ {prop}: {value} }} (floor here: {allowed}px)")
    assert not offenders, (
        f"a child control is sized below its floor: {offenders}; size it from "
        f"var(--tap-min) or var(--tap-primary), or record the owner's decision in "
        f"FLOOR_EXCEPTIONS"
    )


def test_the_floor_exceptions_are_each_a_deliberate_climbdown():
    """Each exception is below the floor and above nothing: a typo must not open the gate.

    Without this, `".crayon": 9` would pass the test above and ship a target a child cannot hit.
    """
    floor = int(re.search(r"--tap-min:\s*(\d+)px", read(APP / "css" / "tokens.css")).group(1))
    for control, allowed in FLOOR_EXCEPTIONS.items():
        assert allowed < floor, f"{control} is not an exception at {allowed}px; remove it"
        # 88px is 10% under the 2cm that `kids-ux` converts to 104 on a standard iPad. Below
        # that nobody has measured anything, and the row would be guesswork rather than a cost.
        assert allowed >= 88, f"{control} at {allowed}px is past what the owner agreed to"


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


#: The only two values allowed in a URL, and only because of what they are: opaque random
#: UUIDv4 identifiers, derived from nothing. `docs/briefs/app-database-and-bookshelf.md` section
#: 11 permits exactly these and then says it is the line that must not move.
URL_PARAMS = {"child", "book"}

#: Anything derived from the child or their work. None of it may reach a URL, a log, an object
#: name or an email -- a URL survives into history, referrers and server request logs.
DERIVED = re.compile(
    r"[?&][a-z_]*(nickname|name|label|subject|description|title|drawing|age|avatar|theme)=",
    re.IGNORECASE,
)


@pytest.mark.parametrize("path", SCRIPTS, ids=lambda p: p.name)
def test_only_opaque_ids_reach_the_address_bar(path: Path):
    """A URL outlives the tab, so what goes in one has to carry nothing.

    The rule used to be "no URL state at all", which held while the app was one page with a
    step machine. Several children and a shelf per child need a way to say *which* child, and
    the brief answers it the same way the schema does: a random UUIDv4 identifies the row and
    says nothing about whoever it belongs to. So the rule is now about what the value *is*,
    which is the thing that was ever load-bearing.
    """
    text = read(path)
    reads = re.compile(r'(?:searchParams|URLSearchParams\([^)]*\))[^\n]*?get\("([a-z_]+)"\)')
    for match in reads.finditer(text):
        assert match.group(1) in URL_PARAMS, (
            f"{path.name} reads {match.group(1)!r} from the URL; only {sorted(URL_PARAMS)} are opaque ids"
        )
    assert not DERIVED.search(text), (
        f"{path.name} puts something derived from the child into a URL"
    )


@pytest.mark.parametrize("path", SCRIPTS, ids=lambda p: p.name)
def test_an_id_in_a_url_is_always_encoded(path: Path):
    """Every id written into a URL goes through encodeURIComponent.

    Not because a UUID needs escaping -- it does not -- but because the day one of these is
    built from something else, the escaping is already there and the review is about whether
    the value belongs in a URL at all, which is the question worth having.
    """
    text = read(path)
    for match in re.finditer(r"[?&](?:child|book)=\$\{([^}]+)\}", text):
        assert "encodeURIComponent" in match.group(1), (
            f"{path.name} interpolates {match.group(1)} into a URL unencoded"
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


# --- Themes --------------------------------------------------------------------------------
#
# A theme redecorates the room and never touches the table. Both halves of that sentence are
# checked here rather than by eye, because a theme is the easiest thing in this codebase to add
# in a hurry and the failure -- a crayon that stops reading on the panel a child draws on -- is
# invisible until somebody looks at a drawing in that theme.

THEMES_CSS = APP / "css" / "themes.css"

#: `app/DESIGN.md` records the base palette at these ratios, and the database brief says a theme
#: that does not clear them does not ship.
GLOW_ON_GROUND = 11.6
INK_ON_GLOW = 11.4

#: The light table and what is tuned against it. A theme that moves any of these breaks every
#: crayon at once: `tokens.css` says the crayon hues are measured against that exact near-white.
LOCKED = re.compile(r"--(table|table-warm|table-edge|ink|ink-soft|crayon-[a-z]+|tap-[a-z]+)\s*:")

THEME_BLOCK = re.compile(r'\[data-theme="([a-z]+)"\]\s*\{([^}]*)\}', re.DOTALL)
DECLARATION = re.compile(r"(--[a-z-]+)\s*:\s*([^;]+);")


def _luminance(hex_colour: str) -> float:
    hex_colour = hex_colour.lstrip("#")
    channels = (int(hex_colour[i : i + 2], 16) / 255 for i in (0, 2, 4))
    linear = [c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4 for c in channels]
    return 0.2126 * linear[0] + 0.7152 * linear[1] + 0.0722 * linear[2]


def contrast(one: str, other: str) -> float:
    a, b = _luminance(one), _luminance(other)
    return (max(a, b) + 0.05) / (min(a, b) + 0.05)


def theme_blocks() -> dict[str, dict[str, str]]:
    text = read(THEMES_CSS)
    return {
        name: dict(DECLARATION.findall(body)) for name, body in THEME_BLOCK.findall(text)
    }


#: Every theme, written once. The server's `store.THEMES` and the parent's picker in
#: `dashboard.js` carry the same list, and a slug in one but not the others is a child whose
#: shelf silently falls back to the default.
THEME_SLUGS = {
    "moonrise",
    "reef",
    "fernback",
    "thistle",
    "lanternwood",
    "starfield",
    "puddleday",
    "ballroom",
    "comicboom",
}


def test_every_theme_is_all_there():
    assert set(theme_blocks()) == THEME_SLUGS


def test_the_picker_offers_exactly_the_themes_that_exist():
    """A theme the parent can pick and the CSS does not define is an invisible failure."""
    picker = read(APP / "js" / "dashboard.js")
    block = re.search(r"const THEMES = \{(.*?)\};", picker, re.DOTALL)
    assert block, "dashboard.js no longer lists the themes"
    assert set(re.findall(r"^\s*([a-z]+):", block.group(1), re.MULTILINE)) == THEME_SLUGS

    # The add-a-child form writes its options in the markup rather than from the map above, so
    # the two drift apart silently: a theme added to the script alone cannot be chosen for a new
    # child, and one added to the markup alone shows a slug where its name should be.
    markup = read(APP / "dashboard.html")
    select = re.search(r'<select id="add-theme">(.*?)</select>', markup, re.DOTALL)
    assert select, "dashboard.html no longer offers a theme when a child is added"
    assert set(re.findall(r'value="([a-z]+)"', select.group(1))) == THEME_SLUGS


@pytest.mark.parametrize("name", sorted(theme_blocks()))
def test_a_theme_ships_the_display_face_it_names(name: str):
    """Self-hosted, licensed, and actually present.

    A missing file falls back to Baloo 2 and looks deliberate, so only this catches it. The
    licence is checked here too: a font file in a public repository without one is the kind of
    omission that is nobody's job to notice.
    """
    face = theme_blocks()[name].get("--font-display", "")
    family = re.match(r'"([^"]+)"', face)
    assert family, f"{name} names no display face"
    slug = family.group(1).lower().replace(" ", "")
    assert (APP / "fonts" / f"{slug}.woff2").is_file(), f"{name}: {slug}.woff2 is not shipped"
    assert (APP / "fonts" / f"{slug}-LICENSE.txt").is_file(), f"{slug} ships no licence"
    faces = read(APP / "css" / "tokens.css")
    assert f'font-family: "{family.group(1)}"' in faces, f"{family.group(1)} has no @font-face"


@pytest.mark.parametrize("name", sorted(theme_blocks()))
def test_a_theme_clears_the_contrast_floors(name: str):
    """The lamp may shift -- cooler for Moonrise, warmer for Lanternwood -- but not this far."""
    block = theme_blocks()[name]
    ground, glow = block["--ground"].strip(), block["--glow"].strip()
    ink = "#1b1024"  # --ink, which no theme may move; the next test is what holds that
    assert contrast(glow, ground) >= GLOW_ON_GROUND, (
        f"{name}: --glow on --ground is {contrast(glow, ground):.2f}:1, under {GLOW_ON_GROUND}"
    )
    assert contrast(ink, glow) >= INK_ON_GLOW, (
        f"{name}: --ink on --glow is {contrast(ink, glow):.2f}:1, under {INK_ON_GLOW}"
    )


@pytest.mark.parametrize("name", sorted(theme_blocks()))
def test_a_theme_never_touches_the_light_table(name: str):
    """The room is the theme's; the table is the child's work and is not up for redecoration."""
    body = theme_blocks()[name]
    offenders = [key for key in body if LOCKED.match(f"{key}:")]
    assert not offenders, f"{name} overrides {offenders}, which belong to the table, not the room"


@pytest.mark.parametrize("name", sorted(theme_blocks()))
def test_a_theme_ships_the_scene_it_names(name: str):
    """A missing file is a silent fallback to the gradient, which looks fine and is wrong."""
    scene = theme_blocks()[name].get("--scene", "")
    match = re.search(r'url\("([^"]+)"\)', scene)
    assert match, f"{name} has no --scene"
    path = (APP / "css" / match.group(1)).resolve()
    assert path.is_file(), f"{name} points at {match.group(1)}, which is not there"
    assert 'aria-label="' in path.read_text(encoding="utf-8"), (
        f"{path.name} has no aria-label; a backdrop still has to say what it is"
    )


#: The two places a theme slug may be written in script. `api.js` holds `applyTheme`, which sets
#: an attribute and has the fallback; `dashboard.js` holds the parent's picker, which lists them.
#: Anywhere else -- and especially anything shaped like a request to a model -- is the leak the
#: brief's section 9 exists to refuse: a decoration silently steering what a child reads.
THEME_AWARE = {"api.js", "dashboard.js"}


def test_no_theme_slug_reaches_anything_that_generates():
    for path in SCRIPTS:
        text = read(path)
        for slug in sorted(THEME_SLUGS):
            if slug not in text:
                continue
            assert path.name in THEME_AWARE, (
                f"{path.name} names the theme {slug!r}; only {sorted(THEME_AWARE)} may"
            )


def test_no_script_writes_an_inline_style_attribute():
    """The served policy is `style-src 'self'`, and CSP 3 applies it to the style *attribute*.

    `app/js/dev.js` built its metric bars with `style="width:…%"` inside `innerHTML`. The browser
    dropped every one of them, and because `.bar-fill` styles only its height, a blocked width
    rendered as a *full* bar -- a stage scoring 0.0 against a target of 1.0 drew as a complete red
    one. Nobody caught it by reading, and the demo harness repeats the same policy, so it was
    broken in the one place the app is now run.

    Positions belong in CSS custom properties set through `style.setProperty`, which is CSSOM and
    is not governed by the policy. This test is the cheap half of what would otherwise need a
    served page and a console reader.
    """
    offenders = []
    for path in sorted((APP / "js").glob("*.js")):
        for number, line in enumerate(read(path).splitlines(), 1):
            stripped = line.strip()
            if stripped.startswith(("*", "//", "/*")):
                continue  # the note explaining this rule quotes the thing it forbids
            # `setAttribute("style", ...)` is the same attribute by another route and the
            # policy drops it identically -- and it is what someone reaches for on being told
            # the literal attribute is not allowed. `style.setProperty` and `style.width =`
            # stay allowed: CSSOM is not governed by `style-src`.
            if 'style="' in line or "style='" in line or 'setAttribute("style"' in line:
                offenders.append(f"{path.name}:{number} {stripped[:70]}")
    assert offenders == [], (
        "these write a style attribute the CSP will drop; use style.setProperty instead:\n  "
        + "\n  ".join(offenders)
    )


def test_every_dev_number_is_in_the_file_it_cites():
    """The weaker version of this test is how an invented figure got onto the page.

    `test_every_dev_number_names_its_source` asserts only that the `source` string *mentions* a
    card, so it passed for `41.0` -- a value in no committed file, on a page whose own words are
    "Nothing here is estimated". Naming a source is not the same as agreeing with it.

    A figure measured in a pull request that is not merged here yet cannot be checked against
    this tree. Those are exempt, but the exemption lives in `AWAITING_MERGE` rather than in the
    `source` string: the first version of this test read the string, so any figure could exempt
    itself by appending "PR #999" to its own provenance -- which is the shape of the defect the
    test was written for. The list closes itself when the merge arrives.
    """
    stages = json.loads(read(APP / "fixtures" / "stages.json"))["stages"]
    for stage in stages:
        if stage["value"] is None:
            continue
        source = stage["source"]
        cited = [
            part.strip().rstrip(",;")
            for part in re.split(r"[;,\s]+", source)
            if part.strip().rstrip(",;").endswith((".md", ".py")) or "docs/" in part
        ]
        shown = f"{stage['value']:g}"
        if not cited:
            raise AssertionError(f"{stage['id']}: {source!r} names no file in the tree")
        bodies = [read(REPO_ROOT / name) for name in cited if (REPO_ROOT / name).is_file()]
        assert bodies, f"{stage['id']}: {cited} is not in the tree"
        present = any(shown in body for body in bodies)
        awaited = AWAITING_MERGE.get(stage["id"])
        if awaited:
            assert awaited in source, (
                f"{stage['id']} is exempt pending {awaited}; its source must say so, and says"
                f" {source!r}"
            )
            assert not present, (
                f"{stage['id']}: {shown} is in {cited} now -- delete its line from"
                " AWAITING_MERGE so the figure is checked like every other one"
            )
            continue
        assert present, f"{stage['id']}: the page shows {shown} and {cited} does not contain it"


def test_no_script_keeps_a_credential_in_web_storage():
    """`account.js` kept the parent's password in `sessionStorage` so a later step could sign in.

    That step had already signed in, so the copy bought nothing, and it was cleared on exactly
    one path -- abandoning the verification screen left a plain-text password on the device the
    parent gate exists to defend. Web storage is readable by every script on the page and has no
    expiry; the session cookie is the credential, and anything that needs to know asks the server.

    Both ways from the call, not forward only: the original wrote `JSON.stringify({ email,
    password })` inside the call, but `const resume = { email, password };` on the line above is
    the same mistake and a forward-only window reads straight past it. Whole lines rather than a
    character window, because a character window starts mid-line and cannot tell whether what it
    landed in is code or the comment explaining this rule -- `account.js` has to name the
    password to say why it is gone. It is a text scan standing in for a test runner this project
    does not have, so it catches the shape and does not prove the absence.
    """
    forbidden = re.compile(r"password|secret|credential|\btoken\b", re.IGNORECASE)
    offenders = []
    for path in SCRIPTS:
        lines = read(path).splitlines()
        for number, line in enumerate(lines):
            if not re.search(r"(?:session|local)Storage\.setItem\(", line):
                continue
            near = lines[max(0, number - 3) : number + 4]
            code = [one for one in near if not one.strip().startswith(("*", "//", "/*"))]
            found = forbidden.search("\n".join(code))
            if found:
                offenders.append(
                    f"{path.name}:{number + 1} puts {found.group(0)!r} into web storage"
                )
    assert offenders == [], (
        "keep it in the session cookie instead:\n  " + "\n  ".join(offenders)
    )


def test_no_script_sets_an_image_source_to_an_empty_string():
    """`<img src="">` resolves to the document URL, fetches the HTML and fails as an image.

    `kid.js` reached for `book.drawing_ref || ""` on the reading screen, and the deletion work in
    this PR made that a state the product advertises rather than a defensive branch: withdrawing
    consent nulls `drawing_ref` on every surviving book, and the consent screen invites exactly
    that. The result was a broken-image icon where the child's own picture had been. `library.js`
    guards its two tiles by not creating the element; the reader hides it.
    """
    offenders = []
    for path in SCRIPTS:
        for number, line in enumerate(read(path).splitlines(), 1):
            stripped = line.strip()
            if stripped.startswith(("*", "//", "/*")):
                continue  # the note explaining this rule quotes the thing it forbids
            # `??` as well as `||`: `kid.js` and `library.js` both reach for the nullish
            # coalescer elsewhere, so it is the spelling the next version of this would use.
            if re.search(r"\.src\s*=.*(?:\|\||\?\?)\s*(\"\"|'')", line):
                offenders.append(f"{path.name}:{number} {stripped[:70]}")
    assert offenders == [], (
        "an empty src is a request for the page itself; hide the element instead:\n  "
        + "\n  ".join(offenders)
    )


def test_the_read_aloud_switch_does_not_answer_a_tap():
    """The page said "Not wired yet" and the switch beside it answered taps anyway.

    It persisted `read_aloud`, announced "Read-aloud is on", and nothing anywhere consumed the
    value -- `grep` finds it in `parent.js`, which writes it and reads it back into the checkbox,
    and in the store's own plumbing, and nowhere else. A parent who turns a *recording* switch off
    has to be right about what happened, and the only thing telling them they were was the switch.
    `kids-ux`: "If the UI cannot honour it end to end, the control does not ship." The age mode
    beside it has shipped `disabled` with a badge since the first commit; this now matches it.

    Pinned to this control rather than written as a rule, deliberately. The general form -- a
    control that writes a setting nothing reads -- is not visible in the markup, and the rule I
    tried first ("a card with a `.not-built` badge holds no live controls") flagged seven working
    controls, because a badge can describe the *output* of a stage rather than the control: the
    reading screen says painted illustrations are not built while its page-turn buttons work.
    """
    markup = read(APP / "parent.html")
    [tag] = re.findall(r'<input[^>]*id="read-aloud"[^>]*>', markup)
    assert "disabled" in tag, f"the read-aloud switch is live again: {' '.join(tag.split())}"
    code = [
        line
        for line in read(APP / "js" / "parent.js").splitlines()
        if not line.strip().startswith(("*", "//", "/*"))
    ]
    assert not [line for line in code if "read_aloud:" in line], (
        "parent.js writes read_aloud again; nothing consumes it, so the switch would lie"
    )
