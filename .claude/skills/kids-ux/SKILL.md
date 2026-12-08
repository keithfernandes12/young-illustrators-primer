---
name: kids-ux
description: The interaction rules for any screen a child aged 3–8 touches in Young Illustrator's Primer — touch-target size, icon-and-voice navigation, reading-free flows, refusal and error states, and the child-data constraints that bind the markup. Use before designing or building anything under app/ for the kid flow, when reviewing it, and whenever a design decision rests on what a child can read or reach. Parent and developer screens follow ordinary adult conventions instead.
---

# Designing for a reader who cannot read yet

Repo skills: `privacy-guard`, `web-design-guidelines`.

The product is for children aged 3–8 (`docs/project_scoping.md` §1). The youngest users cannot
read, cannot type, and cannot recover from a dead end on their own. Every rule below exists
because an adult convention fails for them.

Parent and developer screens are ordinary adult product UI. Apply this skill to the kid flow only,
and say which you are building before you start.

## Hard rules

**Primary child controls are at least 120 CSS px square. Nothing a child taps goes below 104.**
Nielsen Norman Group measured young children's targets at a physical **2 cm × 2 cm minimum** —
twice the linear size of the 1 cm square they recommend for adults, and four times its area —
after watching children fail to hit small controls.

Converting that to CSS pixels is where this goes wrong, so do it carefully. The `1in = 96px` of the
CSS spec is a print ratio; on a touch screen a CSS pixel is physically smaller, because the device
pixel ratio is chosen for legibility rather than to preserve inches. What matters is CSS px per
physical inch: the panel's ppi divided by its **physical** device pixels per CSS pixel. On the
three devices below that is the ratio the browser reports; it is not always, and the paragraph
after the table is about the one that catches people.

| Device | ppi / DPR | CSS px per inch | 2 cm is |
|---|---|---|---|
| Standard iPad | 264 / 2 | 132 | **104 px** |
| iPad mini, dense tablets | 326 / 2 | 163 | **128 px** |
| iPhone 13–15 | 460 / 3 | 153 | **121 px** |

So 120 px clears 2 cm on a standard iPad and sits just under it on a dense tablet and a current
phone, which is the right side of the line to be on. **104 is 2 cm on a standard iPad and less
than that everywhere else** — about 1.6 cm on a dense tablet, 1.7 cm on the phone row.

So the two numbers are not a range to pick from. The screen's **one primary action** takes 120,
which is the hard rule above and the "one primary action per screen" rule below saying the same
thing from two directions; every other thing a child taps takes 104, which is a floor and not a
target. Going under 104 is the exception that needs a reason, and there is no reason in this
product today.

Pairing a ppi with the wrong DPR is the easy mistake here, and it is the one that makes the floor
look generous: 326 ppi iPhones render at DPR 2, so there is no 326/3 device and no current phone
anywhere near 86 px.

The divisor is **physical device pixels per CSS pixel**, which is not always the DPR the browser
reports. The 5.5-inch Plus phones are the trap: `devicePixelRatio` is 3 and they lay out at
414 pt wide, but the 1242-pixel render is downsampled to a 1080-pixel panel, so the real divisor
is 1080 / 414 = 2.61 and 401 ppi gives 154 CSS px per inch — 2 cm is **121 px**, the same as the
iPhone row above, not the 105 px that dividing by 3 suggests.

Which is why this section gives a rule and three rows rather than a range over "every phone":
on Android the DPR moves with the user's own display-size setting, so there is no figure that
holds across the handsets in use. Measure the device you are worried about — compare
`screen.width × devicePixelRatio` with the **native pixel count** in its published specs, and if
they disagree the reported ratio is not the physical one. On the Plus that is 1242 against a
panel of 1080; on an iPhone 15 it is 1179 against 1179. The Figma idea board's "64px or more" is
about **1.2 cm** on an iPad — well under the floor, and the one number from the mockup not to
carry over.

Never write `2cm` in CSS to express this. The browser resolves physical units through the print
ratio, so `2cm` becomes 76 px and is too small on every device in that table. Write pixels.

Leave at least 12 px between adjacent targets so a fist-grip tap cannot land on two.

**One stated exception: words inside running story text.** They are tappable, so the floor applies
to their *height* — but not to their width. Forcing every word to a 104 px square turns a sentence
into a grid of tiles and wraps it mid-phrase, and word shape and phrase rhythm are precisely what
an emerging reader is learning to see; a reading app that destroys them fails at the thing it
exists to do. So a word gets the full 104 px of height, its own natural width plus padding (with a
56 px minimum so "a" and "is" stay comfortable), and the usual 12 px between neighbours. This is
the only place the floor is relaxed, it is relaxed in one dimension only, and it is written here
rather than left as a quiet decision in a stylesheet.

**Nothing on a child screen requires reading.** Navigation is icon and voice. Every control carries
a picture that means something without its label, and every screen can be driven by someone who
reads nothing. Text may be present — the whole point is learning to read — but it is never the
*only* way to understand a control.

**Every word on a story page is tappable**, and a tap speaks that word. This is the product's
teaching mechanism, not a nice-to-have.

Nothing in `src/primer/` speaks it yet — narration is stage 7 and KAN-43 has no owner — so until
it lands, the tap is wired to a stand-in that the UI labels as one. If that stand-in is the
browser's `speechSynthesis`, filter the voice list to `voice.localService === true`. The
network-backed voices (Chrome's "Google …" set) send the utterance to a server, and the utterance
is the child's story text and character name. That makes the voice picker a privacy decision, not
a preference.

If the filter leaves nothing — a device with no local voice — the tap stays, does its highlight,
and is silent. It does not fall back to a network voice and it does not disappear: a control that
vanishes on some devices is worse to learn than one that is quiet, and the highlight is still
teaching which word was touched.

**One primary action per screen.** The thing to do next is the biggest, highest-contrast element.
Secondary actions are smaller and quieter; destructive ones are not on child screens at all.

**No time pressure.** No countdowns, no auto-advance, no session timeouts, no disappearing toasts
carrying information the child needs. A child may stare at a page for two minutes.

**No dead ends.** Every screen has a visible way back that a non-reader can recognise — a
consistent icon in a consistent place. Never rely on the browser's back button.

**Errors are shown and spoken, never written.** A failure gets a picture and a voice line in words
a five-year-old knows. "Something went wrong. Try again?" is already too abstract; show the thing
that failed and the one button that retries. This overrides the Web Interface Guidelines' rule that
errors carry a written next step — true for parents and developers, wrong here.

**Sentence case, short words, no idiom.** Not Title Case. Write what a five-year-old would say.

**Motion is calm and interruptible.** Honour `prefers-reduced-motion`. No looping animation longer
than five seconds without a control to stop it. Never animate something the child is trying to tap.

## The two age modes

`StoryRequest.age_mode` carries these, and the UI must not invent a third.

| Mode | Ages | Reader shape |
|---|---|---|
| `learn_to_read` | 3–5 | Big picture, a handful of sight words, one line of text, one play button. **Built.** |
| `grow_vocabulary` | 5–8 | More text, tappable glossary with pronunciation, word collection. **Not built yet** — `story/interface.py` says "Only learn_to_read is built so far." |

Build the 3–5 reader first and completely. Treat the 5–8 reader as a second slice, and do not let
an unbuilt mode block the one that works.

## Child data binds the markup

`privacy-guard` is the authority and runs before every PR; these are the parts that change how you
write components. This list is the one to keep current: `web-design-guidelines`' override row
points here rather than repeating it. `Character`'s docstring carries the URL and object-name rule
itself; `StoryRequest.character_name` says only that it is never logged, so for that field the
rest of the rule lives here and nowhere else.

- **Never in a URL, a route, a query param, a log line, an analytics event or an object name:** the
  child's name (`StoryRequest.character_name` — it may be the child's own name), the drawing,
  **a book's title, page text or description** — generated from the drawing and the name, and
  about this child whether or not it repeats either — and `Character.embedding`, `crop_ref`,
  `mask_ref` and `keypoints`. Keep that state in the session.
  Route on an opaque id or nothing at all.
- **No third-party analytics, no ad SDK, no social embed, no font CDN.** Self-host fonts and assets.
  A request to another origin from a child's screen is a disclosure.
- **Read-aloud is off by default** — the *child reading aloud into the microphone*, which is
  what `docs/project_scoping.md` §2.4 means by the term and the only sense in which it is a
  default-off capture. **Not** the tap-to-speak narration above, which is the non-reading
  child's only way into the story and ships on. Gating that behind this toggle would remove
  the one path the 3–5 reader has. The audio is never stored — strictly, never stored unless
  the parent takes the separate storage opt-in that `docs/project_scoping.md` §2.4 describes. No
  slice builds that opt-in, so "never" is what to write components against today, and a PR that
  changes it has to change this line first. The parent panel must carry the promise "Speech is
  processed on the fly and deleted right away. Nothing is recorded." — that is copy this skill
  requires, not copy that exists; `app/` has no panel yet. If the UI cannot honour it end to end,
  the control does not ship.

## Build only what the backend can serve

`src/primer/serving/book.py` composes the stages through Protocols, and every area ships a Fake, so
the whole path runs with no weights and no network. Design against these, not against the mockup's
aspirations:

- **The label chips are real.** `Character.candidates` is a ranked `(label, confidence)` list and
  `top_labels(k)` returns the top k. That *is* the mockup's "ZIGGY IS A… Dragon / Dog / Robot"
  row. Show the top few as chips and let the child pick; never present one guess as fact. This is
  also why the recogniser is measured on top-5 rather than top-1.
- **A refusal is a required screen, and `safety.flagged` is what decides it.** Safety is checked
  twice, and the two checks return different shapes. The prompt check returns an empty `Story()`;
  the generated-story check returns the *populated* story alongside the flag
  (`src/primer/serving/book.py:111`). So a screen that asks "is there a story?" will happily
  render text that failed safety. Read the flag, never the story's absence: whenever
  `safety.flagged` is set, show the refusal state and suppress the story text, the illustrations
  and the narration, even when `Book.story` has pages in it. Design that state: calm, blameless,
  never implying the child did something wrong.
- **Narration has no owner** (KAN-43) and consistency is not measured for real books: `IllustratorModel`'s
  `consistency` (KAN-105) leaves a book with no parent-approved reference unjudged at 0.0, but `FakeIllustrator`'s
  (`interface.py:120`) returns a score and `build_book` calls it (`serving/book.py:143`), so
  `Book.consistency` is populated on the only path `app/` can run today and still means nothing.
  Anything depending on these is a labelled stand-in or is left out. Do not draw a progress bar
  for a stage that does not exist, and do not surface `Book.consistency` as a score.

## Before opening a PR

Run the `privacy-guard` skill. It owns the lint and its arguments, and `verify` runs the same
gate, so the invocation is deliberately not repeated here — a second copy is what goes stale when
the arguments change.

Then review the changed files with `web-design-guidelines`, honouring the overrides it lists, and
look at the result at the tablet and mobile viewport presets — this demographic is on a tablet, and
a layout that only works at desktop width has not been tested.

## Sources

- Apple's published tech specs, for the panel figures above:
  [iPhone 15](https://support.apple.com/en-us/111831) (2556-by-1179 at 460 ppi) and
  [iPhone 8 Plus](https://support.apple.com/en-us/111950) (1920-by-1080 at 401 ppi), both read
  2026-12-06. The two iPad rows come from the same place and have **not** been re-read; if one
  of them ever decides something, open it first.
- Nielsen Norman Group, [Children's UX: Physical Development](https://www.nngroup.com/articles/children-ux-physical-development/)
  (the 2 cm target figure) and [Kids' Cognition](https://www.nngroup.com/articles/kids-cognition/).
- The team's Figma, *Young Illustrator's Primer — Mockup Ideas*, 00 Idea board — the principles
  list and the kid flow. Exploratory, dated Oct 2026; its dashboard numbers are marked "mock".
- `docs/project_scoping.md` §2.4 (Data Rights and Privacy — COPPA, parent-owned accounts,
  verifiable parental consent) and §11's acceptance criterion "no PII in logs", plus
  `.claude/skills/privacy-guard/SKILL.md`.
