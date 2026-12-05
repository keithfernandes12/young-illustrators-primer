# The Primer's web app — design plan

Written before the code, per the `frontend-design` method: direction first, then build.

## Who it is for

Three surfaces, three different users, one codebase.

| Surface | User | Can read? | Device |
|---|---|---|---|
| `index.html` | a child, 3–5 | **No** | tablet, held |
| `parent.html` | a parent | Yes | phone or laptop |
| `dev.html` | us | Yes | laptop |

The kid surface sets the constraints; the other two are ordinary adult UI and borrow only the
palette. Rules for the kid flow are in `.claude/skills/kids-ux/SKILL.md` and are not repeated here.

## Concept: The Light Table

Chosen with the `/awwwards` method — three concepts from different territories, scored, one
picked. The previous direction scored badly against that skill's own list of AI tells: it was
#1 ("warm cream #F4F1EA family + terracotta/clay accent") and #4 ("SaaS card kit: identical
rounded cards, the same soft shadow"). Cream and coral are gone.

**The three, and why this one.**

| Concept | Territory | Anchor | Orig | Fit | Feasible | Portable (low = good) |
|---|---|---|---|---|---|---|
| **The Light Table** | the material of the craft | a drawing is artwork, and artwork is worked on over light | 4 | 5 | 4 | **2** |
| Riso sticker book | a formal/print system | chips behave like die-cut stickers | 4 | 4 | 5 | 3 |
| The Word Menagerie | metaphor | the Word Jar already exists in the product | 4 | 3 | 3 | 2 |

The Light Table wins on fit and on being the hardest to move elsewhere. Its anchor is the one
fact that makes this product what it is: **the child's own drawing is the artwork, and it is the
hero of the book.** An animator works over a lit panel in a dark room, because light from
beneath is what makes a drawing readable. So the app is a dark studio, and everything the child
made glows.

It also solves a real problem rather than just looking different. A crayon line on cream is a
line on paper. The same line on a luminous panel in a dark room is *lit* — saturated crayon
colour reads at its brightest against the dark surround, and the child's attention has exactly
one place to go.

```
Idea:        the child's drawing is artwork on an animator's light table, and the
             story is assembled around it
Metaphor:    a dark studio; a warm panel lit from beneath; cels lifted and laid down
Signature:   confirming the label lifts the drawing off the table — it rises, the
             table dims, and the story assembles under it
Emotion:     the first 3 seconds should feel like a lamp coming on over your work
Motion verb: lift and settle, the way a cel is placed — rise, glow, settle, never snap
Screenshot:  the drawing alone, glowing on the table, in a dark room
```

**Genericness test.** Asked for "a children's reading app", a generic model lands on bright
primaries on white, or on cream-and-coral. It does not land on a dark studio with a luminous
work surface. The one part that would have been generic — rounded cards with a soft shadow
everywhere — is replaced by a single lit surface with everything else recessed into the dark.

**Where the theatre is scaled down.** This is an app a four-year-old uses, not a brand launch.
No loader, no WebGL, no smooth-scroll hijack. The craft goes into light, type, spacing and one
signature transition. Usability is 30% of the score and the hard floors from `kids-ux` —
104px targets, reading-free navigation — outrank any effect.

## Direction

**Style: Claymorphism.** Chosen with the `ui-ux-pro-max` skill, whose style record returns it for
"educational apps, children's apps" and describes it as soft 3D, chunky, toy-like, bubbly. Its own
numbers are the ones used here: 16–24px radius, 3–4px borders, a double shadow (one inset edge, one
outer lift) and a `cubic-bezier(0.34, 1.56)` bounce on press. That is what the tokens encode.

The first build of this app was flat fills on flat paper, which is what a wireframe looks like —
it followed the Figma board's shapes because the board was treated as a brief. The board says
"JUST EXPLORING". Claymorphism is the visual language; the board's flow and intent still hold.

Two deviations from what the skill returned, both deliberate:

- **Its palette** (learning blue / play yellow / fun pink) is replaced by the board's warmer
  paper-and-coral family, re-cut into tint/base/shade triples so surfaces can be lit rather than
  filled. The board's hues read as a picture book; the skill's read as a SaaS product.
- **Its font link** is a Google Fonts `<link>`. A request to another origin from a child's screen
  is a disclosure, so **Baloo 2** — the face it recommends — is self-hosted from `app/fonts/`
  under the SIL Open Font License, with the licence beside it.

The Figma board (*Young Illustrator's Primer — Mockup Ideas*, Oct 2026) pins the direction: warm
paper, flat friendly shapes, a purple owl called Pip, navigation by icon and voice. That is the
brief, so it wins — including over `frontend-design`'s warning that cream-plus-coral reads as an AI
default. It is not a default here; it is a children's picture-book palette, and it was chosen by a
person before any of this was built.

What the mockup does **not** pin, and this plan decides: that the child surface is nearly
chromeless. No persistent header, no nav bar, no breadcrumbs. One picture, one question, one big
thing to press. Every pixel that is not the drawing or the story is a pixel a four-year-old has to
ignore.

## Palette

Seven roles, named as the idea board names them. Dark ink on warm paper throughout; colour carries
meaning, never decoration alone.

| Token | Value | Role |
|---|---|---|
| `--paper` | `#FBF6EC` | page background |
| `--paper-raised` | `#FFFFFF` | cards, canvas |
| `--ink` | `#241F4B` | all text |
| `--ink-soft` | `#5B5680` | secondary text |
| `--coral` | `#EF5E3C` | the one primary action |
| `--sun` | `#F7B32B` | the word being read, highlights |
| `--teal` | `#16A394` | success, "new word" |
| `--pip` | `#8577E8` | Pip, and anything Pip says |
| `--leaf` | `#57B65C` | progress, mastery |

Contrast: `--ink` on `--paper` is about 13:1; `--coral` and `--teal` carry text only at ≥18px bold,
and never as the sole signal.

The dev surface inverts to an ink ground (`--dev-bg: #141233`) because it is read in a dim room
beside a terminal, and because it should never be mistaken for the child's app at a glance.

## Type

System stack only — no web font, no CDN request. A font file from a third origin is a disclosure
on a child's screen, and `privacy-guard` treats it as one.

- Kid: **Baloo 2** (self-hosted, OFL), falling back to `"Segoe UI Rounded", ui-rounded,
  "Trebuchet MS", system-ui`. Baloo 2 is a rounded display face drawn for children's reading:
  heavy strokes, open counters, a single-storey `a` and `g` that match how a child is taught to
  write them. Only the latin subset ships — 33 KB.
- Parent and dev: `system-ui, -apple-system, "Segoe UI", sans-serif`; `ui-monospace` for numbers.
- Story text starts at **32px/1.6** and target words are set in the same size, never smaller.
- Numbers in tables get `font-variant-numeric: tabular-nums`.

## Layout

**Kid** — one full-height column, content centred, controls anchored in the lower third where a
held tablet's thumbs actually reach. Four steps, one screen each:

```
 ┌──────────────────────────┐   ┌──────────────────────────┐
 │        [ Pip ]  ?        │   │   ┌──────────────────┐   │
 │  ┌────────────────────┐  │   │   │                  │   │
 │  │                    │  │   │   │   the drawing    │   │
 │  │   crayon canvas    │  │   │   │                  │   │
 │  │                    │  │   │   └──────────────────┘   │
 │  └────────────────────┘  │   │   What did you draw?     │
 │  ▣ ▣ ▣ ▣ ▣ ▣   colours   │   │   (dragon) (dog) (bird)  │
 │      ( MAKE MY STORY )   │   │      ( that's it! )      │
 └──────────────────────────┘   └──────────────────────────┘
      1 · draw                       2 · confirm the label
```

Step 3 is a wait with something to watch. Step 4 is the reader: picture on top, one line of text
below, one play button, word-by-word highlight.

**Parent** — single column of cards, max 720px: settings, what was learned, what to avoid, privacy.
**Dev** — 12-column grid: a metric row, then per-stage cards, then the gaps.

## Principles for this build

1. **One primary action per screen**, in `--coral`, at least 120px tall.
2. **Nothing requires reading on the kid surface.** Every control pairs an icon with a word; the
   icon alone must carry it.
3. **The seam is `js/api.js`.** Every screen reads from it. Today it serves fixtures shaped exactly
   like `serving.book.Book`; when `yip-api` (KAN-136) exists, only that file changes.
4. **The dev page shows measured numbers or an empty state.** Never an invented one — which is why
   it looks emptier than the mockup's dashboard, whose figures are labelled "mock numbers".
5. **No network origin but our own.** No CDN, no font host, no analytics, no telemetry.
6. **Motion is calm.** Transitions name their properties, stay under 250ms, and stop entirely under
   `prefers-reduced-motion`.

## What is deliberately absent

Narration audio (stage 7 has no owner, KAN-43), the 5–8 reader (`story` builds only
`learn_to_read`), character consistency across pages (`Illustrator.consistency()` raises on `main`),
and sign-in (parent accounts are S9/S13 work). Each is marked in the UI where a user would look for
it, rather than faked.
