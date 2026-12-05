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

## Direction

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

- Kid: `"Trebuchet MS", "Segoe UI Rounded", ui-rounded, system-ui, sans-serif` — the rounded
  entries land on most tablets; Trebuchet is the widest-available fallback with a single-storey
  `a`-adjacent feel and generous counters.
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
