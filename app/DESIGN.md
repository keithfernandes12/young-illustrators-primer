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

The Figma board (*Young Illustrator's Primer — Mockup Ideas*, Oct 2026) pins the **flow and the
intent**: draw a hero, tell Pip about them, a story appears, read and collect words; navigation by
icon and voice; a purple owl called Pip. All of that still holds and is not up for revision here.

It does **not** pin the look, and its own header says "JUST EXPLORING". Two earlier passes treated
it as if it did, and both landed on something generic — first flat fills on flat paper, then the
same shapes in soft 3D. Warm cream with a terracotta accent is the first item on the `/awwwards`
skill's list of AI tells, and a kit of identical rounded cards with one soft shadow is the fourth.

So the look is decided by the concept above instead: **a dark studio, a warm panel lit from
beneath, and everything the child made glowing on it.** Cream grounds, coral accents and the clay
treatment are all gone.

What the mockup also does not pin, and this plan decides: the child surface is nearly chromeless.
No persistent header, no nav bar, no breadcrumbs. One picture, one question, one big thing to
press. Every pixel that is not the drawing or the story is a pixel a four-year-old has to ignore.

## Palette

Organised by **role**, not by hue: ground, table, ink, line, glow. One warm light source does
glow, accent and focus ring, so the room has a single lamp rather than a set of brand colours.

| Token | Value | Role |
|---|---|---|
| `--ground` | `#16101f` | the studio; the page itself |
| `--ground-raised` | `#221834` | a control sitting in the room |
| `--table` | `#fff7e8` | the light table — the one bright surface |
| `--table-warm` | `#ffeccb` | its warmer lower edge |
| `--ink` | `#1b1024` | text **on** the table |
| `--room-text` | `#f3ecff` | text in the dark room |
| `--room-text-soft` | `#b3a4cc` | secondary text in the room |
| `--glow` | `#ffc247` | the lamp: primary action, focus ring, highlight |
| `--line` | `#3a2d52` | edges in the room |

**The crayons are a separate set**, because they are the child's materials rather than the
interface's. They are tuned for the table they are drawn on, not for the room, and every one
clears 4.5:1 against it: ink `#241a3d`, red `#cf2f26`, sun `#a85c05`, leaf `#1f7a35`, sea
`#0a7187`, grape `#6b2fc9`.

That tuning makes them too dark to carry meaning on the dark ground — `--crayon-grape` measures
2.37:1 on a panel, under the 3:1 a graphical element needs — so the room has its own lifted pair,
`--room-sea #39c7e0` and `--room-grape #a06bff`. **Never use a crayon as a UI accent in the room,
and never use a room accent as ink on the table.**

Measured contrast: `--ink` on `--table` 17.2:1; `--room-text` on `--ground` 16.2:1;
`--room-text-soft` 8.1:1; `--glow` on `--ground` 11.6:1; `--ink` on `--glow` 11.4:1.

Parent and developer surfaces are the same studio, deliberately quieter: raised dark panels
(`--panel #1e1630`, `--panel-text #efe9fb` at 14.6:1) with a lit top edge. The luminous table is
reserved for the child's artwork and is not used as a card anywhere else.

A consequence worth stating because it binds every future scene: since the crayons are dark,
**story backdrops must stay light** — a near-black night sky made the child's drawing vanish into
it, so night is moonlit rather than black (`js/scenes.js`).

## Type

One web font, self-hosted. A font file from a third origin is a disclosure on a child's screen,
and `privacy-guard` treats it as one — so the face is served from our own origin, never a CDN,
and the deployed Content-Security-Policy refuses anything else.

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

Step 3 is a wait with something to watch. Step 4 is the reader: one lit spread, the staged scene
above and the line of text below it, one play button, word-by-word highlight.

**The staged scene.** Each page is a backdrop of flat shapes with the child's drawing laid on top
— a cel over a painted background, which is the concept's own geometry. `js/scenes.js` owns it:
it returns a backdrop and a placement in percentages, and nothing it does touches the drawing.
Scenes are written per beat of the story, and the last page is always the night scene whatever
length the parent asked for. When the real illustrator lands it replaces `sceneFor()` and nothing
else changes, because the reader asks for a backdrop and a placement and does not care who made
them.

**Parent** — single column of cards, max 720px: settings, what was learned, what to avoid, privacy.
**Dev** — 12-column grid: a metric row, then per-stage cards, then the gaps.

## Principles for this build

1. **One primary action per screen**, in `--glow`, at least 120px tall.
2. **Nothing requires reading on the kid surface.** Every control pairs an icon with a word; the
   icon alone must carry it.
3. **The seam is `js/api.js`.** Every screen reads from it. Today it serves fixtures shaped exactly
   like `serving.book.Book`; when `yip-api` (KAN-136) exists, only that file changes.
4. **The dev page shows measured numbers or an empty state.** Never an invented one — which is why
   it looks emptier than the mockup's dashboard, whose figures are labelled "mock numbers".
5. **No network origin but our own.** No CDN, no font host, no analytics, no telemetry.
6. **Motion is "lift and settle", never a snap.** Transitions name their properties explicitly,
   run at 140ms for a press and 280ms for a state change, and collapse to 1ms under
   `prefers-reduced-motion`. The one longer move (560ms) is the signature transition.

## What is deliberately absent

Narration audio (stage 7 has no owner, KAN-43), the 5–8 reader (`story` builds only
`learn_to_read`), character consistency across pages (scored by KAN-105, but no book has a parent-approved reference yet),
and sign-in (parent accounts are S9/S13 work). Each is marked in the UI where a user would look for
it, rather than faked.

**Painted illustrations are absent too, and the staged scenes are not a substitute for them.**
KAN-42 is a stub, and nothing in `js/scenes.js` restyles or generates anything — it only places
artwork the child made. The reader says so in as many words: *the scene is ours, the character is
yours*. That line is load-bearing. If a future change blurs it — restyling the drawing, inventing
a character, generating a backdrop from a model — the caption stops being true and has to change
with it.
