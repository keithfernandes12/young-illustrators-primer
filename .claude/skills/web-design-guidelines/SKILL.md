---
name: web-design-guidelines
description: Review UI code in app/ against the Web Interface Guidelines — accessibility, focus states, forms, animation, typography, performance, touch, i18n — and report findings as terse file:line lines. Use after writing or changing any component, page or stylesheet, and before every frontend PR. For anything a child touches, read kids-ux first: its rules win where the two disagree.
---

# Web interface guidelines

Repo skills: `kids-ux`, `privacy-guard`.

A review pass over frontend code. It finds problems; it does not fix them. Apply the fixes
yourself afterwards, or hand the list to whoever owns the file.

## Run it

1. Read `references/command.md` in this skill folder. Read it **every time** — do not work from
   memory of a previous run, and do not fetch the rules from the network.
2. Read the files you were asked to review. If none were named, ask which ones.
3. Check every rule in the file against every file.
4. Report in the output format `references/command.md` specifies: grouped by file, `file:line`,
   terse, no preamble. `✓ pass` for a clean file.

State the issue and where it is. Skip the explanation unless the fix is non-obvious.

## Where the rules come from

`references/command.md` is a verbatim copy of Vercel Labs' Web Interface Guidelines, kept here so
this skill needs no network and so a review cannot change underneath us between runs.

- Source: <https://github.com/vercel-labs/web-interface-guidelines>, commit
  `434b7f91364665f2f733b310ec54809bf8f37937`
- SHA-256: `d246b026f4f29b5823a9cc857f9edf3d2507002e055e32040cadeaf3b38e0234`
- Licence: MIT, Copyright (c) 2025 Vercel Labs — kept beside it as `references/LICENSE`

Verify the copy at any time:

```bash
sha256sum .claude/skills/web-design-guidelines/references/command.md
```

To update it, download a newer upstream `command.md`, read the diff, then change the commit and
SHA-256 above in the same commit. Never update the rules without updating the provenance.

The copy here is `command.md` and its licence; nothing else is vendored. The upstream wrapper skill
lives in `vercel-labs/agent-skills`, which carries no licence file, so this `SKILL.md` is ours.

## Where this project overrides the rules

The guidelines assume an adult user on a general-purpose product. Three of their rules are wrong
for a reading app used by children aged 3–8. When they conflict, **`kids-ux` and `privacy-guard`
win**, and a reviewer should not raise the upstream rule as a finding.

| `command.md` says | Here instead | Why |
|---|---|---|
| "URL reflects state — filters, tabs, pagination, expanded panels in query params" | Nothing that identifies a child, and nothing a child made, goes in a URL, a route or a query parameter. Keep it in the session. | COPPA. **Which fields those are is `kids-ux`’s list** ("Child data binds the markup"); naming them here as well is how the two drift, and an earlier version of this row did exactly that while claiming it did not. Deep-linking is allowed only for state that identifies nothing — age mode, a settings tab. |
| "Title Case for headings/buttons (Chicago style)" | Sentence case, in words a five-year-old reads aloud. | Title Case is a typographic convention for adult product copy. It adds no meaning and costs legibility for an emerging reader. Parent and dev screens may use it. |
| "Error messages include fix/next step" | True for parent and dev screens. On a child screen an error is spoken and shown as a picture, never as a sentence to read. | The user cannot read. An error the child cannot parse is a dead end, and the mockup's whole navigation premise is icon and voice, not text. |

Everything else in `command.md` applies as written, and the accessibility and focus sections apply
*harder* here than usual: this UI is almost entirely icon buttons, so `aria-label` discipline and
visible focus are the difference between usable and unusable.
