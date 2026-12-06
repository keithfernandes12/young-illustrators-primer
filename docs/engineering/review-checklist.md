---
title: Review checklist
type: engineering
created: 2026-10-25
status: active
author: rishiparekh
tags: [review, process, agents]
related: [engineering-loop]
---

# Review checklist

Apply this before asking for review, and when reviewing. The `review-pr` skill reads this file.
Each line says why it is here. **When a reviewer catches the same thing twice, add a line in the
same PR.**

## The change

- The PR body links a Jira key, says what changed and why, and lists the commands run and their
  results. Anything not run is said so. *A reviewer cannot check what is not stated.*
- Every changed production file has a test, or the PR says why not. *Untested has to be a choice.*
- Each new test would fail if the behaviour it covers were reverted. *A test that passes either way
  proves nothing.*
- Documents the change makes untrue are updated in the same PR: README commands, `AGENTS.md`, the
  plan's status table. *Stale guidance misleads the next agent.*
- The PR does not re-implement something now in `main`, or add something an open sibling PR also
  adds (a logger, a git-state helper, a tag set, a metric-name format). The author checks what
  `main` gained since the branch point and the open PRs, and says "Reconciled with main at
  `<sha>`" in the body. The reviewer takes the commands from `review-pr` step 2 and checks
  that sha is `origin/main`'s tip or the one the earlier review used. *Slices built in parallel
  copy each other's helpers without noticing; this is a **Fix**, because it is cheap now and a
  migration later.*

## Data

- Every new or changed processed record keeps `license` and `attribution`. *Legal risk
  (project_scoping §8).*
- Nothing modifies or deletes `raw/` or `metadata/versions/`. *Every dataset version's picture-book
  `image_uri`s point into `raw/`.*
- Tests use the fake fetcher and the local `store`; nothing reaches GCS. *Tests must not change
  shared data (enforced by `tests/conftest.py`).*
- A new data source follows the four steps in `src/primer/data/README.md`, tests included.
- Train/test splits are by book, never by page. *Pages of one book in both sets overstate metrics
  (project_scoping §3.3, §8).*

## Children's safety and privacy

- No PII, child names, drawings or audio from real children in logs, test fixtures or committed
  files. *COPPA (project_scoping §8).*
- Story generation that is changed keeps its reading-level and target-word constraints, with a test
  that checks them. *The model ignoring constraints is a named failure (project_scoping §8).*

## Secrets and infrastructure

- No service-account key files, `.env` files, tokens or credentials in the diff.
- No new command that writes to the bucket by default; local runs use `--data-uri`.

## Tests and CI

Rules and reasons: `docs/engineering/ci.md`.

- A `fix` PR includes a test that fails without the fix, and the PR body says so. *Otherwise the bug
  can return unnoticed.*
- New tests are hermetic: no network, no bucket, no wall-clock time or unseeded randomness, no real
  children's data. *Tests that depend on the outside world fail for reasons unrelated to the change
  (the CLEAR test flaked 1 run in 40 on embedded write times).*
- Nothing weakens CI: no new `skip`/`xfail`, deleted tests, `# type: ignore`, `# noqa`, removed
  steps or lowered thresholds without a reason and explicit agreement — and not in the same PR as
  the code it unblocks. *A gate that can be quietly bypassed stops protecting anyone.*
- Changes to `.github/` keep job names stable, set read-only `permissions` and `timeout-minutes`,
  pin actions to a commit, pass event data through `env:`, and start new gates warn-only. *Renamed
  required checks block every PR; write tokens and unpinned actions are the usual CI attack paths.*
- **A schema change is tested against the migration, not only against the models**, and at least
  one *legal* value of every closed set is written into the migrated database. *A test that builds
  the schema with `Base.metadata.create_all` cannot see a migration that disagrees with the models,
  and the migration is what reaches Postgres. Tests that only write forbidden values prove a CHECK
  exists and nothing about which values it allows: measured on KAN-51 S2a, a `server_default` added
  to the migration alone, and a renamed enum value in the migration alone, both left the whole suite
  green — one would have started children consented, the other would have broken every read-aloud
  grant.*
- **A mutation used to check a test's teeth is applied where the defect would live.** *Mutating the
  source finds source bugs; the same eighteen probes said nothing about the migration beside it.*
- CI is green on the PR's latest commit — not an older run, and not after a blind re-run.

## Finding categories (used by the `review-pr` skill)

Every finding goes in exactly one category. The category decides what the author must do; a
severity label (P0–P3) is only for ordering.

| Category | Meaning | Author must |
|---|---|---|
| **Blocking** | Without this fix the PR is wrong, incomplete, or says something untrue | fix it in this PR |
| **Fix** | High-confidence, valuable, and small enough to fix safely here. Includes re-implementing something in `main` or in an open sibling PR | fix it in this PR, or argue it is wrong; for a sibling that has not merged, list it under *Depends on*, or ship with an allowlist entry and a ticket |
| **Tidy** | Small low-risk cleanup in a file the PR already touches | fix it, or say why not |
| **Follow-up** | Clearly worth doing, but would widen this PR too much | open a Jira issue and link it |

Test for **Blocking**: *does the PR's stated goal still hold if this is left as is?* If not, it is
blocking.

Every finding ends with one disposition from the author: **Fixed** (with the commit), **Rebutted**
(with code-level evidence that the finding is wrong), or **Tracked** (with the Jira key).

Not valid as a rebuttal: "it was already like that" when the fix is a couple of lines; "tests would
expand scope" for code that can be tested; "it's only P3"; disagreement without pointing at code.
