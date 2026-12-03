---
title: Keeping independently built slices coherent
type: plan
created: 2026-11-22
status: active
author: rishiparekh
jira: [KAN-38]
tags: [process, loops, review, mlflow]
related: [autonomous-loops, ai-coding-framework, mvp-cloud-deploy]
---

# Keeping independently built slices coherent

## Where things stand

One implementation agent builds independent slices, each as its own PR, and each PR goes to a
separate session for independent review. That keeps implementation from waiting on review rounds,
and it is the working model. This plan fixes its one known cost: slices that never read each other
re-implement the same shared conventions, and nobody owns the join. It adds a shared-conventions
list, a reconcile step before handoff, a merge-order rule, one cross-slice review question, and a few
mechanical scans. It is a process plan, so most slices change docs, skills and tests, not product code.

The case that exposed it: `mvp-cloud-deploy S6f` (PR #39, `sensitivity.py`) was built on `main` before
`mvp-cloud-deploy S6c3` (#44)
added `drawing/tracking.py`. It therefore wrote its own MLflow tags, params and git-state code, with
the owner hardcoded. Nothing in build or review compared it with #44 until a merge of `main` showed
the overlap. PR #46 (`refactor(drawing): log sensitivity runs through tracking.py`) fixed
that one file and merged; this plan is about the class of problem, not that file.

## Sources read

- `docs/plans/mvp-cloud-deploy.md`: the S6f slice text ("builds only on `main`", "reads nothing that
  S6c or the MLflow server change") and the Open question "MLflow logging is not in the repo".
- The PR 39 review history in-session: four independent reviews, each scoped to one PR against the
  `main` it had at the time.
- `origin/main` as of 2026-11-22: a grep of `start_run(` and of git-state helpers (Verified facts).
- PR #46's tree at `2f418ed`, re-checked at `3db5f56`: the S1 scans were run against it (three stale
  `drawing/sensitivity.py`
  entries) and its CLI test was checked against S0.
- The 2026-11-24 prep also read `docs/engineering/review-checklist.md` (the categories table), the
  `review-pr` skill (steps 2 and 7), `.claude/skills/verify/scripts/verify.py`,
  `src/primer/evaluation/golden.py`, `.claude/skills/golden-gate/scripts/check_gate.py`,
  `tests/test_conventions.py`, `tests/models/test_area_interfaces.py` and the `tests/drawing/`
  tests that patch `_git_state`.
- Not read: S3 read `loop-worker` and `engineering-loop` for its own PR. Assumed: the skills can be
  edited in this repo, and CI may run a new test file.

## Contract

- **Target behaviour** — a convention that exists in `main` is used by every later slice, or the
  slice says in its PR why not. A new copy of a shared helper, or a second way to start an MLflow run,
  fails a test instead of waiting for a person to notice.
- **Not doing** — no change to the implement-then-review split, no serial review gate, and no big
  refactor of the other areas' logging in the first slices. Existing offenders are listed and
  tracked, not fixed here.
- **Patterns to follow** — `drawing/tracking.py` (`run_tags`, `run_params`, `log_run`) for logging;
  `primer/_git.py:git_state(package)` (takes the caller's folder, keeps the dirty flag) for git
  state;
  `tests/drawing/` for tests that scan code.
- **Boundaries** — a shared helper lives in one module that model areas may import and that imports no
  model area. Where it lives is decided in S2.
- **Test plan** — convention tests read source files with `ast` or `git grep`-style scans, so they
  need no weights, network or MLflow. Each test names the code change that would make it fail.

## Slices

> One slice = one PR. S0, S1, S3, S4, S5, S6 and S8 have merged (#46 to #54), and so have S9 (#59)
> and S10 (#60, with S10b #61), S2 (#62, with its CODEOWNERS line #63), S11 (#64) and S12 (#65,
> with its CODEOWNERS line S12b #66); S7 is dropped (KAN-132). Next: a second `seams` run (status at
> 2026-12-02).

### S0 · Move `sensitivity.py` onto `tracking.py`

*size: small · merged as PR #46*

`sensitivity.py` builds its MLflow tags with `tracking.run_tags` and its params with
`tracking.run_params`, takes `--owner`, and drops the hardcoded owner. Done in #46.

- **Why separate** — it is the concrete instance; it can merge before the tests exist.
- **Touches** — `src/primer/drawing/sensitivity.py`, `tests/drawing/test_sensitivity.py`; as merged,
  #46 also changed `drawing/tracking.py`, `tests/drawing/test_tracking.py` and
  `docs/plans/mvp-cloud-deploy.md`.
- **Acceptance** — a `--mlflow` run carries every tag `tracking.run_tags` writes, including `owner`
  from the flag; there is no literal owner in `sensitivity.py`; `git_dirty` reads `unknown` or
  `true`/`false`.
- **Testing** — the CLI test asserts the tag set equals `run_tags(...)` for the same result; putting
  the hardcoded owner back fails it.
- **Depends on** — #44 (merged). **Jira** — KAN-38.

### S1 · Convention tests for MLflow use and git state

*size: small*

`tests/test_conventions.py` scans `src/` and fails on drift. It has an explicit allowlist for the
call sites that exist today, each with a reason and a ticket, so it passes on `main` now and fails the
moment a new one appears.

1. Every `mlflow.start_run(` in `src/` is either in an allowlisted file or inside the shared logging
   helper. Today's call sites outside `drawing/tracking.py`: `speech/train.py`, `story/grid.py`,
   `illustration/consistency/experiment.py`.
2. A run's tag dict contains the seven required tags from `docs/engineering/model-development.md`
   (`stage`, `owner`, `data_version`, `git_sha`, `base_model`, `gate_group`, `where`). The tests check
   `tracking.run_tags` (in `tests/drawing/test_tracking.py`) and each allowlisted site's tags where
   they are built from a literal.
3. Git state comes from one function. Allowlist today's copies: `evaluation/golden.py:_git_sha`,
   `speech/evaluate.py:git_sha`, `story/grid.py:git_sha`, `illustration/consistency/experiment.py:git_sha`.
   A new function named `*git_sha*` or `*git_state*` anywhere else fails.
4. No literal owner string is passed as a tag value.

- **Why separate** — it is the guardrail; the migrations (S2) shrink its allowlist one area at a time.
- **Touches** — `tests/test_conventions.py`, no `src/` change.
- **Acceptance** — passes on `main`; adding a new `mlflow.start_run(` or `def _git_sha` in a file
  outside the allowlist fails with a message that names the shared helper to use; each allowlist entry
  carries a reason and a Jira key.
- **Testing** — for each of the four checks, a fixture file in `tmp_path` that violates it and is
  caught; removing the `ast` visit for `start_run` makes the first one fail.
- **Depends on** — nothing to build, but **merge order with S0 (#46) matters**. S1 allowed
  `drawing/sensitivity.py`'s `start_run`, its literal owner and its unchecked tag dict, and fails
  on stale entries. #46 merged first, so S1 deleted those three entries (2026-11-23) and starts with
  none for `drawing/sensitivity.py`. **Jira** —
  KAN-38 for drawing; KAN-128 for speech logging.

### S2 · One git-state helper, and the areas that can adopt it now

*size: medium*

Move `evaluate._git_state` to a shared module that no model area owns, keep the cwd-is-the-package
behaviour and the dirty flag, and switch `drawing/evaluate.py`, `drawing/sensitivity.py` and
`evaluation/golden.py` to it. The speech, story and illustration copies stay on the allowlist with
their area's ticket.

- **Why separate** — a shared helper must land before consumers; it touches several modules.
- **Touches** — the new helper module; `drawing/evaluate.py`, `drawing/sensitivity.py`,
  `evaluation/golden.py`; the S1 allowlist.
- **Acceptance** — one definition of git state for those three modules; the regression test
  `test_the_recorded_commit_is_the_packages_not_the_callers` still passes, now in `tests/test_git.py`
  against the new location.
- **Testing** — the S1 git-state check fails if `golden.py`'s private copy comes back.
- **Depends on** — S1. **Jira** — KAN-38 (decide whether the helper needs its own key).
- **Prep (2026-11-24)** — ready to build once the Open question on its home is answered.
  *Superseded where it differs from the 2026-12-01 Decision and the built code. The golden runner
  passes the repository root, not its own folder. The drawing modules pass `evaluate.PACKAGE`
  (defined once, `Path(__file__).resolve().parent`), not `Path(__file__).parent`. Callers use
  `from primer._git import git_state` and keep no wrapper, so tests patch `evaluate.git_state`,
  `sensitivity.git_state` and `golden.git_state` and capture the argument, not `_git_state` or
  `primer._git.git_state`. The tests are the ones named in the proof table below.*
  - **The helper takes the caller's package folder.** `_git_state` runs git with `cwd` set to its
    own folder and scopes the dirty check to it (`git status --porcelain -- .`). Moved unchanged
    into a shared module, it would report whether *that module's* folder is dirty, not the
    caller's package. The shared function is therefore
    `git_state(package: Path) -> tuple[str, bool | None]`, and each caller passes its own folder
    (as built, `evaluate.PACKAGE` for both drawing modules; see the note above).
  - **`golden.py`'s copy is different.** It runs at the repository root and has no dirty flag.
    Switching it means recording `git_dirty` in the golden metrics file. That is additive:
    `check_gate.py` reads only the keys `thresholds.json` names and `fake_models`, and nothing
    reads `git_sha` or `git_dirty` today, so no reader needs updating. Its dirty flag is scoped to
    the folder it is given. This prep proposed passing `Path(__file__).parent`, which would report
    only whether `src/primer/evaluation` is dirty; as built, `golden.py` passes the repository root,
    as its copy did, because a gate result depends on every area and on `configs/golden/`
    (2026-12-01 Decision).
    *Recommended:* switch it in S2, add `git_dirty`, and tell the golden-gate owner (KAN-89).
  - **Patch points.** Before S2, tests patched `evaluate._git_state` and `sensitivity._git_state`
    (`tests/drawing/test_stability.py`, `tests/drawing/test_sensitivity.py`). The prep advised
    against keeping a thin `def _git_state` in each caller: S1's scan flags every function named
    for git state except `SHARED_GIT`, so the wrapper would turn S2's own check red. It offered two
    ways round it: call the helper through its module and patch `primer._git.git_state`, or bind
    the old name by assignment. **As built, neither:** callers import the function by name
    (`from primer._git import git_state`), so each patches its own name, `evaluate.git_state` and
    `sensitivity.git_state` (it imports the folder, `PACKAGE`, from `drawing/evaluate.py`, not a git function),
    and `golden.git_state`. A patch on `primer._git.git_state` would not reach them. Any other
    branch whose tests patch `_git_state` must move to these names after S2 merges.
  - **`data/versioning.py:_git_commit` stays out.** It records a dataset version's full commit,
    not a run's provenance (Verified facts, 2026-11-23).
  - **Proof table:**

    | File | Covered by |
    |---|---|
    | the new helper module | `tests/test_git.py`: `test_the_recorded_commit_is_the_packages_not_the_callers` (moved from `tests/drawing/test_top5.py`), `test_dirty_follows_git_status`, and `test_git_runs_in_the_package_given_not_the_working_directory`, which checks that git runs in the folder passed and that the dirty check is scoped to `.` there. The failure paths are pinned too: a non-zero exit, a failing `status` after a readable commit (never a false clean), a timeout, and undecodable output. The built tests do not run two packages and compare their flags; the scoping is checked on the command, not end to end. |
    | each caller passes its own folder | `tests/drawing/test_stability.py`, `test_top5.py` and `test_sensitivity.py` capture the argument and assert it is `evaluate.PACKAGE`; `test_package_is_the_folder_drawing_lives_in` pins `PACKAGE` to the folder of `evaluate.py` |
    | `drawing/evaluate.py`, `drawing/sensitivity.py` | their CLI tests, edited in S2: the patches moved from `_git_state` to `git_state` and now capture the argument (rows above). The old patches no longer apply. |
    | `evaluation/golden.py` | `tests/evaluation/test_golden.py::test_the_metrics_file_records_the_commit_and_whether_the_tree_was_dirty`: the metrics file carries `git_sha` and `git_dirty`, and git was asked about the repository root |
    | `tests/test_conventions.py` | `SHARED_GIT` points at the new home; the `golden.py` entry is deleted, so the stale check proves the copy is gone |

### S3 · The reconcile-with-main step, in the loop skills

*size: small*

Add one step to `engineering-loop` and `loop-worker`, before "mark ready": fetch `main`, list what
landed since the branch point (the command was corrected by S10: see there), and for every new module
or helper in the area of this slice, reuse it or say in the PR body why not. Also add the
merge-order rule (Decisions) to the plan template's Slices section: a slice that introduces a shared
helper lands before any slice that should use it, and the consumer lists it under *Depends on*.

- **Why separate** — a docs and skills change with no code.
- **Touches** — `.claude/skills/engineering-loop/`, `.claude/skills/loop-worker/`,
  `.claude/skills/create-pr/`, `docs/plans/_template.md`, `docs/plans/AGENTS.md`,
  `docs/engineering/engineering-loop.md`, `docs/engineering/onboarding.md` (step count), the root
  `AGENTS.md` summary, and `.claude/loops/goal-drawing-stage.md` and `ralph-overnight.md`.
- **Acceptance** — the step is in both skills; the PR template has a line "Reconciled with `main` at
  `<sha>`: reused / not applicable / differs because …".
- **Testing** — `scripts/check_docs.py` passes; none otherwise.
- **Depends on** — nothing to build; merges after S1, whose test file and this plan its text links.
  **Jira** — KAN-38.
- **Added (2026-11-23, at the KAN-38 owner's request)** — the slice-naming rule: outside its own
  plan, a slice is written with the plan's slug in front (`mvp-cloud-deploy S6f`,
  `cross-slice-coherence S1`), in `docs/plans/AGENTS.md`, the plan template and `create-pr`.
  `loop-worker`'s `LOOP_*` end line keeps a bare label, because loop prompts read that format.
- **Added (2026-11-24, from the independent review)** — the unattended worker only waits: a
  slice whose helper is still in an open PR is not ready, and when that is the only reason nothing
  is ready the worker prints `LOOP_WAIT <slice> waiting-on-#<pr>`, not `LOOP_EMPTY`, which the
  Ralph prompt reads as "plan finished". Both loop prompts say so. See the 2026-11-24 Decision.
  Since 2026-12-02 the worker stacks on an open dependency instead (`AGENTS.md` -> Stacks), so
  `waiting-on-#<pr>` is left for a slice that needs two unmerged branches, and a stack already 3
  deep prints `LOOP_WAIT <slice> stack-full`. A third wait, `needs-merge-forward-on-#<pr>`, means
  a merge forward would push onto a PR with an open review round; the loop then repeats until a
  person reviews or merges that PR, which is an accepted cost.
- **Split (2026-11-23)** — the PR-template line goes in its own one-line PR, because `AGENTS.md`
  puts `.github/` changes in their own PR. That PR is #49 (opened 2026-11-24). Until it merges,
  `create-pr` asks for the line at the end of "How it was checked".

### S4 · A cross-slice question for the reviewer sessions

*size: small*

Add to `docs/engineering/review-checklist.md` and the `review-pr` skill: "Does this PR re-implement
something now in `main`, or add something an open sibling PR also adds?" The review prompt gets
`gh pr list --state open` output and `git log --stat` of `main` since the branch point (the
prep below gives the command), so the reviewer can answer it. A finding in that category is a Fix,
not a Tidy, because it is cheap now and costs a migration later.

- **Why separate** — it changes how every review session is briefed.
- **Touches** — `docs/engineering/review-checklist.md`, `.claude/skills/review-pr/`.
- **Acceptance** — the checklist and the skill both carry the question and the two inputs.
- **Depends on** — S3 (same vocabulary). **Jira** — KAN-38.
- **Prep (2026-11-24)** — ready; S3 merged (#48, #49). Docs and skill only.
  - **The checklist** (`docs/engineering/review-checklist.md`, *The change*) gets one line, worded
    as S3 words it: "Does this PR re-implement something now in `main`, or add something an open
    sibling PR also adds?" The *Finding categories* table already says what a **Fix** is; the line
    names this case as one.
  - **The skill** (`review-pr`, step 2) gets the two inputs as commands the reviewer runs:
    `gh pr list --state open --limit 100 --json number,title,headRefName,baseRefName,files` and
    `git log --stat $(git merge-base origin/main <O>^)..origin/main`, where `<O>` is
    `git rev-list --no-merges origin/main..<head> | tail -1`, the oldest commit that is not on
    `main`. `git merge-base <head> origin/main` is wrong here: once the branch has merged `main`
    it is `main`'s tip and the range is empty, which hides what the merge brought in. The
    `<O>` form also works for a stacked PR, whose first own commit's parent is already a lower
    PR's commit. The list includes the PR itself and its own base chain; those are `Depends on`,
    not siblings, and the reviewer skips them (a stack reads as "stack, expected"). Step 7
    (follow-up mode) reviews only the PR's own commits and skips merges of `main`, which is exactly
    where a new helper arrives, so it asks the cross-slice question again after any merge of `main`,
    with the same range. A PR's own change is `git diff origin/<baseRefName>...<head>`, not
    `origin/main...<head>`, which for a stacked PR is the whole stack.
  - **Naming.** Findings name slices with their plan's slug (S3's rule).
  - **Acceptance** — both files carry the question; the skill carries both commands and the
    follow-up rule; `scripts/check_docs.py` passes.

### S5 · A duplicate-helper scan in `verify`

*size: small*

`scripts/scan_duplicates.py`, run by `verify`, reports private module-level functions with the same
name, and functions with the same normalised body, in more than one module, and three conventions
written out by hand (a tag set, a slice-metric separator, an experiment name; see the 2026-11-24
Decision for why not any repeated literal). It warns and prints; it does not fail, so it cannot
block a slice.
A person turns a finding that stays open into an Open question in the owning plan; until S9
the scan kept no state, and S9 adds a committed baseline (below).

- **Why separate** — heuristic, so it must not share a PR with the hard tests.
- **Touches** — `scripts/scan_duplicates.py`, the `verify` skill's script list.
- **Acceptance** — on today's `main` it lists the `git rev-parse` sites and the `start_run` sites,
  marked known where S1 allowlists them (the measured figures are in the Prep below); on a branch
  with a new duplicate it lists that one. It also covers what the S1 scans cannot see:
  inline `subprocess` calls to `git rev-parse` outside a function named for git state (today
  `src/primer/data/versioning.py:_git_commit`), `mlflow.set_tag("owner", …)` (singular),
  `dict(owner="x", …)` and `{**base, "owner": "x"}`, `MlflowClient().create_run`, a `start_run`
  reached by an alias (`from mlflow import start_run as sr`, `getattr(mlflow, "start_run")`,
  `s = mlflow.start_run`) or with `tags` as the sixth positional argument or in `**opts`, and
  `scripts/`, which S1 does not scan.
- **Testing** — a fixture tree with two identical private helpers is reported; a single one is not.
- **Depends on** — nothing. **Jira** — KAN-38.
- **Prep (2026-11-24)** — ready to build; no dependency.
  - **`verify` has no warn-only path today.** Every check either passes or goes into `failed`
    (`.claude/skills/verify/scripts/verify.py`, `main`). S5 adds one: an advisory check whose
    output is printed under `WARN  duplicates` and never appended to `failed`, so `VERIFY_RESULT`
    cannot change. A test pins that: the scan reporting findings still leaves verify at PASS.
  - **The scan reads `src/` and `scripts/` with `ast`,** like S1, and reports three kinds:
    - private module-level functions with the same name, or functions with the same normalised body
      (the `ast.dump` of the body with docstrings removed), in two or more modules;
    - three conventions written out by hand: a dict holding four or more of the seven required
      tags, `slice/…` metric names with a separator other than the documented `/`, and one
      `yip-…` experiment name in two modules;
    - the S1 blind spots listed above, and the two call shapes the acceptance names: a
      `subprocess` call whose arguments start `git rev-parse`, whatever the function is called (so the
      public `git_sha` copies are found too), and every `.start_run` call site.
    A site is *known* when S1 already accounts for it, so the output separates known from new:
    `GIT_ALLOWED` and `SHARED_GIT` for git state, `START_RUN_ALLOWED` and `SHARED_LOGGER` for
    `start_run`. `data/versioning.py:_git_commit` is on none of S1's lists, because S1 skips it on
    purpose (`tests/test_conventions.py`, module docstring), so S5 keeps its own one-entry
    allowlist for it, with the reason.
  - **Proof table:**

    | File | Covered by |
    |---|---|
    | `scripts/scan_duplicates.py` | `tests/test_scan_duplicates.py`: fixture trees for each kind (two identical private helpers reported, one not; methods of the same name in different classes not; a tag set, a slice separator and an experiment name each reported; each S1 blind spot; a `git rev-parse` site and a `start_run` site, each marked known when S1 lists it and new when not; the required tags read from `tests/test_conventions.py`; a crash exits 2) |
    | `verify.py` | a test that an advisory finding prints `WARN` and leaves the result `PASS` |

  - **Acceptance, measured on `main` at `c331364`:** the five `git rev-parse` sites that call it
    with a literal argument list (golden, speech, story, illustration, and
    `data/versioning.py:_git_commit`) and the five `start_run` sites outside `tracking.py` (speech 2,
    story 2, illustration 1), plus the one inside it, appear, marked known. The shared
    `drawing/evaluate._git_state` is the reference and calls git through a helper, so the scan does
    not list it.

### S6 · A periodic integration review over `main`

*size: small*

A reviewer prompt, saved as a skill (`seams`), that reviews `main` rather than a PR: where two slices
solve the same problem differently, where one stage's output is not what the next stage reads, and
which Open questions and hand-offs have no slice or Jira key. You run it after each batch of merges.
Its output is a list of findings, each either a new slice in this plan or a Jira key.

- **Why separate** — a different kind of review, with no diff.
- **Touches** — `.claude/skills/seams/SKILL.md`.
- **Acceptance** — run once on today's `main`, it reports at least the five git-state copies and the
  four logging styles; the report is saved under `docs/` as a dated note or a brief.
- **Depends on** — S1 (so the first report separates known from new). **Jira** — KAN-38.
- **Prep (2026-11-24)** — ready to build; best after S8, whose script it calls.
  - **Inputs the skill gathers itself:** `tests/test_conventions.py` (known exceptions), S5's
    scan when it exists, S8's audit when it exists, every plan's Status table, and the stage
    contracts (`src/primer/<area>/interface.py`) with `serving/book.py`, which joins them.
  - **Output** — a dated brief, `docs/briefs/seams-<date>.md` (`type: brief`, `status: draft`).
    Each finding is either a new slice in this plan or a Jira key. Nothing is filed without the
    person's go-ahead, because creating Jira issues is an `ask` action.
  - **A first finding, found while preparing it.** `src/primer/evaluation/golden.py` says its
    fakes' mismatch with the area Protocols "is recorded in docs/plans/autonomous-loops.md", but
    that plan does not mention it. It is recorded stage by stage and not together: for drawing in
    `mvp-cloud-deploy` (`top5(true_label)` is handed the answer), for story in
    `story-generation-llm` (S5 adds an adapter). No plan records the seam as a whole. The first
    report should carry it.

### S7 · A seam smoke test

*size: medium*

**Dropped 2026-11-24 by the KAN-38 owner** (see Decisions): its acceptance already holds on
`main`, and the one seam left, the golden runner's fakes, is KAN-132. The text below is the
record of why.

One end-to-end test with fakes that runs each stage's contract in order (drawing recognition, story,
illustration) and asserts that each stage's output type is what the next reads. It catches name and
schema mismatches that per-slice tests cannot.

- **Why separate** — it spans areas and belongs to the serving slice's owner as well.
- **Acceptance** — passes on `main`; renaming a field in one stage's output type fails it.
- **Depends on** — the stage contracts, which are per area (`src/primer/<area>/interface.py`;
  there is no `src/primer/interface.py`). **Jira** — none; dropped, the remaining seam is
  KAN-132.
- **Prep (2026-11-24): mostly built already.** `tests/models/test_area_interfaces.py::test_serving_builds_a_complete_fake_book`
  runs drawing → story → readability → safety → illustration → speech through
  `serving.book.build_book` with each area's Fake. Renaming `StoryRequest.description` makes it
  fail (checked, then reverted), so the acceptance above already holds on `main`.
  - **The seam it misses** is the golden runner's own fakes (`evaluation/fakes.py`). Their
    signatures differ from the area Protocols (`drawing.top5(label)` is handed the answer), so a
    real area cannot be plugged into `golden.py`, and nothing tests the two against each other.
  - *Recommended at the time (superseded by the drop):* narrow S7 to that seam: one test that each `FakeComponents` member can be
    replaced by the area's Fake through an adapter, or a recorded decision to retire
    `evaluation/fakes.py`. Either way it is a KAN-89 (golden runner) question first.
    *Decides:* the golden-gate owner.

### S8 · An open-questions audit

*size: small*

A script that reads every plan's Open questions and hand-offs and lists those with neither a slice
nor a Jira key in the text. S5 and S6 findings use it as the place a gap becomes work.

- **Acceptance** — on today's plans it lists the questions with no key; a question given a key
  disappears from the list.
- **Depends on** — nothing. **Jira** — KAN-38, no key of its own (see the 2026-11-24 Decision).
- **Prep (2026-11-24)** — ready to build; no dependency.
  - **What counts as tracked.** A bullet under `## Open questions` is tracked if it contains a
    `KAN-<n>` key or a slice label, or a bold `**Answered` marker, the plans' convention for a
    question kept in place once decided (added in #51 at the implementation session's request,
    not yet reviewed by the KAN-38 owner). The probe below used the first two; the output line
    still says "neither a Jira key nor a slice". a stricter rule (a
    `*Tracked:*` marker, as `mvp-cloud-deploy` already uses) would list more.
    *Recommended:* start with key-or-slice, so the first list is short and true.
  - **Measured on `main` at `c331364`** with a scratch probe:
    - 37 open questions across the plans;
    - 13 without a Jira key;
    - **5 with neither a key nor a slice**: 4 in `mvp-cloud-deploy` (the `drawing` extra pin, L4
      quota region, course credit for Claude on Vertex, and when a SAM mask is too small to use) and 1 in `autonomous-loops`
      (subscription vs Vertex billing).
    - **Correction (2026-11-24, from the independent review of #51):** the probe read only `- `
      bullets. Three plans (`ai-coding-framework`, `ci-hardening`, `story-generation-llm`) write
      their questions as numbered lists. With those counted and struck-through (`~~`) questions
      skipped, the script reports **13 of 47** on `main` at `de4a121`. The 5 above are all still
      in the 13. Two of them were answered on #50 on 2026-11-24 (the Vertex credit and the
      billing question), so 11 remain.
  - **Hand-offs.** `mvp-cloud-deploy`'s "What S6c hands to S6d" sit under Open questions, so the
    same scan covers them.
  - **Proof table:**

    | File | Covered by |
    |---|---|
    | `scripts/audit_open_questions.py` | `tests/test_audit_open_questions.py`: a fixture plan with one keyed, one slice-linked and one bare question lists only the bare one; adding a key removes it |

### S9 · The duplicate scan warns only on what a branch adds

*size: small*

`scripts/scan_duplicates.py` is stateless. So the findings already on `main` print
`WARN  duplicates` on every `verify` run, on every branch, and a new finding is one more line in a
list everyone has learned to skip. S9 makes the warning mean "this branch added something".

- **Why separate** — a behaviour change to an advisory check, with its own tests. S5 shipped the
  scan; this is about what counts as news.
- **Target behaviour.** A committed baseline, `scripts/scan_duplicates.baseline.json`, holds the
  accepted findings as fingerprints: kind, file and detail, without line numbers, so moving code
  does not churn it.
  - `verify` prints `WARN  duplicates` only for findings missing from the baseline, and `OK`
    otherwise, with the count of baseline findings beside it.
  - A baseline entry the code no longer produces is reported as stale, so the baseline shrinks as
    S2 and KAN-131 land, the same rule S1's allowlists follow.
  - `--update-baseline` rewrites it. A person runs that on purpose, and the diff shows in review.
- **Why a file, not a diff against `origin/main`.** A diff would need a second scan of the branch
  point's tree on every run: a worktree or `git archive`, slower, and fragile on a branch that has
  merged `main`, which is the very case S10 fixes. A committed file is reviewable, works offline and
  costs one read.
- **Acceptance** — on `main`, with the baseline written from `main`, the scan prints `OK` and lists
  nothing new. A fixture branch that adds one duplicate prints `WARN` and only that one.
  Deleting a duplicate reports its entry as stale. `VERIFY_RESULT` still never depends on it.
- **Testing** — fixture trees in `tests/test_scan_duplicates.py`: new against baseline, stale entry,
  and a fingerprint stable across a line move. Making the fingerprint include the line number fails
  the line-move test.
- **Depends on** — S5 (merged). **Jira** — KAN-38.

### S10 · The author's reconcile command, when the branch has merged `main`

*size: small*

The reconcile step S3 added tells the author to read
`git log --stat $(git merge-base HEAD origin/main)..origin/main`. Once a branch has merged `main`,
which the team does instead of rebasing, the merge base *is* `origin/main` and the log is empty. So
the step reports "nothing landed" exactly when something did. S4 fixed the same thing for
reviewers, finding the branch point with `git rev-list --no-merges origin/main..HEAD | tail -1`.

- **Why separate** — it is S3's follow-up, and it touches the loop skills every agent runs.
- **Touches** — `.claude/skills/engineering-loop/SKILL.md`, `.claude/skills/loop-worker/SKILL.md`,
  `.claude/skills/create-pr/SKILL.md` (checked: it has no merge-base command, so unchanged),
  `docs/engineering/engineering-loop.md`, and S3's text in this plan. The same command is in `.github/pull_request_template.md`, which goes in its own one-line PR
  (S10b), because `AGENTS.md` puts `.github/` changes there.
- **Acceptance** — every author-side reconcile command finds the branch point the way S4 does, and
  says what to read when the branch has no commits of its own yet. `scripts/check_docs.py` passes.
- **Testing** — none beyond the docs check: it is text. Shown by running the new command on a
  branch that has merged `main` (any of #51 to #54 before they landed were) and seeing the commits that landed since its branch
  point, where the old command printed nothing.
- **Depends on** — S3, S4 (merged). **Jira** — KAN-38.

### S11 · One way for tests to load a script

*size: small*

#51 added a shared `load_script` fixture to `tests/conftest.py`. It loads a script by path and
registers it in `sys.modules` first, which a dataclass needs, a trap hit twice in this plan. Other
tests still copy the `importlib` boilerplate: `tests/test_docs.py`, `tests/data/conftest.py` and
three files in `tests/agent_hooks/`. That is the copy-a-helper drift this plan is about, inside
the tests.

- **Why separate** — a mechanical cleanup in tests, with no behaviour change, so it reviews in
  minutes.
- **Touches** — those test files. `scripts/check_pr.py` also loads a script its own way, but it is
  not a test and cannot use a pytest fixture, so it stays as it is and the PR says so.
- **Acceptance** — no file under `tests/` calls `importlib.util.spec_from_file_location` except
  `load_script` itself, and the full test suite passes unchanged in count.
- **Testing** — the suite itself, since every converted loader runs in it. A grep in the PR body
  shows the call is gone.
- **Depends on** — S8 (#51, merged). **Jira** — KAN-38.

### S12 · The convention allowlists in a shared module

*size: small*

S5's scan finds out what S1 allowlists by executing `tests/test_conventions.py`: a script that
depends on a test file, and on that file importing cleanly. S12 moves the allowlists
(`START_RUN_ALLOWED`, `TAGS_UNCHECKED`, `GIT_ALLOWED`, `OWNER_ALLOWED`) and the shared-name
constants (`SHARED_LOGGER`, `SHARED_GIT`) into one plain module that both import.

- **Why separate** — it is a move with no behaviour change, and its location is S2's question.
- **Touches** — the new module; `tests/test_conventions.py` and `scripts/scan_duplicates.py`, which
  import it.
- **Acceptance** — `scan_duplicates.py` no longer executes a test file. Both read the same
  constants, and S1's tests and S5's known/new split are unchanged on `main`.
- **Testing** — the existing suites. An entry added to the shared allowlist is seen by both the
  test and the scan.
- **Depends on** — S2, because the module lives wherever the git helper does (the Open question on
  its home). **Jira** — KAN-38.

## Status

| Slice | State | PR | Notes |
|---|---|---|---|
| S0 | merged | [#46](https://github.com/keithfernandes12/young-illustrators-primer/pull/46) | confirmed against #46 at `2f418ed`, re-checked at `3db5f56`: tags built by `run_tags` (the CLI test asserts equality), owner from `--owner`, no literal owner, `git_dirty` `unknown`/`true`/`false`. Merged 2026-11-23 as `2d3f077` |
| S1 | merged | [#47](https://github.com/keithfernandes12/young-illustrators-primer/pull/47) | merged 2026-11-24 as `c331364`. `tests/test_conventions.py`: four scans, count-based allowlists with reasons and keys, stale entries fail |
| S2 | merged | [#62](https://github.com/keithfernandes12/young-illustrators-primer/pull/62), [#63](https://github.com/keithfernandes12/young-illustrators-primer/pull/63) | merged 2026-12-02 as `1f2df54` (#62) and `16a3e05` (#63). `src/primer/_git.py` `git_state(package)`: drawing (`evaluate`, `sensitivity`) and the golden runner use it; golden now records `git_dirty`, checked at the repo root; `$PRIMER_GIT_SHA` is the fallback when git cannot answer. The CODEOWNERS line is its own `.github/` PR, #63 |
| S3 | merged | [#48](https://github.com/keithfernandes12/young-illustrators-primer/pull/48), [#49](https://github.com/keithfernandes12/young-illustrators-primer/pull/49) | merged 2026-11-25 as `93d441e` (#48) and `de4a121` (#49). reconcile step in `engineering-loop`, `loop-worker`, `create-pr` and the process doc; merge-order rule in the plan template and `docs/plans/AGENTS.md`. Needed #47 first (it links this plan and `tests/test_conventions.py`); #47 merged as `c331364`; #48 merged as `93d441e`. Also the slice-naming rule (plan slug in front, outside the plan). #48 merged as the skills and docs half; #49 added the PR-template line as its own `.github/` PR |
| S4 | merged | [#54](https://github.com/keithfernandes12/young-illustrators-primer/pull/54) | merged 2026-11-25 as `027a89d`. the cross-slice question in the review checklist and `review-pr` (step 2 gathers open PRs and `main` since the branch point (`git rev-list --no-merges`, so it works for a stacked PR); step 3 asks it; follow-up mode re-asks it after a merge of `main`); a yes is a Fix |
| S5 | merged | [#53](https://github.com/keithfernandes12/young-illustrators-primer/pull/53) | merged 2026-11-25 as `b18927b`. `scripts/scan_duplicates.py`, advisory in `verify` (`WARN  duplicates`, never fails): 18 findings on `main`, 6 new, 12 known (five `git rev-parse` sites, six `start_run` sites and the shared logger's tag set, known; four hand-written tag sets and two slice-name styles, new) |
| S6 | merged | [#52](https://github.com/keithfernandes12/young-illustrators-primer/pull/52) | merged 2026-11-25 as `1ef3bfb`. `.claude/skills/seams` plus its first report, `docs/briefs/seams-2026-11-24.md`: 7 findings, 3 new (three slice-metric styles and two copies of the function, the tag set written five times, a record golden.py points to that is not there); the golden fakes' mismatch is known per stage, not coordinated; 13 questions with no owner. Stacked on S8 |
| S7 | dropped | | closed 2026-11-24 by the KAN-38 owner: its acceptance already held on `main` (`test_serving_builds_a_complete_fake_book`), and the remaining seam, the golden runner's fakes, is KAN-132 |
| S8 | merged | [#51](https://github.com/keithfernandes12/young-illustrators-primer/pull/51) | merged 2026-11-25 as `b1d7421`. `scripts/audit_open_questions.py`: lists open questions with neither a Jira key nor a slice; 13 of 47 on `main` (numbered lists counted, struck-through questions skipped). Built under KAN-38, the plan's key; a separate key was not created |
| S9 | merged | [#59](https://github.com/keithfernandes12/young-illustrators-primer/pull/59) | merged 2026-12-02 as `9930f69`. `scan_duplicates.py` warns only on findings missing from `scripts/scan_duplicates.baseline.json` (6 accepted on `main`, all KAN-131) and on stale entries; `--all` for `seams`; `review-pr` reads a baseline diff as a finding |
| S10 | merged | [#60](https://github.com/keithfernandes12/young-illustrators-primer/pull/60), [#61](https://github.com/keithfernandes12/young-illustrators-primer/pull/61) | merged 2026-12-02 as `6e3f9f8`, with S10b (#61, the PR-template line, a separate `.github/` PR) as `58300a9`. `engineering-loop` step 6, `loop-worker` step 5 and the process doc find the branch point as `review-pr` does. On #45, read at `f23fb7f`, the old form showed 8 commits and the new 127 |
| S11 | merged | [#64](https://github.com/keithfernandes12/young-illustrators-primer/pull/64) | merged 2026-12-02 as `6f86dab`. five loaders in `tests/` now use `load_script`, each as a session fixture named after its module; only `tests/conftest.py` calls `spec_from_file_location`; 1,808 tests collected before and after (on `main` at `16a3e05` and on this branch). `scripts/check_pr.py` and `scripts/scan_duplicates.py` keep their own (not tests; S12 points the scan's at the shared module, not a test file) |
| S12 | merged | [#65](https://github.com/keithfernandes12/young-illustrators-primer/pull/65), [#66](https://github.com/keithfernandes12/young-illustrators-primer/pull/66) | merged 2026-12-02 as `837ad31` (#65), with S12b, the CODEOWNERS line for `_conventions.py` (#66, a separate `.github/` PR), as `d02a9ae`. `src/primer/_conventions.py` holds the four allowlists, `Allowed`, `REQUIRED_TAGS`, `SHARED_LOGGER` and `SHARED_GIT`. `tests/test_conventions.py` loads it with `load_script` (a `conventions` fixture) and `scan_duplicates.py` loads it by path from `--root`, so the scan no longer executes a test file. Scan on `main`: the same 17 findings, the same known/new split; only the `git-rev-parse` hint names the new file |

## Decisions

- **2026-11-22** — Keep implementation and review decoupled, and add reconciliation at the seams
  instead of review gates, because waiting on review rounds is the cost the owner is avoiding.
- **2026-11-22** — Mechanical checks come before process steps in the build order (S1 before S3), because
  a test fails without anyone remembering to run it.
- **2026-11-22** — Merge order follows dependencies, not readiness: a slice that adds a shared helper
  merges before the slices that should use it, and the consumers list it under *Depends on*. A consumer
  that is ready first waits, or ships with the gap recorded as an allowlist entry and a ticket.
- **2026-11-22** — Existing divergent call sites are allowlisted with a reason and a key, not migrated
  in S1, so the guardrail lands without a cross-area refactor.

- **2026-11-23** — S1's allowlists count, and an entry that no longer matches fails. `start_run`
  is allowlisted by (file, count) and git helpers by (file, function name), so a second
  `start_run` in an already-listed file is still caught. The shared logger and the shared git
  helper are named constants (`SHARED_LOGGER`, `SHARED_GIT`), not allowlist entries, so S2 moves
  the helper by changing one constant. A stale entry fails so the list shrinks with each
  migration. No expiry dates yet: that is an Open question for the repository owner, and the
  entry shape (`Allowed`) leaves room for one.
- **2026-11-23** — S1's tag check reads literals only. A tag dict that is neither a literal at the
  call site nor a name bound to one in the same or an enclosing scope (keys added with
  `tags["k"] = v` before the call count) is listed in `TAGS_UNCHECKED` with a reason. That the
  shared logger writes the seven tags is asserted once, by `tests/drawing/test_tracking.py`, not
  repeated in `test_conventions.py`. The owner scan counts a dict display that has a literal
  `"owner"` and at least three other required tag keys, or a name bound to one that later gets
  `name["owner"] = "<str>"`, so a config dict is not a tag dict. `set_tags` is read only on
  `mlflow` and `self._mlflow` and a literal there is held to all seven tags; a dict changed by
  `update`, `setdefault` or `|=` is unreadable. Today the unchecked list covers only
  `story/grid.py` (tags arrive as a parameter); `drawing/sensitivity.py` was listed until #46 merged.
- **2026-11-24** — The `loop-worker` implements only the "wait" outcome of the 2026-11-22 merge-order
  Decision, not "ship with the gap recorded", because nobody is there to approve an allowlist entry.
  `LOOP_EMPTY` therefore means no slice is ready and none is waiting on an open PR; a wait ends in
  `LOOP_WAIT`. A `LOOP_WAIT` iteration uses one of the Ralph prompt's `--max-iterations`; that is
  accepted while a slice waits, and is an Open question for the owner if it proves wasteful.

- **2026-11-24** — S5 drops the plan's generic repeated-literal rule ("the same string literal in
  more than three modules") and checks three conventions instead: a hand-written tag set (four or
  more of the seven required tags in one dict), `slice/…` metric names with different separators,
  and one `yip-…` experiment name in two modules. On `main` the generic rule reported 82 literals,
  nearly all data-schema column names (`license`, `record_id`, `batch_id`) that modules share on
  purpose through the data contracts. A list that long would be ignored. The targeted checks found
  what the seams review found by hand: five hand-written tag sets and three slice-name styles.
  After the independent review of #53: the same-name rule counts module-level functions only
  (`_load` on seven classes is polymorphism), `slice-style` flags only the separators other than the
  documented `/`, the required tags are read from `tests/test_conventions.py`, and every
  `start_run` call is listed, known when S1 allowlists its file.

- **2026-11-24** — The KAN-38 owner accepted the recommendations on the open points of S4–S8 and
  the seams report (`docs/briefs/seams-2026-11-24.md`, added by #52):
  - **S8 stays lenient.** A `KAN-` key or a slice label anywhere in a question counts as tracked.
    Move to a `*Tracked:*` marker once that is the norm across plans.
  - **A cross-slice duplicate is a Fix, not Blocking** (S4). The reconcile step already asks the
    author to explain any divergence, and a Fix can be argued down where a Blocking finding cannot.
  - **S5's targeted checks replace the generic literal rule.** S5 reading
    `tests/test_conventions.py` for the allowlists is accepted for now. Moving the allowlists into a
    shared module is a follow-up, best done when S2 creates one anyway.
  - **One cross-area logger issue, not one per area:** **KAN-131**, linked to KAN-128. It covers
    the seams findings N2–N4: four loggers, the tag set written out five times, and three
    slice-name styles. Splitting it would invite three different fixes. No separate issue for
    illustration's `:` unless KAN-131 waits.
  - **The golden fakes are KAN-132,** linked to KAN-89, covering seams findings N5–N6.
    **S7 is dropped** in its favour, so the gap is not tracked twice. The golden runner's owner
    chooses between adapters and rewriting the fakes.
  - **S8 keeps KAN-38** rather than a key of its own: it is a small process script, and a ticket
    would add overhead without adding an owner.

- **2026-11-25** — The KAN-38 owner added S9–S12 from the third review round's untracked
  follow-ups, and put the status table right (S4, S5, S6 and S8 merged on 2026-11-25). S9 uses a
  committed baseline rather than a diff against `origin/main` (reasons in S9). S12 waits on S2,
  because both live in the module whose home the repository owner has not yet chosen.

- **2026-12-01** — S2's helper lives in `src/primer/_git.py`, chosen by the KAN-38 owner in the
  repository owner's absence. The plan gave that choice to the repository owner, who was asked on #50
  on 2026-11-25 and had not replied. So this is the KAN-38 owner's call, made to unblock S2 and S12,
  not the repository owner's sign-off; @keithfernandes12 can move it in review, and then only
  `SHARED_GIT` in `tests/test_conventions.py` and the imports change.
  - **Why `_git.py` over `primer/evaluation/`.** A closer look corrected one earlier argument:
    areas already import `primer.evaluation.contract`, and both packages' `__init__` files are empty,
    so `evaluation/` would not drag in the golden runner. The real difference is ownership. In
    `evaluation/`, git reading would be reviewed with the golden runner, which KAN-132 is about to
    rework. In `_git.py` it belongs to no area, which needs a CODEOWNERS line so it is not orphaned.
  - **`git_state(package)` takes the caller's folder,** because the dirty check is scoped to the
    folder git runs in. Moved unchanged, it would have reported the shared module's folder for
    everyone.
  - **The golden runner passes the repository root:** a gate result depends on every area and on
    `configs/golden/`. Its recorded commit is unchanged, and it now records `git_dirty` too.
  - **`$PRIMER_GIT_SHA` is a fallback, never an override.** An installed package (a container, a
    Vertex AI job) has no `.git`, so every cloud run would record `unknown`. The image can set it at
    build time. A local run is not affected by a stray variable, and `dirty` stays None (unknown) in a
    container rather than claiming clean.
  - **Stated limits, in the docstring:** changes outside the folder passed are not seen; untracked
    files count as dirty; the commit is short.

- **2026-12-01** — S9 counts each baseline fingerprint, rather than storing it once. Line numbers
  are left out of a fingerprint, so `story/grid.py`'s two hand-written tag sets (`:228`, `:341`)
  share one. A baseline that held the fingerprint once would hide a third copy in that file, so an
  entry records how many are accepted, and one more is new. Every entry also names the Jira issue
  that tracks it and the reason it stays, the rule S1's allowlists follow. A test refuses an
  entry without one, so `--update-baseline` cannot quietly accept a finding nobody owns.
  `review-pr` now reads a change to the baseline file as something to review: adding an entry or
  raising a count hides a duplicate from every later scan.

- **2026-12-01** — S12's module is `src/primer/_conventions.py`, beside `_git.py`, because the
  plan ties it to the git helper's home; if the repository owner moves `_git.py`, this moves with it.
  - **Both readers load it by path from the tree they check,** never `import primer._conventions`.
    The editable install points `primer` at the main checkout's `src/`, so an import would read the
    wrong allowlists when `review-pr` runs the test or the scan on an exported PR head (`--root`).
    The test uses `load_script`, so `tests/` still has one loader (S11).
  - **The scan keeps its own loader** (`spec_from_file_location` in `scan_duplicates.py`), because it
    runs as a script outside pytest and so cannot use the `load_script` fixture. It now loads the
    shared module, not a test file.
  - **`REQUIRED_TAGS` and `Allowed` moved too,** because the scan and the test both read them. The
    scan keeps its fallback `REQUIRED_TAGS` for a tree with no module; a test still holds the two
    equal.
  - **The test's verdict helpers take the module as their first argument** rather than reading
    globals: a plain function cannot receive a fixture.
  - **A CODEOWNERS line for the new module** goes in its own `.github/` PR (S12b), as #63 did for
    `_git.py`.

## Verified facts

- **2026-11-22** — On `origin/main`, `mlflow.start_run(` appears in `drawing/tracking.py`,
  `drawing/sensitivity.py`, `speech/train.py` (two sites), `story/grid.py` (two sites) and
  `illustration/consistency/experiment.py`. Checked with `git grep` over `src` and `scripts`.
  (`drawing/sensitivity.py`'s was removed by #46.)
- **2026-11-22** — On `origin/main`, a private or public git-sha or git-state function is defined in five
  places: `drawing/evaluate.py` (`_git_state`), `evaluation/golden.py` (`_git_sha`), `speech/evaluate.py`,
  `story/grid.py`, and `illustration/consistency/experiment.py`. Checked the same way.
- **2026-11-22** — `drawing/tracking.py` defines `run_tags` (the seven required tags plus `kind`,
  `git_dirty` and `gate_eligible`; `owner` is required and must be non-empty), `run_params` and
  `log_run`.

- **2026-11-23** — Re-checked on `origin/main` at `a38c7ab` (after #39 and #44 merged), with
  `git grep` and then S1's `ast` scans. The 2026-11-22 facts still hold, with three details the
  scans have to handle:
  - **Call sites.** There are seven `.start_run(` calls. `story/grid.py` makes both of its calls
    through an attribute (`self._mlflow.start_run`), so the scan matches any `.start_run`, not only
    `mlflow.start_run`. `speech/train.py:350` re-opens a run by `run_id` and sets no tags.
  - **Where tags are set.** `illustration/consistency/experiment.py` and `story/grid.py` set tags
    with `set_tags(...)` inside the run.
  - **Tag dicts and owners.** Every literal tag dict (drawing, speech, illustration) has all seven
    required tags. The only literal owner was `drawing/sensitivity.py:439`, removed by #46.
- **2026-11-23** — `src/primer/data/versioning.py:40` (`_git_commit`) is a sixth place that runs
  `git rev-parse HEAD`, and S1's scan does not see it because its name is not `*git_sha*` or
  `*git_state*`. It is deliberately out of scope: it records the commit of a dataset version
  (`"git_commit"`, a full sha), not the provenance of a model run. S5 lists it.
- **2026-11-23** — S1's tests were re-run against #46's head `3db5f56` (merged into a scratch tree
  with this branch's `tests/test_conventions.py`): exactly three fail, the `drawing/sensitivity.py`
  `start_run`, `TAGS_UNCHECKED` and `OWNER_ALLOWED` entries. This corrects the S0 sha above: the
  earlier check was at `2f418ed`, and #46 has since added tests, a plan note and a stricter
  occlusion read in `tracking.py`.
- **2026-11-23** — #46 merged to `main` as `2d3f077`. S1 merged `main` and deleted the three
  `drawing/sensitivity.py` entries (`start_run`, `TAGS_UNCHECKED`, `OWNER_ALLOWED`); the scans then
  pass on the merged tree with no `drawing/sensitivity.py` allowance.
- **2026-11-23** — The Jira keys for the allowlist come from each file's commit history:
  - illustration consistency: KAN-103;
  - golden runner: KAN-89;
  - story grid: KAN-39;
  - speech git state: KAN-97, and speech logging: KAN-128.

- **2026-11-24** — Prep for S2 and S4–S8, read on `main` at `c331364`:
  - **Stage contracts are per area.** `src/primer/interface.py` does not exist; the contracts are
    in `src/primer/<area>/interface.py`, and `serving/book.py` composes them.
  - **The book test catches renames.** Renaming `StoryRequest.description` fails
    `test_serving_builds_a_complete_fake_book` (checked, then reverted).
  - **`verify.py` has no warn-only check type.**
  - **`_git_state` is package-scoped,** in both its `cwd` and its dirty check.
  - **`golden.py` points at a record that isn't there.** It says the fakes-versus-Protocols gap is
    recorded in `autonomous-loops.md`, and it is not.
  - **The open-questions probe:** 37 questions, 13 without a key, 5 with neither a key nor a
    slice, counting `- ` bullets only. The script, which also reads numbered lists, finds 13 of 47.

- **2026-12-01** — S9 on `main` at `f23fb7f`:
  - **Before the baseline:** the scan reported 18 findings, 12 known (S1) and 6 new: four
    hand-written tag sets (illustration, speech, and story twice) and two slice-name styles
    (illustration's `:`, story's `_`). All six are KAN-131's.
  - **After:** with those accepted, it reads `18 findings (0 new, 6 in baseline, 12 known); 0 stale
    baseline entries` and exits 0, so `verify` prints `OK  duplicates`.
  - **Mutation checks,** each caught by one test: keeping line numbers in the fingerprint,
    ignoring the count, and not warning on a stale entry.
- **2026-12-01** — S10's proof, on #45's branch (`feat/KAN-38-drawing-bias-report`), which has
  merged `main` several times, read at `f23fb7f` (at `9930f69` the counts are 13 and 132):
  - `git log $(git merge-base <branch> origin/main)..origin/main` shows **8** commits: only what
    landed since #45 last merged `main`.
  - The branch-point form (`O` = the oldest of #45's own commits, `8e7bdb0`, then
    `git merge-base origin/main ${O}^`) shows **127**: everything since #45 began.
  - So the old form is not only empty right after a merge of `main`, as the S10 slice text said; it
    under-reports after every one. That is the failure an author's reconcile pass must not have.

## Open questions

- **Where does the shared git-state helper live?** Candidates: a new `src/primer/_git.py`, or
  `primer/evaluation/`. *Recommended:* a leaf module with no model-area imports, chosen in S2. *Decides:*
  the repository owner. **The KAN-38 owner proposes `src/primer/_git.py` (2026-11-24):**
  `evaluation/` is the golden runner's area, so every model area would depend on the gate's package.
  Asked on #50; awaiting the repository owner. **Answered 2026-12-01 by the KAN-38 owner,
  provisionally: `src/primer/_git.py`** (Decisions, same date). The repository owner had not replied
  on #50 in six days, and can still move it in S2's review.
- **Should the other areas' logging move onto one shared helper, not only the drawing one?**
  `tracking.py` is drawing-specific (`STAGE = "drawing"`). *Recommended:* a separate slice after S1,
  led by whoever owns speech logging (KAN-128), generalising the helper rather than copying it.
  *Decides:* the owners of speech, story and illustration. **Tracked:** KAN-131 (2026-11-24).
- **Should S1's allowlist entries expire?** *Recommended:* yes, a date in each entry, so a forgotten
  exception shows up. *Decides:* the repository owner. **The KAN-38 owner supports expiry**
  (2026-11-24); asked on #50.
- **Narrow S7 to the golden-fakes seam, or close it?** The prep found that
  `src/primer/interface.py` does not exist and that the book test already covers renames
  (Verified facts, 2026-11-24). *Recommended:* narrow it, as the S7 prep says. *Decides:* the
  golden-gate owner (KAN-89). **Answered 2026-11-24 by the KAN-38 owner: S7 is dropped, and the
  seam is KAN-132,** so it is not tracked twice.

- **Should the S5 scan show only the findings a branch introduces?** Today `scan_duplicates.py` is
  stateless, so the six findings already on `main` print `WARN  duplicates` on every `verify` run
  and a person turns a finding that stays open into an Open question by hand. *Recommended:* a
  committed baseline file, or a diff against `origin/main`, as a follow-up to S5; reading
  `tests/test_conventions.py`'s constants without executing it belongs with the shared module
  (S2). *Decides:* the KAN-38 owner. **Tracked 2026-11-25 by the KAN-38 owner:** S9 (the baseline), and S12 for the constants.
  **Answered 2026-12-01, S9 ([#59](https://github.com/keithfernandes12/young-illustrators-primer/pull/59)):**
  a committed baseline, so a branch is warned only about what it adds.
- **Should S3's author-side commands use the branch point too?** `engineering-loop`,
  `loop-worker`, `docs/engineering/engineering-loop.md`, the PR template and S3's text above say
  `git log --stat <merge-base>..origin/main`, which is empty once the branch has merged `main`.
  S4 gives the form that works (`git rev-list --no-merges origin/main..<head> | tail -1`).
  *Recommended:* change them in a small follow-up to S3. *Decides:* the KAN-38 owner.
  **Tracked 2026-11-25 by the KAN-38 owner:** S10, with the PR-template line as S10b.
  **Answered 2026-12-01, S10 ([#60](https://github.com/keithfernandes12/young-illustrators-primer/pull/60)):**
  the skills and the process doc now use the branch-point form; the PR template is S10b,
  [#61](https://github.com/keithfernandes12/young-illustrators-primer/pull/61).
- **Should the other inline script loaders in `tests/` use `load_script`?** #51 adds the shared
  fixture in `tests/conftest.py`; `scripts/check_pr.py`, `tests/test_docs.py`,
  `tests/data/conftest.py` and three `tests/agent_hooks/` files still load scripts their own way.
  *Recommended:* one small PR, so the fixture removes duplication instead of being a sixth way.
  *Decides:* the KAN-38 owner. **Tracked 2026-11-25 by the KAN-38 owner:** S11.
  **Answered 2026-12-01, S11:** the five test loaders use `load_script`; the two scripts keep theirs.

## Out of scope

- Changing who reviews or how many rounds a review runs. The loop for that is in `autonomous-loops`.
- Rewriting the speech, story or illustration logging in this plan's first slices.
- Any model or data change. This plan touches process, docs, skills and tests.
