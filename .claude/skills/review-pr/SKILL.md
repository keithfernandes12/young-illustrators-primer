---
name: review-pr
description: Review a pull request (remote mode, given a PR number or URL) or your own branch before opening a PR (local mode, no argument), using the repo's review checklist and finding categories — Blocking, Fix, Tidy, Follow-up — with stable finding IDs, and re-review after changes (follow-up mode). Never approves. Use when asked to review a PR, review #N, re-review, self-review, or "check my branch before I open a PR".
---

# Review a pull request

Checklist and categories: `docs/engineering/review-checklist.md`. Read it every time.

## 1. Pin what you are reviewing

- **Remote:** `gh pr view <n> --json number,title,body,headRefOid,baseRefName,isDraft,files,author`.
  The head commit comes from GitHub, never from the local checkout. Note it.
- **Local:** the change is `git diff $(git merge-base origin/main HEAD)` plus staged, unstaged and
  untracked files. Say whether uncommitted work was included.
- **Follow-up:** if an earlier review comment from this skill exists (it contains
  `<!-- review-pr-manifest`), switch to follow-up mode (step 7).

## 2. Read the governing sources

The linked Jira issue's acceptance criteria; the plan slice in `docs/plans/`; every `AGENTS.md` for
the touched folders; existing tests for the touched code. Treat the plan and PR description as
claims to check, not as proof.

**And what is around the PR** (`cross-slice-coherence S4`), so you can answer the cross-slice
question in step 3:

```bash
git fetch origin    # <head> and origin/main must both be current
gh pr list --state open --limit 100 --json number,title,headRefName,baseRefName,files
O=$(git rev-list --no-merges origin/main..<head> | tail -1)   # the oldest commit not on main
git log --stat $(git merge-base origin/main ${O}^)..origin/main
```

- `<head>` is the head from step 1 (`HEAD` in local mode). This is the range from the branch
  point, not `git merge-base <head> origin/main`: once the branch has merged `main`, that is
  `main`'s tip and the range is empty, which hides exactly what the merge brought in. It also
  works for a stacked PR, whose first commit sits on a lower PR's branch.
- If `O` is empty (the head is on `main`, or the PR is already merged) there is no range: say so
  instead of running the last command.
- A stacked PR's own change is `git diff origin/<baseRefName>...<head>`; `origin/main...<head>`
  is the whole stack.
- The list includes the PR itself and the PRs in its `baseRefName` chain. Those are `Depends on`,
  not siblings; skip them. `files` shows only overlap in the same file, so for a helper copied into
  another module read the sibling's `gh pr diff <n>` or grep it for new `def`s.

These are facts about the repository, not the author's reasoning, so reading them keeps the review
independent.

## 3. Review independently

Review from the diff and the sources, not from the author's summary. Give the diff to a fresh
reviewer that did not write the code: the **`pr-reviewer` agent**
(`.claude/agents/pr-reviewer.md`), which runs on Sonnet 5.5 and has the Opus-backed `advisor` tool.
Two models disagreeing is the point — the author's own model is the one already talked into the
code.

**Invoke it by name and do not pass a `model`.** A per-invocation `model` overrides the
definition's, so passing one silently puts the review back on whatever you were going to use
anyway. `Agent(subagent_type: "pr-reviewer", prompt: …)` and nothing else.

Where a review round is a *session* rather than a subagent (`AGENTS.md` -> Stacks: a stack is
reviewed in a session the person creates), the same pairing applies: start it with `model: "sonnet"`,
or set an existing one with `set_session_model`. Check:

- **Correctness and acceptance** — does the change do what the Jira issue and plan say?
- **Proof table** — every changed production file maps to a test, or to a stated reason. Behaviour
  with no proof is a finding. Would each new test fail if the behaviour were reverted?
- **Tests and CI** (`docs/engineering/ci.md`) — a `fix` without a regression test is a Fix finding;
  a non-hermetic test (network, bucket, uncontrolled time or randomness) is a Fix finding; anything
  that weakens CI (skip/xfail, deleted test, `# type: ignore`, `# noqa`, removed step, lowered
  threshold) without a stated reason is Blocking; `.github/` changes are checked against
  "Changing CI".
- **Rules in only one place** — a check enforced in the CLI or UI while the function below accepts
  anything is at least a Fix.
- **Cross-slice** — does this PR re-implement something now in `main`, or add something an open
  sibling PR also adds? Use the two inputs from step 2, and, if they exist, run
  `tests/test_conventions.py` and `scripts/scan_duplicates.py` on the PR head and again on its
  base (`git merge-base origin/main <head>` is wrong for a stacked PR; use `origin/<baseRefName>`),
  not on whatever branch is checked out. Export each with `git archive <sha> | tar -x -C
  <scratch>`, and run both with the repo venv interpreter (`.venv/Scripts/python.exe`; a bare
  `python -m pytest` lacks the dependencies): the scan with `--root <scratch>`, pytest on
  `<scratch>/tests/test_conventions.py` (it finds its own root). The scan reads the whole tree,
  and "new" means in neither an S1 allowlist nor the committed baseline
  (`scripts/scan_duplicates.baseline.json`, S9), not new in this PR. Run the head's
  `scripts/scan_duplicates.py` with `--all` and `--root` set to each export (a base older than S9
  has no `--all`), and compare all three sets, `[baseline]` and `[known]` as well as the new
  ones, which carry no tag, without the `:<line>` suffixes, which shift when a PR edits a file:
  the default output hides what the head's own baseline accepts, so a PR that adds a duplicate
  and its baseline entry prints the same as its base, and a base older than S9 has no baseline
  at all. A base older than S12 has no `src/primer/_conventions.py` (its allowlists were in its
  test file, which the scan no longer executes), so the scan warns on stderr and prints every
  S1-allowlisted site as new: on `main` before `837ad31`, 11 new and 0 known where the head says
  0 new and 11 known. That is not a finding; for such a base compare the findings without their
  tags. **A change to the baseline file in the diff accepts findings, so read it:** each added
  entry, or a raised `count`, hides a duplicate from every later scan, and needs a Jira key and
  a reason it is not fixed in this PR. A removed entry is the good direction. Exit 1 is a
  signal to read, not a failed check; 2 means it crashed or the root has nothing to scan. In
  local mode `git archive HEAD` leaves out uncommitted work, so scan a copy of the working tree
  instead, against the base at `git merge-base origin/main HEAD`. A yes is a **Fix**: name the
  existing helper or the sibling PR, by `path:line` or number, and name slices with their
  plan's slug.
- **Every checklist line**, especially data rules (raw/, licence, GCS in tests, split by book),
  privacy, and secrets.
- **Docs** — is any document now untrue? Is the plan's status table updated?
- If the working tree is clean: `gh pr checkout <n>` then `ruff check .`, `mypy src` and `pytest`; otherwise say
  they were not run.

## 4. Categorise every finding

Exactly one category each — **Blocking / Fix / Tidy / Follow-up** (definitions in the checklist).
Test for Blocking: does the PR's stated goal still hold if this is left as is? Add a severity P0–P3
for ordering only.

Give each finding a stable ID: `F1, F2, …` plus a fingerprint `<category>:<path>:<approx-line>:<short-slug>`.
On a re-review, reuse an earlier finding's ID when the fingerprint matches.

## 5. Write the review

```
Reviewed <head sha> (<remote|local>, <draft|ready>)

Blocking: F1 path:line — what is wrong — what to do      (or "none")
Fix:      ...
Tidy:     ...
Follow-up: ...  (suggest the Jira issue to open)
Questions: ...
Done well: at least one specific thing
Not checked: what this review could not see (CI, Jira, running the pipeline)
Next: what the author should do
```

## 6. Post (remote mode only, and only when the person says so)

Show the review to the person first. When they agree, post it as a **comment** review, ending with
a hidden manifest:

```
<!-- review-pr-manifest {"head":"<sha>","findings":[{"id":"F1","fingerprint":"...","category":"blocking","path":"...","line":12}]} -->
```

Before posting, check the head has not moved (`gh pr view <n> --json headRefOid`). If a manifest
for this same head already exists, do not post again.

**Never approve.** The merge decision is the person's, and only once every finding has a valid
disposition. A clean review round (every finding dispositioned) is what the person merges on; a
teammate's approval is not required (`AGENTS.md`).

**Reviewing a stack.** Given a stack (up to 3 PRs, each based on the one below), review each PR
against its own base (`origin/<baseRefName>...<head>`, step 2), then the top against `main`
(`origin/main...<top head>`) for what only shows across the stack: a helper one PR adds and the
next copies, a contract the upper PR assumes that the lower one changed. Post one review per PR;
put each finding on the PR whose code has the defect and name the other PRs it affects, so the
fix lands on the branch that needs it (`fix-feedback`).

## 7. Follow-up mode

Take the last manifest's head as the baseline; review `git diff <baseline>..<new head>` as new code
(the PR's own commits, not merges from `main`). **If a merge of `main` came in since the baseline,
ask the cross-slice question again**: a merge of `main` is where a new shared helper arrives, and
reviewing only the PR's own commits would miss it. Use step 2's range from the original branch
point, because the merge base moves when `main` is merged in and the new one gives an empty range.
The baseline-to-head diff then includes what the merge brought in. The PR's own change since the
baseline is that diff limited to the PR's own files:
`git diff <baseline>..<new head> -- $(git diff --name-only origin/<baseRefName>...<new head>)`.
For each earlier finding, read the author's reply —
`Fixed F1 (<commit>)`, `Tracked F1: KAN-…`, `Rebutted F1: <reason>` — and mark it **resolved**
(fixed and verified in the code, tracked with a real Jira key, or rebuttal accepted) or **still open**
(say why). Rebuttals must show the finding is factually wrong, not inconvenient; "already like that"
for a two-line fix, "tests would widen scope" for testable code, and "only P3" are not accepted.
Post a new review only if the head or a status changed.

## Never

Edit code, push, resolve the author's threads, approve, or merge. Local mode posts nothing.
