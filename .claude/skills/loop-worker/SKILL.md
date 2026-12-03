---
name: loop-worker
description: Run one unattended iteration of the engineering loop inside /loop, /goal, or a Ralph loop. Picks exactly one ready slice from docs/plans/*.md, builds it with the engineering-loop skill, proves it with verify, and opens a draft PR with create-pr. Use when asked to "work the plan", "take the next slice", "run overnight", or when a loop prompt names this skill. Never merges, never deploys to prod, never asks questions it cannot get answered: it records them and moves on.
---

# Loop worker

The repo's process is `engineering-loop`. This skill is the thin wrapper that makes it safe to
run with nobody watching: one slice per iteration, a hard stop when stuck, and a clear last line
for the loop to read.

## One iteration

1. **Orient.** Read `AGENTS.md`, the plan you are told to work (default
   `docs/plans/mvp-cloud-deploy.md`), its Status table, Decisions, Verified facts and Open
   questions. Run `gh pr list --label agent-authored --state open`. If a stack is already 3 deep
   and its bottom PR has not merged, do not add a fourth to it (step 2 says what to print).
   Then run `gh pr list --state open --json number,title,headRefName,files`
   (all open PRs, not only labelled ones) for step 2: a helper file or module an open PR adds that
   a slice's *Touches* would also use is a reason to wait.
2. **Pick** the first slice whose State is `not started`, whose `Depends on` slices are `merged`
   or open as PRs, that has a `Jira` key, and that is not marked `person-only`. If a dependency, or
   an open PR that adds a shared helper the slice should use, is not merged, build the slice
   **stacked on that PR's branch** so it reuses the helper instead of copying it
   (`docs/plans/cross-slice-coherence.md`, merge order), as long as the stack stays at most 3 deep
   (`AGENTS.md` -> Stacks). A slice that needs two unmerged branches is not ready. If none is
   ready, print `LOOP_EMPTY` and stop, unless a slice was skipped only for one of those reasons,
   because the plan is not finished: print `LOOP_WAIT <slice> stack-full` when its stack is
   already 3 deep, or `LOOP_WAIT <slice> waiting-on-#<pr>` (the lowest PR it waits on) when it
   needs two unmerged branches.
3. **Check the contract.** If its Acceptance cannot be shown false, or the sources disagree, do not
   guess: add the question under Open questions in the plan (on a `docs/KAN-<n>-<slug>` branch,
   as a draft PR) and print `LOOP_BLOCKED <slice> needs-decision`. This replaces "ask the person",
   because nobody is there to answer.
4. **Build** the slice with `engineering-loop` steps 2 to 5, on a branch named
   `<type>/KAN-<n>-<slug>` from current `main`, or from the dependency's branch when stacking
   (step 2). If a local branch matching `*/KAN-<n>-*` for the slice's Jira key already exists from
   an earlier `LOOP_WAIT` in step 5, continue on it whatever its slug, instead of creating another.
   Narrowest test first, then `python .claude/skills/verify/scripts/verify.py --quick` while
   iterating.
5. **Reconcile** with `main` and update the record (`engineering-loop` step 6, up to opening the
   PR): fetch, read what landed since the branch point (the two commands in `engineering-loop`
   step 6, not `git merge-base HEAD origin/main`, which misses everything before the last merge of
   `main`) and the open PRs, reuse anything that landed in this slice's area, and run
   `tests/test_conventions.py`. If a merge of `main` is needed, do it now, before the proof below,
   so the proof describes the tree you push. When stacked, merge forward as `AGENTS.md` -> Stacks
   says (`main` into the bottom branch when it requires, then each branch into the one above it),
   never rebase. A push to an existing PR's branch is allowed only if that PR is `agent-authored`
   and has no `review-pr-manifest` in its comments or reviews whose `"head"` is its current
   `headRefOid` (`gh pr view <n> --json labels,headRefOid,comments,reviews`), because a push moves
   the head a review round is anchored to. Check every PR in the chain this way before making any
   merge on any of them. If one fails, merge nothing and push nothing, so no stack is left half
   merged: commit your work on the local slice branch, leave the plan's Status row `not started`,
   skip steps 6 and 7, and end with `LOOP_WAIT <slice> needs-merge-forward-on-#<pr>` (step 4 picks
   the branch up again next time). Otherwise append dated Decisions and Verified facts to the plan
   and fix any document the change made untrue.
6. **Prove.** Full `python .claude/skills/verify/scripts/verify.py` must print `VERIFY_RESULT: PASS`.
   Model slices also need `golden-gate` for their group; slices touching child data, logs,
   prompts or storage need `privacy-guard`. At most 3 fix attempts on the same failure; then
   record what you tried as a dated Verified fact, mark the slice `blocked` in the Status table,
   and print `LOOP_BLOCKED <slice> <reason>`.
7. **Ship** with `create-pr` (draft, `agent-authored`, `needs-reviewer`, Jira key, provenance
   line, the `Reconciled with main at <sha>` line, and for a stacked PR `--base` set to the
   dependency's branch and a **Stack** line). Don't review it in this run: a stack is reviewed
   in a separate session the person starts. Update the plan's Status row to
   `in review` with the PR number in the same branch.
8. **End** the turn with exactly one line:
   `LOOP_DONE <slice> <PR URL>` | `LOOP_BLOCKED <slice> <reason>` | `LOOP_EMPTY` | `LOOP_WAIT <slice or plan> <reason>`.

## Things unattended agents must not do here

Everything `AGENTS.md` forbids, plus: do not move or create Jira issues (those are `ask` rules and
would stall the loop; comment on the PR instead), do not open a session from
`.claude/worktrees/` (permissions do not load there; see `AGENTS.md` -> Check your setup), do not
edit `.github/`, `configs/golden/`, or `.claude/skills/golden-gate/thresholds.json`, and do not
deploy anywhere except staging through `deploy-cloud-run`, and only when the slice says so.
