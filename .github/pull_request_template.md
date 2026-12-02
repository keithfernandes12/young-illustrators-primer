<!-- Title: type(scope): summary (KAN-<n>). CI checks it. PRs merge with a merge commit (AGENTS.md). -->

<!-- Stacked PR? Start the body with a **Stack** line: the PRs below and above, and the merge order. -->

## What changed

<!-- 2–5 sentences about behaviour, not a file list. -->

## Why

## Jira

- KAN-

## How it was checked

<!-- Commands run and their result (e.g. `pytest` → 138 passed). Say plainly what was NOT run or checked. -->

Reconciled with main at `<sha>`: reused … / not applicable / differs because …

<!-- <sha> is the origin/main commit you read up to. Read everything since the branch point and the open PRs, as the engineering-loop skill's step 6 does it, not from git merge-base, which misses what came before your last merge of main. Keep one line; say what you reused. On the second pass, read from this line's sha, because the merge base moves. See docs/engineering/engineering-loop.md step 6. -->

## Where the reviewer's judgement is needed

<!-- At most 3 lines: `file:line` — the question the reviewer must answer. Leave "None — mechanical change" only if true. -->

## Plan

<!-- docs/plans/<slug>.md and the slice with the plan's slug in front (`mvp-cloud-deploy S6f`), or "single-PR change". -->

## Reviewer

- [ ] Reviewer: ___ <!-- Write the reviewer's GitHub login, or the review session id for an independent agent round (a separate session), and remove the needs-reviewer label when a round claims the PR. -->

## Agent provenance

N/A
