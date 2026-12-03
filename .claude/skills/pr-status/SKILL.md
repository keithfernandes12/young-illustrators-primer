---
name: pr-status
description: Read-only check of a pull request (or all open PRs) — live state, checks, reviews, open feedback, linked Jira issue — and the one next action. Use when given a bare PR number or URL, or asked what is going on with a PR, what is blocking it, whether it is ready, or which PRs need review.
---

# PR status

Read-only: never post, approve, resolve, push, label or merge.

## 1. Snapshot from GitHub (not the local checkout)

```bash
gh pr view <n> --json number,title,state,isDraft,headRefName,baseRefName,headRefOid,reviewDecision,reviews,labels,mergeable,body
gh pr checks <n>
gh api repos/{owner}/{repo}/pulls/<n>/comments --paginate --jq length
gh api repos/{owner}/{repo}/issues/<n>/comments --paginate
```

For "all PRs": `gh pr list --json number,title,isDraft,labels,reviewDecision,author`.

Note the Jira key, the plan link, any `review-pr-manifest` (and the head it reviewed), and whether
a review round has run on the current head (`needs-reviewer` means one is still waiting).

## 2. Classify

One of: `local-branch`, `draft`, `needs-reviewer`, `in-review`, `changes-requested`,
`follow-up-needed` (new commits since the last review), `ready-to-merge` (the latest review round
has every finding dispositioned and CI is green; a teammate's approval is not required), `approved`
(a teammate approved), `blocked` (CI red, conflicts, or base PR not merged), `merged`, `closed`.

Precedence when several apply: `blocked`, then `follow-up-needed`, then `ready-to-merge`, then
`approved`. `ready-to-merge` needs the latest review round to cover the PR's current head, so any
newer commit, including a merge of `main` or of the base branch that `AGENTS.md` -> Stacks
requires, makes it `follow-up-needed` until the round is repeated. A round for a merge-only head
is short: `review-pr` follow-up mode re-checks the earlier findings and reads what the merge
brought in for the cross-slice question. Merge before the first round where you can. The merge
after a base PR lands cannot be done earlier, so expect one such round for each upper PR in a
stack (covering the base's merge commit and what `main` gained since the reviewed head).

Judge approval from the latest review by each reviewer, not from an empty `reviewDecision`. A check
that could not be read is unknown, not passing.

## 3. Output

| PR | State | Next action | Why |
|---|---|---|---|

Then blockers, and the one skill to run next (`fix-feedback`, `review-pr`, `create-pr`, or "needs
an independent review round"). A PR whose latest review round has every finding dispositioned and
CI green is ready for the person to merge; a teammate's approval is not required (`AGENTS.md`). A
stacked PR is `blocked` only until its base PR merges, then it needs `gh pr edit <n> --base main`
and one more merge of `main` into its branch (`AGENTS.md` -> Stacks).
