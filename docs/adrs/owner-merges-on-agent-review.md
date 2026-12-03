---
title: The owner merges on a clean agent review round, with merge commits and stacks up to 3 deep
type: adr
created: 2026-12-02
status: draft
author: rishiparekh
jira: [KAN-38]
tags: [process, review, git, agents]
related: [ai-coding-framework, cross-slice-coherence, mvp-cloud-deploy]
---

# The owner merges on a clean agent review round, with merge commits and stacks up to 3 deep

> **Draft until the team agrees.** Decided by the KAN-38 owner on 2026-12-02 and written into
> `AGENTS.md`, the engineering docs and the skills by #71 and #72. It changes how every teammate
> works, so it becomes `accepted` only once the team has agreed. Agreement is a comment on the KAN-38
> Jira issue from each collaborator listed in `.github/CODEOWNERS`; Jira is where it lasts, because
> #71 is merged by the owner first. The KAN-38 owner changes the status to `accepted` in the PR that
> links those comments.

## Context

Until 2026-12-02 the rule was: a teammate who did not write a PR approves and merges it, PRs are
squash-merged, and stacks go at most 2 deep (`AGENTS.md`; the CODEOWNERS decision of 2026-10-25 in
`docs/plans/ai-coding-framework.md`, open question 1).

In practice that stalled the MVP plan (`docs/plans/mvp-cloud-deploy.md`):

- **Approvals were the queue.** Agent PRs waited on a teammate's approval, and `loop-worker`'s
  review-queue rule stopped a loop at three waiting agent PRs
  (`.claude/skills/loop-worker/SKILL.md` at `e18b8f6`, before #71 removed it). The loop prompt
  `.claude/loops/goal-drawing-stage.md` at the same commit recorded that this stopped the
  drawing-stage loop before it built anything.
- **Two-deep stacks don't fit the work.** S6d (training, then re-measuring the fine-tuned model) and
  S6g → S6g2 need dependency chains, and slices waited for plan-status PRs to reach `main`.
- **Squash merges and the "rebase the upper branch" step need a force-push.** Agents can't
  force-push (the guard hook refuses it), so every merge under a stack became a hand-off to a
  person.
- **What the repository actually did was already different.** `main` merges with merge commits
  (`6f86dab`, `837ad31`), and #62 to #70 merged with no review. The `protect-main` ruleset file
  (written for KAN-19 on 2026-10-25, extended by #55) shows no sign of having been applied: #39 and
  #44 also merged with no approval. The GitHub API shows only today's state, so a ruleset applied
  earlier and then deleted cannot be ruled out.

## Options considered

1. **Keep teammate approval, and ask teammates to review faster.** It keeps a second human on
   every change. It's the status quo that stalled, and it depends on people outside this work
   being free.
2. **Teammate approval only for guardrail files** (`CODEOWNERS` paths), agent review for the rest.
   It keeps human review where a mistake affects everyone. But it splits the rule in two, and it
   keeps the approval queue for the PRs that change the process, which is where this work sits (a
   judgement, not a measurement).
3. **The owner merges once an independent agent review round has every finding dispositioned.**
   A teammate's approval is welcome but not required. Work never waits on another person. The
   cost is that no second human has to see a change before it lands, so the review round's
   quality is the only gate.

## Decision

Option 3. The person who owns the work merges a PR once an independent agent review round, run in a
separate session the person starts, has every finding dispositioned (`review-pr`, then
`fix-feedback`). Agents still never merge. PRs merge with **Create a merge commit**. Dependent
slices are stacked on their base slice's branch, at most 3 deep, and each slice records its own
plan-status row. Branches are kept current by merging forward (`main` into the bottom branch, each
branch into the one above), never by rebasing a pushed branch.

## Consequences

- **Easier:** dependency chains can be built without waiting; no force-push is ever needed, because
  a stacked branch already holds its base's commits and only needs `gh pr edit <n> --base main`;
  a review fix on a lower branch reaches the upper ones by a merge, so earlier reviews stay valid.
- **Harder:** nothing on GitHub requires a second person, so the review round must be independent
  of the session that wrote the code (a separate session, given the code, not the author's
  conclusions). History on `main` has merge commits rather than one commit per PR.
- **The `protect-main` ruleset conflicts with this.** `.github/rulesets/protect-main.json` requires
  1 approving review and last-push approval. On 2026-12-02 it was **not applied**: the repository
  had no rulesets and `main` reported `protected: false`. Applied as written, it would stop the
  owner merging under this rule. Before applying it, an admin either drops the approval
  requirement (keeping required CI, which is the option that keeps it) or adds a bypass actor, and
  updates `docs/engineering/ci.md` to match. A bypass is not the same trade:
  - Bypass actors are roles, teams or apps, not individual users. Teams are unavailable on this
    personal-account repository, so the options here are the Write role, the Admin role or an app.
  - GitHub describes a bypass as letting the actor bypass "the rules in the ruleset" and does not
    describe limiting it to one rule, so assume it also skips required CI and the up-to-date check.
  - It has two modes. With "Always allow" (the default) the actor is, by inference from the same
    wording, also free of the protections against force-push and deletion; GitHub's page does not
    spell this out. With "For pull requests only" the actor must open a pull request and can merge
    it past the rules, and direct pushes stay blocked. The second is the narrowest option.
  - Five of the six collaborators, including the author, have the Write role and one has Admin.
    GitHub's page does not say whether a role bypass includes higher roles, so the reach is
    unverified: a Write bypass covers the five Write collaborators, and may or may not cover the
    admin. An Admin bypass covers only the admin and does not enable a non-admin owner.

  That is the admins' decision, not an agent's.
- **Until a ruleset is applied, GitHub enforces nothing on `main`,** including passing CI. The
  person merging checks that CI is green on the PR's latest commit.
- **Supersedes in part** the 2026-10-25 CODEOWNERS decision's premise that a teammate's approval
  gates every merge. `CODEOWNERS` still routes review requests.
