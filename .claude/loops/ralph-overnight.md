# Ralph overnight prompt

Start (from the repository root, with the ralph-loop plugin installed):

    /ralph-loop "Read .claude/loops/ralph-overnight.md and follow the prompt below its --- line." --max-iterations 12 --completion-promise "LOOP_EMPTY"

Cancel with `/cancel-ralph`. The plugin's Stop hook applies to every session in this project while
`.claude/ralph-loop.local.md` exists, so do not run a second interactive session in the same clone.

Prompt (everything below this line is what each iteration reads):

---

You are one iteration of an overnight run. Previous iterations left their work in git, in open PRs and
in docs/plans/mvp-cloud-deploy.md; read those, not your memory.

Run exactly one loop-worker iteration on docs/plans/mvp-cloud-deploy.md. Only slices with a Jira key,
not marked person-only, whose dependencies are merged or are open PRs it can stack on. The stack
limit (3 deep, then LOOP_WAIT stack-full) is the loop-worker's. Also stop early with
LOOP_WAIT review-queue-full if more than 5 agent-authored PRs are open across the repository (the
same cap as the drawing-stage prompt; raising it is a person's decision).

If no slice is ready and none is only waiting on an open PR, output <promise>LOOP_EMPTY</promise>.
If one is waiting, end with the loop-worker's LOOP_WAIT line: the plan is not finished. Otherwise
end with the loop-worker line.
