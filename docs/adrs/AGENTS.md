# docs/adrs

An ADR records one decision that others must follow, and why: a library, a model, a data split, an
architecture boundary.

- Start from `_template.md`. `type: adr`; `status: draft` → `accepted` → `deprecated` or
  `superseded`.
- The status tracks the **decision**, not the document's trip through review. An ADR the owner
  has already decided is born `accepted`, in the pull request that writes it. `draft` means the
  decision is not settled — it is waiting on a person or on the team — and the ADR says in its
  first line who it is waiting for.
- File name is a plain slug (`split-by-book.md`); no numbers.
- Do not edit an accepted ADR to change its decision. Write a new ADR with `supersedes: <old-slug>`
  and set the old one's `superseded_by`.
- Link the ADR from the plans and code areas it governs (`related` in the plan; a line in the area's
  `AGENTS.md` if agents must know it).
