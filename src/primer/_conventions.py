"""The shared conventions and today's exceptions to them, read by both drift checks.

Two checks read this file (cross-slice-coherence S12):

- ``tests/test_conventions.py`` (S1) fails when ``src/`` drifts from a shared helper.
- ``scripts/scan_duplicates.py`` (S5) marks a finding *known* when the file is listed here.

Before S12, the scan found out what the test allowed by executing the test file. It now loads this
plain module, so an entry added here is seen by both.

**The allowlists are today's exceptions, not permission.** Each entry names a reason and a Jira key.
The test also fails on an entry that no longer matches the code, so the lists shrink as areas migrate
instead of silently keeping a stale exception. When an area moves onto the shared helper, delete its
entry in the same PR.

This module imports nothing, so both checks can load it by path from the tree they check (a
reviewer's export of a PR head, or a test's fixture tree) rather than whatever ``primer`` is
installed. It lives beside ``_git.py`` because the plan ties it to the git helper's home. If the
repository owner moves that, this moves with it.
"""

from __future__ import annotations

from dataclasses import dataclass

#: `docs/engineering/model-development.md` -> Tracking conventions.
REQUIRED_TAGS = frozenset({"stage", "owner", "data_version", "git_sha", "base_model", "gate_group", "where"})

#: Where a slice should start a run and read git state, relative to ``src/``.
SHARED_LOGGER = "primer/drawing/tracking.py"
SHARED_GIT = ("primer/_git.py", "git_state")


@dataclass(frozen=True)
class Allowed:
    """One existing exception: how many, why, and the ticket that will remove it."""

    count: int
    reason: str
    jira: str


#: ``.start_run(`` call sites outside the shared logger, by file, with how many each has today.
START_RUN_ALLOWED: dict[str, Allowed] = {
    "primer/speech/train.py": Allowed(
        2,
        "speech's own log_run (KAN-128 gaps fixed; one shared logger is KAN-131) and one re-open by id",
        "KAN-131",
    ),
    "primer/story/grid.py": Allowed(2, "the story grid's MlflowLogger predates tracking.py", "KAN-39"),
    "primer/illustration/consistency/experiment.py": Allowed(
        1, "the consistency threshold experiment predates tracking.py", "KAN-103"
    ),
}

#: Tag dicts that cannot be read statically, by file. Checked only that they exist, so a site that
#: later builds a literal is checked from then on.
TAGS_UNCHECKED: dict[str, str] = {
    "primer/story/grid.py": "tags arrive as a parameter of MlflowLogger.log_run / log_files (KAN-39)",
    "primer/speech/train.py": (
        "tags are built by speech's run_tags before the run opens (KAN-128); "
        "tests/speech/test_speech_tracking.py checks they carry the seven (KAN-131)"
    ),
}

#: Git-state functions other than the shared one, as (file, function name).
GIT_ALLOWED: dict[tuple[str, str], Allowed] = {
    ("primer/story/grid.py", "git_sha"): Allowed(1, "the story grid's copy", "KAN-39"),
    ("primer/illustration/consistency/experiment.py", "git_sha"): Allowed(
        1, "the consistency experiment's copy", "KAN-103"
    ),
}

#: Files with a literal owner in a dict, with how many.
OWNER_ALLOWED: dict[str, Allowed] = {}
