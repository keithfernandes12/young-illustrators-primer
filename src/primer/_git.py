"""The commit a run's code came from, and whether that code had uncommitted changes.

One function for every area (cross-slice-coherence S2). Before it, five modules each read the commit
their own way, and only drawing's recorded whether the tree was dirty. A metrics file or an MLflow
run carries ``git_sha`` and ``git_dirty`` so that a number can be traced to the exact code that
produced it; a copy that skips the dirty check lets a number claim a commit it was not run on.

This module imports no model area and nothing outside the standard library, so any area can use it
without depending on another. Its home was chosen on 2026-12-01 by the KAN-38 owner (see the plan's
Decisions); the repository owner may move it, and then only ``SHARED_GIT`` in
``primer/_conventions.py`` changes (that module moves with it).
"""

from __future__ import annotations

import os
import subprocess
from pathlib import Path

#: Set in a container image at build time: an installed package has no ``.git`` to read, so without
#: it every cloud run would record ``unknown``. Read only when git itself cannot answer.
SHA_ENV = "PRIMER_GIT_SHA"
TIMEOUT_S = 10


def git_state(package: Path) -> tuple[str, bool | None]:
    """``(short commit, dirty)`` for the code in ``package``. ``dirty`` is None when it is unknown.

    ``package`` is the caller's own folder, usually ``Path(__file__).parent``. Git runs there, not in
    the caller's working directory, so a run started from another repository still records this
    code's commit. The dirty check is scoped to ``package`` too, so the run's output files elsewhere
    in the repository do not read as changed code. Pass a wider folder (the repository root) when a
    result depends on more than one package, as the golden gate's does.

    Limits, stated so a reader does not over-trust the flag:

    - **Changes outside ``package`` are not seen.** Edits to a module the run imports from another
      folder leave ``dirty`` False.
    - **Untracked files count.** A stray scratch file inside ``package`` marks it dirty.
    - **The commit is short** (seven characters): enough to find it here, not a permanent identifier.
    - **The nearest enclosing checkout answers.** If ``package`` sits inside some other git
      checkout (a ``.venv`` under a repository, say), git reports that repository's commit and
      ``$PRIMER_GIT_SHA`` is not consulted.

    It never raises. Without git, or on a timeout, the commit falls back to ``$PRIMER_GIT_SHA`` and
    then to ``"unknown"``, and ``dirty`` is None.
    """

    def git(*args: str) -> str | None:
        try:
            result = subprocess.run(
                ["git", *args],
                capture_output=True,
                text=True,
                # Undecodable bytes (a path in a legacy encoding) must not raise: this never raises.
                errors="replace",
                check=False,
                timeout=TIMEOUT_S,
                cwd=package,
            )
        except (OSError, subprocess.SubprocessError):
            return None
        return result.stdout.strip() if result.returncode == 0 else None

    sha = git("rev-parse", "--short", "HEAD")
    if not sha:
        return os.environ.get(SHA_ENV, "").strip() or "unknown", None
    status = git("status", "--porcelain", "--", ".")
    return sha, None if status is None else bool(status)
