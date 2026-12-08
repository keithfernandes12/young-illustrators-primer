#!/usr/bin/env python3
"""Decides the one required check, ci-pass (run by .github/workflows/ci.yml; ci-hardening S2).

Reads NEEDS, the `toJSON(needs)` of the ci-pass job, and EVENT, the event that started the run.
Passes only if every job ci-pass needs succeeded. The one allowed exception is `pr-rules` skipped
on a run that is not for a pull request (a push to main has no title or body to check).

`checks` is the whole of checks-by-type.yml, called as a reusable workflow. Its result already
folds in that workflow's rules: a warn-only job's failure or a job its path filter skipped does not
fail it, while a failed `changes` or `terraform` does. So nothing here knows about file types.

Anything else fails, including `cancelled` and a `skipped` that has no reason to be: a job that
never ran has proved nothing, and ci-pass is the check that GitHub keeps for the commit.
"""

from __future__ import annotations

import json
import os
import sys

SKIPPABLE_OUTSIDE_PULL_REQUESTS = {"pr-rules"}


def verdict(needs: dict[str, dict], event: str) -> tuple[bool, list[str]]:
    """Whether ci-pass passes, and one line per job saying why."""
    if not needs:
        return False, ["ci-pass needs no jobs, so it would pass without checking anything"]
    ok, lines = True, []
    for job in sorted(needs):
        result = needs[job].get("result", "")
        if result == "success":
            lines.append(f"{job}: success")
        elif result == "skipped" and job in SKIPPABLE_OUTSIDE_PULL_REQUESTS and event != "pull_request":
            lines.append(f"{job}: skipped, as it is on a {event} run")
        else:
            ok = False
            lines.append(f"{job}: {result or 'no result'} -> ci-pass fails")
    return ok, lines


def main() -> int:
    needs = json.loads(os.environ.get("NEEDS") or "{}")
    ok, lines = verdict(needs, os.environ.get("EVENT", ""))
    for line in lines:
        print(line)
    if not ok:
        print("::error::ci-pass: a required job did not succeed (see above)")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
