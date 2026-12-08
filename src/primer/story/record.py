"""Write yip-story's production record only for the revision that serves, and never over a newer one.

    python -m primer.story.record --candidate work/retrain/candidate_record.json --revision <rev> \\
        --uri gs://yip-models/models/story/production.json [--service yip-story] [--region us-central1] \\
        [--project young-illustrators-primer]

`story-monitor.yml` promotes a re-selected choice in one job and records it in another, so two runs
can finish out of order. If A is promoted, then B is promoted and recorded, then A's late record job
wrote A, the next push deploy (`deploy.sh` reads the record) would put A back (PR #121 review, Adit).

So the write is refused unless both hold:

1. **The revision being recorded serves 100% of traffic on the service now.** A later promotion, a
   push deploy included, has replaced it otherwise, and the record is left as is.
2. **Nobody wrote the record since we looked.** The object's generation is read *before* the traffic
   check, and the copy is made with `--if-generation-match` that generation (0 when there is no
   record yet). A concurrent writer changes the generation, so this copy fails instead of overwriting.

Read the generation first: whichever of two racing writers copies second fails, whatever order the
checks ran in. The second copier can be the newest run, though: an older run that checked just before
the newer promotion may copy first. So a failed precondition is retried from step 1 (re-read the
generation, re-check traffic, copy). Every write is then made right after a check that its revision
serves, so the record ends on the revision that serves: the newest run retries and writes, and an
older run's retry comes back stale. Only a write that keeps losing for `ATTEMPTS` tries is a conflict.

A revision created between the promotion and the record for another reason (a settings change, say)
also makes the write stale, although the approved choice still serves. It is refused and emailed
like any stale write, and a person checks the record.

The record gains `revision` and `recorded_at`, so it names what it was written for;
`deploy.sh` reads only the serving fields and ignores them.

Exit codes, printed as `RECORD_OUTCOME=<outcome>` too: 0 written, 3 stale (another revision
serves), 4 conflict (the record changed while writing), 1 any other failure. Nothing is written
unless the outcome is `written`. Uses only the standard library and the `gcloud` CLI, so a workflow
can install the package with `--no-deps`.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

Runner = Callable[[Sequence[str]], "subprocess.CompletedProcess[str]"]

EXIT = {"written": 0, "error": 1, "stale": 3, "conflict": 4}
ATTEMPTS = 3


@dataclass(frozen=True)
class Outcome:
    outcome: str  # written | stale | conflict | error
    serving: str | None  # the revision serving 100%, when it was read
    detail: str


def run_gcloud(cmd: Sequence[str]) -> subprocess.CompletedProcess[str]:
    return subprocess.run(list(cmd), capture_output=True, text=True, check=False)


def serving_revision(service: dict[str, Any]) -> str | None:
    """The revision holding 100% of traffic in `gcloud run services describe --format=json`, if one does."""
    full = {t.get("revisionName") for t in service.get("status", {}).get("traffic", [])
            if t.get("percent") == 100 and t.get("revisionName")}
    return full.pop() if len(full) == 1 else None


def record(candidate: Path, *, revision: str, uri: str, service: str, region: str, project: str,
           runner: Runner = run_gcloud) -> Outcome:
    """Copy `candidate` to `uri` if `revision` serves 100% and the record is unchanged since it was read.

    A lost precondition is retried from the top, up to `ATTEMPTS` times (see the module docstring).
    """
    result = Outcome("error", None, "not attempted")
    for _ in range(ATTEMPTS):
        result = _attempt(candidate, revision=revision, uri=uri, service=service, region=region,
                          project=project, runner=runner)
        if result.outcome != "conflict":
            return result
    return result


def _attempt(candidate: Path, *, revision: str, uri: str, service: str, region: str, project: str,
             runner: Runner) -> Outcome:
    # 1. The generation, before anything else (see the module docstring). No record yet -> 0, which
    #    makes the copy fail if one appears meanwhile. Any other failure to read it is an error: it
    #    would otherwise surface as a misleading "conflict".
    described = runner(["gcloud", "storage", "objects", "describe", uri, "--format=value(generation)",
                        f"--project={project}"])
    if described.returncode == 0 and described.stdout.strip():
        generation = described.stdout.strip()
    elif "not found: 404" in described.stderr:  # only the missing-object answer, as read_record.sh
        generation = "0"
    else:
        return Outcome(
            "error", None, f"could not read the record's generation: {described.stderr.strip()[:300]}"
        )

    # 2. What serves now.
    svc = runner(["gcloud", "run", "services", "describe", service, f"--region={region}",
                  f"--project={project}", "--format=json"])
    if svc.returncode != 0:
        return Outcome("error", None, f"could not read {service}'s traffic: {svc.stderr.strip()[:300]}")
    try:
        serving = serving_revision(json.loads(svc.stdout))
    except json.JSONDecodeError:
        return Outcome("error", None, f"{service}'s description was not JSON")
    if serving != revision:
        return Outcome("stale", serving,
                       f"{service} serves {serving or 'no single revision at 100%'}, not {revision}; "
                       "a later deploy replaced it, so its record would be stale. Record left as is.")

    # 3. The copy, only if the generation is still the one read in step 1.
    body = json.loads(candidate.read_text(encoding="utf-8"))
    body.update(revision=revision, recorded_at=datetime.now(UTC).isoformat(timespec="seconds"))
    with tempfile.TemporaryDirectory() as tmp:
        staged = Path(tmp) / "production.json"
        staged.write_text(json.dumps(body, indent=2) + "\n", encoding="utf-8")
        copied = runner(["gcloud", "storage", "cp", str(staged), uri, f"--if-generation-match={generation}",
                         f"--project={project}"])
    if copied.returncode == 0:
        return Outcome("written", serving, f"recorded {revision} at {uri} (was generation {generation})")
    err = copied.stderr.strip()
    if "412" in err or "precondition" in err.lower():
        return Outcome("conflict", serving,
                       f"the record kept changing while writing ({ATTEMPTS} tries; generation {generation} "
                       "was no longer current each time). Not overwritten.")
    return Outcome("error", serving, f"copy failed: {err[:300]}")


def build_parser() -> argparse.ArgumentParser:
    """The command line; notify.py's "NOT recorded" email gives a command that this parses (its test
    checks)."""
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--revision", required=True)
    parser.add_argument("--uri", required=True)
    parser.add_argument("--service", default="yip-story")
    parser.add_argument("--region", default="us-central1")
    parser.add_argument("--project", default="young-illustrators-primer")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    result = record(args.candidate, revision=args.revision, uri=args.uri, service=args.service,
                    region=args.region, project=args.project)
    print(f"RECORD_OUTCOME={result.outcome}")
    print(f"RECORD_SERVING={result.serving or ''}")
    print(result.detail)
    return EXIT[result.outcome]


if __name__ == "__main__":
    sys.exit(main())
