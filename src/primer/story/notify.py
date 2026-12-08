"""Email the team when yip-story's retraining loop acts, through `primer.data.alerts`.

    python -m primer.story.notify triggered --decision work/drift/decision.json --run-url <url>
    python -m primer.story.notify proposed  --verdict work/retrain/verdict.json --run-url <url>
    python -m primer.story.notify rejected  --verdict work/retrain/verdict.json [--why "..."] --run-url <url>
    python -m primer.story.notify deployed  --revision <rev> [--verdict verdict.json] --reason
        push|retrain --run-url <url>
    python -m primer.story.notify deploy-failed --revision <rev> --reason push|retrain --run-url <url>
    python -m primer.story.notify unrecorded --revision <rev> --verdict verdict.json --record <uri> \
        --project <project> --run-url <url>
    python -m primer.story.notify record-skipped --revision <rev> --serving <rev> --why stale|conflict \
        --verdict verdict.json --record <uri> --project <project> --run-url <url>

Three events from the brief -- retraining triggered, a new model deployed, a retrain rejected -- plus
a retrain's proposal, which waits for a person to approve its promotion (nothing promotes by itself),
and a failed deploy, which needs a person as much as the others. The bodies hold configuration names,
metrics and reasons only: `decision.json` and `verdict.json` never contain request or story text.

Uses only the standard library and `primer.data.alerts`, so a workflow can install the package with
`--no-deps` to send one. An alert never fails its job: `send_alert` logs instead when mail is not
configured or fails (PRIMER_ALERT_EMAILS, PRIMER_SMTP_USER, PRIMER_SMTP_PASSWORD; see alerts.py).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from primer.data.alerts import send_alert

LABEL = "best available, demo only, not gate-passing"
SELECTED_LABEL = "selected under selection@1, demo only, not release-gated"  # retrain.SELECTED_LABEL


def _choice(side: dict[str, Any]) -> str:
    return f"{side.get('model')} t{side.get('temperature')} n{side.get('max_new_tokens')}"


def _metrics_line(side: dict[str, Any]) -> str:
    m = side.get("metrics") or {}
    keys = ("target_word_inclusion", "success_rate", "first_attempt_valid_json_rate", "raw_safety_flag_rate")
    return ", ".join(f"{k} {m.get(k)}" for k in keys)


def triggered(decision: dict[str, Any], run_url: str) -> tuple[str, str]:
    lines = [
        (
            f"Retraining (re-selection among the pinned models on CPU; nothing is trained) was triggered for "
            f"yip-story ({decision.get('status')}, {decision.get('n_requests')} "
            f"live requests over {decision.get('window_days')} days)."
        ),
        "",
        "Why:",
    ]
    lines += [f"  - {r}" for r in decision.get("reasons") or ["forced by a manual run"]]
    lines += [
        "",
        f"Live rates: {json.dumps(decision.get('rates', {}))}",
        "The story grid now re-runs on CPU on the latest data; production keeps serving until a",
        "candidate beats it on the same requests and passes the canary smoke test.",
        "",
        f"Run: {run_url}",
    ]
    return "yip-story retraining triggered", "\n".join(lines)


def proposed(verdict: dict[str, Any], run_url: str) -> tuple[str, str]:
    cand = verdict.get("candidate", {})
    label = SELECTED_LABEL if verdict.get("selection_passing") else LABEL
    noise = verdict.get("noise") or {}
    lines = [
        "A re-selected yip-story configuration beat production on the same requests. It is a proposal:",
        "nothing has been promoted. Its canary is deployed at 0% traffic and smoke-tested, and promotion",
        'waits for a person to approve it (DEPLOY.md, "Drift and retraining").',
        "",
        f"Candidate:  {_choice(cand)} ({label}): {_metrics_line(cand)}",
        (
            f"Production: {_choice(verdict.get('production', {}))}: "
            f"{_metrics_line(verdict.get('production', {}))}"
        ),
        f"Measured on: {json.dumps(verdict.get('measured_on', {}))}",
        (
            f"Noise test: paired bootstrap over requests, lower bound of the inclusion gain "
            f"{noise.get('lower_bound')} at alpha {noise.get('alpha')} ({noise.get('family_alpha')} split "
            "over "
            f"{noise.get('comparisons')} configurations compared, {noise.get('draws')} draws)"
        ),
        "",
        "It has not passed the release gate (no golden gate runs on CPU). Approve only for the demo.",
        "",
        f"Approve or reject in the run: {run_url}",
    ]
    return "yip-story retrain proposal: approval needed", "\n".join(lines)


def rejected(verdict: dict[str, Any], run_url: str, why: str | None = None) -> tuple[str, str]:
    lines = [
        "The re-selected yip-story candidate was rejected; production is unchanged.",
        "",
        f"Candidate:  {_choice(verdict.get('candidate', {}))}: {_metrics_line(verdict.get('candidate', {}))}",
        (
            f"Production: {_choice(verdict.get('production', {}))}: "
            f"{_metrics_line(verdict.get('production', {}))}"
        ),
        f"Measured on: {json.dumps(verdict.get('measured_on', {}))}",
        "",
        "Why:",
    ]
    lines += [f"  - {r}" for r in ([why] if why else verdict.get("reasons") or [])]
    lines += ["", f"Run: {run_url}"]
    return "yip-story retrain rejected, production kept", "\n".join(lines)


def deployed(
    revision: str, reason: str, run_url: str, verdict: dict[str, Any] | None = None
) -> tuple[str, str]:
    lines = [
        f"A new yip-story revision is serving 100% of traffic: {revision} ({reason}).",
        "It passed the canary smoke test (/healthz, /health, one POST /story), and a person approved",
        "its promotion.",
    ]
    if verdict:
        cand = verdict.get("candidate", {})
        label = SELECTED_LABEL if verdict.get("selection_passing") else LABEL
        lines += [
            "",
            f"Configuration: {_choice(cand)} ({label})",
            f"Metrics: {_metrics_line(cand)}",
            (
                f"Replaced: {_choice(verdict.get('production', {}))}: "
                f"{_metrics_line(verdict.get('production', {}))}"
            ),
        ]
    else:
        lines += ["", f"Configuration: from story_serve.yaml or the production record ({LABEL})."]
    lines += ["", f"Run: {run_url}"]
    return f"yip-story deployed: {revision}", "\n".join(lines)


def _run_id(run_url: str) -> str:
    """The Actions run id at the end of `.../actions/runs/<id>`, for `gh run download`."""
    tail = run_url.rstrip("/").rsplit("/", 1)[-1]
    return tail if "/actions/runs/" in run_url and tail.isdigit() else "<run id>"


def unrecorded(revision: str, verdict: dict[str, Any], run_url: str, record_uri: str,
               project: str) -> tuple[str, str]:
    """A retrained choice was approved and promoted, but writing the production record failed. It serves
    now, and the next push deploy, which reads the record, would quietly put the old choice back.

    The fix it gives is `primer.story.record` with this run's revision, record and project, not a plain
    copy: the by-hand write then makes the same checks as the workflow's (the revision still serves, and
    nobody wrote the record meanwhile) and adds the same `revision` and `recorded_at` (PR #104 review F17).
    """
    cand = verdict.get("candidate", {})
    lines = [
        f"ACTION NEEDED: yip-story revision {revision} serves 100% of traffic ({_choice(cand)}), but the",
        "production record was not written. The next push deploy reads the record and would serve the",
        "previous choice again.",
        "",
        "Write the record by hand from this run's story-retrain artifact, through the same checks as the",
        'workflow (DEPLOY.md, "Drift and retraining", "If a promotion is NOT recorded"):',
        f"  gh run download {_run_id(run_url)} --name story-retrain --dir work/retrain",
        (
            f"  python -m primer.story.record --candidate work/retrain/candidate_record.json "
            f"--revision {revision} --uri {record_uri} --project {project}"
        ),
        "",
        "RECORD_OUTCOME=written (exit 0) is done. stale (exit 3) means another revision serves now: leave",
        "the record as it is. conflict (exit 4) means someone else was writing it: run the command again.",
        "",
        f"Run: {run_url}",
    ]
    return f"yip-story deployed but NOT recorded: {revision}", "\n".join(lines)


def record_skipped(revision: str, serving: str, why: str, verdict: dict[str, Any],
                   run_url: str, record_uri: str, project: str) -> tuple[str, str]:
    """The record write was refused (`primer.story.record`): writing it would have been stale or would
    have overwritten a concurrent write. The record is left as is, and a person checks it."""
    cand = verdict.get("candidate", {})
    if why == "stale":
        cause = [f"yip-story now serves {serving or 'no single revision at 100%'}, a later deploy, not this",
                 "revision. Writing this record would make the next push deploy put the older choice back."]
    else:
        cause = ["The record kept changing while this run was writing it, over every retry: other runs were",
                 "recording at the same time. This write was refused rather than overwrite them."]
    lines = [f"CHECK: yip-story revision {revision} ({_choice(cand)}) was approved and promoted, but the",
             "production record was NOT written, on purpose.", "", *cause, "",
             "The record was left as is. Check that it names the choice of the revision serving 100% now:",
             f"  gcloud storage cat {record_uri} --project {project}",
             (f"  gcloud run services describe yip-story --region us-central1 "
              f"--project {project} --format='value(status.traffic)'"),
             "Do not copy this run's candidate_record.json over it unless this revision serves.", "",
             f"Run: {run_url}"]
    return f"yip-story record NOT written ({why}): {revision}", "\n".join(lines)


def deploy_failed(revision: str, reason: str, run_url: str) -> tuple[str, str]:
    body = (f"The yip-story deploy ({reason}) did not promote. Canary revision: {revision}.\n"
            "Traffic only moves after a passing smoke test and a person's approval, so callers kept the\n"
            "previous revision.\n"
            f"Read the deploy log in the run: {run_url}")
    return "yip-story deploy failed, previous revision kept", body


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "event",
        choices=[
            "triggered",
            "proposed",
            "rejected",
            "deployed",
            "deploy-failed",
            "unrecorded",
            "record-skipped",
        ],
    )
    parser.add_argument("--decision", type=Path)
    parser.add_argument("--verdict", type=Path)
    parser.add_argument("--revision", default="unknown")
    parser.add_argument("--reason", default="push")
    parser.add_argument("--why")
    parser.add_argument("--serving", default="")
    parser.add_argument("--run-url", default="")
    parser.add_argument("--record", help="the production record's URI (unrecorded, record-skipped)")
    parser.add_argument("--project", help="the project that holds the record and the service")
    args = parser.parse_args(argv)
    if args.event in ("unrecorded", "record-skipped") and not (args.record and args.project):
        parser.error(f"{args.event} needs --record and --project, so its email names the real record")

    def load(path: Path | None) -> dict[str, Any]:
        return json.loads(path.read_text(encoding="utf-8")) if path and path.exists() else {}

    if args.event == "triggered":
        subject, body = triggered(load(args.decision), args.run_url)
    elif args.event == "proposed":
        subject, body = proposed(load(args.verdict), args.run_url)
    elif args.event == "rejected":
        subject, body = rejected(load(args.verdict), args.run_url, args.why)
    elif args.event == "unrecorded":
        subject, body = unrecorded(args.revision, load(args.verdict), args.run_url, args.record, args.project)
    elif args.event == "record-skipped":
        subject, body = record_skipped(args.revision, args.serving, args.why or "stale", load(args.verdict),
                                       args.run_url, args.record, args.project)
    elif args.event == "deployed":
        subject, body = deployed(args.revision, args.reason, args.run_url, load(args.verdict) or None)
    else:
        subject, body = deploy_failed(args.revision, args.reason, args.run_url)
    print(f"{subject}\n{body}")
    send_alert(subject, body)
    return 0


if __name__ == "__main__":
    sys.exit(main())
