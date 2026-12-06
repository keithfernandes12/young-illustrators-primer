"""Retrain the read-aloud stage after a monitoring breach, and redeploy only if the result is better.

``python -m primer.speech.retrain --decision decision.json --out DIR`` runs, in order:

1. **notify** that retraining was triggered, with the monitor's reasons.
2. **train**: ``train.py`` on the configured data (re-pulled from its pinned source, Speechocean762
   until MyST, KAN-101/112) for the deployed model and the alternatives in ``retrain.candidates``,
   logged to MLflow. ASR is pretrained, so "retraining" is re-running model selection.
3. **register**: ``register.py`` on the run ``train.py`` picked. It compares the run with the
   ``production`` version and registers nothing unless it is better (KAN-145), which is the
   guideline's "if the new model performs better, deploy it; if not, keep the existing model".
4. **deploy**: ``infra/speech/deploy.sh`` puts the new ``candidate`` on Cloud Run as a 0% canary and
   smoke-tests it. Promotion stays a person's step.
5. **notify** the outcome: ``rejected`` (production kept), ``deployed`` (a canary awaits promotion)
   or ``failed``.

It writes ``verdict.json`` to ``--out`` and prints ``RETRAIN_RESULT: <outcome>``. Each step is a
subprocess through an injectable runner, so tests run the whole flow without a model or a cloud.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from primer.speech.monitor import MONITOR_CONFIG, load_rule

ROOT = Path(__file__).resolve().parents[3]
DEPLOY = ROOT / "infra" / "speech" / "deploy.sh"
BASELINE = "whisper-small-en"


@dataclass(frozen=True)
class Step:
    returncode: int
    output: str


#: ``run(command) -> Step``; a subprocess in production, a script in tests.
Runner = Callable[[Sequence[str]], Step]
#: ``notify(subject, body) -> sent``; `primer.data.alerts.send_alert` in production.
Notifier = Callable[[str, str], bool]


def subprocess_runner(command: Sequence[str]) -> Step:
    completed = subprocess.run(list(command), capture_output=True, text=True, check=False)
    sys.stdout.write(completed.stdout)
    sys.stderr.write(completed.stderr)
    return Step(completed.returncode, completed.stdout + completed.stderr)


def email_notifier(subject: str, body: str) -> bool:
    from primer.data.alerts import send_alert

    return send_alert(f"[yip-asr] {subject}", body)


def chosen_run(selection: Mapping[str, Any]) -> tuple[str | None, bool]:
    """``(run id, below target)`` for the run `train.py` picked, or ``(None, False)`` if none."""
    name = selection.get("selected") or selection.get("best_available")
    if not name:
        return None, False
    return selection.get("run_ids", {}).get(name), not selection.get("selected")


def retrain(
    decision: Mapping[str, Any],
    rule: Mapping[str, Any],
    out: Path,
    *,
    run: Runner = subprocess_runner,
    notify: Notifier = email_notifier,
    python: str = sys.executable,
) -> dict[str, Any]:
    """Run the pipeline and return the verdict. Never deploys a model `register.py` refused."""
    reasons = "\n".join(f"- {r}" for r in decision.get("reasons", [])) or "- (no reasons recorded)"
    notify("retraining triggered", f"The monitor found:\n{reasons}\n\nRe-running model selection now.")
    retrain_rule = rule["retrain"]
    verdict: dict[str, Any] = {"trigger": decision.get("reasons", []), "outcome": "failed"}

    names = [BASELINE, *[n for n in retrain_rule["candidates"] if n != BASELINE]]
    train = [python, "-m", "primer.speech.train", "--out", str(out / "selection"), "--no-sensitivity"]
    train += ["--max-clips", str(retrain_rule["max_clips"])]
    for name in names:
        train += ["--only", name]
    trained = run(train)
    selection_path = out / "selection" / "selection.json"
    if not selection_path.exists():
        verdict["reason"] = f"train.py wrote no selection (exit {trained.returncode})"
        notify("retraining failed", verdict["reason"])
        return verdict
    selection = json.loads(selection_path.read_text(encoding="utf-8"))
    run_id, below_target = chosen_run(selection)
    verdict["selection"] = {k: selection.get(k) for k in ("selected", "best_available", "rejected")}
    if run_id is None:
        verdict |= {"outcome": "rejected", "reason": "no candidate passed selection; production kept"}
        notify("retraining rejected", verdict["reason"])
        return verdict
    if below_target and not retrain_rule["allow_below_target"]:
        verdict |= {
            "outcome": "rejected",
            "reason": "the best candidate misses the WER target; production kept",
        }
        notify("retraining rejected", verdict["reason"])
        return verdict

    register = [python, "-m", "primer.speech.register", "--run-id", run_id]
    if below_target:
        register.append("--allow-below-target")
    registered = run(register)
    verdict["run_id"] = run_id
    if registered.returncode != 0:
        # register.py refuses anything not better than production: the existing model stays.
        last = registered.output.strip().splitlines()
        verdict |= {"outcome": "rejected", "reason": last[-1] if last else "register.py refused"}
        notify("retraining rejected", f"register.py kept production:\n{registered.output.strip()}")
        return verdict

    deployed = run(["bash", str(DEPLOY), "--alias", "candidate"])
    if deployed.returncode != 0 or "SMOKE_RESULT: PASS" not in deployed.output:
        verdict["reason"] = f"deploy.sh exit {deployed.returncode}; the canary was not smoke-tested"
        notify("retraining deploy failed", f"{verdict['reason']}\n\n{deployed.output[-2000:]}")
        return verdict
    canary = next((line for line in deployed.output.splitlines() if "promote.sh" in line), "")
    verdict |= {"outcome": "deployed", "promote": canary.strip()}
    notify(
        "new model deployed as a canary",
        f"Run {run_id} beat production and passed the smoke test at 0% traffic.\n"
        f"A person promotes it:\n  {canary.strip()}",
    )
    return verdict


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--decision", type=Path, required=True, help="monitor.py's decision.json")
    parser.add_argument("--config", type=Path, default=MONITOR_CONFIG)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    decision = json.loads(args.decision.read_text(encoding="utf-8"))
    if not decision.get("retrain"):
        print(f"RETRAIN_RESULT: skipped ({decision.get('result')})")
        return 0
    args.out.mkdir(parents=True, exist_ok=True)
    verdict = retrain(decision, load_rule(args.config), args.out)
    (args.out / "verdict.json").write_text(json.dumps(verdict, indent=2) + "\n", encoding="utf-8")
    print(f"RETRAIN_RESULT: {verdict['outcome']}")
    return 0 if verdict["outcome"] in ("deployed", "rejected") else 1


if __name__ == "__main__":
    sys.exit(main())
