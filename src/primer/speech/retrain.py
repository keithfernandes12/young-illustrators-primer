"""Re-run model selection for the read-aloud stage, as a person, after a retraining request.

The monitor never runs this: on a model breach it emails a request (`monitor.py request`). ASR is
pretrained, so "retraining" here is re-selection: score candidates, pick one, register it only if it
beats production. Re-running it on the same candidates and data picks production again, so it is
worth running after something it chooses from has changed: a new candidate in
``configs/speech_baseline.yaml``, a new data revision (KAN-112), or children's speech (KAN-101).

``python -m primer.speech.retrain --out DIR [--only NAME ...] [--allow-below-target]`` runs:

1. **train**: ``train.py`` on the evaluation config's own data and clip count, the same clips
   production was measured on, for the baseline, production's configuration (read from the
   registry, so it is re-scored whichever model was promoted) and ``--only`` (by default
   ``CANDIDATES``). Logged to MLflow, so register.py can compare like with like.
2. **register**: ``register.py`` on the run ``train.py`` picked, as ``candidate``. It registers
   nothing unless the run beats production (KAN-145). A model below the WER target is registered only
   with ``--allow-below-target``, which a person passes knowingly.
3. It stops there and prints the deploy command: deploying is a separate step a person runs.

It writes ``verdict.json`` (with whether each email was sent) and prints
``RETRAIN_RESULT: registered|rejected|failed``. Each step is a subprocess through an injectable runner,
so tests run the whole flow without a model or MLflow.
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from primer.speech.monitor import Notifier, email_notifier
from primer.speech.register import MODEL_NAME

BASELINE = "whisper-small-en"
#: The deployed model and the alternatives worth trying again.
CANDIDATES = ("whisper-small-en-guarded", "distil-small-en-guarded", "whisper-base-en-guarded")
#: What register.py prints when it refuses on purpose. Any other failure is "failed", not "rejected".
REFUSED = "not registered, production unchanged:"
DEPLOY = "bash infra/speech/deploy_asr.sh   # a person, from their own terminal"


@dataclass(frozen=True)
class Step:
    returncode: int
    output: str


#: ``run(command) -> Step``; a subprocess in production, a script in tests.
Runner = Callable[[Sequence[str]], Step]


def subprocess_runner(command: Sequence[str]) -> Step:
    completed = subprocess.run(list(command), capture_output=True, text=True, check=False)
    sys.stdout.write(completed.stdout)
    sys.stderr.write(completed.stderr)
    return Step(completed.returncode, completed.stdout + completed.stderr)


def chosen_run(selection: Mapping[str, Any]) -> tuple[str | None, bool]:
    """``(run id, below target)`` for the run `train.py` picked, or ``(None, False)`` if none."""
    name = selection.get("selected") or selection.get("best_available")
    if not name:
        return None, False
    return selection.get("run_ids", {}).get(name), not selection.get("selected")


def retrain(
    out: Path,
    *,
    candidates: Sequence[str] = CANDIDATES,
    production: str | None = None,
    allow_below_target: bool = False,
    run: Runner = subprocess_runner,
    notify: Notifier = email_notifier,
    python: str = sys.executable,
) -> dict[str, Any]:
    """Re-select and register; return the verdict. Never deploys and never moves production."""
    verdict: dict[str, Any] = {"outcome": "failed", "emails": []}

    def tell(subject: str, body: str) -> None:
        verdict["emails"].append({"subject": subject, "sent": notify(subject, body)})

    # A same-day re-run must not register the previous run's pick if train.py dies (review of #115, F9).
    selection_dir = out / "selection"
    shutil.rmtree(selection_dir, ignore_errors=True)
    names = [BASELINE]
    for name in (production, *candidates):
        if name and name not in names:
            names.append(name)
    # No --max-clips: the evaluation config's clip count, so production's registered run and these
    # are scored on the same clips and register.py compares like with like (review of #115, F2).
    train = [python, "-m", "primer.speech.train", "--out", str(selection_dir), "--no-sensitivity"]
    for name in names:
        train += ["--only", name]
    trained = run(train)
    selection_path = selection_dir / "selection.json"
    if not selection_path.exists():
        verdict["reason"] = f"train.py wrote no selection (exit {trained.returncode})"
        tell("re-selection failed", verdict["reason"])
        return verdict
    selection = json.loads(selection_path.read_text(encoding="utf-8"))
    run_id, below_target = chosen_run(selection)
    verdict["selection"] = {k: selection.get(k) for k in ("selected", "best_available", "rejected")}
    if run_id is None:
        verdict |= {"outcome": "rejected", "reason": "no candidate passed selection; production kept"}
        tell("re-selection: production kept", verdict["reason"])
        return verdict
    if below_target and not allow_below_target:
        verdict |= {
            "outcome": "rejected",
            "reason": "the best candidate misses the WER target and --allow-below-target was not given; production kept",
        }
        tell("re-selection: production kept", verdict["reason"])
        return verdict

    register = [python, "-m", "primer.speech.register", "--run-id", run_id]
    if below_target:
        register.append("--allow-below-target")
    registered = run(register)
    verdict["run_id"] = run_id
    if registered.returncode != 0:
        refusal = next((line for line in registered.output.splitlines() if REFUSED in line), None)
        if refusal:
            verdict |= {"outcome": "rejected", "reason": refusal.strip()}
            tell("re-selection: production kept", f"register.py kept production:\n{refusal.strip()}")
        else:
            # MLflow down, a traceback, a bad flag: not a decision about the model (review of #115, F3).
            verdict["reason"] = f"register.py failed (exit {registered.returncode})"
            tell("re-selection failed", f"{verdict['reason']}:\n{registered.output.strip()[-2000:]}")
        return verdict

    verdict |= {"outcome": "registered", "next": DEPLOY}
    tell(
        "a better model is registered as candidate",
        f"Run {run_id} beat production and is registered as `candidate`. Nothing is deployed.\n"
        f"A person deploys it as a 0% canary with:\n  {DEPLOY}",
    )
    return verdict


def production_name(name: str = MODEL_NAME) -> str | None:
    """The candidate name of the version on ``production``, from its run's ``model.name`` param."""
    from mlflow.tracking import MlflowClient

    from primer.speech.register import aliased

    client = MlflowClient()
    version = aliased(client, name, "production")
    if version is None:
        return None
    return client.get_run(version.run_id).data.params.get("model.name")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--only", action="append", help=f"a candidate to re-score (default: {', '.join(CANDIDATES)})")
    parser.add_argument(
        "--allow-below-target",
        action="store_true",
        help="register a better model that still misses the WER target, tagged gate_passing=false",
    )
    args = parser.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)
    from mlflow.exceptions import MlflowException

    try:
        production = production_name()
    # MLflow down (requests' errors are OSErrors) or refusing: without production nothing is compared.
    except (MlflowException, OSError) as error:
        print(f"RETRAIN_RESULT: failed (could not read production from the registry: {error})")
        return 1
    verdict = retrain(
        args.out,
        candidates=tuple(args.only or CANDIDATES),
        production=production,
        allow_below_target=args.allow_below_target,
    )
    (args.out / "verdict.json").write_text(json.dumps(verdict, indent=2) + "\n", encoding="utf-8")
    print(f"RETRAIN_RESULT: {verdict['outcome']}")
    if verdict["outcome"] == "registered":
        print(f"NEXT: {DEPLOY}")
    return 0 if verdict["outcome"] in ("registered", "rejected") else 1


if __name__ == "__main__":
    sys.exit(main())
