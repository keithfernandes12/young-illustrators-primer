"""Register a speech candidate in the MLflow Model Registry. CLI: --run-id [--alias --name --max-wer].

What gets registered is the frozen *configuration* -- ``recognizer.json``: checkpoint, revision and
decoding settings -- not a copy of the weights, which stay on Hugging Face at the pinned revision. A
registry version therefore means "this exact recogniser", and rolling back means pointing the alias
at an earlier version. Each version is tagged with ``model_config_sha256``, the hash of that file,
which the worker reports from ``/readyz`` so a deploy can prove what it serves.

A run may be registered when ``train.py`` selected it and it meets the WER target. While no model
meets the target, the run ``train.py`` tagged ``best_available`` may be registered with
``--allow-below-target``, and its version is tagged ``gate_passing=false``: a labelled demo, never a
silent pass.

**Only if better (KAN-145).** When ``production`` already points at a version, the candidate must beat
it under the config's ``promotion`` rule (`beats_production`); otherwise nothing is registered and the
existing model stays. Moving ``production`` or ``rollback`` changes what children hear and is a
person's decision: it needs ``--confirm``. The container push is the deploy script's job (KAN-195).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from primer.speech.evaluate import CONFIG, STAGE, load_config

MODEL_NAME = "primer-speech"
MAX_WER = 0.25
#: The slice gap `train.run_metrics` logs and the promotion rule compares.
GAP = "gap/age_band/asr_wer"


def refusal(
    tags: Mapping[str, str],
    metrics: Mapping[str, float],
    revision: str,
    max_wer: float = MAX_WER,
    allow_below_target: bool = False,
) -> str | None:
    """Why this run may not be registered, or None if it may."""
    if tags.get("stage") != STAGE:
        return f"run is stage {tags.get('stage')!r}, not {STAGE!r}"
    if "asr_wer" not in metrics:
        return "run has no asr_wer"
    below = metrics["asr_wer"] > max_wer
    if below and not allow_below_target:
        return (
            f"asr_wer {metrics['asr_wer']} is above the {max_wer} target (a demo needs --allow-below-target)"
        )
    chosen = tags.get("selected") == "true" or (allow_below_target and tags.get("best_available") == "true")
    if not chosen:
        return "run was not selected by train.py" + (
            "" if allow_below_target else " (nor tagged best_available)"
        )
    if revision == "main":
        return "checkpoint revision is 'main', which moves; pin a commit sha in the config and re-run"
    return None


def beats_production(
    candidate: Mapping[str, float], production: Mapping[str, float], rule: Mapping[str, Any]
) -> str | None:
    """Why the candidate does not beat the production model, or None if it does.

    It must lower WER by at least ``min_wer_gain``, lose no more than ``max_f1_drop`` of misread F1,
    not raise the runaway rate, and not widen the age-band WER gap. A figure either side lacks is not
    compared (an older run may predate it); WER, which every run has, always is.
    """
    gain = production["asr_wer"] - candidate["asr_wer"]
    if gain < rule["min_wer_gain"]:
        return (
            f"asr_wer {candidate['asr_wer']} vs production {production['asr_wer']}: "
            f"a gain of {gain:.4f} is under {rule['min_wer_gain']}"
        )
    f1, old_f1 = candidate.get("asr_misread_f1"), production.get("asr_misread_f1")
    if f1 is not None and old_f1 is not None and old_f1 - f1 > rule["max_f1_drop"]:
        return f"asr_misread_f1 {f1} drops more than {rule['max_f1_drop']} below production's {old_f1}"
    runaway, old_runaway = candidate.get("asr_runaway_rate"), production.get("asr_runaway_rate")
    if runaway is not None and old_runaway is not None and runaway > old_runaway:
        return f"asr_runaway_rate {runaway} is above production's {old_runaway}"
    gap, old_gap = candidate.get(GAP), production.get(GAP)
    if gap is not None and old_gap is not None and gap > old_gap:
        return f"{GAP} {gap} is wider than production's {old_gap}"
    return None


def config_sha256(path: Path) -> str:
    """The hash the worker reports for the configuration it serves."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _production_metrics(client: Any, name: str) -> tuple[str, dict[str, float]] | None:
    """``(run id, metrics)`` of the version ``production`` points at, or None if nothing is in production."""
    from mlflow.exceptions import MlflowException

    try:
        version = client.get_model_version_by_alias(name, "production")
    except MlflowException:
        return None
    return str(version.run_id), dict(client.get_run(version.run_id).data.metrics)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--alias", default="candidate", choices=["candidate", "production", "rollback"])
    parser.add_argument("--name", default=MODEL_NAME)
    parser.add_argument("--config", type=Path, default=CONFIG, help="where the promotion rule is read")
    parser.add_argument("--max-wer", type=float, default=MAX_WER)
    parser.add_argument(
        "--allow-below-target",
        action="store_true",
        help="register the best-available run although it misses the WER target; tagged gate_passing=false",
    )
    parser.add_argument("--confirm", action="store_true", help="required to move production or rollback")
    args = parser.parse_args(argv)
    if args.alias != "candidate" and not args.confirm:
        parser.error(f"moving {args.alias!r} is a person's decision: re-run with --confirm")
    rule = load_config(args.config)["promotion"]

    import mlflow
    from mlflow.tracking import MlflowClient

    client = MlflowClient()
    run = client.get_run(args.run_id)
    config_path = Path(client.download_artifacts(args.run_id, "recognizer.json"))
    revision = json.loads(config_path.read_text(encoding="utf-8")).get("revision", "main")
    reason = refusal(run.data.tags, run.data.metrics, revision, args.max_wer, args.allow_below_target)
    if reason is None:
        current = _production_metrics(client, args.name)
        if current is not None and current[0] == args.run_id:
            reason = "this run is already the production version"
        elif current is not None:
            reason = beats_production(run.data.metrics, current[1], rule)
    if reason:
        print(f"not registered, production unchanged: {reason}", file=sys.stderr)
        return 1
    version = mlflow.register_model(f"runs:/{args.run_id}/recognizer.json", args.name)
    passing = run.data.metrics["asr_wer"] <= args.max_wer
    for key, value in (
        ("model_config_sha256", config_sha256(config_path)),
        ("gate_passing", str(passing).lower()),
    ):
        client.set_model_version_tag(args.name, version.version, key, value)
    client.set_registered_model_alias(args.name, args.alias, version.version)
    print(
        f"registered {args.name} version {version.version} as {args.alias!r} (gate_passing={str(passing).lower()})"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
