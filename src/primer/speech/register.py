"""Register a speech candidate in the MLflow Model Registry, and move or roll back its aliases.

    python -m primer.speech.register --run-id RUN [--allow-below-target] [--alias candidate|production --confirm]
    python -m primer.speech.register --promote VERSION --confirm   # after promote.sh moved Cloud Run's traffic
    python -m primer.speech.register --rollback --confirm

What gets registered is the frozen *configuration* -- ``recognizer.json``: checkpoint, revision and
decoding settings -- not a copy of the weights, which are packaged from Hugging Face at the pinned
revision. A registry version therefore means "this exact recogniser". Each version is tagged with
``model_config_sha256``, the hash of that file, which the worker reports from ``/ready`` so a deploy can
prove what it serves.

A run may be registered when ``train.py`` selected it and it meets the WER target. While no model
meets the target, the run ``train.py`` tagged ``best_available`` may be registered with
``--allow-below-target``, and its version is tagged ``gate_passing=false``: a labelled demo, never a
silent pass.

**Only if better (KAN-145).** When ``production`` already points at a version, the candidate must beat
it under the config's ``promotion`` rule (`beats_production`), compared on the same data and the same
scoring code (`champion_metrics`); otherwise nothing is registered and the existing model stays. The
comparison and every alias move are recorded in MLflow.

**Rollback.** Moving ``production`` keeps the version it replaced on ``rollback``; ``--rollback`` swaps
the two back, without a comparison, because going back is a person's decision, not a measurement.
Moving ``production`` either way changes what children hear: it needs ``--confirm``.
"""

from __future__ import annotations

import argparse
import getpass
import hashlib
import json
import os
import sys
from collections.abc import Mapping
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from primer.speech.evaluate import CONFIG, STAGE, load_config

MODEL_NAME = "primer-speech"
#: Scoping §7. `gate_passing` is judged against this, never against a CLI override.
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
    raise the runaway rate by no more than ``max_runaway_rise`` and widen the age-band WER gap by no
    more than ``max_gap_widen``. Each margin is about what sampling alone moves the figure by on 500
    clips (the config says why). A figure either side lacks is not compared (an older run may predate
    it); WER, which every run has, always is.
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
    if runaway is not None and old_runaway is not None and runaway - old_runaway > rule["max_runaway_rise"]:
        return f"asr_runaway_rate {runaway} rises more than {rule['max_runaway_rise']} above production's {old_runaway}"
    gap, old_gap = candidate.get(GAP), production.get(GAP)
    if gap is not None and old_gap is not None and gap - old_gap > rule["max_gap_widen"]:
        return f"{GAP} {gap} is more than {rule['max_gap_widen']} wider than production's {old_gap}"
    return None


def config_sha256(path: Path) -> str:
    """The hash the worker reports for the configuration it serves."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _missing(error: Exception) -> bool:
    """Whether an MLflow error means "nothing is there", as opposed to anything else going wrong.

    MLflow 3.18 raises RESOURCE_DOES_NOT_EXIST when the model was never registered and
    INVALID_PARAMETER_VALUE "Registered model alias ... not found." when the alias is unset
    (`store/model_registry/sqlalchemy_store.py`). A permission or network error is neither, and must
    stop the registration rather than read as an empty production.
    """
    code = getattr(error, "error_code", "")
    return code == "RESOURCE_DOES_NOT_EXIST" or (
        code == "INVALID_PARAMETER_VALUE" and "not found" in str(error)
    )


def aliased(client: Any, name: str, alias: str) -> Any | None:
    """The version ``alias`` points at, or None if the model or the alias does not exist yet."""
    from mlflow.exceptions import MlflowException

    try:
        return client.get_model_version_by_alias(name, alias)
    except MlflowException as error:
        if _missing(error):
            return None
        raise


def new_version(client: Any, name: str, run: Any) -> str:
    """Register the run's ``recognizer.json`` as a new version of ``name`` and return its number.

    Not ``mlflow.register_model``: that expects a logged MLflow model, and for a plain artifact it
    falls back to searching logged models, an endpoint servers before MLflow 3 lack (ours is 2.17).
    """
    from mlflow.exceptions import MlflowException

    try:
        client.create_registered_model(name)
    except MlflowException as error:
        if error.error_code != "RESOURCE_ALREADY_EXISTS":
            raise
    source = f"{run.info.artifact_uri}/recognizer.json"
    return str(client.create_model_version(name, source, run_id=run.info.run_id).version)


def same_clips(a: Any, b: Any) -> bool:
    """Both runs scored the same clips: the same ``data.*`` params and the same ``asr_clips``.

    ``data_version`` names only the dataset, revision and split, so a ``--max-clips 50`` run (or another
    ``misread_rate`` or ``seed``) carries the same tag as a 500-clip one; its WER is not comparable.
    """

    def data_params(run: Any) -> dict[str, str]:
        return {k: v for k, v in (run.data.params or {}).items() if k.startswith("data.")}

    return data_params(a) == data_params(b) and a.data.metrics.get("asr_clips") == b.data.metrics.get(
        "asr_clips"
    )


def champion_metrics(client: Any, run: Any, production: Any) -> tuple[dict[str, float] | None, str]:
    """Production's metrics measured the way the candidate's were, and which run they came from.

    Production's own run is used when it was scored on the same ``data_version`` with the same
    ``scoring_sha256`` and on the same clips (``same_clips``). Otherwise the candidate's ``batch`` is searched for a run of production's
    configuration (``train.py`` re-measures the deployed model alongside the candidates). Otherwise
    there is nothing fair to compare with, and None says so.
    """
    tags = run.data.tags
    own = client.get_run(production.run_id)
    same_tags = all(
        own.data.tags.get(k) == tags.get(k) and tags.get(k) for k in ("data_version", "scoring_sha256")
    )
    if same_tags and same_clips(own, run):
        return dict(own.data.metrics), str(production.run_id)
    production_config = (production.tags or {}).get("model_config_sha256")
    batch = tags.get("batch")
    if production_config and batch and batch != "unbatched":
        found = client.search_runs(
            [run.info.experiment_id],
            filter_string=f"tags.batch = '{batch}' and tags.model_config_sha256 = '{production_config}'",
            max_results=1,
        )
        if found:
            return dict(found[0].data.metrics), str(found[0].info.run_id)
    return None, ""


def _who() -> str:
    return os.environ.get("GITHUB_ACTOR") or getpass.getuser()


def _move_alias(client: Any, name: str, alias: str, version: str) -> None:
    """Point ``alias`` at ``version``, recording who moved it and when on the version."""
    client.set_registered_model_alias(name, alias, version)
    client.set_model_version_tag(name, version, f"alias.{alias}.by", _who())
    client.set_model_version_tag(
        name, version, f"alias.{alias}.at", datetime.now(UTC).isoformat(timespec="seconds")
    )


def _record_verdict(client: Any, run_id: str, verdict: Mapping[str, Any]) -> None:
    """The comparison, kept with the candidate's run rather than only printed."""
    client.log_dict(run_id, dict(verdict), "promotion/verdict.json")
    client.set_tag(run_id, "promotion.result", str(verdict["result"]))
    client.set_tag(run_id, "promotion.compared_with", str(verdict.get("compared_with") or "none"))


def rollback(client: Any, name: str) -> str:
    """Swap ``production`` and ``rollback``. Returns the version now in production."""
    previous = aliased(client, name, "rollback")
    if previous is None:
        raise ValueError(f"{name} has no rollback version to go back to")
    current = aliased(client, name, "production")
    _move_alias(client, name, "production", str(previous.version))
    if current is not None:
        _move_alias(client, name, "rollback", str(current.version))
    return str(previous.version)


def promote(client: Any, name: str, version: str) -> bool:
    """Point ``production`` at an existing ``version``, keeping the one it replaces on ``rollback``.

    The second half of a promotion: a person moves Cloud Run's traffic with ``promote.sh``, then this
    records in the registry which version now serves, so the next registration compares against it
    and ``--alias production`` deploys it (review of #114, F9). Nothing is re-registered or compared.
    Returns False, changing nothing, when ``version`` is already production: a redeploy of production
    (a code change) is promoted with the same two commands, and that is not an error.
    """
    target = client.get_model_version(name, version)
    current = aliased(client, name, "production")
    if current is not None and str(current.version) == str(target.version):
        return False
    if current is not None:
        _move_alias(client, name, "rollback", str(current.version))
    _move_alias(client, name, "production", str(target.version))
    return True


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--run-id", help="the train.py run to register")
    action.add_argument(
        "--rollback", action="store_true", help="swap production and rollback (needs --confirm)"
    )
    action.add_argument(
        "--promote",
        metavar="VERSION",
        help="point production at a registered version a person has just promoted (needs --confirm)",
    )
    parser.add_argument("--alias", default="candidate", choices=["candidate", "production"])
    parser.add_argument("--name", default=MODEL_NAME)
    parser.add_argument("--config", type=Path, default=CONFIG, help="where the promotion rule is read")
    parser.add_argument("--max-wer", type=float, default=MAX_WER, help="the target to register against")
    parser.add_argument(
        "--allow-below-target",
        action="store_true",
        help="register the best-available run although it misses the WER target; tagged gate_passing=false",
    )
    parser.add_argument("--confirm", action="store_true", help="required to move production, either way")
    args = parser.parse_args(argv)
    if (args.rollback or args.promote or args.alias == "production") and not args.confirm:
        parser.error("moving production is a person's decision: re-run with --confirm")
    rule = load_config(args.config)["promotion"]

    from mlflow.tracking import MlflowClient

    client = MlflowClient()
    if args.promote:
        if promote(client, args.name, args.promote):
            print(f"promoted: {args.name} version {args.promote} is production")
        else:
            print(f"unchanged: {args.name} version {args.promote} was already production")
        return 0
    if args.rollback:
        try:
            version = rollback(client, args.name)
        except ValueError as error:
            print(f"not rolled back: {error}", file=sys.stderr)
            return 1
        print(f"rolled back: {args.name} version {version} is production again")
        return 0

    run = client.get_run(args.run_id)
    config_path = Path(client.download_artifacts(args.run_id, "recognizer.json"))
    revision = json.loads(config_path.read_text(encoding="utf-8")).get("revision", "main")
    reason = refusal(run.data.tags, run.data.metrics, revision, args.max_wer, args.allow_below_target)
    production = aliased(client, args.name, "production") if reason is None else None
    verdict: dict[str, Any] = {"candidate": args.run_id, "rule": dict(rule), "compared_with": None}
    if reason is None and production is not None:
        champion, champion_run = champion_metrics(client, run, production)
        verdict |= {"production_version": str(production.version), "compared_with": champion_run or None}
        if str(production.run_id) == args.run_id:
            reason = "this run is already the production version"
        elif champion is None:
            reason = (
                "production was scored on other data or code and was not re-measured in this batch; "
                "re-run train.py with the production model among the candidates"
            )
        else:
            verdict["production_metrics"] = {
                k: champion.get(k) for k in ("asr_wer", "asr_misread_f1", "asr_runaway_rate", GAP)
            }
            reason = beats_production(run.data.metrics, champion, rule)
    if reason:
        _record_verdict(client, args.run_id, verdict | {"result": "refused", "reason": reason})
        print(f"not registered, production unchanged: {reason}", file=sys.stderr)
        return 1

    # The verdict says "registered" only once the version and its alias exist; a failure part-way
    # is recorded as "failed" (with the version, if one was made) and re-raised.
    made: str | None = None
    try:
        made = version = new_version(client, args.name, run)
        passing = run.data.metrics["asr_wer"] <= MAX_WER
        client.set_model_version_tag(args.name, version, "model_config_sha256", config_sha256(config_path))
        client.set_model_version_tag(args.name, version, "gate_passing", str(passing).lower())
        if args.alias == "production" and production is not None:
            _move_alias(client, args.name, "rollback", str(production.version))
        _move_alias(client, args.name, args.alias, version)
    except Exception as error:
        failed = {"result": "failed", "reason": f"registration failed: {error}", "version": made}
        _record_verdict(client, args.run_id, verdict | failed)
        raise
    _record_verdict(
        client, args.run_id, verdict | {"result": "registered", "reason": None, "version": version}
    )
    print(f"registered {args.name} version {version} as {args.alias!r} (gate_passing={str(passing).lower()})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
