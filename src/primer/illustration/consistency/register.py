"""Register the selected consistency scorer in the MLflow Model Registry. CLI: --run-id | --version.

What gets registered is the frozen *configuration*, ``scorer.json``: the embedder, its pinned
revision, the threshold and the scorer settings. The weights stay on Hugging Face at that revision.
A registry version therefore means "this exact scorer", ``embedders.load_scorer`` rebuilds it, and
rolling back means pointing the alias at an earlier version. This follows ``speech/register.py``.

Only the run that ``experiment.py`` selected may be registered, and only if its weights revision is
pinned, it has a threshold, and its test ROC-AUC clears ``MIN_ROC_AUC``. Moving the ``production``
or ``rollback`` alias changes which books pass as consistent, so it is a person's decision and needs
``--confirm``. The container push is the ``deploy-cloud-run`` skill's job.

    python -m primer.illustration.consistency.register --run-id <selected run>      # a new version
    python -m primer.illustration.consistency.register --version <N> --alias production --confirm
                                                                            # roll back: move only

``--version`` moves an alias to an existing version and registers nothing. That is the rollback:
registering the previous run again would create a duplicate version and leave ``production`` where
it was.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Mapping
from typing import Any

MODEL_NAME = "primer-consistency"
#: A floor, not the target. Below it the embedder barely tells "same book" from "another book of the
#: same publisher", so its threshold would not be measuring character identity. KAN-104 may raise it
#: once real numbers exist; the team decides the target, as it does for `clip_consistency`.
MIN_ROC_AUC = 0.70
SCORER_FILE = (
    "scorer.json"  # experiment.SCORER_FILE; not imported, so this CLI needs neither sklearn nor fairlearn
)


def refusal(tags: Mapping[str, str], metrics: Mapping[str, float], scorer: Mapping[str, Any],
            min_roc_auc: float = MIN_ROC_AUC) -> str | None:
    """Why this run may not be registered, or None if it may."""
    if tags.get("stage") != "illustration" or tags.get("component") != "consistency":
        return f"run is {tags.get('stage')!r}/{tags.get('component')!r}, not a consistency experiment run"
    if tags.get("selected") != "true":
        return "run was not selected by experiment.py"
    if "test_roc_auc" not in metrics:
        return "run has no test_roc_auc"
    if metrics["test_roc_auc"] < min_roc_auc:
        return f"test_roc_auc {metrics['test_roc_auc']} is below the {min_roc_auc} floor"
    if scorer.get("threshold") is None:
        return "scorer.json has no threshold"
    if scorer.get("revision", "main") == "main":
        return (
            "weights revision is 'main', which moves; pin a commit sha in configs/consistency.yaml and re-run"
        )
    return None


def create_version(client: Any, name: str, source: str, run_id: str) -> Any:
    """A new version of ``name`` whose source is the run's ``scorer.json``. Creates the model first.

    Not ``mlflow.register_model("runs:/<run>/scorer.json")``: with an MLflow 3.x client, a runs:/ URI
    that holds no ``MLmodel`` folder makes it look the artifact up as a 3.x "logged model", an API the
    team's 2.17 server does not have (``docs/runbooks/mlflow-server.md``), so registration fails.
    ``create_registered_model`` and ``create_model_version`` with the artifact's own URI exist on both.
    """
    from mlflow.exceptions import MlflowException

    try:
        client.create_registered_model(name)
    except MlflowException as error:
        if getattr(error, "error_code", "") != "RESOURCE_ALREADY_EXISTS":
            raise
    return client.create_model_version(name, source=source, run_id=run_id)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    target = parser.add_mutually_exclusive_group(required=True)
    target.add_argument("--run-id", help="register this experiment run's scorer.json as a new version")
    target.add_argument(
        "--version", help="move --alias to this existing version; registers nothing (rollback)"
    )
    parser.add_argument("--alias", default="candidate", choices=["candidate", "production", "rollback"])
    parser.add_argument("--name", default=MODEL_NAME)
    parser.add_argument("--min-roc-auc", type=float, default=MIN_ROC_AUC)
    parser.add_argument("--confirm", action="store_true", help="required to move production or rollback")
    args = parser.parse_args(argv)
    if args.alias != "candidate" and not args.confirm:
        parser.error(f"moving {args.alias!r} is a person's decision: re-run with --confirm")

    from mlflow.tracking import MlflowClient

    client = MlflowClient()
    if args.version:
        # A rollback points the alias at a version that already passed registration. Registering the
        # old run again would add a duplicate version and leave the alias where it was.
        client.get_model_version(args.name, args.version)  # refuses a version that does not exist
        client.set_registered_model_alias(args.name, args.alias, args.version)
        print(f"moved {args.name} {args.alias!r} to existing version {args.version}")
        return 0
    run = client.get_run(args.run_id)
    with open(client.download_artifacts(args.run_id, SCORER_FILE), encoding="utf-8") as handle:
        scorer = json.load(handle)
    reason = refusal(run.data.tags, run.data.metrics, scorer, args.min_roc_auc)
    if reason:
        print(f"not registered: {reason}", file=sys.stderr)
        return 1
    version = create_version(client, args.name, f"{run.info.artifact_uri}/{SCORER_FILE}", args.run_id)
    client.set_registered_model_alias(args.name, args.alias, version.version)
    print(f"registered {args.name} version {version.version} as {args.alias!r}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
