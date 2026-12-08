"""Register an evaluated, pinned illustration configuration in MLflow.

Weights remain in the versioned read-only cache mirror. The registered artifact is the config;
production/rollback alias changes require a person's explicit confirmation, as in speech/register.py.
"""

from __future__ import annotations

import argparse
import math
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from primer.illustration.model import ModelVersion

MODEL_NAME = "primer-illustration"


def refusal(
    tags: Mapping[str, str], metrics: Mapping[str, float], version: ModelVersion, threshold: float
) -> str | None:
    """Match evaluation evidence to the exact configuration being registered."""
    if not math.isfinite(threshold) or not 0 <= threshold <= 1:
        return "consistency threshold must be finite and between zero and one"
    if tags.get("stage") != "illustration" or tags.get("selected") != "true":
        return "run must be a selected illustration evaluation"
    if tags.get("model_config_sha256") != version.config_sha256:
        return "run was evaluated with a different model configuration"
    if tags.get("evaluation_kind") != "real":
        return "registration requires real-model evaluation, not fake metrics"
    score = metrics.get("clip_consistency", math.nan)
    if not math.isfinite(score) or not threshold <= score <= 1:
        return "run has no passing finite clip_consistency score"
    for revision in (version.base_revision, version.controlnet_revision):
        if len(revision) != 40 or any(c not in "0123456789abcdef" for c in revision):
            return "both model revisions must be pinned full commit hashes"
    return None


def create_version(client: Any, name: str, source: str, run_id: str) -> Any:
    """A new version of ``name`` whose source is the run's ``illustration.yaml``. Creates the model first.

    Not ``mlflow.register_model("runs:/<run>/illustration.yaml")``: with the team's MLflow 3.18 client, a
    runs:/ URI that holds no ``MLmodel`` folder makes it look the artifact up as a 3.x "logged model",
    an API the shared 2.17 server does not have (``docs/runbooks/mlflow-server.md``), so registration
    fails. ``create_registered_model`` and ``create_model_version`` with the artifact's own URI exist on
    both (KAN-200; the same calls registered ``primer-consistency`` against the live server).
    """
    from mlflow.exceptions import MlflowException

    try:
        client.create_registered_model(name)
    except MlflowException as error:
        if getattr(error, "error_code", "") != "RESOURCE_ALREADY_EXISTS":
            raise
    return client.create_model_version(name, source=source, run_id=run_id)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", required=True)
    parser.add_argument(
        "--min-consistency",
        required=True,
        type=float,
        help="team-approved threshold; the golden gate uses 0.6883 (thresholds.json, KAN-48)",
    )
    parser.add_argument("--alias", default="candidate", choices=("candidate", "production", "rollback"))
    parser.add_argument("--confirm", action="store_true")
    args = parser.parse_args(argv)
    if args.alias != "candidate" and not args.confirm:
        parser.error("moving production or rollback requires a person's --confirm")
    from mlflow.tracking import MlflowClient

    client = MlflowClient()
    run = client.get_run(args.run_id)
    config = Path(client.download_artifacts(args.run_id, "illustration.yaml"))
    version = ModelVersion.from_yaml(config)
    reason = refusal(run.data.tags, run.data.metrics, version, args.min_consistency)
    if reason:
        parser.exit(1, f"not registered: {reason}\n")
    registered = create_version(client, MODEL_NAME, f"{run.info.artifact_uri}/illustration.yaml", args.run_id)
    client.set_registered_model_alias(MODEL_NAME, args.alias, registered.version)
    print(f"registered {MODEL_NAME} version {registered.version} as {args.alias}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
