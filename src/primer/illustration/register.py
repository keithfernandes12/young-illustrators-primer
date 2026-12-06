"""Register an evaluated, pinned illustration configuration in MLflow.

Weights remain in the versioned read-only cache mirror. The registered artifact is the config;
production/rollback alias changes require a person's explicit confirmation, as in speech/register.py.
"""

from __future__ import annotations

import argparse
import math
from collections.abc import Mapping
from pathlib import Path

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


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", required=True)
    parser.add_argument(
        "--min-consistency",
        required=True,
        type=float,
        help="team-approved threshold; current golden threshold is unset",
    )
    parser.add_argument("--alias", default="candidate", choices=("candidate", "production", "rollback"))
    parser.add_argument("--confirm", action="store_true")
    args = parser.parse_args(argv)
    if args.alias != "candidate" and not args.confirm:
        parser.error("moving production or rollback requires a person's --confirm")
    import mlflow
    from mlflow.tracking import MlflowClient

    client = MlflowClient()
    run = client.get_run(args.run_id)
    config = Path(client.download_artifacts(args.run_id, "illustration.yaml"))
    version = ModelVersion.from_yaml(config)
    reason = refusal(run.data.tags, run.data.metrics, version, args.min_consistency)
    if reason:
        parser.exit(1, f"not registered: {reason}\n")
    registered = mlflow.register_model(f"runs:/{args.run_id}/illustration.yaml", MODEL_NAME)
    client.set_registered_model_alias(MODEL_NAME, args.alias, registered.version)
    print(f"registered {MODEL_NAME} version {registered.version} as {args.alias}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
