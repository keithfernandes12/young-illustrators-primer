"""Real, bounded local UNet LoRA optimization and checksummed adapter export.

Requires a licensed pinned manifest, offline base package and shared MLflow. No cloud launch,
registry alias or traffic change. A capped run proves optimization, not production quality.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
import time
from collections.abc import Callable
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any

from primer._git import git_state
from primer.drawing.tracking import tracked_run
from primer.illustration.artifact import _sha256, open_model
from primer.illustration.lora_data import LoraTrainConfig, read_lora_dataset
from primer.illustration.model import CONFIG_PATH, ModelVersion

TRAIN_CONFIG = Path(__file__).with_name("configs") / "illustration_lora.yaml"
CLOCK: Callable[[], float] = time.monotonic


def bounded_optimization(
    settings: LoraTrainConfig,
    step: Callable[[int], dict[str, float]],
    *,
    started: float,
    clock: Callable[[], float] = CLOCK,
    log: Callable[[dict[str, float], int], None] = lambda values, index: None,
) -> dict[str, Any]:
    history = []
    stopped_by = "max_steps"
    for index in range(settings.max_steps):
        if clock() - started >= settings.wall_clock_minutes * 60:
            stopped_by = "wall_clock"
            break
        values = step(index)
        if not all(math.isfinite(value) and value >= 0 for value in values.values()):
            raise FloatingPointError("non-finite or invalid optimizer result; no adapter may be published")
        history.append(values)
        log(values, index + 1)
    if not history:
        raise RuntimeError("no optimization step completed inside the training budget")
    return {
        "steps": len(history),
        "stopped_by": stopped_by,
        "completed": len(history) == settings.max_steps,
        "history": history,
    }


def output_directory(path: Path) -> Path:
    root = Path(__file__).resolve().parents[3]
    resolved = path.resolve()
    if resolved.is_relative_to(root) and not resolved.is_relative_to(root / ".local-data"):
        raise ValueError("training output inside the repo must be under .local-data")
    if resolved.exists():
        raise FileExistsError("training output already exists; use a new run directory")
    return resolved


def main(argv: list[str] | None = None) -> int:
    started = CLOCK()  # Metadata, weights and data reads count against the process cap.
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=CONFIG_PATH)
    parser.add_argument("--train-config", type=Path, default=TRAIN_CONFIG)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--data-version", required=True)
    parser.add_argument("--weights-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--owner", required=True)
    parser.add_argument("--device", choices=("cpu", "mps", "cuda"))
    parser.add_argument("--smoke", action="store_true", help="one real step, still requires weights and data")
    parser.add_argument("--training-process", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    settings = LoraTrainConfig.from_yaml(args.train_config)
    if not args.training_process:
        # A step-level check cannot stop model loading, a stuck optimizer or artifact upload.
        # The parent bounds the entire child process, including final evaluation and export.
        command = [
            sys.executable,
            "-m",
            "primer.illustration.train",
            *(argv or sys.argv[1:]),
            "--training-process",
        ]
        # Reserve bounded cleanup time inside the configured process budget.
        budget = settings.wall_clock_minutes * 60
        cleanup = min(3.0, budget / 10)
        try:
            return subprocess.run(command, timeout=budget - cleanup, check=False).returncode
        except subprocess.TimeoutExpired:
            marker = args.out / "run.json"
            try:
                if marker.is_file():
                    run_id = json.loads(marker.read_text())["run_id"]
                    subprocess.run(
                        [
                            sys.executable,
                            "-c",
                            (
                                "import sys; from mlflow.tracking import MlflowClient; "
                                "MlflowClient().set_terminated(sys.argv[1], 'FAILED')"
                            ),
                            run_id,
                        ],
                        timeout=cleanup,
                        check=False,
                        capture_output=True,
                    )
            except (OSError, ValueError, KeyError, subprocess.SubprocessError):
                print("tracking cleanup deferred; the timed-out run must not be selected", file=sys.stderr)
            print("training process exceeded its wall-clock cap; no release is permitted", file=sys.stderr)
            return 124
    configured_max_steps = settings.max_steps
    if args.smoke:
        settings = replace(settings, max_steps=1)
    out = output_directory(args.out)
    dataset = read_lora_dataset(args.manifest, args.data_version)
    if not os.environ.get("MLFLOW_TRACKING_URI", "").strip() or not args.owner.strip():
        parser.error("an explicit shared MLFLOW_TRACKING_URI and owner are required before training")
    config, version = open_model(args.weights_dir, check_hashes=True)
    if config.lora_sha256 is not None:
        parser.error("training requires the frozen base package, not an already adapted candidate")
    if ModelVersion.from_yaml(args.config).config_sha256 != version.config_sha256:
        parser.error("selected model config does not match the offline weights package")

    import mlflow

    from primer.illustration.lora_backend import LoraBackend

    sha, dirty = git_state(Path(__file__).resolve().parents[3])
    tags = {
        "stage": "illustration",
        "owner": args.owner,
        "data_version": dataset.data_version,
        "git_sha": sha,
        "git_dirty": str(dirty),
        "base_model": config.base_model,
        "gate_group": "illustration",
        "where": os.environ.get("YIP_WHERE", "local"),
        "evaluation_kind": "train",
        "selected": "false",
        "quality_validated": "false",
        "training_kind": "lora",
    }
    with tracked_run(experiment="yip-illustration", run_name="KAN-42 style LoRA train", tags=tags) as run:
        mlflow.log_params(
            {
                **asdict(settings),
                "dataset_fingerprint": dataset.fingerprint,
                "base_config_sha256": version.config_sha256,
                "latent_encoding": "posterior_mean",
                "configured_max_steps": configured_max_steps,
                "smoke": args.smoke,
            }
        )
        out.mkdir(parents=True, exist_ok=False)
        (out / "run.json").write_text(json.dumps({"run_id": run.info.run_id}) + "\n")
        backend = LoraBackend(config, settings, dataset, args.weights_dir, args.device)
        before = {split: backend.validation_loss(split, adapter=False) for split in ("val", "test")}

        def log_step(values: dict[str, float], index: int) -> None:
            mlflow.log_metrics(values, step=index)

        record = bounded_optimization(
            settings,
            backend.step,
            started=started,
            log=log_step,
        )
        changed = backend.adapter_fingerprint() != backend.initial_fingerprint
        if not changed:
            raise RuntimeError("optimizer completed but LoRA weights did not change")
        weights = backend.save(out)
        after = {split: backend.validation_loss(split, adapter=True) for split in ("val", "test")}
        if not all(math.isfinite(value) for value in (*before.values(), *after.values())):
            raise FloatingPointError("non-finite held-out loss; adapter is not valid")
        metadata = {
            "kind": "illustration-lora-adapter",
            "weights_file": weights.name,
            "sha256": _sha256(weights),
            "base_version": vars(version),
            "rank": settings.rank,
            "data_version": dataset.data_version,
            "dataset_fingerprint": dataset.fingerprint,
            "steps": record["steps"],
            "completed": record["completed"],
            "smoke": args.smoke,
            "configured_max_steps": configured_max_steps,
            "weights_changed": changed,
            "quality_validated": False,
            "mlflow_run_id": run.info.run_id,
        }
        record.update(
            settings=asdict(settings),
            device=backend.device,
            dataset=dataset.provenance(),
            baseline_denoising_mse=before,
            candidate_denoising_mse=after,
            adapter_sha256=metadata["sha256"],
            mlflow_run_id=run.info.run_id,
            elapsed_s=round(CLOCK() - started, 3),
            quality_validated=False,
        )
        (out / "train.json").write_text(json.dumps(record, indent=2) + "\n")
        mlflow.log_metrics(
            {
                **{f"baseline_{k}_mse": v for k, v in before.items()},
                **{f"candidate_{k}_mse": v for k, v in after.items()},
                "optimizer_steps": record["steps"],
            }
        )
        # Publish eligibility only after all tracking writes succeed.
        mlflow.log_artifacts(str(out))
        mlflow.log_dict(metadata, "adapter.json")
        (out / "adapter.json").write_text(json.dumps(metadata, indent=2) + "\n")
        print(
            json.dumps(
                {
                    "steps": record["steps"],
                    "completed": record["completed"],
                    "weights_changed": changed,
                    "adapter_sha256": metadata["sha256"],
                    "mlflow_run_id": run.info.run_id,
                    "quality_validated": False,
                }
            )
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
