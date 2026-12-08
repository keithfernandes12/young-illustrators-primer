"""Generate one page locally with the real weights, to prove the pipeline runs end to end.

    pip install -e ".[illustration]"
    HF_HUB_OFFLINE=1 python -m primer.illustration.smoke \\
        --drawing-ref file:///absolute/path/to/sketch.png --subject house \\
        --page-text "a cozy little house on a fluffy cloud" --out .local-data/illustration-smoke

Synthetic sketches only. Generated images are not safety-checked until KAN-94 adds that check in
serving, so this must not be pointed at a real child's drawing. The drawing is read through
``drawing_ref`` rather than passed as bytes, so the run exercises the reference contract too.
Prints one JSON object: the image reference, the device, and load and generation seconds.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from dataclasses import asdict
from pathlib import Path

from primer._git import git_state
from primer.illustration.artifact import CONFIG, _sha256, open_model
from primer.illustration.model import (
    CONFIG_PATH,
    DiffusersPipeline,
    IllustrationConfig,
    IllustratorModel,
    ModelVersion,
)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--drawing-ref", required=True, help="file:// or gs:// URI of a synthetic sketch")
    parser.add_argument("--page-text", default="a cozy little house on a fluffy cloud, a smiling sun")
    parser.add_argument("--subject", default=None)
    parser.add_argument("--style", default="soft watercolor")
    parser.add_argument("--out", default=".local-data/illustration-smoke")
    parser.add_argument("--config", type=Path, default=CONFIG_PATH)
    parser.add_argument("--weights-dir", type=Path)
    parser.add_argument("--mlflow", action="store_true")
    parser.add_argument("--owner")
    args = parser.parse_args(argv)
    if args.mlflow and (not args.owner or not os.environ.get("MLFLOW_TRACKING_URI", "").strip()):
        parser.error("MLflow smoke logging requires owner and shared tracking URI")

    config = IllustrationConfig.from_yaml(args.config)
    version = ModelVersion.from_yaml(args.config)
    if args.weights_dir:
        _, packaged = open_model(args.weights_dir, check_hashes=True)
        if packaged != version:
            parser.error("selected config differs from the verified package")
    pipeline = DiffusersPipeline(config, weights_dir=args.weights_dir)
    model = IllustratorModel(args.out, config, pipeline=pipeline)

    started = time.perf_counter()
    pipeline.load()
    loaded = time.perf_counter()
    page = model.illustrate(0, args.page_text, args.style, args.subject, drawing_ref=args.drawing_ref)
    finished = time.perf_counter()

    tracking_run_id = None
    if args.mlflow:
        import mlflow
        import yaml

        from primer.drawing.tracking import tracked_run

        sha, dirty = git_state(Path(__file__).resolve().parents[3])
        data_version = yaml.safe_load(args.config.read_text()).get("data_version", "unpinned")
        tags = {
            "stage": "illustration",
            "owner": args.owner,
            "data_version": data_version,
            "git_sha": sha,
            "git_dirty": str(dirty),
            "base_model": config.base_model,
            "gate_group": "illustration",
            "where": os.environ.get("YIP_WHERE", "local"),
            "selected": "false",
            "evaluation_kind": "inference_smoke",
            "quality_validated": "false",
        }
        with tracked_run(
            experiment="yip-illustration", run_name="KAN-42 packaged inference smoke", tags=tags
        ) as run:
            tracking_run_id = run.info.run_id
            mlflow.log_params(
                {
                    "model_config_sha256": version.config_sha256,
                    "lora_sha256": config.lora_sha256 or "none",
                    "device": pipeline.device,
                }
            )
            mlflow.log_metrics({"load_s": loaded - started, "generate_s": finished - loaded})
            # Only model metadata/hashes, never the input reference, page text or raw images.
            mlflow.log_artifact(str(args.config), artifact_path="model")
            if args.weights_dir:
                mlflow.set_tag("package_config_sha256", _sha256(args.weights_dir / CONFIG))

    print(
        json.dumps(
            {
                "illustration": asdict(page),
                "device": pipeline.device,
                "load_seconds": round(loaded - started, 1),
                "generate_seconds": round(finished - loaded, 1),
                "steps": config.steps,
                "seed": config.seed,
                "model_version": vars(version),
                "lora_sha256": config.lora_sha256,
                "mlflow_run_id": tracking_run_id,
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
