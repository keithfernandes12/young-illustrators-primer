"""Paired public-page LoRA reconstruction diagnostics, never a golden book release score."""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import math
import os
import statistics
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageFilter

from primer._git import git_state
from primer.drawing.tracking import tracked_run
from primer.evaluation import contract
from primer.illustration.adapter import load_adapter, open_adapter
from primer.illustration.artifact import _sha256, open_model
from primer.illustration.lora_data import LoraDataset, read_lora_dataset
from primer.illustration.model import DiffusersPipeline, GenerationRequest
from primer.illustration.train import output_directory

#: The gated keys this stage owns, from the shared contract.
OWNED_METRICS = tuple(k for k, owner in contract.METRIC_OWNERS.items() if owner == "illustration")
SCORER = Path(__file__).parent / "consistency/results/2026-12-06/scorer.json"


def evaluate_pairs(
    dataset: LoraDataset,
    render: Callable[[bytes, str, int, bool], bytes],
    similarity: Callable[[bytes, bytes], float],
    *,
    split: str,
    seed: int,
) -> dict[str, Any]:
    if split not in ("val", "test"):
        raise ValueError("evaluation requires held-out books")
    samples = []
    for index, row in enumerate(dataset.rows(split)):
        reference = row.pinned_image()
        scores = {}
        for candidate in (False, True):
            # Identical reference edges, caption and seed; only adapter activation differs.
            page = render(reference, row.caption, seed + index, candidate)
            score = similarity(reference, page)
            if not math.isfinite(score) or not 0 <= score <= 1:
                raise ValueError("invalid measured similarity")
            scores["candidate" if candidate else "baseline"] = score
        samples.append({**row.provenance(), "seed": seed + index, **scores})
    if not samples:
        raise ValueError("no held-out examples to evaluate")

    def mean(rows, key):
        return statistics.mean(row[key] for row in rows)

    slices = []
    for source in sorted({row["source"] for row in samples}):
        rows = [row for row in samples if row["source"] == source]
        slices.append(
            {
                "key": "source",
                "value": source,
                "n": len(rows),
                "candidate": mean(rows, "candidate"),
                "baseline": mean(rows, "baseline"),
            }
        )
    return {
        "evaluation_kind": "public_page_reconstruction",
        "gate_eligible": False,
        "quality_validated": False,
        "selected": False,
        "data_version": dataset.data_version,
        "dataset_fingerprint": dataset.fingerprint,
        "split": split,
        "overall": {"reference_similarity": mean(samples, "candidate")},
        "baseline": {"reference_similarity": mean(samples, "baseline")},
        "slices": slices,
        "samples": samples,
    }


def edge_control(data: bytes, size: int) -> Image.Image:
    with Image.open(io.BytesIO(data)) as opened:
        edge = opened.convert("L").resize((size, size)).filter(ImageFilter.FIND_EDGES)
    pixels = np.asarray(edge).copy()
    pixels[[0, -1], :] = 0
    pixels[:, [0, -1]] = 0
    if not (pixels > 32).any():
        raise ValueError("evaluation image has no control edges")
    return Image.fromarray((pixels > 32).astype(np.uint8) * 255).convert("RGB")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True, help="offline frozen base package")
    parser.add_argument("--adapter", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--data-version", required=True)
    parser.add_argument("--split", choices=("val", "test"), default="test")
    parser.add_argument("--out", type=Path, required=True, help="new output directory")
    parser.add_argument("--owner", required=True)
    parser.add_argument("--device", choices=("cpu", "cuda", "mps"))
    parser.add_argument("--scorer", type=Path, default=SCORER)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--steps", type=int, default=25)
    parser.add_argument("--size", type=int, default=512)
    args = parser.parse_args(argv)
    if not os.environ.get("MLFLOW_TRACKING_URI", "").strip() or not args.owner.strip():
        parser.error("shared MLFLOW_TRACKING_URI and owner are required")
    if not 1 <= args.steps <= 50 or args.size not in (128, 256, 512) or args.seed < 0:
        parser.error("steps must be 1..50, size 128/256/512 and seed nonnegative")
    out = output_directory(args.out)
    dataset = read_lora_dataset(args.manifest, args.data_version)
    config, version = open_model(args.model, check_hashes=True)
    adapter = open_adapter(args.adapter, version)
    if adapter["dataset_fingerprint"] != dataset.fingerprint:
        parser.error("manifest does not match the adapter's frozen dataset split")
    scorer_config = json.loads(args.scorer.read_text())
    revision = scorer_config.get("revision", "")
    if len(revision) != 40 or any(c not in "0123456789abcdef" for c in revision):
        parser.error("evaluation embedder must use a full pinned revision")
    # This benchmark has no approved release threshold, even if the scorer JSON has one.
    scorer_config["threshold"] = None
    import mlflow

    from primer.illustration.consistency.embedders import load_scorer

    sha, dirty = git_state(Path(__file__).resolve().parents[3])
    tags = {
        "stage": "illustration",
        "owner": args.owner,
        "data_version": dataset.data_version,
        "git_sha": sha,
        "git_dirty": str(dirty),
        "base_model": config.base_model,
        "gate_group": "illustration",
        "where": "local",
        "evaluation_kind": "diagnostic",
        "selected": "false",
        "gate_eligible": "false",
    }
    with tracked_run(
        experiment="yip-illustration", run_name="KAN-42 paired LoRA evaluation", tags=tags
    ) as run:
        out.mkdir(parents=True, exist_ok=False)
        pipeline = DiffusersPipeline(config, device=args.device, weights_dir=args.model)
        pipeline.load()
        load_adapter(pipeline._pipe, args.adapter, version)
        scorer = load_scorer(scorer_config, device="cpu", batch_size=2)

        def render(reference: bytes, caption: str, seed: int, candidate: bool) -> bytes:
            pipeline._pipe.enable_lora() if candidate else pipeline._pipe.disable_lora()
            image = pipeline(
                GenerationRequest(
                    prompt=caption,
                    negative_prompt=config.negative_prompt,
                    control_image=edge_control(reference, args.size),
                    seed=seed,
                    steps=args.steps,
                    guidance=config.guidance,
                    controlnet_scale=config.controlnet_scale,
                    size=args.size,
                )
            )
            buffer = io.BytesIO()
            image.save(buffer, format="PNG")
            label = "candidate" if candidate else "baseline"
            name = hashlib.sha256(reference).hexdigest()[:16]
            (out / f"{name}-{seed}-{label}.png").write_bytes(buffer.getvalue())
            return buffer.getvalue()

        result = evaluate_pairs(
            dataset,
            render,
            lambda ref, page: scorer.score([ref], [page]).score,
            split=args.split,
            seed=args.seed,
        )
        result.update(
            base_version=vars(version),
            adapter_sha256=adapter["sha256"],
            scorer=scorer_config,
            steps=args.steps,
            size=args.size,
            source_sha=sha,
            source_dirty=dirty,
            mlflow_run_id=run.info.run_id,
        )
        report = out / "metrics.json"
        report.write_text(json.dumps(result, indent=2) + "\n")
        mlflow.log_params(
            {
                "adapter_sha256": adapter["sha256"],
                "base_config_sha256": version.config_sha256,
                "dataset_fingerprint": dataset.fingerprint,
                "steps": args.steps,
                "size": args.size,
                "seed": args.seed,
                "split": args.split,
                "scorer_revision": revision,
                "scorer_config_sha256": _sha256(args.scorer),
            }
        )
        mlflow.log_metrics(
            {
                "reference_similarity": result["overall"]["reference_similarity"],
                "baseline_reference_similarity": result["baseline"]["reference_similarity"],
            }
        )
        mlflow.log_artifact(str(report))
        print(
            json.dumps(
                {
                    "overall": result["overall"],
                    "baseline": result["baseline"],
                    "gate_eligible": False,
                    "mlflow_run_id": run.info.run_id,
                }
            )
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
