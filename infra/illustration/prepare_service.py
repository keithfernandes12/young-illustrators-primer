#!/usr/bin/env python3
"""Render the private staging service after selecting an immutable image and model package."""

from __future__ import annotations

import argparse
import re
from pathlib import Path
from urllib.parse import urlparse

import yaml


def render(
    image: str,
    config_sha256: str,
    service_account: str,
    model_bucket: str,
    model_prefix: str,
    output_uri: str,
    *,
    cpu_demo: bool = False,
    gpu_type: str = "nvidia-l4",
) -> str:
    if gpu_type not in ("nvidia-l4", "nvidia-rtx-pro-6000"):
        raise ValueError("GPU type must be nvidia-l4 or nvidia-rtx-pro-6000")
    if cpu_demo and gpu_type != "nvidia-l4":
        raise ValueError("CPU demo cannot select an alternative GPU")
    if not re.fullmatch(r"[a-z0-9.-]+-docker.pkg.dev/[a-z0-9_./-]+@sha256:[a-f0-9]{64}", image):
        raise ValueError("select an Artifact Registry image by immutable SHA256 digest")
    if not re.fullmatch(r"[a-f0-9]{64}", config_sha256):
        raise ValueError("select the full model config SHA256")
    if not re.fullmatch(r"[a-z0-9-]+@[a-z0-9-]+\.iam\.gserviceaccount\.com", service_account):
        raise ValueError("select a runtime service account")
    if not re.fullmatch(r"[a-z0-9][a-z0-9._-]+", model_bucket):
        raise ValueError("model bucket must be a bucket name")
    if not re.fullmatch(r"models/illustration/[a-f0-9]{16,64}", model_prefix):
        raise ValueError("model prefix must identify an immutable illustration package")
    output = urlparse(output_uri)
    if output.scheme != "gs" or not output.netloc or not output.path.strip("/"):
        raise ValueError("output must be a gs:// bucket prefix")
    text = Path(__file__).with_name("service.yaml").read_text()
    for key, value in {
        "IMAGE_BY_DIGEST": image,
        "CONFIG_SHA256": config_sha256,
        "RUNTIME_SERVICE_ACCOUNT": service_account,
        "MODEL_BUCKET": model_bucket,
        "MODEL_PREFIX": model_prefix,
        "OUTPUT_GS_PREFIX": output_uri,
    }.items():
        text = text.replace(key, value)
    service = yaml.safe_load(text)
    if gpu_type == "nvidia-rtx-pro-6000":
        spec = service["spec"]["template"]["spec"]
        spec["nodeSelector"]["run.googleapis.com/accelerator"] = gpu_type
        spec["containers"][0]["resources"]["limits"].update(cpu="20", memory="80Gi")
    if cpu_demo:
        service["metadata"].setdefault("labels", {})["yip-mode"] = "cpu-demo"
        revision = service["spec"]["template"]
        revision["metadata"]["annotations"].pop("run.googleapis.com/gpu-zonal-redundancy-disabled", None)
        revision["spec"].pop("nodeSelector", None)
        revision["spec"]["timeoutSeconds"] = 900
        container = revision["spec"]["containers"][0]
        container["resources"]["limits"].pop("nvidia.com/gpu", None)
        container["args"].append("--allow-cpu")
        container["env"] += [
            {"name": "OMP_NUM_THREADS", "value": "4"},
            {"name": "MKL_NUM_THREADS", "value": "4"},
        ]
    return yaml.safe_dump(service, sort_keys=False)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("image", "config-sha256", "service-account", "model-bucket", "model-prefix", "output-uri"):
        parser.add_argument("--" + flag, required=True)
    parser.add_argument(
        "--cpu-demo", action="store_true", help="explicit slow synthetic demo, preserves GPU default"
    )
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--gpu-type", choices=("nvidia-l4", "nvidia-rtx-pro-6000"), default="nvidia-l4")
    args = parser.parse_args()
    text = render(
        args.image,
        args.config_sha256,
        args.service_account,
        args.model_bucket,
        args.model_prefix,
        args.output_uri,
        cpu_demo=args.cpu_demo,
        gpu_type=args.gpu_type,
    )
    with args.out.open("x") as handle:
        handle.write(text)


if __name__ == "__main__":
    main()
