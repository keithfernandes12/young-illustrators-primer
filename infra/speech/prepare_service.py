#!/usr/bin/env python3
"""Render the yip-asr Cloud Run service for one immutable image and one model package.

With ``--canary-of REVISION`` the rendered service keeps all traffic on that serving revision and
gives the new one a ``canary`` tag at 0%, so applying it cannot move a child's traffic. A person
promotes afterwards with the shared ``promote.sh``. Without it (``--first``), the file creates the
service's first revision, which only a person may do.
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path

import yaml

SERVICE = "yip-asr"


def render(
    image: str,
    config_sha256: str,
    service_account: str,
    model_bucket: str,
    model_prefix: str,
    *,
    canary_of: str | None = None,
) -> str:
    if not re.fullmatch(r"[a-z0-9.-]+-docker.pkg.dev/[a-z0-9_./-]+@sha256:[a-f0-9]{64}", image):
        raise ValueError("select an Artifact Registry image by immutable SHA256 digest")
    if not re.fullmatch(r"[a-f0-9]{64}", config_sha256):
        raise ValueError("select the full model config SHA256")
    if not re.fullmatch(r"[a-z0-9-]+@[a-z0-9-]+\.iam\.gserviceaccount\.com", service_account):
        raise ValueError("select a runtime service account")
    if not re.fullmatch(r"[a-z0-9][a-z0-9._-]+", model_bucket):
        raise ValueError("model bucket must be a bucket name")
    match = re.fullmatch(r"models/speech/([a-f0-9]{16})", model_prefix)
    if not match:
        raise ValueError("model prefix must be models/speech/<16-hex package id>")
    if not config_sha256.startswith(match.group(1)):
        raise ValueError("the package id must be the start of the config SHA256: they name the same model")
    if canary_of is not None and not re.fullmatch(rf"{SERVICE}-[a-z0-9-]+", canary_of):
        raise ValueError(f"--canary-of must be a {SERVICE} revision name")
    text = Path(__file__).with_name("service.yaml").read_text(encoding="utf-8")
    for key, value in {
        "IMAGE_BY_DIGEST": image,
        "CONFIG_SHA256": config_sha256,
        "RUNTIME_SERVICE_ACCOUNT": service_account,
        "MODEL_BUCKET": model_bucket,
        "MODEL_PREFIX": model_prefix,
        "PACKAGE_ID": match.group(1),
    }.items():
        text = text.replace(key, value)
    service = yaml.safe_load(text)
    if canary_of is not None:
        service["spec"]["traffic"] = [
            {"revisionName": canary_of, "percent": 100},
            {"latestRevision": True, "percent": 0, "tag": "canary"},
        ]
    return yaml.safe_dump(service, sort_keys=False)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("image", "config-sha256", "service-account", "model-bucket", "model-prefix"):
        parser.add_argument("--" + flag, required=True)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--canary-of", help="the revision serving traffic now; the new one takes 0%")
    mode.add_argument("--first", action="store_true", help="the service's first revision (a person only)")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    text = render(
        args.image,
        args.config_sha256,
        args.service_account,
        args.model_bucket,
        args.model_prefix,
        canary_of=args.canary_of,
    )
    with args.out.open("x", encoding="utf-8") as handle:
        handle.write(text)


if __name__ == "__main__":
    main()
