"""Package pinned fp16 snapshots for an immutable read-only serving mount.

Run locally, then have a person upload the package to its config-hash prefix in yip-models.
"""

from __future__ import annotations

import argparse
import fnmatch
import hashlib
import json
import shutil
import tempfile
from collections.abc import Callable
from pathlib import Path

from primer.illustration.model import CONFIG_PATH, IllustrationConfig, ModelVersion

CONFIG = "config.yaml"
MANIFEST = "manifest.json"
VALIDATION = "validation.json"
ID_DIGITS = 16

#: The files the fp16 pipeline actually loads. The safety checker is excluded on purpose (model.py:
#: it is turned off, and KAN-94 checks images in serving), as are the full-precision weights.
BASE_FILES = [
    "model_index.json",
    "scheduler/*",
    "tokenizer/*",
    "feature_extractor/*",
    "text_encoder/config.json",
    "text_encoder/model.fp16.safetensors",
    "unet/config.json",
    "unet/diffusion_pytorch_model.fp16.safetensors",
    "vae/config.json",
    "vae/diffusion_pytorch_model.fp16.safetensors",
]
CONTROLNET_FILES = ["config.json", "diffusion_pytorch_model.fp16.safetensors"]

#: The files every package must hold: ``package`` will not build one without them, and ``open_model``
#: refuses a manifest that omits them.
REQUIRED_FILES = (
    "base/model_index.json",
    "base/scheduler/scheduler_config.json",
    "base/tokenizer/vocab.json",
    "base/tokenizer/merges.txt",
    # Without these the tokenizer still loads, from vocab.json and merges.txt, but with transformers'
    # default model_max_length instead of CLIP's 77, so prompts are no longer truncated to fit and
    # pages fail while /readyz says ready. The feature extractor is read by the pipeline's loader.
    "base/tokenizer/tokenizer_config.json",
    "base/tokenizer/special_tokens_map.json",
    "base/feature_extractor/preprocessor_config.json",
    "base/text_encoder/config.json",
    "base/text_encoder/model.fp16.safetensors",
    "base/unet/config.json",
    "base/unet/diffusion_pytorch_model.fp16.safetensors",
    "base/vae/config.json",
    "base/vae/diffusion_pytorch_model.fp16.safetensors",
    "controlnet/config.json",
    "controlnet/diffusion_pytorch_model.fp16.safetensors",
)

#: ``(repo_id, revision, allow_patterns, local_dir) -> None``; huggingface_hub.snapshot_download in use.
Downloader = Callable[[str, str, list[str], Path], None]


def model_id(version: ModelVersion) -> str:
    return version.config_sha256[:ID_DIGITS]


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def copy_snapshot(snapshot: Path, patterns: list[str], target: Path) -> None:
    """Copy the same explicitly selected files from a pinned hub or verified package snapshot."""
    target.mkdir(parents=True)
    for path in snapshot.rglob("*"):
        rel = path.relative_to(snapshot).as_posix()
        if path.is_file() and any(fnmatch.fnmatch(rel, pattern) for pattern in patterns):
            destination = target / rel
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(path, destination)


def hub_downloader(offline: bool) -> Downloader:
    def download(repo_id: str, revision: str, patterns: list[str], local_dir: Path) -> None:
        from huggingface_hub import snapshot_download

        snapshot = Path(
            snapshot_download(
                repo_id,
                revision=revision,
                allow_patterns=patterns,
                local_files_only=offline,
            )
        )
        copy_snapshot(snapshot, patterns, local_dir)

    return download


def package(
    out_root: Path, download: Downloader, config_path: Path = CONFIG_PATH, *, adapter_dir: Path | None = None
) -> Path:
    """Build ``out_root/<id>/`` from the config and its pinned snapshots. Returns the folder."""
    version = ModelVersion.from_yaml(config_path)
    config = IllustrationConfig.from_yaml(config_path)
    folder = out_root / model_id(version)
    if folder.exists():
        raise FileExistsError(f"{folder} exists; a model folder is written once")
    out_root.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=f".{model_id(version)}-", dir=out_root))
    try:
        _fill(staging, version, config, config_path, download, adapter_dir)
    except BaseException:
        # The staging folder is this call's own; a failed package leaves nothing behind.
        shutil.rmtree(staging, ignore_errors=True)
        raise
    staging.rename(folder)
    return folder


def _fill(
    staging: Path,
    version: ModelVersion,
    config: IllustrationConfig,
    config_path: Path,
    download: Downloader,
    adapter_dir: Path | None = None,
) -> None:
    if (config.lora_sha256 is None) != (adapter_dir is None):
        raise ValueError("candidate configuration and adapter directory must be supplied together")
    shutil.copyfile(config_path, staging / CONFIG)
    download(config.base_model, config.base_revision, BASE_FILES, staging / "base")
    download(config.controlnet, config.controlnet_revision, CONTROLNET_FILES, staging / "controlnet")
    if adapter_dir is not None:
        from primer.illustration.adapter import WEIGHTS, adapter_for_config

        adapter_for_config(adapter_dir, config)
        (staging / "adapter").mkdir()
        for name in ("adapter.json", WEIGHTS):
            shutil.copyfile(adapter_dir / name, staging / "adapter" / name)
    # snapshot_download leaves its own bookkeeping under .cache; it is not part of the model.
    for subfolder in ("base", "controlnet"):
        shutil.rmtree(staging / subfolder / ".cache", ignore_errors=True)

    files = {
        # as_posix: the manifest names files the same way on every OS, and REQUIRED_FILES uses `/`.
        path.relative_to(staging).as_posix(): {"bytes": path.stat().st_size, "sha256": _sha256(path)}
        for path in sorted(staging.rglob("*"))
        if path.is_file()
    }
    for required in REQUIRED_FILES:
        if required not in files:
            raise FileNotFoundError(f"the snapshot has no {required}; check the revision and the patterns")
    manifest = {
        # Older workers refuse this new kind instead of silently ignoring LoRA config fields.
        "kind": "illustration-lora-model" if config.lora_sha256 else "illustration-model",
        "id": model_id(version),
        "version": vars(version),
        "files": files,
    }
    (staging / MANIFEST).write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def open_model(folder: Path, *, check_hashes: bool = False) -> tuple[IllustrationConfig, ModelVersion]:
    """The config and version a model folder holds, after checking the folder is the one it claims.

    Sizes are always checked; hashes only on request, because reading 2.8 GB is the slowest part of a
    cold start. ``main`` checks hashes after packaging, and the worker checks them in its background
    load step (``worker.hash_checked``), after a size-only check has refused a wrong package at startup.
    """
    manifest = json.loads((folder / MANIFEST).read_text(encoding="utf-8"))
    version = ModelVersion.from_yaml(folder / CONFIG)
    config = IllustrationConfig.from_yaml(folder / CONFIG)
    expected_kind = "illustration-lora-model" if config.lora_sha256 else "illustration-model"
    if manifest.get("kind") != expected_kind:
        raise ValueError(f"{folder / MANIFEST} is not an illustration model manifest")
    if manifest["version"] != vars(version):
        raise ValueError(f"{folder / CONFIG} does not match its manifest")
    # Not the folder's name: Cloud Run mounts it under whatever path the service names.
    if manifest.get("id") != model_id(version):
        raise ValueError(
            f"{folder / MANIFEST} names {manifest.get('id')}, but its config is {model_id(version)}"
        )
    entries = manifest.get("files", {})
    if not set(REQUIRED_FILES) <= entries.keys():
        raise ValueError("manifest omits required inference files")
    if config.lora_sha256:
        from primer.illustration.adapter import WEIGHTS, adapter_for_config

        if not {"adapter/adapter.json", "adapter/" + WEIGHTS} <= entries.keys():
            raise ValueError("manifest omits required adapter files")
        adapter_for_config(folder / "adapter", config)
    for rel, expected in entries.items():
        path = folder / rel
        if not path.resolve().is_relative_to(folder.resolve()):
            raise ValueError("manifest file escapes its model directory")
        if not path.is_file() or path.stat().st_size != expected["bytes"]:
            raise ValueError(f"{rel} is missing or the wrong size in {folder}")
        if check_hashes and _sha256(path) != expected["sha256"]:
            raise ValueError(f"{rel} in {folder} does not match its SHA-256")
    return config, version


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=CONFIG_PATH)
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--adapter", type=Path)
    args = parser.parse_args(argv)
    folder = package(args.out, hub_downloader(args.offline), args.config, adapter_dir=args.adapter)
    open_model(folder, check_hashes=True)
    print(folder)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
