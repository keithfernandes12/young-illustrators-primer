"""Package the served recogniser for a read-only Cloud Run mount, and pull it from the registry.

The worker serves offline from ``/models``: ``recognizer.json`` (the frozen configuration that
`register.py` put in the MLflow registry) and ``weights/`` (the Hugging Face snapshot of its checkpoint
at its pinned revision). A package is a folder named by the first 16 hex digits of that config's
SHA-256, uploaded once to ``gs://yip-models/models/speech/<id>/`` and mounted with GCS FUSE. Weights
are not baked into the image (deploy-cloud-run skill, "Never"), so a new model is a new mount, not a
new build.

Three commands, each run by `infra/speech/deploy_asr.sh`:

- ``resolve --alias candidate`` reads the registry: the version the alias points at, its
  ``recognizer.json`` and the ``model_config_sha256`` tag `register.py` wrote, and checks they agree.
  This is the guideline's "pull the latest model from the model registry".
- ``package --recognizer PATH`` downloads exactly the files the recogniser loads and writes
  ``manifest.json`` with each file's SHA-256 and size.
- ``verify PATH`` re-hashes a package against its manifest, so a partial or altered upload is caught
  before it is mounted.

Every command prints one ``KEY: value`` line per result for the shell script to read.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
import sys
import tempfile
from collections.abc import Callable
from pathlib import Path
from typing import Any

from primer.speech import manifest
from primer.speech.manifest import sha256_file
from primer.speech.model import RecognizerConfig
from primer.speech.register import MODEL_NAME

CONFIG = "recognizer.json"
MANIFEST = "manifest.json"
WEIGHTS = "weights"
ID_DIGITS = 16

#: What a Whisper or wav2vec2 recogniser loads from its snapshot. A pattern that matches no file in
#: the snapshot is fine (wav2vec2 has no merges.txt); a missing REQUIRED file is not.
FILES = (
    "config.json",
    "generation_config.json",
    "preprocessor_config.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "added_tokens.json",
    "vocab.json",
    "merges.txt",
    "normalizer.json",
    "model.safetensors",
)
REQUIRED = tuple(name.removeprefix(f"{WEIGHTS}/") for name in manifest.REQUIRED_FILES)

#: ``download(checkpoint, revision, patterns) -> folder``; the Hub in production, a fake in tests.
Downloader = Callable[[str, str, tuple[str, ...]], Path]


def package_id(config_bytes: bytes) -> str:
    """The package's folder name: the start of its config's SHA-256, so the mount names its model."""
    return hashlib.sha256(config_bytes).hexdigest()[:ID_DIGITS]


def hub_downloader(checkpoint: str, revision: str, patterns: tuple[str, ...]) -> Path:
    from huggingface_hub import snapshot_download

    return Path(snapshot_download(checkpoint, revision=revision, allow_patterns=list(patterns)))


def package(config_bytes: bytes, out_root: Path, download: Downloader = hub_downloader) -> Path:
    """Write ``<out_root>/<id>/`` holding the config, the weights and their manifest; return the folder.

    Refused unless ``revision`` is a full commit SHA: "main" moves, and a package must name exactly
    one set of weights forever. The config is copied byte for byte as the registry holds it, so the
    hash the worker reports from ``/ready`` is the one `register.py` tagged.
    """
    config = RecognizerConfig.from_dict(json.loads(config_bytes))
    if not re.fullmatch(r"[0-9a-f]{40}", config.revision):
        raise ValueError(f"revision {config.revision!r} is not a commit sha: pin it before packaging")
    folder = out_root / package_id(config_bytes)
    if folder.exists():
        raise FileExistsError(f"{folder} exists; verify it or remove it, never overwrite a package")
    snapshot = download(config.checkpoint, config.revision, FILES)
    missing = [name for name in REQUIRED if not (snapshot / name).is_file()]
    if missing:
        raise FileNotFoundError(f"{config.checkpoint}@{config.revision} lacks {missing}")
    # Built and verified in a sibling folder, then renamed into place, so an interrupted copy never
    # leaves a half-written package under the final name for the next run to trip over.
    out_root.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=f".{folder.name}.", suffix=".partial", dir=out_root))
    try:
        _write_package(staging, snapshot, config, config_bytes)
        verify(staging)
        staging.rename(folder)
    except BaseException:
        shutil.rmtree(staging, ignore_errors=True)
        raise
    return folder


def _write_package(folder: Path, snapshot: Path, config: RecognizerConfig, config_bytes: bytes) -> None:
    weights = folder / WEIGHTS
    weights.mkdir()
    files: dict[str, dict[str, Any]] = {}
    for name in FILES:
        source = snapshot / name
        if source.is_file():
            target = weights / name
            shutil.copyfile(source, target)  # resolves the Hub cache's symlinks to real files
            files[f"{WEIGHTS}/{name}"] = {"sha256": sha256_file(target), "bytes": target.stat().st_size}
    (folder / CONFIG).write_bytes(config_bytes)
    record = {
        "model_config_sha256": hashlib.sha256(config_bytes).hexdigest(),
        "checkpoint": config.checkpoint,
        "revision": config.revision,
        "files": files,
    }
    (folder / MANIFEST).write_text(json.dumps(record, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def verify(folder: Path) -> dict[str, Any]:
    """The manifest, after checking it against the config and every file. Raises on any difference.

    The same check the worker runs at startup (`manifest.verify`), so a package that passes here is one
    the worker will serve.
    """
    return manifest.verify(folder, sha256_file(folder / CONFIG))


def same_manifest(local: Path, remote: Path) -> bool:
    """Whether an uploaded package's manifest is byte for byte the one built here.

    An upload is skipped when the bucket already holds a manifest under this package id; without this
    check a different upload under the same id would be mounted unseen (review of #114, F3).
    """
    return local.read_bytes() == remote.read_bytes()


def resolve(client: Any, name: str, alias: str, out: Path) -> tuple[Path, str, str]:
    """``(recognizer.json, its sha256, version)`` for the registry ``alias``; raises if the tag disagrees."""
    version = client.get_model_version_by_alias(name, alias)
    expected = (version.tags or {}).get("model_config_sha256")
    if not expected:
        raise ValueError(
            f"{name} version {version.version} has no model_config_sha256 tag (register.py writes it)"
        )
    out.mkdir(parents=True, exist_ok=True)
    path = Path(client.download_artifacts(version.run_id, CONFIG, str(out)))
    actual = sha256_file(path)
    if actual != expected:
        raise ValueError(
            f"{CONFIG} for version {version.version} hashes to {actual}, its tag says {expected}"
        )
    return path, actual, str(version.version)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    commands = parser.add_subparsers(dest="command", required=True)
    pull = commands.add_parser("resolve", help="pull the recogniser an MLflow alias points at")
    pull.add_argument("--alias", default="candidate", choices=["candidate", "production", "rollback"])
    pull.add_argument("--name", default=MODEL_NAME)
    pull.add_argument("--out", type=Path, required=True)
    pack = commands.add_parser("package", help="download the pinned weights and write the package")
    pack.add_argument("--recognizer", type=Path, required=True)
    pack.add_argument("--out", type=Path, required=True)
    check = commands.add_parser("verify", help="re-hash a package against its manifest")
    check.add_argument("folder", type=Path)
    compare = commands.add_parser("compare", help="exit 1 unless two manifests are identical")
    compare.add_argument("local", type=Path)
    compare.add_argument("remote", type=Path)
    args = parser.parse_args(argv)

    if args.command == "resolve":
        from mlflow.tracking import MlflowClient

        path, sha, version = resolve(MlflowClient(), args.name, args.alias, args.out)
        print(f"RECOGNIZER: {path}\nMODEL_CONFIG_SHA256: {sha}\nMODEL_VERSION: {version}")
    elif args.command == "package":
        folder = package(args.recognizer.read_bytes(), args.out)
        checked = verify(folder)
        print(
            f"PACKAGE: {folder}\nPACKAGE_ID: {folder.name}\nMODEL_CONFIG_SHA256: {checked['model_config_sha256']}"
        )
    elif args.command == "compare":
        same = same_manifest(args.local, args.remote)
        print(f"SAME_MANIFEST: {str(same).lower()}")
        return 0 if same else 1
    else:
        checked = verify(args.folder)
        print(f"VERIFIED: {args.folder}\nMODEL_CONFIG_SHA256: {checked['model_config_sha256']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
