"""The serving package's manifest: what binds ``model_config_sha256`` to the weights served (KAN-194).

A package is the folder the worker's ``/models`` mount holds::

    recognizer.json          the selected configuration, as train.py wrote it
    weights/                 the snapshot of its checkpoint at its revision
    manifest.json            {"model_config_sha256": "<64 hex>", "checkpoint": str, "revision": str,
                              "files": {"weights/<name>": {"sha256": "<64 hex>", "bytes": int}, ...}}

The deploy slice (KAN-195) writes the manifest when it uploads the package. ``verify`` runs in the
worker's background load, before the model loads, so a package whose weights were swapped, or that
was built for another configuration, never becomes ready while reporting the old hash.
"""

from __future__ import annotations

import json
import re
from pathlib import Path, PurePosixPath
from typing import Any

from primer._serving import sha256_file

__all__ = ["MANIFEST", "REQUIRED_FILES", "ManifestError", "sha256_file", "verify"]

MANIFEST = "manifest.json"
#: What ``model.build`` reads from a snapshot; a manifest that omits one would let it go unchecked.
REQUIRED_FILES = ("weights/config.json", "weights/preprocessor_config.json", "weights/model.safetensors")
_HEX64 = re.compile(r"[0-9a-f]{64}")


class ManifestError(ValueError):
    """The package is not the one the configuration selects. The message names files, never data."""


def _entry(name: object, entry: object) -> tuple[str, str, int]:
    if not isinstance(name, str):
        raise ManifestError("the manifest lists a file name that is not a string")
    parts = PurePosixPath(name).parts
    # Only files under weights/, so a manifest cannot point the check at anything outside the package.
    if len(parts) < 2 or parts[0] != "weights" or ".." in parts:
        raise ManifestError(f"the manifest lists {name!r}, which is not a file under weights/")
    if not isinstance(entry, dict):
        raise ManifestError(f"the manifest entry for {name} is not an object")
    sha, size = entry.get("sha256"), entry.get("bytes")
    if not isinstance(sha, str) or not _HEX64.fullmatch(sha):
        raise ManifestError(f"the manifest entry for {name} has no SHA-256")
    if not isinstance(size, int) or isinstance(size, bool) or size < 0:
        raise ManifestError(f"the manifest entry for {name} has no byte count")
    return name, sha, size


def verify(package_root: Path, config_sha256: str, manifest_name: str = MANIFEST) -> dict[str, Any]:
    """The manifest of `package_root`, after checking it binds `config_sha256` to the weights there.

    Raises ``ManifestError`` if the manifest was written for another configuration, omits a required
    file, lists a file that is missing or whose size or SHA-256 differs, or does not list a file that
    is under ``weights/`` (``model.build`` would read it unchecked). Sizes are checked for every file
    before any is hashed, so a wrong package is refused without reading a gigabyte first.
    """
    try:
        manifest = json.loads((package_root / manifest_name).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        raise ManifestError(f"{manifest_name} is missing or is not JSON") from None
    if not isinstance(manifest, dict):
        raise ManifestError(f"{manifest_name} is not a JSON object")
    if manifest.get("model_config_sha256") != config_sha256:
        raise ManifestError(f"{manifest_name} was written for a different recognizer.json")
    files = manifest.get("files")
    if not isinstance(files, dict):
        raise ManifestError(f"{manifest_name} has no files")
    entries = [_entry(name, entry) for name, entry in files.items()]
    missing = sorted(set(REQUIRED_FILES) - set(files))
    if missing:
        raise ManifestError(f"{manifest_name} does not list {', '.join(missing)}")

    weights = package_root / "weights"
    present = {p.relative_to(package_root).as_posix() for p in weights.rglob("*") if p.is_file()}
    unlisted = sorted(present - set(files))
    if unlisted:
        shown = ", ".join(unlisted[:5]) + (" and more" if len(unlisted) > 5 else "")
        raise ManifestError(f"weights/ holds files {manifest_name} does not list: {shown}")

    for name, _, size in entries:
        path = package_root / name
        if not path.is_file():
            raise ManifestError(f"{name} is missing from the package")
        if path.stat().st_size != size:
            raise ManifestError(f"{name} is not the size the manifest lists")
    for name, sha, _ in entries:
        if sha256_file(package_root / name) != sha:
            raise ManifestError(f"{name} does not match its SHA-256 in the manifest")
    return manifest
