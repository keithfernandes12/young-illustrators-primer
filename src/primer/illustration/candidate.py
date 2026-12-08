"""Build a new immutable local LoRA inference package from an existing frozen base package.

No registry alias, bucket upload, training launch or deployment. A candidate is not a release.
"""

from __future__ import annotations

import argparse
import tempfile
from pathlib import Path

import yaml

from primer.illustration.adapter import open_adapter
from primer.illustration.artifact import CONFIG, copy_snapshot, open_model, package


def package_candidate(base: Path, adapter: Path, out: Path) -> Path:
    config, version = open_model(base, check_hashes=True)
    if config.lora_sha256:
        raise ValueError("use the frozen baseline, not an already adapted candidate")
    metadata = open_adapter(adapter, version)
    raw = yaml.safe_load((base / CONFIG).read_text())
    raw.update(
        name=f"illustration-lora-{metadata['sha256'][:16]}",
        data_version=metadata["data_version"],
        lora_sha256=metadata["sha256"],
    )
    sources = {config.base_model: base / "base", config.controlnet: base / "controlnet"}

    def copy_pinned(repo: str, revision: str, patterns: list[str], target: Path) -> None:
        expected = {config.base_model: config.base_revision, config.controlnet: config.controlnet_revision}
        if revision != expected[repo]:
            raise ValueError("candidate copy requested an unverified checkpoint revision")
        copy_snapshot(sources[repo], patterns, target)

    # Only this call's own temporary configuration is removed by TemporaryDirectory.
    with tempfile.TemporaryDirectory(prefix="illustration-lora-config-") as temporary:
        selected = Path(temporary) / CONFIG
        selected.write_text(yaml.safe_dump(raw, sort_keys=False))
        folder = package(out, copy_pinned, selected, adapter_dir=adapter)
    open_model(folder, check_hashes=True)
    return folder


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--adapter", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    print(package_candidate(args.base, args.adapter, args.out))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
