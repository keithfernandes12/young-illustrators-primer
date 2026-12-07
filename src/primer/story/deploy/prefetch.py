"""Download every pinned story model at its pinned revision into `HF_HOME`. Runs once, at image build.

    python src/primer/story/deploy/prefetch.py src/primer/story/configs/story_grid.yaml

Standalone on purpose -- it needs only PyYAML and huggingface_hub, not the `primer` package -- so
`serve.Dockerfile` can run it *before* copying `src/`, and the multi-gigabyte weights layer stays cached
across every code change that does not touch the grid config's pins.
"""

from __future__ import annotations

import sys
from pathlib import Path

import yaml
from huggingface_hub import snapshot_download

#: Weights, config and tokenizer files only: not the README, the licence copy or other formats.
PATTERNS = ["*.json", "*.safetensors", "*.txt"]


def main(config: str) -> int:
    raw = yaml.safe_load(Path(config).read_text(encoding="utf-8"))
    for model in raw["models"]:
        print(f"fetching {model['repo']}@{model['revision']}", flush=True)
        snapshot_download(model["repo"], revision=model["revision"], allow_patterns=PATTERNS)
    return 0


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    sys.exit(main(sys.argv[1]))
