"""Verify exported LoRA weights before loading. No heavy imports."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from primer.illustration.artifact import _sha256
from primer.illustration.model import IllustrationConfig, ModelVersion

WEIGHTS = "pytorch_lora_weights.safetensors"


def open_adapter(folder: Path, base: ModelVersion) -> dict[str, Any]:
    metadata = json.loads((folder / "adapter.json").read_text())
    if metadata.get("kind") != "illustration-lora-adapter":
        raise ValueError("not an illustration LoRA adapter")
    if metadata.get("base_version") != vars(base):
        raise ValueError("adapter was trained against a different base package")
    if metadata.get("weights_file") != WEIGHTS:
        raise ValueError("adapter must name the fixed safetensors file")
    if metadata.get("smoke") is True:
        raise ValueError("smoke-only adapters cannot be evaluated or packaged")
    if metadata.get("completed") is not True or metadata.get("weights_changed") is not True:
        raise ValueError("adapter training did not complete with changed weights")
    if _sha256(folder / WEIGHTS) != metadata.get("sha256"):
        raise ValueError("adapter does not match its content SHA256")
    if type(metadata.get("steps")) is not int or metadata["steps"] <= 0:
        raise ValueError("adapter has no optimizer steps")
    return metadata


def load_adapter(pipe: Any, folder: Path, base: ModelVersion) -> dict[str, Any]:
    metadata = open_adapter(folder, base)
    pipe.load_lora_weights(str(folder), weight_name=WEIGHTS, adapter_name="kan42")
    pipe.set_adapters("kan42", adapter_weights=1.0)
    return metadata


def adapter_for_config(folder: Path, config: IllustrationConfig) -> dict[str, Any]:
    """A candidate config binds the adapter bytes and all frozen checkpoint revisions."""
    raw = json.loads((folder / "adapter.json").read_text())
    base = ModelVersion(**raw["base_version"])
    metadata = open_adapter(folder, base)
    if config.lora_sha256 != metadata["sha256"]:
        raise ValueError("candidate config names different LoRA weights")
    if any(
        getattr(base, key) != getattr(config, key)
        for key in ("base_model", "base_revision", "controlnet", "controlnet_revision")
    ):
        raise ValueError("candidate config names different frozen checkpoints")
    return metadata
