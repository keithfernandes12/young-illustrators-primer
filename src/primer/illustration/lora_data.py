"""Licensed, content-pinned book splits for local illustration fine-tuning. No model imports."""

from __future__ import annotations

import hashlib
import json
import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import yaml

from primer.illustration.sketch import load_drawing


@dataclass(frozen=True)
class LoraTrainConfig:
    max_steps: int
    wall_clock_minutes: float
    rank: int = 4
    learning_rate: float = 0.0001
    weight_decay: float = 0.0
    resolution: int = 128
    seed: int = 42
    max_grad_norm: float = 1.0
    gradient_checkpointing: bool = True

    def __post_init__(self) -> None:
        for key, ceiling in (("max_steps", 2000), ("rank", 32), ("resolution", 512)):
            value = getattr(self, key)
            if isinstance(value, bool) or not isinstance(value, int) or not 1 <= value <= ceiling:
                raise ValueError(f"{key} must be a positive integer at most {ceiling}")
        if self.resolution < 64 or self.resolution % 64:
            raise ValueError("resolution must be 64 to 512, in multiples of 64")
        if isinstance(self.seed, bool) or not isinstance(self.seed, int) or self.seed < 0:
            raise ValueError("seed must be a nonnegative integer")
        for key in ("learning_rate", "max_grad_norm", "wall_clock_minutes"):
            value = getattr(self, key)
            if (
                isinstance(value, bool)
                or not isinstance(value, int | float)
                or not math.isfinite(value)
                or value <= 0
            ):
                raise ValueError(f"{key} must be finite and positive")
        if self.wall_clock_minutes > 30 or self.learning_rate > 0.01:
            raise ValueError("wall clock is capped at 30 minutes and learning rate at 0.01")
        if not math.isfinite(self.weight_decay) or self.weight_decay < 0:
            raise ValueError("weight decay must be finite and nonnegative")
        if not isinstance(self.gradient_checkpointing, bool):
            raise TypeError("gradient_checkpointing must be boolean")

    @classmethod
    def from_yaml(cls, path: Path) -> LoraTrainConfig:
        raw = yaml.safe_load(path.read_text()) or {}
        if not isinstance(raw, dict) or not {"max_steps", "wall_clock_minutes"} <= raw.keys():
            raise ValueError("training requires both max_steps and wall_clock_minutes before reading data")
        return cls(**raw)


@dataclass(frozen=True)
class LoraExample:
    book_id: str
    source: str
    split: str
    image_ref: str
    image_sha256: str
    caption: str
    license: str
    attribution: str
    language: str = "unknown"

    def pinned_image(self) -> bytes:
        data = load_drawing(self.image_ref)
        if hashlib.sha256(data).hexdigest() != self.image_sha256:
            raise ValueError("training image content does not match the frozen manifest")
        return data

    def provenance(self) -> dict[str, Any]:
        # Physical filenames, raw text and book labels do not enter tracking artifacts.
        return {
            "book_hash": hashlib.sha256(f"{self.source}/{self.book_id}".encode()).hexdigest(),
            "source": self.source,
            "split": self.split,
            "image_sha256": self.image_sha256,
            "caption_sha256": hashlib.sha256(self.caption.encode()).hexdigest(),
            "license": self.license,
            "attribution": self.attribution,
            "language": self.language,
        }


@dataclass(frozen=True)
class LoraDataset:
    data_version: str
    kind: str
    examples: tuple[LoraExample, ...]
    fingerprint: str

    def rows(self, split: str) -> tuple[LoraExample, ...]:
        return tuple(row for row in self.examples if row.split == split)

    def provenance(self) -> dict[str, Any]:
        return {
            "data_version": self.data_version,
            "kind": self.kind,
            "fingerprint": self.fingerprint,
            "examples": [row.provenance() for row in self.examples],
        }


def read_lora_dataset(path: Path, expected_version: str) -> LoraDataset:
    # Share the team's stable split, rather than inventing another page/book assignment.
    from primer.data.splits import book_key, split_of

    raw = json.loads(path.read_text())
    if raw.get("data_version") != expected_version:
        raise ValueError("manifest and requested data version differ")
    if raw.get("kind") not in ("synthetic", "public-storybook"):
        raise ValueError("training inputs must be synthetic or licensed public storybook pages")
    examples = tuple(LoraExample(**row) for row in raw["examples"])
    if not examples:
        raise ValueError("training manifest is empty")
    images: dict[str, str] = {}
    for row in examples:
        if not all(
            isinstance(getattr(row, key), str) and getattr(row, key).strip()
            for key in ("book_id", "source", "caption", "license", "attribution", "image_ref")
        ):
            raise ValueError(
                "every example requires book/source, caption, license, attribution and image reference"
            )
        if not re.fullmatch(r"[a-f0-9]{64}", row.image_sha256):
            raise ValueError("every image requires a full content SHA256")
        if raw["kind"] == "synthetic" and urlparse(row.image_ref).scheme != "file":
            raise ValueError("synthetic training requires locally reviewed file:// inputs")
        if raw["kind"] == "public-storybook" and row.license not in ("CC-BY", "CC0", "Public Domain"):
            raise ValueError("public training requires an approved permissive license")
        if row.split != split_of(book_key(row.source, row.book_id)):
            raise ValueError("example violates the shared book split")
        if row.image_sha256 in images and images[row.image_sha256] != row.split:
            raise ValueError("the same image content appears in different splits")
        images[row.image_sha256] = row.split
    if {row.split for row in examples} != {"train", "val", "test"}:
        raise ValueError("train, val and test books are all required")
    provenance = sorted(
        (row.provenance() for row in examples), key=lambda row: json.dumps(row, sort_keys=True)
    )
    fingerprint = hashlib.sha256(
        json.dumps(
            {"version": expected_version, "kind": raw["kind"], "rows": provenance}, sort_keys=True
        ).encode()
    ).hexdigest()
    return LoraDataset(expected_version, raw["kind"], examples, fingerprint)
