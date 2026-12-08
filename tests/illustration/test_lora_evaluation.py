"""Paired evaluation isolates adapters, held-out books and development-only results."""

import hashlib
import json

import pytest
from test_lora_training import _manifest

from primer.illustration.adapter import load_adapter, open_adapter
from primer.illustration.evaluate import edge_control, evaluate_pairs
from primer.illustration.lora_data import read_lora_dataset
from primer.illustration.model import ModelVersion


def test_comparison_pairs_the_same_book_control_prompt_and_seed(tmp_path):
    manifest, _ = _manifest(tmp_path)
    data = read_lora_dataset(manifest, "fixture-v1")
    calls = []

    def render(reference, caption, seed, candidate):
        calls.append((reference, caption, seed, candidate))
        return b"candidate" if candidate else b"baseline"

    result = evaluate_pairs(
        data, render, lambda ref, page: 0.8 if page == b"candidate" else 0.6, split="test", seed=42
    )
    assert calls == [(b"test", "A synthetic house", 42, False), (b"test", "A synthetic house", 42, True)]
    assert result["overall"] == {"reference_similarity": 0.8}
    assert result["baseline"] == {"reference_similarity": 0.6}
    assert result["slices"][0]["n"] == 1
    assert result["gate_eligible"] is False and result["selected"] is False
    assert "clip_consistency" not in result["overall"]
    assert "file://" not in json.dumps(result) and "A synthetic house" not in json.dumps(result)
    with pytest.raises(ValueError, match="held-out"):
        evaluate_pairs(data, render, lambda *_: 1, split="train", seed=42)
    with pytest.raises(ValueError, match="invalid"):
        evaluate_pairs(data, render, lambda *_: float("nan"), split="test", seed=42)


def test_adapter_is_base_bound_and_content_checked_before_loading(tmp_path):
    base = ModelVersion.from_yaml()
    weights = tmp_path / "pytorch_lora_weights.safetensors"
    weights.write_bytes(b"synthetic-tensors")
    metadata = {
        "kind": "illustration-lora-adapter",
        "base_version": vars(base),
        "weights_file": weights.name,
        "sha256": hashlib.sha256(weights.read_bytes()).hexdigest(),
        "completed": True,
        "weights_changed": True,
        "steps": 10,
    }
    marker = tmp_path / "adapter.json"
    marker.write_text(json.dumps(metadata))
    assert open_adapter(tmp_path, base) == metadata
    calls = []

    class Pipe:
        def load_lora_weights(self, *args, **kwargs):
            calls.append((args, kwargs))

        def set_adapters(self, *args, **kwargs):
            calls.append((args, kwargs))

    assert load_adapter(Pipe(), tmp_path, base) == metadata
    assert len(calls) == 2
    weights.write_bytes(b"tampered")
    with pytest.raises(ValueError, match="SHA256"):
        load_adapter(Pipe(), tmp_path, base)
    assert len(calls) == 2
    metadata["base_version"] = {}
    marker.write_text(json.dumps(metadata))
    with pytest.raises(ValueError, match="different base"):
        open_adapter(tmp_path, base)


def test_control_is_white_edges_with_no_frame(child_style_sketch):
    import numpy as np

    image = np.asarray(edge_control(child_style_sketch, 128))
    assert image.shape == (128, 128, 3)
    assert image.max() == 255
    assert not image[0].any() and not image[-1].any()
    assert not image[:, 0].any() and not image[:, -1].any()


@pytest.mark.parametrize(
    "key,value,match",
    [
        ("smoke", True, "smoke-only"),
        ("completed", False, "did not complete"),
        ("weights_changed", False, "did not complete"),
        ("steps", 0, "optimizer steps"),
        ("weights_file", "other.safetensors", "fixed safetensors"),
        ("kind", "other", "not an illustration"),
    ],
)
def test_adapter_eligibility_guards_have_teeth(tmp_path, key, value, match):
    base = ModelVersion.from_yaml()
    weights = tmp_path / "pytorch_lora_weights.safetensors"
    weights.write_bytes(b"synthetic-tensors")
    metadata = {
        "kind": "illustration-lora-adapter",
        "base_version": vars(base),
        "weights_file": weights.name,
        "sha256": hashlib.sha256(weights.read_bytes()).hexdigest(),
        "completed": True,
        "weights_changed": True,
        "steps": 10,
    }
    metadata[key] = value
    (tmp_path / "adapter.json").write_text(json.dumps(metadata))
    with pytest.raises(ValueError, match=match):
        open_adapter(tmp_path, base)


def test_paired_renderer_really_switches_adapter_activation():
    from primer.illustration.evaluate import set_adapter_enabled

    calls = []

    class Pipe:
        def enable_lora(self):
            calls.append(True)

        def disable_lora(self):
            calls.append(False)

    pipe = Pipe()
    set_adapter_enabled(pipe, False)
    set_adapter_enabled(pipe, True)
    assert calls == [False, True]
