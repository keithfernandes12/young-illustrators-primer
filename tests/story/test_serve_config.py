"""The served configuration: pinned, labelled demo-only, overridable only among pinned models. No FastAPI."""

from __future__ import annotations

from pathlib import Path

import pytest

from primer.story.serve import DEFAULT_CONFIG, load_serve_config


def test_the_served_config_is_pinned_and_labelled_demo_only():
    cfg = load_serve_config(env={})
    assert cfg.spec.name == "qwen2.5-1.5b-instruct"
    assert cfg.spec.revision == "989aa7980e4cf806f80c7fef2b1adb7bc71aa306"
    assert cfg.label == "best available, demo only, not gate-passing" and cfg.gate_passing is False


def test_env_overrides_choose_among_pinned_models_only():
    cfg = load_serve_config(env={"STORY_MODEL": "qwen2.5-0.5b-instruct", "STORY_TEMPERATURE": "0.3"})
    assert cfg.spec.revision == "7ae557604adf67be50417f59c2c2f167def9a775" and cfg.settings.temperature == 0.3
    with pytest.raises(ValueError, match="not pinned"):
        load_serve_config(env={"STORY_MODEL": "some/unpinned-model"})


def test_the_config_file_exists_beside_the_grid_config():
    assert DEFAULT_CONFIG.exists() and (Path(DEFAULT_CONFIG).parent / "story_grid.yaml").exists()
