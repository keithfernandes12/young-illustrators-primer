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


def test_an_override_does_not_report_the_configs_metrics_as_its_own():
    assert load_serve_config(env={}).production_metrics["target_word_inclusion"] == 0.20
    overridden = load_serve_config(env={"STORY_MODEL": "qwen2.5-0.5b-instruct"})
    assert "target_word_inclusion" not in overridden.production_metrics
    # Restating the config's own choice is not an override.
    assert "target_word_inclusion" in load_serve_config(env={"STORY_TEMPERATURE": "0.7"}).production_metrics


def test_a_retrained_choice_serves_its_own_label_but_never_claims_the_release_gate():
    """Review F10: deploy.sh passes the production record's label; /health must show it, and
    gate_passing keeps the config's meaning (the release gate), which nothing on CPU passes."""
    label = "selected under selection@1, demo only, not release-gated"
    cfg = load_serve_config(env={"STORY_MODEL": "qwen2.5-0.5b-instruct", "STORY_LABEL": label})
    assert cfg.describe()["label"] == label and cfg.describe()["gate_passing"] is False
    assert load_serve_config(env={}).label == "best available, demo only, not gate-passing"
