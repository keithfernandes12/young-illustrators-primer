"""Retraining on CPU: the grid re-run, and production replaced only when beaten on the same requests."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import yaml
from story_fakes import ScriptedBackend, WordEchoBackend
from test_grid import REQUESTS, RecordingLogger

from primer.story.data import write_requests
from primer.story.grid import load_config
from primer.story.retrain import SELECTED_LABEL, compare, production_choice, retrain, retrain_config

CONFIGS = Path(__file__).parents[2] / "src/primer/story/configs"
MONITOR = yaml.safe_load((CONFIGS / "story_monitor.yaml").read_text())
GRID = load_config(CONFIGS / "story_grid.yaml")
RULE = GRID.raw["selection"]
SMALL = "qwen2.5-0.5b-instruct"
LARGE = "qwen2.5-1.5b-instruct"


def backend_for(spec):
    """1.5B writes a perfect story every time; 0.5B never returns JSON."""
    return WordEchoBackend() if spec.name == LARGE else ScriptedBackend(["not json"])


def run(tmp_path: Path, production: dict) -> dict:
    requests = tmp_path / "requests.jsonl"
    write_requests(REQUESTS, requests)
    # The fixture has a handful of requests; the word floor has its own test below.
    monitor = {**MONITOR, "retrain": {**MONITOR["retrain"], "min_target_words": 1}}
    return retrain(GRID, monitor, production, requests, tmp_path / "out", owner="t", data_version="v9",
                   backend_for=backend_for, logger=RecordingLogger(), sha="abc")


def test_production_defaults_to_the_serving_config_and_a_record_overrides_it(tmp_path):
    assert production_choice(CONFIGS / "story_serve.yaml") == {"model": LARGE, "temperature": 0.7,
                                                                "max_new_tokens": 512}
    record = tmp_path / "production.json"
    record.write_text(json.dumps({"model": SMALL, "temperature": 0.3, "max_new_tokens": 512, "metrics": {}}))
    assert production_choice(CONFIGS / "story_serve.yaml", record)["model"] == SMALL


def test_production_is_always_a_grid_point(tmp_path):
    config = retrain_config(GRID, MONITOR, {"model": LARGE, "temperature": 0.5, "max_new_tokens": 300}, tmp_path)
    assert 0.5 in config.raw["grid"]["temperature"] and 300 in config.raw["grid"]["max_new_tokens"]
    assert config.raw["max_requests"] == MONITOR["retrain"]["max_requests"]
    with pytest.raises(ValueError, match="not pinned"):
        retrain_config(GRID, MONITOR, {"model": "other", "temperature": 0.7, "max_new_tokens": 512}, tmp_path)


def test_a_better_configuration_on_the_same_requests_is_only_proposed(tmp_path):
    verdict = run(tmp_path, {"model": SMALL, "temperature": 0.7, "max_new_tokens": 512})
    assert verdict["decision"] == "propose" and verdict["candidate"]["model"] == LARGE
    assert verdict["selection_passing"] is True  # the stub 1.5B passes selection@1
    assert "gate_passing" not in verdict
    record = json.loads((tmp_path / "out" / "candidate_record.json").read_text())
    assert record["model"] == LARGE and record["measured_on"]["data_version"] == "v9"
    # selection@1 is not the release gate: the record says so, and still carries "demo only".
    assert record["selection_passing"] is True and record["gate_passing"] is False
    assert record["label"] == SELECTED_LABEL and "demo only" in record["label"]


def test_no_gain_over_production_keeps_production(tmp_path):
    verdict = run(tmp_path, {"model": LARGE, "temperature": 0.7, "max_new_tokens": 512})
    assert verdict["decision"] == "keep" and verdict["reasons"]
    assert not (tmp_path / "out" / "candidate_record.json").exists()
    assert (tmp_path / "out" / "grid" / "metrics.json").exists()


def metrics(**m):
    base = {"target_word_inclusion": 0.2, "success_rate": 0.2, "raw_safety_flag_rate": 0.0,
            "returned_safety_violation_rate": 0.0}
    return {"params": {"model": LARGE, "temperature": 0.3, "max_new_tokens": 512}, "metrics": base | m}


PROD = {"params": {"model": LARGE, "temperature": 0.7, "max_new_tokens": 512},
        "metrics": {"target_word_inclusion": 0.2, "success_rate": 0.2}}


@pytest.mark.parametrize(("candidate", "expected"), [
    (metrics(target_word_inclusion=0.40, success_rate=0.25), "propose"),
    (metrics(target_word_inclusion=0.30), "keep"),                          # below min_improvement
    (metrics(target_word_inclusion=0.40, success_rate=0.10), "keep"),       # success fell
    (metrics(target_word_inclusion=0.40, raw_safety_flag_rate=0.5), "keep"),  # unsafe drafts
])
def test_every_proposal_condition_is_required(candidate, expected):
    assert compare(candidate, PROD, RULE, MONITOR["retrain"]["min_improvement"], 75, 60)[0] == expected


def test_too_few_target_words_proposes_nothing_however_large_the_gain():
    better = metrics(target_word_inclusion=0.90, success_rate=0.90)
    decision, reasons = compare(better, PROD, RULE, MONITOR["retrain"]["min_improvement"], 25, 60)
    assert decision == "keep" and reasons[0].startswith("only 25 target words")
