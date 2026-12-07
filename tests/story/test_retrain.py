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
from primer.story.retrain import (
    SELECTED_LABEL,
    compare,
    gain_lower_bound,
    production_choice,
    retrain,
    retrain_config,
)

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
    # The fixture has a handful of requests; the request and word floors have their own test below.
    monitor = {**MONITOR, "retrain": {**MONITOR["retrain"], "min_target_words": 1, "min_requests": 1}}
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
    # R-F11: the approver gets the noise test as run, not only the gain.
    noise = verdict["noise"]
    assert noise["lower_bound"] > 0 and noise["comparisons"] == 3 and noise["alpha"] == round(0.05 / 3, 6)
    assert json.loads((tmp_path / "out" / "verdict.json").read_text())["noise"] == noise
    assert record["label"] == SELECTED_LABEL and "demo only" in record["label"]


def test_no_gain_over_production_keeps_production(tmp_path):
    verdict = run(tmp_path, {"model": LARGE, "temperature": 0.7, "max_new_tokens": 512})
    assert verdict["decision"] == "keep" and verdict["reasons"]
    assert not (tmp_path / "out" / "candidate_record.json").exists()
    assert (tmp_path / "out" / "grid" / "metrics.json").exists()


SETTINGS = MONITOR["retrain"]
WANTED = [2, 3] * 15  # 30 requests, 75 target words: what the latest data gives


def words(found):
    """Per-request rows as grid.py writes them: [request_id, words_wanted, words_found]."""
    return [[f"r{i}", wanted, f] for i, (wanted, f) in enumerate(zip(WANTED, found, strict=True))]


# Production includes 15 of 75 words (0.20), spread over the requests.
PROD_FOUND = [1, 0, 0, 1, 1, 0, 0, 1, 1, 0, 0, 1, 1, 0, 0, 1, 1, 0, 0, 1, 1, 0, 0, 1, 1, 0, 0, 1, 1, 0]
# +15 words (0.40), one more on every other request: a gain the requests agree on.
SPREAD_FOUND = [f + 1 if i % 2 == 0 else f for i, f in enumerate(PROD_FOUND)]


def metrics(found=SPREAD_FOUND, **m):
    base = {"target_word_inclusion": sum(found) / 75, "success_rate": 0.2, "raw_safety_flag_rate": 0.0,
            "returned_safety_violation_rate": 0.0}
    return {"params": {"model": LARGE, "temperature": 0.3, "max_new_tokens": 512}, "metrics": base | m,
            "words": words(found)}


PROD = {"params": {"model": LARGE, "temperature": 0.7, "max_new_tokens": 512},
        "metrics": {"target_word_inclusion": sum(PROD_FOUND) / 75, "success_rate": 0.2},
        "words": words(PROD_FOUND)}


@pytest.mark.parametrize(("candidate", "expected"), [
    (metrics(success_rate=0.25), "propose"),
    (metrics(target_word_inclusion=0.30), "keep"),                          # below min_improvement
    (metrics(success_rate=0.10), "keep"),                                   # success fell
    (metrics(raw_safety_flag_rate=0.5), "keep"),                            # unsafe drafts
])
def test_every_proposal_condition_is_required(candidate, expected):
    assert compare(candidate, PROD, RULE, SETTINGS)[0] == expected


def test_too_few_requests_or_words_proposes_nothing_however_large_the_gain():
    better = metrics(success_rate=0.90)
    few = {**better, "words": better["words"][:10]}
    decision, reasons, _ = compare(few, {**PROD, "words": PROD["words"][:10]}, RULE, SETTINGS)
    assert decision == "keep"
    assert reasons[0].startswith("only 10 requests") and reasons[1].startswith("only 25 target words")
    # 20 requests of 2 words clear the request floor but not the 60-word one.
    two = [[f"r{i}", 2, 1] for i in range(20)]
    decision, reasons, _ = compare({**better, "words": [[r, 2, 2] for r, _, _ in two]}, {**PROD, "words": two},
                                RULE, SETTINGS)
    assert decision == "keep" and reasons == ["only 40 target words measured < 60: a gain could be noise"]


def mixed():
    """+15 words (0.20) again, but uneven: every word on the 8 three-word requests production missed
    entirely (+24), one word fewer on 9 requests production got one on (-9), the rest the same."""
    found = list(PROD_FOUND)
    wins = [i for i, f in enumerate(PROD_FOUND) if f == 0 and WANTED[i] == 3]
    losses = [i for i, f in enumerate(PROD_FOUND) if f == 1][:9]
    for i in wins:
        found[i] = 3
    for i in losses:
        found[i] = 0
    assert len(wins) == 8 and sum(found) - sum(PROD_FOUND) == 15
    return metrics(found, success_rate=0.25)


def test_a_gain_the_requests_disagree_on_is_noise_even_when_it_clears_the_word_level_bound():
    """PR #104 review F16. Counted as 75 independent words, mixed()'s +0.20 is over 2 binomial SDs of a
    difference (0.13) and clears min_improvement, so the old rule proposed it. Over requests it is 8
    big wins against 9 losses: the bootstrap's lower bound is below zero, so it is not proposed."""
    assert 2 * (2 * 0.2 * 0.8 / 75) ** 0.5 < 0.20  # the old, word-level argument accepts it
    decision, reasons, _ = compare(mixed(), PROD, RULE, SETTINGS, comparisons=3)
    assert decision == "keep" and len(reasons) == 1 and "request-level noise" in reasons[0]
    # The same 15 words, gained one each on 15 requests and lost on none, are proposed.
    assert compare(metrics(success_rate=0.25), PROD, RULE, SETTINGS, comparisons=3)[0] == "propose"


def test_the_bound_is_paired_by_request_and_reproducible():
    spread = metrics()
    first = gain_lower_bound(spread, PROD, 0.05, 2000, seed=0)
    assert first == gain_lower_bound(spread, PROD, 0.05, 2000, seed=0)
    assert 0 < first < 0.20
    # Paired: the same rows in a different order give the same bound.
    shuffled = {**spread, "words": list(reversed(spread["words"]))}
    assert gain_lower_bound(shuffled, PROD, 0.05, 2000, seed=0) == first
    # No gain on any request: the bound is exactly zero, and nothing is proposed.
    assert gain_lower_bound(PROD, PROD, 0.05, 2000, seed=0) == 0.0
    with pytest.raises(ValueError, match="same requests"):
        gain_lower_bound({**spread, "words": spread["words"][1:]}, PROD, 0.05, 100, seed=0)
    other_wanted = [[rid, wanted + 1, found] for rid, wanted, found in spread["words"]]
    with pytest.raises(ValueError, match="same requests"):
        gain_lower_bound({**spread, "words": other_wanted}, PROD, 0.05, 100, seed=0)
    with pytest.raises(ValueError, match="no requests"):
        gain_lower_bound({**spread, "words": []}, {**PROD, "words": []}, 0.05, 100, seed=0)
    # T24: a repeated request id is an error, not silently one entry.
    doubled = {**spread, "words": spread["words"] + spread["words"][:1]}
    with pytest.raises(ValueError, match="appears twice"):
        gain_lower_bound(doubled, {**PROD, "words": PROD["words"] + PROD["words"][:1]}, 0.05, 100, seed=0)


def test_more_configurations_compared_makes_the_test_stricter():
    """Bonferroni: the best of 3 has to clear a lower quantile than a single comparison. mixed() passes
    alone and fails as the best of 3."""
    assert gain_lower_bound(mixed(), PROD, 0.05 / 3, 10000, seed=0) < gain_lower_bound(mixed(), PROD, 0.05,
                                                                                       10000, seed=0)
    assert compare(mixed(), PROD, RULE, SETTINGS, comparisons=1)[0] == "propose"
    assert compare(mixed(), PROD, RULE, SETTINGS, comparisons=3)[0] == "keep"
