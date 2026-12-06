"""The retrain decision: drift and decay against thresholds from config. Evidently only where installed."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import yaml

from primer.story.drift import decay_reasons, decide, live_rates, load_log_records

CFG = yaml.safe_load((Path(__file__).parents[2] / "src/primer/story/configs/story_monitor.yaml").read_text())
PRODUCTION = {"target_word_inclusion": 0.20, "success_rate": 0.20, "first_attempt_valid_json_rate": 0.85}


def record(status="ok", wanted=2, found=2, outcomes=("ok",), first_json=True, age=4) -> dict:
    return {"event": "story_request", "status": status, "n_target_words": wanted, "target_words_included": found,
            "outcomes": list(outcomes), "first_attempt_valid_json": first_json, "age": age,
            "mean_target_word_len": 3.0, "reading_level_target": 0.5, "has_character_name": False,
            "has_setting": False}


def no_drift(reference, current, cfg, html):
    return {"columns": {"age": {"drifted": False}, "n_target_words": {"drifted": False}}}


def all_drift(reference, current, cfg, html):
    return {"columns": {"age": {"drifted": True}, "n_target_words": {"drifted": True}}}


def test_log_export_keeps_only_story_request_payloads(tmp_path):
    path = tmp_path / "logs.json"
    path.write_text(json.dumps([{"jsonPayload": record()}, {"jsonPayload": {"event": "other"}}, {"textPayload": "x"}]))
    assert len(load_log_records(path)) == 1


def test_rates_follow_evaluate_a_crash_counts_as_nothing_returned():
    rates = live_rates([record(), record(status="generation_failed", found=0, outcomes=("unsafe", "invalid_json")),
                        {"event": "story_request", "status": "error", "n_target_words": 2}])
    assert rates["target_word_inclusion"] == round(2 / 6, 4)
    assert rates["success_rate"] == round(1 / 3, 4)
    assert rates["raw_safety_flag_rate"] == round(1 / 3, 4)
    assert rates["first_attempt_valid_json_rate"] == 1.0


def test_too_few_requests_decides_nothing():
    d = decide([record()] * (CFG["min_requests"] - 1), [record()], PRODUCTION, CFG, drift_fn=all_drift)
    assert d["status"] == "insufficient_data" and d["retrain"] is False


def test_healthy_traffic_does_not_retrain():
    d = decide([record()] * CFG["min_requests"], [record()], PRODUCTION, CFG, drift_fn=no_drift)
    assert d["status"] == "ok" and d["retrain"] is False and d["reasons"] == []


def test_drift_in_enough_columns_retrains():
    d = decide([record()] * CFG["min_requests"], [record()], PRODUCTION, CFG, drift_fn=all_drift)
    assert d["retrain"] is True and d["drift"]["drifted_share"] == 1.0
    assert d["reasons"][0].startswith("drift: 2/2")


def test_decay_beyond_tolerance_retrains():
    failing = [record(status="generation_failed", found=0, outcomes=("missing_words",) * 3)] * CFG["min_requests"]
    d = decide(failing, [record()], PRODUCTION, CFG, drift_fn=no_drift)
    assert d["retrain"] is True
    assert any(r.startswith("decay: target_word_inclusion") for r in d["reasons"])
    assert any(r.startswith("decay: success_rate") for r in d["reasons"])


def test_decay_within_tolerance_does_not_retrain():
    rates = {"target_word_inclusion": 0.11, "success_rate": 0.15, "first_attempt_valid_json_rate": 0.80,
             "raw_safety_flag_rate": 0.0}
    assert decay_reasons(rates, PRODUCTION, CFG["decay"]) == []


def test_a_high_raw_safety_flag_rate_retrains_whatever_production_had():
    rates = {"raw_safety_flag_rate": 0.5}
    assert decay_reasons(rates, PRODUCTION, CFG["decay"]) == ["decay: raw_safety_flag_rate 0.50 > 0.20"]


def test_a_drift_check_that_parsed_nothing_fails_instead_of_meaning_no_drift():
    with pytest.raises(RuntimeError, match="no columns"):
        decide([record()] * CFG["min_requests"], [record()], PRODUCTION, CFG,
               drift_fn=lambda *_: {"columns": {}})


def test_evidently_flags_a_shift_in_target_word_count(tmp_path):
    pytest.importorskip("evidently")
    from primer.story.drift import evidently_drift

    reference = [record(age=3 + i % 3, wanted=2 + i % 2) for i in range(60)]
    current = [record(age=3 + i % 3, wanted=6 + i % 2) for i in range(60)]
    result = evidently_drift(reference, current, CFG["drift"], tmp_path / "report.html")
    assert result["columns"]["n_target_words"]["drifted"] is True
    assert result["columns"]["age"]["drifted"] is False
    assert (tmp_path / "report.html").exists()
