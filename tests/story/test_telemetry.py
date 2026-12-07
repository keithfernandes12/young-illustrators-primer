"""The per-request log line: the right numbers, and never any child text."""

from __future__ import annotations

import json
import re

from story_fakes import GOOD_PAGES, ScriptedBackend, story_json

from primer.story.interface import StoryRequest
from primer.story.telemetry import FEATURES, request_features, request_record, to_line
from primer.story.writer import LLMStoryWriter

REQUEST = StoryRequest(prompt="a dragon named Zip", age=4, target_words=("ball", "cat"),
                       character_name="Zipadee", setting="the secret garden", reading_level=0.5)
SERVING = {"service": "yip-story", "model": "m", "label": "demo"}
UNSAFE = story_json(("Pip and the cat fight.", "Pip has a ball.", "They nap.", "The end."))


def record_for(*replies: str) -> dict:
    report = LLMStoryWriter(backend=ScriptedBackend(replies)).write_with_report(REQUEST)
    return request_record(request_id="r1", request=REQUEST, report=report, latency_s=1.23456, serving=SERVING)


def test_features_are_counts_and_flags_only():
    assert request_features(REQUEST) == {"age": 4, "n_target_words": 2, "mean_target_word_len": 3.5,
                                         "reading_level_target": 0.5, "has_character_name": True,
                                         "has_setting": True}
    assert set(request_features(REQUEST)) == set(FEATURES)


def test_a_good_story_logs_full_inclusion_and_no_retries():
    rec = record_for(story_json(GOOD_PAGES))
    assert rec["status"] == "ok" and rec["severity"] == "INFO"
    assert rec["target_word_inclusion"] == 1.0 and rec["target_words_included"] == 2
    assert rec["retries"] == 0 and rec["first_attempt_valid_json"] and rec["valid_json"]
    assert rec["safety_flagged"] is False and rec["n_pages"] == 4 and rec["latency_s"] == 1.235


def test_retries_safety_flags_and_bad_json_are_counted():
    rec = record_for("not json", UNSAFE, story_json(GOOD_PAGES))
    assert rec["outcomes"] == ["invalid_json", "unsafe", "ok"] and rec["retries"] == 2
    assert rec["first_attempt_valid_json"] is False and rec["valid_json"] is True
    assert rec["safety_flagged"] is True and rec["safety_categories"] == ["violence"]


def test_a_failed_request_scores_zero_inclusion_whatever_its_drafts_held():
    rec = record_for(UNSAFE)  # every attempt has both words, and every attempt is refused
    assert rec["status"] == "generation_failed" and rec["severity"] == "WARNING"
    assert rec["target_word_inclusion"] == 0.0 and rec["n_pages"] == 0


def test_a_writer_error_logs_the_class_name_only():
    rec = request_record(request_id="r1", request=REQUEST, report=None, latency_s=0.1, serving=SERVING,
                         error="RuntimeError")
    assert rec["status"] == "error" and rec["severity"] == "ERROR" and rec["error"] == "RuntimeError"


def test_no_child_text_reaches_the_log_line():
    line = to_line(record_for("not json", UNSAFE, story_json(GOOD_PAGES)))
    assert json.loads(line)["event"] == "story_request"
    tokens = set(re.findall(r"[a-z]+", line.lower()))
    for secret in ("dragon", "zip", "zipadee", "secret", "garden", "ball", "cat", "pip", "nap", "fight"):
        assert secret not in tokens, secret
