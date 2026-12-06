"""Monitoring as code stays in step with the log line it reads (telemetry.py) and with itself."""

from __future__ import annotations

import json
import re
from pathlib import Path

import yaml
from story_fakes import GOOD_PAGES, ScriptedBackend, story_json

from primer.story.interface import StoryRequest
from primer.story.telemetry import request_record
from primer.story.writer import LLMStoryWriter

MONITORING = Path(__file__).parents[2] / "src/primer/story/deploy/monitoring"
METRICS = {p.stem: yaml.safe_load(p.read_text()) for p in sorted((MONITORING / "metrics").glob("*.yaml"))}
REQUEST = StoryRequest(prompt="", age=4, target_words=("ball", "cat"), reading_level=0.5)


def a_log_line() -> dict:
    report = LLMStoryWriter(backend=ScriptedBackend([story_json(GOOD_PAGES)])).write_with_report(REQUEST)
    return request_record(request_id="r", request=REQUEST, report=report, latency_s=1.0,
                          serving={"service": "yip-story", "model": "m"})


def fields_in(text: str) -> set[str]:
    return set(re.findall(r"jsonPayload\.([a-z_]+)", text))


def test_every_field_a_metric_reads_is_in_the_log_line():
    line = a_log_line()
    for name, metric in METRICS.items():
        used = fields_in(json.dumps(metric))
        assert used, name
        assert used <= set(line), f"{name} reads fields the log line lacks: {used - set(line)}"


def test_every_metric_filters_to_yip_story_request_lines():
    for name, metric in METRICS.items():
        assert 'service_name="yip-story"' in metric["filter"] and 'event="story_request"' in metric["filter"], name


def test_dashboard_and_alerts_only_use_defined_metrics():
    files = [MONITORING / "dashboard.json", *sorted((MONITORING / "alerts").glob("*.json"))]
    for path in files:
        text = path.read_text()
        json.loads(text)
        used = set(re.findall(r"logging\.googleapis\.com/user/([a-z_]+)", text))
        assert used <= set(METRICS), f"{path.name} uses undefined metrics {used - set(METRICS)}"


def test_alerts_route_to_the_channel_apply_sh_fills_in():
    for path in (MONITORING / "alerts").glob("*.json"):
        policy = json.loads(path.read_text())
        assert policy["notificationChannels"] == ["${CHANNEL}"], path.name
        assert policy["displayName"].startswith("yip-story: ")


def test_a_retrain_gain_must_exceed_twice_the_sampling_noise():
    """PR #104 review F6: one word of noise must never propose a candidate. The bound is the one
    story_monitor.yaml states: two SDs of the difference of two binomial rates over >= 2 words a request,
    at production's own inclusion."""
    configs = Path(__file__).parents[2] / "src/primer/story/configs"
    retrain = yaml.safe_load((configs / "story_monitor.yaml").read_text())["retrain"]
    p = yaml.safe_load((configs / "story_serve.yaml").read_text())["production_metrics"]["target_word_inclusion"]
    words = retrain["min_target_words"]  # compare() refuses to propose on fewer
    assert words <= 2 * retrain["max_requests"]  # reachable: every request asks for >= 2 words
    noise = (2 * p * (1 - p) / words) ** 0.5
    assert retrain["min_improvement"] >= 2 * noise
    assert retrain["min_improvement"] * words >= 5  # several words, not one
