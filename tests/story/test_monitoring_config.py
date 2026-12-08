"""Monitoring as code stays in step with the log line it reads (telemetry.py) and with itself."""

from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import yaml
from story_fakes import GOOD_PAGES, ScriptedBackend, story_json

from primer.story.grid import load_config
from primer.story.interface import StoryRequest
from primer.story.retrain import compare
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
        assert (
            'service_name="yip-story"' in metric["filter"] and 'event="story_request"' in metric["filter"]
        ), name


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


def _null_trial(rng, retrain: dict, p: float, concentration: float, others: int) -> tuple[bool, bool]:
    """One retrain where no configuration is better than production. Each request's inclusion is drawn
    from a Beta around production's rate (a small concentration means a request's words move together),
    then its words from a binomial. Returns (old rule proposes, compare() proposes) for the best of
    `others` configurations."""
    wanted = np.array([2, 3] * (retrain["max_requests"] // 2))

    def run(params: dict) -> dict:
        found = rng.binomial(wanted, rng.beta(p * concentration, (1 - p) * concentration, size=wanted.size))
        return {
            "params": params,
            "words": [[f"r{i}", int(w), int(f)] for i, (w, f) in enumerate(zip(wanted, found))],
            "metrics": {"target_word_inclusion": found.sum() / wanted.sum(), "success_rate": 0.5},
        }

    prod = run({"model": "m", "temperature": 0.7, "max_new_tokens": 512})
    best = max((run({"model": "m", "temperature": float(t), "max_new_tokens": 512}) for t in range(others)),
               key=lambda r: r["metrics"]["target_word_inclusion"])
    gain = best["metrics"]["target_word_inclusion"] - prod["metrics"]["target_word_inclusion"]
    rule = {"max_raw_safety_flag_rate": 1.0, "max_returned_safety_violation_rate": 1.0}
    settings = {**retrain, "noise": {**retrain["noise"], "draws": 2000}}  # fewer draws keep the test fast
    return gain >= retrain["min_improvement"], compare(best, prod, rule, settings, others)[0] == "propose"


def test_a_no_better_configuration_is_rarely_proposed_even_when_words_cluster_by_request():
    """PR #104 review F16: the noise test must hold at the request level, not assume words are independent.
    A small version of the simulation story_monitor.yaml cites, on its own numbers: with a request's words
    moving together (concentration 0.3), the best of the grid's 3 other points is proposed over an equal
    production at most at noise.alpha (plus Monte Carlo slack). The old rule, gain >= min_improvement
    alone, fails the same check, which is what makes this test able to catch a regression."""
    configs = Path(__file__).parents[2] / "src/primer/story/configs"
    retrain = yaml.safe_load((configs / "story_monitor.yaml").read_text())["retrain"]
    p = yaml.safe_load((configs / "story_serve.yaml").read_text())["production_metrics"][
        "target_word_inclusion"
    ]
    others = len(load_config(configs / retrain["grid_config"]).points()) - 1
    rng = np.random.default_rng(7)
    trials = [_null_trial(rng, retrain, p, 0.3, others) for _ in range(600)]
    old, new = (sum(t[k] for t in trials) / len(trials) for k in (0, 1))
    slack = 3 * (retrain["noise"]["alpha"] * 0.95 / len(trials)) ** 0.5  # 3 SEs of a rate near alpha
    assert new <= retrain["noise"]["alpha"] + slack, (old, new)
    assert old > retrain["noise"]["alpha"] + slack, (old, new)
    assert retrain["min_improvement"] * retrain["min_target_words"] >= 5  # several words, not one


def test_the_server_errors_alert_also_counts_cloud_runs_own_5xx():
    """PR #104 review T27: a 504 timeout or a crashed instance writes no story_request line, so the
    alert also watches Cloud Run's request count for 5xx on yip-story."""
    policy = json.loads((MONITORING / "alerts" / "server_errors.json").read_text())
    filters = [c["conditionThreshold"]["filter"] for c in policy["conditions"]]
    assert policy["combiner"] == "OR"
    assert any('metric.type="run.googleapis.com/request_count"' in f
               and 'metric.label.response_code_class="5xx"' in f
               and 'resource.labels.service_name="yip-story"' in f for f in filters), filters
    assert any('metric.label.status="error"' in f for f in filters), "the app's own 500s still alert"
