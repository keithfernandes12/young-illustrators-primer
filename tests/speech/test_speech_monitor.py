"""Drift and decay monitoring, and the retraining pipeline it triggers (KAN-196).

Synthetic log records only (the worker logs counts, never words); a scripted runner stands in for
train.py, register.py and deploy.sh, so no model, MLflow or cloud is touched.
"""

from __future__ import annotations

import json
import random

import pytest

from primer.speech import monitor, retrain
from primer.speech.monitor import baseline, decide, holdout_decision, load_rule, records, summary
from primer.speech.retrain import Step
from primer.speech.worker import ROUTE_SCORE

RULE = load_rule()


def row(audio_s=3.0, page=6, ratio=1.0, misread=0.1, runaway=False, status=200, latency=900):
    return {
        "route": ROUTE_SCORE,
        "status": status,
        "latency_ms": latency,
        "audio_s": audio_s,
        "page_words": page,
        "heard_to_page_ratio": ratio,
        "misread_rate": misread,
        "runaway": runaway,
        "model_config": "2e73c3454f7b",
    }


def window(n=200, seed=0, audio_mean=3.0, ratio_mean=1.0, **overrides):
    rng = random.Random(seed)
    return [
        row(
            audio_s=rng.gauss(audio_mean, 0.8),
            page=rng.randint(3, 9),
            ratio=rng.gauss(ratio_mean, 0.15),
            **overrides,
        )
        for _ in range(n)
    ]


def no_drift(a, b):
    return 0.5


# -------------------------------------------------------------------------------- reading logs


def test_records_reads_a_cloud_logging_export_and_keeps_only_scored_requests():
    export = [
        {"jsonPayload": row()},
        {"jsonPayload": {"route": "/readyz", "status": 200}},
        {"textPayload": "x"},
    ]
    assert records(export) == [row()]


def test_the_summary_counts_runaways_errors_and_latency():
    rows = [row(runaway=True), row(), row(status=500), row(latency=4000)]
    figures = summary(rows)
    assert figures["scored"] == 3
    assert figures["runaway_rate"] == pytest.approx(1 / 3, abs=1e-4)
    assert figures["error_rate"] == 0.25
    assert figures["p95_latency_ms"] == 4000


def test_a_baseline_keeps_features_but_never_words():
    saved = baseline(window())
    assert set(saved["features"]) == set(monitor.FEATURES)
    assert saved["model_config"] == "2e73c3454f7b"
    assert "page_text" not in json.dumps(saved)


# ------------------------------------------------------------------------------------ decisions


def test_too_few_requests_judge_nothing():
    decision = decide(window(n=10), baseline(window()), RULE)
    assert decision["result"] == "INSUFFICIENT_DATA" and decision["retrain"] is False


def test_the_same_traffic_passes():
    decision = decide(window(seed=1), baseline(window(seed=0)), RULE)
    assert decision["result"] == "PASS", decision["reasons"]


def test_shifted_inputs_are_drift_with_the_real_test():
    """Children sending clips twice as long, with far fewer words heard: two of three features move."""
    decision = decide(window(seed=1, audio_mean=6.0, ratio_mean=0.5), baseline(window(seed=0)), RULE)
    assert decision["result"] == "BREACH" and decision["retrain"] is True
    assert "input drift" in decision["reasons"][0]
    assert decision["drift"]["audio_s"]["drifted"] and decision["drift"]["heard_to_page_ratio"]["drifted"]


def test_one_drifted_feature_alone_is_not_a_breach():
    """A new kind of book changes page length without anything being wrong with the model."""
    p_values = iter([0.0, 0.5, 0.5])  # only the first feature drifts
    decision = decide(window(seed=1), baseline(window()), RULE, drift_test=lambda a, b: next(p_values))
    assert decision["result"] == "PASS"


@pytest.mark.parametrize(
    ("field", "value", "affected", "reason"),
    [
        ("runaway", True, 10, "runaway_rate"),  # 10 of 200 = 5%, over the 2% limit
        ("status", 500, 10, "error_rate"),
        ("latency_ms", 20000, 100, "p95_latency_ms"),
        ("misread_rate", 0.5, 200, "misread_rate_mean rose"),  # 0.1 to 0.5, over the 0.15 rise
    ],
)
def test_each_decay_signal_breaches_on_its_own(field, value, affected, reason):
    base = baseline(window())
    current = window(seed=1)
    for r in current[:affected]:
        r[field] = value
    decision = decide(current, base, RULE, drift_test=no_drift)
    assert decision["result"] == "BREACH"
    assert any(reason in r for r in decision["reasons"]), decision["reasons"]


def test_the_hold_out_rescore_breaches_only_on_a_real_rise():
    assert holdout_decision(0.31, 0.291, RULE["holdout"])["result"] == "PASS"
    breach = holdout_decision(0.34, 0.291, RULE["holdout"])
    assert breach["result"] == "BREACH" and breach["retrain"] is True


def test_the_check_command_writes_its_decision_and_says_whether_to_retrain(tmp_path, capsys):
    logs, base, out = tmp_path / "logs.json", tmp_path / "base.json", tmp_path / "decision.json"
    logs.write_text(json.dumps([{"jsonPayload": r} for r in window(seed=2, audio_mean=6.0, ratio_mean=0.5)]))
    monitor.main(["baseline", "--logs", str(_export(tmp_path, window())), "--out", str(base)])
    assert monitor.main(["check", "--logs", str(logs), "--baseline", str(base), "--out", str(out)]) == 0
    printed = capsys.readouterr().out
    assert "MONITOR_RESULT: BREACH" in printed and "RETRAIN: true" in printed
    assert json.loads(out.read_text())["retrain"] is True


def _export(tmp_path, rows):
    path = tmp_path / "baseline-logs.json"
    path.write_text(json.dumps([{"jsonPayload": r} for r in rows]))
    return path


# ------------------------------------------------------------------------------------- retraining

BREACH = {"result": "BREACH", "retrain": True, "reasons": ["runaway_rate 0.05 is above 0.02"]}


class Script:
    """Stands in for train.py, register.py and deploy.sh, recording what was run."""

    def __init__(
        self,
        tmp_path,
        selection,
        register_code=0,
        deploy_output="SMOKE_RESULT: PASS\n  bash promote.sh yip-asr yip-asr-00009-x",
    ):
        self.tmp_path, self.selection = tmp_path, selection
        self.register_code, self.deploy_output = register_code, deploy_output
        self.commands: list[list[str]] = []

    def __call__(self, command):
        self.commands.append(list(command))
        if "primer.speech.train" in command:
            out = self.tmp_path / "selection"
            out.mkdir(parents=True, exist_ok=True)
            if self.selection is not None:
                (out / "selection.json").write_text(json.dumps(self.selection))
            return Step(1, "")
        if "primer.speech.register" in command:
            return Step(
                self.register_code, "not registered, production unchanged: a gain of 0.01 is under 0.02"
            )
        return Step(0, self.deploy_output)

    def ran(self, module):
        return [c for c in self.commands if module in " ".join(c)]


def notes():
    sent: list[tuple[str, str]] = []
    return sent, lambda subject, body: sent.append((subject, body)) or True


BEST = {
    "selected": None,
    "best_available": "distil-small-en-guarded",
    "run_ids": {"distil-small-en-guarded": "run-9"},
}


def test_a_better_model_is_registered_deployed_as_a_canary_and_announced(tmp_path):
    script, (sent, notify) = Script(tmp_path, BEST), notes()
    verdict = retrain.retrain(BREACH, RULE, tmp_path, run=script, notify=notify)
    assert verdict["outcome"] == "deployed"
    assert "--allow-below-target" in script.ran("primer.speech.register")[0]
    assert script.ran("deploy.sh")[0][-2:] == ["--alias", "candidate"]
    assert [s for s, _ in sent] == ["retraining triggered", "new model deployed as a canary"]
    assert "promote.sh" in sent[-1][1]


def test_the_baseline_always_runs_first_with_the_configured_candidates(tmp_path):
    script, (_, notify) = Script(tmp_path, BEST), notes()
    retrain.retrain(BREACH, RULE, tmp_path, run=script, notify=notify)
    train = script.ran("primer.speech.train")[0]
    names = [train[i + 1] for i, a in enumerate(train) if a == "--only"]
    assert names[0] == "whisper-small-en" and set(RULE["retrain"]["candidates"]) <= set(names)


def test_a_model_that_is_not_better_keeps_production_and_is_never_deployed(tmp_path):
    script, (sent, notify) = Script(tmp_path, BEST, register_code=1), notes()
    verdict = retrain.retrain(BREACH, RULE, tmp_path, run=script, notify=notify)
    assert verdict["outcome"] == "rejected"
    assert script.ran("deploy.sh") == []
    assert sent[-1][0] == "retraining rejected" and "0.02" in sent[-1][1]


def test_no_passing_candidate_keeps_production(tmp_path):
    script, (_, notify) = Script(tmp_path, {"selected": None, "best_available": None, "run_ids": {}}), notes()
    assert retrain.retrain(BREACH, RULE, tmp_path, run=script, notify=notify)["outcome"] == "rejected"
    assert script.ran("primer.speech.register") == []


def test_a_canary_that_fails_its_smoke_test_is_reported_as_failed(tmp_path):
    script, (sent, notify) = Script(tmp_path, BEST, deploy_output="SMOKE_RESULT: FAIL"), notes()
    assert retrain.retrain(BREACH, RULE, tmp_path, run=script, notify=notify)["outcome"] == "failed"
    assert sent[-1][0] == "retraining deploy failed"


def test_a_passing_decision_retrains_nothing(tmp_path, capsys):
    decision = tmp_path / "decision.json"
    decision.write_text(json.dumps({"result": "PASS", "retrain": False, "reasons": []}))
    assert retrain.main(["--decision", str(decision), "--out", str(tmp_path / "run")]) == 0
    assert "RETRAIN_RESULT: skipped (PASS)" in capsys.readouterr().out
    assert not (tmp_path / "run").exists()
