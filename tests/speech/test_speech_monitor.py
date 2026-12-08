"""Drift and decay monitoring, the retraining request, and the person-run re-selection (KAN-196).

Synthetic log records only (the worker logs counts, never words); a scripted runner stands in for
train.py and register.py, so no model, MLflow or cloud is touched.
"""

from __future__ import annotations

import json
import random
from datetime import UTC, datetime, timedelta

import pytest
import yaml

from primer.speech import monitor, retrain
from primer.speech.monitor import baseline, decide, holdout_decision, load_rule, records, request, summary
from primer.speech.retrain import Step
from primer.speech.worker import ROUTE_SCORE

RULE = load_rule()
MODEL = "2e73c3454f7b"


def row(audio_s=3.0, page=6, ratio=1.0, misread=0.1, runaway=False, status=200, latency=900, model=MODEL):
    return {
        "route": ROUTE_SCORE,
        "status": status,
        "latency_ms": latency,
        "audio_s": audio_s,
        "page_words": page,
        "heard_to_page_ratio": ratio,
        "misread_rate": misread,
        "runaway": runaway,
        "model_config": model,
    }


def window(n=200, seed=0, audio_mean=3.0, page_shift=0, ratio_mean=1.0, **overrides):
    rng = random.Random(seed)
    return [
        row(
            audio_s=rng.gauss(audio_mean, 0.8),
            page=rng.randint(3, 9) + page_shift,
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
        {"jsonPayload": {"route": "/ready", "status": 200}},
        {"textPayload": "x"},
    ]
    assert records(export) == [row()]


def test_the_summary_counts_runaways_errors_and_latency():
    rows = [row(runaway=True), row(), row(status=500), row(latency=4000)]
    figures = summary(rows)
    assert figures["scored"] == 3 and figures["runaways"] == 1 and figures["errors"] == 1
    assert figures["runaway_rate"] == pytest.approx(1 / 3, abs=1e-4)
    assert figures["error_rate"] == 0.25
    assert figures["p95_latency_ms"] == 4000


def test_a_baseline_keeps_features_but_never_words():
    saved = baseline(window())
    assert set(saved["features"]) == set(monitor.FEATURES)
    assert saved["model_config"] == MODEL
    assert "page_text" not in json.dumps(saved)


def test_a_baseline_never_mixes_two_models():
    """F6: a window with a canary's records must name the model the baseline is for."""
    mixed = window() + window(n=20, model="ffffffffffff")
    with pytest.raises(ValueError, match="several models"):
        baseline(mixed)
    saved = baseline(mixed, model_config=MODEL)
    assert saved["summary"]["scored"] == 200


# ------------------------------------------------------------------------------------ decisions


def test_too_few_requests_judge_nothing():
    decision = decide(window(n=10), baseline(window()), RULE)
    assert decision["result"] == "INSUFFICIENT_DATA" and decision["retrain"] is False


def test_the_same_traffic_passes():
    decision = decide(window(seed=1), baseline(window(seed=0)), RULE)
    assert decision["result"] == "PASS", decision["reasons"]


def test_shifted_inputs_are_drift_with_the_real_test():
    """Children sending clips twice as long on pages twice as long: both inputs move."""
    decision = decide(window(seed=1, audio_mean=6.0, page_shift=6), baseline(window(seed=0)), RULE)
    assert decision["result"] == "BREACH" and decision["retrain"] is True
    assert "input drift" in decision["model_reasons"][0]
    assert decision["drift"]["audio_s"]["drifted"] and decision["drift"]["page_words"]["drifted"]


def test_one_drifted_input_alone_is_not_a_breach():
    """A new kind of book changes page length without anything being wrong with the model."""
    p_values = iter([0.0, 0.5])
    decision = decide(window(seed=1), baseline(window()), RULE, drift_test=lambda a, b: next(p_values))
    assert decision["result"] == "PASS"


def test_words_dropped_by_the_model_are_decay_not_input_drift():
    """F12: the heard-to-page ratio is the model's output, so its fall is decay."""
    decision = decide(window(seed=1, ratio_mean=0.7), baseline(window()), RULE)
    assert decision["retrain"] is True
    assert any("heard_to_page_ratio_mean fell" in r for r in decision["model_reasons"]), decision["reasons"]
    assert "heard_to_page_ratio" not in decision["drift"]


@pytest.mark.parametrize(
    ("field", "value", "affected", "reason"),
    [
        ("runaway", True, 10, "runaway_rate"),  # 10 of 200 = 5%, 5 points over a baseline of 0
        ("misread_rate", 0.5, 200, "misread_rate_mean rose"),  # 0.1 to 0.5, over the 0.15 rise
    ],
)
def test_each_model_decay_signal_breaches_and_asks_for_retraining(field, value, affected, reason):
    current = window(seed=1)
    for r in current[:affected]:
        r[field] = value
    decision = decide(current, baseline(window()), RULE, drift_test=no_drift)
    assert decision["result"] == "BREACH" and decision["retrain"] is True
    assert any(reason in r for r in decision["model_reasons"]), decision["reasons"]


@pytest.mark.parametrize(
    ("field", "value", "affected", "reason"),
    [("status", 500, 10, "error_rate"), ("latency_ms", 20000, 100, "p95_latency_ms")],
)
def test_an_outage_is_a_breach_but_never_a_retraining_request(field, value, affected, reason):
    current = window(seed=1)
    for r in current[:affected]:
        r[field] = value
    decision = decide(current, baseline(window()), RULE, drift_test=no_drift)
    assert decision["result"] == "BREACH" and decision["retrain"] is False
    assert any(reason in r for r in decision["operational_reasons"]), decision["reasons"]


def test_a_window_where_every_request_failed_is_an_outage():
    """Adit: 5xx is judged on all requests, so no scored request is not 'insufficient data'."""
    decision = decide([row(status=503) for _ in range(25)], baseline(window()), RULE)
    assert decision["result"] == "BREACH" and decision["retrain"] is False
    assert decision["current"]["scored"] == 0
    assert "error_rate 1.0" in decision["operational_reasons"][0]


def test_one_runaway_or_one_error_in_thirty_is_not_a_breach():
    """F4: 1 in 30 is 3.3%, over both limits, but one event is noise. 31 rows leave 30 scored."""
    current = window(n=31, seed=1)
    current[0]["runaway"] = True
    current[1]["status"] = 500
    decision = decide(current, baseline(window()), RULE, drift_test=no_drift)
    assert decision["result"] == "PASS", decision["reasons"]


def test_the_runaway_limit_is_relative_to_the_baseline():
    """F5: a baseline week with 5% runaways must not breach every day on identical traffic."""
    base_rows, now_rows = window(), window(seed=1)
    for rows in (base_rows, now_rows):
        for r in rows[:10]:
            r["runaway"] = True
    assert decide(now_rows, baseline(base_rows), RULE, drift_test=no_drift)["result"] == "PASS"


def test_records_of_another_model_are_left_out_and_named():
    """F6: a canary's or a newly promoted model's records never judge the baseline's model."""
    current = window(seed=1) + [row(misread=0.9, model="ffffffffffff") for _ in range(100)]
    decision = decide(current, baseline(window()), RULE, drift_test=no_drift)
    assert decision["result"] == "PASS", decision["reasons"]
    assert "ffffffffffff" in decision["notes"][0]


def test_a_window_of_only_another_model_is_not_judged():
    decision = decide(window(seed=1, model="ffffffffffff"), baseline(window()), RULE, drift_test=no_drift)
    assert decision["result"] == "INSUFFICIENT_DATA" and decision["retrain"] is False


SAME_RUN = {"scoring_sha256": "abc", "data_version": "hf:so762@main/test"}


def test_the_hold_out_is_a_reproducibility_check_and_never_asks_for_retraining():
    """F8: same clips, same code: any rise is changed weights or a changed decoding stack."""
    same = {"measured_with": SAME_RUN, "registered_with": SAME_RUN}
    assert holdout_decision(0.265, 0.260, RULE["holdout"], **same)["result"] == "PASS"
    breach = holdout_decision(0.29, 0.260, RULE["holdout"], **same)
    assert breach["result"] == "BREACH" and breach["retrain"] is False


@pytest.mark.parametrize("key", ["scoring_sha256", "data_version"])
def test_a_hold_out_scored_differently_is_not_judged(key):
    """#116-F14: a scoring fix alone once moved a WER from 0.335 to 0.291."""
    registered = SAME_RUN | {key: "other"}
    decision = holdout_decision(0.40, 0.26, RULE["holdout"], measured_with=SAME_RUN, registered_with=registered)
    assert decision["result"] == "INSUFFICIENT_DATA" and key in decision["reasons"][0]


@pytest.mark.parametrize(
    ("path", "value"),
    [("min_requests", 0), ("decay.max_runaway_rise", 2), ("drift.p_value", "low"), ("drift.features", ["x"])],
)
def test_thresholds_out_of_range_are_refused(tmp_path, path, value):
    """F10: a typo in the thresholds must stop the check, not quietly pass everything."""
    rule = yaml.safe_load(monitor.MONITOR_CONFIG.read_text())
    *parents, key = path.split(".")
    target = rule
    for parent in parents:
        target = target[parent]
    target[key] = value
    bad = tmp_path / "rule.yaml"
    bad.write_text(yaml.safe_dump(rule))
    with pytest.raises(ValueError):
        load_rule(bad)


def test_the_check_command_writes_its_decision_and_says_whether_to_retrain(tmp_path, capsys):
    logs, base, out = tmp_path / "logs.json", tmp_path / "base.json", tmp_path / "decision.json"
    logs.write_text(json.dumps([{"jsonPayload": r} for r in window(seed=2, ratio_mean=0.5)]))
    monitor.main(["baseline", "--logs", str(_export(tmp_path, window())), "--out", str(base)])
    assert monitor.main(["check", "--logs", str(logs), "--baseline", str(base), "--out", str(out)]) == 0
    printed = capsys.readouterr().out
    assert "MONITOR_RESULT: BREACH" in printed and "RETRAIN: true" in printed
    assert json.loads(out.read_text())["retrain"] is True


def _export(tmp_path, rows):
    path = tmp_path / "baseline-logs.json"
    path.write_text(json.dumps([{"jsonPayload": r} for r in rows]))
    return path


# --------------------------------------------------------------------------- the retraining request

BREACH = {
    "result": "BREACH",
    "retrain": True,
    "model_config": MODEL,
    "model_reasons": ["runaway_rate 0.05 (10 of 200) rose more than 0.02 over the baseline's 0.0"],
}


def notes():
    sent: list[tuple[str, str]] = []
    return sent, lambda subject, body: sent.append((subject, body)) or True


def test_a_model_breach_emails_one_request_that_says_nothing_was_deployed(tmp_path):
    sent, notify = notes()
    outcome = request(BREACH, tmp_path / "state.json", RULE, notify)
    assert outcome["request"] == "sent"
    [(subject, body)] = sent
    assert subject == "retraining requested" and "Nothing has been retrained or deployed" in body
    assert "primer.speech.retrain" in body and "runaway_rate" in body


def test_a_lasting_breach_is_requested_once_per_cooldown(tmp_path):
    """F5: a daily check on a week-long breach sends one email, not seven."""
    sent, notify = notes()
    state, start = tmp_path / "state.json", datetime(2026, 12, 7, tzinfo=UTC)
    request(BREACH, state, RULE, notify, now=start)
    again = request(BREACH, state, RULE, notify, now=start + timedelta(days=3))
    assert again["request"] == "suppressed" and len(sent) == 1
    request(BREACH, state, RULE, notify, now=start + timedelta(days=8))
    assert len(sent) == 2


def test_a_request_that_could_not_be_emailed_is_tried_again_next_run(tmp_path):
    """The cooldown starts only once an email went out, so mail being off never silences a week."""
    state, start = tmp_path / "state.json", datetime(2026, 12, 7, tzinfo=UTC)
    assert request(BREACH, state, RULE, lambda s, b: False, now=start)["request"] == "logged"
    _, notify = notes()
    assert request(BREACH, state, RULE, notify, now=start + timedelta(days=1))["request"] == "sent"


@pytest.mark.parametrize(
    "decision",
    [
        {"result": "PASS", "retrain": False},
        {"result": "BREACH", "retrain": False, "operational_reasons": ["error_rate 1.0"]},
    ],
)
def test_no_request_without_a_model_reason(tmp_path, decision):
    sent, notify = notes()
    assert request(decision, tmp_path / "state.json", RULE, notify)["request"] == "none"
    assert sent == [] and not (tmp_path / "state.json").exists()


def test_the_request_command_prints_what_it_did(tmp_path, capsys):
    decision = tmp_path / "decision.json"
    decision.write_text(json.dumps(BREACH))
    _, notify = notes()
    args = ["request", "--decision", str(decision), "--state", str(tmp_path / "state.json")]
    assert monitor.main(args, notify=notify) == 0
    assert "RETRAIN_REQUEST: sent" in capsys.readouterr().out


# ------------------------------------------------------------------------------ the re-selection


class Script:
    """Stands in for train.py and register.py, recording what was run."""

    def __init__(self, tmp_path, selection, register=(0, "registered primer-speech version 2")):
        self.tmp_path, self.selection, self.register = tmp_path, selection, register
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
            return Step(*self.register)
        raise AssertionError(f"re-selection ran something it must not: {command}")

    def ran(self, module):
        return [c for c in self.commands if module in " ".join(c)]


BEST = {
    "selected": None,
    "best_available": "distil-small-en-guarded",
    "run_ids": {"distil-small-en-guarded": "run-9"},
}
SELECTED = {"selected": "whisper-small-en-guarded", "run_ids": {"whisper-small-en-guarded": "run-7"}}
REFUSAL = (1, "not registered, production unchanged: a gain of 0.01 is under 0.02")


def test_a_better_model_is_registered_and_the_deploy_is_left_to_a_person(tmp_path):
    script, (sent, notify) = Script(tmp_path, SELECTED), notes()
    verdict = retrain.retrain(tmp_path, run=script, notify=notify)
    assert verdict["outcome"] == "registered" and "deploy_asr.sh" in verdict["next"]
    assert script.ran("deploy") == [], "F7: re-selection never deploys"
    assert sent[-1][0] == "a better model is registered as candidate" and "Nothing is deployed" in sent[-1][1]
    assert verdict["emails"] == [{"subject": sent[-1][0], "sent": True}], "F13: the verdict shows the email"


def test_below_target_is_registered_only_when_a_person_allows_it(tmp_path):
    """F7: the default is off."""
    script, (_, notify) = Script(tmp_path, BEST), notes()
    assert retrain.retrain(tmp_path, run=script, notify=notify)["outcome"] == "rejected"
    assert script.ran("primer.speech.register") == []
    script = Script(tmp_path, BEST)
    assert retrain.retrain(tmp_path, allow_below_target=True, run=script, notify=notify)["outcome"] == "registered"
    assert "--allow-below-target" in script.ran("primer.speech.register")[0]


def test_reselection_always_rescores_production_whichever_model_it_is(tmp_path):
    """Re-review: after a promotion to another model, production must still be among the candidates."""
    script, (_, notify) = Script(tmp_path, SELECTED), notes()
    retrain.retrain(tmp_path, production="whisper-base-en", run=script, notify=notify)
    train = script.ran("primer.speech.train")[0]
    names = [train[i + 1] for i, a in enumerate(train) if a == "--only"]
    assert names[:2] == ["whisper-small-en", "whisper-base-en"] and len(names) == len(set(names))


def test_reselection_scores_the_same_clips_as_production(tmp_path):
    """F2: no --max-clips, so the evaluation config's own clip count is used."""
    script, (_, notify) = Script(tmp_path, SELECTED), notes()
    retrain.retrain(tmp_path, run=script, notify=notify)
    train = script.ran("primer.speech.train")[0]
    assert "--max-clips" not in train
    names = [train[i + 1] for i, a in enumerate(train) if a == "--only"]
    assert names[0] == "whisper-small-en" and set(retrain.CANDIDATES) <= set(names)


def test_a_model_that_is_not_better_keeps_production(tmp_path):
    script, (sent, notify) = Script(tmp_path, SELECTED, register=REFUSAL), notes()
    verdict = retrain.retrain(tmp_path, run=script, notify=notify)
    assert verdict["outcome"] == "rejected" and "0.02" in verdict["reason"]
    assert sent[-1][0] == "re-selection: production kept"


def test_a_register_crash_is_a_failure_not_a_decision(tmp_path):
    """F3: MLflow unreachable is not 'production kept'."""
    crash = (1, "Traceback (most recent call last):\nrequests.exceptions.ConnectionError: refused")
    script, (sent, notify) = Script(tmp_path, SELECTED, register=crash), notes()
    verdict = retrain.retrain(tmp_path, run=script, notify=notify)
    assert verdict["outcome"] == "failed" and sent[-1][0] == "re-selection failed"


def test_a_stale_selection_is_never_registered_when_training_dies(tmp_path):
    """F9: a same-day re-run whose train.py crashes must not reuse the last run's selection.json."""
    (tmp_path / "selection").mkdir()
    (tmp_path / "selection" / "selection.json").write_text(json.dumps(SELECTED))
    script, (_, notify) = Script(tmp_path, selection=None), notes()
    verdict = retrain.retrain(tmp_path, run=script, notify=notify)
    assert verdict["outcome"] == "failed" and script.ran("primer.speech.register") == []


def test_no_passing_candidate_keeps_production(tmp_path):
    script, (_, notify) = Script(tmp_path, {"selected": None, "best_available": None, "run_ids": {}}), notes()
    assert retrain.retrain(tmp_path, run=script, notify=notify)["outcome"] == "rejected"
    assert script.ran("primer.speech.register") == []
