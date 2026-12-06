"""The retraining loop's emails: the right event, the right facts, and never a failure."""

from __future__ import annotations

import json

from primer.story import notify

VERDICT = {"decision": "keep", "reasons": ["target_word_inclusion gain +0.000 < 0.020"], "gate_passing": False,
           "candidate": {"model": "qwen2.5-1.5b-instruct", "temperature": 0.3, "max_new_tokens": 512,
                         "metrics": {"target_word_inclusion": 0.2}},
           "production": {"model": "qwen2.5-1.5b-instruct", "temperature": 0.7, "max_new_tokens": 512,
                          "metrics": {"target_word_inclusion": 0.2}},
           "measured_on": {"data_version": "v1.2"}}


def sent(monkeypatch) -> list[tuple[str, str]]:
    calls: list[tuple[str, str]] = []
    monkeypatch.setattr(notify, "send_alert", lambda subject, body: calls.append((subject, body)) or True)
    return calls


def test_each_event_sends_one_email_with_its_facts(monkeypatch, tmp_path):
    calls = sent(monkeypatch)
    verdict = tmp_path / "verdict.json"
    verdict.write_text(json.dumps(VERDICT))
    decision = tmp_path / "decision.json"
    decision.write_text(json.dumps({"status": "retrain", "n_requests": 40, "window_days": 7,
                                    "reasons": ["decay: success_rate 0.00 < production 0.20 - 0.10"]}))
    notify.main(["triggered", "--decision", str(decision), "--run-url", "u"])
    notify.main(["rejected", "--verdict", str(verdict)])
    notify.main(["deployed", "--revision", "yip-story-00002", "--reason", "retrain", "--verdict", str(verdict)])
    notify.main(["deploy-failed", "--revision", "yip-story-00003"])
    subjects = [s for s, _ in calls]
    assert subjects == ["yip-story retraining triggered", "yip-story retrain rejected, production kept",
                        "yip-story deployed: yip-story-00002", "yip-story deploy failed, previous revision kept"]
    assert "decay: success_rate" in calls[0][1]
    assert "gain +0.000" in calls[1][1] and "v1.2" in calls[1][1]
    assert "demo only" in calls[2][1]


def test_a_smoke_failure_reason_replaces_the_verdict_reasons():
    _, body = notify.rejected(VERDICT, "u", why="canary failed the smoke test")
    assert "canary failed the smoke test" in body and "gain" not in body


def test_missing_files_still_send(monkeypatch, tmp_path):
    calls = sent(monkeypatch)
    assert notify.main(["rejected", "--verdict", str(tmp_path / "absent.json")]) == 0
    assert len(calls) == 1
