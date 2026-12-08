"""The retraining loop's emails: the right event, the right facts, and never a failure."""

from __future__ import annotations

import json
import shlex
from pathlib import Path

import pytest

from primer.story import notify, record

VERDICT = {
    "decision": "keep",
    "reasons": ["target_word_inclusion gain +0.000 < 0.020"],
    "selection_passing": False,
    "candidate": {
        "model": "qwen2.5-1.5b-instruct",
        "temperature": 0.3,
        "max_new_tokens": 512,
        "metrics": {"target_word_inclusion": 0.2},
    },
    "production": {
        "model": "qwen2.5-1.5b-instruct",
        "temperature": 0.7,
        "max_new_tokens": 512,
        "metrics": {"target_word_inclusion": 0.2},
    },
    "measured_on": {"data_version": "v1.2"},
}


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
    notify.main(
        ["deployed", "--revision", "yip-story-00002", "--reason", "retrain", "--verdict", str(verdict)]
    )
    notify.main(["deploy-failed", "--revision", "yip-story-00003"])
    subjects = [s for s, _ in calls]
    assert subjects == [
        "yip-story retraining triggered",
        "yip-story retrain rejected, production kept",
        "yip-story deployed: yip-story-00002",
        "yip-story deploy failed, previous revision kept",
    ]
    assert "decay: success_rate" in calls[0][1]
    assert "gain +0.000" in calls[1][1] and "v1.2" in calls[1][1]
    assert "demo only" in calls[2][1]


def test_a_proposal_says_nothing_was_promoted_and_asks_for_approval():
    subject, body = notify.proposed({**VERDICT, "decision": "propose"}, "https://run")
    assert subject == "yip-story retrain proposal: approval needed"
    assert "nothing has been promoted" in body and "approve" in body and "https://run" in body
    assert "demo only" in body and "not passed the release gate" in body
    assert "retrained" not in body.lower(), "re-selection on CPU, not training (R-F3)"
    _, body = notify.proposed(
        {
            **VERDICT,
            "decision": "propose",
            "noise": {
                "lower_bound": 0.0412,
                "alpha": 0.016667,
                "family_alpha": 0.05,
                "comparisons": 3,
                "draws": 10000,
            },
        },
        "u",
    )
    assert "lower bound of the inclusion gain 0.0412 at alpha 0.016667" in body and "3 configurations" in body


def test_a_selection_passing_candidate_is_labelled_as_such_not_as_gate_passing():
    _, body = notify.proposed({**VERDICT, "selection_passing": True}, "u")
    assert notify.SELECTED_LABEL in body and "gate-passing)" not in body


# Not the real bucket or project, so a hardcoded one in the email cannot pass the tests.
RECORD = "gs://elsewhere-models/models/story/production.json"
PROJECT = "some-other-project"
RUN_URL = "https://github.com/o/r/actions/runs/123456"


def test_a_promotion_whose_record_failed_says_it_serves_and_how_to_record_it(monkeypatch, tmp_path):
    """rutvijsurti's #104-F5: not "production kept", which would be untrue. And #104-F17: the way to record
    it is primer.story.record with this run's revision, record and project, so the by-hand write gets the
    same serving and generation checks; never a plain copy to a hardcoded bucket."""
    calls = sent(monkeypatch)
    verdict = tmp_path / "verdict.json"
    verdict.write_text(json.dumps({**VERDICT, "decision": "propose"}))
    notify.main(["unrecorded", "--revision", "yip-story-00009", "--verdict", str(verdict),
                 "--record", RECORD, "--project", PROJECT, "--run-url", RUN_URL])
    subject, body = calls[0]
    assert subject == "yip-story deployed but NOT recorded: yip-story-00009"
    assert "serves 100% of traffic" in body and "kept" not in body
    assert "gcloud storage cp" not in body and "yip-models" not in body and "young-illustrators" not in body
    assert "gh run download 123456 --name story-retrain --dir work/retrain" in body
    command = next(line.strip() for line in body.splitlines() if "-m primer.story.record" in line)
    argv = shlex.split(command)
    assert argv[:3] == ["python", "-m", "primer.story.record"]
    args = record.build_parser().parse_args(argv[3:])  # the command record.py would actually run
    assert args.candidate == Path("work/retrain/candidate_record.json")  # where gh run download puts it
    assert (args.revision, args.uri, args.project) == ("yip-story-00009", RECORD, PROJECT)
    # The documented by-hand step the email points at exists.
    assert "If a promotion is NOT recorded" in (Path(record.__file__).parent / "DEPLOY.md").read_text()


@pytest.mark.parametrize("event", ["unrecorded", "record-skipped"])
def test_the_record_emails_refuse_to_guess_the_record(monkeypatch, event):
    sent(monkeypatch)
    with pytest.raises(SystemExit):
        notify.main([event, "--revision", "yip-story-00009", "--run-url", RUN_URL])


@pytest.mark.parametrize(("why", "phrase"), [("stale", "now serves yip-story-00011"),
                                            ("conflict", "kept changing while this run was writing")])
def test_a_refused_record_write_is_emailed_with_its_cause(monkeypatch, tmp_path, why, phrase):
    calls = sent(monkeypatch)
    verdict = tmp_path / "verdict.json"
    verdict.write_text(json.dumps(VERDICT), encoding="utf-8")
    notify.main(["record-skipped", "--revision", "yip-story-00009", "--serving", "yip-story-00011",
                 "--why", why, "--verdict", str(verdict), "--record", RECORD, "--project", PROJECT,
                 "--run-url", RUN_URL])
    subject, body = calls[0]
    assert subject == f"yip-story record NOT written ({why}): yip-story-00009"
    assert phrase in body and "left as is" in body and "Do not copy" in body
    assert f"gcloud storage cat {RECORD} --project {PROJECT}" in body and "yip-models" not in body


def test_a_smoke_failure_reason_replaces_the_verdict_reasons():
    _, body = notify.rejected(VERDICT, "u", why="canary failed the smoke test")
    assert "canary failed the smoke test" in body and "gain" not in body


def test_missing_files_still_send(monkeypatch, tmp_path):
    calls = sent(monkeypatch)
    assert notify.main(["rejected", "--verdict", str(tmp_path / "absent.json")]) == 0
    assert len(calls) == 1


def test_the_labels_match_retrain_which_notify_cannot_import():
    # notify.py runs with `pip install --no-deps`, so it keeps its own copies of retrain's labels.
    from primer.story import retrain

    assert (notify.LABEL, notify.SELECTED_LABEL) == (retrain.DEMO_LABEL, retrain.SELECTED_LABEL)


def test_the_proposed_event_is_a_cli_event(monkeypatch, tmp_path):
    calls = sent(monkeypatch)
    verdict = tmp_path / "verdict.json"
    verdict.write_text(json.dumps({**VERDICT, "decision": "propose"}))
    notify.main(["proposed", "--verdict", str(verdict), "--run-url", "u"])
    assert calls[0][0] == "yip-story retrain proposal: approval needed"
