"""Stage 6 monitoring (KAN-198): decay, drift, input shift, the recalibration request and notification.

Book records are built from fixed numbers; no network, no bucket, and no email leaves the test.
"""

import json

import numpy as np
import pytest

from primer.illustration.consistency import ConsistencyScorer, FakeEmbedder
from primer.illustration.consistency import monitor as mon

POLICY = {"min_samples": 30, "max_mean_drop": 0.03, "max_pass_rate_drop": 0.10, "ks_alpha": 0.01,
          "max_unjudged_share_rise": 0.20}


def records(scores, threshold=None, unjudged=0):
    rows = [{"score": float(s), "judged": True,
             "consistent": None if threshold is None else bool(s >= threshold), "pages": 4} for s in scores]
    rows += [{"score": 0.0, "judged": False, "consistent": None, "pages": 4}] * unjudged
    return rows


def normal(mean, spread=0.02, n=200, seed=0):
    return np.clip(np.random.default_rng(seed).normal(mean, spread, n), 0, 1)


def test_the_same_distribution_passes():
    decision = mon.assess(records(normal(0.9, seed=1)), records(normal(0.9, seed=1)[::-1]), POLICY)
    assert decision["status"] == "PASS"
    assert decision["recalibration_requested"] is False and decision["recalibration"] is None


def test_a_falling_mean_is_decay_and_requests_recalibration():
    decision = mon.assess(records(normal(0.90)), records(normal(0.85, seed=3)), POLICY)
    assert decision["status"] == "BREACH"
    assert decision["breaches"]["mean_score_drop"] == pytest.approx(0.05, abs=0.01)
    assert decision["recalibration_requested"] is True
    assert any("experiment" in step for step in decision["recalibration"]["steps"])
    assert any("register" in step for step in decision["recalibration"]["steps"])
    assert "pretrained" in decision["recalibration"]["why"]


def test_a_wider_spread_with_the_same_mean_is_drift():
    decision = mon.assess(records(normal(0.9, 0.01)), records(normal(0.9, 0.06, seed=4)), POLICY)
    assert "mean_score_drop" not in decision["breaches"]
    assert "score_distribution_drift" in decision["breaches"]
    assert decision["status"] == "BREACH"


def test_a_falling_pass_rate_is_decay_once_a_threshold_exists():
    base, seen = normal(0.92, 0.02), normal(0.905, 0.02, seed=5)
    policy = POLICY | {"max_mean_drop": 1.0, "ks_alpha": 1e-12}  # isolate the pass-rate rule
    decision = mon.assess(records(base, threshold=0.91), records(seen, threshold=0.91), policy)
    assert decision["breaches"].keys() == {"pass_rate_drop"}
    assert decision["pass_rate"]["baseline"] > decision["pass_rate"]["observed"]


def test_too_few_judged_books_concludes_nothing():
    decision = mon.assess(records(normal(0.9, n=10)), records(normal(0.5, n=10)), POLICY)
    assert decision["status"] == "INSUFFICIENT_DATA"
    assert decision["recalibration_requested"] is False


def test_more_unjudged_books_is_reported_but_never_triggers_recalibration():
    """A rise in books without an approved reference is an upstream change, not scorer decay."""
    decision = mon.assess(
        records(normal(0.9, seed=6)), records(normal(0.9, seed=6)[::-1], unjudged=200), POLICY
    )
    assert decision["input_shift"] is True
    assert decision["status"] == "PASS"
    assert decision["recalibration_requested"] is False


def test_unjudged_books_do_not_drag_the_judged_mean_down():
    decision = mon.assess(
        records(normal(0.9, seed=8)), records(normal(0.9, seed=8)[::-1], unjudged=150), POLICY
    )
    assert "mean_score_drop" not in decision["breaches"]
    assert decision["judged_books"]["observed"] == 200


def test_book_record_carries_numbers_only_and_marks_unjudged_books():
    scorer = ConsistencyScorer(FakeEmbedder(), threshold=0.5)
    judged = mon.book_record(scorer.score([b"\x01\x02" * 10], [b"\x01\x02" * 10, b"\x09" * 20]))
    unjudged = mon.book_record(scorer.score([], [b"\x01", b"\x02"]))
    assert judged["judged"] is True and judged["consistent"] is not None
    assert (unjudged["judged"], unjudged["consistent"], unjudged["score"]) == (False, None, 0.0)
    for record in (judged, unjudged):
        assert set(record) == {"score", "judged", "consistent", "pages", "weakest_identity"}
        assert all(value is None or isinstance(value, bool | int | float | str) for value in record.values())
    assert judged["weakest_identity"] == min(
        scorer.score([b"\x01\x02" * 10], [b"\x01\x02" * 10, b"\x09" * 20]).identity
    )


def test_an_unjudged_result_has_no_verdict_even_with_a_threshold():
    result = ConsistencyScorer(FakeEmbedder(), threshold=0.5).score([], [b"\x01"])
    assert result.judged is False and result.consistent is None


def test_rows_reads_a_cloud_logging_export_and_skips_other_records():
    export = [{"jsonPayload": {"message": mon.RECORD_MESSAGE, **record}} for record in records([0.9, 0.8])]
    export.append({"jsonPayload": {"message": "page quality", "sketch_lift": 0.4}})
    assert [row["score"] for row in mon.rows(export)] == [0.9, 0.8]
    assert mon.rows(records([0.7])) == records([0.7])


def test_shipped_policy_loads_and_a_bad_one_is_refused(tmp_path):
    assert set(mon.load_policy()) >= set(POLICY)
    bad = tmp_path / "bad.yaml"
    bad.write_text("min_samples: 30\nmax_mean_drop: 0\nmax_pass_rate_drop: 0.1\nks_alpha: 0.01\n"
                   "max_unjudged_share_rise: 0.2\n", encoding="utf-8")
    with pytest.raises(ValueError, match="max_mean_drop"):
        mon.load_policy(bad)
    bad.write_text("min_samples: 30\n", encoding="utf-8")
    with pytest.raises(ValueError, match="missing"):
        mon.load_policy(bad)


def test_a_non_finite_score_is_refused():
    with pytest.raises(ValueError, match="non-finite"):
        mon.assess(records([float("nan")] * 40), records([0.9] * 40), POLICY)


def test_notification_names_the_breach_and_the_steps():
    decision = mon.assess(records(normal(0.90)), records(normal(0.80, seed=10)), POLICY)
    subject, body = mon.notification(decision)
    assert subject == "stage 6 consistency monitoring: BREACH"
    assert "mean_score_drop" in body and "Recalibration requested" in body
    assert mon.RECALIBRATION_STEPS[0] in body


@pytest.mark.parametrize(("observed_mean", "code", "status"), [(0.9, 0, "PASS"), (0.8, 1, "BREACH")])
def test_cli_writes_the_decision_exits_by_status_and_notifies_on_request(tmp_path, monkeypatch, observed_mean,
                                                                        code, status):
    sent = []
    from primer.data import alerts

    monkeypatch.setattr(
        alerts, "send_alert", lambda subject, body, config=None: sent.append((subject, body)) or True
    )
    (tmp_path / "base.json").write_text(json.dumps(records(normal(0.9, seed=11))), encoding="utf-8")
    (tmp_path / "seen.json").write_text(json.dumps(records(normal(observed_mean, seed=12))), encoding="utf-8")
    out = tmp_path / "out" / "decision.json"
    argv = [
        "--baseline",
        str(tmp_path / "base.json"),
        "--observed",
        str(tmp_path / "seen.json"),
        "--out",
        str(out),
        "--notify",
    ]
    assert mon.main(argv) == code
    assert json.loads(out.read_text(encoding="utf-8"))["status"] == status
    assert len(sent) == 1 and status in sent[0][0]


# ------------------------------------------------------------------ #111 review (F1): records that can be
# logged


def test_a_book_record_can_be_logged_through_a_real_logger(caplog):
    """#111-F1: `message` in `extra=` raises KeyError inside logging. The record must not carry one."""
    import logging

    logger = logging.getLogger("test.consistency.book")
    result = ConsistencyScorer(FakeEmbedder(), threshold=0.5).score([b"\x01" * 8], [b"\x01" * 8])
    with caplog.at_level(logging.INFO, logger=logger.name):
        logger.info(mon.RECORD_MESSAGE, extra=mon.book_record(result))
    assert caplog.records[0].score == result.score


def test_log_line_is_json_that_the_monitor_reads_back_from_an_export():
    result = ConsistencyScorer(FakeEmbedder(), threshold=0.5).score([b"\x01" * 8], [b"\x01" * 8, b"\x02" * 8])
    payload = json.loads(mon.log_line(result))
    assert payload["message"] == mon.RECORD_MESSAGE
    assert mon.rows([{"jsonPayload": payload}]) == [mon.book_record(result)]


def test_log_book_writes_one_line_and_never_raises(capsys):
    result = ConsistencyScorer(FakeEmbedder()).score([], [b"\x01"])
    mon.log_book(result)
    lines = capsys.readouterr().out.splitlines()
    assert len(lines) == 1 and json.loads(lines[0])["judged"] is False

    class Broken:
        def write(self, text):
            raise OSError("stdout closed")

        def flush(self):
            pass

    mon.log_book(result, stream=Broken())  # a monitoring record must not fail the book


def test_an_unjudged_book_names_no_weakest_page():
    """Adit's #110 review: all-zero identity means nothing was scored, so page 0 is not 'the weakest'."""
    result = ConsistencyScorer(FakeEmbedder(), threshold=0.5).score([], [b"\x01", b"\x02", b"\x03"])
    assert result.judged is False
    assert result.weakest_page is None
    assert mon.book_record(result)["weakest_identity"] is None
    judged = ConsistencyScorer(FakeEmbedder()).score([b"\x01\x02" * 10], [b"\x01\x02" * 10, b"\x09" * 20])
    assert judged.weakest_page == 1 and mon.book_record(judged)["weakest_identity"] is not None
