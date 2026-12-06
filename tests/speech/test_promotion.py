"""Bias-aware selection and the champion-vs-candidate check (KAN-145): deploy only if better.

Selection and the promotion rule are plain functions; `register.main` runs against a fake MLflow client.
"""

from __future__ import annotations

import json
import sys
import types

import pytest

from primer.speech import register
from primer.speech.evaluate import CONFIG, load_config
from primer.speech.register import beats_production, refusal
from primer.speech.slices import plot_slices
from primer.speech.train import select_best

RULE = {
    "max_wer": 0.25,
    "max_rtf": 0.5,
    "rank_by": "asr_misread_f1",
    "gap_key": "age_band",
    "max_slice_gap": 0.5,
}
PROMOTION = {"min_wer_gain": 0.02, "max_f1_drop": 0.01}


def ages(child: float, adult: float, n: int = 200) -> list[dict]:
    return [
        {"key": "age_band", "value": "6-8", "n": n, "metrics": {"asr_wer": child}},
        {"key": "age_band", "value": "adult", "n": n, "metrics": {"asr_wer": adult}},
    ]


# ---------------------------------------------------------------------------------- selection


def test_a_candidate_that_is_far_worse_for_children_is_rejected_however_good_on_average():
    results = {
        "fair": {"asr_wer": 0.20, "asr_rtf": 0.1, "asr_misread_f1": 0.5},
        "unfair": {"asr_wer": 0.15, "asr_rtf": 0.1, "asr_misread_f1": 0.9},
    }
    choice = select_best(results, RULE, {"fair": ages(0.3, 0.1), "unfair": ages(0.8, 0.1)})
    assert choice["selected"] == "fair"
    assert "gap" in choice["rejected"]["unfair"]
    assert choice["slice_gaps"]["unfair"] == pytest.approx(0.7)


def test_a_gap_that_cannot_be_judged_does_not_disqualify():
    results = {"small": {"asr_wer": 0.2, "asr_rtf": 0.1, "asr_misread_f1": 0.5}}
    choice = select_best(results, RULE, {"small": ages(0.9, 0.1, n=10)})
    assert choice["selected"] == "small"
    assert choice["slice_gaps"]["small"] is None


def test_best_available_is_named_only_when_nothing_meets_the_target():
    results = {
        "close": {"asr_wer": 0.33, "asr_rtf": 0.1, "asr_misread_f1": 0.5},
        "far": {"asr_wer": 0.47, "asr_rtf": 0.1, "asr_misread_f1": 0.5},
        "slow": {"asr_wer": 0.30, "asr_rtf": 2.0, "asr_misread_f1": 0.9},
    }
    choice = select_best(results, RULE, {})
    assert choice["selected"] is None
    assert choice["best_available"] == "close", "failing only the WER target, then ranked; never the slow one"

    results["good"] = {"asr_wer": 0.2, "asr_rtf": 0.1, "asr_misread_f1": 0.5}
    assert select_best(results, RULE, {})["best_available"] is None


def test_the_config_carries_the_bias_filter_and_the_promotion_rule():
    config = load_config(CONFIG)
    assert config["selection"]["max_slice_gap"] > 0
    assert set(config["promotion"]) == {"min_wer_gain", "max_f1_drop"}


def test_the_slice_chart_is_skipped_when_no_slice_has_the_metric(tmp_path):
    assert plot_slices([], tmp_path / "x.png") is False
    drawn = plot_slices(ages(0.5, 0.2), tmp_path / "bias.png")
    assert drawn == (tmp_path / "bias.png").exists()


# ------------------------------------------------------------------------------- registration

SPEECH = {"stage": "speech"}


def test_a_best_available_run_registers_only_when_a_person_allows_it():
    tags = SPEECH | {"best_available": "true"}
    assert "allow-below-target" in refusal(tags, {"asr_wer": 0.33}, revision="abc")
    assert refusal(tags, {"asr_wer": 0.33}, revision="abc", allow_below_target=True) is None
    assert "not selected" in refusal(SPEECH, {"asr_wer": 0.33}, revision="abc", allow_below_target=True)


def test_a_selected_run_on_target_still_registers():
    assert refusal(SPEECH | {"selected": "true"}, {"asr_wer": 0.2}, revision="abc") is None


PROD = {"asr_wer": 0.335, "asr_misread_f1": 0.51, "asr_runaway_rate": 0.0, "gap/age_band/asr_wer": 0.365}


@pytest.mark.parametrize(
    ("candidate", "reason"),
    [
        (PROD | {"asr_wer": 0.325}, "gain"),
        (PROD | {"asr_wer": 0.30, "asr_misread_f1": 0.49}, "drops"),
        (PROD | {"asr_wer": 0.30, "asr_runaway_rate": 0.01}, "runaway"),
        (PROD | {"asr_wer": 0.30, "gap/age_band/asr_wer": 0.40}, "wider"),
    ],
)
def test_a_candidate_that_is_not_better_keeps_production(candidate, reason):
    assert reason in (beats_production(candidate, PROD, PROMOTION) or "")


def test_a_clearly_better_candidate_beats_production_and_missing_figures_are_not_compared():
    assert beats_production(PROD | {"asr_wer": 0.30}, PROD, PROMOTION) is None
    assert beats_production({"asr_wer": 0.30}, {"asr_wer": 0.335}, PROMOTION) is None


# ---------------------------------------------------------- register.main against a fake client


class FakeClient:
    def __init__(self, runs, production_run=None):
        self.runs, self.production_run = runs, production_run
        self.tags, self.aliases = {}, {}

    def get_run(self, run_id):
        metrics, tags = self.runs[run_id]
        return types.SimpleNamespace(data=types.SimpleNamespace(metrics=metrics, tags=tags))

    def download_artifacts(self, run_id, path):
        return str(self.config_path)

    def get_model_version_by_alias(self, name, alias):
        if self.production_run is None:
            raise MlflowException("no alias")
        return types.SimpleNamespace(run_id=self.production_run)

    def set_model_version_tag(self, name, version, key, value):
        self.tags[key] = value

    def set_registered_model_alias(self, name, alias, version):
        self.aliases[alias] = version


class MlflowException(Exception):
    pass


@pytest.fixture
def fake(monkeypatch, tmp_path):
    client = FakeClient({})
    client.config_path = tmp_path / "recognizer.json"
    client.config_path.write_text(json.dumps({"revision": "a1b2c3d"}), encoding="utf-8")
    registered = []
    mlflow = types.ModuleType("mlflow")
    mlflow.register_model = lambda uri, name: registered.append(uri) or types.SimpleNamespace(version="7")
    tracking = types.ModuleType("mlflow.tracking")
    tracking.MlflowClient = lambda: client
    exceptions = types.ModuleType("mlflow.exceptions")
    exceptions.MlflowException = MlflowException
    for name, module in (
        ("mlflow", mlflow),
        ("mlflow.tracking", tracking),
        ("mlflow.exceptions", exceptions),
    ):
        monkeypatch.setitem(sys.modules, name, module)
    return client, registered


CANDIDATE_TAGS = SPEECH | {"best_available": "true"}


def test_register_refuses_and_registers_nothing_when_the_candidate_is_not_better(fake):
    client, registered = fake
    client.runs = {"new": (PROD | {"asr_wer": 0.33}, CANDIDATE_TAGS), "old": (PROD, SPEECH)}
    client.production_run = "old"
    assert register.main(["--run-id", "new", "--allow-below-target"]) == 1
    assert registered == [] and client.aliases == {}


def test_register_records_a_demo_version_with_its_config_hash(fake):
    client, registered = fake
    client.runs = {"new": (PROD, CANDIDATE_TAGS)}
    assert register.main(["--run-id", "new", "--allow-below-target"]) == 0
    assert registered == ["runs:/new/recognizer.json"]
    assert client.aliases == {"candidate": "7"}
    assert client.tags["gate_passing"] == "false"
    assert client.tags["model_config_sha256"] == register.config_sha256(client.config_path)
