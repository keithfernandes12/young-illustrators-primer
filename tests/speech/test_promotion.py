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
PROMOTION = {"min_wer_gain": 0.02, "max_f1_drop": 0.01, "max_runaway_rise": 0.004, "max_gap_widen": 0.02}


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
    assert set(config["promotion"]) == {"min_wer_gain", "max_f1_drop", "max_runaway_rise", "max_gap_widen"}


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
        (PROD | {"asr_wer": 0.30, "asr_runaway_rate": 0.006}, "runaway"),
        (PROD | {"asr_wer": 0.30, "gap/age_band/asr_wer": 0.40}, "wider"),
    ],
)
def test_a_candidate_that_is_not_better_keeps_production(candidate, reason):
    assert reason in (beats_production(candidate, PROD, PROMOTION) or "")


def test_a_clearly_better_candidate_beats_production_and_missing_figures_are_not_compared():
    assert beats_production(PROD | {"asr_wer": 0.30}, PROD, PROMOTION) is None
    assert beats_production({"asr_wer": 0.30}, {"asr_wer": 0.335}, PROMOTION) is None


def test_noise_sized_changes_in_runaways_and_the_age_gap_do_not_block_a_better_model():
    """One extra runaway clip in 500 (0.002) or a gap 0.001 wider is sampling, not a worse model (F9)."""
    nearly = PROD | {"asr_wer": 0.30, "asr_runaway_rate": 0.002, "gap/age_band/asr_wer": 0.366}
    assert beats_production(nearly, PROD, PROMOTION) is None


# ---------------------------------------------------------- register.main against a fake client


class MlflowException(Exception):
    def __init__(self, message, error_code="INTERNAL_ERROR"):
        super().__init__(message)
        self.error_code = error_code


def run_record(run_id, metrics, tags, params=None):
    info = types.SimpleNamespace(
        run_id=run_id, experiment_id="7", artifact_uri=f"gs://bucket/7/{run_id}/artifacts"
    )
    return types.SimpleNamespace(
        info=info,
        data=types.SimpleNamespace(metrics=dict(metrics), tags=dict(tags), params=dict(params or {})),
    )


class FakeClient:
    """The registry and tracking calls register.py makes, in memory."""

    def __init__(self, config_path):
        self.config_path = config_path
        self.runs: dict[str, types.SimpleNamespace] = {}
        self.versions: dict[str, types.SimpleNamespace] = {}
        self.aliases: dict[str, str] = {}
        self.run_tags: dict[str, dict] = {}
        self.dicts: dict[str, dict] = {}
        self.alias_error: MlflowException | None = None
        self.models: set[str] = set()
        self.sources: list[str] = []

    def add_run(self, run_id, metrics, params=None, **tags):
        self.runs[run_id] = run_record(run_id, metrics, {"stage": "speech"} | tags, params)

    def add_version(self, version, run_id, alias=None, **tags):
        self.versions[version] = types.SimpleNamespace(version=version, run_id=run_id, tags=dict(tags))
        if alias:
            self.aliases[alias] = version

    def get_run(self, run_id):
        return self.runs[run_id]

    def download_artifacts(self, run_id, path):
        return str(self.config_path)

    def get_model_version_by_alias(self, name, alias):
        if self.alias_error is not None:
            raise self.alias_error
        if alias not in self.aliases:
            raise MlflowException(f"Registered model alias {alias} not found.", "INVALID_PARAMETER_VALUE")
        return self.versions[self.aliases[alias]]

    def get_model_version(self, name, version):
        return self.versions[version]

    def search_runs(self, experiment_ids, filter_string, max_results):
        wanted = dict(part.split(" = ") for part in filter_string.replace("tags.", "").split(" and "))
        wanted = {k: v.strip("'") for k, v in wanted.items()}
        return [r for r in self.runs.values() if all(r.data.tags.get(k) == v for k, v in wanted.items())]

    def set_model_version_tag(self, name, version, key, value):
        self.versions.setdefault(version, types.SimpleNamespace(version=version, run_id=None, tags={}))
        self.versions[version].tags[key] = value

    def create_registered_model(self, name):
        if name in self.models:
            raise MlflowException(
                f"Registered Model (name={name}) already exists.", "RESOURCE_ALREADY_EXISTS"
            )
        self.models.add(name)

    def create_model_version(self, name, source, run_id):
        assert name in self.models, "a version needs its registered model first"
        self.sources.append(source)
        number = str(len(self.versions) + 1)
        self.versions[number] = types.SimpleNamespace(version=number, run_id=run_id, tags={})
        return types.SimpleNamespace(version=number)

    def set_registered_model_alias(self, name, alias, version):
        self.aliases[alias] = version

    def log_dict(self, run_id, data, path):
        self.dicts[f"{run_id}/{path}"] = data

    def set_tag(self, run_id, key, value):
        self.run_tags.setdefault(run_id, {})[key] = value


@pytest.fixture
def fake(monkeypatch, tmp_path):
    config = tmp_path / "recognizer.json"
    config.write_text(json.dumps({"revision": "a1b2c3d"}), encoding="utf-8")
    client = FakeClient(config)
    registered = client.sources
    mlflow = types.ModuleType("mlflow")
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


SAME = {"data_version": "hf:so762@abc/test", "scoring_sha256": "new-code"}
CANDIDATE_TAGS = {"best_available": "true", "batch": "b2", **SAME}


def test_register_records_a_demo_version_with_its_config_hash_and_verdict(fake):
    client, registered = fake
    client.add_run("new", PROD, **CANDIDATE_TAGS)
    assert register.main(["--run-id", "new", "--allow-below-target"]) == 0
    assert registered == ["gs://bucket/7/new/artifacts/recognizer.json"]
    assert client.aliases == {"candidate": "1"}
    assert client.versions["1"].tags["gate_passing"] == "false"
    assert client.versions["1"].tags["model_config_sha256"] == register.config_sha256(client.config_path)
    assert client.versions["1"].tags["alias.candidate.by"]
    assert client.dicts["new/promotion/verdict.json"]["result"] == "registered"


def test_a_version_is_added_to_a_model_that_already_exists(fake):
    """The registered model is created once; later versions must not fail on "already exists"."""
    client, registered = fake
    client.models.add("primer-speech")
    client.add_run("new", PROD, **CANDIDATE_TAGS)
    assert register.main(["--run-id", "new", "--allow-below-target"]) == 0
    assert registered == ["gs://bucket/7/new/artifacts/recognizer.json"]
    assert client.versions["1"].run_id == "new"


def test_a_registry_error_other_than_already_exists_stops_registration(fake, monkeypatch):
    client, registered = fake
    client.add_run("new", PROD, **CANDIDATE_TAGS)

    def refuse(name):
        raise MlflowException("permission denied", "PERMISSION_DENIED")

    monkeypatch.setattr(client, "create_registered_model", refuse)
    with pytest.raises(MlflowException, match="permission denied"):
        register.main(["--run-id", "new", "--allow-below-target"])
    assert registered == [] and client.aliases == {}


def test_a_candidate_that_is_not_better_is_refused_and_the_refusal_is_recorded(fake):
    client, registered = fake
    client.add_run("old", PROD, **SAME)
    client.add_version("1", "old", alias="production", model_config_sha256="cfg-old")
    client.add_run("new", PROD | {"asr_wer": 0.33}, **CANDIDATE_TAGS)
    assert register.main(["--run-id", "new", "--allow-below-target"]) == 1
    assert registered == [] and client.aliases == {"production": "1"}
    assert client.run_tags["new"]["promotion.result"] == "refused"
    assert client.run_tags["new"]["promotion.compared_with"] == "old"


def test_production_rescored_by_newer_code_cannot_beat_itself(fake):
    """F3: the digit fix moved the same model's WER from 0.335 to 0.291; that is not an improvement."""
    client, registered = fake
    client.add_run("old", PROD, data_version=SAME["data_version"], scoring_sha256="old-code")
    client.add_version("1", "old", alias="production", model_config_sha256="cfg-distil")
    client.add_run(
        "rescored", PROD | {"asr_wer": 0.291}, **CANDIDATE_TAGS, model_config_sha256="cfg-distil-pinned"
    )
    assert register.main(["--run-id", "rescored", "--allow-below-target"]) == 1
    assert registered == []
    assert "other data or code" in client.dicts["rescored/promotion/verdict.json"]["reason"]


def test_a_candidate_is_compared_with_production_re_measured_in_the_same_batch(fake):
    client, _ = fake
    client.add_run("old", PROD, data_version=SAME["data_version"], scoring_sha256="old-code")
    client.add_version("1", "old", alias="production", model_config_sha256="cfg-distil")
    client.add_run("again", PROD | {"asr_wer": 0.291}, batch="b2", model_config_sha256="cfg-distil", **SAME)
    client.add_run("new", PROD | {"asr_wer": 0.25}, **CANDIDATE_TAGS)
    assert register.main(["--run-id", "new", "--allow-below-target"]) == 0
    assert client.run_tags["new"]["promotion.compared_with"] == "again"


def test_production_scored_on_fewer_clips_under_the_same_tags_is_not_compared(fake):
    """#112-F11: data_version leaves out max_clips, misread_rate and seed, so equal tags are not enough."""
    client, registered = fake
    client.add_run("old", PROD | {"asr_clips": 500}, params={"data.split": "test"}, **SAME)
    client.add_version("1", "old", alias="production", model_config_sha256="cfg-old")
    client.add_run(
        "small",
        PROD | {"asr_wer": 0.30, "asr_clips": 50},
        params={"data.split": "test", "data.max_clips": "50"},
        **CANDIDATE_TAGS,
    )
    assert register.main(["--run-id", "small", "--allow-below-target"]) == 1
    assert registered == []
    assert "other data or code" in client.dicts["small/promotion/verdict.json"]["reason"]


def test_a_failed_registration_is_recorded_as_failed_not_registered(fake, monkeypatch):
    """#112-F12: the verdict said "registered" before the version existed."""
    client, _ = fake
    client.add_run("new", PROD, **CANDIDATE_TAGS)

    def refuse(name):
        raise MlflowException("permission denied", "PERMISSION_DENIED")

    monkeypatch.setattr(client, "create_registered_model", refuse)
    with pytest.raises(MlflowException, match="permission denied"):
        register.main(["--run-id", "new", "--allow-below-target"])
    verdict = client.dicts["new/promotion/verdict.json"]
    assert verdict["result"] == "failed" and verdict["version"] is None
    assert "permission denied" in verdict["reason"]
    assert client.run_tags["new"]["promotion.result"] == "failed"


def test_a_registry_error_is_not_mistaken_for_an_empty_production(fake):
    """F5: only "no model" or "no such alias" mean nothing is in production."""
    client, registered = fake
    client.add_run("new", PROD, **CANDIDATE_TAGS)
    client.alias_error = MlflowException("caller lacks permission", "PERMISSION_DENIED")
    with pytest.raises(MlflowException):
        register.main(["--run-id", "new", "--allow-below-target", "--alias", "production", "--confirm"])
    assert registered == []


def test_promoting_keeps_the_old_production_on_rollback_and_rollback_swaps_back(fake):
    """F4: one level of rollback, without a comparison the older model would always fail."""
    client, _ = fake
    client.add_run("old", PROD | {"asr_wer": 0.40}, **SAME)
    client.add_version("1", "old", alias="production", model_config_sha256="cfg-old")
    client.add_run("new", PROD | {"asr_wer": 0.30}, **CANDIDATE_TAGS)
    assert (
        register.main(["--run-id", "new", "--allow-below-target", "--alias", "production", "--confirm"]) == 0
    )
    assert client.aliases == {"production": "2", "rollback": "1"}
    assert register.main(["--rollback", "--confirm"]) == 0
    assert client.aliases == {"production": "1", "rollback": "2"}


def test_rollback_needs_confirmation_and_a_version_to_go_back_to(fake):
    with pytest.raises(SystemExit):
        register.main(["--rollback"])
    assert register.main(["--rollback", "--confirm"]) == 1


def test_promote_points_production_at_the_deployed_version_and_keeps_the_old_one(fake):
    """#114-F9: after promote.sh moves traffic, the registry must name the version that now serves."""
    client, registered = fake
    client.add_version("1", "old", alias="production")
    client.add_version("2", "new", alias="candidate")
    with pytest.raises(SystemExit):
        register.main(["--promote", "2"])
    assert register.main(["--promote", "2", "--confirm"]) == 0
    assert client.aliases == {"production": "2", "rollback": "1", "candidate": "2"}
    assert client.versions["2"].tags["alias.production.by"]
    assert registered == [], "promoting moves an alias; it never registers a new version"
    # Promoting a production redeploy (a code change) names the same version: a no-op, not a failure.
    assert register.main(["--promote", "2", "--confirm"]) == 0
    assert client.aliases == {"production": "2", "rollback": "1", "candidate": "2"}, "rollback kept"


def test_the_first_promote_has_no_rollback_to_keep(fake):
    client, _ = fake
    client.add_version("1", "only", alias="candidate")
    assert register.main(["--promote", "1", "--confirm"]) == 0
    assert client.aliases == {"candidate": "1", "production": "1"}


def test_gate_passing_follows_the_fixed_target_not_the_cli_override(fake):
    """F8: --max-wer 0.3 lets a 0.291 run register, but it still did not meet 0.25."""
    client, _ = fake
    client.add_run("new", PROD | {"asr_wer": 0.291}, selected="true", **SAME)
    assert register.main(["--run-id", "new", "--max-wer", "0.3"]) == 0
    assert client.versions["1"].tags["gate_passing"] == "false"
