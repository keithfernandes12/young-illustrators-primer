"""The speech stage's MLflow logging (KAN-128): one test per gap, each failing if its fix is reverted.

A fake ``mlflow`` in ``sys.modules`` records what would reach the server. No server, no network.
"""

from __future__ import annotations

import sys
import types
from pathlib import Path

import pytest

from primer._conventions import REQUIRED_TAGS
from primer.speech import train
from primer.speech.train import log_run, run_metrics, run_tags, slice_metric_name

CANDIDATE = {"name": "c", "family": "whisper", "checkpoint": "openai/whisper-small.en"}
DATA = {"dataset": "speechocean762", "split": "test"}


def result(**overrides):
    base = {
        "stage": "speech",
        "data_version": "hf:mispeech/speechocean762@main/test",
        "git_sha": "abc1234",
        "git_dirty": False,
        "overall": {"asr_wer": 0.3, "asr_clips": 10},
        "baseline": {"asr_wer": 0.4},
        "slices": [],
    }
    return base | overrides


class FakeMlflow(types.ModuleType):
    def __init__(self) -> None:
        super().__init__("mlflow")
        self.calls: list[tuple[str, object]] = []

    def set_experiment(self, name):
        self.calls.append(("set_experiment", name))

    def start_run(self, run_name=None, tags=None):
        self.calls.append(("start_run", tags))
        fake = self

        class Run:
            info = types.SimpleNamespace(run_id="run-1")

            def __enter__(self):
                return self

            def __exit__(self, *exc):
                fake.calls.append(("end_run", None))
                return False

        return Run()

    def log_params(self, params):
        self.calls.append(("log_params", params))

    def log_metrics(self, metrics):
        self.calls.append(("log_metrics", metrics))

    def log_artifacts(self, path):
        self.calls.append(("log_artifacts", path))

    def logged(self, kind):
        return [value for name, value in self.calls if name == kind]


@pytest.fixture
def fake_mlflow(monkeypatch):
    fake = FakeMlflow()
    monkeypatch.setitem(sys.modules, "mlflow", fake)
    return fake


def test_a_malformed_result_opens_no_run(fake_mlflow, tmp_path):
    """Gap 1: everything is built first, so a bad file leaves no half-logged run on the server.

    The break is in a slice, which the old code only read after `start_run`; a missing top-level key
    was read before it there too, so it would not have shown the fix (review of #112, F1).
    """
    broken = result(slices=[{"key": "age_band", "value": "6-8", "n": 280}])  # no "metrics"
    with pytest.raises(KeyError):
        log_run("c", CANDIDATE, DATA, broken, tmp_path, owner="kush")
    assert fake_mlflow.logged("start_run") == []


def test_the_run_is_tagged_with_every_tag_run_tags_builds(fake_mlflow, tmp_path):
    """The literal passed to `start_run` (for the conventions check) must not drop a tag."""
    log_run("c", CANDIDATE, DATA, result(scoring_sha256="s" * 64), tmp_path, owner="kush", batch="b1")
    [tags] = fake_mlflow.logged("start_run")
    assert tags == run_tags(result(scoring_sha256="s" * 64), CANDIDATE, owner="kush", batch="b1")
    assert tags["batch"] == "b1" and tags["scoring_sha256"] == "s" * 64


def test_a_flag_is_not_logged_as_a_number(fake_mlflow, tmp_path):
    """Gap 2: `bool` is an `int`, but a flag is not a measurement."""
    flagged = result(overall={"asr_wer": 0.3, "is_demo": True})
    log_run("c", CANDIDATE, DATA, flagged, tmp_path, owner="kush")
    [metrics] = fake_mlflow.logged("log_metrics")
    assert "is_demo" not in metrics
    assert metrics["asr_wer"] == 0.3


def test_slice_names_that_clean_to_the_same_string_are_refused():
    """Gap 3: two values that clean alike would silently overwrite each other on the server."""
    colliding = result(
        slices=[
            {"key": "accent", "value": "a:b", "n": 5, "metrics": {"asr_wer": 0.1}},
            {"key": "accent", "value": "a_b", "n": 5, "metrics": {"asr_wer": 0.9}},
        ]
    )
    with pytest.raises(ValueError, match="both be logged"):
        run_metrics(colliding)


def test_every_part_of_a_slice_name_is_cleaned():
    assert slice_metric_name("age=band", "3:5", "asr wer?") == "slice/age_band/3_5/asr wer_"


def test_an_empty_owner_is_refused_before_any_run(fake_mlflow, tmp_path):
    """Gap 4: runs from six machines are told apart by `owner`."""
    with pytest.raises(ValueError, match="owner"):
        log_run("c", CANDIDATE, DATA, result(), tmp_path, owner="  ")
    assert fake_mlflow.logged("start_run") == []


def test_the_cli_refuses_an_empty_owner_before_reading_data(monkeypatch, tmp_path, capsys):
    """An empty `owner` in the config, no flag: the check must run before any data is read.

    Without a flag the test does not depend on `--owner` existing, which was why the earlier version
    also passed on code without the check (review of #112, F10).
    """
    import yaml

    from primer.speech.evaluate import CONFIG

    config = yaml.safe_load(CONFIG.read_text(encoding="utf-8")) | {"owner": ""}
    unowned = tmp_path / "unowned.yaml"
    unowned.write_text(yaml.safe_dump(config), encoding="utf-8")

    def must_not_load(data):
        raise AssertionError("data was read before the owner was checked")

    monkeypatch.setattr("primer.speech.data.load_clips", must_not_load)
    with pytest.raises(SystemExit):
        train.main(["--config", str(unowned), "--out", str(tmp_path / "out"), "--only", "whisper-small-en"])
    assert "owner" in capsys.readouterr().err


def test_tags_carry_the_seven_conventions_plus_what_the_run_is():
    tags = run_tags(result(), CANDIDATE, owner="kush")
    assert REQUIRED_TAGS <= set(tags)
    assert tags["kind"] == "selection"
    assert tags["git_dirty"] == "false"
    assert tags["gate_eligible"] == "false", "no ASR key is gated yet (KAN-114)"
    assert run_tags(result(git_dirty=None), CANDIDATE, owner="kush")["git_dirty"] == "unknown"


def test_the_age_gap_is_logged_for_the_production_comparison():
    slices = [
        {"key": "age_band", "value": "6-8", "n": 280, "metrics": {"asr_wer": 0.54}},
        {"key": "age_band", "value": "adult", "n": 220, "metrics": {"asr_wer": 0.175}},
    ]
    metrics = run_metrics(result(slices=slices))
    assert metrics["gap/age_band/asr_wer"] == pytest.approx(0.365)
    assert metrics["slice/age_band/6-8/n"] == 280.0


def test_stdout_is_made_safe_for_a_console_that_cannot_print_the_end_of_run_emoji(
    fake_mlflow, monkeypatch, tmp_path
):
    seen = {}

    class Console:
        def reconfigure(self, **kwargs):
            seen.update(kwargs)

        def write(self, text):
            return len(text)

        def flush(self):
            pass

    monkeypatch.setattr(sys, "stdout", Console())
    log_run("c", CANDIDATE, DATA, result(), Path(tmp_path), owner="kush")
    assert seen == {"errors": "replace"}
