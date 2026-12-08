"""S6k-1: the learning-rate x weight-decay sweep, with a fake trial runner (no torch, no GPU, no bucket).

The fake writes the ``train.json`` `train.py` would, with a ``val`` top-5 read from a table, so the
grid, the resume, the selection, the seed spread and the main effects are checked on known numbers.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import yaml

from primer.drawing import sweep, tracking, train
from primer.drawing.sweep import SweepConfig

LRS, WDS = [3.0e-6, 1.0e-5, 3.0e-5], [0.0, 0.01, 0.1]
# val top-5 by (learning rate, weight decay, seed). Learning rate matters (about 4 points); weight
# decay barely (0.1 point); the winner, (1e-5, 0.01), moves 0.2 points between seeds.
SCORES = {
    (lr, wd, 0): base + bump
    for lr, base in zip(LRS, (0.880, 0.920, 0.905), strict=True)
    for wd, bump in zip(WDS, (0.0, 0.001, 0.0005), strict=True)
}
SCORES |= {(1.0e-5, 0.01, 1): 0.919, (1.0e-5, 0.01, 2): 0.921}


def config(**overrides):
    raw = {
        "name": "t",
        "base": "drawing_train_candidate.yaml",
        "grid": {"learning_rate": LRS, "weight_decay": WDS},
        "trial": {"max_steps": 1000, "warmup_steps": 50, "val_size": 5000},
        "replicate_seeds": [1, 2],
        "winner": {"max_steps": 2000, "warmup_steps": 100},
    } | overrides
    return SweepConfig(**raw)


class FakeTrain:
    """Stands in for ``python -m primer.drawing.train``: records each call, writes ``train.json``."""

    def __init__(self, scores=SCORES, fail=(), stopped_by="max_steps", clock_stopped=(), log_fail=()):
        self.scores, self.fail, self.stopped_by, self.calls = scores, set(fail), stopped_by, []
        # These write `train.json` and then exit 1, as `train.py` does when its MLflow log raises.
        self.log_fail = set(log_fail)
        # Whether the `.unlogged` marker was already beside the trial's folder when each call started.
        self.marker_at_start: list[bool] = []
        # These (lr, wd, seed) stop by the clock; the rest by `stopped_by`.
        self.clock_stopped = set(clock_stopped)

    def __call__(self, argv):
        settings = yaml.safe_load(Path(argv[argv.index("--train-config") + 1]).read_text(encoding="utf-8"))
        out = Path(argv[argv.index("--out") + 1])
        self.marker_at_start.append(out.with_name(out.name + sweep.UNLOGGED).exists())
        key = (settings["learning_rate"], settings["weight_decay"], settings["seed"])
        self.calls.append((key, list(argv)))
        if key in self.fail:
            return 1
        out.mkdir(parents=True)
        (out / "vision.safetensors").write_bytes(b"w")
        record = {
            "train_config": settings,
            "stopped_by": "wall_clock" if key in self.clock_stopped else self.stopped_by,
            "steps": settings["max_steps"],
            "seconds": 600.0,
            "val_top5_start": 0.55,
            # A replicate the table does not list scores as its seed-0 trial.
            "val_top5_end": self.scores.get(key, self.scores[(key[0], key[1], 0)]),
            "peak_vram_bytes": 5_000_000_000,
            "history": [[50, 3.0], [settings["max_steps"], 1.5]],
        }
        (out / "train.json").write_text(json.dumps(record), encoding="utf-8")
        if key in self.log_fail:
            return 1
        return 0  # train.py exits 0 on both clean stops, max_steps and wall_clock


@pytest.fixture
def run(tmp_path, monkeypatch):
    monkeypatch.setattr(sweep, "git_state", lambda package: ("abc1234", False))
    path = tmp_path / "sweep.yaml"
    path.write_text(yaml.safe_dump(config().__dict__), encoding="utf-8")

    def go(runner, *extra):
        return sweep.main(
            ["--sweep-config", str(path), "--data-version", "v1.1", "--out", str(tmp_path / "out"), *extra],
            runner=runner,
        )

    return go, tmp_path / "out"


# ------------------------------------------------------------------------------------- config


def test_the_shipped_sweep_config_is_the_owners_grid():
    shipped = SweepConfig.from_yaml()
    assert shipped.grid == {"learning_rate": LRS, "weight_decay": WDS}
    assert shipped.trial["max_steps"] == 1000 and shipped.trial["val_size"] == 5000
    assert shipped.winner["max_steps"] == 2000
    base = shipped.base_settings()
    assert base["max_country_share"] == 0.25, "the cap is the bias mitigation and stays fixed"
    assert len(sweep.grid_trials(shipped, base)) == 9


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"grid": {"max_country_share": [0.25, 0.5]}}, "may vary only"),
        ({"grid": {"batch_size": [16, 32]}}, "may vary only"),
        ({"trial": {"max_country_share": 0.5}}, "may not change max_country_share"),
        ({"trial": {"val_seed": 3}}, "may not change val_seed"),
        ({"winner": {"wall_clock_minutes": 60}}, "may not change wall_clock_minutes"),
        ({"trial": {"learning_rate": 1e-4}}, "which the grid varies"),
        ({"grid": {"learning_rate": [1e-5, 1e-5]}}, "distinct values"),
        ({"grid": {}}, "empty"),
        ({"replicate_seeds": [1, 1]}, "distinct"),
        ({"trial": {"warmup_step": 50}}, "trial sets warmup_step, which is not a training setting"),
        ({"winner": {"max_step": 2000}}, "winner sets max_step, which is not a training setting"),
        ({"trial": {"seed": 1}}, "trial may not set seed"),
        ({"winner": {"seed": 3}}, "winner may not set seed"),
        ({"trial": {"name": "mine"}}, "trial may not set name"),
        ({"replicate_seeds": [-1]}, "whole numbers of at least 0, not -1"),
        ({"replicate_seeds": [True]}, "whole numbers of at least 0, not True"),
        ({"replicate_seeds": ["1"]}, "whole numbers of at least 0, not '1'"),
        ({"replicate_seeds": []}, "at least one seed"),
    ],
)
def test_a_sweep_that_would_not_compare_or_would_tune_the_cap_is_refused(overrides, message):
    with pytest.raises(ValueError, match=message):
        config(**overrides)


def test_a_replicate_seed_equal_to_the_bases_is_refused():
    with pytest.raises(ValueError, match="not a replicate"):
        config(replicate_seeds=[0, 1]).base_settings()


def test_a_trial_that_breaks_a_training_cap_is_refused_before_it_runs():
    cfg = config(trial={"max_steps": 1000, "warmup_steps": 1000})
    with pytest.raises(ValueError, match="warmup_steps"):
        sweep.grid_trials(cfg, cfg.base_settings())


def test_the_grid_is_every_combination_with_the_rest_of_the_base_unchanged():
    cfg = config()
    base = cfg.base_settings()
    trials = sweep.grid_trials(cfg, base)
    assert [(t.settings["learning_rate"], t.settings["weight_decay"]) for t in trials] == [
        (lr, wd) for lr in LRS for wd in WDS
    ]
    for t in trials:
        assert t.settings["max_steps"] == 1000 and t.settings["val_size"] == 5000
        assert t.settings["max_country_share"] == base["max_country_share"]
        assert t.settings["batch_size"] == base["batch_size"] and t.settings["seed"] == base["seed"]
    assert trials[0].id == "lr3e-06-wd0-s0"


# ---------------------------------------------------------------------------------- the run


def test_the_sweep_runs_every_trial_selects_on_val_and_replicates_the_winner(run):
    go, out = run
    fake = FakeTrain()

    assert go(fake) == 0

    assert len(fake.calls) == 11, "nine grid trials and two replicates"
    result = json.loads((out / "sweep.json").read_text(encoding="utf-8"))
    assert result["winner"]["id"] == "lr1e-05-wd0.01-s0" and result["winner"]["val_top5_end"] == 0.921
    assert [c[0] for c in fake.calls[9:]] == [(1.0e-5, 0.01, 1), (1.0e-5, 0.01, 2)]
    assert result["seed_spread"]["values"] == [0.921, 0.919, 0.921]
    assert result["seed_spread"]["range"] == pytest.approx(0.002)
    assert result["split"] == "val" and result["failed"] == []
    for trial_out in (out / "trials").iterdir():
        assert (out / "configs" / f"{trial_out.name}.yaml").is_file(), "each trial's settings are on disk"


def test_main_effects_are_read_against_the_seed_spread(run):
    go, out = run
    go(FakeTrain())
    result = json.loads((out / "sweep.json").read_text(encoding="utf-8"))
    lr = result["main_effects"]["learning_rate"]
    assert lr["means"]["1e-05"] == pytest.approx(0.920 + 0.0005)
    assert lr["range"] == pytest.approx(0.040)
    assert result["main_effects"]["weight_decay"]["range"] == pytest.approx(0.001)
    assert result["noise_verdicts"] == {
        "learning_rate": "larger than the seed spread",
        "weight_decay": "within the seed spread",
    }


def test_the_winners_retrain_config_has_the_winning_settings_at_2000_steps(run):
    go, out = run
    go(FakeTrain())
    retrain = yaml.safe_load((out / "winner.yaml").read_text(encoding="utf-8"))
    assert (retrain["learning_rate"], retrain["weight_decay"], retrain["seed"]) == (1.0e-5, 0.01, 0)
    assert (retrain["max_steps"], retrain["warmup_steps"], retrain["max_country_share"]) == (2000, 100, 0.25)


def test_a_stopped_sweep_resumes_without_re_running_finished_trials(run):
    go, out = run
    go(FakeTrain(fail={(3.0e-5, 0.1, 0)}))
    fake = FakeTrain()

    assert go(fake) == 0

    assert [c[0] for c in fake.calls] == [(3.0e-5, 0.1, 0)], "only the failed trial runs again"
    assert len(list((out / "trials").glob("*"))) == 11


def test_a_trial_with_other_settings_is_kept_aside_and_run_again(run):
    go, out = run
    go(FakeTrain())
    record = out / "trials" / "lr3e-06-wd0-s0" / "train.json"
    data = json.loads(record.read_text(encoding="utf-8"))
    data["train_config"]["max_steps"] = 500
    record.write_text(json.dumps(data), encoding="utf-8")
    fake = FakeTrain()

    go(fake)

    assert [c[0] for c in fake.calls] == [(3.0e-6, 0.0, 0)]
    assert (out / "trials" / "lr3e-06-wd0-s0.stale-1" / "train.json").is_file(), "renamed, not deleted"


def test_a_failed_trial_is_reported_and_never_selected(run):
    go, out = run
    best_fails = FakeTrain(fail={(1.0e-5, 0.01, 0)})
    go(best_fails)
    result = json.loads((out / "sweep.json").read_text(encoding="utf-8"))
    assert "lr1e-05-wd0.01-s0" in result["failed"]
    assert result["winner"]["id"] == "lr1e-05-wd0.1-s0"


def test_a_trial_the_clock_stopped_is_reported_not_compared(run):
    go, out = run
    assert go(FakeTrain(stopped_by="wall_clock")) == 1, "no trial finished its steps"
    result = json.loads((out / "sweep.json").read_text(encoding="utf-8"))
    assert "winner" not in result and len(result["failed"]) == 9
    assert not (out / "winner.yaml").exists()


def test_ties_go_to_the_smaller_learning_rate_then_weight_decay():
    rows = [
        {
            "id": "b",
            "role": "grid",
            "status": "complete",
            "val_top5_end": 0.9,
            "learning_rate": 3e-5,
            "weight_decay": 0.0,
        },
        {
            "id": "a",
            "role": "grid",
            "status": "complete",
            "val_top5_end": 0.9,
            "learning_rate": 1e-5,
            "weight_decay": 0.1,
        },
        {
            "id": "c",
            "role": "grid",
            "status": "complete",
            "val_top5_end": 0.9,
            "learning_rate": 1e-5,
            "weight_decay": 0.0,
        },
        {
            "id": "r",
            "role": "replicate",
            "status": "complete",
            "val_top5_end": 0.99,
            "learning_rate": 1e-6,
            "weight_decay": 0.0,
        },
    ]
    assert sweep.select(rows)["id"] == "c", "and a replicate is never the winner"


def test_mlflow_and_device_are_passed_to_every_trial(run, monkeypatch):
    go, out = run
    logged = {}
    monkeypatch.setattr(sweep, "check_mlflow_arguments", lambda cli, args: None)
    monkeypatch.setattr(
        sweep,
        "log_to_mlflow",
        lambda kind, result, path, owner, name, extra_artifacts=(): logged.update(
            kind=kind, path=path, artifacts=[p.name for p in extra_artifacts]
        ),
    )
    fake = FakeTrain()
    go(fake, "--device", "cuda", "--mlflow", "--owner", "rishi")
    assert all(argv[-5:] == ["--device", "cuda", "--mlflow", "--owner", "rishi"] for _, argv in fake.calls)
    assert logged["kind"] == "sweep" and logged["path"] == out / "sweep.json"
    assert set(logged["artifacts"]) == {"trials.svg", "effect_learning_rate.svg", "effect_weight_decay.svg"}


# ------------------------------------------------------------------------------- tracking kind


def test_the_sweep_kind_names_every_trial_effect_and_the_spread(run):
    go, out = run
    go(FakeTrain())
    result = json.loads((out / "sweep.json").read_text(encoding="utf-8"))
    metrics = tracking.sweep_metrics(result)
    assert metrics["winner/val_top5_end"] == 0.921
    assert metrics["trial/lr3e-06-wd0-s0/val_top5_end"] == 0.880
    assert metrics["effect/learning_rate/range"] == pytest.approx(0.040)
    assert metrics["seed_spread/range"] == pytest.approx(0.002)
    assert metrics["trials_failed"] == 0.0
    params = tracking.sweep_params(result)
    assert params["winner.learning_rate"] == "1e-05" and params["base.max_country_share"] == "0.25"
    assert params["effect.weight_decay"] == "within the seed spread"
    assert "sweep" in tracking.BUILDERS


def test_a_trial_the_clock_stopped_is_run_again_on_resume(run):
    """A laptop that sleeps counts against a trial's clock: resuming must not keep the short trial."""
    go, out = run
    go(FakeTrain(stopped_by="wall_clock"))
    fake = FakeTrain()

    assert go(fake) == 0

    assert len([c for c in fake.calls if c[0][2] == 0]) == 9, "every clock-stopped grid trial runs again"
    assert (out / "trials" / "lr3e-06-wd0-s0.stale-1" / "train.json").is_file(), (
        "the short trial is kept aside"
    )
    result = json.loads((out / "sweep.json").read_text(encoding="utf-8"))
    assert result["failed"] == []


def test_a_trial_whose_log_failed_after_training_is_run_again_not_reused(run):
    """`train.py` writes `train.json`, then logs it: a non-zero exit after it is a failed log."""
    go, out = run
    key = (1.0e-5, 0.01, 0)
    marker = out / "trials" / f"lr1e-05-wd0.01-s0{sweep.UNLOGGED}"
    go(FakeTrain(log_fail={key}))
    assert marker.is_file(), "a process that did not exit 0 leaves its marker beside the folder"
    first = json.loads((out / "sweep.json").read_text(encoding="utf-8"))
    assert "lr1e-05-wd0.01-s0" in first["failed"], "reported failed, never selected, in the run it failed in"

    fake = FakeTrain()
    assert go(fake) == 0

    assert [c for c in fake.calls if c[0] == key], "its record said finished but was never logged: run again"
    assert (out / "trials" / "lr1e-05-wd0.01-s0.stale-1" / "train.json").is_file(), "old folder kept aside"
    assert not marker.exists(), "a clean run removes the marker"
    assert json.loads((out / "sweep.json").read_text(encoding="utf-8"))["failed"] == []

    again = FakeTrain()
    go(again)
    assert again.calls == [], "once logged cleanly it is reused like any finished trial"


def test_a_sweep_that_died_mid_trial_does_not_reuse_that_trials_record(run):
    """The parent can die after `train.json` is written and before it is logged: the marker is already
    there."""
    go, out = run
    go(FakeTrain())
    marker = out / "trials" / f"lr3e-06-wd0-s0{sweep.UNLOGGED}"
    marker.write_text("left by a parent that died\n", encoding="utf-8")
    fake = FakeTrain()

    go(fake)

    assert [c[0] for c in fake.calls] == [(3.0e-6, 0.0, 0)], "only the marked trial runs again"
    assert not marker.exists()


def test_the_marker_is_beside_every_trial_before_its_process_starts(run):
    go, _ = run
    fake = FakeTrain()
    go(fake)
    assert len(fake.marker_at_start) == 11 and all(fake.marker_at_start)


class DiesAfterTheRecord(FakeTrain):
    """`train.py` has written `train.json` and the parent is killed before it can look at the exit code."""

    def __call__(self, argv):
        super().__call__(argv)
        raise KeyboardInterrupt


def test_a_parent_killed_after_the_record_is_written_leaves_the_marker_and_the_trial_runs_again(run):
    go, out = run
    first = (3.0e-6, 0.0, 0)
    with pytest.raises(KeyboardInterrupt):
        go(DiesAfterTheRecord())
    marker = out / "trials" / f"lr3e-06-wd0-s0{sweep.UNLOGGED}"
    assert marker.is_file(), "written before the run, so it is there although nothing looked at the exit code"
    assert (out / "trials" / "lr3e-06-wd0-s0" / "train.json").is_file()
    fake = FakeTrain()

    go(fake)

    assert first in [c[0] for c in fake.calls], "the trial whose parent died is run again, not read back"
    assert not marker.exists()


def test_a_clean_sweep_leaves_no_marker_behind(run):
    go, out = run
    go(FakeTrain())
    assert list((out / "trials").glob(f"*{sweep.UNLOGGED}")) == []


def test_effects_from_an_unbalanced_grid_are_flagged_not_read(run):
    go, out = run
    go(FakeTrain(fail={(1.0e-5, 0.0, 0)}))
    result = json.loads((out / "sweep.json").read_text(encoding="utf-8"))
    assert result["main_effects"]["weight_decay"]["balanced"] is False
    assert result["noise_verdicts"]["weight_decay"].startswith("unbalanced")
    assert result["noise_verdicts"]["learning_rate"].startswith("unbalanced")


def test_a_winner_inside_each_settings_range_is_not_flagged_as_at_the_edge(run, capsys):
    go, out = run
    go(FakeTrain())
    result = json.loads((out / "sweep.json").read_text(encoding="utf-8"))
    assert result["winner_at_edge"] == {"learning_rate": False, "weight_decay": False}
    assert "winner at the edge of the grid: no setting" in capsys.readouterr().out
    params = tracking.sweep_params(result)
    assert params["winner_at_edge.learning_rate"] == "false" and params["balanced"] == "true"


def test_a_winner_at_the_end_of_a_settings_range_is_flagged(run, capsys):
    go, out = run  # a fresh folder: nothing from another sweep is reused
    go(FakeTrain(scores=SCORES | {(3.0e-5, 0.1, 0): 0.99}))
    result = json.loads((out / "sweep.json").read_text(encoding="utf-8"))
    assert result["winner"]["id"] == "lr3e-05-wd0.1-s0"
    assert result["winner_at_edge"] == {"learning_rate": True, "weight_decay": True}
    assert "winner at the edge of the grid: learning_rate, weight_decay" in capsys.readouterr().out
    params = tracking.sweep_params(result)
    assert params["winner_at_edge.learning_rate"] == "true"
    assert params["winner_at_edge.weight_decay"] == "true"


# ------------------------------------------------------------------- review of #88 (F1-F9)


def test_with_both_replicates_failed_the_seed_spread_is_unknown_not_zero(run, capsys):
    go, out = run
    go(FakeTrain(fail={(1.0e-5, 0.01, 1), (1.0e-5, 0.01, 2)}))
    result = json.loads((out / "sweep.json").read_text(encoding="utf-8"))
    assert result["seed_spread"]["n"] == 1 and "range" not in result["seed_spread"]
    assert result["seed_spread"]["sd"] is None
    assert result["noise_verdicts"] == {"learning_rate": "unknown", "weight_decay": "unknown"}
    assert "seed range unknown" in (out / "trials.svg").read_text(encoding="utf-8")
    assert "seed_spread/range" not in tracking.sweep_metrics(result), "a 0.0 would be logged as a measurement"
    assert "rests on 1 of 3 seeds" in capsys.readouterr().err


def test_with_one_replicate_failed_the_spread_is_over_two_seeds_and_the_gap_is_warned(run, capsys):
    go, out = run
    go(FakeTrain(fail={(1.0e-5, 0.01, 2)}))
    result = json.loads((out / "sweep.json").read_text(encoding="utf-8"))
    assert result["seed_spread"]["n"] == 2
    assert result["seed_spread"]["range"] == pytest.approx(0.002)
    assert result["noise_verdicts"]["learning_rate"] == "larger than the seed spread"
    assert result["failed"] == ["lr1e-05-wd0.01-s2"]
    assert "rests on 2 of 3 seeds (not complete: lr1e-05-wd0.01-s2)" in capsys.readouterr().err


def test_a_complete_sweep_prints_no_seed_warning(run, capsys):
    go, _ = run
    go(FakeTrain())
    assert "warning" not in capsys.readouterr().err


def test_the_sweep_yaml_may_not_carry_a_key_it_does_not_read(tmp_path):
    raw = yaml.safe_load(Path(sweep.SWEEP_CONFIG_PATH).read_text(encoding="utf-8"))
    path = tmp_path / "sweep.yaml"
    path.write_text(yaml.safe_dump(raw | {"replicate_seed": [1, 2]}), encoding="utf-8")
    with pytest.raises(ValueError, match=r"has \['replicate_seed'\]"):
        SweepConfig.from_yaml(path)


def test_every_trial_has_its_own_name_and_the_winners_retrain_keeps_its_own():
    cfg = config()
    trials = sweep.grid_trials(cfg, cfg.base_settings())
    winner = trials[4]
    trials += sweep.replicate_trials(cfg, winner)
    names = [t.settings["name"] for t in trials]
    assert len(set(names)) == 11 and names[0] == "t-lr3e-06-wd0-s0"
    assert names[-1] == f"t-{trials[-1].id}" and trials[-1].id.endswith("-s2")


def test_each_trial_runs_under_its_own_name_and_the_sweep_logs_its_own(run):
    go, out = run
    go(FakeTrain())
    for config_file in (out / "configs").iterdir():
        assert yaml.safe_load(config_file.read_text(encoding="utf-8"))["name"] == f"t-{config_file.stem}"
    retrain = yaml.safe_load((out / "winner.yaml").read_text(encoding="utf-8"))
    assert retrain["name"] == "t-winner"
    params = tracking.sweep_params(json.loads((out / "sweep.json").read_text(encoding="utf-8")))
    assert params["sweep_name"] == "t" and params["winner"] == "lr1e-05-wd0.01-s0"


def test_a_trial_run_under_the_old_name_is_still_reused(run):
    go, out = run
    go(FakeTrain())
    for record_path in (out / "trials").glob("*/train.json"):
        record = json.loads(record_path.read_text(encoding="utf-8"))
        record["train_config"]["name"] = "drawing-train-candidate"
        record_path.write_text(json.dumps(record), encoding="utf-8")
    fake = FakeTrain()

    assert go(fake) == 0

    assert fake.calls == [], "the name is not a setting that changes a number"
    assert not list((out / "trials").glob("*.stale-*"))


def test_an_out_inside_the_repository_is_refused_before_any_trial(tmp_path, monkeypatch):
    monkeypatch.setattr(sweep, "git_state", lambda package: ("abc1234", False))
    path = tmp_path / "sweep.yaml"
    path.write_text(yaml.safe_dump(config().__dict__), encoding="utf-8")
    inside = train.ROOT / "sweep-out-that-must-not-be-made"
    fake = FakeTrain()

    with pytest.raises(SystemExit) as stop:
        sweep.main(["--sweep-config", str(path), "--data-version", "v1.1", "--out", str(inside)], runner=fake)

    assert stop.value.code == 2 and fake.calls == []
    assert not inside.exists()


def test_a_bad_replicate_seed_stops_the_command_before_any_trial(tmp_path):
    path = tmp_path / "sweep.yaml"
    path.write_text(yaml.safe_dump(config().__dict__ | {"replicate_seeds": [-1]}), encoding="utf-8")
    fake = FakeTrain()

    with pytest.raises(SystemExit) as stop:
        sweep.main(
            ["--sweep-config", str(path), "--data-version", "v1.1", "--out", str(tmp_path / "out")],
            runner=fake,
        )

    assert stop.value.code == 2 and fake.calls == []


def test_the_command_says_how_long_it_may_take_before_the_first_trial(run, capsys):
    go, _ = run
    go(FakeTrain())
    err = capsys.readouterr().err
    assert "11 trials x 30 min wall-clock cap = 5.5 h at most (9 grid, 2 replicate)" in err


def test_the_worst_case_follows_the_config_not_a_constant(run, capsys, monkeypatch):
    go, _ = run
    original = SweepConfig.base_settings
    monkeypatch.setattr(
        SweepConfig, "base_settings", lambda self: original(self) | {"wall_clock_minutes": 12}
    )
    go(FakeTrain())
    assert "11 trials x 12 min wall-clock cap = 2.2 h at most" in capsys.readouterr().err


def test_effects_from_an_unbalanced_grid_are_not_logged_as_metrics(run):
    go, out = run
    go(FakeTrain(fail={(1.0e-5, 0.0, 0)}))
    result = json.loads((out / "sweep.json").read_text(encoding="utf-8"))
    metrics = tracking.sweep_metrics(result)
    assert not [name for name in metrics if name.startswith("effect/")]
    assert metrics["trial/lr3e-06-wd0-s0/val_top5_end"] == 0.880, "the trials themselves still are"
    assert tracking.sweep_params(result)["balanced"] == "false"


def test_a_balanced_grid_logs_its_effects(run):
    go, out = run
    go(FakeTrain())
    metrics = tracking.sweep_metrics(json.loads((out / "sweep.json").read_text(encoding="utf-8")))
    assert metrics["effect/learning_rate/range"] == pytest.approx(0.040)


def test_an_existing_out_folder_is_accepted_so_a_sweep_resumes(run):
    go, _ = run
    go(FakeTrain())
    assert go(FakeTrain()) == 0


def test_a_trial_the_clock_stopped_is_not_charted_or_logged_as_comparable(run):
    go, out = run
    stopped = (3.0e-5, 0.1, 0)
    # Its score would be the best of the grid, if it were compared.
    go(FakeTrain(scores=SCORES | {stopped: 0.99}, clock_stopped={stopped}))
    result = json.loads((out / "sweep.json").read_text(encoding="utf-8"))
    row = next(r for r in result["trials"] if r["id"] == "lr3e-05-wd0.1-s0")
    assert row["status"] == "stopped by wall_clock" and row["val_top5_end"] == 0.99
    assert result["winner"]["id"] == "lr1e-05-wd0.01-s0"
    assert "lr3e-05-wd0.1-s0" not in (out / "trials.svg").read_text(encoding="utf-8")
    assert "lr1e-05-wd0.01-s0" in (out / "trials.svg").read_text(encoding="utf-8")
    metrics = tracking.sweep_metrics(result)
    assert "trial/lr3e-05-wd0.1-s0/val_top5_end" not in metrics
    assert "trial/lr3e-05-wd0.1-s0/val_top5_start" not in metrics
    assert metrics["trial/lr3e-05-wd0.1-s0/seconds"] == 600.0
    assert metrics["trial/lr1e-05-wd0.01-s0/val_top5_end"] == 0.921
    assert result["failed"] == ["lr3e-05-wd0.1-s0"]
