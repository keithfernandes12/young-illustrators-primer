"""Tune the fine-tune over a small grid, and measure what each setting does (S6k-1).

    python -m primer.drawing.sweep --sweep-config src/primer/drawing/configs/drawing_sweep.yaml \\
        --data-version v1.1 --out .local-data/s6k-sweep [--device cuda] [--mlflow --owner NAME]

The course guidelines' §3 (hyperparameter tuning, with the search space and the process documented)
and the hyperparameter half of §5 (sensitivity). The KAN-38 owner chose the space on 2026-12-04:
learning rate × weight decay, everything else as S6d-2b's `drawing_train_candidate.yaml`, the country
cap fixed (it is the bias mitigation, not an accuracy setting).

**Each trial is one `train.py` run in its own process,** so each gets the training ADR's own caps
(clause 2: ``max_steps`` and a 30-minute clock from process start) and its own GPU memory; with
``--mlflow`` each is a logged ``train`` run. A trial's exact settings are written to
``<out>/configs/<id>.yaml`` before it starts.

**Selection is on ``val`` only, never ``test``:** the trial's closing ``val`` top-5
(``val_top5_end``) over the same ``val_size`` drawings for every trial, since ``val_seed`` is fixed.
Ties go to the smaller learning rate, then the smaller weight decay. Only a trial that finished all
its steps (``stopped_by`` ``max_steps``) can be selected: one the clock stopped trained less, and is
reported, not compared.

**Then the noise floor.** The winner's settings are trained again at ``replicate_seeds``; the spread
of its ``val`` top-5 across seeds is what every difference in the grid is read against. **The main
effect** of a setting is its mean ``val`` top-5 at each value, averaged over the other setting's
values; its range is compared with the seed spread.

**Outputs**, in ``--out``: ``sweep.json`` (every trial, the winner, the seed spread, the main
effects), ``winner.yaml`` (the winner's settings at the ``winner`` steps, for the retrain, which
this command does not run), and three SVG charts. A stopped sweep resumes: a trial whose
``train.json`` records the same settings (``name`` aside) *and* stopped by ``max_steps`` is read, not
re-run: a trial the clock stopped is run again, and its short folder kept aside as ``.stale-N``. So is
one whose process did not exit 0 (marked ``<id>.unlogged`` beside its folder until it does), which is
what a failed ``--mlflow`` log looks like. The marker says the process did not exit 0, not that the trial
was logged, so pass ``--mlflow`` on every invocation of a sweep (a resume without it clears the marker
unlogged), and run one sweep per ``--out``: two sharing one folder share each trial's marker.
Besides the winner, ``sweep.json`` says whether the grid was ``balanced`` (every cell completed; if not,
the main effects are not read) and, per setting, whether the winner sits at the edge of its range
(``winner_at_edge``: the best value may lie beyond the grid).

**Cost, and who may start it.** Each of the 11 trials (9 grid, 2 replicates) is capped by the
training ADR's clause 2 at ``max_steps`` and a 30-minute clock, so the worst case is 11 x 30 minutes =
**5.5 hours**; the plan estimates about 13 minutes a trial, **about 2.4 GPU-hours** in all. An agent
may start a sweep, locally or on GCP, with the user's approval for that sweep (decided 2026-12-05;
plan, S6k, Cost). A GCP launch by an agent is still stopped by the training ADR's clause 1 and
``guard_cloud.py`` until they are amended, so for now a person launches that.
"""

from __future__ import annotations

import argparse
import itertools
import json
import math
import statistics
import subprocess
import sys
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import Any

import yaml

from primer._git import git_state
from primer.drawing.compare import bar_chart
from primer.drawing.evaluate import (
    PACKAGE,
    add_mlflow_arguments,
    check_mlflow_arguments,
    log_to_mlflow,
    write_atomic,
)
from primer.drawing.tracking import TRIAL_COMPLETE
from primer.drawing.train import RECORD, TrainConfig, check_out

SWEEP_CONFIG_PATH = PACKAGE / "configs" / "drawing_sweep.yaml"
#: The settings the grid may vary. The cap is the bias mitigation and stays fixed (the KAN-38 owner,
#: 2026-12-04); the clock and ``val_seed`` are what make the trials comparable at all.
TUNABLE = ("learning_rate", "weight_decay")
#: Settings no sweep may change, in the grid or in an override: the trials would stop being
#: comparable, or the bias mitigation would be traded for accuracy.
FIXED = ("max_country_share", "val_seed", "wall_clock_minutes")
#: Settings the sweep sets itself, per trial: the seed (the base's, or a replicate's) and the name.
SWEEP_OWNED = ("seed", "name")
#: The only way a trial can stop and still be compared: it trained every step it was given.
COMPLETE = "max_steps"
#: How a trial is started: the arguments after ``python -m primer.drawing.train``; returns its exit code.
Runner = Callable[[Sequence[str]], int]
#: A marker beside a trial's folder (``<id>.unlogged``), written before ``train.py`` starts and removed
#: when it exits 0. ``train.py`` writes ``train.json`` and then logs it, so a non-zero exit after the
#: record is a logging failure: the record reads as a finished trial but, with ``--mlflow``, there is no
#: logged run. A marker still there means the process did not finish cleanly (it may also be a parent
#: that died mid-run), so a resume must not reuse the record. It records that the process did not exit
#: 0, not that the trial was logged: a resume without ``--mlflow`` re-runs the trial, exits 0 and clears
#: it, and a later resume with ``--mlflow`` then reuses it unlogged. Pass ``--mlflow`` on every invocation.
UNLOGGED = ".unlogged"


def subprocess_runner(argv: Sequence[str]) -> int:
    """Each trial in its own process: its own 30-minute clock from process start, its own GPU memory."""
    return subprocess.run([sys.executable, "-m", "primer.drawing.train", *argv], check=False).returncode


@dataclass(frozen=True)
class SweepConfig:
    name: str
    #: The training config every trial starts from, relative to this package's ``configs/``.
    base: str
    #: Each tunable setting and the values it takes; the trials are every combination.
    grid: dict[str, list[float]]
    #: Settings every grid trial changes from the base (its steps, warm-up and ``val_size``).
    trial: dict[str, Any]
    #: Seeds the winner is trained again at, for the noise floor. Not the base's seed.
    replicate_seeds: list[int]
    #: Settings the winner's retrain changes from the base (its steps and warm-up).
    winner: dict[str, Any]

    def __post_init__(self) -> None:
        if not self.grid:
            raise ValueError("the grid is empty")
        for key, values in self.grid.items():
            if key not in TUNABLE:
                raise ValueError(f"the grid may vary only {', '.join(TUNABLE)}, not {key!r}")
            if not values or len(set(values)) != len(values):
                raise ValueError(f"{key} needs distinct values, not {values!r}")
        for group, overrides in (("trial", self.trial), ("winner", self.winner)):
            # A typo would be ignored by `TrainConfig.from_yaml` yet logged as applied.
            unknown = sorted(set(overrides) - set(TrainConfig.__dataclass_fields__))
            if unknown:
                raise ValueError(f"{group} sets {', '.join(unknown)}, which is not a training setting")
            # The sweep owns these: a `seed` could equal a replicate's (its id would then count twice in
            # the noise floor), and a `name` would be replaced by the trial's own.
            owned = sorted(set(overrides) & set(SWEEP_OWNED))
            if owned:
                raise ValueError(f"{group} may not set {', '.join(owned)}: the sweep sets it for each trial")
            fixed = sorted(set(overrides) & set(FIXED))
            if fixed:
                raise ValueError(f"{group} may not change {', '.join(fixed)}: the trials would not compare")
            tuned = sorted(set(overrides) & set(self.grid))
            if tuned:
                raise ValueError(f"{group} sets {', '.join(tuned)}, which the grid varies")
        # Checked here, not left to `TrainConfig` when the replicates are built, which is after the
        # grid's hours; and an empty list would pass silently and leave every effect "unknown".
        if not isinstance(self.replicate_seeds, list) or not self.replicate_seeds:
            raise ValueError(f"replicate_seeds needs at least one seed, not {self.replicate_seeds!r}")
        for seed in self.replicate_seeds:
            if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
                raise ValueError(f"replicate_seeds must be whole numbers of at least 0, not {seed!r}")
        if len(set(self.replicate_seeds)) != len(self.replicate_seeds):
            raise ValueError(f"replicate_seeds must be distinct, not {self.replicate_seeds!r}")

    @classmethod
    def from_yaml(cls, path: Path = SWEEP_CONFIG_PATH) -> SweepConfig:
        raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        known = [f.name for f in fields(cls)]
        missing = [name for name in known if name not in raw]
        if missing:
            raise ValueError(f"{path} lacks {missing}")
        unknown = sorted(set(raw) - set(known))
        if unknown:
            raise ValueError(f"{path} has {unknown}, which the sweep does not read")
        return cls(**{name: raw[name] for name in known})

    def base_settings(self) -> dict[str, Any]:
        path = PACKAGE / "configs" / self.base
        raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        if raw.get("seed") in self.replicate_seeds:
            raise ValueError(f"replicate_seeds repeat the base's seed {raw['seed']}: that is not a replicate")
        return raw


@dataclass(frozen=True)
class Trial:
    id: str
    settings: dict[str, Any]
    #: ``grid`` for the search, ``replicate`` for the winner at another seed.
    role: str


def trial_id(settings: Mapping[str, Any]) -> str:
    return f"lr{settings['learning_rate']:g}-wd{settings['weight_decay']:g}-s{settings['seed']}"


def settings_for(base: Mapping[str, Any], *changes: Mapping[str, Any]) -> dict[str, Any]:
    """The base with each change applied in order, checked as a `TrainConfig` (so both caps hold)."""
    settings = dict(base)
    for change in changes:
        settings.update(change)
    TrainConfig(**{key: settings[key] for key in settings if key in TrainConfig.__dataclass_fields__})
    return settings


def grid_trials(config: SweepConfig, base: Mapping[str, Any]) -> list[Trial]:
    """Every combination of the grid, in a fixed order, each at the base's seed."""
    keys = list(config.grid)
    trials = []
    for values in itertools.product(*(config.grid[key] for key in keys)):
        settings = settings_for(base, config.trial, dict(zip(keys, values, strict=True)))
        trials.append(named(config, Trial(trial_id(settings), settings, "grid")))
    return trials


def replicate_trials(config: SweepConfig, winner: Trial) -> list[Trial]:
    out = []
    for seed in config.replicate_seeds:
        settings = settings_for(winner.settings, {"seed": seed})
        out.append(named(config, Trial(trial_id(settings), settings, "replicate")))
    return out


def named(config: SweepConfig, trial: Trial) -> Trial:
    """The trial with its own ``name`` setting, so each logged ``train`` run (param ``train.name``) is
    distinct.

    ``comparable_settings`` ignores ``name``, so a trial folder already run under another name is reused.
    """
    return Trial(trial.id, {**trial.settings, "name": f"{config.name}-{trial.id}"}, trial.role)


def comparable_settings(settings: Mapping[str, Any]) -> dict[str, Any]:
    """What a trial's ``train.json`` must record for it to count as this trial (``name`` aside)."""
    return {
        key: value
        for key, value in settings.items()
        if key in TrainConfig.__dataclass_fields__ and key != "name"
    }


def run_trial(
    trial: Trial,
    out: Path,
    *,
    data_version: str,
    runner: Runner,
    passthrough: Sequence[str] = (),
) -> dict[str, Any]:
    """Run one trial, or read it back if it already ran with these settings. Returns its row."""
    folder, config_path = out / "trials" / trial.id, out / "configs" / f"{trial.id}.yaml"
    marker = folder.with_name(f"{trial.id}{UNLOGGED}")
    record_path = folder / RECORD
    existing = read_record(record_path)
    # Reused only if it ran these settings *and* trained every step: a trial the clock stopped (a
    # laptop that slept counts against the clock) is run again, not kept as a shorter trial. A trial
    # whose process did not exit 0 (its MLflow logging failed, or the sweep died mid-run) is run again
    # too, which the marker beside its folder says. Folders from sweeps before the marker have none.
    if (
        existing is not None
        and comparable_settings(existing.get("train_config", {})) == comparable_settings(trial.settings)
        and existing.get("stopped_by") == COMPLETE
        and not marker.exists()
    ):
        return row(trial, existing, TRIAL_COMPLETE)
    if folder.exists():
        # A trial that stopped part-way, or ran with other settings: kept for a person to read,
        # renamed rather than deleted, so its weights cannot be mistaken for this trial's.
        attempt = 1
        while folder.with_name(f"{trial.id}.stale-{attempt}").exists():
            attempt += 1
        folder.rename(folder.with_name(f"{trial.id}.stale-{attempt}"))
    config_path.parent.mkdir(parents=True, exist_ok=True)
    config_path.write_text(yaml.safe_dump(trial.settings, sort_keys=False), encoding="utf-8")
    marker.parent.mkdir(parents=True, exist_ok=True)
    marker.write_text("removed when train.py exits 0\n", encoding="utf-8")
    code = runner(
        [
            "--train-config",
            str(config_path),
            "--data-version",
            data_version,
            "--out",
            str(folder),
            *passthrough,
        ]
    )
    record = read_record(record_path)
    if code == 0:
        marker.unlink(missing_ok=True)
    if code != 0 or record is None:
        return row(trial, None, f"failed (exit {code})")
    status = (
        TRIAL_COMPLETE if record.get("stopped_by") == COMPLETE else f"stopped by {record.get('stopped_by')}"
    )
    return row(trial, record, status)


def read_record(path: Path) -> dict[str, Any] | None:
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None


def row(trial: Trial, record: Mapping[str, Any] | None, status: str) -> dict[str, Any]:
    out: dict[str, Any] = {
        "id": trial.id,
        "role": trial.role,
        "status": status,
        **{key: trial.settings[key] for key in (*TUNABLE, "seed")},
    }
    if record is not None:
        out |= {
            key: record.get(key)
            for key in ("val_top5_start", "val_top5_end", "steps", "seconds", "peak_vram_bytes")
        }
        out["loss_end"] = record["history"][-1][1] if record.get("history") else None
    return out


def selectable(rows: Sequence[Mapping[str, Any]]) -> list[Mapping[str, Any]]:
    return [r for r in rows if r["status"] == TRIAL_COMPLETE and r.get("val_top5_end") is not None]


def select(rows: Sequence[Mapping[str, Any]]) -> Mapping[str, Any]:
    """The best complete grid trial by ``val`` top-5; ties to the smaller learning rate, then weight decay."""
    candidates = [r for r in selectable(rows) if r["role"] == "grid"]
    if not candidates:
        raise ValueError("no grid trial completed: there is nothing to select")
    return min(candidates, key=lambda r: (-r["val_top5_end"], r["learning_rate"], r["weight_decay"]))


def seed_spread(values: Sequence[float]) -> dict[str, Any]:
    """The winner's ``val`` top-5 across seeds: its range and sample standard deviation.

    One value has no spread, not a spread of zero: ``range`` is absent then (as ``sd`` is None), so
    `read_against_noise` says "unknown" rather than calling every effect larger than nothing.
    """
    out: dict[str, Any] = {"n": len(values), "values": list(values)}
    if len(values) >= 2:
        out["range"] = max(values) - min(values)
    out["sd"] = statistics.stdev(values) if len(values) > 1 else None
    return out


def main_effects(rows: Sequence[Mapping[str, Any]], grid: Mapping[str, Sequence[float]]) -> dict[str, Any]:
    """Per tunable setting: the mean ``val`` top-5 at each of its values over the complete grid trials.

    A value with no complete trial has no mean. ``range`` is the largest minus the smallest mean, the
    size of the setting's effect, to be read against the seed spread. ``balanced`` is whether every
    cell of the grid completed: with one missing, a value's mean averages over a different mix of the
    other setting than its neighbours' do, and its effect is not comparable (`read_against_noise`
    says so rather than reading it).
    """
    complete = [r for r in selectable(rows) if r["role"] == "grid"]
    cells = {tuple(r[key] for key in grid) for r in complete}
    balanced = len(cells) == math.prod(len(values) for values in grid.values())
    effects: dict[str, Any] = {}
    for key, values in grid.items():
        means: dict[str, float | None] = {}
        for value in values:
            scores = [r["val_top5_end"] for r in complete if r[key] == value]
            means[f"{value:g}"] = statistics.fmean(scores) if scores else None
        present = [m for m in means.values() if m is not None]
        effects[key] = {
            "means": means,
            "range": (max(present) - min(present)) if len(present) > 1 else None,
            "balanced": balanced,
        }
    return effects


def read_against_noise(effects: Mapping[str, Any], spread: Mapping[str, Any]) -> dict[str, str]:
    """Whether each setting's effect is larger than the winner's own spread across seeds."""
    noise = spread.get("range")
    verdicts = {}
    for key, effect in effects.items():
        size = effect["range"]
        if not effect.get("balanced", True):
            verdicts[key] = "unbalanced: a grid trial did not complete"
        elif size is None or noise is None:
            verdicts[key] = "unknown"
        else:
            verdicts[key] = "larger than the seed spread" if size > noise else "within the seed spread"
    return verdicts


def charts(result: Mapping[str, Any]) -> dict[str, str]:
    """``trials.svg`` (each grid trial against the best, in points), and one main-effect chart per setting."""
    # Complete trials only, as selection: one the clock stopped trained fewer steps, so is not comparable.
    grid_rows = [r for r in selectable(result["trials"]) if r["role"] == "grid"]
    best = result["winner"]["val_top5_end"]
    spread = result["seed_spread"].get("range")
    out = {
        "trials.svg": bar_chart(
            "val top-5 of each trial, points behind the best",
            [r["id"] for r in grid_rows],
            {"behind the best": [100 * (r["val_top5_end"] - best) for r in grid_rows]},
            width=max(640, 72 * len(grid_rows)),
            note=f"best {best:.4f} on {result['val_size']} val drawings; seed range "
            + ("unknown" if spread is None else f"{100 * spread:.2f} points"),
        )
    }
    for key, effect in result["main_effects"].items():
        levels = [level for level, mean in effect["means"].items() if mean is not None]
        centre = statistics.fmean([effect["means"][level] for level in levels]) if levels else 0.0
        out[f"effect_{key}.svg"] = bar_chart(
            f"main effect of {key} on val top-5 (points from its mean)",
            levels,
            {key: [100 * (effect["means"][level] - centre) for level in levels]},
            note=f"averaged over the other setting; {result['noise_verdicts'][key]}",
        )
    return out


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="sweep", description="tune the drawing fine-tune over a grid (S6k-1)")
    p.add_argument("--sweep-config", type=Path, default=SWEEP_CONFIG_PATH)
    p.add_argument("--data-version", required=True, help="the frozen data version, e.g. v1.1")
    p.add_argument(
        "--out", required=True, type=Path, help="the sweep's folder; a stopped sweep resumes in it"
    )
    p.add_argument("--device", choices=("cpu", "cuda"), default=None)
    add_mlflow_arguments(p)
    return p


def main(argv: list[str] | None = None, runner: Runner = subprocess_runner) -> int:
    cli = parser()
    args = cli.parse_args(argv)
    check_mlflow_arguments(cli, args)
    try:
        config = SweepConfig.from_yaml(args.sweep_config)
        base = config.base_settings()
        trials = grid_trials(config, base)
        # The retrain's settings, checked now so a bad `winner` block fails before hours of trials.
        settings_for(base, config.winner)
        # And the replicates' (any winner has the same fixed settings), for the same reason.
        replicate_trials(config, trials[0])
        # The check `train.py` applies to its own `--out`, here once for the whole sweep: an `--out` inside
        # the repository but outside `.local-data/` would make every trial exit 2 and report "no winner".
        check_out(args.out)
    except (OSError, ValueError, TypeError, KeyError) as error:
        cli.error(str(error))
    passthrough = [*(["--device", args.device] if args.device else [])]
    if args.mlflow:
        passthrough += ["--mlflow", "--owner", args.owner]

    # What a person (or an agent) is starting: every trial may use its whole clock (clause 2).
    count = len(trials) + len(config.replicate_seeds)
    minutes = base["wall_clock_minutes"]
    print(
        f"{count} trials x {minutes:g} min wall-clock cap = {count * minutes / 60:.1f} h at most "
        f"({len(trials)} grid, {len(config.replicate_seeds)} replicate); a trial already run is not repeated",
        file=sys.stderr,
    )
    rows = [
        run_trial(t, args.out, data_version=args.data_version, runner=runner, passthrough=passthrough)
        for t in trials
    ]
    try:
        best = select(rows)
    except ValueError as error:
        print(f"no winner: {error}", file=sys.stderr)
        _write(args, config, base, rows, None, [])
        return 1
    winner = next(t for t in trials if t.id == best["id"])
    replicates = [
        run_trial(t, args.out, data_version=args.data_version, runner=runner, passthrough=passthrough)
        for t in replicate_trials(config, winner)
    ]
    rows += replicates
    result = _write(args, config, base, rows, winner, replicates)
    retrain = settings_for(winner.settings, config.winner, {"name": f"{config.name}-winner"})
    write_atomic(args.out / "winner.yaml", yaml.safe_dump(retrain, sort_keys=False))
    spread = result["seed_spread"]
    expected = 1 + len(config.replicate_seeds)
    if spread["n"] < expected:
        # Exit stays 0, as for a failed grid trial: `sweep.json` records the gap (`failed`, `seed_spread.n`).
        failed = [r["id"] for r in replicates if r["status"] != TRIAL_COMPLETE]
        print(
            f"warning: the seed spread rests on {spread['n']} of {expected} seeds (not complete: "
            f"{', '.join(failed)}); with fewer than two it is unknown and no effect is read against it",
            file=sys.stderr,
        )
    at_edge = [key for key, flag in result["winner_at_edge"].items() if flag]
    print(
        f"winner {winner.id}: val top-5 {best['val_top5_end']:.4f} on {result['val_size']} drawings; seed "
        "range "
        f"{spread.get('range')}; effects {result['noise_verdicts']}; winner at the edge of the grid: "
        f"{', '.join(at_edge) or 'no setting'}. Retrain with --train-config {args.out / 'winner.yaml'}"
    )
    if args.mlflow:
        log_to_mlflow(
            "sweep",
            result,
            args.out / "sweep.json",
            args.owner,
            f"s6k-{config.name}",
            extra_artifacts=[args.out / name for name in charts(result)],
        )
    return 0


def _write(
    args: argparse.Namespace,
    config: SweepConfig,
    base: Mapping[str, Any],
    rows: Sequence[Mapping[str, Any]],
    winner: Trial | None,
    replicates: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    from primer.drawing.model import DrawingConfig

    scoring = DrawingConfig.from_yaml()
    git = git_state(PACKAGE)
    result: dict[str, Any] = {
        "stage": "drawing",
        "kind": "sweep",
        "data_version": args.data_version,
        "split": "val",
        "encoder": scoring.encoder,
        "encoder_revision": scoring.encoder_revision,
        "git_sha": git[0],
        "git_dirty": git[1],
        "gate_eligible": False,
        "sweep_config": asdict(config),
        "base": dict(base),
        "val_size": config.trial.get("val_size", base.get("val_size")),
        "trials": list(rows),
        "failed": [r["id"] for r in rows if r["status"] != TRIAL_COMPLETE],
    }
    if winner is not None:
        best = next(r for r in rows if r["id"] == winner.id)
        values = [best["val_top5_end"], *(r["val_top5_end"] for r in selectable(replicates))]
        spread = seed_spread(values)
        effects = main_effects(rows, config.grid)
        result |= {
            "winner": best,
            "seed_spread": spread,
            "main_effects": effects,
            "noise_verdicts": read_against_noise(effects, spread),
            # A winner at the end of a setting's range means the grid did not bracket the best value:
            # the best may lie beyond it, and the next sweep should extend that way.
            "winner_at_edge": {
                key: len(values) > 1 and best[key] in (min(values), max(values))
                for key, values in config.grid.items()
            },
        }
    args.out.mkdir(parents=True, exist_ok=True)
    write_atomic(args.out / "sweep.json", json.dumps(result, indent=2, allow_nan=False) + "\n")
    if winner is not None:
        for name, svg in charts(result).items():
            write_atomic(args.out / name, svg)
    return result


if __name__ == "__main__":
    sys.exit(main())
