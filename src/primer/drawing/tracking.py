"""Log the drawing stage's evaluation, training and comparison files to the shared MLflow server (S6c3,
S6f2, S6g2, S6d-1, S6i).

`evaluate.py`, `sensitivity.py`, `bias_report.py`, `train.py` and `compare.py` call this with ``--mlflow``
after
their file is written, so a run is a copy of a file that already exists on disk, never the only record of a
number. The names follow `docs/engineering/model-development.md` (Tracking conventions):
experiment ``yip-drawing``, the seven comparison tags, params from the settings the file records,
``overall`` and ``baseline``
metrics, and slices as ``slice/<key>/<value>/<metric>``. MLflow rejects ``=`` in metric names
everywhere and ``:`` on Windows, which is why a slice is a path rather than ``key=value``.

The S6c run (0.4956) and its re-measure (0.5436) were logged by a scratch script with these names;
this module replaces it, so a later run logs the same names without anyone keeping that script.

Nothing here imports ``mlflow`` at module level: the metric and tag builders are plain functions
the tests check without the package, and only `log_run` needs a server.
"""

from __future__ import annotations

import json
import math
import os
from collections.abc import Callable, Mapping, Sequence
from contextlib import contextmanager
from pathlib import Path
from typing import Any

EXPERIMENT = "yip-drawing"
STAGE = "drawing"
#: A sweep trial's ``status`` when it trained every step it was given (`sweep.py` writes it; defined
#: here because `sweep` imports `evaluate`, which imports this module).
TRIAL_COMPLETE = "complete"
CARD_PATH = Path(__file__).resolve().parent / "CARD.md"
#: MLflow's own limit on a metric or param name's characters, applied to the parts this module
#: does not choose (a slice value, a variant name). Anything else becomes ``_``.
_ALLOWED = set("-_. /")


def metric_part(text: str) -> str:
    """One segment of a metric name, safe for MLflow on every client OS."""
    cleaned = "".join(ch if ch.isalnum() or ch in _ALLOWED - {"/"} else "_" for ch in str(text))
    if not cleaned:
        raise ValueError(f"{text!r} leaves nothing to name a metric with")
    return cleaned


def slice_metric_name(key: str, value: str, metric: str) -> str:
    """``slice/<key>/<value>/<metric>``, the name `model-development.md` fixes."""
    return f"slice/{metric_part(key)}/{metric_part(value)}/{metric_part(metric)}"


def _numbers(prefix: str, values: Mapping[str, Any]) -> dict[str, float]:
    # `bool` is an `int`; a flag is not a measurement and would log as 0/1.
    out: dict[str, float] = {}
    for k, v in values.items():
        if isinstance(v, int | float) and not isinstance(v, bool):
            _put(out, f"{prefix}{metric_part(k)}", float(v))
    return out


def _put(metrics: dict[str, float], name: str, value: float) -> None:
    """Add one metric, refusing a name already taken.

    Cleaning a name can make two different ones equal (``a:b`` and ``a_b``), and MLflow would keep
    whichever was logged last without a word -- a number silently replaced by its neighbour's.
    """
    if name in metrics:
        raise ValueError(f"two metrics would both be logged as {name!r}; rename one of the sources")
    metrics[name] = value


def _merge(*parts: Mapping[str, float]) -> dict[str, float]:
    merged: dict[str, float] = {}
    for part in parts:
        for name, value in part.items():
            _put(merged, name, value)
    return merged


def run_tags(result: Mapping[str, Any], *, owner: str, kind: str) -> dict[str, str]:
    """The seven comparison tags, plus what kind of file the run copies.

    ``where`` is the record's own ``where`` if it has one (`cloud_train` writes it, because that run
    is logged later from another machine), else ``$YIP_WHERE``, else ``local``: only a Vertex job
    sets it, and a wrong ``local`` is the safer error, because a registered model has to be a
    Vertex run.
    """
    if not owner.strip():
        raise ValueError("--owner is required with --mlflow: runs from six machines are told apart by it")
    return {
        "stage": STAGE,
        "owner": owner,
        "data_version": str(result["data_version"]),
        # The stability summary does not record its commit; "unknown" says so rather than guessing.
        "git_sha": str(result.get("git_sha") or "unknown"),
        "base_model": str(result["encoder"]),
        "gate_group": STAGE,
        # A cloud run records where it ran in its own file (`cloud_train`), because it is logged later
        # from a machine whose environment says local; the file wins over the logger's environment.
        "where": str(result.get("where") or os.environ.get("YIP_WHERE", "local")),
        "kind": kind,
        # Whether the code differed from `git_sha` when the run started: a sha alone over-claims.
        # `None` is what the CLIs write when git failed or timed out; it must read "unknown", not "none".
        "git_dirty": "unknown" if result.get("git_dirty") is None else str(result["git_dirty"]).lower(),
        # Whether `check_gate` may read the file at all. Only S6c's whole-test-split file is; a
        # `val` run is diagnostic and stability never is.
        "gate_eligible": str(bool(result.get("gate_eligible", False))).lower(),
    }


def run_params(result: Mapping[str, Any]) -> dict[str, str]:
    """Every setting the file records that changes a number. Nested settings are flattened one level.

    MLflow keeps params as strings, so a nested value is JSON rather than Python's ``repr``, which a
    reader could not parse back.
    """
    params: dict[str, str] = {}
    for key in ("encoder", "encoder_revision", "split", "device", "dtype", "prompt_count", "prompts_sha256"):
        if key in result:
            params[key] = str(result[key])
    if "license" in result:
        params["license"] = ",".join(result["license"])
    # `candidate` (S6d-2a): whose weights were scored, so a candidate run is never read as the baseline.
    for group in ("scoring", "preprocessing", "candidate"):
        for key, value in (result.get(group) or {}).items():
            text = json.dumps(value, sort_keys=True) if isinstance(value, dict | list) else str(value)
            params[f"{group}.{metric_part(key)}"] = text
    return params


def accuracy_metrics(result: Mapping[str, Any]) -> dict[str, float]:
    """S6c's file: ``overall``, ``baseline/…``, the run's size and time, and every slice.

    ``drawing_top5_acc`` is logged from ``overall``, never the top-level copy: that copy exists only
    when the file is gate-eligible, and a probe run must still be comparable with a full one.
    """
    metrics = _merge(_numbers("", result["overall"]), _numbers("baseline/", result["baseline"]))
    if "seconds" in result:
        _put(metrics, "seconds", float(result["seconds"]))
    for entry in result["slices"]:
        for metric, value in _numbers("", entry["metrics"]).items():
            _put(metrics, slice_metric_name(entry["key"], entry["value"], metric), value)
        _put(metrics, slice_metric_name(entry["key"], entry["value"], "n"), float(entry["n"]))
    return metrics


def stability_metrics(summary: Mapping[str, Any]) -> dict[str, float]:
    """S6c2's summary: ``stability/<variant>/<figure>`` and ``stability/<a>_to_<b>/<figure>``.

    A pair is named ``as_published->greyscale`` in the file; ``>`` is not a legal metric character,
    so the arrow becomes ``_to_``.
    """
    parts = [_numbers(f"stability/{metric_part(v)}/", stats) for v, stats in summary["variants"].items()]
    parts += [
        _numbers(f"stability/{metric_part(pair.replace('->', '_to_'))}/", stats)
        for pair, stats in summary["pairs"].items()
    ]
    metrics = _merge(*parts)
    _put(metrics, "drawings", float(summary["drawings"]))
    if "seconds" in summary:
        _put(metrics, "seconds", float(summary["seconds"]))
    return metrics


#: The occlusion summary's figures that are logged. The per-drawing maps are in the file, not here.
OCCLUSION_FIGURES = ("top3_share_median", "top3_share_undefined", "inked_patches_median", "max_drop_median")


def _prompt_names(result: Mapping[str, Any]) -> dict[str, tuple[str, str]]:
    """``prompt:<template>`` perturbation → (``prompt_<n>``, template), numbered in file order.

    One function for both the metrics and the params, so the number on a metric always names the
    template in the param of the same number.
    """
    keys = [name for name in result["perturbations"] if name.startswith("prompt:")]
    return {key: (f"prompt_{n}", key.removeprefix("prompt:")) for n, key in enumerate(keys)}


def sensitivity_metrics(result: Mapping[str, Any]) -> dict[str, float]:
    """S6f's summary: ``sensitivity/<perturbation>/<figure>``, ``sensitivity/occlusion/<figure>``
    and ``baseline_top5_acc``.

    The names are the ones S6f's own logger used for runs ``d99d75b5`` and ``dfaee7e2``, so those
    runs stay comparable with every later one. A prompt is ``prompt_<n>``, because a template has
    ``{``, ``}`` and spaces in it; the template itself is the param of the same number. An
    occlusion figure that is ``None`` (no map defined it) is left out, not logged as 0; one that is
    absent from the file raises ``KeyError``, because the file is malformed.
    """
    prompts = _prompt_names(result)
    parts = [{"baseline_top5_acc": float(result["baseline_top5_acc"])}]
    for name, figures in result["perturbations"].items():
        segment = prompts[name][0] if name in prompts else metric_part(name)
        parts.append(_numbers(f"sensitivity/{segment}/", figures))
    occluded = result["occlusion"]
    parts.append(
        _numbers(
            "sensitivity/occlusion/",
            {key: occluded[key] for key in OCCLUSION_FIGURES if occluded[key] is not None},
        )
    )
    return _merge(*parts)


def sensitivity_params(result: Mapping[str, Any]) -> dict[str, str]:
    """What S6f's file records beyond `run_params`: the templates, the sample and its seed, the render."""
    params = {number: template for number, template in _prompt_names(result).values()}
    params |= {"sample": str(result["drawings"]), "seed": str(result["seed"])}
    if "shipped_prompt_template" in result:
        params["shipped_prompt_template"] = str(result["shipped_prompt_template"])
    if "render" in result:
        params["render"] = json.dumps(result["render"], sort_keys=True)
    return params


def train_metrics(record: Mapping[str, Any]) -> dict[str, float]:
    """S6d-1's ``train.json``: the run's size and time, the last loss, the in-loop ``val`` check and
    peak VRAM. The loss curve itself is a series (`train_series`), not one number per step here."""
    metrics = _numbers(
        "",
        {
            key: record[key]
            for key in (
                "steps",
                "seconds",
                "trained_drawings",
                "val_top5_start",
                "val_top5_end",
                "peak_vram_bytes",
            )
            if record.get(key) is not None
        },
    )
    if record["history"]:
        _put(metrics, "final_loss", float(record["history"][-1][1]))
    return metrics


def train_params(record: Mapping[str, Any]) -> dict[str, str]:
    """The training settings (the search space, `model-development.md` step 5), the prompt and why it
    stopped."""
    params = {f"train.{metric_part(k)}": str(v) for k, v in record["train_config"].items()}
    params |= {
        "prompt_template": str(record["prompt_template"]),
        "stopped_by": str(record["stopped_by"]),
        "data_uri": str(record["data_uri"]),
    }
    if record.get("image_uri"):
        # The image the run trained in (a cloud run records it), so runs filter by it in MLflow.
        params["image_uri"] = str(record["image_uri"])
    return params


def train_series(record: Mapping[str, Any]) -> dict[str, list[tuple[int, float]]]:
    """The loss every ``log_every`` steps, as ``loss`` at each step."""
    return {"loss": [(int(step), float(loss)) for step, loss in record["history"]]}


def _no_series(result: Mapping[str, Any]) -> dict[str, list[tuple[int, float]]]:
    return {}


#: Figures of a judged country's test that the group table already logs under the same name.
_TESTS_ALREADY_IN_GROUP = frozenset({"drawings"})


def bias_result(report: Mapping[str, Any]) -> dict[str, Any]:
    """S6g's report as `log_run` reads it: the scoring run's settings lifted to the top level.

    `bias_report.report_to_json` keeps them under ``provenance``, and `run_tags` / `run_params` read
    the top level. The report's own keys never share a name with them. Refused, as the other kinds'
    files are, when the file does not say which data and encoder it scored: a present-but-``None``
    key would otherwise become the tag ``"None"`` on the shared server.

    ``log_run(kind="bias", result=bias_result(json.load(bias.json)), ...)`` rebuilds a run from the
    ``eval/`` copy of the file.
    """
    # A key the report could not fill is dropped, not lifted as ``None``: `run_params` would log the
    # param "None" (and `",".join` would fail on a missing licence).
    provenance = {k: v for k, v in (report.get("provenance") or {}).items() if v is not None}
    missing = [key for key in ("data_version", "encoder") if provenance.get(key) in (None, "")]
    if missing:
        raise ValueError(f"the report's provenance lacks {missing}: it is not a bias report from `evaluate`")
    return provenance | dict(report)


def bias_metrics(report: Mapping[str, Any]) -> dict[str, float]:
    """S6g's report, as `bias_report.report_to_json` writes it: the overall rates, the verdict counts,
    and ``slice/country_code/<code>/<figure>`` and ``slice/label/<label>/<figure>``.

    Built from the JSON, not from the DataFrames behind it, so the run can be rebuilt from its
    ``eval/`` copy (see `bias_result`). The verdicts are booleans and are not measurements, so they
    are logged as counts here and as the list of codes in `bias_params`. A judged country's test
    repeats its ``drawings``; that copy is skipped, not logged twice. The category extremes are
    omitted when no category was judged (the report writes NaN there).
    """
    country, category = report["country"], report["category"]
    low, high = category["spread"]  # null (or NaN, from an older file) when no category is judged
    extremes = {
        name: float(figure)
        for name, figure in (("category_top5_min", low), ("category_top5_max", high))
        if figure is not None
    }
    parts = [
        _numbers("", report["overall"]),
        {
            "countries_judged": float(country["judged"]),
            "countries_named": float(len(country["named"])),
            "countries_raw_named": float(len(country["raw_named"])),
            "categories_judged": float(category["judged"]),
            **{name: value for name, value in extremes.items() if not math.isnan(value)},  # an old NaN
        },
    ]
    for key, groups, index in (
        ("country_code", country["by_group"], "country_code"),
        ("label", category["by_group"], "label"),
    ):
        for group in groups:
            figures = {k: v for k, v in group.items() if k != index}
            parts.append(
                {slice_metric_name(key, group[index], k): v for k, v in _numbers("", figures).items()}
            )
    for test in country["tests"]:
        figures = {k: v for k, v in test.items() if k != "country_code" and k not in _TESTS_ALREADY_IN_GROUP}
        parts.append(
            {
                slice_metric_name("country_code", test["country_code"], k): v
                for k, v in _numbers("", figures).items()
            }
        )
    bar = report.get("bar")
    if bar is not None:
        parts.append({"bar_rejected": float(len(bar["rejected"])), "bar_checked": float(len(bar["checked"]))})
    return _merge(*parts)


def bias_params(report: Mapping[str, Any]) -> dict[str, str]:
    """What S6g's report records beyond `run_params`: its thresholds, its verdicts and its own commit.

    The tag ``git_sha`` is the scoring run's, so the run sits beside its accuracy run; the commit of
    the code that computed the statistics is ``report_git_sha``.
    """
    country = report["country"]
    params = {
        "alpha": str(report["alpha"]),
        "small_slice": str(report["small_slice"]),
        "named_countries": ",".join(country["named"]),
        "raw_named_countries": ",".join(country["raw_named"]),
        "report_git_sha": str(report.get("report_git_sha") or "unknown"),
        **({"rows_sha256": str(report["rows_sha256"])} if report.get("rows_sha256") else {}),
        "report_git_dirty": "unknown"
        if report.get("report_git_dirty") is None
        else str(report["report_git_dirty"]).lower(),
    }
    template = (report.get("provenance") or {}).get("prompt_template")
    if template is not None:
        params["prompt_template"] = str(template)
    bar = report.get("bar")
    if bar is not None:
        # S6d-2b: a candidate's report held to CARD.md's bar against the baseline's.
        params["bar_passes"] = str(bool(bar["passes"])).lower()
        params["bar_rejected_countries"] = ",".join(bar["rejected"])
        params["bar_checked_countries"] = ",".join(sorted(bar["checked"]))
        params["bar_baseline_rows_sha256"] = str(bar.get("baseline_rows_sha256") or "unknown")
    return params


@contextmanager
def tracked_run(*, experiment: str, run_name: str, tags: Mapping[str, str]):
    """Shared lazy run lifecycle for model areas with their own live optimizer metrics.

    KAN-42's diffusion trainer cannot use the drawing-specific metric builders in ``log_run``.
    Both paths share this lifecycle instead of adding another MLflow run-start site.
    """
    from primer._conventions import REQUIRED_TAGS

    missing = REQUIRED_TAGS - tags.keys()
    if missing:
        raise ValueError(f"missing required tracking tags: {sorted(missing)}")
    import mlflow

    mlflow.set_experiment(experiment)
    with mlflow.start_run(run_name=run_name, tags=dict(tags)) as run:
        yield run


def log_run(
    *,
    kind: str,
    result: Mapping[str, Any],
    metrics_path: Path,
    owner: str,
    run_name: str,
    card_path: Path = CARD_PATH,
    extra_artifacts: Sequence[Path] = (),
) -> str:
    """Log one run copying ``metrics_path`` and return its id.

    ``extra_artifacts`` are logged beside the metrics file, under ``eval/``: S6g2's rows file, which
    the report was computed from. Each must exist before the run starts.

    ``SERIES[kind]``, when the kind has one, logs per-step points as metrics with a step: only
    ``train`` has one (its loss curve), and every other kind logs no points.

    ``kind`` is ``accuracy``, ``stability``, ``sensitivity``, ``bias``, ``train``, ``compare`` or
    ``sweep``. The experiment is ``MLFLOW_EXPERIMENT_NAME`` if set, else ``yip-drawing``; the server
    is ``MLFLOW_TRACKING_URI``, which for the shared server is the IAP tunnel
    (`docs/runbooks/mlflow-server.md`).
    """
    if kind not in BUILDERS:
        raise ValueError(f"kind must be one of {sorted(BUILDERS)}, not {kind!r}")
    build_metrics, build_params = BUILDERS[kind]
    # Built before the import and before any run starts, so a malformed file fails without leaving
    # an empty run on the server.
    tags = run_tags(result, owner=owner, kind=kind)
    params = run_params(result)
    for key, value in build_params(result).items():
        # The same key from both builders must agree: two values for one param would be a silent
        # choice of one of them.
        if key in params and params[key] != value:
            raise ValueError(f"param {key!r} is {params[key]!r} in the file's settings and {value!r} here")
        params[key] = value
    metrics = build_metrics(result)
    for artifact in extra_artifacts:
        if not Path(artifact).is_file():
            raise ValueError(f"artifact {str(artifact)!r} does not exist; nothing was logged")
    series = SERIES.get(kind, _no_series)(result)

    import mlflow

    with tracked_run(
        experiment=os.environ.get("MLFLOW_EXPERIMENT_NAME", EXPERIMENT), run_name=run_name, tags=tags
    ) as run:
        mlflow.log_params(params)
        mlflow.log_metrics(metrics)
        for name, points in series.items():
            for step, point in points:
                mlflow.log_metric(name, point, step=step)
        mlflow.log_artifact(str(metrics_path), artifact_path="eval")
        mlflow.log_artifact(str(card_path))
        for artifact in extra_artifacts:
            mlflow.log_artifact(str(artifact), artifact_path="eval")
        return str(run.info.run_id)


def _no_params(result: Mapping[str, Any]) -> dict[str, str]:
    return {}


def compare_metrics(verdict: Mapping[str, Any]) -> dict[str, float]:
    """S6i's ``verdict.json``: the two top-5 figures, the gain, the bar's counts and the collapse figures.

    The decisions themselves are booleans and are params (`compare_params`), not measurements.
    """
    metrics = _numbers(
        "",
        {
            key: verdict[key]
            for key in ("baseline_top5", "candidate_top5", "top5_gain", "target")
            if verdict.get(key) is not None
        },
    )
    _put(metrics, "bias_rejected", float(len(verdict["bias_rejected"])))
    _put(metrics, "bias_checked", float(len(verdict["bias_checked"])))
    for variant, figures in (verdict.get("collapse") or {}).items():
        for name, pair in figures.items():
            for side in ("baseline", "candidate"):
                value = pair.get(side)
                if isinstance(value, int | float) and not isinstance(value, bool):
                    _put(metrics, f"collapse/{metric_part(variant)}/{metric_part(name)}/{side}", float(value))
    return metrics


def compare_params(verdict: Mapping[str, Any]) -> dict[str, str]:
    """The decision and what it was taken between: promote, why, and the baseline files' hashes."""
    params = {
        "promote": str(bool(verdict["promote"])).lower(),
        "beats": str(bool(verdict["beats"])).lower(),
        "bias_passes": str(bool(verdict["bias_passes"])).lower(),
        "meets_target": "unknown"
        if verdict.get("meets_target") is None
        else str(verdict["meets_target"]).lower(),
        "bias_rejected_countries": ",".join(verdict["bias_rejected"]),
        "reason": str(verdict["reason"]),
    }
    for name, sha in (verdict.get("baseline_files") or {}).items():
        params[f"baseline.{metric_part(name)}_sha256"] = str(sha)
    return params


def sweep_metrics(result: Mapping[str, Any]) -> dict[str, float]:
    """S6k's ``sweep.json``: each trial's ``val`` top-5, the winner's, the seed spread, the main effects."""
    metrics: dict[str, float] = {}
    for trial in result["trials"]:
        # Only a complete trial's ``val`` top-5 is comparable: one the clock stopped trained fewer steps.
        keys = (
            ("val_top5_end", "val_top5_start", "seconds")
            if trial["status"] == TRIAL_COMPLETE
            else ("seconds",)
        )
        for key in keys:
            value = trial.get(key)
            if isinstance(value, int | float) and not isinstance(value, bool):
                _put(metrics, f"trial/{metric_part(trial['id'])}/{key}", float(value))
    winner = result.get("winner")
    if winner is not None:
        _put(metrics, "winner/val_top5_end", float(winner["val_top5_end"]))
        for key in ("range", "sd"):
            value = result["seed_spread"].get(key)
            if value is not None:
                _put(metrics, f"seed_spread/{key}", float(value))
        for setting, effect in result["main_effects"].items():
            # An effect from a grid with a missing cell is not comparable (`sweep.read_against_noise`
            # does not read it), so it is not logged as a measurement either; `balanced` is the param.
            if not effect.get("balanced", True):
                continue
            for level, mean in effect["means"].items():
                if mean is not None:
                    _put(metrics, f"effect/{metric_part(setting)}/{metric_part(level)}", float(mean))
            if effect["range"] is not None:
                _put(metrics, f"effect/{metric_part(setting)}/range", float(effect["range"]))
    _put(metrics, "trials_failed", float(len(result["failed"])))
    return metrics


def sweep_params(result: Mapping[str, Any]) -> dict[str, str]:
    """The search space, the fixed settings, the winner's settings and how each effect reads against noise."""
    config = result["sweep_config"]
    params = {
        "sweep_name": str(config["name"]),
        "grid": json.dumps(config["grid"], sort_keys=True),
        "trial_overrides": json.dumps(config["trial"], sort_keys=True),
        "replicate_seeds": json.dumps(config["replicate_seeds"]),
        "val_size": str(result["val_size"]),
        "failed": ",".join(result["failed"]),
    }
    for key in ("max_country_share", "batch_size", "max_steps", "warmup_steps", "seed"):
        if key in result["base"]:
            params[f"base.{key}"] = str(result["base"][key])
    winner = result.get("winner")
    if winner is not None:
        params["winner"] = str(winner["id"])
        for key in ("learning_rate", "weight_decay"):
            params[f"winner.{key}"] = str(winner[key])
        for setting, verdict in result["noise_verdicts"].items():
            params[f"effect.{metric_part(setting)}"] = verdict
        # Decisions are params as a lowercase boolean (`compare_params`): whether every grid cell
        # completed, and per setting whether the best value may lie beyond the grid.
        params["balanced"] = str(
            all(e.get("balanced", True) for e in result["main_effects"].values())
        ).lower()
        for setting, flag in (result.get("winner_at_edge") or {}).items():
            params[f"winner_at_edge.{metric_part(setting)}"] = str(bool(flag)).lower()
    return params


#: Each kind of file: how its metrics are named, and the params it records beyond `run_params`.
BUILDERS: dict[
    str,
    tuple[Callable[[Mapping[str, Any]], dict[str, float]], Callable[[Mapping[str, Any]], dict[str, str]]],
] = {
    "accuracy": (accuracy_metrics, _no_params),
    "stability": (stability_metrics, _no_params),
    "sensitivity": (sensitivity_metrics, sensitivity_params),
    "train": (train_metrics, train_params),
    "bias": (bias_metrics, bias_params),
    "compare": (compare_metrics, compare_params),
    "sweep": (sweep_metrics, sweep_params),
}

#: Kinds that also log a per-step series (a metric with a step), and how it is built.
SERIES: dict[str, Callable[[Mapping[str, Any]], dict[str, list[tuple[int, float]]]]] = {"train": train_series}
