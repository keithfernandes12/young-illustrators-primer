"""Compare the small pretrained models over a temperature x max_new_tokens grid, and pick one.

    python -m primer.story.grid --config src/primer/story/configs/story_grid.yaml --owner <github-user>
    python -m primer.story.grid --print-dvc-tags     # the value for the image's DVC_TAGS build argument

For every model and every grid point it runs the validation requests, logs **one MLflow run** to the
local git-ignored store (tags as `model-development` section 2 lists), then applies the selection rule
fixed in the config **before** any run, and writes to `out`:

- `metrics.json` -- the contract shape: the selected configuration's gated keys in `overall`, the
  named baseline configuration's in `baseline`, per-slice rows, and every metric in `details`;
- `grid_results.json` -- every run's params, metrics and per-request word counts, plus the sensitivity
  spreads;
- `charts/*.png` -- the comparison bar chart and the temperature sweep (if matplotlib is installed).

Run on the member's Mac (MPS), or from the story image (`src/primer/story/Dockerfile`, which names the
mount for the requests and the MLflow store); never in CI and never as a cloud job. Every run records
the commit (`git_sha`, `git_dirty`, from `primer._git`) and the data pointers (`dvc/<dataset>`). In the
image there is no `.git`, so both come from what the build baked in: `PRIMER_GIT_SHA` and
`PRIMER_DVC_TAGS` (PR #124 review F2). The model loader and the logger
are injectable, which is how `tests/story/test_grid.py` runs the whole grid with a stub model.
"""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import os
import re
import subprocess
import sys
import time
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Protocol

import yaml

from primer._git import git_state
from primer.story.data import ValidationRequest, read_requests
from primer.story.evaluate import metrics_file, run_requests, summarise
from primer.story.model import HFChatBackend, ModelSpec
from primer.story.sensitivity import explain
from primer.story.slices import slice_metrics
from primer.story.writer import ChatBackend, GenerationSettings, LLMStoryWriter

ROOT = Path(__file__).resolve().parents[3]
PACKAGE = Path(__file__).resolve().parent
#: Set in the story image at build time (`--print-dvc-tags`): JSON with `data_version` and the
#: `dvc/<dataset>` tags, since an installed package has no `.git` to read them from.
DVC_ENV = "PRIMER_DVC_TAGS"
#: Set in the story image at build time: "true" if the tree it was built from had uncommitted changes
#: under src/, "false" if not. Read only when git itself cannot tell.
DIRTY_ENV = "PRIMER_GIT_DIRTY"
SHORT_SHA1 = re.compile(r"[0-9a-f]{12}")
DATASETS = ("stories_text", "storybook_pages", "word_lists")


@dataclass(frozen=True)
class GridConfig:
    raw: dict[str, Any]

    @property
    def models(self) -> list[ModelSpec]:
        return [ModelSpec(**m) for m in self.raw["models"]]

    def points(self) -> list[tuple[ModelSpec, float, int]]:
        grid = self.raw["grid"]
        return [(m, float(t), int(n)) for m in self.models
                for t, n in itertools.product(grid["temperature"], grid["max_new_tokens"])]


def load_config(path: Path) -> GridConfig:
    return GridConfig(yaml.safe_load(path.read_text(encoding="utf-8")))


class RunLogger(Protocol):
    def log_run(self, name: str, tags: dict[str, str], params: dict[str, Any], metrics: dict[str, float],
                artifact: dict[str, Any]) -> str:
        """Record one run; return its id."""
        ...

    def log_files(self, name: str, tags: dict[str, str], paths: Sequence[Path]) -> str:
        """Record a run holding `paths` as artifacts (the grid's metrics.json and charts); return its id."""
        ...


class MlflowLogger:
    """Logs to MLflow. Imported lazily: `mlflow` comes from the `story` extra.

    MLflow 3 refuses the plain `file:` store (maintenance mode), so the local store is SQLite. With a
    database backend the artifact root must be given when the experiment is created, or MLflow puts
    artifacts in `./mlruns` under whatever directory the run started from.
    """

    def __init__(self, tracking_uri: str, experiment: str, artifact_location: str | None = None) -> None:
        import mlflow

        mlflow.set_tracking_uri(tracking_uri)
        location = Path(artifact_location).resolve().as_uri() if artifact_location else None
        existing = mlflow.get_experiment_by_name(experiment)
        if existing is None:
            mlflow.create_experiment(experiment, artifact_location=location)
        elif location is not None and existing.artifact_location != location:
            # The store keeps the absolute root it was created with. A run from another directory or
            # host (the image at /work, a member's checkout) would write its artifacts there, outside
            # the mount, and lose them silently after an hour of grid (PR #124 review F3).
            raise ValueError(
                f"MLflow experiment {experiment!r} in {tracking_uri} stores its artifacts at "
                f"{existing.artifact_location}, but this run would put them at {location}. Run from the "
                "directory that created it, or pass --experiment with a name of its own: the image's "
                "documented run uses --experiment yip-story-image, and a moved checkout needs a new name "
                "(or a fresh .local-data/mlflow.db).")
        mlflow.set_experiment(experiment)
        self._mlflow = mlflow

    def log_run(self, name: str, tags: dict[str, str], params: dict[str, Any], metrics: dict[str, float],
                artifact: dict[str, Any]) -> str:
        with self._mlflow.start_run(run_name=name) as active:
            self._mlflow.set_tags(tags)
            self._mlflow.log_params({k: str(v) for k, v in params.items()})
            self._mlflow.log_metrics(metrics)
            self._mlflow.log_dict(artifact, "results.json")
            return str(active.info.run_id)

    def log_files(self, name: str, tags: dict[str, str], paths: Sequence[Path]) -> str:
        with self._mlflow.start_run(run_name=name) as active:
            self._mlflow.set_tags(tags)
            for path in paths:
                self._mlflow.log_artifact(
                    str(path), artifact_path=path.parent.name if path.parent.name == "charts" else None
                )
            return str(active.info.run_id)


def git_sha() -> str:
    """The story code's commit, from the shared `primer._git` (which falls back to `$PRIMER_GIT_SHA`
    where there is no git, as in the image). Kept as a name because `retrain.py` (PR #104) imports it."""
    return git_state(PACKAGE)[0]


def git_tags() -> dict[str, str]:
    """`git_sha` and `git_dirty`: "true" or "false". Where git cannot tell, as in the image, the build's
    `$PRIMER_GIT_DIRTY` if it is "true" or "false", else "unknown", so a build from an uncommitted tree
    does not pass for its commit."""
    sha, dirty = git_state(PACKAGE)
    if dirty is not None:
        return {"git_sha": sha, "git_dirty": str(dirty).lower()}
    baked = os.environ.get(DIRTY_ENV, "").strip().lower()
    return {"git_sha": sha, "git_dirty": baked if baked in {"true", "false"} else "unknown"}


def _flat_metrics(summary: dict[str, float | None], slices: list[dict[str, Any]]) -> dict[str, float]:
    """MLflow metrics: every summary value, plus `slice/<key>=<value>/<metric>` (with `=` made safe)."""
    flat = {k: float(v) for k, v in summary.items() if v is not None}
    for row in slices:
        for metric, value in row["metrics"].items():
            if value is not None:
                flat[f"slice/{row['key']}_{row['value']}/{metric}"] = float(value)
    return flat


def select(
    runs: Sequence[dict[str, Any]], rule: dict[str, Any], size_rank: dict[str, int]
) -> dict[str, Any] | None:
    """Apply the config's selection rule. Returns the chosen run, or None if no run is eligible.

    1. Eligible: `success_rate >= min_success_rate`, `returned_safety_violation_rate <= max_...` and
       `raw_safety_flag_rate <= max_raw_safety_flag_rate`. The returned-violation filter is zero by
       construction while the judge is the writer's own guardrail, so on its own it could never
       exclude a run (review Q2); the raw flag rate -- how often the model *tried* to write something
       unsafe -- is the filter that bites until an independent classifier exists.
    2. Best `primary` metric.
    3. Among eligible runs within `tie_margin` of the best, order by each tie-breaker in turn
       (higher is better, except `p95_latency_s` and `model_size_rank`, where lower is better).
    """
    eligible = [
        r
        for r in runs
        if (r["metrics"].get("success_rate") or 0.0) >= rule["min_success_rate"]
        and (r["metrics"].get("returned_safety_violation_rate") or 0.0)
        <= rule["max_returned_safety_violation_rate"]
        and (r["metrics"].get("raw_safety_flag_rate") or 0.0) <= rule.get("max_raw_safety_flag_rate", 1.0)
    ]
    if not eligible:
        return None
    primary = rule["primary"]
    best = max(r["metrics"][primary] for r in eligible)
    contenders = [r for r in eligible if r["metrics"][primary] >= best - rule["tie_margin"]]
    lower_is_better = {"p95_latency_s", "model_size_rank"}

    def key(run: dict[str, Any]) -> tuple[float, ...]:
        parts = []
        for breaker in rule["tie_breakers"]:
            if breaker == "model_size_rank":
                value = float(size_rank[run["params"]["model"]])
            else:
                value = float(run["metrics"].get(breaker) or 0.0)
            parts.append(value if breaker in lower_is_better else -value)
        return tuple(parts)

    return min(contenders, key=key)


def limit_requests(requests: Sequence[ValidationRequest], n: int | None) -> list[ValidationRequest]:
    """The first `n` requests (all of them when `n` is None). The file is written round-robin by source,
    with ages cycling within each source, so a prefix keeps both balanced."""
    if n is not None and n < 1:
        raise ValueError("max_requests must be at least 1")
    return list(requests if n is None else requests[:n])


def config_params(raw: dict[str, Any]) -> dict[str, str]:
    """The whole config as MLflow params (review Q3; model-development section 2): scalars as text,
    lists and mappings (models, grid, baseline, selection rule) as JSON."""
    return {key: value if isinstance(value, str) else json.dumps(value, sort_keys=True)
            for key, value in raw.items()}


def dvc_tags(data_version: str) -> dict[str, str]:
    """`dvc/<dataset>` tags: a short SHA-1 of each data pointer file as committed at the `data-<version>`
    git tag, which pins the exact object versions the data came from.

    Where git cannot show a pointer (no git, as in the image, or no such tag in this clone), the value
    baked into `$PRIMER_DVC_TAGS` at build time is used, but only if it was taken for this same
    `data_version`; otherwise "unavailable".
    """
    baked = _baked_dvc_tags(data_version)
    tags = {}
    for dataset in DATASETS:
        key = f"dvc/{dataset}"
        try:
            out = subprocess.run(["git", "show", f"data-{data_version}:data/{dataset}.dvc"], cwd=ROOT,
                                 capture_output=True, check=False, timeout=10)
        except (OSError, subprocess.SubprocessError):
            out = None
        if out is not None and out.returncode == 0:
            tags[key] = hashlib.sha1(out.stdout).hexdigest()[:12]
        else:
            tags[key] = baked.get(key, "unavailable")
    return tags


def _baked_dvc_tags(data_version: str) -> dict[str, str]:
    """`$PRIMER_DVC_TAGS` if it was taken for `data_version`, else nothing: a value baked for another
    data version must not be recorded as this one's. Never raises on a malformed value."""
    try:
        baked = json.loads(os.environ.get(DVC_ENV) or "{}")
    except json.JSONDecodeError:
        return {}
    if not isinstance(baked, dict) or baked.get("data_version") != data_version:
        return {}
    return {f"dvc/{d}": baked[f"dvc/{d}"] for d in DATASETS
            if isinstance(baked.get(f"dvc/{d}"), str) and SHORT_SHA1.fullmatch(baked[f"dvc/{d}"])}


def dvc_tags_for_build(data_version: str) -> str:
    """The `DVC_TAGS` build argument: this clone's `dvc/<dataset>` tags for `data_version`, as JSON."""
    return json.dumps({"data_version": data_version, **dvc_tags(data_version)}, sort_keys=True)


def run_grid(
    config: GridConfig,
    requests: Sequence[ValidationRequest],
    backend_for: Callable[[ModelSpec], ChatBackend],
    logger: RunLogger,
    owner: str,
    sha: str,
    extra_tags: dict[str, str] | None = None,
    clock: Callable[[], float] = time.perf_counter,
) -> dict[str, Any]:
    """Run every grid point, log each, select, and return the full report (nothing written to disk).

    `clock` times each request; tests pass a fake one so latency, and anything chosen by latency, is
    deterministic (review F12).
    """
    raw = config.raw
    backends: dict[str, ChatBackend] = {}
    runs: list[dict[str, Any]] = []
    base_params = config_params(raw)
    for spec, temperature, max_new_tokens in config.points():
        if spec.name not in backends:  # one backend per model, created once (review F11)
            backends[spec.name] = backend_for(spec)
        backend = backends[spec.name]
        settings = GenerationSettings(temperature=temperature, max_new_tokens=max_new_tokens,
                                      top_p=float(raw["top_p"]), seed=int(raw["seed"]))
        writer = LLMStoryWriter(backend=backend, settings=settings, max_attempts=int(raw["max_attempts"]))
        results = run_requests(writer, requests, clock=clock)
        summary = summarise(results)
        slices = slice_metrics(results, summarise)
        params = {"model": spec.name, "temperature": temperature, "max_new_tokens": max_new_tokens,
                  "revision": spec.revision, "top_p": raw["top_p"], "seed": raw["seed"],
                  "max_attempts": raw["max_attempts"], "n_requests": len(requests)}
        tags = {"stage": "story", "owner": owner, "data_version": str(raw["data_version"]), "git_sha": sha,
                "base_model": f"{spec.repo}@{spec.revision}", "gate_group": "story", "where": "local",
                "level_source": str(raw["level_source"]), **(extra_tags or {})}
        name = f"{spec.name}-t{temperature}-n{max_new_tokens}"
        run_id = logger.log_run(name, tags, {**{f"config/{k}": v for k, v in base_params.items()}, **params},
                                _flat_metrics(summary, slices),
                                {"results": [asdict(r) for r in results], "slices": slices})
        # Per-request word counts (ids and counts only, no story text) so retrain.py can bound the noise of a
        # gain over requests, the unit that was sampled (PR #104 review F16).
        words = [[r.request_id, r.words_wanted, r.words_found] for r in results]
        runs.append({"name": name, "run_id": run_id, "params": params, "metrics": summary, "slices": slices,
                     "words": words})

    size_rank = {m.name: i for i, m in enumerate(config.models)}
    chosen = select(runs, raw["selection"], size_rank)
    base = raw["baseline"]
    baseline = next((r for r in runs if r["params"]["model"] == base["model"]
                     and r["params"]["temperature"] == float(base["temperature"])
                     and r["params"]["max_new_tokens"] == int(base["max_new_tokens"])), None)
    if baseline is None:
        raise ValueError("the baseline configuration is not one of the grid points")
    # With no eligible run, `overall` stays empty, so the gate sees the story keys as missing rather
    # than reading the baseline's numbers as if a model had been selected (review F6).
    if chosen is not None:
        model = next(m for m in config.models if m.name == chosen["params"]["model"])
        model_uri, overall, slices = (
            f"hf://{model.repo}@{model.revision}",
            chosen["metrics"],
            chosen["slices"],
        )
    else:
        model_uri, overall, slices = "none: no configuration passed the selection rule", {}, []
    metrics = metrics_file(
        model_uri=model_uri, data_version=str(raw["data_version"]), git_sha=sha,
        overall=overall, baseline=baseline["metrics"], slices=slices,
        details={"selected": chosen["name"] if chosen else None,
                 "selected_run_id": chosen["run_id"] if chosen else None,
                 "baseline_config": baseline["name"], "baseline_run_id": baseline["run_id"],
                 "metrics": chosen["metrics"] if chosen else None, "baseline_metrics": baseline["metrics"],
                 "selection_rule": raw["selection"]},
    )
    return {"runs": runs, "selected": chosen["name"] if chosen else None, "baseline": baseline["name"],
            "metrics": metrics, "sensitivity": explain(runs)}


def write_outputs(report: dict[str, Any], out: Path) -> list[Path]:
    """metrics.json, grid_results.json and (if matplotlib is present) the charts."""
    out.mkdir(parents=True, exist_ok=True)
    (out / "metrics.json").write_text(json.dumps(report["metrics"], indent=2) + "\n", encoding="utf-8")
    (out / "grid_results.json").write_text(json.dumps(
        {k: report[k] for k in ("runs", "selected", "baseline", "sensitivity")}, indent=2) + "\n",
        encoding="utf-8")
    written = [out / "metrics.json", out / "grid_results.json"]
    try:
        from primer.story.charts import write_charts
    except ImportError:  # matplotlib is in the `story` extra only
        return written
    return written + write_charts(report["runs"], out / "charts")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--config", type=Path, default=Path(__file__).parent / "configs" / "story_grid.yaml")
    parser.add_argument("--owner", help="GitHub username, for the MLflow `owner` tag (required to run)")
    parser.add_argument("--requests", type=Path, help="overrides the config's requests file")
    parser.add_argument(
        "--experiment",
        help="overrides the config's MLflow experiment; the image's documented "
        "run uses its own, since an experiment keeps the absolute artifact root it was made with",
    )
    parser.add_argument(
        "--print-dvc-tags",
        action="store_true",
        help="print the image's DVC_TAGS build argument for the config's data version, and exit",
    )
    args = parser.parse_args(argv)

    config = load_config(args.config)
    if args.print_dvc_tags:
        value = dvc_tags_for_build(str(config.raw["data_version"]))
        if "unavailable" in value:
            print(f"warning: a data pointer is unavailable for data-{config.raw['data_version']} in this "
                  "clone (git fetch --tags?); the image will record it as unavailable", file=sys.stderr)
        print(value)
        return 0
    if not args.owner:
        parser.error("--owner is required to run the grid")
    requests_path = args.requests or Path(config.raw["requests"])
    requests = limit_requests(read_requests(requests_path), config.raw.get("max_requests"))
    print(f"{len(requests)} requests x {len(config.points())} configurations")
    logger = MlflowLogger(
        str(config.raw["mlflow_tracking_uri"]),
        args.experiment or str(config.raw["experiment"]),
        config.raw.get("mlflow_artifact_location"),
    )
    git = git_tags()
    sha = git["git_sha"]
    tags = {"git_dirty": git["git_dirty"], **dvc_tags(str(config.raw["data_version"])),
            **requests_tags(requests_path, len(requests))}
    report = run_grid(config, requests, HFChatBackend, logger, owner=args.owner, sha=sha, extra_tags=tags)
    return finish(report, logger, Path(config.raw["out"]), args.owner, sha, tags,
                  inputs=request_inputs(requests_path))


def manifest_path_for(requests_path: Path) -> Path:
    """Where `primer.story.data.main` writes the manifest for a requests file."""
    return requests_path.with_suffix(".manifest.json")


def requests_tags(requests_path: Path, used: int) -> dict[str, str]:
    """Tags naming exactly what was scored (PR #36 review F5).

    - `requests_sha256`: the first 16 hex characters of the whole requests file's SHA-256.
    - `requests_used`: how many requests, from the start of the file.
    - `tinystories_files` / `tinystories_generations`: the TinyStories subset the requests were built
      from, read from the manifest. `data_version` alone would overstate the input, since only part
      of TinyStories was read. "unknown" if there is no manifest.
    """
    tags = {"requests_sha256": hashlib.sha256(requests_path.read_bytes()).hexdigest()[:16],
            "requests_used": str(used)}
    manifest = manifest_path_for(requests_path)
    if manifest.exists():
        files = json.loads(manifest.read_text(encoding="utf-8")).get("tinystories_files", [])
        tags["tinystories_files"] = str(len(files))
        tags["tinystories_generations"] = ",".join(str(f.get("generation")) for f in files) or "none"
    else:
        tags["tinystories_files"] = tags["tinystories_generations"] = "unknown"
    return tags


def request_inputs(requests_path: Path) -> list[Path]:
    """The requests file and, if present, its manifest: logged on the summary run (review F5)."""
    manifest = manifest_path_for(requests_path)
    return [requests_path, *([manifest] if manifest.exists() else [])]


def finish(report: dict[str, Any], logger: RunLogger, out: Path, owner: str, sha: str,
           extra_tags: dict[str, str], inputs: Sequence[Path] = ()) -> int:
    """Write the outputs, log them and `inputs` as one `grid-summary` run (review F3, PR #36 review F5),
    print the outcome.

    Exits 2 when no configuration passed the selection rule, so a script cannot mistake that for success.
    """
    paths = [*write_outputs(report, out), *inputs]
    # The section 2 tags too (review F16): this is the run that holds metrics.json.
    summary_tags = {
        "stage": "story",
        "owner": owner,
        "git_sha": sha,
        "gate_group": "story",
        "where": "local",
        "data_version": str(report["metrics"]["data_version"]),
        "base_model": str(report["metrics"]["model_uri"]),
        "kind": "grid-summary",
        "selected": str(report["selected"]),
        "baseline": report["baseline"],
        **extra_tags,
    }
    summary_id = logger.log_files("grid-summary", summary_tags, paths)
    for path in paths:
        print(path)
    print(f"summary run: {summary_id}")
    if report["selected"] is None:
        print(f"no configuration passed the selection rule (baseline: {report['baseline']})")
        return 2
    print(f"selected: {report['selected']} (baseline: {report['baseline']})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
