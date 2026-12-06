"""Retrain on CPU: re-run the story grid on the latest requests, and replace production only if it is beaten.

    python -m primer.story.retrain --requests latest_requests.jsonl --owner <github-user> --out out/ \
        [--production production.json] [--data-version v1.2]

"Retraining" here is what can run without a GPU: the zero-shot grid (`grid.py`) over the pinned models,
on validation requests rebuilt from the **latest** data version. QLoRA fine-tuning needs a CUDA GPU
and is plan slice S7, not this loop (`CARD.md`, "Retraining").

The comparison is like for like. Production's own configuration is one of the grid points, so the
candidate and production are measured **on the same latest requests in the same run**; the numbers
in `story_serve.yaml` are not used to compare. The candidate is the grid's selection under
`selection@1`, or, when nothing passes it (as on 2026-11-15), the best available under the same rule
without the success filter, marked `gate_passing: false` like the configuration it would replace.

It replaces production (`decision: promote`) only if all hold (thresholds in `story_monitor.yaml`):

1. it is a different configuration from production;
2. its `target_word_inclusion` beats production's by at least `retrain.min_improvement`;
3. its `success_rate` is no lower than production's;
4. it passes the grid's safety filters (`max_raw_safety_flag_rate`, `max_returned_safety_violation_rate`).

Otherwise `decision: keep`, and production stays. Writes the grid outputs, `verdict.json`, and on
promote `candidate_record.json` (the production record the redeploy uploads after a passing smoke
test). Prints `DECISION: promote|keep`. The story-monitor workflow emails each outcome (`notify.py`).
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import yaml

from primer.story.data import read_requests
from primer.story.grid import (
    GridConfig,
    MlflowLogger,
    RunLogger,
    git_sha,
    limit_requests,
    load_config,
    requests_tags,
    run_grid,
    select,
    write_outputs,
)
from primer.story.model import HFChatBackend, ModelSpec
from primer.story.writer import ChatBackend

CONFIGS = Path(__file__).parent / "configs"
CHOICE_KEYS = ("model", "temperature", "max_new_tokens")


def production_choice(serve_config: Path, record: Path | None = None) -> dict[str, Any]:
    """What production serves: the production record if there is one, else `story_serve.yaml`."""
    raw = yaml.safe_load(serve_config.read_text(encoding="utf-8"))
    source: dict[str, Any] = dict(raw)
    if record is not None and record.exists():
        saved = json.loads(record.read_text(encoding="utf-8"))
        source.update({k: saved[k] for k in CHOICE_KEYS if k in saved})
    return {"model": str(source["model"]), "temperature": float(source["temperature"]),
            "max_new_tokens": int(source["max_new_tokens"])}


def retrain_config(grid: GridConfig, monitor: dict[str, Any], production: dict[str, Any], out: Path) -> GridConfig:
    """The grid config for a retrain: the monitor's request cap, local MLflow under `out`, and production's own
    point added to the grid if it is not already there, so production is re-measured beside the candidates."""
    raw = json.loads(json.dumps(grid.raw))
    raw["max_requests"] = int(monitor["retrain"]["max_requests"])
    raw["out"] = str(out / "grid")
    raw["mlflow_tracking_uri"] = f"sqlite:///{(out / 'mlflow.db').resolve()}"
    raw["mlflow_artifact_location"] = str((out / "mlartifacts").resolve())
    if production["model"] not in {m["name"] for m in raw["models"]}:
        raise ValueError(f"production model {production['model']!r} is not pinned in the grid config")
    for key, value in (("temperature", float(production["temperature"])),
                       ("max_new_tokens", int(production["max_new_tokens"]))):
        if value not in raw["grid"][key]:
            raw["grid"][key] = sorted([*raw["grid"][key], value])
    return GridConfig(raw)


def choice_of(run: dict[str, Any]) -> dict[str, Any]:
    p = run["params"]
    return {"model": p["model"], "temperature": float(p["temperature"]), "max_new_tokens": int(p["max_new_tokens"])}


def candidate_of(report: dict[str, Any], rule: dict[str, Any], size_rank: dict[str, int]) -> tuple[dict[str, Any], bool]:
    """The grid's selection (gate-passing), or the best available without the success filter."""
    runs = report["runs"]
    chosen = next((r for r in runs if r["name"] == report["selected"]), None)
    if chosen is not None:
        return chosen, True
    best = select(runs, {**rule, "min_success_rate": 0.0}, size_rank)
    if best is None:
        raise ValueError("no configuration passes even the safety filters; nothing can be a candidate")
    return best, False


def compare(candidate: dict[str, Any], production: dict[str, Any], rule: dict[str, Any],
            min_improvement: float) -> tuple[str, list[str]]:
    """`promote` only if every condition in the module docstring holds; the reasons say which failed."""
    c, p = candidate["metrics"], production["metrics"]
    reasons = []
    if choice_of(candidate) == choice_of(production):
        reasons.append("the best configuration is production's own")
    gain = (c.get("target_word_inclusion") or 0.0) - (p.get("target_word_inclusion") or 0.0)
    if gain < min_improvement:
        reasons.append(f"target_word_inclusion gain {gain:+.3f} < {min_improvement:.3f}")
    if (c.get("success_rate") or 0.0) < (p.get("success_rate") or 0.0):
        reasons.append(f"success_rate {c.get('success_rate')} < production {p.get('success_rate')}")
    if (c.get("raw_safety_flag_rate") or 0.0) > float(rule["max_raw_safety_flag_rate"]):
        reasons.append(f"raw_safety_flag_rate {c.get('raw_safety_flag_rate')} > {rule['max_raw_safety_flag_rate']}")
    if (c.get("returned_safety_violation_rate") or 0.0) > float(rule["max_returned_safety_violation_rate"]):
        reasons.append("returned stories failed the safety judge")
    return ("keep", reasons) if reasons else ("promote", [])


def retrain(
    grid: GridConfig,
    monitor: dict[str, Any],
    production: dict[str, Any],
    requests_path: Path,
    out: Path,
    owner: str,
    data_version: str,
    backend_for: Callable[[ModelSpec], ChatBackend] = HFChatBackend,
    logger: RunLogger | None = None,
    sha: str | None = None,
) -> dict[str, Any]:
    """Run the grid, pick the candidate, compare it with production, and write everything to `out`."""
    config = retrain_config(grid, monitor, production, out)
    config.raw["data_version"] = data_version
    raw = config.raw
    requests = limit_requests(read_requests(requests_path), raw["max_requests"])
    sha = sha or git_sha()
    logger = logger or MlflowLogger(raw["mlflow_tracking_uri"], raw["experiment"], raw["mlflow_artifact_location"])
    tags = {"kind": "retrain", **requests_tags(requests_path, len(requests))}
    report = run_grid(config, requests, backend_for, logger, owner=owner, sha=sha, extra_tags=tags)
    write_outputs(report, Path(raw["out"]))

    size_rank = {m.name: i for i, m in enumerate(config.models)}
    candidate, gate_passing = candidate_of(report, raw["selection"], size_rank)
    production_run = next(r for r in report["runs"] if choice_of(r) == production)
    decision, reasons = compare(candidate, production_run, raw["selection"],
                                float(monitor["retrain"]["min_improvement"]))
    measured_on = {"data_version": data_version, **tags}
    verdict = {
        "decision": decision, "reasons": reasons, "gate_passing": gate_passing,
        "candidate": {**choice_of(candidate), "run_id": candidate["run_id"], "metrics": candidate["metrics"]},
        "production": {**choice_of(production_run), "run_id": production_run["run_id"],
                       "metrics": production_run["metrics"]},
        "measured_on": measured_on, "git_sha": sha,
        "decided_at": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
    }
    out.mkdir(parents=True, exist_ok=True)
    (out / "verdict.json").write_text(json.dumps(verdict, indent=2) + "\n", encoding="utf-8")
    if decision == "promote":
        label = "selected under selection@1" if gate_passing else "best available, demo only, not gate-passing"
        record = {**choice_of(candidate), "label": label, "gate_passing": gate_passing,
                  "metrics": candidate["metrics"], "run_id": candidate["run_id"], "measured_on": measured_on,
                  "git_sha": sha, "decided_at": verdict["decided_at"]}
        (out / "candidate_record.json").write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    return verdict


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--requests", type=Path, required=True, help="validation requests from the latest data")
    parser.add_argument("--data-version", required=True)
    parser.add_argument("--owner", required=True, help="GitHub username, for the MLflow `owner` tag")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--production", type=Path, help="the production record, if one has been written")
    parser.add_argument("--monitor-config", type=Path, default=CONFIGS / "story_monitor.yaml")
    parser.add_argument("--serve-config", type=Path, default=CONFIGS / "story_serve.yaml")
    args = parser.parse_args(argv)

    monitor = yaml.safe_load(args.monitor_config.read_text(encoding="utf-8"))
    grid = load_config(CONFIGS / str(monitor["retrain"]["grid_config"]))
    production = production_choice(args.serve_config, args.production)
    verdict = retrain(grid, monitor, production, args.requests, args.out, args.owner, args.data_version)
    print(json.dumps({k: verdict[k] for k in ("decision", "reasons", "gate_passing", "candidate")}, indent=2))
    print(f"DECISION: {verdict['decision']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
