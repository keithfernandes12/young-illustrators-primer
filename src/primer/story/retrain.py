"""Retrain on CPU: re-run the story grid on the latest requests, and propose a candidate only if it beats
production.

    python -m primer.story.retrain --requests latest_requests.jsonl --owner <github-user> --out out/ \
        [--production production.json] [--data-version v1.2]

"Retraining" here is what can run without a GPU: the zero-shot grid (`grid.py`) over the pinned models,
on validation requests rebuilt from the **latest** data version. QLoRA fine-tuning needs a CUDA GPU
and is plan slice S7, not this loop (`CARD.md`, "Retraining").

The comparison is like for like. Production's own configuration is one of the grid points, so the
candidate and production are measured **on the same latest requests in the same run**; the numbers
in `story_serve.yaml` are not used to compare. The candidate is the grid's selection under
`selection@1`, or, when nothing passes it (as on 2026-11-15), the best available under the same rule
without the success filter. `selection_passing` says which. Neither is release-gated: this loop runs no
golden gate, so the record keeps `gate_passing: false`, the meaning it has in `story_serve.yaml`.

It proposes the candidate (`decision: propose`) only if all hold (thresholds in `story_monitor.yaml`):

1. it is a different configuration from production;
2. its `target_word_inclusion` beats production's by at least `retrain.min_improvement`, and that gain is
   not request-level noise: a paired bootstrap over the requests (`gain_lower_bound`) puts its lower
   bound above zero. Requests, not words, are the unit: a request's words share one prompt and one story,
   so they rise and fall together (PR #104 review F16). Too few requests (`retrain.min_requests`) or
   target words (`retrain.min_target_words`) propose nothing;
3. its `success_rate` is no lower than production's;
4. it passes the grid's safety filters (`max_raw_safety_flag_rate`, `max_returned_safety_violation_rate`).

Otherwise `decision: keep`, and production stays. **Nothing here promotes** (PR #104 review F4). A
proposal is emailed (`notify.py proposed`), and its canary is deployed at 0% traffic. A person then
approves the promotion (DEPLOY.md, "Drift and retraining"), as for every deploy. Writes the grid
outputs, `verdict.json`, and on a proposal `candidate_record.json`: the production record that is
uploaded only after the promotion. Prints `DECISION: propose|keep`.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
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
# The label a served choice carries (`/health`, the 200 and 422 bodies). Both say "demo only": nothing on
# CPU is release-gated, and deploy.sh's smoke test refuses a label without it.
DEMO_LABEL = "best available, demo only, not gate-passing"
SELECTED_LABEL = "selected under selection@1, demo only, not release-gated"


def production_choice(serve_config: Path, record: Path | None = None) -> dict[str, Any]:
    """What production serves: the production record if there is one, else `story_serve.yaml`."""
    raw = yaml.safe_load(serve_config.read_text(encoding="utf-8"))
    source: dict[str, Any] = dict(raw)
    if record is not None and record.exists():
        saved = json.loads(record.read_text(encoding="utf-8"))
        source.update({k: saved[k] for k in CHOICE_KEYS if k in saved})
    return {"model": str(source["model"]), "temperature": float(source["temperature"]),
            "max_new_tokens": int(source["max_new_tokens"])}


def retrain_config(
    grid: GridConfig, monitor: dict[str, Any], production: dict[str, Any], out: Path
) -> GridConfig:
    """The grid config for a retrain: the monitor's request cap, local MLflow under `out`, and
    production's own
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
    return {
        "model": p["model"],
        "temperature": float(p["temperature"]),
        "max_new_tokens": int(p["max_new_tokens"]),
    }


def candidate_of(
    report: dict[str, Any], rule: dict[str, Any], size_rank: dict[str, int]
) -> tuple[dict[str, Any], bool]:
    """The grid's selection (True: it passed selection@1), or the best available without the success
    filter."""
    runs = report["runs"]
    chosen = next((r for r in runs if r["name"] == report["selected"]), None)
    if chosen is not None:
        return chosen, True
    best = select(runs, {**rule, "min_success_rate": 0.0}, size_rank)
    if best is None:
        raise ValueError("no configuration passes even the safety filters; nothing can be a candidate")
    return best, False


def gain_lower_bound(candidate: dict[str, Any], production: dict[str, Any], alpha: float,
                     draws: int, seed: int) -> float:
    """The `alpha` quantile of the candidate's inclusion gain over production, bootstrapped over requests.

    Both runs answered the same requests, so each draw resamples request ids with replacement and takes
    the same ids from both (paired): what one request makes easy or hard for both configurations cancels.
    A request keeps all its words together, so words in one story that succeed or fail together are not
    counted as independent evidence. Deterministic for a given `seed`.
    """
    cand = {rid: (wanted, found) for rid, wanted, found in candidate["words"]}
    prod = {rid: (wanted, found) for rid, wanted, found in production["words"]}
    if len(cand) != len(candidate["words"]) or len(prod) != len(production["words"]):
        # A dict would drop a repeated id silently and the runs could still look matched (review T24).
        raise ValueError("a request id appears twice; the bootstrap needs one entry per request")
    if cand.keys() != prod.keys() or any(cand[i][0] != prod[i][0] for i in cand):
        raise ValueError("candidate and production were not measured on the same requests")
    if not cand:
        raise ValueError("no requests to bootstrap over")
    ids = sorted(cand)
    wanted = np.array([cand[i][0] for i in ids], dtype=float)
    diff = np.array([cand[i][1] - prod[i][1] for i in ids], dtype=float)
    picks = np.random.default_rng(seed).integers(0, len(ids), size=(draws, len(ids)))
    gains = diff[picks].sum(axis=1) / np.maximum(wanted[picks].sum(axis=1), 1.0)
    return float(np.quantile(gains, alpha))


def compare(candidate: dict[str, Any], production: dict[str, Any], rule: dict[str, Any],
            settings: dict[str, Any], comparisons: int = 1) -> tuple[str, list[str], dict[str, Any] | None]:
    """`propose` only if every condition in the module docstring holds; the reasons say which failed.

    `settings` is `story_monitor.yaml`'s `retrain` block. `comparisons` is how many configurations the
    candidate was picked from besides production: the noise test's `alpha` is split across them
    (Bonferroni), since the best of several is more likely than one to beat production by luck.
    The third value is the noise test as run (lower bound, alpha, comparisons, draws), or None when an
    earlier condition already failed, so the approver sees the evidence and not only the gain (R-F11).
    """
    c, p = candidate["metrics"], production["metrics"]
    reasons = []
    tested: dict[str, Any] | None = None
    requests = len(production["words"])
    target_words = sum(wanted for _, wanted, _ in production["words"])
    if requests < int(settings["min_requests"]):
        reasons.append(
            f"only {requests} requests measured < {settings['min_requests']}: a gain could be noise"
        )
    if target_words < int(settings["min_target_words"]):
        reasons.append(f"only {target_words} target words measured < {settings['min_target_words']}: "
                       "a gain could be noise")
    if choice_of(candidate) == choice_of(production):
        reasons.append("the best configuration is production's own")
    gain = (c.get("target_word_inclusion") or 0.0) - (p.get("target_word_inclusion") or 0.0)
    min_improvement = float(settings["min_improvement"])
    if gain < min_improvement:
        reasons.append(f"target_word_inclusion gain {gain:+.3f} < {min_improvement:.3f}")
    elif not reasons:
        noise = settings["noise"]
        alpha = float(noise["alpha"]) / max(comparisons, 1)
        bound = gain_lower_bound(candidate, production, alpha, int(noise["draws"]), int(noise["seed"]))
        tested = {
            "lower_bound": round(bound, 4),
            "alpha": round(alpha, 6),
            "family_alpha": float(noise["alpha"]),
            "comparisons": max(comparisons, 1),
            "draws": int(noise["draws"]),
        }
        if bound <= 0:
            reasons.append(f"target_word_inclusion gain {gain:+.3f} is within request-level noise "
                           f"(bootstrap {alpha:.4f} quantile {bound:+.3f} <= 0)")
    if (c.get("success_rate") or 0.0) < (p.get("success_rate") or 0.0):
        reasons.append(f"success_rate {c.get('success_rate')} < production {p.get('success_rate')}")
    if (c.get("raw_safety_flag_rate") or 0.0) > float(rule["max_raw_safety_flag_rate"]):
        reasons.append(
            f"raw_safety_flag_rate {c.get('raw_safety_flag_rate')} > {rule['max_raw_safety_flag_rate']}"
        )
    if (c.get("returned_safety_violation_rate") or 0.0) > float(rule["max_returned_safety_violation_rate"]):
        reasons.append("returned stories failed the safety judge")
    return ("keep", reasons, tested) if reasons else ("propose", [], tested)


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
    logger = logger or MlflowLogger(
        raw["mlflow_tracking_uri"], raw["experiment"], raw["mlflow_artifact_location"]
    )
    tags = {"kind": "retrain", **requests_tags(requests_path, len(requests))}
    report = run_grid(config, requests, backend_for, logger, owner=owner, sha=sha, extra_tags=tags)
    write_outputs(report, Path(raw["out"]))

    size_rank = {m.name: i for i, m in enumerate(config.models)}
    candidate, selection_passing = candidate_of(report, raw["selection"], size_rank)
    production_run = next(r for r in report["runs"] if choice_of(r) == production)
    words = sum(len(r.target_words) for r in requests)
    decision, reasons, noise = compare(candidate, production_run, raw["selection"], monitor["retrain"],
                                       comparisons=len(report["runs"]) - 1)
    measured_on = {"data_version": data_version, "target_words": str(words), **tags}
    verdict = {
        "decision": decision, "reasons": reasons, "selection_passing": selection_passing,
        "candidate": {**choice_of(candidate), "run_id": candidate["run_id"], "metrics": candidate["metrics"]},
        "production": {**choice_of(production_run), "run_id": production_run["run_id"],
                       "metrics": production_run["metrics"]},
        "noise": noise, "measured_on": measured_on, "git_sha": sha,
        "decided_at": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
    }
    out.mkdir(parents=True, exist_ok=True)
    (out / "verdict.json").write_text(json.dumps(verdict, indent=2) + "\n", encoding="utf-8")
    if decision == "propose":
        label = SELECTED_LABEL if selection_passing else DEMO_LABEL
        record = {**choice_of(candidate), "label": label, "selection_passing": selection_passing,
                  "gate_passing": False,
                  "metrics": candidate["metrics"], "run_id": candidate["run_id"], "measured_on": measured_on,
                  "git_sha": sha, "decided_at": verdict["decided_at"]}
        (out / "candidate_record.json").write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    return verdict


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--requests", type=Path, required=True, help="validation requests from the latest data"
    )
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
    print(
        json.dumps(
            {k: verdict[k] for k in ("decision", "reasons", "selection_passing", "candidate")}, indent=2
        )
    )
    print(f"DECISION: {verdict['decision']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
