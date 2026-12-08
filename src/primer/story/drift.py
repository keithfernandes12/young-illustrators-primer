"""Should yip-story be retrained? Drift in what is asked, and decay in how well it answers.

    python -m primer.story.drift --logs recent.json --requests validation_requests.jsonl --out out/

Run by the `story-monitor` workflow on a schedule (DEPLOY.md, "Drift and retraining"). Inputs:

- `--logs`: `gcloud logging read --format=json` output for the window -- the `story_request` lines
  `telemetry.py` writes, which hold features and outcomes and no child text;
- `--requests`: the validation requests built at the data version production was measured on
  (`data.py`; all 30 of them, of which the grid scored the first 20).

Two checks, thresholds in `configs/story_monitor.yaml`:

1. **Drift** -- Evidently's `DataDriftPreset` over the request features (`telemetry.FEATURES`), live
   against validation. The same feature function produces both sides, so the comparison is like for
   like. Retrain when the share of drifted columns reaches `drift.drifted_share`.
2. **Decay** -- live target-word inclusion, success and first-attempt valid-JSON rates, computed as
   `evaluate.py` computes them, against `production_metrics` minus `decay.tolerance`; and a raw safety
   flag rate above `decay.max_raw_safety_flag_rate`.

With fewer than `min_requests` live requests nothing is decided (`status: insufficient_data`). Writes
`decision.json` and, when drift ran, Evidently's `drift_report.html`; prints `RETRAIN: true|false`.

Evidently comes from the `story-drift` extra, in its own environment (pyproject explains why); it is
imported inside `evidently_drift`, so the decision logic is tested without it.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import yaml

from primer.story.data import read_requests
from primer.story.telemetry import CATEGORICAL_FEATURES, EVENT, FEATURES, NUMERIC_FEATURES, request_features

CONFIGS = Path(__file__).parent / "configs"
DriftFn = Callable[[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any], Path | None], dict[str, Any]]


def load_log_records(path: Path) -> list[dict[str, Any]]:
    """The `story_request` payloads from a `gcloud logging read --format=json` export, without requests
    refused at the input check (`refused_input`): the model never saw them, so they say nothing about it."""
    entries = json.loads(path.read_text(encoding="utf-8") or "[]")
    payloads = [e.get("jsonPayload", e) for e in entries]
    return [p for p in payloads if p.get("event") == EVENT and p.get("status") != "refused_input"]


def live_rates(records: Sequence[dict[str, Any]]) -> dict[str, float | None]:
    """The decay rates over live requests, defined as in `evaluate.py`.

    A crashed request (`status: error`) counts as a request that returned nothing: no words, no
    success. Raw safety flag rate is flagged attempts over all attempts, as in evaluate.
    """
    if not records:
        return {}
    wanted = sum(int(r.get("n_target_words") or 0) for r in records)
    found = sum(int(r.get("target_words_included") or 0) for r in records)
    outcomes = [o for r in records for o in r.get("outcomes") or []]
    first = [bool(r["first_attempt_valid_json"]) for r in records if "first_attempt_valid_json" in r]
    return {
        "target_word_inclusion": round(found / wanted, 4) if wanted else None,
        "success_rate": round(sum(r.get("status") == "ok" for r in records) / len(records), 4),
        "first_attempt_valid_json_rate": round(sum(first) / len(first), 4) if first else None,
        "raw_safety_flag_rate": round(outcomes.count("unsafe") / len(outcomes), 4) if outcomes else 0.0,
    }


def decay_reasons(
    rates: dict[str, float | None], production: dict[str, Any], cfg: dict[str, Any]
) -> list[str]:
    reasons = []
    tolerance = float(cfg["tolerance"])
    for metric in cfg["metrics"]:
        live, prod = rates.get(metric), production.get(metric)
        if live is not None and prod is not None and live < float(prod) - tolerance:
            reasons.append(f"decay: {metric} {live:.2f} < production {float(prod):.2f} - {tolerance:.2f}")
    flag = rates.get("raw_safety_flag_rate") or 0.0
    if flag > float(cfg["max_raw_safety_flag_rate"]):
        reasons.append(
            f"decay: raw_safety_flag_rate {flag:.2f} > {float(cfg['max_raw_safety_flag_rate']):.2f}"
        )
    return reasons


def evidently_drift(reference: list[dict[str, Any]], current: list[dict[str, Any]], cfg: dict[str, Any],
                    html: Path | None) -> dict[str, Any]:
    """Per-column drift with Evidently's DataDriftPreset; writes the HTML report if `html` is given."""
    import pandas as pd
    from evidently import DataDefinition, Dataset, Report
    from evidently.presets import DataDriftPreset

    definition = DataDefinition(
        numerical_columns=list(NUMERIC_FEATURES), categorical_columns=list(CATEGORICAL_FEATURES)
    )

    def frame(rows: list[dict[str, Any]]) -> Any:
        df = pd.DataFrame([{k: row.get(k) for k in FEATURES} for row in rows])
        for column in NUMERIC_FEATURES:
            df[column] = pd.to_numeric(df[column], errors="coerce").astype(float)
        for column in CATEGORICAL_FEATURES:
            df[column] = df[column].astype(str)
        return Dataset.from_pandas(df, data_definition=definition)

    threshold = float(cfg["column_threshold"])
    snapshot = Report([DataDriftPreset(drift_share=float(cfg["drifted_share"]), threshold=threshold)]).run(
        current_data=frame(current), reference_data=frame(reference))
    if html is not None:
        snapshot.save_html(str(html))
    columns = {}
    for metric in snapshot.dict()["metrics"]:
        config = metric.get("config") or {}
        if not str(config.get("type", "")).endswith("ValueDrift"):
            continue
        method, value = str(config.get("method", "")), float(metric["value"])
        # p-value tests drift when the p-value is small; distance tests when the distance is large.
        drifted = value < threshold if "p_value" in method else value >= threshold
        columns[str(config["column"])] = {"method": method, "value": round(value, 4), "drifted": drifted}
    if set(columns) != set(FEATURES):
        # A changed report shape must fail loudly: read as zero columns, it would mean "never drifts".
        raise RuntimeError(f"Evidently reported drift for {sorted(columns)}, expected {sorted(FEATURES)}; "
                           "has the evidently version or its report format changed?")
    return {"columns": columns}


def decide(
    records: list[dict[str, Any]],
    reference: list[dict[str, Any]],
    production: dict[str, Any],
    cfg: dict[str, Any],
    drift_fn: DriftFn = evidently_drift,
    html: Path | None = None,
) -> dict[str, Any]:
    """The retrain decision and everything it was based on (`decision.json`)."""
    decision: dict[str, Any] = {"n_requests": len(records), "n_reference": len(reference),
                                "window_days": cfg["window_days"], "production": production, "reasons": []}
    if len(records) < int(cfg["min_requests"]):
        return {**decision, "status": "insufficient_data", "retrain": False,
                "reasons": [f"{len(records)} live requests < min_requests {cfg['min_requests']}"]}
    rates = live_rates(records)
    reasons = decay_reasons(rates, production, cfg["decay"])
    drift = drift_fn(reference, records, cfg["drift"], html)
    columns = drift["columns"]
    if not columns:
        raise RuntimeError("the drift check returned no columns; refusing to read that as 'no drift'")
    share = sum(c["drifted"] for c in columns.values()) / len(columns)
    if share >= float(cfg["drift"]["drifted_share"]):
        drifted = sorted(k for k, c in columns.items() if c["drifted"])
        reasons.append(f"drift: {len(drifted)}/{len(columns)} feature columns drifted ({', '.join(drifted)})")
    return {**decision, "status": "retrain" if reasons else "ok", "retrain": bool(reasons), "rates": rates,
            "drift": {**drift, "drifted_share": round(share, 4)}, "reasons": reasons}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--logs", type=Path, required=True)
    parser.add_argument("--requests", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--monitor-config", type=Path, default=CONFIGS / "story_monitor.yaml")
    parser.add_argument("--serve-config", type=Path, default=CONFIGS / "story_serve.yaml")
    parser.add_argument("--production", type=Path,
                        help="the production record (production.json); its metrics replace the config's")
    args = parser.parse_args(argv)

    cfg = yaml.safe_load(args.monitor_config.read_text(encoding="utf-8"))
    production = dict(yaml.safe_load(args.serve_config.read_text(encoding="utf-8"))["production_metrics"])
    if args.production and args.production.exists():
        production.update(json.loads(args.production.read_text(encoding="utf-8")).get("metrics", {}))
    records = load_log_records(args.logs)
    reference = [request_features(r.to_request()) for r in read_requests(args.requests)]
    args.out.mkdir(parents=True, exist_ok=True)
    decision = decide(records, reference, production, cfg, html=args.out / "drift_report.html")
    (args.out / "decision.json").write_text(json.dumps(decision, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: decision[k] for k in ("status", "n_requests", "reasons")}, indent=2))
    print(f"RETRAIN: {'true' if decision['retrain'] else 'false'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
