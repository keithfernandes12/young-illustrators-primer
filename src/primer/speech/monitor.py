"""Watch the deployed read-aloud worker for data drift and model decay, and say when to retrain.

The worker logs one JSON line per scored request with counts only -- clip length, page and heard
word counts, the misread rate, a runaway flag, status and latency -- never audio or words
(`worker.py`). This module reads an export of those lines (``gcloud logging read ... --format json``)
and compares a recent window with a **baseline**: the same records from the first window after a
deploy, saved with ``baseline``. Production labels do not exist (nobody transcribes children's
reading), so the signals are label-free:

- **Drift**, on the inputs: a two-sample Kolmogorov-Smirnov test per feature (clip length, page
  length, words heard against page words). Drift is declared when at least ``drifted_share`` of the
  features differ at ``p_value``.
- **Decay**, on the outputs: the runaway rate (Whisper's loop on young children), the mean misread
  rate against the baseline's, the share of 5xx answers, and p95 latency.
- **Hold-out re-score** (``holdout``): the served recogniser on labelled clips, against the WER it was
  registered with. The only labelled decay check, run on a schedule rather than per request.

``check`` and ``holdout`` each print ``MONITOR_RESULT: PASS|BREACH|INSUFFICIENT_DATA`` and
``RETRAIN: true|false`` and write the decision as JSON. A breach is what `retrain.py` acts on.
Thresholds live in ``configs/speech_monitor.yaml``.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections.abc import Callable, Iterable, Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import yaml

from primer.speech.worker import ROUTE_SCORE

MONITOR_CONFIG = Path(__file__).resolve().parent / "configs" / "speech_monitor.yaml"
#: Input features compared for drift. They describe what children send, not what the model says.
FEATURES = ("audio_s", "page_words", "heard_to_page_ratio")
#: How many values per feature a baseline keeps: enough for the test, small enough to commit.
BASELINE_SAMPLE = 2000

#: ``drift_test(baseline_values, current_values) -> p-value``.
DriftTest = Callable[[Sequence[float], Sequence[float]], float]


def ks_p_value(baseline: Sequence[float], current: Sequence[float]) -> float:
    from scipy.stats import ks_2samp

    return float(ks_2samp(baseline, current).pvalue)


def records(export: Iterable[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """The scoring records in a Cloud Logging export (entries carry ``jsonPayload``) or a list of lines."""
    out = []
    for entry in export:
        payload = entry.get("jsonPayload", entry)
        if payload.get("route") == ROUTE_SCORE and "status" in payload:
            out.append(dict(payload))
    return out


def _values(rows: Sequence[Mapping[str, Any]], feature: str) -> list[float]:
    return [
        float(r[feature])
        for r in rows
        if isinstance(r.get(feature), int | float) and not isinstance(r.get(feature), bool)
    ]


def _scored(rows: Sequence[Mapping[str, Any]]) -> list[Mapping[str, Any]]:
    return [r for r in rows if r.get("status") == 200]


def _p95(values: Sequence[float]) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, math.ceil(0.95 * len(ordered)) - 1)]


def summary(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """The decay figures for a window of records."""
    scored = _scored(rows)
    misread = _values(scored, "misread_rate")
    return {
        "requests": len(rows),
        "scored": len(scored),
        "runaway_rate": round(sum(bool(r.get("runaway")) for r in scored) / len(scored), 4)
        if scored
        else None,
        "misread_rate_mean": round(sum(misread) / len(misread), 4) if misread else None,
        "error_rate": round(sum(int(r["status"]) >= 500 for r in rows) / len(rows), 4) if rows else None,
        "p95_latency_ms": _p95(_values(scored, "latency_ms")),
    }


def baseline(rows: Sequence[Mapping[str, Any]], model_config: str | None = None) -> dict[str, Any]:
    """What ``check`` compares with: each feature's values (evenly thinned) and the decay figures."""
    scored = _scored(rows)
    features = {}
    for feature in FEATURES:
        values = _values(scored, feature)
        step = max(1, math.ceil(len(values) / BASELINE_SAMPLE))
        features[feature] = values[::step]
    configs = sorted({str(r.get("model_config")) for r in scored if r.get("model_config")})
    return {
        "created": datetime.now(UTC).isoformat(timespec="seconds"),
        "model_config": model_config or (configs[0] if len(configs) == 1 else None),
        "summary": summary(rows),
        "features": features,
    }


def decide(
    rows: Sequence[Mapping[str, Any]],
    base: Mapping[str, Any],
    rule: Mapping[str, Any],
    drift_test: DriftTest = ks_p_value,
) -> dict[str, Any]:
    """PASS, BREACH (with every reason) or INSUFFICIENT_DATA for one window against the baseline.

    A window under ``min_requests`` scored requests, or a baseline under it, judges nothing: a handful
    of children is not a distribution, and calling it drift would retrain on noise.
    """
    current = summary(rows)
    scored = _scored(rows)
    minimum = rule["min_requests"]
    if len(scored) < minimum or base["summary"]["scored"] < minimum:
        return {
            "result": "INSUFFICIENT_DATA",
            "retrain": False,
            "reasons": [
                f"need {minimum} scored requests; window has {len(scored)}, baseline {base['summary']['scored']}"
            ],
            "current": current,
        }
    reasons: list[str] = []
    drift: dict[str, dict[str, Any]] = {}
    for feature in rule["drift"]["features"]:
        now, then = _values(scored, feature), base["features"].get(feature, [])
        if len(now) < minimum or len(then) < minimum:
            continue
        p = drift_test(then, now)
        drift[feature] = {"p_value": round(p, 6), "drifted": p < rule["drift"]["p_value"]}
    drifted = [f for f, d in drift.items() if d["drifted"]]
    if drift and len(drifted) / len(drift) >= rule["drift"]["drifted_share"]:
        reasons.append(f"input drift in {drifted} (KS p < {rule['drift']['p_value']})")

    decay = rule["decay"]
    checks = (
        ("runaway_rate", current["runaway_rate"], decay["max_runaway_rate"], "above"),
        ("error_rate", current["error_rate"], decay["max_error_rate"], "above"),
        ("p95_latency_ms", current["p95_latency_ms"], decay["max_p95_latency_ms"], "above"),
    )
    for name, value, limit, _ in checks:
        if value is not None and value > limit:
            reasons.append(f"{name} {value} is above {limit}")
    then_misread = base["summary"].get("misread_rate_mean")
    if current["misread_rate_mean"] is not None and then_misread is not None:
        rise = current["misread_rate_mean"] - then_misread
        if rise > decay["max_misread_rate_rise"]:
            reasons.append(
                f"misread_rate_mean rose {rise:.4f} over the baseline's {then_misread} "
                f"(limit {decay['max_misread_rate_rise']})"
            )
    return {
        "result": "BREACH" if reasons else "PASS",
        "retrain": bool(reasons),
        "reasons": reasons,
        "drift": drift,
        "current": current,
        "baseline": {k: base["summary"].get(k) for k in ("scored", "runaway_rate", "misread_rate_mean")},
    }


def holdout_decision(current_wer: float, registered_wer: float, rule: Mapping[str, Any]) -> dict[str, Any]:
    """BREACH when the served model's WER on the hold-out rose more than ``max_wer_rise``."""
    rise = round(current_wer - registered_wer, 4)
    breach = rise > rule["max_wer_rise"]
    return {
        "result": "BREACH" if breach else "PASS",
        "retrain": breach,
        "reasons": [f"hold-out asr_wer {current_wer} is {rise} above the registered {registered_wer}"]
        if breach
        else [],
        "current_wer": current_wer,
        "registered_wer": registered_wer,
    }


def load_rule(path: Path = MONITOR_CONFIG) -> dict[str, Any]:
    return dict(yaml.safe_load(path.read_text(encoding="utf-8")))


def _write(decision: Mapping[str, Any], out: Path | None) -> int:
    if out is not None:
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(decision, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: decision[k] for k in ("result", "reasons")}))
    print(f"MONITOR_RESULT: {decision['result']}")
    print(f"RETRAIN: {str(decision['retrain']).lower()}")
    return 0


def _read_export(path: Path) -> list[dict[str, Any]]:
    data = json.loads(path.read_text(encoding="utf-8") or "[]")
    return records(data if isinstance(data, list) else [data])


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    commands = parser.add_subparsers(dest="command", required=True)
    base = commands.add_parser("baseline", help="save a baseline from a window of worker logs")
    base.add_argument("--logs", type=Path, required=True, help="gcloud logging read ... --format json")
    base.add_argument("--out", type=Path, required=True)
    check = commands.add_parser("check", help="compare a recent window with the baseline")
    check.add_argument("--logs", type=Path, required=True)
    check.add_argument("--baseline", type=Path, required=True)
    check.add_argument("--config", type=Path, default=MONITOR_CONFIG)
    check.add_argument("--out", type=Path)
    hold = commands.add_parser("holdout", help="re-score the served recogniser on labelled hold-out clips")
    hold.add_argument("--recognizer", type=Path, required=True, help="the served recognizer.json")
    hold.add_argument(
        "--registered-wer", type=float, required=True, help="asr_wer the version was registered with"
    )
    hold.add_argument("--model-dir", help="a local weights snapshot, as the worker mounts")
    hold.add_argument("--config", type=Path, default=MONITOR_CONFIG)
    hold.add_argument("--out", type=Path)
    args = parser.parse_args(argv)

    if args.command == "baseline":
        saved = baseline(_read_export(args.logs))
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(saved) + "\n", encoding="utf-8")
        print(f"BASELINE: {args.out} scored={saved['summary']['scored']}")
        return 0
    rule = load_rule(args.config)
    if args.command == "check":
        current = _read_export(args.logs)
        saved = json.loads(args.baseline.read_text(encoding="utf-8"))
        return _write(decide(current, saved, rule), args.out)

    from primer.speech.data import load_clips
    from primer.speech.evaluate import CONFIG, evaluate, load_config
    from primer.speech.model import RecognizerConfig, build

    settings = RecognizerConfig.from_dict(json.loads(args.recognizer.read_text(encoding="utf-8")))
    data = dict(load_config(CONFIG)["data"]) | {"max_clips": rule["holdout"]["max_clips"]}
    overall, _ = evaluate(
        build(settings, args.model_dir), load_clips(data), prompt_with_page=settings.prompt_with_page
    )
    return _write(holdout_decision(overall["asr_wer"], args.registered_wer, rule["holdout"]), args.out)


if __name__ == "__main__":
    sys.exit(main())
