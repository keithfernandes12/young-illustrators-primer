"""Watch the deployed read-aloud worker for data drift and model decay, and ask for retraining.

The worker logs one JSON line per scored request with counts only -- clip length, page and heard
word counts, the misread rate, a runaway flag, status and latency -- never audio or words
(`worker.py`). This module reads an export of those lines (``gcloud logging read ... --format json``)
and compares a recent window with a **baseline**: the same records from a window after a deploy,
saved with ``baseline``. Production labels do not exist (nobody transcribes children's reading), so
the signals are label-free:

- **Drift**, on the inputs children send: a two-sample Kolmogorov-Smirnov test per feature (clip
  length, page length). Drift is declared when at least ``drifted_share`` of them differ.
- **Decay**, on the model's outputs, each against the baseline's own value: the runaway rate
  (Whisper looping on young children), the mean misread rate, and the mean of words heard over page
  words (the model dropping words).
- **Operations**: the share of 5xx answers and p95 latency. An outage, judged on all requests
  with its own minimum, and reported but never a retraining request: retraining cannot fix it.

Only the baseline's model is judged: records from another ``model_config`` (a canary, or a model
promoted since the baseline) are left out, and a window with too few of the baseline's model reads
INSUFFICIENT_DATA rather than blaming one model for another's numbers.

``check`` prints ``MONITOR_RESULT: PASS|BREACH|INSUFFICIENT_DATA`` and ``RETRAIN: true|false`` and
writes the decision as JSON. ``request`` emails the owner a retraining request for a decision that
says ``RETRAIN: true``, at most once per ``request.cooldown_days``. Nothing here retrains or
deploys: a person runs `retrain.py` on the request. ``holdout`` re-scores the production model on
the clips it was registered on, with the serving image's pinned decoding stack, as a reproducibility
check. Thresholds: ``configs/speech_monitor.yaml``.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections.abc import Callable, Iterable, Mapping, Sequence
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import yaml

from primer._serving import p95
from primer.speech.worker import ROUTE_SCORE

MONITOR_CONFIG = Path(__file__).resolve().parent / "configs" / "speech_monitor.yaml"
#: Every feature a baseline keeps values for. Which of them are tested is ``drift.features``.
FEATURES = ("audio_s", "page_words", "heard_to_page_ratio")
#: How many values per feature a baseline keeps: enough for the test, small enough to commit.
BASELINE_SAMPLE = 2000

#: ``drift_test(baseline_values, current_values) -> p-value``.
DriftTest = Callable[[Sequence[float], Sequence[float]], float]
#: ``notify(subject, body) -> sent``; `primer.data.alerts.send_alert` in production.
Notifier = Callable[[str, str], bool]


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


def _mean(values: Sequence[float]) -> float | None:
    return round(sum(values) / len(values), 4) if values else None


def summary(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """The decay and operational figures for a window of records."""
    scored = _scored(rows)
    runaways = sum(bool(r.get("runaway")) for r in scored)
    errors = sum(int(r["status"]) >= 500 for r in rows)
    return {
        "requests": len(rows),
        "scored": len(scored),
        "runaways": runaways,
        "runaway_rate": round(runaways / len(scored), 4) if scored else None,
        "misread_rate_mean": _mean(_values(scored, "misread_rate")),
        "heard_to_page_ratio_mean": _mean(_values(scored, "heard_to_page_ratio")),
        "errors": errors,
        "error_rate": round(errors / len(rows), 4) if rows else None,
        "p95_latency_ms": p95(_values(scored, "latency_ms")),
    }


def baseline(rows: Sequence[Mapping[str, Any]], model_config: str | None = None) -> dict[str, Any]:
    """What ``check`` compares with: each feature's values (evenly thinned) and the summary.

    The baseline belongs to one model: ``model_config`` if given, else the only one in the window.
    A window holding several models' records is refused, so a baseline never mixes two models.
    """
    configs = sorted({str(r["model_config"]) for r in _scored(rows) if r.get("model_config")})
    if model_config is None:
        if len(configs) > 1:
            raise ValueError(f"the window holds several models {configs}: pass --model-config")
        model_config = configs[0] if configs else None
    own = [r for r in rows if model_config is None or r.get("model_config") in (model_config, None)]
    scored = _scored(own)
    features = {}
    for feature in FEATURES:
        values = _values(scored, feature)
        step = max(1, math.ceil(len(values) / BASELINE_SAMPLE))
        features[feature] = values[::step]
    return {
        "created": datetime.now(UTC).isoformat(timespec="seconds"),
        "model_config": model_config,
        "summary": summary(own),
        "features": features,
    }


def _operations(current: Mapping[str, Any], rule: Mapping[str, Any]) -> list[str]:
    ops = rule["operations"]
    reasons = []
    if current["errors"] >= rule["min_events"] and current["error_rate"] > ops["max_error_rate"]:
        reasons.append(
            f"error_rate {current['error_rate']} ({current['errors']} of {current['requests']}) "
            f"is above {ops['max_error_rate']}"
        )
    if current["p95_latency_ms"] is not None and current["p95_latency_ms"] > ops["max_p95_latency_ms"]:
        reasons.append(f"p95_latency_ms {current['p95_latency_ms']} is above {ops['max_p95_latency_ms']}")
    return reasons


def _model(
    scored: Sequence[Mapping[str, Any]],
    current: Mapping[str, Any],
    base: Mapping[str, Any],
    rule: Mapping[str, Any],
    drift_test: DriftTest,
) -> tuple[list[str], dict[str, dict[str, Any]]]:
    minimum = rule["min_requests"]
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

    decay, then = rule["decay"], base["summary"]
    rate, old_rate = current["runaway_rate"], then.get("runaway_rate") or 0.0
    if (
        rate is not None
        and current["runaways"] >= rule["min_events"]
        and rate - old_rate > decay["max_runaway_rise"]
    ):
        reasons.append(
            f"runaway_rate {rate} ({current['runaways']} of {current['scored']}) rose more than "
            f"{decay['max_runaway_rise']} over the baseline's {old_rate}"
        )
    for name, limit, sign in (
        ("misread_rate_mean", decay["max_misread_rate_rise"], 1),
        ("heard_to_page_ratio_mean", decay["max_heard_ratio_drop"], -1),
    ):
        now_value, old_value = current[name], then.get(name)
        if now_value is not None and old_value is not None and sign * (now_value - old_value) > limit:
            moved = "rose" if sign > 0 else "fell"
            reasons.append(f"{name} {moved} {abs(now_value - old_value):.4f} from the baseline's {old_value} (limit {limit})")
    return reasons, drift


def decide(
    rows: Sequence[Mapping[str, Any]],
    base: Mapping[str, Any],
    rule: Mapping[str, Any],
    drift_test: DriftTest = ks_p_value,
) -> dict[str, Any]:
    """PASS, BREACH (with every reason) or INSUFFICIENT_DATA for one window against the baseline.

    ``retrain`` is true only for a model reason (drift or decay). Operational reasons (5xx, latency)
    make a BREACH but never a retraining request. Each half judges nothing below its own minimum.
    """
    model_config = base.get("model_config")
    others = sorted(
        {str(r["model_config"]) for r in rows if r.get("model_config") not in (model_config, None)}
    )
    own = [r for r in rows if model_config is None or r.get("model_config") in (model_config, None)]
    current, scored = summary(own), _scored(own)
    notes = [f"left out records of other models {others}"] if model_config and others else []

    operational = _operations(summary(rows), rule) if len(rows) >= rule["min_requests_ops"] else []
    minimum = rule["min_requests"]
    model_reasons: list[str] = []
    drift: dict[str, dict[str, Any]] = {}
    judged_model = len(scored) >= minimum and base["summary"]["scored"] >= minimum
    if judged_model:
        model_reasons, drift = _model(scored, current, base, rule, drift_test)
    else:
        notes.append(
            f"model not judged: need {minimum} scored requests of model {model_config}; "
            f"window has {len(scored)}, baseline {base['summary']['scored']}"
        )
    if model_reasons or operational:
        result = "BREACH"
    else:
        # An outage is judged on its own minimum, but a PASS means the model was judged too.
        result = "PASS" if judged_model else "INSUFFICIENT_DATA"
    return {
        "result": result,
        "retrain": bool(model_reasons),
        "reasons": model_reasons + operational,
        "model_reasons": model_reasons,
        "operational_reasons": operational,
        "notes": notes,
        "model_config": model_config,
        "drift": drift,
        "current": current,
        "baseline": {
            k: base["summary"].get(k)
            for k in ("scored", "runaway_rate", "misread_rate_mean", "heard_to_page_ratio_mean")
        },
    }


def request(
    decision: Mapping[str, Any],
    state: Path,
    rule: Mapping[str, Any],
    notify: Notifier,
    now: datetime | None = None,
) -> dict[str, Any]:
    """Email the owner a retraining request for a model breach, at most once per cooldown.

    ``state`` remembers the last request, so a breach that lasts a week sends one email, not seven.
    Returns what happened, for the caller to print and keep.
    """
    now = now or datetime.now(UTC)
    if not decision.get("retrain"):
        return {"request": "none", "reason": f"the decision is {decision.get('result')} with no model reason"}
    last = json.loads(state.read_text(encoding="utf-8")) if state.exists() else {}
    # Only a request that was emailed starts the cooldown: with mail off or broken, the next run tries
    # again rather than staying silent for a week.
    if last.get("requested_at") and last.get("sent"):
        since = now - datetime.fromisoformat(last["requested_at"])
        if since < timedelta(days=rule["request"]["cooldown_days"]):
            return {"request": "suppressed", "reason": f"already requested at {last['requested_at']}"}
    reasons = "\n".join(f"- {r}" for r in decision["model_reasons"])
    body = (
        f"The yip-asr monitor found, for model {decision.get('model_config')}:\n{reasons}\n\n"
        "Nothing has been retrained or deployed. Re-running selection on the same candidates and data "
        "picks production again, so first change what it chooses from (a new candidate, a new data "
        "revision), then run, as a person:\n"
        "  python -m primer.speech.retrain --out .local-data/speech/retrain/<date>\n"
        "It registers a better model as `candidate` and prints the deploy command. "
        "Runbook: docs/runbooks/speech-monitoring.md."
    )
    sent = notify("retraining requested", body)
    record = {"requested_at": now.isoformat(timespec="seconds"), "reasons": decision["model_reasons"], "sent": sent}
    state.parent.mkdir(parents=True, exist_ok=True)
    state.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    return {"request": "sent" if sent else "logged", "reason": "emailed" if sent else "email is off; logged"}


def email_notifier(subject: str, body: str) -> bool:
    from primer.data.alerts import send_alert

    return send_alert(f"[yip-asr] {subject}", body)


def holdout_decision(
    current_wer: float,
    registered_wer: float,
    rule: Mapping[str, Any],
    *,
    measured_with: Mapping[str, str] | None = None,
    registered_with: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    """BREACH when the model no longer reproduces its registered WER on the same clips and code.

    ``measured_with`` and ``registered_with`` hold ``scoring_sha256`` and ``data_version``. If either
    differs, the two numbers were computed differently (a scoring fix, a moved dataset revision) and
    nothing is judged (review of #116, F14). It finds a changed decoding stack or changed weights, not
    children's speech changing, and is reported, never a retraining request.
    """
    differs = sorted(
        key
        for key in ("scoring_sha256", "data_version")
        if (registered_with or {}).get(key) != (measured_with or {}).get(key)
    )
    if differs:
        return {
            "result": "INSUFFICIENT_DATA",
            "retrain": False,
            "reasons": [f"not comparable: {', '.join(differs)} differ from the registered run's"],
            "current_wer": current_wer,
            "registered_wer": registered_wer,
            "measured_with": dict(measured_with or {}),
            "registered_with": dict(registered_with or {}),
        }
    rise = round(current_wer - registered_wer, 4)
    breach = rise > rule["max_wer_rise"]
    return {
        "result": "BREACH" if breach else "PASS",
        "retrain": False,
        "reasons": [f"hold-out asr_wer {current_wer} is {rise} above the registered {registered_wer}"]
        if breach
        else [],
        "current_wer": current_wer,
        "registered_wer": registered_wer,
    }


def _number(rule: Mapping[str, Any], path: str, low: float, high: float) -> None:
    value: Any = rule
    for key in path.split("."):
        value = value[key]
    if isinstance(value, bool) or not isinstance(value, int | float) or not low <= value <= high:
        raise ValueError(f"{path} must be a number from {low} to {high}, not {value!r}")


def load_rule(path: Path = MONITOR_CONFIG) -> dict[str, Any]:
    """The thresholds, each checked to be a number in a sensible range (review of #115, F10)."""
    rule = dict(yaml.safe_load(path.read_text(encoding="utf-8")))
    for key in ("min_requests", "min_requests_ops", "min_events"):
        _number(rule, key, 1, 100_000)
    for key in ("drift.p_value", "drift.drifted_share", "decay.max_runaway_rise", "decay.max_misread_rate_rise",
                "decay.max_heard_ratio_drop", "operations.max_error_rate", "holdout.max_wer_rise"):
        _number(rule, key, 0, 1)
    _number(rule, "operations.max_p95_latency_ms", 1, 600_000)
    _number(rule, "request.cooldown_days", 0, 365)
    unknown = set(rule["drift"]["features"]) - set(FEATURES)
    if unknown or not rule["drift"]["features"]:
        raise ValueError(f"drift.features must be some of {FEATURES}, not {rule['drift']['features']}")
    return rule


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


def main(argv: list[str] | None = None, notify: Notifier = email_notifier) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    commands = parser.add_subparsers(dest="command", required=True)
    base = commands.add_parser("baseline", help="save a baseline from a window of worker logs")
    base.add_argument("--logs", type=Path, required=True, help="gcloud logging read ... --format json")
    base.add_argument("--model-config", help="the serving model's 12-character config hash")
    base.add_argument("--out", type=Path, required=True)
    check = commands.add_parser("check", help="compare a recent window with the baseline")
    check.add_argument("--logs", type=Path, required=True)
    check.add_argument("--baseline", type=Path, required=True)
    check.add_argument("--config", type=Path, default=MONITOR_CONFIG)
    check.add_argument("--out", type=Path)
    ask = commands.add_parser("request", help="email a retraining request for a model breach")
    ask.add_argument("--decision", type=Path, required=True, help="check's decision.json")
    ask.add_argument("--state", type=Path, required=True, help="remembers the last request (cooldown)")
    ask.add_argument("--config", type=Path, default=MONITOR_CONFIG)
    hold = commands.add_parser("holdout", help="re-score the served model on the clips it was registered on")
    hold.add_argument("--recognizer", type=Path, required=True, help="the served recognizer.json")
    hold.add_argument(
        "--registered-wer", type=float, required=True, help="asr_wer the version was registered with"
    )
    hold.add_argument("--registered-scoring-sha256", required=True, help="the registered run's scoring_sha256 tag")
    hold.add_argument("--registered-data-version", required=True, help="the registered run's data_version tag")
    hold.add_argument("--model-dir", help="a local weights snapshot, as the worker mounts")
    hold.add_argument("--config", type=Path, default=MONITOR_CONFIG)
    hold.add_argument("--out", type=Path)
    args = parser.parse_args(argv)

    if args.command == "baseline":
        saved = baseline(_read_export(args.logs), args.model_config)
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(saved) + "\n", encoding="utf-8")
        print(f"BASELINE: {args.out} scored={saved['summary']['scored']} model_config={saved['model_config']}")
        return 0
    rule = load_rule(args.config)
    if args.command == "check":
        current = _read_export(args.logs)
        saved = json.loads(args.baseline.read_text(encoding="utf-8"))
        return _write(decide(current, saved, rule), args.out)
    if args.command == "request":
        decision = json.loads(args.decision.read_text(encoding="utf-8"))
        outcome = request(decision, args.state, rule, notify)
        print(f"RETRAIN_REQUEST: {outcome['request']} ({outcome['reason']})")
        return 0

    from primer.speech.data import data_version, load_clips
    from primer.speech.evaluate import CONFIG, evaluate, load_config, scoring_sha256
    from primer.speech.model import RecognizerConfig, build

    settings = RecognizerConfig.from_dict(json.loads(args.recognizer.read_text(encoding="utf-8")))
    # The evaluation config's own clip set, the one the registered WER was measured on (F8).
    data = dict(load_config(CONFIG)["data"])
    overall, _ = evaluate(
        build(settings, args.model_dir), load_clips(data), prompt_with_page=settings.prompt_with_page
    )
    measured = {"scoring_sha256": scoring_sha256(), "data_version": data_version(data)}
    registered = {"scoring_sha256": args.registered_scoring_sha256, "data_version": args.registered_data_version}
    decision = holdout_decision(
        overall["asr_wer"], args.registered_wer, rule["holdout"], measured_with=measured, registered_with=registered
    )
    return _write(decision, args.out)


if __name__ == "__main__":
    sys.exit(main())
