"""Watch served books' consistency for decay and drift, and request recalibration on a breach (KAN-198).

    python -m primer.illustration.consistency.monitor --baseline base.json --observed week.json \\
        --out decision.json [--policy configs/consistency_monitoring.yaml] [--notify]

**Where the records come from.** ``IllustratorModel.consistency()`` calls ``log_book(result)`` on
every book it scores. That writes one JSON line to stdout, which is the illustration worker's own
convention and the form Cloud Logging parses into ``jsonPayload``. So whichever service runs
``build_book`` with the real illustrator logs its books, and no serving code has to change.
``book_record`` is the same record as a dict; it has no ``message`` key, so it is also safe as a
logger's ``extra=``.

The monitor's inputs are those records, as a JSON list or a ``gcloud logging read --format=json``
export. Each record holds numbers only: a score, whether the book was judged, its verdict and page
count. It never holds an image, a ref, page text or a child's name, so it is safe to log and to keep.

What is checked, with limits from ``configs/consistency_monitoring.yaml``:

- **Decay.** The mean score of *judged* books fell by more than ``max_mean_drop``, or, once a
  threshold exists, the pass rate fell by more than ``max_pass_rate_drop``.
- **Drift.** A two-sample Kolmogorov–Smirnov test on the judged scores gives ``p < ks_alpha``: the
  score distribution moved, even if its mean did not.
- **Input shift, reported only.** The share of books with no approved reference (not judged) rose
  by more than ``max_unjudged_share_rise``. That means the reference input changed upstream
  (KAN-38/KAN-64), not that the scorer decayed, so it never requests recalibration on its own.

A decay or drift breach returns ``BREACH`` and a **recalibration request**: the commands that re-run
the threshold experiment (KAN-104) and register its result. The scorer is pretrained, so its
"retraining" is re-choosing the embedder and threshold on fresh pairs. The request says so rather
than claiming a model was trained, the same line ``illustration/monitor.py`` draws. The CLI exits 1
on anything but ``PASS``, so a scheduler or CI job can act on it. ``--notify`` emails the decision
through ``primer.data.alerts``, which only sends when ``PRIMER_ALERT_EMAILS`` is set.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, TextIO

import yaml

from primer.illustration.consistency.scorer import ConsistencyResult

POLICY = Path(__file__).with_name("configs") / "consistency_monitoring.yaml"
#: The ``message`` of a book record in Cloud Logging, as ``rows`` filters an export by it.
RECORD_MESSAGE = "book consistency"
#: What a breach asks a person to run. Each needs bucket and MLflow access, so a person runs it.
RECALIBRATION_STEPS = (
    "python -m primer.illustration.consistency.experiment --out .local-data/consistency --mlflow",
    "python -m primer.illustration.consistency.register --run-id <selected run from the step above>",
    (
        "point $PRIMER_CONSISTENCY_SCORER at the new scorer.json and redeploy "
        "(docs/runbooks/consistency-scorer.md)"
    ),
)


def book_record(result: ConsistencyResult, pages: int | None = None) -> dict[str, Any]:
    """One served book as a record: numbers only, nothing derived from the child or the pages.

    No ``message`` key: stdlib logging refuses one in ``extra=`` (``LogRecord`` owns that name).
    ``log_book`` adds it to the JSON line, where Cloud Logging reads it.
    """
    return {
        "score": result.score,
        "judged": result.judged,
        "consistent": result.consistent,
        "pages": len(result.identity) if pages is None else pages,
        # An unjudged book's zeros were never measured, so it has no weakest page to report.
        "weakest_identity": min(result.identity) if result.identity and result.judged else None,
    }


def log_line(result: ConsistencyResult) -> str:
    """The book's record as one JSON line, with ``message`` set so ``rows`` can find it in an export."""
    return json.dumps({"message": RECORD_MESSAGE, **book_record(result)}, sort_keys=True)


def log_book(result: ConsistencyResult, stream: TextIO | None = None) -> None:
    """Write the book's record as a JSON line to ``stream`` (stdout by default). Never raises.

    A monitoring record must not fail the book it describes, so a closed or broken stream is ignored.
    """
    try:
        target = sys.stdout if stream is None else stream
        target.write(log_line(result) + "\n")
        target.flush()
    except (OSError, ValueError):
        pass


def rows(entries: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Book records from a plain list, or from a Cloud Logging export (only "book consistency" ones)."""
    if entries and all("jsonPayload" in entry for entry in entries):
        payloads = [entry["jsonPayload"] for entry in entries]
        return [
            {key: value for key, value in payload.items() if key != "message"}
            for payload in payloads
            if payload.get("message") == RECORD_MESSAGE
        ]
    return [{key: value for key, value in entry.items() if key != "message"} for entry in entries]


def load_policy(path: Path = POLICY) -> dict[str, Any]:
    policy = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    required = {"min_samples", "max_mean_drop", "max_pass_rate_drop", "ks_alpha", "max_unjudged_share_rise"}
    if missing := required - set(policy):
        raise ValueError(f"monitoring policy is missing {sorted(missing)}")
    if policy["min_samples"] < 1:
        raise ValueError("min_samples must be at least 1")
    for key in required - {"min_samples"}:
        value = policy[key]
        if not isinstance(value, int | float) or not math.isfinite(value) or value <= 0:
            raise ValueError(f"{key} must be a finite positive number")
    return policy


def _scores(records: Sequence[Mapping[str, Any]]) -> list[float]:
    scores = [float(record["score"]) for record in records if record.get("judged")]
    if not all(math.isfinite(score) for score in scores):
        raise ValueError("book records contain a non-finite score")
    return scores


def _pass_rate(records: Sequence[Mapping[str, Any]]) -> float | None:
    verdicts = [
        record["consistent"]
        for record in records
        if record.get("judged") and record.get("consistent") is not None
    ]
    return sum(bool(v) for v in verdicts) / len(verdicts) if verdicts else None


def _unjudged_share(records: Sequence[Mapping[str, Any]]) -> float:
    return sum(not record.get("judged") for record in records) / len(records) if records else 0.0


def assess(baseline: Sequence[Mapping[str, Any]], observed: Sequence[Mapping[str, Any]],
           policy: Mapping[str, Any]) -> dict[str, Any]:
    """PASS, BREACH or INSUFFICIENT_DATA, with each measured shift and the recalibration request."""
    from scipy.stats import ks_2samp

    base, seen = _scores(baseline), _scores(observed)
    unjudged = {
        "baseline": round(_unjudged_share(baseline), 4),
        "observed": round(_unjudged_share(observed), 4),
    }
    report: dict[str, Any] = {
        "judged_books": {"baseline": len(base), "observed": len(seen)},
        "unjudged_share": unjudged,
        "input_shift": unjudged["observed"] - unjudged["baseline"] > policy["max_unjudged_share_rise"],
    }
    if len(base) < policy["min_samples"] or len(seen) < policy["min_samples"]:
        return {"status": "INSUFFICIENT_DATA", "recalibration_requested": False, "breaches": {}, **report}

    breaches: dict[str, Any] = {}
    mean_drop = sum(base) / len(base) - sum(seen) / len(seen)
    report["mean_score"] = {
        "baseline": round(sum(base) / len(base), 4),
        "observed": round(sum(seen) / len(seen), 4),
    }
    if mean_drop > policy["max_mean_drop"]:
        breaches["mean_score_drop"] = round(mean_drop, 4)
    base_rate, seen_rate = _pass_rate(baseline), _pass_rate(observed)
    report["pass_rate"] = {"baseline": base_rate, "observed": seen_rate}
    if (
        base_rate is not None
        and seen_rate is not None
        and base_rate - seen_rate > policy["max_pass_rate_drop"]
    ):
        breaches["pass_rate_drop"] = round(base_rate - seen_rate, 4)
    test = ks_2samp(base, seen)
    report["ks"] = {"statistic": round(float(test.statistic), 4), "p_value": float(test.pvalue)}
    if test.pvalue < policy["ks_alpha"]:
        breaches["score_distribution_drift"] = round(float(test.statistic), 4)

    breached = bool(breaches)
    return {
        "status": "BREACH" if breached else "PASS",
        "breaches": breaches,
        "recalibration_requested": breached,
        "recalibration": {
            "why": (
                "the scorer is pretrained: recalibrating re-chooses the embedder and threshold "
                "on fresh pairs"
            ),
            "steps": list(RECALIBRATION_STEPS),
        } if breached else None,
        **report,
    }


def notification(decision: Mapping[str, Any]) -> tuple[str, str]:
    """Subject and body for the email ``--notify`` sends. Numbers only, as in the records."""
    subject = f"stage 6 consistency monitoring: {decision['status']}"
    lines = [
        f"Status: {decision['status']}",
        f"Judged books: {decision['judged_books']}",
        f"Unjudged share: {decision['unjudged_share']}"
        + (" (input shift)" if decision["input_shift"] else ""),
    ]
    if decision.get("breaches"):
        lines.append(f"Breaches: {decision['breaches']}")
    if decision.get("recalibration"):
        lines += [
            "",
            "Recalibration requested. A person runs:",
            *(f"  {step}" for step in decision["recalibration"]["steps"]),
        ]
    return subject, "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument(
        "--baseline", type=Path, required=True, help="book records from the approved baseline window"
    )
    parser.add_argument("--observed", type=Path, required=True, help="book records from the window to check")
    parser.add_argument("--policy", type=Path, default=POLICY)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--notify", action="store_true", help="email the decision via primer.data.alerts")
    args = parser.parse_args(argv)
    decision = assess(
        rows(json.loads(args.baseline.read_text(encoding="utf-8"))),
        rows(json.loads(args.observed.read_text(encoding="utf-8"))),
        load_policy(args.policy),
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(decision, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(decision))
    if args.notify:
        from primer.data.alerts import send_alert

        send_alert(*notification(decision))
    return 0 if decision["status"] == "PASS" else 1


if __name__ == "__main__":
    sys.exit(main())
