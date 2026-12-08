"""Compare privacy-safe served-page aggregates with an approved baseline.

A breached threshold emits an explicit retraining request for the training owner. It never turns a
configuration search into a claim that this pretrained diffusion model was retrained.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import numpy as np

SIGNALS = ("sketch_lift", "stroke_share", "bbox_share")


def assess(
    baseline: list[dict[str, float]],
    observed: list[dict[str, float]],
    *,
    mean_shift: dict[str, float],
    min_samples: int,
) -> dict[str, Any]:
    if min_samples < 1 or set(mean_shift) != set(SIGNALS):
        raise ValueError("set a minimum sample count and one approved limit per signal")
    if any(not math.isfinite(v) or v <= 0 for v in mean_shift.values()):
        raise ValueError("mean shift limits must be finite positive numbers")
    if len(baseline) < min_samples or len(observed) < min_samples:
        return {"status": "INSUFFICIENT_DATA", "retraining_requested": False}
    shifts = {}
    for key in SIGNALS:
        old = np.array([row[key] for row in baseline], dtype=float)
        new = np.array([row[key] for row in observed], dtype=float)
        if not np.isfinite(old).all() or not np.isfinite(new).all():
            raise ValueError("monitoring samples contain nonfinite measurements")
        # Quality decay is directional. Input distribution shifts matter in either direction.
        delta = (
            float(old.mean() - new.mean()) if key == "sketch_lift" else abs(float(old.mean() - new.mean()))
        )
        if delta > mean_shift[key]:
            shifts[key] = delta
    return {
        "status": "BREACH" if shifts else "PASS",
        "shifts": shifts,
        "retraining_requested": bool(shifts),
        "samples": len(observed),
    }


def rows(entries: list[dict[str, Any]]) -> list[dict[str, float]]:
    """The per-page signals from a file of plain rows, or from ``gcloud logging read --format=json``.

    A log export holds every record the worker wrote; only its "page quality" records are signals.
    """
    if not all("jsonPayload" in entry for entry in entries):
        return entries
    payloads = (entry["jsonPayload"] for entry in entries)
    return [
        {key: float(payload[key]) for key in SIGNALS}
        for payload in payloads
        if payload.get("message") == "page quality"
    ]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--observed", type=Path, required=True)
    parser.add_argument(
        "--policy",
        type=Path,
        required=True,
        help="JSON: mean_shift mapping and min_samples, approved after calibration",
    )
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--notify", action="store_true", help="email breaches through existing pipeline alerts"
    )
    args = parser.parse_args(argv)
    result = assess(
        rows(json.loads(args.baseline.read_text())),
        rows(json.loads(args.observed.read_text())),
        **json.loads(args.policy.read_text()),
    )
    if args.notify and result["status"] == "BREACH":
        from primer.data.alerts import send_alert

        # Only numerical aggregate drift, never input rows, object refs or prompt text.
        result["notification_sent"] = send_alert(
            "Illustration drift: retraining requested", json.dumps(result)
        )
    args.out.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result))
    return 1 if result["status"] != "PASS" else 0


if __name__ == "__main__":
    raise SystemExit(main())
