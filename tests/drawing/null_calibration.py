"""Null calibration of the bias report's label-mix test (S6g; the evidence behind KAN-135).

Not a test (the name has no ``test_`` prefix, so pytest does not collect it) and not run in CI: a
development tool that simulates a world with **no** disparity and counts how often `country_tests`
nonetheless says p < 0.05 for each country.

    python tests/drawing/null_calibration.py --scenario large --reps 60
    python tests/drawing/null_calibration.py --scenario small --reps 300

The world: 345 labels with a per-label accuracy drawn once from Beta(0.6, 0.6) and **the same in
every country**; each country draws its labels from its own Dirichlet(20) mix, so countries differ
in *what* they draw and not in how well. Any rejection is therefore a false alarm. A calibrated test
rejects about 5% of the time for every country. Seeded (``--seed``, default 2), so a run is repeatable.

The two scenarios differ only in size: ``large`` has the US at 28,000 drawings (about 26 outside
drawings per label for it, with the six countries below), ``small`` is the same shape scaled down
about 9x (about 11 per label). Standard error of a rate near 5% over R repeats is sqrt(.05*.95/R):
about 1.3 points at R=300 and 2.8 at R=60.
"""

from __future__ import annotations

import argparse
import time

import numpy as np
import pandas as pd

from primer.drawing import bias_report

SCENARIOS = {
    "large": {"US": 28000, "GB": 4500, "DE": 2000, "FR": 1500, "JP": 700, "BR": 300, "CL": 102},
    "small": {"US": 3100, "GB": 500, "DE": 220, "FR": 170, "JP": 110, "BR": 100},
}
LABELS = 345


def run(scenario: str, reps: int, seed: int) -> dict[str, float]:
    sizes = SCENARIOS[scenario]
    rng = np.random.default_rng(seed)
    difficulty = rng.beta(0.6, 0.6, LABELS)
    mixes = {country: rng.dirichlet(np.ones(LABELS) * 20) for country in sizes}
    rejected = dict.fromkeys(sizes, 0)
    for _ in range(reps):
        frames = []
        for country, n in sizes.items():
            labels = rng.choice(LABELS, size=n, p=mixes[country])
            hits = rng.random(n) < difficulty[labels]
            frames.append(
                pd.DataFrame({"country_code": country, "label_index": labels, "label": labels, "hit": hits})
            )
        tests = bias_report.country_tests(pd.concat(frames, ignore_index=True), list(sizes))
        for country in sizes:
            rejected[country] += bool(tests.loc[country, "p_label_mix"] < 0.05)
    return {country: count / reps for country, count in rejected.items()}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--scenario", choices=sorted(SCENARIOS), required=True)
    parser.add_argument("--reps", type=int, default=100)
    parser.add_argument("--seed", type=int, default=2)
    args = parser.parse_args()
    start = time.perf_counter()
    rates = run(args.scenario, args.reps, args.seed)
    print(f"{args.scenario}, {args.reps} repeats, seed {args.seed}, {time.perf_counter() - start:.0f}s")
    for country, rate in rates.items():
        print(f"  {country}: rejects at p<0.05 in {rate:.3f} of worlds with no disparity")


if __name__ == "__main__":
    main()
