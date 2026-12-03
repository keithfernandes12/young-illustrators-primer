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

The scenarios differ only in size. ``large`` has the US at 28,000 drawings (a median of 26 outside
drawings per label for it, effective 25); ``small`` is the same shape scaled down about 9x (the US at
a median of 3, effective 2.4; the others at 10 to 12); ``probe`` sits between (the US at 6,
effective 5.1).

Results with the corrected variance (S6g3, `bias_report.label_spread`), seed 2: the US rejects in
4.3% of 2,000 small worlds, 4.9% of 2,000 probe worlds and 5.2% of 1,000 large ones; every other
country in 4.2% to 5.8%. The uncorrected plug-in gave 18.5%, 9.1% and 5.9% for the US.

Standard error of a rate near 5% over R repeats is sqrt(.05*.95/R): about 0.5 points at R=2,000,
1.3 at R=300 and 2.8 at R=60.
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
    # Between the two (S6g3): the US at about 6 outside drawings per label, where the uncorrected
    # plug-in was still miscalibrated (9.1%).
    "probe": {"US": 3100, "GB": 1000, "DE": 450, "FR": 350, "JP": 220, "BR": 150},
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
