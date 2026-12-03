"""S6d-2b: holding a candidate's bias report to `CARD.md`'s bar against the baseline's.

The bar: for a country named below its label mix in either report, reject the candidate if its
difference falls by more than the baseline's 95% half-width; for one named above, report the move
and never reject on it. Built on report dicts shaped as `report_to_json` writes them.
"""

from __future__ import annotations

import pytest

from primer.drawing import tracking
from primer.drawing.bias_report import candidate_bar, check_comparable


def row(code, difference, half=0.02, named=True):
    return {
        "country_code": code,
        "difference": difference,
        "difference_low": difference - half,
        "difference_high": difference + half,
        "named": named,
    }


def report(*tests, candidate=None):
    provenance = {
        "data_version": "v1.1",
        "split": "test",
        "encoder": "e",
        "encoder_revision": "r",
        "candidate": candidate,
    }
    return {"provenance": provenance, "country": {"tests": list(tests)}}


BASE = report(
    row("US", -0.025, 0.007),
    row("GB", -0.032, 0.013),
    row("JP", 0.117, 0.041),
    row("FR", 0.0, 0.03, False),
)
CAND = {"weights_sha256": "abc"}


def test_a_candidate_within_the_baseline_half_width_holds():
    cand = report(
        row("US", -0.030), row("GB", -0.040), row("JP", 0.05), row("FR", 0.0, named=False), candidate=CAND
    )

    bar = candidate_bar(BASE, cand)

    assert bar["passes"] and bar["rejected"] == []
    assert bar["checked"]["US"]["verdict"] == "held" and bar["checked"]["US"]["half_width"] == pytest.approx(
        0.007
    )


def test_a_country_that_falls_past_the_half_width_rejects_the_candidate():
    cand = report(row("US", -0.033), row("GB", -0.040), row("JP", 0.117), candidate=CAND)

    bar = candidate_bar(BASE, cand)

    assert not bar["passes"] and bar["rejected"] == ["US"], "-0.033 is below -0.025 - 0.007"


def test_exactly_at_the_floor_holds():
    cand = report(row("US", -0.032), row("GB", -0.045), candidate=CAND)

    assert candidate_bar(BASE, cand)["checked"]["US"]["verdict"] == "held"


def test_a_country_named_above_is_reported_never_rejected():
    cand = report(row("US", -0.025), row("GB", -0.032), row("JP", -0.01, named=False), candidate=CAND)

    bar = candidate_bar(BASE, cand)

    assert bar["passes"] and "JP" not in bar["checked"]
    assert bar["above_moves"]["JP"] == {"baseline": 0.117, "candidate": -0.01}


def test_a_gap_the_candidate_opens_where_the_baseline_saw_none_is_checked():
    # FR was judged and not named in the baseline; the candidate names it below.
    cand = report(row("US", -0.025), row("GB", -0.032), row("FR", -0.08), candidate=CAND)

    bar = candidate_bar(BASE, cand)

    assert bar["checked"]["FR"]["verdict"] == "rejected" and "FR" in bar["rejected"]


def test_a_country_the_baseline_could_not_judge_is_unmeasured_and_fails():
    cand = report(row("US", -0.025), row("GB", -0.032), row("NZ", -0.05), candidate=CAND)

    bar = candidate_bar(BASE, cand)

    assert bar["checked"]["NZ"]["verdict"] == "unmeasured" and not bar["passes"]


@pytest.mark.parametrize(
    "baseline, candidate, message",
    [
        (report(candidate=CAND), report(candidate=CAND), "itself a candidate"),
        (report(), report(), "base tower's"),
    ],
)
def test_a_comparison_that_is_not_candidate_against_base_is_refused(baseline, candidate, message):
    with pytest.raises(ValueError, match=message):
        check_comparable(baseline, candidate)


def test_a_comparison_on_other_drawings_is_refused():
    other = report(candidate=CAND)
    other["provenance"]["split"] = "val"

    with pytest.raises(ValueError, match="split"):
        check_comparable(BASE, other)


def test_the_bar_is_logged_as_params_and_counts():
    cand = report(row("US", -0.033), row("GB", -0.040), candidate=CAND)
    bar = candidate_bar(BASE, cand) | {"baseline_rows_sha256": "f00"}
    written = {
        "alpha": 0.05,
        "small_slice": 100,
        "country": {"named": ["US"], "raw_named": [], "judged": 2, "by_group": [], "tests": []},
        "category": {"judged": 0, "spread": [0.0, 1.0], "by_group": []},
        "overall": {"drawings": 10, "top5": 0.5, "top1": 0.3},
        "bar": bar,
    }

    params, metrics = tracking.bias_params(written), tracking.bias_metrics(written)

    assert params["bar_passes"] == "false" and params["bar_rejected_countries"] == "US"
    assert params["bar_checked_countries"] == "GB,US" and params["bar_baseline_rows_sha256"] == "f00"
    assert (metrics["bar_rejected"], metrics["bar_checked"]) == (1.0, 2.0)
    del written["bar"]
    assert not any(key.startswith("bar") for key in tracking.bias_params(written))
