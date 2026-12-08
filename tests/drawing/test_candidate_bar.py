"""S6d-2b: holding a candidate's bias report to `CARD.md`'s bar against the baseline's.

The bar: for a country named below its label mix in either report, reject the candidate if its
difference falls by more than the baseline's 95% half-width; for one named above, report the move
and never reject on it. Built on report dicts shaped as `report_to_json` writes them.
"""

from __future__ import annotations

import pytest

from primer.drawing import bias_report, tracking
from primer.drawing.bias_report import bar_lines, candidate_bar, check_comparable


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
    # Binary-exact figures (powers of two), so the floor is exactly -0.25 - 0.0625 with no float round trip.
    base = report(row("US", -0.25, 0.0625))

    assert (
        candidate_bar(base, report(row("US", -0.3125), candidate=CAND))["checked"]["US"]["verdict"] == "held"
    )
    assert (
        candidate_bar(base, report(row("US", -0.3126), candidate=CAND))["checked"]["US"]["verdict"]
        == "rejected"
    )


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


def test_a_country_named_below_in_the_baseline_but_missing_from_the_candidate_is_unmeasured_and_fails():
    # US was judged and named below in the baseline; the candidate's report has no row for it.
    cand = report(row("GB", -0.032), candidate=CAND)

    bar = candidate_bar(BASE, cand)

    assert bar["checked"]["US"] == {
        "verdict": "unmeasured",
        "baseline": None,
        "candidate": None,
        "half_width": None,
    }
    assert not bar["passes"] and bar["rejected"] == ["US"]


@pytest.mark.parametrize(
    "baseline, candidate, message",
    [
        (report(candidate=CAND), report(candidate=CAND), "a candidate's file"),
        (report(), report(), "base tower's"),
    ],
)
def test_a_comparison_that_is_not_candidate_against_base_is_refused(baseline, candidate, message):
    with pytest.raises(ValueError, match=message):
        check_comparable(baseline, candidate)


@pytest.mark.parametrize(
    "key, value",
    [
        ("data_version", "v1.2"),
        ("split", "val"),
        ("encoder", "another/encoder"),
        ("encoder_revision", "another-revision"),
        ("prompt_template", "a drawing of a {label}."),
        ("dtype", "float32"),
    ],
)
def test_a_comparison_scored_on_other_drawings_or_another_way_is_refused(key, value):
    other = report(candidate=CAND)
    other["provenance"][key] = value

    with pytest.raises(ValueError, match=key):
        check_comparable(report(), other)


@pytest.mark.parametrize("key, value", [("alpha", 0.01), ("small_slice", 50)])
def test_a_comparison_judged_by_another_rule_is_refused(key, value):
    baseline, other = report() | {"alpha": 0.05, "small_slice": 100}, report(candidate=CAND)
    other |= {"alpha": 0.05, "small_slice": 100, key: value}

    with pytest.raises(ValueError, match=key):
        check_comparable(baseline, other)


def test_a_baseline_without_country_tests_is_refused():
    for not_a_report in (
        {"provenance": {}},
        {"provenance": {}, "country": {}},
        {"provenance": {}, "country": []},
    ):
        with pytest.raises(ValueError, match="no country tests"):
            check_comparable(not_a_report, report(candidate=CAND))


def test_a_comparison_that_matches_in_every_key_is_accepted():
    settings = {"alpha": 0.05, "small_slice": 100}

    check_comparable(report() | settings, report(candidate=CAND) | settings)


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


def test_the_verdict_lines_say_who_was_rejected_who_is_unmeasured_and_who_moved_above():
    cand = report(row("US", -0.033), row("NZ", -0.05), row("JP", 0.05), candidate=CAND)

    lines = bar_lines(candidate_bar(BASE, cand))

    assert "fails (GB, NZ, US)" in lines[0] and "3 countries" in lines[0]
    text = "\n".join(lines)
    assert "**Rejected**" in text and "US (-0.025 to -0.033, below the floor of -0.032)" in text
    assert "**Unmeasured, and failing:** GB, NZ" in text, (
        "GB is missing from the candidate, NZ from the baseline"
    )
    assert "**Named above their label mix, reported and not rejected on:** JP (+0.117 to +0.050)" in text


def test_a_passing_bar_with_nothing_above_or_unmeasured_is_one_line():
    cand = report(row("US", -0.030), row("GB", -0.040), row("JP", 0.117), candidate=CAND)
    bar = candidate_bar(BASE, cand)

    lines = bar_lines(bar)

    assert bar["passes"]
    assert "passes" in lines[0] and "2 countries" in lines[0]
    assert not any(word in "\n".join(lines[1:]) for word in ("Rejected", "Unmeasured"))
    assert "JP (+0.117 to +0.117)" in lines[1]


def test_a_baseline_that_names_no_country_below_is_not_a_vacuous_pass():
    quiet = report(row("US", 0.0, 0.03, False), row("GB", 0.01, 0.03, False))
    cand = report(row("US", 0.0, 0.03, False), row("GB", 0.0, 0.03, False), candidate=CAND)

    lines = bar_lines(candidate_bar(quiet, cand))

    assert len(lines) == 1
    assert "with nothing to hold it to" in lines[0] and "0 countries" not in lines[0]


def test_a_promoted_candidates_bias_report_is_a_baseline_when_named_by_its_weights_hash():
    promoted = report(candidate={"weights_sha256": "old"})
    check_comparable(promoted, report(candidate=CAND), baseline_candidate="old")
    with pytest.raises(ValueError, match="records weights 'old'"):
        check_comparable(promoted, report(candidate=CAND), baseline_candidate="other")
    with pytest.raises(ValueError, match="a candidate's file"):
        check_comparable(promoted, report(candidate=CAND))


FULL = "ab" * 32


@pytest.mark.parametrize("value", ["old", FULL[:-1], FULL.upper(), FULL + "0"])
def test_bias_reports_baseline_candidate_flag_must_be_a_full_sha256(value, capsys):
    required = ["--metrics", "m.json", "--rows", "r.csv.gz", "--out", "o.json"]
    with pytest.raises(SystemExit) as exit_info:
        bias_report.parser().parse_args([*required, "--baseline-candidate", value])
    assert exit_info.value.code == 2
    assert "not a full sha256" in capsys.readouterr().err
    assert (
        bias_report.parser().parse_args([*required, "--baseline-candidate", FULL]).baseline_candidate == FULL
    )
