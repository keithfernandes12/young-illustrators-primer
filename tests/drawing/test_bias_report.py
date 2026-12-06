"""S6g's bias report in `bias_report.py`, on hand-built rows whose answers are known.

No weights and no bucket. Rows are built so that each statistical claim is checkable by hand: a
country whose raw gap is all label mix must not be named, and one with the same mix but worse
accuracy must be.
"""

from __future__ import annotations

import io
import json
import math
import string
import sys
from pathlib import Path

import pandas as pd
import pytest
from drawing_fakes import LEGAL

from primer.drawing import bias_report
from primer.drawing.bias_report import build_report, check_rows, country_tests, holm, rates_by, wilson


def make_rows(groups):
    """``groups``: (country, label_index, label, n, hits). Hits come first, then misses."""
    records = []
    for country, label_index, label, n, hits in groups:
        for i in range(n):
            rank = 0 if i < hits else 9
            records.append(
                {
                    "record_id": f"{country}-{label}-{i}",
                    "label_index": label_index,
                    "label": label,
                    "country_code": country,
                    "rank": rank,
                    "hit": rank < 5,
                }
            )
    return pd.DataFrame(records)


def metrics_for(rows, **overrides):
    """A metrics file that the rows reconcile with, as `evaluate` would have written it."""
    slices = []
    for country, group in rows.groupby("country_code"):
        hits = group["hit"].tolist()
        slices.append(
            {
                "key": "country_code",
                "value": country,
                "n": len(hits),
                "judged": len(hits) >= 100,
                "metrics": {"drawing_top5_acc": sum(hits) / len(hits)},
            }
        )
    hits = rows["hit"].tolist()
    metrics = {
        "stage": "drawing",
        "limit": None,
        "split": "test",
        "data_version": "v1.1",
        "encoder": "enc",
        "encoder_revision": "abcdef123",
        "device": "cuda",
        "dtype": "bfloat16",
        "git_sha": "abc",
        "scoring": {"prompt_template": "a child's drawing of a {label}."},
        "overall": {"drawing_top5_acc": sum(hits) / len(hits), "drawings": len(hits)},
        "slices": slices,
    }
    metrics.update(overrides)
    return metrics


@pytest.fixture
def world():
    """X and Y are the reference, scoring 0.9 on the easy label and 0.1 on the hard one. A draws only
    the easy label and scores 0.9 on it: a raw gap that is all label mix. B draws their mix but
    misses every hard drawing: a real gap. Two references, so B's deficit cannot by itself make the
    others look better than their own peers."""
    rows = make_rows(
        [
            ("X", 0, "easy", 2000, 1800),
            ("X", 1, "hard", 2000, 200),
            ("Y", 0, "easy", 2000, 1800),
            ("Y", 1, "hard", 2000, 200),
            ("A", 0, "easy", 400, 360),
            ("B", 0, "easy", 300, 270),
            ("B", 1, "hard", 300, 0),
            ("S", 0, "easy", 20, 20),  # under the 100-drawing floor: reported, never judged
        ]
    )
    return rows, metrics_for(rows)


# ------------------------------------------------------------------------------------- statistics


def test_wilson_matches_the_known_interval_and_stays_in_range():
    low, high = wilson(0, 10)
    assert low == 0.0 and high == pytest.approx(0.2775, abs=1e-4)
    low, high = wilson(5, 10)
    assert low == pytest.approx(1 - high)
    with pytest.raises(ValueError):
        wilson(11, 10)


def test_holm_scales_by_rank_and_keeps_order():
    adjusted = holm({"a": 0.01, "b": 0.04, "c": 0.03})
    assert adjusted == pytest.approx({"a": 0.03, "c": 0.06, "b": 0.06})


# ----------------------------------------------------------------------------------- reconciling


def test_rows_that_reconcile_are_accepted(world):
    rows, metrics = world
    check_rows(rows, metrics)


@pytest.mark.parametrize(
    "spoil, message",
    [
        (lambda r, m: m.update(limit=300), "probe"),
        (lambda r, m: m["overall"].update(drawings=1), "drawings"),
        (lambda r, m: m["overall"].update(drawing_top5_acc=0.5), "not the same run"),
        (lambda r, m: m["slices"][0]["metrics"].update(drawing_top5_acc=0.0), "does not match"),
        (lambda r, m: m.update(stage="speech"), "not a drawing"),
    ],
    ids=["probe", "count", "accuracy", "slice", "stage"],
)
def test_rows_from_another_run_are_refused(world, spoil, message):
    rows, metrics = world
    spoil(rows, metrics)
    with pytest.raises(ValueError, match=message):
        check_rows(rows, metrics)


def test_a_row_whose_hit_disagrees_with_its_rank_is_refused(world):
    rows, metrics = world
    rows.loc[0, "rank"] = 7  # still marked a hit
    with pytest.raises(ValueError, match="disagrees"):
        check_rows(rows, metrics)


def test_a_country_of_the_wrong_size_is_refused_even_when_every_rate_agrees(world):
    # X and Y both score 0.5, so the totals, the overall accuracy, the per-country accuracies and the
    # country set all agree. Only each country's own drawing count says these are not the rows.
    rows = make_rows([("X", 0, "easy", 120, 60), ("Y", 0, "easy", 80, 40)])
    metrics = metrics_for(rows)
    for entry in metrics["slices"]:
        entry["n"] = 100
    with pytest.raises(ValueError, match="does not match"):
        check_rows(rows, metrics)


def test_a_hit_at_rank_five_is_refused_because_the_top_five_ends_at_rank_four(world):
    rows, metrics = world
    rows.loc[0, "rank"] = 5  # position six: not in the top five, but the row still says hit
    with pytest.raises(ValueError, match="disagrees"):
        check_rows(rows, metrics)


def test_a_drawing_listed_twice_is_refused(world):
    rows, metrics = world
    rows.loc[1, "record_id"] = rows.loc[0, "record_id"]
    with pytest.raises(ValueError, match="twice"):
        check_rows(rows, metrics)


def test_a_country_the_metrics_file_does_not_list_is_refused(world):
    # Reconciling only the file's slices would let rows carry a country the file never saw, so long
    # as the totals still agreed.
    rows, metrics = world
    metrics["slices"] = [s for s in metrics["slices"] if s["value"] != "S"]
    with pytest.raises(ValueError, match="country slices"):
        check_rows(rows, metrics)


def test_a_metrics_file_without_country_slices_is_refused(world):
    rows, metrics = world
    metrics["slices"] = []
    with pytest.raises(ValueError, match="country slices"):
        check_rows(rows, metrics)


def test_one_label_under_two_indices_is_refused(world):
    # The categories key on the label and the country tests on its index: they must name one thing.
    rows, metrics = world
    rows.loc[0, "label_index"] = 7  # an index no other row has, still called "easy"
    with pytest.raises(ValueError, match="one-to-one"):
        check_rows(rows, metrics)


def test_one_index_under_two_labels_is_refused(world):
    rows, metrics = world
    rows.loc[0, "label"] = "other"  # a label no other row has, still index 0
    with pytest.raises(ValueError, match="one-to-one"):
        check_rows(rows, metrics)


# ---------------------------------------------------------------------------------------- report


def test_a_gap_that_is_only_label_mix_is_not_named_and_a_real_one_is(world):
    rows, metrics = world

    report = build_report(rows, metrics)
    tests = report["country"]["tests"]

    # A: 0.90 against everyone else's ~0.5, but ~0.90 is what its easy-only mix predicts.
    assert "A" in report["country"]["raw_named"], "the raw test sees A's gap"
    assert "A" not in report["country"]["named"], "label mix explains it"
    assert tests.loc["A", "expected_from_label_mix"] == pytest.approx(3890 / 4320)
    # B: the references' mix, but 0.0 on the hard label where they score 0.1.
    assert report["country"]["named"] == ["B"]
    assert tests.loc["B", "difference"] < 0


def test_a_country_under_the_floor_is_reported_but_not_tested(world):
    rows, metrics = world

    report = build_report(rows, metrics)

    assert not bool(report["country"]["by_group"].loc["S", "judged"])
    assert "S" not in report["country"]["tests"].index
    assert report["country"]["judged"] == 4


def test_a_country_is_not_compared_with_itself(world):
    # X is 45% of the rows, as the US is of the test split. Its expectation must come from the
    # other countries only, or a large country would be measured mostly against itself.
    rows, metrics = world

    tests = build_report(rows, metrics)["country"]["tests"]

    easy_elsewhere = (1800 + 360 + 270 + 20) / (2000 + 400 + 300 + 20)
    hard_elsewhere = (200 + 0) / (2000 + 300)
    assert tests.loc["X", "expected_from_label_mix"] == pytest.approx((easy_elsewhere + hard_elsewhere) / 2)


def test_findings_say_which_way_the_verdict_went(world):
    rows, metrics = world
    named = bias_report.findings(build_report(rows, metrics))
    assert "Country disparity named" in named[0] and "B (" in named[0]
    below, above = named[0].split("Below what their label mix predicts:")[1].split("Above it:")
    assert "B (" in below and "B (" not in above, "B's deficit is reported as below its label mix"

    even = make_rows([("X", 0, "easy", 1000, 900), ("Y", 0, "easy", 1000, 900)])
    verdict = bias_report.findings(build_report(even, metrics_for(even)))
    assert "No country disparity survives" in verdict[0] and "ruled out" in verdict[0]


def test_the_raw_test_is_hand_checkable_and_holm_adjusted():
    # X: 60 of 100 against the others' 200 of 400. raw var = .25 (1/100 + 1/400) = .003125, so
    # z = .1 / .05590 = 1.789 and p = .0736. Dropping the 1/len(rest) term would give z = 2, p = .0455.
    rows = make_rows([("X", 0, "easy", 100, 60), ("Y", 0, "easy", 400, 200)])
    tests = build_report(rows, metrics_for(rows))["country"]["tests"]
    assert tests.loc["X", "p_raw"] == pytest.approx(0.0736, abs=5e-4)
    assert tests.loc["X", "raw_difference"] == pytest.approx(0.1)


def _dominated(x_counts, y_counts):
    """X draws label i ``x_counts[i]`` times and Y ``y_counts[i]`` times, half of each hitting."""
    groups = []
    for i, (kx, ky) in enumerate(zip(x_counts, y_counts, strict=True)):
        groups += [("X", i, f"L{i}", kx, kx // 2), ("Y", i, f"L{i}", ky, ky // 2)]
    rows = make_rows(groups)
    return build_report(rows, metrics_for(rows))


def test_a_thin_country_is_flagged_and_still_judged_and_tested():
    # Y draws each label twice, so X's expectation for every label rests on 2 outside drawings,
    # below the 2.4 the corrected test has been shown calibrated at. The KAN-38 owner's decision
    # (2026-12-02): warn, never refuse -- X keeps its difference, interval and p-value.
    report = _dominated([100] * 12, [2] * 12)
    tests = report["country"]["tests"]

    assert tests.loc["X", "effective_outside"] == pytest.approx(2.0)
    assert bool(tests.loc["X", "thin_outside"])
    assert pd.notna(tests.loc["X", "p_label_mix"])
    warning = [line for line in bias_report.findings(report) if "outside drawings per label" in line]
    assert len(warning) == 1 and "1 judged countries" in warning[0] and "X" in warning[0]
    assert "still judged and tested" in warning[0]
    first = bias_report.report_to_json(report)["country"]["tests"][0]
    assert "thin_outside" in first and "effective_outside" in first


def test_the_line_is_the_harmonic_mean_and_a_clear_side_is_not_thin():
    # Equal weight on two labels with 2 and 3 outside drawings: the effective count is their
    # harmonic mean, 2 / (1/2 + 1/3) = 2.4, the line itself. The flag is pinned on a clear side
    # (2 and 4 give 8/3), since a verdict at exactly 2.4 would hang on float rounding.
    on_the_line = _dominated([100, 100], [2, 3])["country"]["tests"]
    above = _dominated([100, 100], [2, 4])["country"]["tests"]

    assert on_the_line.loc["X", "effective_outside"] == pytest.approx(bias_report.MIN_EFFECTIVE_OUTSIDE)
    assert above.loc["X", "effective_outside"] == pytest.approx(8 / 3)
    assert not bool(above.loc["X", "thin_outside"])


def test_thin_is_weighted_as_the_variance_weights_labels_not_a_median_over_drawings():
    # 300 of X's drawings are on one label with 2 outside drawings; the other 700 spread over 70
    # labels with 300 outside each. A median over drawings says 300, but the variance weighs a
    # label by k², so the one heavy thin label dominates: 97,000 / 45,023 = 2.15, thin.
    x_counts, y_counts = [300] + [10] * 70, [2] + [300] * 70
    tests = _dominated(x_counts, y_counts)["country"]["tests"]

    assert tests.loc["X", "outside_per_label_median"] == 300
    assert tests.loc["X", "effective_outside"] == pytest.approx(97_000 / (45_000 + 7_000 / 300))
    assert bool(tests.loc["X", "thin_outside"])


def test_the_label_spread_is_unbiased_and_never_undefined():
    hits = pd.Series([10.0, 0.0, 1.0, 5.0])
    elsewhere = pd.Series([20.0, 20.0, 1.0, 5.0])

    spread = bias_report.label_spread(hits, elsewhere)

    assert spread[0] == pytest.approx(0.25 * 20 / 19), "p̂(1-p̂) times m/(m-1)"
    assert spread[1] == 0.0, "a 0 or 1 outside rate is still zero here; the all-degenerate floor handles it"
    assert spread[2] == pytest.approx((1.5 / 2) * (0.5 / 2)), "one outside drawing: half a hit, half a miss"
    assert spread[3] == pytest.approx(1.0 * 0.0 * 5 / 4)


def test_well_supported_countries_raise_no_outside_count_warning(world):
    rows, metrics = world
    report = build_report(rows, metrics)
    tests = report["country"]["tests"]

    assert tests.loc["A", "outside_per_label_median"] == 2000 + 2000 + 300 + 20  # easy, elsewhere
    assert not tests["thin_outside"].any()
    assert not any("outside drawings per label" in line for line in bias_report.findings(report))


def test_the_json_keeps_full_precision_so_a_tiny_p_is_not_written_as_zero():
    # X scores 0.5 where Y's label rate is 0.9 over 600 drawings each: p far below 1e-10 but not zero.
    # `DataFrame.to_json` rounds to 10 decimals and wrote exactly this as 0.
    rows = make_rows([("X", 0, "easy", 600, 300), ("Y", 0, "easy", 600, 540)])
    report = build_report(rows, metrics_for(rows))
    tests = report["country"]["tests"]

    written = {r["country_code"]: r for r in bias_report.report_to_json(report)["country"]["tests"]}

    assert 0 < written["X"]["p_label_mix"] < 1e-10
    for code in ("X", "Y"):
        for column in (
            "p_label_mix",
            "p_label_mix_holm",
            "difference",
            "observed",
            "expected_from_label_mix",
        ):
            assert written[code][column] == tests.loc[code, column], f"{column} lost digits for {code}"
    by_group = {r["country_code"]: r for r in bias_report.report_to_json(report)["country"]["by_group"]}
    assert by_group["X"]["top5_low"] == report["country"]["by_group"].loc["X", "top5_low"]


def test_the_json_verdict_is_the_named_list_not_the_raw_one(world):
    # The durable, machine-readable verdict (and what S6g2 logs as `named_countries`).
    rows, metrics = world
    report = build_report(rows, metrics)

    written = bias_report.report_to_json(report)["country"]

    assert written["named"] == ["B"] and "A" in written["raw_named"]
    assert written["named"] != written["raw_named"]


def test_the_family_wise_line_is_five_percent(world):
    # ALPHA is the line the reviewer is asked to judge; it must not move without a test noticing.
    assert bias_report.ALPHA == 0.05
    rows, metrics = world
    assert "family-wise 5%" in bias_report.findings(build_report(rows, metrics))[0]


def test_raw_named_follows_the_holm_adjusted_raw_p(world, monkeypatch):
    rows, metrics = world
    tests = build_report(rows, metrics)["country"]["tests"]
    first = tests["p_raw"].idxmin()
    raw, adjusted = tests.loc[first, "p_raw"], tests.loc[first, "p_raw_holm"]
    assert raw < adjusted

    monkeypatch.setattr(bias_report, "ALPHA", (raw + adjusted) / 2)  # named on raw p, not after Holm

    assert first not in build_report(rows, metrics)["country"]["raw_named"]


def test_category_extremes_skip_sub_floor_categories_and_keep_their_order():
    groups = []
    for i in range(1, 13):  # 100 drawings each, split over two countries; rates .08 .. .96
        groups += [("X", i, f"L{i}", 50, 4 * i), ("Y", i, f"L{i}", 50, 4 * i)]
    groups += [("X", 99, "tiny", 3, 0)]  # 0.00 on three drawings: must not head "hardest"
    groups += [("S", 1, "L1", 20, 0)]  # a country under the floor
    rows = make_rows(groups)

    report = build_report(rows, metrics_for(rows))
    category, country = report["category"], report["country"]

    assert category["slices"] == 13 and category["judged"] == 12
    assert len(category["hardest"]) == 10 and len(category["easiest"]) == 10
    assert category["hardest"].index[0] == "L1" and category["easiest"].index[0] == "L12"
    assert category["hardest"]["top5"].is_monotonic_increasing
    assert category["easiest"]["top5"].is_monotonic_decreasing
    assert country["judged"] == 2 and country["judged_drawings"] == 12 * 100 + 3


def test_the_markdown_table_is_sorted_and_its_columns_are_the_right_ones(world):
    rows, metrics = world
    report = build_report(rows, metrics)
    tests = report["country"]["tests"]

    table = [
        [cell.strip() for cell in line.strip("|").split("|")]
        for line in bias_report.render_markdown(report).splitlines()
        if line.startswith("| ") and line.split("|")[1].strip() in tests.index
    ]

    assert tests["difference"].is_monotonic_increasing, "most below its label mix first"
    assert [row[0] for row in table] == list(tests.index)
    b = next(row for row in table if row[0] == "B")
    assert b[-2] == f"{tests.loc['B', 'p_label_mix_holm']:.3g}"
    assert b[-1] == f"{tests.loc['B', 'p_raw_holm']:.3g}"
    assert b[4].startswith(f"{tests.loc['B', 'difference']:+.3f}")


def test_the_unknown_country_bucket_is_reported_but_not_judged_or_tested():
    rows = make_rows([("X", 0, "easy", 120, 60), ("unknown", 0, "easy", 150, 75), ("Y", 0, "easy", 150, 75)])
    report = build_report(rows, metrics_for(rows))
    country = report["country"]

    assert "unknown" in country["by_group"].index and not bool(country["by_group"].loc["unknown", "judged"])
    assert "unknown" not in country["tests"].index and "unknown" not in country["named"]
    assert country["judged"] == 2, "X and Y; unknown is not a country"
    assert any("reported but not judged" in line and "150" in line for line in bias_report.findings(report))
    # Holm runs over two countries, not three.
    assert len(country["tests"]) == 2


@pytest.mark.parametrize(
    "spoil, message",
    [
        (lambda m: m["slices"][0].pop("n"), "not shaped like"),
        (lambda m: m.update(slices=None), "not shaped like"),
        (lambda m: m.update(overall=[1]), "not shaped like"),
        (lambda m: m["overall"].pop("drawings"), "not shaped like"),
    ],
    ids=["slice-without-n", "slices-null", "overall-a-list", "overall-without-drawings"],
)
def test_a_metrics_file_of_the_wrong_shape_is_refused_clearly_in_each_way(world, spoil, message):
    rows, metrics = world
    spoil(metrics)
    with pytest.raises(ValueError, match=message):
        check_rows(rows, metrics)


def test_a_null_scoring_block_does_not_crash_the_report(world):
    rows, metrics = world
    metrics["scoring"] = None
    assert build_report(rows, metrics)["provenance"]["prompt_template"] is None


def test_a_rows_file_with_an_empty_rank_cell_is_refused(world):
    rows, metrics = world
    rows["rank"] = rows["rank"].astype(object)
    rows.loc[0, "rank"] = ""
    with pytest.raises(ValueError, match="rank"):
        check_rows(rows, metrics)


def test_a_failed_report_is_a_clean_exit_naming_both_files(tmp_path):
    args = _cli_inputs(tmp_path)
    metrics = json.loads((tmp_path / "m.json").read_text(encoding="utf-8"))
    metrics["overall"]["drawings"] = 1  # not the rows' run
    (tmp_path / "m.json").write_text(json.dumps(metrics), encoding="utf-8")
    with pytest.raises(SystemExit, match="cannot report"):
        bias_report.main(args)


def test_the_cli_refuses_a_directory_or_a_shared_path_for_its_outputs(tmp_path):
    args = _cli_inputs(tmp_path)
    with pytest.raises(SystemExit):
        bias_report.main([*args[:-1], str(tmp_path)])  # --out is a directory
    with pytest.raises(SystemExit):
        bias_report.main([*args, "--markdown", args[-1]])  # --markdown is --out


def test_no_judged_category_is_strict_json_and_says_so(tmp_path):
    # Two countries of 150, 150 categories of 2: the countries are judged, no category is.
    rows = make_rows([(country, i, f"L{i}", 1, 0) for country in ("X", "Y") for i in range(150)])
    report = build_report(rows, metrics_for(rows))

    assert report["category"]["judged"] == 0
    assert any("No category is judged" in line for line in bias_report.findings(report))
    assert bias_report.report_to_json(report)["category"]["spread"] == [None, None]

    rows_path = tmp_path / "rows.csv.gz"
    rows.to_csv(rows_path, index=False, compression="gzip")
    (tmp_path / "m.json").write_text(json.dumps(metrics_for(rows)), encoding="utf-8")
    code = bias_report.main(
        [
            "--metrics",
            str(tmp_path / "m.json"),
            "--rows",
            str(rows_path),
            "--out",
            str(tmp_path / "bias.json"),
        ]
    )

    def refuse(constant):
        raise AssertionError(f"{constant} is not JSON")

    text = (tmp_path / "bias.json").read_text(encoding="utf-8")
    assert code == 0 and "NaN" not in text
    json.loads(text, parse_constant=refuse)  # strict: NaN and Infinity raise


def test_categories_are_ranked_hardest_first(world):
    rows, metrics = world

    category = build_report(rows, metrics)["category"]

    assert list(category["hardest"].index[:1]) == ["hard"]
    assert category["spread"][0] < category["spread"][1]


# ------------------------------------------------------------------------------------------- CLI


def test_the_cli_keeps_a_country_called_na(tmp_path):
    # Namibia's code is "NA", which pandas reads as missing by default and would drop.
    rows = make_rows([("NA", 0, "easy", 150, 120), ("US", 0, "easy", 150, 90)])
    rows_path = tmp_path / "rows.csv.gz"
    rows.to_csv(rows_path, index=False, compression="gzip")
    metrics_path = tmp_path / "m.json"
    metrics_path.write_text(json.dumps(metrics_for(rows)), encoding="utf-8")
    out = tmp_path / "bias.json"
    markdown = tmp_path / "bias.md"

    code = bias_report.main(
        [
            "--metrics",
            str(metrics_path),
            "--rows",
            str(rows_path),
            "--out",
            str(out),
            "--markdown",
            str(markdown),
        ]
    )

    report = json.loads(out.read_text(encoding="utf-8"))
    assert code == 0
    assert {g["country_code"] for g in report["country"]["by_group"]} == {"NA", "US"}
    assert "| NA |" in markdown.read_text(encoding="utf-8")
    assert report["provenance"]["prompt_template"] == "a child's drawing of a {label}."


def _cli_inputs(tmp_path, rows_name="rows.csv.gz", compression="gzip"):
    rows = make_rows([("NA", 0, "easy", 150, 120), ("US", 0, "easy", 150, 90)])
    rows_path = tmp_path / rows_name
    rows.to_csv(rows_path, index=False, compression=compression)
    metrics_path = tmp_path / "m.json"
    metrics_path.write_text(json.dumps(metrics_for(rows)), encoding="utf-8")
    return ["--metrics", str(metrics_path), "--rows", str(rows_path), "--out", str(tmp_path / "bias.json")]


def test_the_cli_reads_the_rows_as_gzip_whatever_they_are_called(tmp_path):
    # `evaluate` always writes gzip; a `.csv` name must not make the reader treat the bytes as text.
    assert bias_report.main(_cli_inputs(tmp_path, rows_name="rows.csv")) == 0


def test_the_cli_names_rows_that_are_not_gzip(tmp_path):
    with pytest.raises(SystemExit, match="not the gzipped CSV"):
        bias_report.main(_cli_inputs(tmp_path, compression=None))


def test_the_cli_names_rows_that_are_empty_truncated_or_missing(tmp_path):
    import gzip

    args = _cli_inputs(tmp_path)
    rows_path = tmp_path / "rows.csv.gz"
    whole = rows_path.read_bytes()

    rows_path.write_bytes(b"")
    with pytest.raises(SystemExit, match="not the gzipped CSV"):
        bias_report.main(args)

    rows_path.write_bytes(whole[: len(whole) // 2])
    with pytest.raises(SystemExit, match="not the gzipped CSV"):
        bias_report.main(args)

    corrupt = bytearray(gzip.compress(b"record_id,x\n" * 2000))
    corrupt[len(corrupt) // 2 : len(corrupt) // 2 + 20] = b"\xff" * 20  # a body that will not inflate
    rows_path.write_bytes(bytes(corrupt))
    with pytest.raises(SystemExit, match="not the gzipped CSV"):
        bias_report.main(args)

    rows_path.write_bytes(gzip.compress(b""))  # valid gzip, no CSV inside
    with pytest.raises(SystemExit, match="not the gzipped CSV"):
        bias_report.main(args)

    rows_path.unlink()
    with pytest.raises(SystemExit, match="not the gzipped CSV"):
        bias_report.main(args)


def test_the_cli_names_a_metrics_file_it_cannot_read(tmp_path):
    args = _cli_inputs(tmp_path)
    (tmp_path / "m.json").write_text("{not json", encoding="utf-8")
    with pytest.raises(SystemExit, match="not a readable metrics file"):
        bias_report.main(args)
    (tmp_path / "m.json").unlink()
    with pytest.raises(SystemExit, match="not a readable metrics file"):
        bias_report.main(args)


def test_a_missing_output_folder_is_refused_before_anything_is_written(tmp_path):
    args = _cli_inputs(tmp_path)
    with pytest.raises(SystemExit):
        bias_report.main([*args, "--markdown", str(tmp_path / "missing" / "bias.md")])
    assert not (tmp_path / "bias.json").exists(), "--out must not be written for a run that is refused"

    with pytest.raises(SystemExit):
        bias_report.main([*args[:-1], str(tmp_path / "missing" / "bias.json")])


def test_the_outputs_are_written_whole_and_leave_no_partial(tmp_path):
    assert bias_report.main([*_cli_inputs(tmp_path), "--markdown", str(tmp_path / "bias.md")]) == 0
    assert not list(tmp_path.glob("*.partial"))
    assert json.loads((tmp_path / "bias.json").read_text(encoding="utf-8"))["country"]["judged"] == 2


def test_a_metrics_file_of_the_wrong_shape_is_refused_clearly(tmp_path, world):
    rows, _ = world
    with pytest.raises(ValueError, match="no \\['overall', 'slices'\\]"):
        check_rows(rows, {"stage": "drawing", "limit": None})

    args = _cli_inputs(tmp_path)
    (tmp_path / "m.json").write_text("null", encoding="utf-8")
    with pytest.raises(SystemExit, match="expected a JSON object"):
        bias_report.main(args)


def test_a_console_that_cannot_print_the_report_does_not_fail_a_good_run(tmp_path, monkeypatch):
    # The heading holds ">=" as a single character that cp1252 has no code for; both files are
    # written before it is printed, so exit 1 would report a failure that did not happen.
    console = io.TextIOWrapper(io.BytesIO(), encoding="cp1252")
    monkeypatch.setattr(sys, "stdout", console)
    args = _cli_inputs(tmp_path)

    assert bias_report.main(args) == 0
    assert (tmp_path / "bias.json").exists()


def test_the_expectation_s_own_uncertainty_is_in_the_test():
    # X scores 0.6 on a label that the only other country, Y, scored 0.5 on from just 20 drawings.
    # By hand, with p(1-p) estimated without bias as 0.25 x 20/19 = 0.26316 (S6g3, KAN-135):
    # own part 200 x 0.26316 = 52.63; estimate part 200^2 x 0.26316 / 20 = 526.32; sd =
    # sqrt(578.95) / 200 = 0.12031, z = 0.1 / 0.12031 = 0.831, p = 0.406. Without the estimate's
    # part, z would be 2.83, p 0.0047: a country named on a comparison with twenty drawings. The
    # uncorrected plug-in gave sd 0.1173 and p 0.394.
    rows = make_rows([("X", 0, "easy", 200, 120), ("Y", 0, "easy", 20, 10)])

    tests = build_report(rows, metrics_for(rows))["country"]["tests"]

    assert tests.loc["X", "p_label_mix"] == pytest.approx(0.4059, abs=1e-3)
    assert not tests.loc["X", "named"]
    # The 95% interval on the difference uses the same variance: 0.1 +- 1.96 x 0.12031.
    assert tests.loc["X", "difference_low"] == pytest.approx(0.1 - 0.23580, abs=1e-4)
    assert tests.loc["X", "difference_high"] == pytest.approx(0.1 + 0.23580, abs=1e-4)


def test_a_gap_against_outside_rates_of_exactly_one_is_not_read_as_no_evidence():
    # Y scored 150 of 150 on the label, so the plug-in variance is zero. X's 50-point deficit must
    # not come out as p = 1: that would be "no evidence" for the largest gap there could be.
    rows = make_rows([("X", 0, "easy", 150, 75), ("Y", 0, "easy", 150, 150)])

    tests = build_report(rows, metrics_for(rows))["country"]["tests"]

    assert tests.loc["X", "difference"] == pytest.approx(-0.5)
    assert tests.loc["X", "p_label_mix"] < 1e-6 and tests.loc["X", "p_raw"] < 1e-6
    assert bool(tests.loc["X", "named"])


def test_no_gap_against_outside_rates_of_exactly_one_is_still_p_one():
    rows = make_rows([("X", 0, "easy", 150, 150), ("Y", 0, "easy", 150, 150)])

    tests = build_report(rows, metrics_for(rows))["country"]["tests"]

    assert (tests["p_label_mix"] == 1.0).all() and not tests["named"].any()


def test_holm_is_what_decides_who_is_named(world, monkeypatch):
    rows, metrics = world
    tests = build_report(rows, metrics)["country"]["tests"]
    assert tests["p_label_mix_holm"].to_dict() == pytest.approx(holm(tests["p_label_mix"].to_dict()))
    assert (tests["p_label_mix_holm"] > tests["p_label_mix"]).any(), "the correction must bite somewhere"

    # A line between B's raw p and its Holm p: named on the raw p, not named after the correction.
    raw, adjusted = tests.loc["B", "p_label_mix"], tests.loc["B", "p_label_mix_holm"]
    assert raw < adjusted
    monkeypatch.setattr(bias_report, "ALPHA", (raw + adjusted) / 2)
    assert "B" not in build_report(rows, metrics)["country"]["named"]


def test_top_five_and_top_one_are_not_the_same_column():
    # Ranks 0..4 are hits for top-5 only, except rank 0.
    rows = make_rows([("X", 0, "easy", 100, 0)])
    rows["rank"] = [0] * 20 + [3] * 30 + [7] * 50
    rows["hit"] = rows["rank"] < 5

    group = rates_by(rows, "country_code").loc["X"]

    assert group["top5"] == pytest.approx(0.5) and group["top1"] == pytest.approx(0.2)
    assert group["hits"] == 50 and bool(group["judged"])


def test_drawings_of_a_label_no_other_country_drew_are_left_out_and_said_so():
    rows = make_rows(
        [("X", 0, "easy", 120, 60), ("X", 1, "solo", 30, 0), ("Y", 0, "easy", 150, 75)],
    )

    report = build_report(rows, metrics_for(rows))
    x = report["country"]["tests"].loc["X"]

    assert x["compared"] == 120 and x["no_outside_label"] == 30
    # Observed counts the compared drawings only: 60 of 120, not 60 of 150 (which would be 0.4).
    assert x["observed"] == pytest.approx(0.5) and x["difference"] == pytest.approx(0.0)
    assert x["expected_from_label_mix"] == pytest.approx(0.5), "the solo drawings do not drag it down"
    assert any("30 drawings are left out" in line for line in bias_report.findings(report))


def test_a_country_none_of_whose_labels_is_drawn_elsewhere_is_refused_clearly():
    rows = make_rows([("X", 0, "easy", 150, 75), ("Y", 1, "other", 150, 75)])
    with pytest.raises(ValueError, match="cannot be tested"):
        build_report(rows, metrics_for(rows))


def test_a_split_with_no_judged_country_is_refused_clearly():
    rows = make_rows([("X", 0, "easy", 20, 10), ("Y", 0, "easy", 20, 10)])
    with pytest.raises(ValueError, match="nothing to judge"):
        country_tests(rows, [])
    with pytest.raises(ValueError, match="nothing to judge"):
        build_report(rows, metrics_for(rows))


def test_the_mitigation_names_the_largest_country_from_the_numbers(world):
    rows, metrics = world

    first = bias_report.findings(build_report(rows, metrics))[0]

    assert " is 44% of the drawings" in first  # X and Y tie at 4,000 of 9,020
    assert "difference_low" in first and "Mitigation, proposed for S6d" in first

    bigger = rows.copy()
    extra = make_rows([("Z", 0, "easy", 6000, 5400)])
    bigger = pd.concat([bigger, extra], ignore_index=True)
    again = bias_report.findings(build_report(bigger, metrics_for(bigger)))[0]
    assert "Z is 40% of the drawings" in again


# ------------------------------------------------------------------- S6g2: logging through tracking

GROUP_FIGURES = 6  # drawings, hits, top5, top1, top5_low, top5_high
TEST_FIGURES = 15  # a judged country's test, with effective_outside, less the group's `drawings`


def _written(world_rows, report_git=("feed123", False)):
    rows, metrics = world_rows
    return bias_report.report_to_json(build_report(rows, metrics), report_git)


def test_every_figure_is_logged_once_under_a_legal_name(world):
    from primer.drawing.tracking import bias_metrics

    names = bias_metrics(_written(world))

    countries, judged, labels = 5, 4, 2
    assert len(names) == 3 + 6 + countries * GROUP_FIGURES + judged * TEST_FIGURES + labels * GROUP_FIGURES
    assert all(LEGAL.match(name) for name in names)
    assert names["slice/country_code/B/drawings"] == 600, "the group's count, logged once"
    assert "slice/country_code/S/difference" not in names, "a country under the floor is not tested"
    assert names["slice/label/hard/top5"] == pytest.approx(400 / 4300)


def test_the_verdict_is_logged_as_counts_and_named_codes(world):
    from primer.drawing.tracking import bias_metrics, bias_params

    written = _written(world)
    metrics, params = bias_metrics(written), bias_params(written)

    assert written["country"]["named"] == ["B"]
    assert metrics["countries_named"] == 1 and metrics["countries_judged"] == 4
    assert params["named_countries"] == "B"
    assert params["report_git_sha"] == "feed123" and params["report_git_dirty"] == "false"
    assert params["prompt_template"] == "a child's drawing of a {label}."


def test_every_verdict_count_and_param_is_pinned_by_value():
    # A sub-floor category ("rare") and an unknown dirty state, so a count of all slices, a
    # swapped min and max, and "none" for "unknown" all read differently from the right answer.
    from primer.drawing.tracking import bias_metrics, bias_params

    rows = make_rows(
        [
            ("X", 0, "easy", 2000, 1800),
            ("X", 1, "hard", 2000, 200),
            ("Y", 0, "easy", 2000, 1800),
            ("Y", 1, "hard", 2000, 200),
            ("A", 0, "easy", 400, 360),
            ("B", 0, "easy", 300, 270),
            ("B", 1, "hard", 300, 0),
            ("S", 0, "easy", 20, 20),
            ("S", 5, "rare", 10, 0),
        ]
    )
    written = bias_report.report_to_json(build_report(rows, metrics_for(rows)), ("feed123", None))

    metrics, params = bias_metrics(written), bias_params(written)

    assert metrics["countries_judged"] == 4 and metrics["countries_named"] == 1
    assert metrics["countries_raw_named"] == 4, "B, A, X and Y: the raw test names more than the verdict"
    assert metrics["categories_judged"] == 2 and written["category"]["slices"] == 3
    assert metrics["category_top5_min"] == pytest.approx(400 / 4300)
    assert metrics["category_top5_max"] == pytest.approx(4250 / 4720)
    assert params == {
        "alpha": "0.05",
        "small_slice": "100",
        "named_countries": "B",
        "raw_named_countries": "B,A,X,Y",
        "report_git_sha": "feed123",
        "report_git_dirty": "unknown",
        "prompt_template": "a child's drawing of a {label}.",
    }


def test_no_judged_category_logs_no_extremes_rather_than_nan():
    from primer.drawing.tracking import bias_metrics

    rows = make_rows(
        [(country, i, f"L{i}", 1, 0) for country in ("X", "Y") for i in range(150)]
    )  # two countries of 150, 150 categories of 2
    written = bias_report.report_to_json(build_report(rows, metrics_for(rows)))

    metrics = bias_metrics(written)

    assert metrics["categories_judged"] == 0 and metrics["countries_judged"] == 2
    assert "category_top5_min" not in metrics and "category_top5_max" not in metrics
    assert not any(math.isnan(value) for value in metrics.values()), "no NaN is logged"


def test_the_run_can_be_rebuilt_from_the_written_file(world):
    from primer.drawing.tracking import bias_metrics, bias_params, bias_result, run_tags

    written = _written(world)
    from_file = json.loads(json.dumps(written))  # what `eval/bias.json` holds

    result = bias_result(from_file)

    assert run_tags(result, owner="m1", kind="bias")["data_version"] == "v1.1"
    assert run_tags(result, owner="m1", kind="bias")["base_model"] == "enc"
    assert bias_metrics(from_file) == bias_metrics(written) and bias_params(from_file) == bias_params(written)


@pytest.mark.parametrize("blank", [None, ""], ids=["none", "empty"])
@pytest.mark.parametrize("missing", ["data_version", "encoder"])
def test_a_report_that_does_not_say_what_it_scored_is_refused_not_tagged_none(world, missing, blank):
    from primer.drawing.tracking import bias_result

    rows, metrics = world
    written = bias_report.report_to_json(build_report(rows, metrics | {missing: blank}))
    with pytest.raises(ValueError, match=missing):
        bias_result(written)


CANDIDATE = {
    "weights": "vision.safetensors",
    "weights_sha256": "ab12cd34ef56" + "0" * 52,
    "steps": 300,
    "data_version": "v1.1",
    "git_sha": "abc1234",
    "git_dirty": False,
}


def test_a_candidates_report_does_not_say_the_mitigation_is_not_applied(world):
    rows, metrics = world

    base = bias_report.findings(build_report(rows, metrics))[0]
    candidate = bias_report.findings(build_report(rows, metrics | {"candidate": CANDIDATE}))[0]

    assert "not applied here" in base and "then re-run this report on the candidate" in base
    assert "not applied here" not in candidate and "re-run this report" not in candidate
    assert "max_country_share" in candidate, "says where the cap is recorded"
    assert "difference_low" in candidate, "the bar the candidate is held to stays"
    assert "train_config.max_country_share" in candidate
    assert "is 44% of the drawings" not in candidate, "no dangling share without the clause it belonged to"


def test_a_candidates_report_with_no_country_named_does_not_talk_as_if_it_were_the_baseline():
    even = make_rows([("X", 0, "easy", 1000, 900), ("Y", 0, "easy", 1000, 900)])

    base = bias_report.findings(build_report(even, metrics_for(even)))
    candidate = bias_report.findings(build_report(even, metrics_for(even, candidate=CANDIDATE)))

    assert (
        "*Mitigation ruled out* for country at this sample size, which is not the same as no gap: " in base[0]
    )
    assert "Mitigation ruled out" not in candidate[0] and "No country gap is named" in candidate[0]
    assert "S6d re-runs this report on the fine-tuned model" in base[0]
    assert "S6d re-runs this report" not in candidate[0] and "read it against the baseline" in candidate[0]
    assert "Mitigation, proposed for S6d:" in base[-1]
    assert "Mitigation, proposed for S6d:" not in candidate[-1] and "for a candidate" in candidate[-1]


def test_a_candidates_identity_is_in_the_provenance_and_the_markdown_summary(world):
    rows, metrics = world

    report = build_report(rows, metrics | {"candidate": CANDIDATE})

    assert report["provenance"]["candidate"] == CANDIDATE
    assert bias_report.report_to_json(report)["provenance"]["candidate"] == CANDIDATE
    summary = bias_report.render_markdown(report).splitlines()[2]
    assert "`ab12cd34ef56`" in summary and "300 steps" in summary and "data `v1.1`" in summary


def test_the_base_towers_report_names_no_candidate(world):
    rows, metrics = world

    report = build_report(rows, metrics)

    assert report["provenance"]["candidate"] is None
    assert "Candidate weights" not in bias_report.render_markdown(report)


def test_the_licence_and_attribution_travel_with_the_report_into_the_run(world):
    # The rows are a derivative of CC-BY Quick, Draw! records; the sensitivity file records the
    # licence and `run_params` logs it, so the bias run must too.
    from primer.drawing.tracking import bias_result, run_params

    rows, metrics = world
    metrics = metrics | {
        "license": ["CC-BY-4.0"],
        "attribution": ["Quick, Draw! Dataset, Google Creative Lab"],
    }
    written = bias_report.report_to_json(build_report(rows, metrics))

    assert written["provenance"]["license"] == ["CC-BY-4.0"]
    assert written["provenance"]["attribution"] == ["Quick, Draw! Dataset, Google Creative Lab"]
    assert run_params(bias_result(written))["license"] == "CC-BY-4.0"


def test_a_setting_the_report_could_not_fill_is_left_out_not_logged_as_none(world):
    from primer.drawing.tracking import bias_result, run_params

    rows, metrics = world  # no licence, no attribution in this file; blank the device too
    written = bias_report.report_to_json(build_report(rows, metrics | {"device": None}))

    params = run_params(bias_result(written))

    assert "license" not in params and "device" not in params, "absent, not the string 'None'"
    assert params["split"] == "test"


def test_rows_that_change_after_the_report_was_computed_are_not_logged(tmp_path, monkeypatch):
    # The upload is by path, minutes later over the tunnel: the bytes logged must be the bytes hashed.
    logged = []
    monkeypatch.setattr(bias_report, "log_to_mlflow", lambda *args, **kwargs: logged.append(args) or "run-1")
    monkeypatch.setenv("MLFLOW_TRACKING_URI", "http://localhost:5000")
    args = _cli_inputs(tmp_path)
    rows_path = tmp_path / "rows.csv.gz"

    def rewrite_rows_then_report_git(package):
        rows_path.write_bytes(rows_path.read_bytes() + b"x")  # someone touches the file mid-run
        return ("feed123", False)

    monkeypatch.setattr(bias_report, "git_state", rewrite_rows_then_report_git)

    with pytest.raises(SystemExit, match="changed while the report was being written"):
        bias_report.main([*args, "--mlflow", "--owner", "m1"])

    assert logged == [], "nothing is logged for rows that are no longer the ones reported"


def test_the_report_module_loads_neither_mlflow_nor_torch():
    # bias_report imports tracking at module level; both must stay light, so that reading a report
    # (or running the tests) does not pull the tracking client or the model stack in.
    import subprocess

    code = (
        "import sys, primer.drawing.bias_report; "
        "heavy = [m for m in ('mlflow', 'torch', 'transformers') if m in sys.modules]; "
        "sys.exit(1 if heavy else 0)"
    )
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert result.returncode == 0, "importing the report loaded mlflow, torch or transformers"


def test_an_unloggable_report_is_refused_before_anything_is_written(tmp_path, monkeypatch):
    monkeypatch.setattr(bias_report, "log_to_mlflow", lambda *args, **kwargs: pytest.fail("logged"))
    monkeypatch.setenv("MLFLOW_TRACKING_URI", "http://localhost:5000")
    args = _cli_inputs(tmp_path)
    metrics = json.loads((tmp_path / "m.json").read_text(encoding="utf-8"))
    metrics.pop("encoder")
    (tmp_path / "m.json").write_text(json.dumps(metrics), encoding="utf-8")

    with pytest.raises(SystemExit, match="cannot log"):
        bias_report.main([*args, "--mlflow", "--owner", "m1"])

    assert not (tmp_path / "bias.json").exists(), "nothing is written for a refused request"
    assert bias_report.main(args) == 0, "the same file is a fine report when nothing is logged"


def test_every_real_label_and_country_code_gets_its_own_legal_name():
    from primer.drawing.tracking import slice_metric_name

    path = Path(bias_report.__file__).parent / "configs" / "quickdraw_categories.txt"
    labels = [
        line for line in path.read_text(encoding="utf-8").splitlines() if line and not line.startswith("#")
    ]
    codes = [a + b for a in string.ascii_uppercase for b in string.ascii_uppercase] + ["unknown"]

    assert len(labels) == 345
    for key, values in (("label", labels), ("country_code", codes)):
        names = {slice_metric_name(key, value, "top5") for value in values}
        assert len(names) == len(values), f"two {key} values clean to one metric name"
        assert all(LEGAL.match(name) for name in names)


def test_the_run_is_tagged_with_the_scoring_run_and_carries_its_settings(world, fake_mlflow, tmp_path):
    from primer.drawing import tracking

    rows, metrics = world
    metrics = metrics | {"git_sha": "score99", "git_dirty": True}
    written = bias_report.report_to_json(build_report(rows, metrics), ("feed123", False))
    out = tmp_path / "bias.json"
    out.write_text("{}", encoding="utf-8")

    tracking.log_run(
        kind="bias", result=tracking.bias_result(written), metrics_path=out, owner="m1", run_name="s6g-bias"
    )

    tags = next(call[2] for call in fake_mlflow.calls if call[0] == "start")
    params = next(call[1] for call in fake_mlflow.calls if call[0] == "params")
    assert tags["kind"] == "bias" and tags["gate_eligible"] == "false"
    assert tags["git_sha"] == "score99" and tags["git_dirty"] == "true", "the scoring run's commit"
    assert params["report_git_sha"] == "feed123", "the report's own commit is a param"
    for key in ("split", "encoder_revision", "device", "dtype", "alpha", "named_countries"):
        assert key in params


def test_the_provenance_copies_whether_the_scoring_tree_was_dirty(world):
    rows, metrics = world
    report = build_report(rows, metrics | {"git_dirty": True})

    assert report["provenance"]["git_dirty"] is True


@pytest.mark.parametrize(
    "extra, env, message",
    [
        (["--mlflow"], {"MLFLOW_TRACKING_URI": "http://localhost:5000"}, "--owner is required"),
        (["--mlflow", "--owner", "m1"], {}, "MLFLOW_TRACKING_URI"),
    ],
    ids=["no-owner", "no-tracking-server"],
)
def test_a_bad_mlflow_request_is_refused_before_either_input_is_read(
    tmp_path, monkeypatch, capsys, extra, env, message
):
    def boom(*args, **kwargs):
        raise AssertionError("no input may be read before the request is checked")

    monkeypatch.setattr(bias_report.pd, "read_csv", boom)
    monkeypatch.setattr(Path, "read_text", boom)
    monkeypatch.delenv("MLFLOW_TRACKING_URI", raising=False)
    for key, value in env.items():
        monkeypatch.setenv(key, value)

    with pytest.raises(SystemExit):
        bias_report.main(
            ["--metrics", "m.json", "--rows", "r.csv.gz", "--out", str(tmp_path / "b.json"), *extra]
        )
    assert message in capsys.readouterr().err


def test_the_cli_logs_the_file_it_wrote_through_the_shared_helper(tmp_path, monkeypatch):
    from primer.drawing import evaluate

    logged, asked = [], []
    monkeypatch.setattr(
        bias_report, "log_to_mlflow", lambda *args, **kwargs: logged.append((args, kwargs)) or "run-1"
    )
    monkeypatch.setattr(bias_report, "git_state", lambda package: asked.append(package) or ("feed123", False))
    monkeypatch.setenv("MLFLOW_TRACKING_URI", "http://localhost:5000")
    args = _cli_inputs(tmp_path)

    assert bias_report.main([*args, "--mlflow", "--owner", "m1"]) == 0

    assert asked == [evaluate.PACKAGE], "the dirty check covers the drawing package, as S2's other callers do"
    assert bias_report.PACKAGE is evaluate.PACKAGE, "one definition of the folder"
    (((kind, result, out, owner, run_name), extra),) = logged
    written = json.loads(out.read_text(encoding="utf-8"))
    assert (kind, owner, run_name) == ("bias", "m1", "s6g-bias")
    assert out == tmp_path / "bias.json" and written["report_git_sha"] == "feed123"
    assert result["data_version"] == "v1.1" and result["country"] == written["country"]
    assert extra == {"extra_artifacts": (tmp_path / "rows.csv.gz",)}, "the rows ride along as an artifact"


def test_the_report_records_the_hash_of_the_rows_it_came_from(tmp_path):
    import hashlib

    args = _cli_inputs(tmp_path)
    rows_bytes = (tmp_path / "rows.csv.gz").read_bytes()
    assert bias_report.main(args) == 0

    written = json.loads((tmp_path / "bias.json").read_text(encoding="utf-8"))
    assert written["rows_sha256"] == hashlib.sha256(rows_bytes).hexdigest()
    from primer.drawing.tracking import bias_params

    assert bias_params(written)["rows_sha256"] == written["rows_sha256"]
    assert "rows_sha256" not in bias_params(bias_report.report_to_json(build_report(*_world_rows())))


def _world_rows():
    rows = make_rows([("X", 0, "easy", 120, 60), ("Y", 0, "easy", 150, 75)])
    return rows, metrics_for(rows)


def test_without_mlflow_nothing_is_logged(tmp_path, monkeypatch):
    monkeypatch.setattr(
        bias_report, "log_to_mlflow", lambda *args, **kwargs: pytest.fail("logged without --mlflow")
    )

    assert bias_report.main(_cli_inputs(tmp_path)) == 0


def test_the_report_logs_through_the_shared_rules_and_never_imports_mlflow():
    import ast
    import inspect

    from primer.drawing import evaluate

    tree = ast.parse(inspect.getsource(bias_report))
    modules = {
        alias.name for node in ast.walk(tree) if isinstance(node, ast.Import) for alias in node.names
    } | {node.module or "" for node in ast.walk(tree) if isinstance(node, ast.ImportFrom)}
    assert not any(name.split(".")[0] == "mlflow" for name in modules)
    assert bias_report.log_to_mlflow is evaluate.log_to_mlflow, "the shared logger, not a second copy"


# --------------------------------------------------------------------- --baseline (S6d-2b's bar)

BAR_CANDIDATE = {"weights_sha256": "abc"}


def _scored(tmp_path, name, groups, **overrides):
    """One scoring run's files in ``tmp_path / name``: ``bias_report`` arguments for its report."""
    folder = tmp_path / name
    folder.mkdir()
    rows = make_rows(groups)
    rows.to_csv(folder / "rows.csv.gz", index=False, compression="gzip")
    (folder / "m.json").write_text(json.dumps(metrics_for(rows, **overrides)), encoding="utf-8")
    return [
        "--metrics",
        str(folder / "m.json"),
        "--rows",
        str(folder / "rows.csv.gz"),
        "--out",
        str(folder / "bias.json"),
        "--markdown",
        str(folder / "bias.md"),
    ]


BASE_GROUPS = [("NA", 0, "easy", 150, 120), ("US", 0, "easy", 150, 90)]


def _baseline(tmp_path):
    args = _scored(tmp_path, "base", BASE_GROUPS)
    assert bias_report.main(args) == 0
    return tmp_path / "base" / "bias.json"


def _candidate_args(tmp_path, groups, baseline):
    return [*_scored(tmp_path, "cand", groups, candidate=BAR_CANDIDATE), "--baseline", str(baseline)]


def test_the_bar_is_in_the_json_the_findings_the_markdown_and_the_console(tmp_path, capsys):
    baseline = _baseline(tmp_path)
    capsys.readouterr()

    assert bias_report.main(_candidate_args(tmp_path, BASE_GROUPS, baseline)) == 0

    written = json.loads((tmp_path / "cand" / "bias.json").read_text(encoding="utf-8"))
    base = json.loads(baseline.read_text(encoding="utf-8"))
    assert written["bar"]["passes"] and written["bar"]["checked"]["US"]["verdict"] == "held"
    assert written["bar"]["baseline_rows_sha256"] == base["rows_sha256"] is not None
    lines = bias_report.bar_lines(written["bar"])
    assert written["findings"][-len(lines) :] == lines
    assert "Against the baseline, the candidate passes" in lines[0]
    for text in ((tmp_path / "cand" / "bias.md").read_text(encoding="utf-8"), capsys.readouterr().out):
        for line in lines:
            assert line in text, "the verdict the JSON carries is not left out of the Markdown or the console"


def test_a_failing_bar_is_said_everywhere_and_still_exits_zero(tmp_path):
    baseline = _baseline(tmp_path)
    worse = [("NA", 0, "easy", 150, 120), ("US", 0, "easy", 150, 40)]

    assert bias_report.main(_candidate_args(tmp_path, worse, baseline)) == 0, "a yardstick, not a test"

    written = json.loads((tmp_path / "cand" / "bias.json").read_text(encoding="utf-8"))
    assert not written["bar"]["passes"] and written["bar"]["rejected"] == ["US"]
    assert any("the candidate fails (US)" in finding for finding in written["findings"])
    assert any("**Rejected**" in finding and "US" in finding for finding in written["findings"])
    assert "the candidate fails (US)" in (tmp_path / "cand" / "bias.md").read_text(encoding="utf-8")


def test_without_a_baseline_there_is_no_bar_and_no_verdict_line(tmp_path):
    args = _scored(tmp_path, "cand", BASE_GROUPS, candidate=BAR_CANDIDATE)

    assert bias_report.main(args) == 0

    written = json.loads((tmp_path / "cand" / "bias.json").read_text(encoding="utf-8"))
    assert "bar" not in written
    assert "Against the baseline" not in (tmp_path / "cand" / "bias.md").read_text(encoding="utf-8")


@pytest.mark.parametrize(
    "contents",
    ["not json", "[]", '"a string"', "{}", '{"provenance": "x"}', '{"provenance": {}, "country": []}'],
)
def test_a_baseline_that_is_not_a_bias_report_is_a_clean_exit_and_writes_nothing(tmp_path, contents):
    bad = tmp_path / "bad.json"
    bad.write_text(contents, encoding="utf-8")

    with pytest.raises(SystemExit, match="cannot hold this report to"):
        bias_report.main(_candidate_args(tmp_path, BASE_GROUPS, bad))

    assert not (tmp_path / "cand" / "bias.json").exists()


def test_a_baseline_whose_tests_lack_the_fields_the_bar_reads_is_a_clean_exit(tmp_path):
    baseline = _baseline(tmp_path)
    broken = json.loads(baseline.read_text(encoding="utf-8"))
    broken["country"]["tests"] = [{"country_code": "US"}]
    baseline.write_text(json.dumps(broken), encoding="utf-8")

    with pytest.raises(SystemExit, match="cannot hold this report to"):
        bias_report.main(_candidate_args(tmp_path, BASE_GROUPS, baseline))


def test_a_missing_baseline_file_is_a_clean_exit(tmp_path):
    with pytest.raises(SystemExit, match="cannot hold this report to"):
        bias_report.main(_candidate_args(tmp_path, BASE_GROUPS, tmp_path / "absent.json"))


def test_a_report_that_is_not_a_candidates_cannot_be_held_to_the_bar(tmp_path):
    baseline = _baseline(tmp_path)
    args = [
        *_scored(tmp_path, "cand", BASE_GROUPS),
        "--baseline",
        str(baseline),
    ]  # no `candidate` in the metrics

    with pytest.raises(SystemExit, match="base tower's"):
        bias_report.main(args)
