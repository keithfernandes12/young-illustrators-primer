"""S6g's bias report in `bias_report.py`, on hand-built rows whose answers are known.

No weights and no bucket. Rows are built so that each statistical claim is checkable by hand: a
country whose raw gap is all label mix must not be named, and one with the same mix but worse
accuracy must be.
"""

from __future__ import annotations

import io
import json
import sys

import pandas as pd
import pytest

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


def test_a_country_that_dominates_its_labels_is_flagged_as_resting_on_few_outside_drawings():
    # Y draws each label one fewer time than the line, so X's expectation for every label rests on
    # that many outside drawings; Y's rests on X's 100 per label.
    m = bias_report.MIN_OUTSIDE_PER_LABEL
    labels = 12  # Y needs 100 drawings to be judged: 12 labels of m-1
    report = _dominated([100] * labels, [m - 1] * labels)
    tests = report["country"]["tests"]

    assert tests.loc["X", "outside_per_label_median"] == m - 1
    assert tests.loc["Y", "outside_per_label_median"] == 100
    assert bool(tests.loc["X", "thin_outside"]) and not bool(tests.loc["Y", "thin_outside"])
    warning = [line for line in bias_report.findings(report) if "outside drawings per label" in line]
    assert len(warning) == 1 and "1 judged countries" in warning[0] and "X" in warning[0]
    assert "thin_outside" in bias_report.report_to_json(report)["country"]["tests"][0]


def test_exactly_the_line_is_not_thin():
    m = bias_report.MIN_OUTSIDE_PER_LABEL
    report = _dominated([100] * 10, [m] * 10)  # Y: 10 labels of m is 100 drawings

    tests = report["country"]["tests"]
    assert tests.loc["X", "outside_per_label_median"] == m and not bool(tests.loc["X", "thin_outside"])


def test_thin_is_the_median_over_the_countrys_drawings_not_the_mean_or_the_minimum():
    # Label 0 has 3 outside drawings and label 1 has 300. When most of X's drawings are on label 0
    # the median is 3 (thin) though the mean is far above the line; when most are on label 1 the
    # median is 300 (not thin) though the minimum is 3.
    mostly_thin = _dominated([600, 400], [3, 300])["country"]["tests"]
    mostly_fine = _dominated([300, 700], [3, 300])["country"]["tests"]

    assert mostly_thin.loc["X", "outside_per_label_median"] == 3 and bool(
        mostly_thin.loc["X", "thin_outside"]
    )
    assert mostly_fine.loc["X", "outside_per_label_median"] == 300 and not bool(
        mostly_fine.loc["X", "thin_outside"]
    )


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
    # By hand: own part 200 x 0.25 = 50; estimate part 200^2 x 0.25 / 20 = 500; sd = sqrt(550)/200,
    # z = 0.1 / 0.1173 = 0.853, p = 0.394. Without the estimate's part, z would be 2.83, p 0.0047:
    # a country named on a comparison with twenty drawings.
    rows = make_rows([("X", 0, "easy", 200, 120), ("Y", 0, "easy", 20, 10)])

    tests = build_report(rows, metrics_for(rows))["country"]["tests"]

    assert tests.loc["X", "p_label_mix"] == pytest.approx(0.3938, abs=1e-3)
    assert not tests.loc["X", "named"]
    # The 95% interval on the difference uses the same variance: 0.1 +- 1.96 x sqrt(550) / 200.
    assert tests.loc["X", "difference_low"] == pytest.approx(0.1 - 0.22981, abs=1e-4)
    assert tests.loc["X", "difference_high"] == pytest.approx(0.1 + 0.22981, abs=1e-4)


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
