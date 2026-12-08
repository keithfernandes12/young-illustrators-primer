"""The drawing recogniser's bias report: per-slice accuracy, disparities named, a mitigation (S6g).

    python -m primer.drawing.evaluate --model M --version v1.1 --split test --out m.json \\
        --per-drawing rows.csv.gz
    python -m primer.drawing.bias_report --metrics m.json --rows rows.csv.gz \\
        --out bias.json --markdown bias.md [--mlflow --owner NAME]

Step 3 of `docs/engineering/model-development.md` for the drawing stage, logged with ``--mlflow`` (S6g2):
per-slice metrics over its two slice keys, ``country_code`` and category (the label), with every
disparity either named or ruled out by the numbers, and a mitigation proposed or ruled out for
`CARD.md`.

**What makes a disparity "named" here, and not noise.** With 54 judged countries, many near the
100-drawing floor, best minus worst mostly measures sample size. So only countries with at least
`SMALL_SLICE` drawings are judged, each is tested, and a judged country is named when:

- **Its label mix is controlled for.** Countries draw different things, and labels differ in
  difficulty by a factor of ten. A country's *expected* accuracy is the mean, over its own
  drawings, of each label's accuracy **in the other countries** (leave-country-out, so the US,
  with 45% of the split, is not compared with itself). Observed minus expected is the disparity
  that label mix does not explain.
- **A two-sided z-test on that difference, Holm-corrected** across the judged countries, gives
  p < ``ALPHA``.

Reported beside the verdict, and not part of it:

- A Wilson 95% interval on each slice's own top-5 accuracy.
- A 95% interval on the difference itself (``difference_low`` / ``difference_high``), from the
  same variance as the test and **not** adjusted for the number of countries. It is the yardstick
  for comparing a candidate with this baseline: for a country named below its label mix (in the
  baseline or the candidate), reject a candidate whose difference falls by more than the baseline's
  half-width; for one above, report the move and do not reject on it. A yardstick, not a test (two
  noisy estimates on the same drawings), so S6d may tighten it. A country named below its label mix
  in one report and missing from the other's tests is ``unmeasured`` and fails; a baseline that is a
  candidate's report, or not comparable (other drawings, scoring or test settings), is refused.
  `CARD.md` *Slices* is the single statement of the bar; this and the generated findings repeat it. A
  failing bar still exits 0.
- The unadjusted test (against the other countries' overall rate), so a reader can see how much of
  a raw gap the label mix accounts for.

Limits: drawings are treated as independent. Quick, Draw! rows carry no drawer id, so a player who
drew many items, or a country-by-label style effect, would make the p-values too small and this
cannot be adjusted for. "Named" is statistical, not practical: at the US's size a gap of a couple of
points is named, so read ``difference`` and its interval, not only the verdict.

The rows are checked against the metrics file before anything is computed. They must reproduce
its drawing count, its ``drawing_top5_acc`` and every slice exactly; otherwise they are not the run
the file describes. A ``--limit`` probe is refused, because it is a timing check and never a
result.

Fairlearn's ``MetricFrame`` computes the per-slice rates, as `primer.data.bias` does for the data's
own recogniser.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import math
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import pandas as pd
from fairlearn.metrics import MetricFrame, count, selection_rate

from primer._git import git_state
from primer.drawing.evaluate import (
    PACKAGE,
    add_mlflow_arguments,
    check_mlflow_arguments,
    hits_from_ranks,
    log_to_mlflow,
    write_atomic,
)
from primer.drawing.model import check_baseline_identity, full_sha256
from primer.drawing.slices import SMALL_SLICE
from primer.drawing.tracking import bias_result

#: The two-sided z for a 95% interval.
Z95 = 1.959963984540054
#: Family-wise error rate for naming a country, after Holm.
ALPHA = 0.05
#: The lowest effective outside count per label (`effective_outside`) at which the corrected test
#: has been shown calibrated. Below it a country is flagged ``thin_outside`` and **warned about, not
#: refused** (the KAN-38 owner, 2026-12-02): it stays judged and tested, with an interval that is
#: wide rather than wrong. `tests/drawing/null_calibration.py` (seed 2, 2,000 worlds with no
#: disparity, S6g3) rejected at p < 0.05 in 4.3% of worlds for a country at an effective 2.4 (a
#: median of 3), 4.9% at 5.1 (a median of 6) and 5.2% at 25, against 18.5%, 9.1% and 5.9% for the
#: uncorrected plug-in. Nothing smaller was simulated, so below 2.4 calibration is unmeasured.
MIN_EFFECTIVE_OUTSIDE = 2.4
#: How many of the hardest and easiest categories the report lists.
CATEGORY_LIST = 10
#: What `slices.slice_values` calls a drawing with no country code.
UNKNOWN_COUNTRY = "unknown"
ROW_COLUMNS = ("record_id", "label_index", "label", "country_code", "rank", "hit")
#: The scoring run's settings the report copies from the metrics file.
PROVENANCE = (
    "data_version",
    "split",
    "encoder",
    "encoder_revision",
    "device",
    "dtype",
    "git_sha",
    "git_dirty",
    # The rows are a derivative of Quick, Draw! records that carry these, and the sensitivity file
    # records them too; `run_params` logs the licence.
    "license",
    "attribution",
    # Whose weights were scored (S6d-2a): absent for the base tower, so a candidate's report is
    # never read as the baseline's.
    "candidate",
)


# ------------------------------------------------------------------------------------- statistics


def wilson(hits: int, n: int, z: float = Z95) -> tuple[float, float]:
    """The Wilson score interval for ``hits`` of ``n``. Stays inside [0, 1] at small ``n``."""
    if n < 1:
        raise ValueError("an interval needs at least one drawing")
    if not 0 <= hits <= n:
        raise ValueError(f"{hits} hits of {n} drawings is impossible")
    p = hits / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return max(0.0, centre - half), min(1.0, centre + half)


def two_sided_p(z: float) -> float:
    """The two-sided normal tail probability of ``z``."""
    return math.erfc(abs(z) / math.sqrt(2))


def holm(p_values: Mapping[str, float]) -> dict[str, float]:
    """Holm-adjusted p-values, which control the family-wise error rate without assuming independence."""
    ordered = sorted(p_values.items(), key=lambda item: (item[1], item[0]))
    m = len(ordered)
    adjusted: dict[str, float] = {}
    running = 0.0
    for i, (name, p) in enumerate(ordered):
        running = max(running, min(1.0, (m - i) * p))
        adjusted[name] = running
    return adjusted


# ------------------------------------------------------------------------------------ reconciling


def check_rows(rows: pd.DataFrame, metrics: Mapping[str, Any]) -> None:
    """Refuse rows that are not the run ``metrics`` describes, or that came from a probe."""
    missing = [c for c in ROW_COLUMNS if c not in rows.columns]
    if missing:
        raise ValueError(f"the rows file lacks {missing}; write it with evaluate --per-drawing")
    absent = [key for key in ("overall", "slices") if key not in metrics]
    if absent:
        raise ValueError(f"the metrics file has no {absent}: it is not a drawing metrics file")
    if metrics.get("stage") != "drawing":
        raise ValueError(f"the metrics file is a {metrics.get('stage')!r} file, not a drawing one")
    if metrics.get("limit") is not None:
        raise ValueError("the metrics file is a --limit probe: a timing check, never a result")
    try:
        n = int(metrics["overall"]["drawings"])
        file_accuracy = metrics["overall"]["drawing_top5_acc"]
        entries = [
            (str(entry["value"]), int(entry["n"]), entry["metrics"]["drawing_top5_acc"])
            for entry in metrics["slices"]
            if entry["key"] == "country_code"
        ]
    except (KeyError, TypeError, ValueError) as error:
        raise ValueError(f"the metrics file is not shaped like evaluate's output: {error!r}") from error
    if not pd.api.types.is_numeric_dtype(rows["rank"]):
        raise ValueError("a rank in the rows file is not a number")
    if rows["record_id"].duplicated().any():
        raise ValueError("a drawing appears twice in the rows file")
    if (rows["hit"] != pd.Series(hits_from_ranks(rows["rank"].tolist()), index=rows.index)).any():
        raise ValueError("a row's hit disagrees with its rank")
    # The categories key on `label` and the country tests on `label_index`: if the two disagree,
    # the report would describe one set of categories and test another.
    if (
        rows.groupby("label_index")["label"].nunique().gt(1).any()
        or rows.groupby("label")["label_index"].nunique().gt(1).any()
    ):
        raise ValueError("label and label_index are not one-to-one in the rows")
    if len(rows) != n:
        raise ValueError(f"the rows file has {len(rows)} drawings; the metrics file scored {n}")
    accuracy = int(rows["hit"].sum()) / len(rows)
    if accuracy != file_accuracy:
        raise ValueError(
            f"the rows give drawing_top5_acc {accuracy!r}; the metrics file says "
            f"{file_accuracy!r}: they are not the same run"
        )
    by_country = rows.groupby("country_code")["hit"].agg(["sum", "count"])
    # Both directions: every slice the file lists must be in the rows (below), and every country the
    # rows carry must be a slice the file lists, or a country could hide behind the totals.
    if {value for value, _, _ in entries} != set(by_country.index.astype(str)):
        raise ValueError("the rows' countries are not the metrics file's country slices")
    for value, slice_n, slice_accuracy in entries:
        got = by_country.loc[value]  # present: the sets were just checked equal
        if int(got["count"]) != slice_n or int(got["sum"]) / int(got["count"]) != slice_accuracy:
            raise ValueError(f"country {value!r} does not match the metrics file's slice")


# ----------------------------------------------------------------------------------------- slices


def rates_by(rows: pd.DataFrame, key: str) -> pd.DataFrame:
    """Per-group drawings, top-5 and top-1 accuracy (Fairlearn), with a Wilson interval on top-5."""
    hits = rows["hit"].astype(int).to_numpy()
    top1 = (rows["rank"] == 0).astype(int).to_numpy()
    frame = MetricFrame(
        metrics={"drawings": count, "top5": selection_rate},
        y_true=hits,
        y_pred=hits,
        sensitive_features=rows[key].astype(str).to_numpy(),
    ).by_group
    frame["top1"] = MetricFrame(
        metrics=selection_rate, y_true=top1, y_pred=top1, sensitive_features=rows[key].astype(str).to_numpy()
    ).by_group
    frame["drawings"] = frame["drawings"].astype(int)
    frame["hits"] = (frame["top5"] * frame["drawings"]).round().astype(int)
    bounds = [wilson(int(h), int(n)) for h, n in zip(frame["hits"], frame["drawings"], strict=True)]
    frame["top5_low"] = [low for low, _ in bounds]
    frame["top5_high"] = [high for _, high in bounds]
    frame["judged"] = frame["drawings"] >= SMALL_SLICE
    return frame.sort_values("drawings", ascending=False)


def label_spread(hits: pd.Series, elsewhere: pd.Series) -> pd.Series:
    """An unbiased estimate of each label's p(1-p), from ``hits`` of ``elsewhere`` outside drawings.

    The plug-in p̂(1-p̂) is biased low by (m-1)/m, which is what made a thin country's p-values too
    small (KAN-135); multiplying by m/(m-1) removes that bias. A label seen once outside has no
    unbiased estimate, so it takes half a hit and half a miss instead: (h+½)/(m+1). Chosen over
    half-hit shrinkage for every label, and over both together, by the null simulation in
    `tests/drawing/null_calibration.py` (S6g3): shrinkage alone was conservative at the thin end
    (3.1% where 5% is nominal) and the two together badly so (0.6%), while this was 4.3% to 5.2% at
    every size.
    """
    rate = hits / elsewhere
    unbiased = rate * (1 - rate) * elsewhere / (elsewhere - 1).clip(lower=1)
    shrunk = (hits + 0.5) / (elsewhere + 1)
    return unbiased.where(elsewhere > 1, shrunk * (1 - shrunk))


def _mix_variance(drawn: pd.Series, elsewhere: pd.Series, spread: pd.Series, n: int) -> float:
    """Variance of observed minus the label-mix expectation, for a country of ``n`` compared drawings.

    Per label: ``drawn`` (k) times here, ``elsewhere`` (m) drawings in the other countries, and
    ``spread`` an estimate of p(1-p). The country's own hits contribute k p(1-p); estimating p from
    the m outside drawings contributes k² p(1-p)/m.
    """
    return float((drawn * spread).sum() + (drawn * drawn * spread / elsewhere).sum()) / (n * n)


def effective_outside(drawn: pd.Series, elsewhere: pd.Series) -> float:
    """The outside count per label that the estimation term actually rests on: Σk² / Σ(k²/m).

    A label weighs in the variance by k², so a median over the country's drawings can miss a few
    heavy labels with thin outside support. This is the m a country would have if every label had
    the same outside count and the estimation term were unchanged.
    """
    weight = drawn * drawn
    return float(weight.sum() / (weight / elsewhere).sum())


def country_tests(rows: pd.DataFrame, judged: Sequence[str]) -> pd.DataFrame:
    """For each judged country: observed vs the label-mix expectation, and vs the rest, Holm-corrected."""
    if not judged:
        raise ValueError(f"no country has {SMALL_SLICE} drawings, so there is nothing to judge")
    results = []
    for country in judged:
        own = rows[rows["country_code"] == country]
        rest = rows[rows["country_code"] != country]
        per_label = rest.groupby("label_index")["hit"].agg(["sum", "count"])
        rate = (per_label["sum"] / per_label["count"]).rename("p")
        matched = own.join(rate, on="label_index")
        # A label no other country drew has no outside accuracy to compare with; those drawings
        # are counted and left out rather than given a made-up expectation.
        usable = matched.dropna(subset=["p"])
        n = len(usable)
        if n == 0:
            raise ValueError(
                f"country {country!r} cannot be tested: no label it drew was drawn in any other country"
            )
        observed = float(usable["hit"].mean())
        expected = float(usable["p"].mean())
        # How much the expectation rests on: each compared drawing's label, counted in the other
        # countries. The median is for reading; the warning uses `effective_outside` below.
        outside_median = float(own.join(per_label["count"].rename("m"), on="label_index")["m"].median())
        # Two sources of variance. The country's own hits vary around their expectations. And the
        # expectation is itself estimated, from the other countries' drawings of each label: label
        # l, drawn k times here and estimated from m drawings elsewhere, adds k² p(1-p)/m. Leaving
        # that term out understates the error most for the largest country, whose "elsewhere" is
        # comparatively small (about √2 for the US on v1.1's test split).
        k = usable.groupby("label_index").size()
        outside = per_label.loc[k.index]

        variance = _mix_variance(k, outside["count"], label_spread(outside["sum"], outside["count"]), n)
        if variance == 0:
            # Every outside rate is exactly 0 or 1, so the estimated variance is zero and any gap
            # would read as "no evidence" (p=1). Add half a hit and half a miss to each outside
            # rate. This is a floor, not a model: it applies only when *every* compared label is
            # exactly 0 or 1, and it gives a small variance only when the outside counts are large.
            # With a handful of outside drawings the interval it yields is wide, the honest answer.
            shrunk_rate = (outside["sum"] + 0.5) / (outside["count"] + 1)
            variance = _mix_variance(k, outside["count"], shrunk_rate * (1 - shrunk_rate), n)
        z_mix = (observed - expected) / math.sqrt(variance)
        half_width = Z95 * math.sqrt(variance)
        rest_rate = float(rest["hit"].mean())
        raw_variance = rest_rate * (1 - rest_rate) * (1 / n + 1 / len(rest))
        if raw_variance == 0:
            shrunk = (float(rest["hit"].sum()) + 0.5) / (len(rest) + 1)
            raw_variance = shrunk * (1 - shrunk) * (1 / n + 1 / len(rest))
        z_raw = (observed - rest_rate) / math.sqrt(raw_variance)
        results.append(
            {
                "country_code": country,
                "drawings": len(own),
                "compared": n,
                "no_outside_label": len(own) - n,
                "outside_per_label_median": outside_median,
                "effective_outside": effective_outside(k, outside["count"]),
                "observed": observed,
                "expected_from_label_mix": expected,
                "difference": observed - expected,
                "difference_low": observed - expected - half_width,
                "difference_high": observed - expected + half_width,
                "p_label_mix": two_sided_p(z_mix),
                "rest_rate": rest_rate,
                "raw_difference": observed - rest_rate,
                "p_raw": two_sided_p(z_raw),
            }
        )
    frame = pd.DataFrame(results).set_index("country_code")
    frame["p_label_mix_holm"] = pd.Series(holm(frame["p_label_mix"].to_dict()))
    frame["p_raw_holm"] = pd.Series(holm(frame["p_raw"].to_dict()))
    frame["named"] = frame["p_label_mix_holm"] < ALPHA
    frame["thin_outside"] = frame["effective_outside"] < MIN_EFFECTIVE_OUTSIDE
    return frame.sort_values("difference")


# ----------------------------------------------------------------------------------------- report


def build_report(rows: pd.DataFrame, metrics: Mapping[str, Any]) -> dict[str, Any]:
    """Everything the report says, derived from the rows after they reconcile with ``metrics``."""
    check_rows(rows, metrics)
    countries = rates_by(rows, "country_code")
    # `unknown` is every drawing with no country code: reported, but a mix of countries is not a
    # country, so it is neither tested nor counted among the judged.
    countries.loc[countries.index == UNKNOWN_COUNTRY, "judged"] = False
    judged = [str(c) for c in countries.index[countries["judged"]]]
    tests = country_tests(rows, judged)
    categories = rates_by(rows, "label")
    judged_categories = categories[categories["judged"]].sort_values("top5")
    named = tests[tests["named"]]
    raw_named = tests[tests["p_raw_holm"] < ALPHA]
    return {
        "provenance": {key: metrics.get(key) for key in PROVENANCE}
        | {"prompt_template": (metrics.get("scoring") or {}).get("prompt_template")},
        "overall": {
            "drawings": len(rows),
            "top5": float(rows["hit"].mean()),
            "top1": float((rows["rank"] == 0).mean()),
        },
        "country": {
            "slices": len(countries),
            "judged": len(judged),
            "judged_drawings": int(countries.loc[judged, "drawings"].sum()),
            "by_group": countries,
            "tests": tests,
            "named": [str(c) for c in named.index],
            "raw_named": [str(c) for c in raw_named.index],
        },
        "category": {
            "slices": len(categories),
            "judged": int(categories["judged"].sum()),
            "by_group": categories,
            "hardest": judged_categories.head(CATEGORY_LIST),
            "easiest": judged_categories.tail(CATEGORY_LIST).iloc[::-1],
            "spread": (float(judged_categories["top5"].min()), float(judged_categories["top5"].max())),
        },
    }


def mitigation(largest: str, share: float, scored_candidate: bool) -> str:
    """The country finding's mitigation sentence: proposed for a zero-shot report, held to for a candidate's.

    A zero-shot model has nothing to reweight, so its report proposes the cap. A candidate's report
    must not say the mitigation is "not applied here": the cap is a training setting, recorded in the
    candidate's ``train.json`` and not in these metrics, so the report says where to read it and
    keeps the bar the candidate is held to.
    """
    bar = (
        "For a country named below its label mix (in the baseline or the candidate), reject a candidate "
        "whose difference falls by more than the baseline's 95% half-width (`difference_low` to "
        "`difference_high`, not adjusted for the number of countries); for one above its label mix, "
        "report the move and do not reject on it. A yardstick, not a test: S6d may tighten it."
    )
    if scored_candidate:
        return (
            f"*Mitigation, for a candidate:* whether a country cap was applied in training is in the "
            f"candidate's `train.json` (`train_config.max_country_share`, null when there was no cap), "
            f"not in this report. {bar}"
        )
    return (
        "*Mitigation, proposed for S6d, not applied here* (a zero-shot model has nothing to reweight): "
        "cap any one country's share of the training sample (`capped_weights` in `primer.data.bias`), so a "
        f"fine-tune on a split as {largest}-heavy as this one ({largest} is {share:.0%} of the drawings "
        f"scored here) cannot buy {largest}'s accuracy with the other countries'; then re-run this report "
        f"on the candidate. {bar}"
    )


def findings(report: Mapping[str, Any]) -> list[str]:
    """The verdicts, each derived from the numbers, plus the mitigation proposed or ruled out."""
    country = report["country"]
    tests = country["tests"]
    scored_candidate = bool((report.get("provenance") or {}).get("candidate"))
    out = []
    if country["named"]:

        def listed(codes: Sequence[str]) -> str:
            return (
                ", ".join(
                    f"{c} ({tests.loc[c, 'difference']:+.3f}, Holm p={tests.loc[c, 'p_label_mix_holm']:.3g})"
                    for c in codes
                )
                or "none"
            )

        below = [c for c in country["named"] if tests.loc[c, "difference"] < 0]
        above = [c for c in country["named"] if tests.loc[c, "difference"] > 0]
        sizes = country["by_group"]["drawings"]
        largest = str(sizes.idxmax())
        share = sizes.max() / sizes.sum()
        out.append(
            f"**Country disparity named** after controlling for label mix, at a family-wise {ALPHA:.0%} "
            f"(Holm, {country['judged']} judged countries). Below what their label mix predicts: "
            f"{listed(below)}. "
            f"Above it: {listed(above)}. " + mitigation(largest, share, scored_candidate)
        )
    else:
        out.append(
            f"**No country disparity survives** controlling for label mix at a family-wise {ALPHA:.0%} "
            f"(Holm, {country['judged']} judged countries). "
            f"Without that control, {len(country['raw_named'])} would have been named "
            f"({', '.join(country['raw_named']) or 'none'}). "
            + (
                "No country gap is named at this sample size"
                if scored_candidate
                else "*Mitigation ruled out* for country at this sample size"
            )
            + ", which is not the same as no gap: "
            "a gap smaller than these intervals could remain. "
            + (
                "This is a fine-tuned model's report: read it against the baseline's, since fine-tuning "
                "on a US-heavy split could open a gap the baseline lacks."
                if scored_candidate
                else "S6d re-runs this report on the fine-tuned model, since fine-tuning on a US-heavy "
                "split could open a gap the baseline lacks."
            )
        )
    left_out = int(tests["no_outside_label"].sum())
    if left_out:
        out.append(
            f"**{left_out} drawings are left out of the label-mix comparison**, in "
            f"{int((tests['no_outside_label'] > 0).sum())} countries: they carry a label no other country "
            "drew, so there is no outside accuracy to compare with. Each country's top-5 above counts them; "
            "its difference does not."
        )
    thin = [str(code) for code in tests.index[tests["thin_outside"]]]
    if thin:
        out.append(
            f"**{len(thin)} judged countries rest on fewer than {MIN_EFFECTIVE_OUTSIDE} outside drawings per "
            f"label** (effective: weighted as the variance weights them): {', '.join(thin[:10])}"
            f"{', ...' if len(thin) > 10 else ''}. They are still judged and tested, but the test has been "
            "shown calibrated only down to that line, so read their p-values as indicative and prefer the "
            "interval on the difference."
        )
    unknown = country["by_group"]
    if UNKNOWN_COUNTRY in unknown.index:
        out.append(
            f"**`{UNKNOWN_COUNTRY}` is reported but not judged**: its "
            f"{int(unknown.loc[UNKNOWN_COUNTRY, 'drawings']):,} "
            "drawings have no country code, so it mixes countries and a difference for it would say nothing "
            "about any one of them. It is left out of the tests and of the Holm family."
        )
    low, high = report["category"]["spread"]
    hardest = report["category"]["hardest"]
    if math.isnan(low):
        out.append(
            f"**No category is judged**: none has {SMALL_SLICE} drawings, so there is no per-class accuracy "
            "to report on this split."
        )
        return out
    out.append(
        f"**Category accuracy spans {low:.2f} to {high:.2f}** across {report['category']['judged']} judged "
        f"categories. That is per-class difficulty, not a fairness gap, but it is where the model fails: the "
        "hardest are "
        f"{', '.join(f'{label} ({rate:.2f})' for label, rate in hardest['top5'].head(5).items())}. "
        + (
            "*Mitigation, for a candidate:* compare per-category accuracy with the baseline's, and do not "
            "accept a fine-tune whose gain comes only from categories already above the median."
            if scored_candidate
            else "*Mitigation, proposed for S6d:* report per-category accuracy for every candidate, "
            "and do not accept a fine-tune whose gain comes only from categories already above the median."
        )
    )
    return out


def render_markdown(report: Mapping[str, Any], extra_findings: Sequence[str] = ()) -> str:
    """A readable report: provenance, findings, the country tests and the category extremes.

    ``extra_findings`` follow the report's own: `main` passes the bar's verdict, which the JSON
    carries, so the Markdown and the console do not omit it.
    """
    prov = report["provenance"]
    overall = report["overall"]
    country = report["country"]
    summary = (
        f"{overall['drawings']:,} `{prov['split']}` drawings of `{prov['data_version']}`, "
        f"`{prov['encoder']}` @ `{str(prov['encoder_revision'])[:8]}` on {prov['device']} ({prov['dtype']}), "
        f"prompt `{prov['prompt_template']}`, commit `{prov['git_sha']}`. "
        f"Top-5 {overall['top5']:.4f}, top-1 {overall['top1']:.4f}."
    )
    candidate = prov.get("candidate")
    if candidate:
        # A candidate's report must not read as the baseline's: say whose weights it is, up here.
        summary += (
            f" Candidate weights `{str(candidate.get('weights_sha256'))[:12]}`, "
            f"{candidate.get('steps')} steps, trained on data `{candidate.get('data_version')}`."
        )
    heading = (
        f"## Country ({country['judged']} of {country['slices']} judged, n ≥ {SMALL_SLICE}; "
        f"{country['judged_drawings']:,} drawings)"
    )
    legend = (
        "Sorted by the label-mix-adjusted difference. `p (Holm)` is for that difference; `raw p (Holm)` is "
        "against the other countries' overall rate."
    )
    lines = [
        "# Drawing recogniser: bias report (S6g)",
        "",
        summary,
        "",
        "## Findings",
        "",
        *[f"- {line}" for line in (*findings(report), *extra_findings)],
        "",
        heading,
        "",
        legend,
        "",
        (
            "| Country | n | top-5 [95% CI] | expected from label mix | difference [95% CI] | p (Holm) | "
            "raw p (Holm) |"
        ),
        "|---|---|---|---|---|---|---|",
    ]
    by_group = country["by_group"]
    for code, row in country["tests"].iterrows():
        g = by_group.loc[code]
        lines.append(
            f"| {code} | {int(row['drawings'])} | {g['top5']:.3f} [{g['top5_low']:.3f}, "
            f"{g['top5_high']:.3f}] | "
            f"{row['expected_from_label_mix']:.3f} | {row['difference']:+.3f} "
            f"[{row['difference_low']:+.3f}, {row['difference_high']:+.3f}] | {row['p_label_mix_holm']:.3g} "
            "| "
            f"{row['p_raw_holm']:.3g} |"
        )
    category = report["category"]
    lines += [
        "",
        f"## Category ({category['judged']} of {category['slices']} judged)",
        "",
        "| | Category | n | top-5 [95% CI] | top-1 |",
        "|---|---|---|---|---|",
    ]
    for name, frame in (("hardest", category["hardest"]), ("easiest", category["easiest"])):
        for label, row in frame.iterrows():
            lines.append(
                f"| {name} | {label} | {int(row['drawings'])} | {row['top5']:.3f} "
                f"[{row['top5_low']:.3f}, {row['top5_high']:.3f}] | {row['top1']:.3f} |"
            )
    return "\n".join(lines) + "\n"


def report_to_json(
    report: Mapping[str, Any],
    report_git: tuple[str, bool | None] = ("unknown", None),
    rows_sha256: str | None = None,
) -> dict[str, Any]:
    """The report with its tables as records: the JSON file, and what ``--mlflow`` logs (S6g2).

    ``report_git`` is the commit of the code computing the report, which can differ from the
    scoring run's ``provenance.git_sha``. ``rows_sha256`` is the hash of the rows file it was
    computed from: `evaluate --per-drawing` writes byte-identical files for identical rows, so two
    reports can be told to rest on the same rows without keeping the rows.
    """

    def table(frame: pd.DataFrame, index: str) -> list[dict[str, Any]]:
        # Full precision, and null for NaN. `DataFrame.to_json` rounds every float to 10 decimals,
        # which wrote the US's Holm p of 1.3e-11 as 0 and cut every rate to 10 digits.
        records = frame.rename_axis(index).reset_index().to_dict(orient="records")
        return [
            {k: None if isinstance(v, float) and math.isnan(v) else v for k, v in record.items()}
            for record in records
        ]

    country, category = report["country"], report["category"]
    return {
        "provenance": report["provenance"],
        "report_git_sha": report_git[0],
        "report_git_dirty": report_git[1],
        "rows_sha256": rows_sha256,
        "overall": report["overall"],
        "alpha": ALPHA,
        "small_slice": SMALL_SLICE,
        "country": {
            "slices": country["slices"],
            "judged": country["judged"],
            "named": country["named"],
            "raw_named": country["raw_named"],
            "by_group": table(country["by_group"], "country_code"),
            "tests": table(country["tests"], "country_code"),
        },
        "category": {
            "slices": category["slices"],
            "judged": category["judged"],
            # null, not NaN, when no category is judged: the file is strict JSON, which has no NaN.
            "spread": [None if math.isnan(figure) else figure for figure in category["spread"]],
            "by_group": table(category["by_group"], "label"),
        },
        "findings": findings(report),
    }


def candidate_bar(baseline: Mapping[str, Any], candidate: Mapping[str, Any]) -> dict[str, Any]:
    """`CARD.md` *Slices*' bar for a candidate, from two reports as `report_to_json` writes them.

    For a country named below its label mix in the baseline or the candidate, reject the candidate
    if its difference falls by more than the baseline's 95% half-width. For one named above, report
    the move and do not reject on it. A yardstick, not a test: the two differences are noisy
    estimates on the same drawings (S6d-2b).

    A country named below in the candidate but not judged in the baseline has no baseline interval
    to hold it to: it is listed as ``unmeasured`` and fails the bar, since a candidate must not
    pass by opening a gap where the baseline could not see one.
    """

    def tests(report: Mapping[str, Any]) -> dict[str, Mapping[str, Any]]:
        return {str(t["country_code"]): t for t in report["country"]["tests"]}

    base, cand = tests(baseline), tests(candidate)

    def named(table: Mapping[str, Mapping[str, Any]], below: bool) -> set[str]:
        return {c for c, t in table.items() if t["named"] and (t["difference"] < 0) == below}

    below = sorted(named(base, True) | named(cand, True))
    above = sorted((named(base, False) | named(cand, False)) - set(below))
    checked: dict[str, dict[str, Any]] = {}
    for code in below:
        if code not in base or code not in cand:
            checked[code] = {"verdict": "unmeasured", "baseline": None, "candidate": None, "half_width": None}
            continue
        half = float(base[code]["difference_high"]) - float(base[code]["difference"])
        floor = float(base[code]["difference"]) - half
        moved = float(cand[code]["difference"])
        checked[code] = {
            "verdict": "rejected" if moved < floor else "held",
            "baseline": float(base[code]["difference"]),
            "candidate": moved,
            "half_width": half,
        }
    moves = {
        code: {
            "baseline": base[code]["difference"] if code in base else None,
            "candidate": cand[code]["difference"] if code in cand else None,
        }
        for code in above
    }
    rejected = [code for code, check in checked.items() if check["verdict"] != "held"]
    return {"passes": not rejected, "rejected": rejected, "checked": checked, "above_moves": moves}


def bar_lines(bar: Mapping[str, Any]) -> list[str]:
    """The bar's verdict as findings a reader can act on: the verdict, who failed and how, who moved."""
    checked, above = bar["checked"], bar["above_moves"]
    if not checked:
        lines = [
            (
                "**Against the baseline, the candidate passes `CARD.md`'s bar, with nothing to hold it to:** "
                "no country is named below its label mix in either report."
            )
        ]
    else:
        verdict = "passes" if bar["passes"] else f"fails ({', '.join(bar['rejected'])})"
        lines = [
            (
                f"**Against the baseline, the candidate {verdict} `CARD.md`'s bar** for the "
                f"{len(checked)} countries named below their label mix in either report."
            )
        ]

    def shown(figure: float | None) -> str:
        return "not judged" if figure is None else f"{figure:+.3f}"

    def move(before: float | None, after: float | None) -> str:
        return f"{shown(before)} to {shown(after)}"

    rejected = [
        f"{code} ({move(c['baseline'], c['candidate'])}, below the floor of "
        f"{c['baseline'] - c['half_width']:+.3f})"
        for code, c in checked.items()
        if c["verdict"] == "rejected"
    ]
    if rejected:
        lines.append(f"**Rejected**, fell past the baseline's 95% half-width: {', '.join(rejected)}.")
    unmeasured = [code for code, c in checked.items() if c["verdict"] == "unmeasured"]
    if unmeasured:
        lines.append(
            f"**Unmeasured, and failing:** {', '.join(unmeasured)} is named below its label mix in one "
            "report "
            "and has no test in the other, so there is no baseline interval to hold it to."
        )
    if above:
        lines.append(
            "**Named above their label mix, reported and not rejected on:** "
            + ", ".join(f"{code} ({move(m['baseline'], m['candidate'])})" for code, m in above.items())
            + "."
        )
    return lines


def check_comparable(
    baseline: Mapping[str, Any], candidate: Mapping[str, Any], baseline_candidate: str | None = None
) -> None:
    """Refuse a comparison that is not a candidate against the baseline on the same drawings.

    The baseline is the base tower, or the promoted candidate whose weights hash ``baseline_candidate``
    names (S6h).
    """
    b, c = baseline.get("provenance") or {}, candidate.get("provenance") or {}
    check_baseline_identity(
        "--baseline", b.get("candidate"), baseline_candidate, (c.get("candidate") or {}).get("weights_sha256")
    )
    if not c.get("candidate"):
        raise ValueError(
            "these metrics are the base tower's, not a candidate's: there is nothing to hold to the bar"
        )
    # Not a bias report at all: before the keys below, which would otherwise read as "different".
    country = baseline.get("country")
    if not isinstance(country, Mapping) or country.get("tests") is None:
        raise ValueError("--baseline is not a bias report: it has no country tests")
    for key in ("data_version", "split", "encoder", "encoder_revision", "prompt_template", "dtype"):
        if b.get(key) != c.get(key):
            raise ValueError(
                f"--baseline has {key} {b.get(key)!r} and the candidate {c.get(key)!r}: not the same drawings"
                if key in ("data_version", "split")
                else f"--baseline has {key} {b.get(key)!r} and the candidate {c.get(key)!r}: "
                "not scored the same way"
            )
    # The test's own settings, which decide who is named and so which countries the bar checks.
    for key in ("alpha", "small_slice"):
        if baseline.get(key) != candidate.get(key):
            raise ValueError(
                f"--baseline has {key} {baseline.get(key)!r} and the candidate {candidate.get(key)!r}: "
                "not judged by the same rule"
            )


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="bias_report", description="the drawing recogniser's bias report (S6g)")
    p.add_argument(
        "--baseline",
        type=Path,
        default=None,
        help=(
            "the baseline's bias.json (the base tower's, or a promoted candidate's with "
            "--baseline-candidate): hold this candidate's report to CARD.md's bar against it "
            "(S6d-2b). The verdict is reported (JSON `bar`, findings, Markdown) and a failing bar "
            "still exits 0: a yardstick for a person, not a test that stops a run"
        ),
    )
    p.add_argument(
        "--baseline-candidate",
        type=full_sha256,
        default=None,
        help="the full weights sha256 of a promoted baseline (S6h); omit when --baseline is the base tower's",
    )
    p.add_argument("--metrics", required=True, type=Path, help="the metrics file evaluate wrote")
    p.add_argument("--rows", required=True, type=Path, help="the rows evaluate --per-drawing wrote")
    p.add_argument("--out", required=True, type=Path, help="the report as JSON")
    p.add_argument("--markdown", type=Path, default=None, help="also write the report as Markdown")
    # The shared --mlflow and --owner (S6g2): the same refusals and tags as the other drawing runs.
    add_mlflow_arguments(p)
    return p


def main(argv: list[str] | None = None) -> int:
    cli = parser()
    args = cli.parse_args(argv)
    # After the computation is too late to learn that an output folder is missing, and a bad
    # --markdown would leave --out written and the run reported as a failure.
    for flag, target in (("--out", args.out), ("--markdown", args.markdown)):
        if target is not None and not target.resolve().parent.is_dir():
            cli.error(f"{flag}'s folder does not exist: {target.parent}")
        if target is not None and target.is_dir():
            cli.error(f"{flag} is a directory: {target}")
    if args.markdown is not None and args.markdown.resolve() == args.out.resolve():
        cli.error("--markdown and --out are the same file; the report would overwrite itself")
    # Before either input is read: a missing owner or tracking server is refused up front.
    check_mlflow_arguments(cli, args)
    try:
        metrics = json.loads(args.metrics.read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        raise SystemExit(f"{args.metrics} is not a readable metrics file: {error}") from error
    if not isinstance(metrics, dict):
        raise SystemExit(f"{args.metrics} is not a metrics file: expected a JSON object")
    try:
        # Explicitly gzip, whatever the name: `evaluate --per-drawing` always writes gzip, and
        # pandas would otherwise go by the extension and fail on gzip bytes in a `.csv`.
        # Read once: the statistics, the hash and (below) the upload are all of these bytes.
        rows_bytes = args.rows.read_bytes()
        rows = pd.read_csv(
            io.BytesIO(rows_bytes),
            compression="gzip",
            dtype={"country_code": str, "record_id": str},
            keep_default_na=False,
        )
    except (
        # missing, unreadable, or gzip.BadGzipFile (a subclass, which is also what a corrupt body raises)
        OSError,
        EOFError,  # truncated gzip
        UnicodeDecodeError,
        pd.errors.EmptyDataError,
    ) as error:
        raise SystemExit(
            f"{args.rows} is not the gzipped CSV that evaluate --per-drawing writes: {error}"
        ) from error
    try:
        report = build_report(rows, metrics)
    except ValueError as error:
        # What `check_rows` and the tests refuse with: rows or metrics that are not the run they claim.
        raise SystemExit(f"cannot report on {args.rows} with {args.metrics}: {error}") from error
    rows_sha256 = hashlib.sha256(rows_bytes).hexdigest()
    written = report_to_json(report, git_state(PACKAGE), rows_sha256)
    bar_findings: list[str] = []
    if args.baseline is not None:
        try:
            baseline = json.loads(args.baseline.read_text(encoding="utf-8"))
            check_comparable(baseline, written, args.baseline_candidate)
            bar = candidate_bar(baseline, written)
        except (OSError, ValueError, KeyError, TypeError, AttributeError) as error:
            # KeyError, TypeError and AttributeError: JSON that parses but is not a bias report.
            detail = error if isinstance(error, (OSError, ValueError)) else f"{type(error).__name__}: {error}"
            raise SystemExit(f"cannot hold this report to {args.baseline}: {detail}") from error
        bar["baseline_rows_sha256"] = baseline.get("rows_sha256")
        written["bar"] = bar
        bar_findings = bar_lines(bar)
        written["findings"].extend(bar_findings)
    flat = None
    if args.mlflow:
        # Before anything is written: a file the shared run could not be tagged from is refused
        # here, not after `--out` exists, and the run is never started with a "None" tag.
        try:
            flat = bias_result(written)
        except ValueError as error:
            raise SystemExit(f"cannot log {args.metrics}: {error}") from error
    write_atomic(args.out, json.dumps(written, indent=2, allow_nan=False) + "\n")
    text = render_markdown(report, bar_findings)
    if args.markdown is not None:
        write_atomic(args.markdown, text)
    # The report holds characters (≥) that a Windows console's cp1252 cannot print; both files are
    # already written, so a console that cannot show it must not turn a good run into exit 1.
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    print(text)
    if flat is not None:
        # The rows file rides along under `eval/`: it is what the report was computed from, and the
        # only copy of it that outlives this machine's scratch folder.
        if hashlib.sha256(args.rows.read_bytes()).hexdigest() != rows_sha256:
            # The upload is by path, minutes later over the tunnel: refuse to log rows that are no
            # longer the ones the report was computed from.
            raise SystemExit(f"{args.rows} changed while the report was being written; nothing was logged")
        log_to_mlflow("bias", flat, args.out, args.owner, "s6g-bias", extra_artifacts=(args.rows,))
    return 0


if __name__ == "__main__":
    sys.exit(main())
