"""Compare a candidate with the baseline and decide whether it becomes the new baseline (S6i).

    python -m primer.drawing.compare --candidate <S6d checkpoint folder> --version v1.1 \\
        --baseline-metrics base_test.json --baseline-bias base_bias.json \\
        --baseline-stability base_stability.json [--baseline-candidate <sha256>] --out-dir <folder> \\
        [--reuse] [--mlflow --owner NAME]

One command for what S6d-2b did by hand, so a CI job (S6j) can wrap it:

1. ``evaluate --candidate`` on all of ``test``, with per-drawing rows: the gated number.
2. ``evaluate stability --candidate`` on S6c2's 1,000 Amateur Drawings: the collapse figures.
3. ``bias_report --baseline``: `CARD.md`'s bar against the baseline's report.
4. `decide`, then ``verdict.json`` and three SVG bar charts (the course guidelines' §4).

**The rule (the KAN-38 owner, 2026-12-03).** The candidate is promoted when its
``drawing_top5_acc`` is **strictly higher** than the baseline's on the same split and its bias report
**passes the bar**. The 0.85 target (``thresholds.json``) is reported beside it, not required. The
collapse figures (confidence, margin, distinct answers, the most common answer's share) are
**reported, never decisive**, for now.

The exit status is the decision, so CI can act on it: 0 promote, 3 not promoted; anything else is
an error. Nothing here moves a registry alias: promotion itself is S6h's.

**The baseline** is the base tower's reports, or, after a promotion, the promoted candidate's own
reports (S6h, the KAN-38 owner's decision of 2026-12-04). Then ``--baseline-candidate`` names its
weights' sha256, and every ``--baseline-*`` file must record exactly those weights.

``--reuse`` keeps an output already in ``--out-dir`` when it records the same candidate weights
(sha256), so a re-run after a crash, or on outputs made by hand, does not score again.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections.abc import Mapping, Sequence
from html import escape
from pathlib import Path
from typing import Any

from primer._git import git_state
from primer.drawing.evaluate import (
    PACKAGE,
    add_mlflow_arguments,
    check_mlflow_arguments,
    log_to_mlflow,
    write_atomic,
)
from primer.drawing.model import check_baseline_identity, full_sha256

THRESHOLDS = PACKAGE.parents[2] / ".claude" / "skills" / "golden-gate" / "thresholds.json"
GATED = "drawing_top5_acc"
#: The exit status when the candidate is not promoted. 1 and 2 are taken by errors and argparse.
NOT_PROMOTED = 3
#: The stability figures the collapse check reports, per variant.
COLLAPSE_FIGURES = ("top1_confidence_median", "margin_median", "distinct_top1", "top1_label_share")


def target(path: Path = THRESHOLDS) -> float | None:
    """The gate's target for ``drawing_top5_acc``, read (never written) from ``thresholds.json``."""
    try:
        metrics = json.loads(path.read_text(encoding="utf-8"))["metrics"]
    except (OSError, ValueError, KeyError):
        return None
    return next(
        (float(m["value"]) for m in metrics if m.get("key") == GATED and m.get("value") is not None), None
    )


def check_scores(
    baseline: Mapping[str, Any], candidate: Mapping[str, Any], baseline_candidate: str | None = None
) -> None:
    """Refuse two accuracy files that are not a candidate against the baseline on the same drawings.

    The baseline is the base tower, or the promoted candidate whose weights hash ``baseline_candidate``
    names (S6h).
    """
    check_baseline_identity(
        "--baseline-metrics",
        baseline.get("candidate"),
        baseline_candidate,
        (candidate.get("candidate") or {}).get("weights_sha256"),
    )
    if not candidate.get("candidate"):
        raise ValueError(
            "the candidate's accuracy file records no candidate: it was not scored with --candidate"
        )
    # `dtype` and `device`: top-5 compares only at the same ones (`evaluate.py`), and with a strict
    # `>` and no margin a bf16 GPU score against an fp32 CPU one could decide the verdict.
    for key in ("data_version", "split", "encoder", "encoder_revision", "prompts_sha256", "dtype", "device"):
        if baseline.get(key) != candidate.get(key):
            raise ValueError(
                f"the baseline has {key} {baseline.get(key)!r} and the candidate {candidate.get(key)!r}"
            )
    if (
        baseline.get("split") != "test"
        or baseline.get("limit") is not None
        or candidate.get("limit") is not None
    ):
        raise ValueError(
            "both files must score all of `test`: the decision is on the gated number, not a probe"
        )


def collapse(baseline: Mapping[str, Any], candidate: Mapping[str, Any]) -> dict[str, dict[str, Any]]:
    """Per variant: each collapse figure for the base and the candidate. Reported, never decisive."""
    out: dict[str, dict[str, Any]] = {}
    for variant, base in baseline["variants"].items():
        cand = candidate["variants"].get(variant)
        if cand is None:
            continue
        out[variant] = {
            name: {"baseline": base.get(name), "candidate": cand.get(name)}
            for name in (*COLLAPSE_FIGURES, "top1_label")
        }
    return out


def decide(
    baseline_metrics: Mapping[str, Any],
    candidate_metrics: Mapping[str, Any],
    candidate_bias: Mapping[str, Any],
    baseline_stability: Mapping[str, Any] | None = None,
    candidate_stability: Mapping[str, Any] | None = None,
    gate_target: float | None = None,
    baseline_bias: Mapping[str, Any] | None = None,
    baseline_candidate: str | None = None,
) -> dict[str, Any]:
    """The verdict: promote when the top-5 is strictly higher **and** the bias bar passes.

    ``baseline_bias`` is the baseline's bias report the bar must have been held to; when given, a bar
    computed against a different baseline is refused. `main` always gives it.
    """
    check_scores(baseline_metrics, candidate_metrics, baseline_candidate)
    # Every baseline file must be the same baseline: a promoted candidate's metrics beside the base
    # tower's bias or stability report is a mixed baseline, and --reuse would not notice.
    challenger = (candidate_metrics.get("candidate") or {}).get("weights_sha256")
    if baseline_bias is not None:
        check_baseline_identity(
            "--baseline-bias",
            (baseline_bias.get("provenance") or {}).get("candidate"),
            baseline_candidate,
            challenger,
        )
    if baseline_stability is not None:
        check_baseline_identity(
            "--baseline-stability", baseline_stability.get("candidate"), baseline_candidate, challenger
        )
    bar = candidate_bias.get("bar")
    if bar is None:
        raise ValueError(
            "the candidate's bias report was not held to the bar: run bias_report with --baseline"
        )
    if baseline_bias is not None and not baseline_bias.get("rows_sha256"):
        # Two missing hashes would match each other, and prove nothing.
        raise ValueError("--baseline-bias records no rows_sha256, so the bar cannot be tied to it")
    if baseline_bias is not None and bar.get("baseline_rows_sha256") != baseline_bias.get("rows_sha256"):
        raise ValueError(
            "the bias bar was held to a different baseline than --baseline-bias: "
            f"{bar.get('baseline_rows_sha256')!r} against {baseline_bias.get('rows_sha256')!r}"
        )
    base_top5 = float(baseline_metrics["overall"][GATED])
    cand_top5 = float(candidate_metrics["overall"][GATED])
    beats = cand_top5 > base_top5
    passes = bool(bar["passes"])
    verdict: dict[str, Any] = {
        "stage": "drawing",
        "promote": beats and passes,
        "beats": beats,
        "bias_passes": passes,
        "baseline_top5": base_top5,
        "candidate_top5": cand_top5,
        "top5_gain": cand_top5 - base_top5,
        "target": gate_target,
        "meets_target": None if gate_target is None else cand_top5 >= gate_target,
        "bias_rejected": list(bar["rejected"]),
        "bias_checked": sorted(bar["checked"]),
        "bias_bar": bar,
        "candidate": candidate_metrics["candidate"],
        # What `tracking.run_tags` reads: the scoring run's settings.
        "data_version": candidate_metrics["data_version"],
        "split": candidate_metrics["split"],
        "encoder": candidate_metrics["encoder"],
        "encoder_revision": candidate_metrics["encoder_revision"],
        "gate_eligible": False,
    }
    if baseline_stability is not None and candidate_stability is not None:
        verdict["collapse"] = collapse(baseline_stability, candidate_stability)
    reasons = []
    if not beats:
        reasons.append(f"top-5 {cand_top5:.4f} is not above the baseline's {base_top5:.4f}")
    if not passes:
        reasons.append(f"the bias bar fails ({', '.join(bar['rejected'])})")
    verdict["reason"] = "; ".join(reasons) or "strictly higher top-5 and a passing bias bar"
    return verdict


# ------------------------------------------------------------------------------------------ plots


def bar_chart(
    title: str,
    categories: Sequence[str],
    series: Mapping[str, Sequence[float]],
    reference: tuple[str, float] | None = None,
    width: int = 640,
    height: int = 320,
    note: str = "",
) -> str:
    """A grouped bar chart as standalone SVG: no plotting library, so CI renders it too.

    Values may be negative (a country below its label mix); the zero line is drawn. ``reference``
    is a labelled horizontal line, the gate's target.
    """
    names = list(series)
    values = [v for name in names for v in series[name]]
    extra = [reference[1]] if reference else []
    top, bottom = max([0.0, *values, *extra]), min([0.0, *values, *extra])
    # Headroom above the highest bar and below the lowest, so their value labels stay inside the
    # plot rather than on the title or the axis labels.
    margin = 0.08 * ((top - bottom) or 1.0)
    top, bottom = top + (margin if top > 0 else 0.0), bottom - (margin if bottom < 0 else 0.0)
    span = (top - bottom) or 1.0
    left, right, head, foot = 48, 16, 36, 56
    plot_w, plot_h = width - left - right, height - head - foot

    def y(value: float) -> float:
        return head + (top - value) / span * plot_h

    colours = ("#5b6b7a", "#d9822b", "#2b8a3e", "#7048e8")
    group = plot_w / max(len(categories), 1)
    bar = group * 0.8 / max(len(names), 1)
    parts = [
        (
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} '
            f'{height}" '
            'font-family="sans-serif" font-size="11">'
        ),
        f'<rect width="{width}" height="{height}" fill="#ffffff"/>',
        f'<text x="{left}" y="20" font-size="14" font-weight="bold">{escape(title)}</text>',
        # A second, smaller line, so a long note cannot run off the right edge of a bold title.
        *([f'<text x="{left}" y="33" font-size="10" fill="#c92a2a">{escape(note)}</text>'] if note else []),
        f'<line x1="{left}" x2="{width - right}" y1="{y(0):.1f}" y2="{y(0):.1f}" stroke="#999"/>',
    ]
    for i, category in enumerate(categories):
        x0 = left + i * group + group * 0.1
        for j, name in enumerate(names):
            value = float(series[name][i])
            top_y, base_y = min(y(value), y(0)), max(y(value), y(0))
            parts.append(
                f'<rect x="{x0 + j * bar:.1f}" y="{top_y:.1f}" width="{bar * 0.95:.1f}" '
                f'height="{base_y - top_y:.1f}" fill="{colours[j % len(colours)]}">'
                f"<title>{escape(name)} {escape(category)}: {value:.4f}</title></rect>"
            )
            # The value on the bar, so the chart can be read without hovering: above a positive
            # bar, below a negative one.
            label_y = top_y - 3 if value >= 0 else base_y + 11
            parts.append(
                f'<text x="{x0 + j * bar + bar * 0.475:.1f}" y="{label_y:.1f}" text-anchor="middle" '
                f'font-size="10">{value:.3f}</text>'
            )
        parts.append(
            f'<text x="{x0 + group * 0.4:.1f}" y="{height - foot + 16}" '
            f'text-anchor="middle">{escape(category)}</text>'
        )
    if reference:
        label, value = reference
        parts.append(
            f'<line x1="{left}" x2="{width - right}" y1="{y(value):.1f}" y2="{y(value):.1f}" '
            'stroke="#c92a2a" stroke-dasharray="4 3"/>'
            f'<text x="{width - right}" y="{y(value) - 4:.1f}" text-anchor="end" fill="#c92a2a">'
            f"{escape(label)} {value:g}</text>"
        )
    for j, name in enumerate(names):
        parts.append(
            f'<rect x="{left + j * 140}" y="{height - 22}" width="10" height="10" '
            f'fill="{colours[j % len(colours)]}"/>'
            f'<text x="{left + j * 140 + 14}" y="{height - 13}">{escape(name)}</text>'
        )
    parts.append("</svg>")
    return "\n".join(parts) + "\n"


def charts(verdict: Mapping[str, Any]) -> dict[str, str]:
    """The comparison charts: top-5 against the target, the bar's countries, and concentration."""
    out = {
        "top5.svg": bar_chart(
            "drawing_top5_acc on test",
            ["top-5"],
            {"baseline": [verdict["baseline_top5"]], "candidate": [verdict["candidate_top5"]]},
            reference=("target", verdict["target"]) if verdict.get("target") is not None else None,
        )
    }
    checked = verdict["bias_bar"]["checked"]
    measured = [code for code in sorted(checked) if checked[code].get("baseline") is not None]
    # A country with no baseline figure is "unmeasured" and fails the bar: it has no bar to draw, so
    # the title names it rather than the chart silently omitting the very countries that failed.
    unmeasured = sorted(set(checked) - set(measured))
    if measured:
        out["countries.svg"] = bar_chart(
            "difference from label mix, countries the bar checks",
            measured,
            {
                "baseline": [checked[c]["baseline"] for c in measured],
                "candidate": [checked[c]["candidate"] for c in measured],
            },
            note=f"unmeasured, not drawn: {', '.join(unmeasured)}" if unmeasured else "",
        )
    # Reported figures can be missing (a variant without `top1_label_share`): skip those variants
    # rather than raise, since the verdict is already decided and written.
    variants = [
        v
        for v, figures in (verdict.get("collapse") or {}).items()
        if figures["top1_label_share"]["baseline"] is not None
        and figures["top1_label_share"]["candidate"] is not None
    ]
    if variants:
        out["concentration.svg"] = bar_chart(
            "most common answer's share, children's drawings (reported)",
            variants,
            {
                "baseline": [verdict["collapse"][v]["top1_label_share"]["baseline"] for v in variants],
                "candidate": [verdict["collapse"][v]["top1_label_share"]["candidate"] for v in variants],
            },
        )
    return out


# -------------------------------------------------------------------------------------------- CLI


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="compare", description="compare a candidate with the baseline (S6i)")
    p.add_argument("--candidate", required=True, type=Path, help="an S6d checkpoint folder")
    p.add_argument("--version", required=True, help="the frozen data version, e.g. v1.1")
    p.add_argument(
        "--baseline-metrics", required=True, type=Path, help="the baseline's accuracy file on all of test"
    )
    p.add_argument("--baseline-bias", required=True, type=Path, help="the baseline's bias.json")
    p.add_argument("--baseline-stability", type=Path, default=None, help="the baseline's stability file")
    p.add_argument(
        "--baseline-candidate",
        type=full_sha256,
        default=None,
        help=(
            "the full weights sha256 of a promoted baseline (S6h), whose own reports are the --baseline-* "
            "files; omit when the baseline is the base tower"
        ),
    )
    p.add_argument("--out-dir", required=True, type=Path, help="where every output and the verdict go")
    p.add_argument("--model", type=Path, default=PACKAGE / "configs" / "drawing_baseline.yaml")
    p.add_argument("--device", choices=("cpu", "cuda"), default=None)
    p.add_argument("--reuse", action="store_true", help="keep an output that records the same candidate")
    add_mlflow_arguments(p)
    return p


def _load(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise TypeError(f"{path} is not a JSON object")
    return value


def _records(path: Path, sha: str, key: str = "candidate", **expect: Any) -> bool:
    """Whether ``path`` exists, records the candidate whose weights hash to ``sha``, and has every
    ``expect`` value (the data version and split it was scored on), so ``--reuse`` never keeps a
    file made for another version, split or baseline."""
    if not path.is_file():
        return False
    data = _load(path)
    holder = data.get("provenance", data) if key == "provenance" else data
    return (holder.get("candidate") or {}).get("weights_sha256") == sha and all(
        holder.get(name) == value for name, value in expect.items()
    )


def _bar_is_for(path: Path, baseline_bias: Mapping[str, Any]) -> bool:
    """Whether the bias file's bar was held to this baseline's bias report (its rows hash)."""
    bar = _load(path).get("bar") or {}
    return bar.get("baseline_rows_sha256") == baseline_bias.get("rows_sha256")


def main(argv: list[str] | None = None) -> int:
    from primer.drawing import bias_report, evaluate
    from primer.drawing.model import DrawingConfig, read_candidate

    cli = parser()
    args = cli.parse_args(argv)
    check_mlflow_arguments(cli, args)
    try:
        identity = read_candidate(args.candidate, DrawingConfig.from_yaml(args.model))
        baseline_metrics, baseline_bias = _load(args.baseline_metrics), _load(args.baseline_bias)
        baseline_stability = _load(args.baseline_stability) if args.baseline_stability else None
    except (OSError, ValueError, TypeError) as error:
        cli.error(str(error))
    args.out_dir.mkdir(parents=True, exist_ok=True)
    # An earlier run's verdict must not sit beside an error exit: CI keys on the exit status, but a
    # person reading the folder keys on the file.
    (args.out_dir / "verdict.json").unlink(missing_ok=True)
    sha = identity["weights_sha256"]
    log = ["--mlflow", "--owner", args.owner] if args.mlflow else []
    device = ["--device", args.device] if args.device else []
    test, rows = args.out_dir / "candidate_test.json", args.out_dir / "candidate_rows.csv.gz"
    stability, bias = args.out_dir / "candidate_stability.json", args.out_dir / "candidate_bias.json"

    scored = {"data_version": args.version}
    # Whether the rows file below is new: a bias report made from the old rows must not outlive it.
    rescored = not (args.reuse and _records(test, sha, **scored, split="test") and rows.is_file())
    if rescored:
        code = evaluate.main(
            [
                "--model",
                str(args.model),
                "--version",
                args.version,
                "--split",
                "test",
                "--candidate",
                str(args.candidate),
                "--out",
                str(test),
                "--per-drawing",
                str(rows),
                *device,
                *log,
            ]
        )
        if code:
            raise SystemExit(f"scoring the candidate on test failed ({code})")
    if baseline_stability is not None and not (args.reuse and _records(stability, sha, **scored)):
        code = evaluate.main(
            [
                "stability",
                "--version",
                args.version,
                "--candidate",
                str(args.candidate),
                "--out",
                str(stability),
                *device,
                *log,
            ]
        )
        if code:
            raise SystemExit(f"the candidate's stability run failed ({code})")
    if rescored or not (
        args.reuse and _records(bias, sha, key="provenance") and _bar_is_for(bias, baseline_bias)
    ):
        code = bias_report.main(
            [
                "--metrics",
                str(test),
                "--rows",
                str(rows),
                "--baseline",
                str(args.baseline_bias),
                *(["--baseline-candidate", args.baseline_candidate] if args.baseline_candidate else []),
                "--out",
                str(bias),
                *log,
            ]
        )
        if code:
            raise SystemExit(f"the candidate's bias report failed ({code})")

    try:
        verdict = decide(
            baseline_metrics,
            _load(test),
            _load(bias),
            baseline_stability,
            _load(stability) if baseline_stability is not None else None,
            target(),
            baseline_bias,
            args.baseline_candidate,
        )
    except (KeyError, ValueError, TypeError) as error:
        raise SystemExit(f"cannot compare: {error}") from error
    git = git_state(PACKAGE)
    verdict |= {
        "git_sha": git[0],
        "git_dirty": git[1],
        "baseline_files": {
            name: hashlib.sha256(path.read_bytes()).hexdigest()
            for name, path in (
                ("metrics", args.baseline_metrics),
                ("bias", args.baseline_bias),
                ("stability", args.baseline_stability),
            )
            if path is not None
        },
        "baseline_bias_rows_sha256": baseline_bias.get("rows_sha256"),
        "baseline_candidate": args.baseline_candidate,
    }
    # The verdict first: minutes of scoring must not end with charts that fail and no verdict.
    out = args.out_dir / "verdict.json"
    write_atomic(out, json.dumps(verdict, indent=2, allow_nan=False) + "\n")
    plots = []
    for name, svg in charts(verdict).items():
        write_atomic(args.out_dir / name, svg)
        plots.append(args.out_dir / name)
    print(
        f"{'PROMOTE' if verdict['promote'] else 'NOT PROMOTED'}: top-5 {verdict['candidate_top5']:.4f} "
        "against "
        f"{verdict['baseline_top5']:.4f}; bias bar {'passes' if verdict['bias_passes'] else 'fails'}. "
        f"{verdict['reason']}."
    )
    if args.mlflow:
        log_to_mlflow("compare", verdict, out, args.owner, "s6i-compare", extra_artifacts=plots)
    return 0 if verdict["promote"] else NOT_PROMOTED


if __name__ == "__main__":
    sys.exit(main())
