"""S6i: comparing a candidate with the baseline, and the decision that promotes it.

Hermetic: the three steps (`evaluate`, its stability path, `bias_report`) are replaced by fakes
that write the files they would, so the rule, the refusals, the charts and the CLI's exit status
are checked without torch, weights, the bucket or MLflow.
"""

from __future__ import annotations

import json
import sys
import xml.etree.ElementTree as ET
from pathlib import Path
from types import SimpleNamespace

import pytest

from primer.drawing import compare, tracking
from primer.drawing.compare import bar_chart, charts, decide

IDENTITY = {
    "weights_sha256": "abc",
    "steps": 2000,
    "data_version": "v1.1",
    "git_sha": "b96c069",
    "git_dirty": False,
}
SCORED = {
    "data_version": "v1.1",
    "split": "test",
    "limit": None,
    "encoder": "e",
    "encoder_revision": "r",
    "prompts_sha256": "p",
}


def metrics(top5, candidate=None, **overrides):
    out = SCORED | {"overall": {"drawing_top5_acc": top5}} | overrides
    if candidate is not None:
        out["candidate"] = candidate
    return out


def bias(passes=True, rejected=()):
    checked = {"US": {"verdict": "held", "baseline": -0.025, "candidate": -0.005, "half_width": 0.007}}
    return {
        "provenance": {"candidate": IDENTITY},
        "bar": {"passes": passes, "rejected": list(rejected), "checked": checked},
    }


def stability(share, confidence=0.5):
    figures = {
        "top1_confidence_median": confidence,
        "margin_median": 0.1,
        "distinct_top1": 100.0,
        "top1_label_share": share,
        "top1_label": "yoga",
    }
    return {"variants": {"as_published": figures, "binarised": figures}}


BASE = metrics(0.5436)


# ------------------------------------------------------------------------------------- the rule


def test_a_strictly_higher_top5_with_a_passing_bar_is_promoted():
    verdict = decide(BASE, metrics(0.9249, IDENTITY), bias())

    assert verdict["promote"] and verdict["beats"] and verdict["bias_passes"]
    assert verdict["top5_gain"] == pytest.approx(0.9249 - 0.5436)


def test_an_equal_top5_is_not_a_win():
    verdict = decide(BASE, metrics(0.5436, IDENTITY), bias())

    assert not verdict["promote"] and not verdict["beats"]
    assert "not above" in verdict["reason"]


def test_a_higher_top5_that_fails_the_bias_bar_is_not_promoted():
    verdict = decide(BASE, metrics(0.95, IDENTITY), bias(passes=False, rejected=["SA"]))

    assert verdict["beats"] and not verdict["promote"]
    assert verdict["bias_rejected"] == ["SA"] and "SA" in verdict["reason"]


def test_the_target_is_reported_never_required():
    below = decide(BASE, metrics(0.60, IDENTITY), bias(), gate_target=0.85)

    assert below["promote"] and below["meets_target"] is False
    assert decide(BASE, metrics(0.92, IDENTITY), bias(), gate_target=0.85)["meets_target"] is True


def test_the_collapse_figures_are_reported_and_never_decide():
    # A candidate whose answers all collapse onto one label still promotes on the rule as decided.
    verdict = decide(BASE, metrics(0.92, IDENTITY), bias(), stability(0.18), stability(1.0, confidence=0.99))

    assert verdict["promote"]
    assert verdict["collapse"]["as_published"]["top1_label_share"] == {"baseline": 0.18, "candidate": 1.0}


def test_the_target_is_read_from_the_gate_thresholds():
    assert compare.target() == 0.85
    assert compare.target(Path("nowhere.json")) is None


@pytest.mark.parametrize(
    "baseline, candidate, message",
    [
        (metrics(0.5, IDENTITY), metrics(0.9, IDENTITY), "candidate's file"),
        (BASE, metrics(0.9), "records no candidate"),
        (BASE, metrics(0.9, IDENTITY, encoder_revision="x"), "encoder_revision"),
        (BASE, metrics(0.9, IDENTITY, prompts_sha256="x"), "prompts_sha256"),
        (BASE, metrics(0.9, IDENTITY, data_version="v1.2"), "data_version"),
        (metrics(0.5, split="val"), metrics(0.9, IDENTITY, split="val"), "all of `test`"),
        (BASE, metrics(0.9, IDENTITY, limit=100), "all of `test`"),
    ],
)
def test_a_comparison_on_anything_but_the_same_full_test_split_is_refused(baseline, candidate, message):
    with pytest.raises(ValueError, match=message):
        decide(baseline, candidate, bias())


def test_a_bias_report_not_held_to_the_bar_is_refused():
    with pytest.raises(ValueError, match="--baseline"):
        decide(BASE, metrics(0.9, IDENTITY), {"provenance": {}})


# ------------------------------------------------------------------------------------- charts


def test_a_chart_is_valid_svg_with_a_bar_per_value_and_handles_negatives():
    svg = bar_chart(
        "diff <&>",
        ["US", "GB"],
        {"baseline": [-0.025, -0.032], "candidate": [0.01, -0.008]},
        reference=("target", 0.85),
    )

    root = ET.fromstring(svg)
    bars = [
        r
        for r in root.iter("{http://www.w3.org/2000/svg}rect")
        if r.find("{http://www.w3.org/2000/svg}title") is not None
    ]
    assert len(bars) == 4
    assert all(float(r.get("height")) >= 0 for r in bars), (
        "a negative value is drawn below zero, not upside down"
    )
    assert "diff &lt;&amp;&gt;" in svg and "target 0.85" in svg


def test_the_verdict_charts_cover_top5_the_bar_and_concentration():
    verdict = decide(
        BASE, metrics(0.92, IDENTITY), bias(), stability(0.18), stability(0.31), gate_target=0.85
    )

    assert set(charts(verdict)) == {"top5.svg", "countries.svg", "concentration.svg"}
    assert set(charts(decide(BASE, metrics(0.92, IDENTITY), bias()))) == {"top5.svg", "countries.svg"}


# ------------------------------------------------------------------------------------- logging


def test_the_verdict_logs_as_kind_compare(monkeypatch, tmp_path):
    verdict = decide(
        BASE, metrics(0.92, IDENTITY), bias(), stability(0.18), stability(0.31), gate_target=0.85
    )
    verdict |= {"git_sha": "abc1234", "git_dirty": False, "baseline_files": {"metrics": "m0", "bias": "b0"}}
    calls = {}

    class Run:
        info = SimpleNamespace(run_id="run-1")

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

    fake = SimpleNamespace(
        set_experiment=lambda name: None,
        start_run=lambda run_name, tags: calls.__setitem__("tags", tags) or Run(),
        log_params=lambda params: calls.__setitem__("params", params),
        log_metrics=lambda metrics: calls.__setitem__("metrics", metrics),
        log_metric=lambda *a, **k: None,
        log_artifact=lambda path, artifact_path=None: calls.setdefault("artifacts", []).append(
            Path(path).name
        ),
    )
    monkeypatch.setitem(sys.modules, "mlflow", fake)
    out = tmp_path / "verdict.json"
    out.write_text("{}", encoding="utf-8")

    tracking.log_run(kind="compare", result=verdict, metrics_path=out, owner="m1", run_name="s6i-compare")

    assert calls["tags"]["kind"] == "compare" and calls["tags"]["gate_eligible"] == "false"
    assert calls["params"]["promote"] == "true" and calls["params"]["baseline.metrics_sha256"] == "m0"
    assert calls["params"]["candidate.weights_sha256"] == "abc"
    assert calls["metrics"]["candidate_top5"] == 0.92
    assert calls["metrics"]["collapse/as_published/top1_label_share/candidate"] == 0.31


# ------------------------------------------------------------------------------------------ CLI


@pytest.fixture
def world(tmp_path, monkeypatch):
    """Baseline files on disk, a candidate folder, and fakes for the three steps."""
    from primer.drawing import bias_report, evaluate, model

    base = {name: tmp_path / f"base_{name}.json" for name in ("test", "bias", "stability")}
    base["test"].write_text(json.dumps(BASE), encoding="utf-8")
    base["bias"].write_text(json.dumps({"rows_sha256": "r0"}), encoding="utf-8")
    base["stability"].write_text(json.dumps(stability(0.18)), encoding="utf-8")
    monkeypatch.setattr(model, "read_candidate", lambda folder, config: IDENTITY)
    monkeypatch.setattr(compare, "git_state", lambda package: ("abc1234", False))
    state = {"top5": 0.92, "passes": True, "calls": []}

    def fake_evaluate(argv):
        state["calls"].append("stability" if argv[0] == "stability" else "test")
        out = Path(argv[argv.index("--out") + 1])
        if argv[0] == "stability":
            out.write_text(json.dumps(stability(0.31) | {"candidate": IDENTITY}), encoding="utf-8")
        else:
            out.write_text(json.dumps(metrics(state["top5"], IDENTITY)), encoding="utf-8")
            Path(argv[argv.index("--per-drawing") + 1]).write_bytes(b"rows")
        return 0

    def fake_bias(argv):
        state["calls"].append("bias")
        Path(argv[argv.index("--out") + 1]).write_text(
            json.dumps(bias(state["passes"], [] if state["passes"] else ["SA"])), encoding="utf-8"
        )
        return 0

    monkeypatch.setattr(evaluate, "main", fake_evaluate)
    monkeypatch.setattr(bias_report, "main", fake_bias)
    args = [
        "--candidate",
        str(tmp_path),
        "--version",
        "v1.1",
        "--baseline-metrics",
        str(base["test"]),
        "--baseline-bias",
        str(base["bias"]),
        "--baseline-stability",
        str(base["stability"]),
        "--out-dir",
        str(tmp_path / "out"),
    ]
    return state, args, tmp_path / "out"


def test_the_cli_runs_every_step_writes_the_verdict_and_exits_0_on_promotion(world):
    state, args, out = world

    assert compare.main(args) == 0

    verdict = json.loads((out / "verdict.json").read_text(encoding="utf-8"))
    assert verdict["promote"] and verdict["baseline_bias_rows_sha256"] == "r0"
    assert state["calls"] == ["test", "stability", "bias"]
    assert {p.name for p in out.glob("*.svg")} == {"top5.svg", "countries.svg", "concentration.svg"}


@pytest.mark.parametrize("top5, passes", [(0.5436, True), (0.95, False)], ids=["no-gain", "bar-fails"])
def test_the_cli_exits_3_when_not_promoted(world, top5, passes):
    state, args, out = world
    state["top5"], state["passes"] = top5, passes

    assert compare.main(args) == compare.NOT_PROMOTED
    assert not json.loads((out / "verdict.json").read_text(encoding="utf-8"))["promote"]


def test_reuse_skips_outputs_that_record_the_same_candidate(world):
    state, args, _ = world
    compare.main(args)
    state["calls"].clear()

    assert compare.main([*args, "--reuse"]) == 0
    assert state["calls"] == [], "every output already records these weights"


def test_the_cli_logs_one_compare_run_with_the_charts(world, monkeypatch):
    _, args, _ = world
    logged = []
    monkeypatch.setattr(compare, "log_to_mlflow", lambda *a, **k: logged.append((a, k)) or "run-1")
    monkeypatch.setenv("MLFLOW_TRACKING_URI", "http://localhost:5000")

    compare.main([*args, "--mlflow", "--owner", "m1"])

    ((positional, keywords),) = logged
    assert positional[0] == "compare" and positional[3] == "m1"
    assert {p.name for p in keywords["extra_artifacts"]} == {"top5.svg", "countries.svg", "concentration.svg"}


def test_compare_imports_no_plotting_or_tracking_library():
    import ast
    import inspect

    tree = ast.parse(inspect.getsource(compare))
    names = {
        alias.name.split(".")[0]
        for node in ast.walk(tree)
        if isinstance(node, ast.Import)
        for alias in node.names
    }
    names |= {
        (node.module or "").split(".")[0] for node in ast.walk(tree) if isinstance(node, ast.ImportFrom)
    }
    assert not names & {"mlflow", "matplotlib"}
