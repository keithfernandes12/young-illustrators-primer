"""S6c3's MLflow logging in `tracking.py`, against a fake ``mlflow`` module.

No server and no ``mlflow`` package: the name builders are plain functions, and `log_run` is checked
by putting a recording fake in ``sys.modules``, the way `test_sensitivity.py` checks its logging.
"""

from __future__ import annotations

import sys

import pytest
from drawing_fakes import LEGAL

from primer.drawing import tracking

CONVENTION_TAGS = {"stage", "owner", "data_version", "git_sha", "base_model", "gate_group", "where"}


def accuracy_file(**overrides):
    result = {
        "stage": "drawing",
        "drawing_top5_acc": 0.5,
        "gate_eligible": True,
        "overall": {"drawing_top5_acc": 0.5, "drawings": 4},
        "baseline": {"drawing_top5_acc": 0.0145},
        "slices": [
            {
                "key": "country_code",
                "value": "US",
                "n": 3,
                "judged": True,
                "metrics": {"drawing_top5_acc": 2 / 3},
            },
            {
                "key": "country_code",
                "value": "GB",
                "n": 1,
                "judged": False,
                "metrics": {"drawing_top5_acc": 0.0},
            },
        ],
        "data_version": "v1.1",
        "encoder": "google/siglip2-base-patch16-224",
        "encoder_revision": "abc",
        "split": "test",
        "device": "cuda",
        "dtype": "bfloat16",
        "prompt_count": 345,
        "prompts_sha256": "d34",
        "license": ["CC-BY-4.0"],
        "git_sha": "b749f34",
        "git_dirty": False,
        "seconds": 942.1,
        "scoring": {"prompt_template": "a child's drawing of a {label}.", "top_k": 5},
        "preprocessing": {"binarise": False, "pad": {"colour": 255}},
    }
    result.update(overrides)
    return result


def stability_file():
    return {
        "drawings": 1000,
        "variants": {
            "as_published": {"top1_confidence_median": 0.9, "distinct_top1": 160.0, "top1_label": "x"},
            "greyscale": {"top1_confidence_median": 0.8, "distinct_top1": 144.0, "top1_label": "y"},
        },
        "pairs": {"as_published->greyscale": {"top1_change_rate": 0.337, "top5_overlap": 0.745}},
        "data_version": "v1.1",
        "encoder": "google/siglip2-base-patch16-224",
        "git_sha": "b749f34",
        "git_dirty": True,
        "seconds": 999.8,
        "scoring": {"prompt_template": "t {label}"},
        "preprocessing": {"as_published": {"binarise": False}},
    }


# ------------------------------------------------------------------------------------------ names


def test_slices_are_logged_as_paths_with_their_size():
    metrics = tracking.accuracy_metrics(accuracy_file())

    assert metrics["slice/country_code/US/drawing_top5_acc"] == pytest.approx(2 / 3)
    assert metrics["slice/country_code/US/n"] == 3.0
    assert metrics["slice/country_code/GB/n"] == 1.0
    assert metrics["drawing_top5_acc"] == 0.5 and metrics["baseline/drawing_top5_acc"] == 0.0145
    assert metrics["drawings"] == 4.0 and metrics["seconds"] == 942.1
    assert all(LEGAL.match(name) for name in metrics), "every name must be one MLflow accepts"


def test_a_flag_is_not_logged_as_a_measurement():
    # `True` is an `int`: without the explicit check it would log as 1.0 beside the accuracy.
    metrics = tracking.accuracy_metrics(accuracy_file(overall={"drawing_top5_acc": 0.5, "complete": True}))

    assert "complete" not in metrics


def test_two_slice_values_that_clean_to_one_name_are_refused():
    # "a:b" and "a_b" both become "a_b"; MLflow would keep the second and drop the first silently.
    slices = [
        {"key": "k", "value": "a:b", "n": 1, "metrics": {"drawing_top5_acc": 1.0}},
        {"key": "k", "value": "a_b", "n": 1, "metrics": {"drawing_top5_acc": 0.0}},
    ]
    with pytest.raises(ValueError, match="both be logged"):
        tracking.accuracy_metrics(accuracy_file(slices=slices))


def test_a_value_with_nothing_legal_left_is_refused():
    with pytest.raises(ValueError):
        tracking.metric_part("")


def test_stability_pairs_lose_the_arrow_mlflow_cannot_take():
    metrics = tracking.stability_metrics(stability_file())

    assert metrics["stability/as_published_to_greyscale/top1_change_rate"] == 0.337
    assert metrics["stability/greyscale/top1_confidence_median"] == 0.8
    assert metrics["drawings"] == 1000.0
    assert not any("top1_label" in name for name in metrics), "a label name is not a number"
    assert all(LEGAL.match(name) for name in metrics)


def test_params_carry_the_prompt_and_nested_settings_as_json():
    params = tracking.run_params(accuracy_file())

    assert params["scoring.prompt_template"] == "a child's drawing of a {label}."
    assert params["preprocessing.pad"] == '{"colour": 255}'
    assert params["device"] == "cuda" and params["dtype"] == "bfloat16"
    assert params["license"] == "CC-BY-4.0"


# ------------------------------------------------------------------------------------------- tags


def test_tags_hold_the_convention_and_say_what_the_run_is(monkeypatch):
    monkeypatch.delenv("YIP_WHERE", raising=False)
    tags = tracking.run_tags(accuracy_file(), owner="member-1", kind="accuracy")

    assert CONVENTION_TAGS <= set(tags)
    assert tags["where"] == "local" and tags["base_model"] == "google/siglip2-base-patch16-224"
    assert tags["gate_eligible"] == "true" and tags["git_dirty"] == "false" and tags["kind"] == "accuracy"


def test_git_state_that_could_not_be_read_is_unknown_not_none():
    # The CLIs write `git_dirty: null` when git failed or timed out.
    tags = tracking.run_tags(accuracy_file(git_dirty=None), owner="member-1", kind="accuracy")

    assert tags["git_dirty"] == "unknown"


def test_where_comes_from_the_environment(monkeypatch):
    monkeypatch.setenv("YIP_WHERE", "vertex")

    assert tracking.run_tags(accuracy_file(), owner="member-1", kind="accuracy")["where"] == "vertex"


def test_a_record_that_says_where_it_ran_wins_over_the_environment(monkeypatch):
    monkeypatch.setenv("YIP_WHERE", "local")

    tags = tracking.run_tags({**accuracy_file(), "where": "vertex"}, owner="member-1", kind="accuracy")

    assert tags["where"] == "vertex"


def test_a_val_run_is_not_gate_eligible():
    tags = tracking.run_tags(accuracy_file(gate_eligible=False), owner="member-1", kind="accuracy")

    assert tags["gate_eligible"] == "false"


def test_a_stability_run_is_never_gate_eligible_and_says_its_tree_was_dirty():
    tags = tracking.run_tags(stability_file(), owner="member-1", kind="stability")

    assert tags["gate_eligible"] == "false" and tags["git_dirty"] == "true"


def test_a_missing_commit_is_recorded_as_unknown_not_guessed():
    result = stability_file()
    del result["git_sha"], result["git_dirty"]

    tags = tracking.run_tags(result, owner="member-1", kind="stability")

    assert tags["git_sha"] == "unknown" and tags["git_dirty"] == "unknown"


def test_an_empty_owner_is_refused():
    with pytest.raises(ValueError, match="owner"):
        tracking.run_tags(accuracy_file(), owner="  ", kind="accuracy")


# ---------------------------------------------------------------------------------------- log_run


def test_log_run_copies_the_file_into_one_run(fake_mlflow, tmp_path):
    out = tmp_path / "m.json"
    out.write_text("{}", encoding="utf-8")
    card = tmp_path / "CARD.md"
    card.write_text("card", encoding="utf-8")

    run_id = tracking.log_run(
        kind="accuracy", result=accuracy_file(), metrics_path=out, owner="m1", run_name="r", card_path=card
    )

    assert run_id == "run-1"
    kinds = [call[0] for call in fake_mlflow.calls]
    assert kinds == ["experiment", "start", "params", "metrics", "artifact", "artifact", "end"]
    assert fake_mlflow.calls[0] == ("experiment", "yip-drawing")
    assert ("artifact", "m.json", "eval") in fake_mlflow.calls and (
        "artifact",
        "CARD.md",
        None,
    ) in fake_mlflow.calls


def test_the_experiment_name_can_be_overridden(fake_mlflow, monkeypatch, tmp_path):
    out = tmp_path / "m.json"
    out.write_text("{}", encoding="utf-8")
    card = tmp_path / "CARD.md"
    card.write_text("card", encoding="utf-8")
    monkeypatch.setenv("MLFLOW_EXPERIMENT_NAME", "yip-drawing-scratch")

    tracking.log_run(
        kind="accuracy", result=accuracy_file(), metrics_path=out, owner="m1", run_name="r", card_path=card
    )

    assert fake_mlflow.calls[0] == ("experiment", "yip-drawing-scratch")


def test_a_malformed_file_fails_before_any_run_is_opened(fake_mlflow, tmp_path):
    # Built first, so the server is not left with an empty run named after a file that never logged.
    with pytest.raises(KeyError):
        tracking.log_run(
            kind="accuracy",
            result={"data_version": "v1.1", "encoder": "e"},
            metrics_path=tmp_path / "m.json",
            owner="m1",
            run_name="r",
        )
    assert fake_mlflow.calls == []


def test_an_unknown_kind_is_refused_before_any_run(fake_mlflow, tmp_path):
    with pytest.raises(ValueError, match="kind"):
        tracking.log_run(
            kind="speed", result=accuracy_file(), metrics_path=tmp_path, owner="m1", run_name="r"
        )
    assert fake_mlflow.calls == []


def test_a_param_two_builders_disagree_on_is_refused_before_any_run(fake_mlflow, monkeypatch, tmp_path):
    # No shipped kind collides today (their key sets are disjoint); the rule is what stops a future
    # kind from silently overwriting what `run_params` took from the file.
    def colliding_params(result):
        return {"split": "not-the-files-split"}

    monkeypatch.setitem(tracking.BUILDERS, "collides", (tracking.accuracy_metrics, colliding_params))

    with pytest.raises(ValueError, match="param 'split'"):
        tracking.log_run(
            kind="collides",
            result=accuracy_file(),
            metrics_path=tmp_path / "m.json",
            owner="m1",
            run_name="r",
        )
    assert fake_mlflow.calls == []


def test_a_param_two_builders_agree_on_is_accepted(fake_mlflow, monkeypatch, tmp_path):
    out = tmp_path / "m.json"
    out.write_text("{}", encoding="utf-8")
    card = tmp_path / "CARD.md"
    card.write_text("card", encoding="utf-8")
    monkeypatch.setitem(
        tracking.BUILDERS, "agrees", (tracking.accuracy_metrics, lambda result: {"split": "test"})
    )

    tracking.log_run(
        kind="agrees", result=accuracy_file(), metrics_path=out, owner="m1", run_name="r", card_path=card
    )

    assert next(call for call in fake_mlflow.calls if call[0] == "params")[1]["split"] == "test"


# ------------------------------------------------------------------- stdout around the logging call


def _cp1252_stdout(monkeypatch):
    import io

    stream = io.TextIOWrapper(io.BytesIO(), encoding="cp1252", errors="strict")
    monkeypatch.setattr(sys, "stdout", stream)
    return stream


def test_stdout_replaces_unprintable_text_only_while_logging(monkeypatch, tmp_path):
    from primer.drawing import evaluate

    stream = _cp1252_stdout(monkeypatch)
    seen = []

    def log_run(**kwargs):
        seen.append(stream.errors)
        print("\U0001f3c3 View run")  # what the 3.x client prints at end_run; cp1252 cannot encode it
        return "run-1"

    monkeypatch.setattr(tracking, "log_run", log_run)

    assert evaluate.log_to_mlflow("accuracy", {}, tmp_path / "m.json", "m1", "r") == "run-1"
    assert seen == ["replace"], "the client's emoji must not raise inside end_run"
    assert stream.errors == "strict", "the stream's own error mode is restored afterwards"


def test_stdout_is_restored_even_when_logging_fails(monkeypatch, tmp_path):
    from primer.drawing import evaluate

    stream = _cp1252_stdout(monkeypatch)

    def log_run(**kwargs):
        raise RuntimeError("server down")

    monkeypatch.setattr(tracking, "log_run", log_run)

    with pytest.raises(RuntimeError):
        evaluate.log_to_mlflow("accuracy", {}, tmp_path / "m.json", "m1", "r")
    assert stream.errors == "strict"


# ------------------------------------------------------------------------------- sensitivity (S6f2)


def sensitivity_file(**overrides):
    result = {
        "drawings": 2000,
        "baseline_top5_acc": 0.518,
        "perturbations": {
            "drop_last_1": {"top5_delta": -0.147, "drawings": 1728},
            "prompt:{label}": {"top5_delta": -0.085},
            "prompt:This is a photo of {label}.": {"top5_delta": -0.043},
        },
        "occlusion": {
            "top3_share_median": None,
            "top3_share_undefined": None,
            "inked_patches_median": None,
            "max_drop_median": 0.178,
            "maps": {},
        },
        "data_version": "v1.1",
        "split": "val",
        "seed": 20261115,
        "shipped_prompt_template": "a child's drawing of a {label}.",
        "encoder": "google/siglip2-base-patch16-224",
        "encoder_revision": "abc",
        "device": "cuda",
        "dtype": "bfloat16",
        "prompts_sha256": "d34",
        "render": {"size": 224, "line_width": 3},
        "license": ["CC-BY-4.0"],
        "git_sha": "5b57dee",
        "git_dirty": False,
    }
    result.update(overrides)
    return result


def test_a_prompt_metric_and_its_param_share_a_number():
    result = sensitivity_file()

    metrics = tracking.sensitivity_metrics(result)
    params = tracking.sensitivity_params(result)

    assert metrics["sensitivity/prompt_1/top5_delta"] == -0.043
    assert params["prompt_1"] == "This is a photo of {label}."
    assert params["sample"] == "2000" and params["seed"] == "20261115"
    assert params["render"] == '{"line_width": 3, "size": 224}'


def test_a_flag_in_a_sensitivity_figure_is_not_logged_as_a_measurement():
    figures = {"top5_delta": -0.1, "significant": True}
    metrics = tracking.sensitivity_metrics(sensitivity_file(perturbations={"drop_last_1": figures}))

    assert metrics["sensitivity/drop_last_1/top5_delta"] == -0.1
    assert "sensitivity/drop_last_1/significant" not in metrics


def test_an_occlusion_figure_no_map_defined_is_left_out_not_logged_as_zero():
    metrics = tracking.sensitivity_metrics(sensitivity_file())

    assert "sensitivity/occlusion/top3_share_median" not in metrics
    assert metrics["sensitivity/occlusion/max_drop_median"] == 0.178


def test_an_occlusion_figure_missing_from_the_file_fails_instead_of_being_skipped():
    result = sensitivity_file()
    del result["occlusion"]["max_drop_median"]

    with pytest.raises(KeyError):
        tracking.sensitivity_metrics(result)


def test_two_perturbations_that_clean_to_one_name_are_refused():
    figures = {"top5_delta": 0.0}
    with pytest.raises(ValueError, match="both be logged"):
        tracking.sensitivity_metrics(sensitivity_file(perturbations={"a:b": figures, "a_b": figures}))


def test_a_sensitivity_run_logs_through_the_shared_rules(fake_mlflow, tmp_path):
    out = tmp_path / "sens.json"
    out.write_text("{}", encoding="utf-8")
    card = tmp_path / "CARD.md"
    card.write_text("card", encoding="utf-8")

    tracking.log_run(
        kind="sensitivity",
        result=sensitivity_file(),
        metrics_path=out,
        owner="m1",
        run_name="s6f",
        card_path=card,
    )

    start = next(call for call in fake_mlflow.calls if call[0] == "start")
    params = next(call for call in fake_mlflow.calls if call[0] == "params")[1]
    assert start[2]["kind"] == "sensitivity" and start[2]["gate_eligible"] == "false"
    assert CONVENTION_TAGS <= set(start[2])
    assert params["device"] == "cuda" and params["prompt_0"] == "{label}" and params["split"] == "val"
    assert ("artifact", "sens.json", "eval") in fake_mlflow.calls


# ---------------------------------------------------------------------------- extra artifacts (S6g2)


def test_extra_artifacts_are_logged_beside_the_metrics_file_under_eval(fake_mlflow, tmp_path):
    out, extra = tmp_path / "m.json", tmp_path / "rows.csv.gz"
    out.write_text("{}", encoding="utf-8")
    extra.write_bytes(b"rows")
    card = tmp_path / "CARD.md"
    card.write_text("card", encoding="utf-8")

    tracking.log_run(
        kind="accuracy",
        result=accuracy_file(),
        metrics_path=out,
        owner="m1",
        run_name="r",
        card_path=card,
        extra_artifacts=(extra,),
    )

    artifacts = [call[1:] for call in fake_mlflow.calls if call[0] == "artifact"]
    assert artifacts == [("m.json", "eval"), ("CARD.md", None), ("rows.csv.gz", "eval")]


def test_a_missing_extra_artifact_is_refused_before_any_run_starts(fake_mlflow, tmp_path):
    out = tmp_path / "m.json"
    out.write_text("{}", encoding="utf-8")

    with pytest.raises(ValueError, match="does not exist"):
        tracking.log_run(
            kind="accuracy",
            result=accuracy_file(),
            metrics_path=out,
            owner="m1",
            run_name="r",
            extra_artifacts=(tmp_path / "gone.csv.gz",),
        )

    assert not any(call[0] == "start" for call in fake_mlflow.calls)


def test_log_to_mlflow_forwards_the_extra_artifacts_to_log_run(monkeypatch, tmp_path):
    # `evaluate.log_to_mlflow` is what the CLIs call; the artifacts must survive that hop, or the
    # rows would silently stop reaching the server while every other test stays green.
    from primer.drawing import evaluate

    seen = {}
    monkeypatch.setattr(tracking, "log_run", lambda **kwargs: seen.update(kwargs) or "run-9")
    extra = tmp_path / "rows.csv.gz"

    run_id = evaluate.log_to_mlflow(
        "bias", {"k": 1}, tmp_path / "bias.json", "m1", "s6g-bias", extra_artifacts=(extra,)
    )

    assert run_id == "run-9" and seen["extra_artifacts"] == (extra,)
    assert seen["kind"] == "bias" and seen["run_name"] == "s6g-bias"
    evaluate.log_to_mlflow("accuracy", {"k": 1}, tmp_path / "m.json", "m1", "r")
    assert seen["extra_artifacts"] == (), "the default is none"
