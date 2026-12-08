"""Book isolation, content integrity and optimizer caps do not need weights or a bucket."""

import hashlib
import json

import pytest

from primer.data.splits import book_key, split_of
from primer.illustration.lora_data import LoraTrainConfig, read_lora_dataset
from primer.illustration.train import bounded_optimization, output_directory


def test_process_cap_includes_loading_and_export(monkeypatch, tmp_path):
    import subprocess

    from primer.illustration import train

    config = tmp_path / "train.yaml"
    config.write_text("max_steps: 1\nwall_clock_minutes: 0.1\n")
    calls = []

    def launch(command, **kwargs):
        calls.append((command, kwargs))
        raise subprocess.TimeoutExpired(command, kwargs["timeout"])

    monkeypatch.setattr(train.subprocess, "run", launch)
    result = train.main(
        [
            "--train-config",
            str(config),
            "--manifest",
            "not-read.json",
            "--data-version",
            "v1.1",
            "--weights-dir",
            "not-loaded",
            "--out",
            str(tmp_path / "out"),
            "--owner",
            "fixture",
        ]
    )
    assert result == 124
    assert calls[0][1]["timeout"] == 5.4
    assert calls[0][0][-1] == "--training-process"


@pytest.mark.parametrize("marker", ['{"run_id": "fixture"}', "invalid-json"])
def test_timeout_returns_124_even_when_tracking_cleanup_fails(monkeypatch, tmp_path, marker):
    import subprocess

    from primer.illustration import train

    config = tmp_path / "train.yaml"
    config.write_text("max_steps: 1\nwall_clock_minutes: 1\n")
    out = tmp_path / "out"
    out.mkdir()
    (out / "run.json").write_text(marker)
    calls = []

    def launch(command, **kwargs):
        calls.append(kwargs["timeout"])
        if len(calls) == 1:
            raise subprocess.TimeoutExpired(command, kwargs["timeout"])
        raise OSError("tracking server unavailable")

    monkeypatch.setattr(train.subprocess, "run", launch)
    result = train.main(
        [
            "--train-config",
            str(config),
            "--manifest",
            "not-read",
            "--data-version",
            "v1.1",
            "--weights-dir",
            "not-read",
            "--out",
            str(out),
            "--owner",
            "fixture",
        ]
    )
    assert result == 124
    assert calls == ([57, 3] if marker.startswith("{") else [57])


def _manifest(tmp_path):
    rows = []
    for split in ("train", "val", "test"):
        book = next(f"book-{i}" for i in range(1000) if split_of(book_key("synthetic", f"book-{i}")) == split)
        path = tmp_path / f"{split}.image"
        path.write_bytes(split.encode())
        rows.append(
            {
                "book_id": book,
                "source": "synthetic",
                "split": split,
                "image_ref": path.as_uri(),
                "image_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                "caption": "A synthetic house",
                "license": "synthetic",
                "attribution": "test fixture",
            }
        )
    path = tmp_path / "manifest.json"
    path.write_text(json.dumps({"data_version": "fixture-v1", "kind": "synthetic", "examples": rows}))
    return path, rows


def test_manifest_pins_contents_and_hides_paths_and_captions_from_tracking(tmp_path):
    path, rows = _manifest(tmp_path)
    data = read_lora_dataset(path, "fixture-v1")
    assert data.rows("val")[0].pinned_image() == b"val"
    exported = json.dumps(data.provenance())
    assert "file://" not in exported and "A synthetic house" not in exported
    assert len(data.fingerprint) == 64
    (tmp_path / "val.image").write_bytes(b"changed")
    with pytest.raises(ValueError, match="content"):
        data.rows("val")[0].pinned_image()
    raw = json.loads(path.read_text())
    raw["examples"] = list(reversed(rows))
    path.write_text(json.dumps(raw))
    assert read_lora_dataset(path, "fixture-v1").fingerprint == data.fingerprint


@pytest.mark.parametrize("change", ["license", "hash", "split", "duplicate"])
def test_manifest_refuses_unlicensed_unpinned_and_leaking_inputs(tmp_path, change):
    path, rows = _manifest(tmp_path)
    if change == "license":
        rows[0]["license"] = ""
    if change == "hash":
        rows[0]["image_sha256"] = "short"
    if change == "split":
        rows[0]["split"] = "test"
    if change == "duplicate":
        rows[1]["image_sha256"] = rows[0]["image_sha256"]
    path.write_text(json.dumps({"data_version": "fixture-v1", "kind": "synthetic", "examples": rows}))
    with pytest.raises(ValueError):
        read_lora_dataset(path, "fixture-v1")
    with pytest.raises(ValueError, match="version"):
        read_lora_dataset(path, "different-version")


def test_optimizer_stops_before_a_step_outside_the_clock_and_logs_real_steps():
    times = iter([0.0, 61.0])
    steps, logs = [], []

    def step(index):
        steps.append(index)
        return {"loss": 1.0, "grad_norm": 0.5}

    result = bounded_optimization(
        LoraTrainConfig(max_steps=3, wall_clock_minutes=1),
        step,
        started=0,
        clock=lambda: next(times),
        log=lambda values, index: logs.append(index),
    )
    assert steps == [0] and logs == [1]
    assert result["stopped_by"] == "wall_clock" and result["completed"] is False
    result = bounded_optimization(
        LoraTrainConfig(max_steps=2, wall_clock_minutes=1), step, started=0, clock=lambda: 0
    )
    assert result["steps"] == 2 and result["completed"] is True


def test_no_step_or_nonfinite_result_never_qualifies_as_a_checkpoint():
    settings = LoraTrainConfig(max_steps=1, wall_clock_minutes=1)
    with pytest.raises(RuntimeError, match="no optimization"):
        bounded_optimization(settings, lambda _: {"loss": 1}, started=0, clock=lambda: 60)
    with pytest.raises(FloatingPointError):
        bounded_optimization(settings, lambda _: {"loss": float("nan")}, started=0, clock=lambda: 0)


def test_required_caps_and_new_output_are_checked_before_loading_weights(tmp_path):
    config = tmp_path / "settings.yaml"
    config.write_text("rank: 4\n")
    with pytest.raises(ValueError, match="both"):
        LoraTrainConfig.from_yaml(config)
    for values in ({"max_steps": 0}, {"wall_clock_minutes": 31}, {"learning_rate": float("nan")}):
        with pytest.raises(ValueError):
            LoraTrainConfig(**({"max_steps": 1, "wall_clock_minutes": 1} | values))
    with pytest.raises(FileExistsError):
        output_directory(tmp_path)


def test_book_split_leak_is_rejected_before_missing_splits(tmp_path):
    path, rows = _manifest(tmp_path)
    rows.append({**rows[0], "split": "test"})
    path.write_text(json.dumps({"data_version": "fixture-v1", "kind": "synthetic", "examples": rows}))
    with pytest.raises(ValueError, match="book split"):
        read_lora_dataset(path, "fixture-v1")


def test_public_license_allowlist_is_enforced(tmp_path):
    path, rows = _manifest(tmp_path)
    rows[0]["license"] = "All rights reserved"
    path.write_text(json.dumps({"data_version": "fixture-v1", "kind": "public-storybook", "examples": rows}))
    with pytest.raises(ValueError, match="permissive license"):
        read_lora_dataset(path, "fixture-v1")


def test_synthetic_cannot_relabel_remote_private_uploads(tmp_path):
    path, rows = _manifest(tmp_path)
    rows[0]["image_ref"] = "gs://yip-user-content/drawings/private.png"
    path.write_text(json.dumps({"data_version": "fixture-v1", "kind": "synthetic", "examples": rows}))
    with pytest.raises(ValueError, match="locally reviewed"):
        read_lora_dataset(path, "fixture-v1")


def test_tracking_lifecycle_requires_comparison_tags():
    from primer.drawing.tracking import tracked_run

    with (
        pytest.raises(ValueError, match="required tracking tags"),
        tracked_run(experiment="unused", run_name="unused", tags={}),
    ):
        pytest.fail("must fail before starting any remote run")
