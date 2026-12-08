"""An adapter has a new immutable package identity; failures never turn into release."""

import hashlib
import json
import subprocess

import pytest

from primer.illustration import artifact
from primer.illustration.candidate import package_candidate
from primer.illustration.model import DiffusersPipeline, IllustrationConfig, ModelVersion
from primer.illustration.retrain import require_breach, workflow


def test_outer_deadline_kills_nested_training_child(monkeypatch):
    import os
    import selectors
    import signal
    import sys

    from primer.illustration import retrain

    if os.name != "posix":
        with pytest.raises(RuntimeError, match="Linux training container"):
            retrain.bounded_command(["never-launched"], check=True, timeout=1)
        return
    script = (
        "import subprocess,sys,time; "
        "p=subprocess.Popen([sys.executable,'-c','import time; time.sleep(600)']); "
        "print(p.pid,flush=True); time.sleep(600)"
    )
    process = subprocess.Popen(
        [sys.executable, "-u", "-c", script], stdout=subprocess.PIPE, start_new_session=True
    )
    try:
        with selectors.DefaultSelector() as selector:
            selector.register(process.stdout, selectors.EVENT_READ)
            assert selector.select(timeout=5), "nested fixture never became ready"
            assert int(process.stdout.readline()) > 0
            original = retrain.subprocess.Popen

            def owned(command, **kwargs):
                assert kwargs["start_new_session"] is True
                return process

            monkeypatch.setattr(retrain.subprocess, "Popen", owned)
            with pytest.raises(subprocess.TimeoutExpired):
                retrain.bounded_command(["owned-ready-fixture"], check=True, timeout=0.05)
            monkeypatch.setattr(retrain.subprocess, "Popen", original)
            # A surviving child retains stdout; EOF proves the nested child was killed too.
            assert selector.select(timeout=5), "optimizer child survived the outer timeout"
            assert process.stdout.read() == b""
    finally:
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        process.wait(timeout=5)
        process.stdout.close()


def test_candidate_has_new_identity_and_old_baseline_stays_loadable(tmp_path):
    def download(repo, revision, patterns, target):
        prefix = "controlnet" if "control" in repo else "base"
        for name in artifact.REQUIRED_FILES:
            if name.startswith(prefix + "/"):
                file = target / name.split("/", 1)[1]
                file.parent.mkdir(parents=True, exist_ok=True)
                file.write_text("{}")

    base = artifact.package(tmp_path / "base", download)
    version = ModelVersion.from_yaml()
    adapter = tmp_path / "adapter"
    adapter.mkdir()
    weights = adapter / "pytorch_lora_weights.safetensors"
    weights.write_bytes(b"fixture weights")
    metadata = {
        "kind": "illustration-lora-adapter",
        "base_version": vars(version),
        "weights_file": weights.name,
        "sha256": hashlib.sha256(weights.read_bytes()).hexdigest(),
        "completed": True,
        "weights_changed": True,
        "steps": 10,
        "data_version": "fixture-v1",
    }
    (adapter / "adapter.json").write_text(json.dumps(metadata))
    packaged = package_candidate(base, adapter, tmp_path / "candidates")
    config, selected = artifact.open_model(packaged, check_hashes=True)
    assert selected.config_sha256 != version.config_sha256
    assert config.lora_sha256 == metadata["sha256"]
    assert json.loads((packaged / artifact.MANIFEST).read_text())["kind"] == "illustration-lora-model"
    assert artifact.open_model(base, check_hashes=True)[1] == version
    with pytest.raises(FileExistsError):
        package_candidate(base, adapter, tmp_path / "candidates")
    (packaged / "adapter" / weights.name).write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="SHA256"):
        artifact.open_model(packaged, check_hashes=False)


def test_lora_requires_a_hash_and_package_before_model_loading():
    from dataclasses import replace

    baseline = IllustrationConfig.from_yaml()
    with pytest.raises(ValueError, match="SHA256"):
        replace(baseline, lora_sha256="")
    config = replace(baseline, lora_sha256="a" * 64)
    with pytest.raises(ValueError, match="versioned package"):
        DiffusersPipeline(config).load()


def test_only_real_breaches_start_retraining_and_failed_steps_stop_the_chain():
    require_breach({"status": "BREACH", "retraining_requested": True, "shifts": {"sketch_lift": 0.2}})
    for request in (
        {"status": "PASS"},
        {"status": "BREACH", "retraining_requested": True},
        {"status": "BREACH", "retraining_requested": True, "shifts": {"unknown": 1}},
    ):
        with pytest.raises(ValueError):
            require_breach(request)
    calls = []

    def runner(command, **kwargs):
        calls.append((command, kwargs))
        if command == ["evaluate"]:
            raise subprocess.CalledProcessError(1, command)

    with pytest.raises(subprocess.CalledProcessError):
        workflow([["train"], ["evaluate"], ["package"]], deadline=10, clock=lambda: 1, runner=runner)
    assert [call[0] for call in calls] == [["train"], ["evaluate"]]
    assert all(call[1] == {"check": True, "timeout": 9} for call in calls)
    with pytest.raises(TimeoutError):
        workflow([["train"]], deadline=1, clock=lambda: 1, runner=runner)


def test_breach_notification_uses_existing_email_helper_with_aggregates_only(tmp_path, monkeypatch):
    from primer.data import alerts
    from primer.illustration import monitor

    baseline = tmp_path / "baseline.json"
    observed = tmp_path / "observed.json"
    policy = tmp_path / "policy.json"
    baseline.write_text(json.dumps([{"sketch_lift": 0.8, "stroke_share": 0.2, "bbox_share": 0.3}]))
    observed.write_text(json.dumps([{"sketch_lift": 0.1, "stroke_share": 0.2, "bbox_share": 0.3}]))
    policy.write_text(json.dumps({"min_samples": 1, "mean_shift": {key: 0.1 for key in monitor.SIGNALS}}))
    calls = []

    def send(subject, body):
        calls.append((subject, json.loads(body)))
        return False  # Failed delivery is reported, not silently treated as sent.

    monkeypatch.setattr(alerts, "send_alert", send)
    out = tmp_path / "request.json"
    assert (
        monitor.main(
            [
                "--baseline",
                str(baseline),
                "--observed",
                str(observed),
                "--policy",
                str(policy),
                "--out",
                str(out),
                "--notify",
            ]
        )
        == 1
    )
    report = json.loads(out.read_text())
    assert report["notification_sent"] is False
    assert calls[0][1] == {
        "status": "BREACH",
        "shifts": {"sketch_lift": 0.7000000000000001},
        "retraining_requested": True,
        "samples": 1,
    }


def test_smoke_logging_checks_owner_before_loading_models(monkeypatch):
    from primer.illustration import smoke

    monkeypatch.delenv("MLFLOW_TRACKING_URI", raising=False)
    with pytest.raises(SystemExit) as error:
        smoke.main(["--drawing-ref", "file:///synthetic-not-read.png", "--mlflow"])
    assert error.value.code == 2
