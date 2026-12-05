"""Release evidence must identify the actual model and a persisted, conditioned page."""

from dataclasses import replace

import pytest

from primer.illustration.model import CONFIG_PATH, ModelVersion
from primer.illustration.register import refusal
from primer.illustration.registry import verified_config


def evidence():
    version = ModelVersion.from_yaml()
    tags = {
        "stage": "illustration",
        "selected": "true",
        "evaluation_kind": "real",
        "model_config_sha256": version.config_sha256,
    }
    return version, tags, {"clip_consistency": 0.9}


def test_registry_requires_evidence_for_the_exact_model():
    version, tags, metrics = evidence()
    assert refusal(tags, metrics, version, 0.85) is None
    assert refusal({**tags, "model_config_sha256": "other"}, metrics, version, 0.85)
    assert refusal({**tags, "evaluation_kind": "fake"}, metrics, version, 0.85)
    assert refusal({**tags, "selected": "false"}, metrics, version, 0.85)
    assert refusal({**tags, "stage": "speech"}, metrics, version, 0.85)
    assert refusal(tags, metrics, replace(version, base_revision="main"), 0.85)


@pytest.mark.parametrize("score", [float("nan"), float("inf"), 0.7, 1.1])
def test_bad_or_failing_scores_cannot_be_registered(score):
    version, tags, _ = evidence()
    assert refusal(tags, {"clip_consistency": score}, version, 0.85)


def test_registry_download_is_hash_checked(tmp_path):
    assert verified_config(CONFIG_PATH, ModelVersion.from_yaml().config_sha256) == CONFIG_PATH.read_bytes()
    with pytest.raises(ValueError, match="hash"):
        verified_config(CONFIG_PATH, "different")


def test_model_package_refuses_missing_inference_weights(tmp_path):
    from primer.illustration.artifact import package

    def incomplete(repo, revision, patterns, target):
        target.mkdir()
        (target / "config.json").write_text("{}")

    with pytest.raises(FileNotFoundError):
        package(tmp_path, incomplete)
    assert list(tmp_path.iterdir()) == [], "a failed package leaves no staging folder behind"


def test_worker_cannot_start_with_unverified_external_config(tmp_path):
    from primer.illustration.worker import main

    external = tmp_path / "config.yaml"
    external.write_bytes(CONFIG_PATH.read_bytes())
    with pytest.raises(SystemExit) as error:
        main(["--config", str(external), "--output-uri", "gs://pages/generated"])
    assert error.value.code == 2


def test_packaged_weights_are_complete_and_hash_checked(tmp_path):
    import fnmatch

    from primer.illustration.artifact import REQUIRED_FILES, open_model, package

    def downloaded(repo, revision, patterns, target):
        prefix = "controlnet" if "control" in repo else "base"
        for file in REQUIRED_FILES:
            if not file.startswith(prefix + "/"):
                continue
            rel = file.split("/", 1)[1]
            assert any(fnmatch.fnmatch(rel, pattern) for pattern in patterns)
            path = target / rel
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text("{}")

    folder = package(tmp_path, downloaded)
    assert open_model(folder, check_hashes=True)[1] == ModelVersion.from_yaml()
    weights = folder / "controlnet/diffusion_pytorch_model.fp16.safetensors"
    weights.write_text("[]")
    with pytest.raises(ValueError, match="SHA-256"):
        open_model(folder, check_hashes=True)
    import json

    manifest_path = folder / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    manifest["files"] = {}
    manifest_path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="required inference"):
        open_model(folder, check_hashes=True)


def test_offline_packaging_materializes_the_global_cache(tmp_path, monkeypatch):
    import sys
    import types

    from primer.illustration.artifact import hub_downloader

    cache = tmp_path / "cache"
    cache.mkdir()
    (cache / "config.json").write_text("{}")
    (cache / "unwanted.bin").write_bytes(b"unwanted")
    calls = []

    def snapshot(repo, **kwargs):
        calls.append(kwargs)
        return str(cache)

    monkeypatch.setitem(sys.modules, "huggingface_hub", types.SimpleNamespace(snapshot_download=snapshot))
    target = tmp_path / "package"
    hub_downloader(True)("model", "revision", ["config.json"], target)
    assert calls[0]["local_files_only"] is True
    assert "local_dir" not in calls[0]
    assert (target / "config.json").read_text() == "{}"
    assert not (target / "unwanted.bin").exists()


def test_worker_refuses_weights_for_a_different_release(monkeypatch, tmp_path):
    from primer.illustration import artifact, worker

    selected = ModelVersion.from_yaml()
    calls = []

    def opened(folder, *, check_hashes):
        calls.append((folder, check_hashes))
        return None, replace(selected, config_sha256="different")

    monkeypatch.setattr(artifact, "open_model", opened)
    monkeypatch.setattr(worker, "make_server", lambda *args: pytest.fail("server started before validation"))
    with pytest.raises(SystemExit) as error:
        worker.main(["--weights-dir", str(tmp_path), "--output-uri", "gs://pages/generated"])
    assert error.value.code == 2
    assert calls == [(tmp_path, False)], "startup checks sizes only; hashing is the background load's"


def test_the_background_load_hashes_the_package_before_loading_it(tmp_path, monkeypatch):
    from primer.illustration import artifact
    from primer.illustration.model import IllustratorModel
    from primer.illustration.worker import Worker, hash_checked

    order = []

    def opened(folder, *, check_hashes):
        order.append(("open", check_hashes))
        raise ValueError("unet/diffusion_pytorch_model.fp16.safetensors does not match its SHA-256")

    monkeypatch.setattr(artifact, "open_model", opened)
    logs: list[dict] = []
    worker = Worker(
        IllustratorModel(tmp_path / "pages", pipeline=lambda request: None),
        ModelVersion.from_yaml(),
        hash_checked(tmp_path, lambda: order.append(("load", None))),
        log=logs.append,
    )
    worker.load()

    assert order == [("open", True)], "a package that fails its hashes is never loaded"
    assert worker.state == "failed"
    assert worker.handle("GET", "/healthz").status == 503
