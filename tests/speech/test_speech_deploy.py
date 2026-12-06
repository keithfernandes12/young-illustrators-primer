"""Deploying yip-asr (KAN-195): the model package, the registry pull, the service template and the scripts.

Hermetic: a fake Hub download and a fake MLflow client; no gcloud, no network, no real weights.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import subprocess
import types
from pathlib import Path

import pytest
import yaml

from primer.speech import artifact
from primer.speech.evaluate import CONFIG, load_config

ROOT = Path(__file__).resolve().parents[2]
INFRA = ROOT / "infra" / "speech"
PINNED = "9e4a67ca4569c30be43a3fe7fba1621e504f0093"


def load_script(relative: str, name: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / relative)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def recognizer_bytes(revision: str = PINNED) -> bytes:
    config = {
        "name": "distil",
        "family": "whisper",
        "checkpoint": "distil-whisper/distil-small.en",
        "revision": revision,
    }
    return (json.dumps(config, indent=2) + "\n").encode()


@pytest.fixture
def snapshot(tmp_path):
    folder = tmp_path / "hub"
    folder.mkdir()
    for name in ("config.json", "preprocessor_config.json", "tokenizer.json"):
        (folder / name).write_text("{}", encoding="utf-8")
    (folder / "model.safetensors").write_bytes(b"\x00" * 64)
    return folder


def fake_download(snapshot: Path, seen: list):
    def download(checkpoint, revision, patterns):
        seen.append((checkpoint, revision))
        return snapshot

    return download


# ------------------------------------------------------------------------------------ packaging


def test_a_package_holds_the_config_byte_for_byte_and_verifies(tmp_path, snapshot):
    seen: list = []
    config = recognizer_bytes()
    folder = artifact.package(config, tmp_path / "out", fake_download(snapshot, seen))
    sha = hashlib.sha256(config).hexdigest()
    assert folder.name == sha[:16], "the folder names its model"
    assert (folder / "recognizer.json").read_bytes() == config, "the worker must report the registry's hash"
    assert seen == [("distil-whisper/distil-small.en", PINNED)]
    manifest = artifact.verify(folder)
    assert manifest["model_config_sha256"] == sha
    assert set(manifest["files"]) == {
        "weights/config.json",
        "weights/preprocessor_config.json",
        "weights/tokenizer.json",
        "weights/model.safetensors",
    }


def test_a_moving_revision_is_never_packaged(tmp_path, snapshot):
    with pytest.raises(ValueError, match="commit sha"):
        artifact.package(recognizer_bytes("main"), tmp_path, fake_download(snapshot, []))


def test_a_snapshot_without_the_weights_is_refused(tmp_path, snapshot):
    (snapshot / "model.safetensors").unlink()
    with pytest.raises(FileNotFoundError, match="model.safetensors"):
        artifact.package(recognizer_bytes(), tmp_path, fake_download(snapshot, []))


def test_a_package_is_never_overwritten(tmp_path, snapshot):
    artifact.package(recognizer_bytes(), tmp_path, fake_download(snapshot, []))
    with pytest.raises(FileExistsError):
        artifact.package(recognizer_bytes(), tmp_path, fake_download(snapshot, []))


@pytest.mark.parametrize("damage", ["weights", "config", "missing"])
def test_verify_catches_an_altered_or_partial_package(tmp_path, snapshot, damage):
    folder = artifact.package(recognizer_bytes(), tmp_path, fake_download(snapshot, []))
    if damage == "weights":
        (folder / "weights" / "model.safetensors").write_bytes(b"\x01" * 64)
    elif damage == "config":
        (folder / "recognizer.json").write_text("{}", encoding="utf-8")
    else:
        (folder / "weights" / "tokenizer.json").unlink()
    with pytest.raises((ValueError, FileNotFoundError)):
        artifact.verify(folder)


# ------------------------------------------------------------------------------- registry pull


class Client:
    def __init__(self, source: Path, tag: str | None):
        self.source, self.tag = source, tag

    def get_model_version_by_alias(self, name, alias):
        tags = {} if self.tag is None else {"model_config_sha256": self.tag}
        return types.SimpleNamespace(version="3", run_id="run-1", tags=tags)

    def download_artifacts(self, run_id, path, dst):
        target = Path(dst) / path
        target.write_bytes(self.source.read_bytes())
        return str(target)


def test_resolve_pulls_the_alias_and_checks_its_hash_tag(tmp_path):
    source = tmp_path / "recognizer.json"
    source.write_bytes(recognizer_bytes())
    sha = hashlib.sha256(source.read_bytes()).hexdigest()
    path, got, version = artifact.resolve(
        Client(source, sha), "primer-speech", "candidate", tmp_path / "pulled"
    )
    assert (got, version) == (sha, "3")
    assert path.read_bytes() == source.read_bytes()


@pytest.mark.parametrize(("tag", "match"), [(None, "no model_config_sha256"), ("0" * 64, "hashes to")])
def test_resolve_refuses_a_version_whose_hash_is_missing_or_wrong(tmp_path, tag, match):
    source = tmp_path / "recognizer.json"
    source.write_bytes(recognizer_bytes())
    with pytest.raises(ValueError, match=match):
        artifact.resolve(Client(source, tag), "primer-speech", "candidate", tmp_path / "pulled")


def test_the_deployed_candidate_is_pinned_to_a_commit():
    candidates = {c["name"]: c for c in load_config(CONFIG)["candidates"]}
    assert candidates["distil-small-en-guarded"]["revision"] == PINNED


# ----------------------------------------------------------------------------- service template

DIGEST = "us-central1-docker.pkg.dev/young-illustrators-primer/yip/yip-asr@sha256:" + "a" * 64
SHA = hashlib.sha256(recognizer_bytes()).hexdigest()
ARGS = (
    DIGEST,
    SHA,
    "yip-asr@young-illustrators-primer.iam.gserviceaccount.com",
    "yip-models",
    f"models/speech/{SHA[:16]}",
)


@pytest.fixture
def prepare():
    return load_script("infra/speech/prepare_service.py", "speech_service_template")


def test_a_canary_render_keeps_all_traffic_on_the_serving_revision(prepare):
    service = yaml.safe_load(prepare.render(*ARGS, canary_of="yip-asr-00007-abc"))
    assert service["spec"]["traffic"] == [
        {"revisionName": "yip-asr-00007-abc", "percent": 100},
        {"latestRevision": True, "percent": 0, "tag": "canary"},
    ]


def test_the_rendered_service_is_private_cpu_only_and_mounts_the_package(prepare):
    service = yaml.safe_load(prepare.render(*ARGS))
    assert "traffic" not in service["spec"], "--first only: a first revision takes all traffic"
    revision = service["spec"]["template"]
    container = revision["spec"]["containers"][0]
    assert container["image"] == DIGEST
    assert container["args"][-4:] == ["--config", "/models/recognizer.json", "--model-dir", "/models/weights"]
    assert "nvidia.com/gpu" not in container["resources"]["limits"]
    assert container["startupProbe"]["httpGet"]["path"] == "/readyz"
    volume = revision["spec"]["volumes"][0]["csi"]["volumeAttributes"]
    assert volume["mountOptions"] == f"only-dir=models/speech/{SHA[:16]}"
    assert revision["metadata"]["labels"]["yip-model"] == SHA[:16]
    assert "allUsers" not in yaml.safe_dump(service)


@pytest.mark.parametrize(
    ("index", "value", "match"),
    [
        (0, "us-central1-docker.pkg.dev/young-illustrators-primer/yip/yip-asr:latest", "digest"),
        (1, "abc", "SHA256"),
        (4, "models/speech/latest", "package id"),
        (4, "models/speech/" + "b" * 16, "start of the config"),
    ],
)
def test_the_render_refuses_anything_mutable_or_mismatched(prepare, index, value, match):
    args = list(ARGS)
    args[index] = value
    with pytest.raises(ValueError, match=match):
        prepare.render(*args)


# -------------------------------------------------------------------------- build, logs, scripts


def test_cloud_build_builds_the_serving_image_and_imports_the_worker_before_pushing():
    build = yaml.safe_load((INFRA / "cloudbuild.yaml").read_text())
    assert "src/primer/speech/serve.Dockerfile" in build["steps"][0]["args"]
    assert "primer.speech.worker" in " ".join(build["steps"][1]["args"])
    assert build["images"] == ["${_IMAGE}"]


def test_the_metrics_and_alert_watch_yip_asr():
    for name in ("latency-metric.yaml", "runaway-metric.yaml"):
        metric = yaml.safe_load((INFRA / name).read_text())
        assert 'service_name="yip-asr"' in metric["filter"]
    alert = json.loads((INFRA / "error-alert.json").read_text())
    assert alert["enabled"] is True
    assert 'service_name=\\"yip-asr\\"' in json.dumps(alert)


@pytest.mark.parametrize("script", ["deploy.sh", "bootstrap-runtime.sh"])
def test_the_scripts_parse_and_are_executable(script):
    path = INFRA / script
    assert subprocess.run(["bash", "-n", str(path)], check=False).returncode == 0
    assert path.stat().st_mode & 0o111, f"{script} must be executable"


def test_deploy_never_moves_traffic_or_opens_the_service():
    text = (INFRA / "deploy.sh").read_text()
    assert "update-traffic" not in text, "promotion is a person's promote.sh"
    assert "allow-unauthenticated" not in text
    assert "--canary-of" in text and "SMOKE_RESULT" in text
