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


@pytest.mark.parametrize(
    "missing",
    [
        "base/tokenizer/tokenizer_config.json",
        "base/tokenizer/special_tokens_map.json",
        "base/feature_extractor/preprocessor_config.json",
    ],
)
def test_a_snapshot_without_the_tokenizer_or_feature_extractor_config_is_not_packaged(tmp_path, missing):
    """Without tokenizer_config.json, CLIP's 77-token limit is lost and every page fails after ready."""
    from primer.illustration.artifact import REQUIRED_FILES, package

    def downloaded(repo, revision, patterns, target):
        prefix = "controlnet" if "control" in repo else "base"
        for file in REQUIRED_FILES:
            if file.startswith(prefix + "/") and file != missing:
                path = target / file.split("/", 1)[1]
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text("{}")

    with pytest.raises(FileNotFoundError, match=missing):
        package(tmp_path / "out", downloaded)


def _fake_mlflow(monkeypatch, tmp_path, *, tags=None, run_id="run-1", exists=False):
    """`mlflow` and `mlflow.tracking` stand-ins: a client serving the committed config, and a recorder."""
    import sys
    import types

    _, good_tags, metrics = evidence()
    calls: list = []
    config = tmp_path / "downloaded" / "illustration.yaml"
    config.parent.mkdir(parents=True, exist_ok=True)
    config.write_bytes(CONFIG_PATH.read_bytes())

    class Client:
        def __init__(self) -> None:
            calls.append(("client",))

        def get_run(self, rid):
            data = types.SimpleNamespace(tags=good_tags if tags is None else tags, metrics=metrics)
            info = types.SimpleNamespace(artifact_uri=f"mlflow-artifacts:/1/{rid}/artifacts")
            return types.SimpleNamespace(data=data, info=info)

        def create_registered_model(self, name):
            calls.append(("create_model", name))
            if exists:
                raise RegistryError("RESOURCE_ALREADY_EXISTS")

        def create_model_version(self, name, source, run_id):
            calls.append(("register", source, name))
            return types.SimpleNamespace(version="7")

        def download_artifacts(self, rid, path):
            calls.append(("download", rid, path))
            return str(config)

        def get_model_version(self, name, number):
            return types.SimpleNamespace(run_id=run_id)

        def set_registered_model_alias(self, name, alias, number):
            calls.append(("alias", name, alias, number))

    class RegistryError(Exception):
        def __init__(self, error_code):
            super().__init__(error_code)
            self.error_code = error_code

    def register_model(uri, name):
        # The shared server is MLflow 2.17: with the 3.18 client, register_model on a runs:/ file URI
        # needs the 3.x logged-model API, which that server lacks (KAN-200).
        raise AssertionError("register_model needs the 3.x logged-model API, which the 2.17 server lacks")

    mlflow = types.ModuleType("mlflow")
    mlflow.register_model = register_model
    tracking = types.ModuleType("mlflow.tracking")
    tracking.MlflowClient = Client
    exceptions = types.ModuleType("mlflow.exceptions")
    exceptions.MlflowException = RegistryError
    mlflow.tracking, mlflow.exceptions = tracking, exceptions
    monkeypatch.setitem(sys.modules, "mlflow", mlflow)
    monkeypatch.setitem(sys.modules, "mlflow.tracking", tracking)
    monkeypatch.setitem(sys.modules, "mlflow.exceptions", exceptions)
    return calls


@pytest.mark.parametrize("alias", ["production", "rollback"])
def test_moving_production_or_rollback_needs_a_persons_confirm(monkeypatch, tmp_path, alias):
    from primer.illustration.register import main

    calls = _fake_mlflow(monkeypatch, tmp_path)
    with pytest.raises(SystemExit) as refused:
        main(["--run-id", "run-1", "--min-consistency", "0.85", "--alias", alias])

    assert refused.value.code == 2
    assert calls == [], "refused before any MLflow client was made"


def test_registration_refuses_evidence_for_another_config_before_registering(monkeypatch, tmp_path):
    from primer.illustration.register import main

    _, tags, _ = evidence()
    calls = _fake_mlflow(monkeypatch, tmp_path, tags={**tags, "model_config_sha256": "another"})
    with pytest.raises(SystemExit) as refused:
        main(["--run-id", "run-1", "--min-consistency", "0.85"])

    assert refused.value.code == 1
    assert not [call for call in calls if call[0] in ("register", "alias")]


def test_registration_registers_the_config_and_moves_the_alias(monkeypatch, tmp_path):
    from primer.illustration.register import MODEL_NAME, main

    calls = _fake_mlflow(monkeypatch, tmp_path)
    assert main(["--run-id", "run-1", "--min-consistency", "0.85", "--alias", "production", "--confirm"]) == 0

    assert ("register", "mlflow-artifacts:/1/run-1/artifacts/illustration.yaml", MODEL_NAME) in calls
    assert calls[-1] == ("alias", MODEL_NAME, "production", "7")


def test_registration_adds_a_version_when_the_model_already_exists(monkeypatch, tmp_path):
    """KAN-200: a second registration finds the model there and still creates the next version."""
    from primer.illustration.register import MODEL_NAME, main

    calls = _fake_mlflow(monkeypatch, tmp_path, exists=True)
    assert main(["--run-id", "run-1", "--min-consistency", "0.85"]) == 0
    assert ("create_model", MODEL_NAME) in calls
    assert ("register", "mlflow-artifacts:/1/run-1/artifacts/illustration.yaml", MODEL_NAME) in calls
    assert calls[-1] == ("alias", MODEL_NAME, "candidate", "7")


def test_resolving_a_registry_version_writes_its_verified_config_once(monkeypatch, tmp_path):
    from primer.illustration.registry import main

    _fake_mlflow(monkeypatch, tmp_path)
    out = tmp_path / "release.yaml"
    args = ["--version", "7", "--sha256", ModelVersion.from_yaml().config_sha256, "--out", str(out)]

    assert main(args) == 0
    assert out.read_bytes() == CONFIG_PATH.read_bytes()
    with pytest.raises(FileExistsError):
        main(args)  # a selected release config is never replaced
    with pytest.raises(ValueError, match="hash"):
        main([*args[:3], "different", "--out", str(tmp_path / "other.yaml")])


def test_a_registry_version_without_its_evaluation_run_is_refused(monkeypatch, tmp_path):
    from primer.illustration.registry import main

    _fake_mlflow(monkeypatch, tmp_path, run_id="")
    out = tmp_path / "release.yaml"
    with pytest.raises(SystemExit) as refused:
        main(["--version", "7", "--sha256", ModelVersion.from_yaml().config_sha256, "--out", str(out)])

    assert refused.value.code == 2
    assert not out.exists()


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


def test_an_instance_without_its_gpu_fails_before_hashing_the_weights(tmp_path, monkeypatch):
    """Hashing reads every weight file (about 2.8 GB); a GPU-less instance must not read them first."""
    from primer.illustration import artifact
    from primer.illustration.model import IllustratorModel
    from primer.illustration.worker import Worker, hash_checked

    order = []

    def opened(folder, *, check_hashes):
        order.append("hash")

    def no_gpu() -> None:
        order.append("device")
        raise RuntimeError("a CUDA GPU is required, and the device is 'cpu'")

    monkeypatch.setattr(artifact, "open_model", opened)
    logs: list[dict] = []
    worker = Worker(
        IllustratorModel(tmp_path / "pages", pipeline=lambda request: None),
        ModelVersion.from_yaml(),
        hash_checked(tmp_path, lambda: order.append("load"), no_gpu),
        log=logs.append,
    )
    worker.load()

    assert order == ["device"], "the weights were read before the device was checked"
    assert worker.state == "failed"


def test_the_worker_checks_the_gpu_before_hashing_a_weights_package(tmp_path, monkeypatch):
    """`main()` wires the pipeline's own device check in ahead of the hash pass."""
    from primer.illustration import artifact
    from primer.illustration import worker as worker_module
    from primer.illustration.model import DiffusersPipeline
    from primer.illustration.worker import Worker

    order: list = []

    def opened(folder, *, check_hashes):
        order.append(("hash", check_hashes))
        return None, ModelVersion.from_yaml()

    monkeypatch.setattr(artifact, "open_model", opened)
    monkeypatch.setattr(DiffusersPipeline, "check_device", lambda self: order.append("device"))
    monkeypatch.setattr(DiffusersPipeline, "load", lambda self: order.append("load"))
    built: list[Worker] = []

    class Server:
        def serve_forever(self) -> None:
            pass

        def server_close(self) -> None:
            pass

    def fake_make_server(worker, host, port, **kwargs):
        built.append(worker)
        return Server()

    monkeypatch.setattr(worker_module, "make_server", fake_make_server)
    monkeypatch.setattr(Worker, "start", lambda self: None)
    worker_module.main(["--output-uri", str(tmp_path / "pages"), "--weights-dir", str(tmp_path)])
    assert order == [("hash", False)], "before serving: only the cheap size and config checks"

    order.clear()
    built[-1].load()

    assert order == ["device", ("hash", True), "load"]
