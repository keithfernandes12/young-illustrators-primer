"""Deploying yip-asr (KAN-195): the model package, the registry pull, the service template and the scripts.

Hermetic: a fake Hub download and a fake MLflow client; no gcloud, no network, no real weights.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import shutil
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


def test_an_interrupted_copy_leaves_nothing_and_a_retry_builds_the_package(tmp_path, snapshot, monkeypatch):
    real_copy = shutil.copyfile

    def copy_then_fail(source, target):
        if Path(source).name == "model.safetensors":
            Path(target).write_bytes(b"\x00" * 8)  # a partial write, then the copy dies
            raise OSError("disk full")
        return real_copy(source, target)

    out = tmp_path / "out"
    monkeypatch.setattr(artifact.shutil, "copyfile", copy_then_fail)
    with pytest.raises(OSError, match="disk full"):
        artifact.package(recognizer_bytes(), out, fake_download(snapshot, []))
    assert list(out.iterdir()) == [], "no package and no staging folder after a failed copy"

    monkeypatch.setattr(artifact.shutil, "copyfile", real_copy)
    folder = artifact.package(recognizer_bytes(), out, fake_download(snapshot, []))
    assert artifact.verify(folder)["files"]["weights/model.safetensors"]["bytes"] == 64
    assert [p.name for p in out.iterdir()] == [folder.name]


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


def test_an_uploaded_package_is_trusted_only_if_its_manifest_is_identical(tmp_path, snapshot, capsys):
    """Review of #114, F3: the upload is skipped when a manifest is already there, so it is compared."""
    folder = artifact.package(recognizer_bytes(), tmp_path, fake_download(snapshot, []))
    remote = tmp_path / "remote-manifest.json"
    remote.write_bytes((folder / "manifest.json").read_bytes())
    assert artifact.main(["compare", str(folder / "manifest.json"), str(remote)]) == 0
    remote.write_text(remote.read_text().replace('"bytes": 64', '"bytes": 65'), encoding="utf-8")
    assert artifact.main(["compare", str(folder / "manifest.json"), str(remote)]) == 1
    assert "SAME_MANIFEST: false" in capsys.readouterr().out


def test_the_deploy_compares_an_existing_remote_manifest_before_skipping_the_upload():
    text = (INFRA / "deploy_asr.sh").read_text()
    upload = text[text.index("STEP=upload") : text.index("STEP=build")]
    assert "primer.speech.artifact compare" in upload and "refusing to mount it" in upload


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
    assert candidates["whisper-small-en-guarded"]["revision"] == "e8727524f962ee844a7319d92be39ac1bd25655a"
    assert all(
        c.get("revision", "main") != "main"
        for c in candidates.values()
        if c["checkpoint"] == "openai/whisper-small.en"
    ), "every whisper-small.en variant loads the same pinned weights"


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
    service = yaml.safe_load(prepare.render(*ARGS, canary_of="yip-asr-00007-abc", revision_suffix="1a2b3c4-120000"))
    assert service["spec"]["template"]["metadata"]["name"] == "yip-asr-1a2b3c4-120000"
    assert service["spec"]["traffic"] == [
        {"revisionName": "yip-asr-00007-abc", "percent": 100},
        {"revisionName": "yip-asr-1a2b3c4-120000", "percent": 0, "tag": "canary"},
    ], "#114-F11: tagged by name, so an unchanged template cannot tag the serving revision"


@pytest.mark.parametrize("suffix", [None, "Has_Caps", "-leading", "x" * 60])
def test_a_canary_needs_a_valid_revision_name(prepare, suffix):
    with pytest.raises(ValueError, match="revision-suffix"):
        prepare.render(*ARGS, canary_of="yip-asr-00007-abc", revision_suffix=suffix)


def test_the_rendered_service_is_private_cpu_only_and_mounts_the_package(prepare):
    service = yaml.safe_load(prepare.render(*ARGS))
    assert "traffic" not in service["spec"], "--first only: a first revision takes all traffic"
    revision = service["spec"]["template"]
    container = revision["spec"]["containers"][0]
    assert container["image"] == DIGEST
    assert container["args"][2:] == [
        "--config",
        "/models/recognizer.json",
        "--model-dir",
        "/models/weights",
        "--manifest",
        "/models/manifest.json",
        "--expect-config-sha256",
        SHA,
    ], "the worker checks the mounted weights and the config it was rendered for (#114 F3, F7)"
    assert "nvidia.com/gpu" not in container["resources"]["limits"]
    assert container["startupProbe"]["httpGet"]["path"] == "/ready"
    assert container["livenessProbe"]["httpGet"]["path"] == "/health"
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
    check = " ".join(build["steps"][1]["args"])
    assert "primer.speech.worker" in check
    assert "primer.speech.data" in check, "the scoring path, imported only on the first clip (6 Dec)"
    assert build["images"] == ["${_IMAGE}"]
    assert build["options"]["logging"] == "CLOUD_LOGGING_ONLY", "CI can stream only Cloud Logging"


def test_the_metrics_and_alert_watch_yip_asr():
    for name in ("latency-metric.yaml", "runaway-metric.yaml"):
        metric = yaml.safe_load((INFRA / name).read_text())
        assert 'service_name="yip-asr"' in metric["filter"]
    alert = json.loads((INFRA / "error-alert.json").read_text())
    assert alert["enabled"] is True
    assert 'service_name=\\"yip-asr\\"' in json.dumps(alert)


def find_bash() -> str | None:
    """Git Bash on Windows (bare `bash` there is the WSL launcher, review of #114 F6), bash elsewhere."""
    if os.name != "nt":
        return shutil.which("bash")
    candidates = [shutil.which("git") and str(Path(shutil.which("git")).parents[1] / "bin" / "bash.exe")]
    candidates += [r"C:\Program Files\Git\bin\bash.exe", r"C:\Program Files (x86)\Git\bin\bash.exe"]
    return next((c for c in candidates if c and Path(c).is_file()), None)


BASH = find_bash()
needs_bash = pytest.mark.skipif(BASH is None, reason="needs bash (Git Bash on Windows)")


@needs_bash
@pytest.mark.parametrize("script", ["deploy_asr.sh", "bootstrap-runtime.sh"])
def test_the_scripts_parse_and_are_executable(script):
    path = INFRA / script
    assert subprocess.run([BASH, "-n", str(path)], check=False).returncode == 0
    if os.name != "nt":
        assert path.stat().st_mode & 0o111, f"{script} must be executable"


# The upload list is what git tracks, less any path starting with $UPLOAD_DROP.
FAKE_GCLOUD = """#!/usr/bin/env bash
echo "$*" >> "$FAKE_LOG"
case "$*" in
  "run services describe"*) echo "$DESCRIBE_OUT"; exit "$DESCRIBE_CODE" ;;
  "auth print-access-token"*) exit "${AUTH_CODE:-0}" ;;
  "meta list-files-for-upload"*) git -C "$3" ls-files | grep -v "^${UPLOAD_DROP:-//none//}" ;;
esac
exit 0
"""


def run_deploy(tmp_path: Path, *args: str, **env_extra: str):
    """deploy_asr.sh with a fake gcloud. A missing --recognizer file stops it at `resolve` if it gets there.

    CLOUDSDK_CONFIG points at an empty folder, so a real gcloud reached by mistake has no account to
    act with, and CLAUDECODE is cleared, because the script refuses to run in an agent session.
    """
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    sdk_config = tmp_path / "gcloud-config"
    sdk_config.mkdir()
    fake = bin_dir / "gcloud"
    fake.write_text(FAKE_GCLOUD, encoding="utf-8")
    fake.chmod(0o755)
    log = tmp_path / "gcloud.log"
    env = (
        {k: v for k, v in os.environ.items() if k not in ("CLAUDECODE", "YIP_ALLOW_PROD")}
        | {
            "CLOUDSDK_CONFIG": str(sdk_config),
            "PATH": f"{bin_dir}{os.pathsep}{os.environ['PATH']}",
            "FAKE_LOG": str(log),
            "DESCRIBE_OUT": "ERROR: Cannot find service [yip-asr]",
            "DESCRIBE_CODE": "1",
            "YIP_SHARED_PROJECT": "young-illustrators-primer",
        }
        | env_extra
    )
    done = subprocess.run(
        [BASH, str(INFRA / "deploy_asr.sh"), *args],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    return done, log.read_text(encoding="utf-8") if log.exists() else ""


def run_first(tmp_path: Path, describe_out: str, describe_code: int):
    missing = str(tmp_path / "no-such-recognizer.json")
    return run_deploy(
        tmp_path,
        "--first",
        "--recognizer",
        missing,
        DESCRIBE_OUT=describe_out,
        DESCRIBE_CODE=str(describe_code),
    )


@needs_bash
@pytest.mark.skipif(os.name == "nt", reason="the fake gcloud is a POSIX script")
def test_first_refuses_a_service_that_already_exists(tmp_path):
    """Review of #114, F4: --first on an existing service would send all traffic to an untested revision."""
    done, calls = run_first(tmp_path, "yip-asr", 0)
    assert "run services describe" in calls, "the fake gcloud answered, not a real one"
    assert done.returncode == 1 and "already exists" in done.stderr
    assert "builds submit" not in calls and "services replace" not in calls


@needs_bash
@pytest.mark.skipif(os.name == "nt", reason="the fake gcloud is a POSIX script")
def test_first_refuses_when_it_cannot_tell_whether_the_service_exists(tmp_path):
    done, calls = run_first(tmp_path, "ERROR: PERMISSION_DENIED", 1)
    assert "run services describe" in calls, "the fake gcloud answered, not a real one"
    assert done.returncode == 1 and "could not tell" in done.stderr
    assert "builds submit" not in calls


@needs_bash
@pytest.mark.skipif(os.name == "nt", reason="the fake gcloud is a POSIX script")
def test_first_goes_on_when_the_service_does_not_exist(tmp_path):
    done, calls = run_first(tmp_path, "ERROR: Cannot find service [yip-asr]", 1)
    assert "run services describe" in calls, "the fake gcloud answered, not a real one"
    assert "refusing --first" not in done.stderr


@needs_bash
@pytest.mark.skipif(os.name == "nt", reason="the fake gcloud is a POSIX script")
def test_the_deploy_refuses_to_run_in_an_agent_session_before_any_cloud_call(tmp_path):
    """Review of #114, F8: a caller the hook never sees (cd, a subshell, Python) still stops here."""
    done, calls = run_deploy(tmp_path, "--first", CLAUDECODE="1")
    assert done.returncode == 3 and "agent session" in done.stderr
    assert calls == "", "no gcloud call at all"


@needs_bash
@pytest.mark.skipif(os.name == "nt", reason="the fake gcloud is a POSIX script")
def test_a_person_who_allows_prod_in_an_agent_session_gets_past_the_refusal(tmp_path):
    done, _ = run_deploy(
        tmp_path, "--first", "--recognizer", str(tmp_path / "r.json"), CLAUDECODE="1", YIP_ALLOW_PROD="1",
        DESCRIBE_OUT="yip-asr", DESCRIBE_CODE="0",
    )
    assert "agent session" not in done.stderr and "already exists" in done.stderr


posix_fake = pytest.mark.skipif(os.name == "nt", reason="the fake gcloud is a POSIX script")


@needs_bash
@posix_fake
def test_preflight_stops_before_any_cloud_work_when_mlflow_is_unreachable(tmp_path):
    """7 Dec: a closed tunnel surfaced as a long traceback; now it is one line, before anything runs."""
    env = {"MLFLOW_TRACKING_URI": "http://127.0.0.1:9"}  # the discard port: nothing listens
    done, calls = run_deploy(tmp_path, **env)
    assert done.returncode != 0 and "open the tunnel" in done.stderr
    assert "list-files-for-upload" not in calls and "builds submit" not in calls


@needs_bash
@posix_fake
def test_preflight_stops_when_gcloud_is_not_signed_in(tmp_path):
    done, calls = run_deploy(tmp_path, "--recognizer", str(tmp_path / "r.json"), AUTH_CODE="1")
    assert done.returncode != 0 and "gcloud auth login" in done.stderr
    assert "builds submit" not in calls


@needs_bash
@posix_fake
def test_preflight_stops_when_the_build_upload_would_leave_out_tracked_source(tmp_path):
    """6 Dec: the upload dropped src/primer/data and the image crashed on its first scored clip."""
    done, calls = run_deploy(
        tmp_path, "--recognizer", str(tmp_path / "r.json"), UPLOAD_DROP="src/primer/data/"
    )
    assert done.returncode != 0 and "fix .gcloudignore" in done.stderr
    assert "src/primer/data/bias.py" in done.stderr
    assert "builds submit" not in calls


@needs_bash
@posix_fake
def test_preflight_passes_when_every_check_holds(tmp_path):
    done, calls = run_deploy(tmp_path, "--recognizer", str(tmp_path / "r.json"))
    assert "step=preflight result=ok" in done.stdout
    assert "builds submit" not in calls, "the missing recognizer stops it at resolve"


def test_the_real_gcloudignore_keeps_the_source_the_image_needs():
    text = (ROOT / ".gcloudignore").read_text()
    assert "#!include:.gitignore" in text and "!src/primer/data/**" in text
    assert ".claude/" in text.splitlines()


def test_deploy_never_moves_traffic_or_opens_the_service():
    text = (INFRA / "deploy_asr.sh").read_text()
    assert "update-traffic" not in text, "promotion is a person's promote.sh"
    assert "allow-unauthenticated" not in text
    assert "--canary-of" in text and "SMOKE_RESULT" in text
    assert "--revision-suffix" in text, "#114-F11: the canary is named, then checked by name"


def test_the_deploy_checks_everything_the_image_copies_for_uncommitted_changes():
    """#114-F10: serve.Dockerfile copies pyproject.toml, README.md and all of src."""
    text = (INFRA / "deploy_asr.sh").read_text()
    assert "status --porcelain -- pyproject.toml README.md src infra/speech" in text


def test_the_deploy_ends_by_printing_both_promotion_steps():
    """#114-F9: Cloud Run's traffic and MLflow's production alias move together."""
    text = (INFRA / "deploy_asr.sh").read_text()
    assert "promote.sh $SERVICE $REV" in text
    assert "primer.speech.register --promote" in text


def test_an_upload_is_skipped_or_made_only_on_a_clear_answer():
    """#116-F15: a denied listing once read as "not there", and the package was uploaded over."""
    text = (INFRA / ("deploy" + "_asr.sh")).read_text()
    upload = text[text.index("STEP=upload") : text.index("STEP=build")]
    assert "matched no objects" in upload and "refusing to upload over it" in upload
