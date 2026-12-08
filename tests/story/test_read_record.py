"""`deploy/read_record.sh` and `deploy.sh`'s use of it, against a fake `gcloud`: no cloud.

A missing production record is normal until the first retrained choice is promoted; a record that
cannot be read is not, and must stop the caller instead of reading as "none" (PR #104 review F26).
"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import pytest
from test_setup_ci import BASH

pytestmark = pytest.mark.skipif(BASH is None, reason="needs bash")

ROOT = Path(__file__).resolve().parents[2]
DEPLOY = ROOT / "src" / "primer" / "story" / "deploy"
RECORD = "gs://yip-models/models/story/production.json"
CHOICE = {"model": "Qwen/Qwen2.5-0.5B-Instruct", "temperature": 0.3, "max_new_tokens": 400,
          "label": "retrained: best available, demo only, not gate-passing"}

# DESCRIBE is "ok", "404" or "403"; CP_FAILS makes the copy fail. Every call is logged.
FAKE_GCLOUD = """#!/usr/bin/env bash
echo "$*" >> "$GCLOUD_LOG"
case "$*" in
  "storage objects describe"*)
    case "$DESCRIBE" in
      ok) exit 0 ;;
      404) echo "ERROR: (gcloud.storage.objects.describe) gs://yip-models/models%2Fstory%2Fproduction.json not found: 404." >&2; exit 1 ;;
      project) echo "ERROR: (gcloud.storage.objects.describe) The project young-illustrators-primer was not found or you lack access." >&2; exit 1 ;;
      creds) echo "ERROR: (gcloud.auth) Your default credentials were not found." >&2; exit 1 ;;
      *) echo "ERROR: (gcloud.storage.objects.describe) HTTPError 403: does not have storage.objects.get access" >&2; exit 1 ;;
    esac ;;
  "storage cp"*)
    [[ -n "${CP_FAILS:-}" ]] && exit 1
    printf '%s' "$RECORD_BODY" > "$4"; exit 0 ;;
  "builds submit"*|"run deploy"*|"run services update"*) echo "MUST NOT RUN" >&2; exit 0 ;;
esac
exit 0
"""  # noqa: E501


def fake_env(tmp_path: Path, describe: str, cp_fails: bool = False) -> tuple[dict[str, str], Path]:
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    gcloud = bin_dir / "gcloud"
    gcloud.write_bytes(FAKE_GCLOUD.encode())
    gcloud.chmod(0o755)
    log = tmp_path / "gcloud.log"
    log.touch()
    env = {"PATH": f"{bin_dir}:/usr/bin:/bin:/usr/local/bin:/opt/homebrew/bin", "GCLOUD_LOG": str(log),
           "DESCRIBE": describe, "RECORD_BODY": json.dumps(CHOICE), "HOME": str(tmp_path),
           "YIP_SHARED_PROJECT": "young-illustrators-primer"}
    if cp_fails:
        env["CP_FAILS"] = "1"
    return env, log


def read(
    tmp_path: Path, describe: str, cp_fails: bool = False
) -> tuple[subprocess.CompletedProcess[str], Path]:
    env, _ = fake_env(tmp_path, describe, cp_fails)
    out = tmp_path / "record.json"
    out.write_text("stale")  # a leftover from an earlier run must not survive as the answer
    result = subprocess.run(
        [BASH, str(DEPLOY / "read_record.sh"), RECORD, "young-illustrators-primer", str(out)],
        capture_output=True,
        text=True,
        env=env,
        timeout=60,
        check=False,
    )
    return result, out


def test_a_record_is_copied_and_named_as_the_source(tmp_path):
    result, out = read(tmp_path, "ok")
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "RECORD_SOURCE: record"
    assert json.loads(out.read_text()) == CHOICE


def test_no_record_yet_is_none_and_leaves_no_file(tmp_path):
    result, out = read(tmp_path, "404")
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "RECORD_SOURCE: none"
    assert not out.exists()


@pytest.mark.parametrize(
    ("describe", "cp_fails"), [("403", False), ("creds", False), ("project", False), ("ok", True)]
)
def test_a_record_that_cannot_be_read_stops_the_caller(tmp_path, describe, cp_fails):
    result, out = read(tmp_path, describe, cp_fails)
    assert result.returncode == 1
    assert "RECORD_SOURCE" not in result.stdout
    assert not out.exists()


def run_bootstrap(tmp_path: Path, describe: str) -> tuple[subprocess.CompletedProcess[str], str]:
    """deploy.sh --print-bootstrap prints the serving choice without building or deploying anything."""
    env, log = fake_env(tmp_path, describe)
    result = subprocess.run([BASH, str(DEPLOY / "deploy.sh"), "--print-bootstrap", "IMAGE"], cwd=ROOT,
                            capture_output=True, text=True, env=env, timeout=60, check=False)
    return result, log.read_text()


def test_deploy_serves_the_recorded_choice(tmp_path):
    result, _ = run_bootstrap(tmp_path, "ok")
    assert result.returncode == 0, result.stderr
    assert (
        "STORY_MODEL=Qwen/Qwen2.5-0.5B-Instruct" in result.stdout and "STORY_TEMPERATURE=0.3" in result.stdout
    )


def test_deploy_without_a_record_serves_the_config_choice(tmp_path):
    result, _ = run_bootstrap(tmp_path, "404")
    assert result.returncode == 0, result.stderr
    assert "STORY_MODEL=" not in result.stdout  # serve.py falls back to story_serve.yaml


def test_deploy_stops_when_the_record_cannot_be_read(tmp_path):
    """F26: before, a failed read looked like no record and the original choice was deployed."""
    result, calls = run_bootstrap(tmp_path, "403")
    assert result.returncode == 1
    assert "gcloud run deploy" not in result.stdout
    assert "could not be read" in result.stdout
    assert "builds submit" not in calls and "run deploy" not in calls


def test_the_canary_status_line_names_where_the_choice_came_from():
    text = (DEPLOY / "deploy.sh").read_text(encoding="utf-8")
    assert 'status "canary start image=$IMAGE choice_from=$CHOICE_SOURCE' in text
    assert text.index("load_choice\n") < text.index('[[ -z "$IMAGE" ]] && build'), "read before the build"


@pytest.mark.parametrize("argv", [["--image", "IMAGE"], []])
def test_a_deploy_stops_before_building_or_deploying_when_the_record_cannot_be_read(tmp_path, argv):
    """F26 in the modes CI uses: plain `deploy.sh` (story-deploy.yml) and `--image`."""
    env, log = fake_env(tmp_path, "403")
    result = subprocess.run([BASH, str(DEPLOY / "deploy.sh"), *argv], cwd=ROOT, capture_output=True,
                            text=True, env=env, timeout=60, check=False)
    calls = log.read_text()
    assert result.returncode == 1, result.stdout + result.stderr
    assert "could not be read" in result.stdout
    assert "storage objects describe" in calls
    assert "builds submit" not in calls and "run deploy" not in calls and "run services update" not in calls


def test_a_choice_given_in_the_environment_does_not_read_the_record(tmp_path):
    env, log = fake_env(tmp_path, "403")
    env["STORY_MODEL"] = "Qwen/Qwen2.5-1.5B-Instruct"
    result = subprocess.run([BASH, str(DEPLOY / "deploy.sh"), "--print-bootstrap", "IMAGE"], cwd=ROOT,
                            capture_output=True, text=True, env=env, timeout=60, check=False)
    assert result.returncode == 0, result.stderr
    assert "STORY_MODEL=Qwen/Qwen2.5-1.5B-Instruct" in result.stdout
    assert "storage objects describe" not in log.read_text()
