"""The speech deploy, promote and monitor workflows keep the rules in docs/engineering/ci.md (KAN-197).

Static checks on the YAML: they run nothing. actionlint and yamllint in checks-by-type.yml cover the
syntax; these cover what this repository decided about deploys that can reach children's traffic.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
WORKFLOWS = {
    name: ROOT / ".github" / "workflows" / f"speech-{name}.yml" for name in ("deploy", "promote", "monitor")
}


def load(name: str) -> dict:
    data = yaml.safe_load(WORKFLOWS[name].read_text(encoding="utf-8"))
    # PyYAML reads the bare key `on` as True.
    data["on"] = data.pop(True, data.get("on"))
    return data


def steps(workflow: dict):
    for job in workflow["jobs"].values():
        yield from job.get("steps", [])


@pytest.mark.parametrize("name", sorted(WORKFLOWS))
def test_every_job_has_a_timeout_and_the_workflow_reads_only(name):
    workflow = load(name)
    assert workflow["permissions"] == {"contents": "read"}
    for job_name, job in workflow["jobs"].items():
        assert "timeout-minutes" in job, f"{name}:{job_name}"


@pytest.mark.parametrize("name", sorted(WORKFLOWS))
def test_every_action_is_pinned_to_a_commit(name):
    for step in steps(load(name)):
        if "uses" in step:
            assert re.fullmatch(r"[\w.-]+/[\w.-]+@[0-9a-f]{40}", step["uses"]), step["uses"]


@pytest.mark.parametrize("name", sorted(WORKFLOWS))
def test_event_data_reaches_scripts_only_through_env(name):
    """A dispatch input or event field written into `run:` would be executed as shell."""
    for step in steps(load(name)):
        assert not re.search(r"\$\{\{\s*(inputs|github\.event)\.", step.get("run", "")), step.get("name")


@pytest.mark.parametrize("name", sorted(WORKFLOWS))
def test_every_job_runs_only_from_main(name):
    """A manual run can pick any branch; only main has been reviewed."""
    jobs = load(name)["jobs"]
    entry = [job for job in jobs.values() if "needs" not in job]
    assert entry and all("github.ref == 'refs/heads/main'" in job["if"] for job in entry)


def test_deploying_never_moves_traffic():
    text = WORKFLOWS["deploy"].read_text(encoding="utf-8")
    assert "promote.sh" not in text and "update-traffic" not in text
    assert "infra/speech/deploy.sh" in text


def test_promotion_waits_for_a_gate_that_is_checked_to_exist():
    jobs = load("promote")["jobs"]
    assert jobs["promote"]["needs"] == "gate"
    assert jobs["promote"]["environment"] == "yip-asr-production"
    gate = " ".join(step.get("run", "") for step in jobs["gate"]["steps"])
    assert "required_reviewers" in gate and "exit 1" in gate


def test_retraining_runs_on_either_breach_even_when_the_holdout_was_skipped():
    retrain = load("monitor")["jobs"]["retrain"]
    assert set(retrain["needs"]) == {"check", "holdout"}
    condition = " ".join(retrain["if"].split())
    assert condition.startswith("always()")
    assert "needs.check.outputs.retrain == 'true'" in condition
    assert "needs.holdout.outputs.retrain == 'true'" in condition


def test_the_ci_setup_script_parses_and_refuses_a_pool_without_the_repository_mapping():
    import subprocess

    script = ROOT / "infra" / "speech" / "setup_ci.sh"
    assert subprocess.run(["bash", "-n", str(script)], check=False).returncode == 0
    assert script.stat().st_mode & 0o111
    text = script.read_text(encoding="utf-8")
    assert "attribute.repository" in text and "refusing" in text
    assert "roles/run.developer" in text and "add-iam-policy-binding yip-asr" in text, (
        "scoped to the one service"
    )


def test_the_ci_account_can_submit_a_build_without_project_wide_storage_or_viewer():
    """Cloud Build stages the source in <project>_cloudbuild and runs as the default build account;
    a person's admin rights hid both on the first deploys (6-7 Dec 2026)."""
    text = (ROOT / "infra" / "speech" / "setup_ci.sh").read_text(encoding="utf-8")
    assert '"gs://${PROJECT}_cloudbuild"' in text
    assert "builds get-default-service-account" in text and "roles/iam.serviceAccountUser" in text
    assert "roles/serviceusage.serviceUsageConsumer" in text, "a federated identity needs it to call APIs"


FAKE_CLI = """#!/usr/bin/env bash
echo "$(basename "$0") $*" >> "$FAKE_LOG"
case "$(basename "$0") $*" in
  "gcloud iam workload-identity-pools providers describe"*) echo assertion.repository ;;
  "gcloud builds get-default-service-account"*) echo "projects/p/serviceAccounts/build@p.iam.gserviceaccount.com" ;;
  "gh api repos/"*"--jq .permissions.admin"*) echo "$GH_ADMIN" ;;
esac
exit 0
"""


def run_setup(tmp_path, **env_extra):
    import os
    import subprocess

    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    for name in ("gcloud", "gh"):
        (bin_dir / name).write_text(FAKE_CLI, encoding="utf-8")
        (bin_dir / name).chmod(0o755)
    log = tmp_path / "calls.log"
    env = (
        os.environ | {"PATH": f"{bin_dir}{os.pathsep}{os.environ['PATH']}", "FAKE_LOG": str(log)} | env_extra
    )
    script = ROOT / "infra" / "speech" / "setup_ci.sh"
    done = subprocess.run(["bash", str(script)], env=env, capture_output=True, text=True, check=False)
    return done, log.read_text(encoding="utf-8") if log.exists() else ""


@pytest.mark.skipif(sys.platform == "win32", reason="the fakes are POSIX scripts")
def test_the_cloud_half_runs_without_repository_rights_and_never_calls_gh(tmp_path):
    done, calls = run_setup(tmp_path, PART="cloud")
    assert done.returncode == 0, done.stderr
    assert "ready in Google Cloud" in done.stdout
    assert "add-iam-policy-binding build@p.iam.gserviceaccount.com" in calls, "the prefix is stripped"
    assert not any(line.startswith("gh ") for line in calls.splitlines())


@pytest.mark.skipif(sys.platform == "win32", reason="the fakes are POSIX scripts")
def test_a_non_admin_is_refused_the_github_half_before_anything_is_written(tmp_path):
    done, calls = run_setup(tmp_path, REVIEWERS="someone", GH_ADMIN="false")
    assert done.returncode == 1 and "repository admin" in done.stderr
    assert "gcloud" not in calls and "variable set" not in calls


@pytest.mark.skipif(sys.platform == "win32", reason="the fakes are POSIX scripts")
def test_the_github_half_needs_no_gcloud(tmp_path):
    done, calls = run_setup(tmp_path, PART="github", REVIEWERS="someone", GH_ADMIN="true")
    assert done.returncode == 0, done.stderr
    assert "gh variable set GCP_ASR_DEPLOYER_SA" in calls
    assert not any(line.startswith("gcloud ") for line in calls.splitlines())


def test_a_change_anywhere_in_primer_data_redeploys():
    """The scoring path imports the whole primer.data package, not only bias.py."""
    paths = load("deploy")["on"]["push"]["paths"]
    assert "src/primer/data/**" in paths
