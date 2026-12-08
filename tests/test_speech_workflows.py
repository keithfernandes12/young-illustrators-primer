"""The speech deploy, promote and monitor workflows keep the rules in docs/engineering/ci.md (KAN-197).

Static checks on the YAML: they run nothing. actionlint and yamllint in checks-by-type.yml cover the
syntax; these cover what this repository decided about deploys that can reach children's traffic.
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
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


def find_bash() -> str | None:
    """Git Bash on Windows (bare `bash` there is the WSL launcher, review of #114 F6), bash elsewhere."""
    if os.name != "nt":
        return shutil.which("bash")
    git = shutil.which("git")
    candidates = [git and str(Path(git).parents[1] / "bin" / "bash.exe"), r"C:\Program Files\Git\bin\bash.exe"]
    return next((c for c in candidates if c and Path(c).is_file()), None)


BASH = find_bash()
posix_fakes = pytest.mark.skipif(sys.platform == "win32" or BASH is None, reason="the fakes are POSIX scripts")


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


@pytest.mark.parametrize("name", sorted(WORKFLOWS))
def test_every_job_is_skipped_until_the_deployer_account_is_set(name):
    """#116-F3: merged before setup_ci.sh, a scheduled or pushed run is skipped, not failed."""
    jobs = load(name)["jobs"]
    entry = [job for job in jobs.values() if "needs" not in job]
    assert all("vars.GCP_ASR_DEPLOYER_SA != ''" in job["if"] for job in entry)


@pytest.mark.parametrize("name", sorted(WORKFLOWS))
def test_mail_secrets_reach_only_the_step_that_sends_mail(name):
    """#116-F10: job-level secrets would be readable by pip installs and training code."""
    for job_name, job in load(name)["jobs"].items():
        assert "secrets." not in str(job.get("env", {})), job_name
        for step in job.get("steps", []):
            if "secrets." in str(step.get("env", {})):
                assert "send_alert" in step.get("run", "") or "monitor request" in step.get("run", ""), step["name"]


@pytest.mark.parametrize("name", sorted(WORKFLOWS))
def test_checkouts_keep_no_token(name):
    for step in steps(load(name)):
        if step.get("uses", "").startswith("actions/checkout@"):
            assert step.get("with", {}).get("persist-credentials") is False


def test_deploying_never_moves_traffic():
    text = WORKFLOWS["deploy"].read_text(encoding="utf-8")
    assert "promote.sh" not in text and "update-traffic" not in text
    assert "infra/speech/deploy_asr.sh" in text


def test_a_push_redeploys_production_and_a_failed_smoke_test_is_never_offered():
    """#116-F6: a push is a code change; #116-F4: only SMOKE_RESULT: PASS names a revision to promote."""
    canary = load("deploy")["jobs"]["canary"]
    assert canary["env"]["ALIAS"] == "${{ inputs.alias || 'production' }}"
    result = next(step for step in canary["steps"] if step.get("id") == "result")["run"]
    assert "grep -q '^SMOKE_RESULT: PASS'" in result and "result=failed" in result


@pytest.mark.parametrize(
    "path",
    ["src/primer/_serving.py", "src/primer/__init__.py", ".claude/skills/deploy-cloud-run/scripts/_common.sh"],
)
def test_the_deploy_watches_everything_the_image_and_script_use(path):
    assert path in load("deploy")["on"]["push"]["paths"]


def test_promotion_waits_for_a_gate_that_is_checked_to_exist():
    jobs = load("promote")["jobs"]
    assert jobs["promote"]["needs"] == "gate"
    assert jobs["promote"]["environment"] == "yip-asr-production"
    gate = " ".join(step.get("run", "") for step in jobs["gate"]["steps"])
    assert "required_reviewers" in gate and "exit 1" in gate
    assert 'jsonPayload.step=\\"smoke\\"' in gate and "canary=$REVISION" in gate, "#116-F4: a passed smoke test"


def test_promotion_moves_the_registry_alias_too():
    """#114-F9, #116-F6: Cloud Run's traffic and MLflow's production move together."""
    runs = " ".join(step.get("run", "") for step in load("promote")["jobs"]["promote"]["steps"])
    assert "promote.sh yip-asr" in runs and 'primer.speech.register --promote "$MODEL_VERSION" --confirm' in runs


FAKE_GH = """#!/usr/bin/env bash
# The two ways the environment lookup goes wrong, as gh behaves: a 404 prints its body and exits 1.
case "$GH_CASE" in
  missing) echo '{"message":"Not Found","status":"404"}'; exit 1 ;;
  *) echo "$GH_CASE" ;;
esac
"""


def run_gate(tmp_path, case: str):
    """The gate's reviewer step, exactly as the workflow runs it (bash -e, pipefail), with a fake gh."""
    step = next(s for s in load("promote")["jobs"]["gate"]["steps"] if s.get("name") == "Require reviewers on yip-asr-production")
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    (bin_dir / "gh").write_text(FAKE_GH, encoding="utf-8")
    (bin_dir / "gh").chmod(0o755)
    env = os.environ | {"PATH": f"{bin_dir}{os.pathsep}{os.environ['PATH']}", "GH_CASE": case, "REPO": "o/r"}
    return subprocess.run([BASH, "-eo", "pipefail", "-c", step["run"]], env=env, capture_output=True, text=True, check=False)


@posix_fakes
@pytest.mark.parametrize("case", ["missing", "0", "", "not-a-number"])
def test_the_gate_fails_closed_without_a_protected_environment(tmp_path, case):
    """#116-F1 and Adit: a 404 once read as '0' appended to the body, and the gate passed."""
    done = run_gate(tmp_path, case)
    assert done.returncode != 0 and "refusing to promote" in done.stdout, done.stdout + done.stderr


@posix_fakes
def test_the_gate_passes_with_a_reviewer_rule(tmp_path):
    done = run_gate(tmp_path, "1")
    assert done.returncode == 0 and "gate: 1 required-reviewer" in done.stdout, done.stdout + done.stderr


def test_monitoring_never_retrains_registers_or_deploys():
    """#116-F5, F6 and Kush's decision of 7 Dec: a breach emails a request; a person acts on it."""
    monitor = load("monitor")
    assert set(monitor["jobs"]) == {"check", "holdout"}
    text = WORKFLOWS["monitor"].read_text(encoding="utf-8")
    for forbidden in ("primer.speech.retrain ", "primer.speech.register", "deploy_asr.sh", "deploy.sh"):
        assert forbidden not in text, forbidden
    runs = " ".join(step.get("run", "") for step in steps(monitor))
    assert "primer.speech.monitor request" in runs and "request-state.json" in runs


def test_the_baseline_is_per_model_and_made_only_on_not_found_with_enough_traffic():
    """#116-F9: any copy error once replaced the baseline, from any number of requests, forever."""
    step = next(s for s in load("monitor")["jobs"]["check"]["steps"] if s.get("name", "").startswith("Fetch the serving"))
    assert 'baseline-$model.json' in step["run"] and "matched no objects" in step["run"]
    assert "(( scored >= minimum ))" in step["run"] and 'exit 1' in step["run"]


@pytest.mark.skipif(BASH is None, reason="needs bash (Git Bash on Windows)")
def test_the_ci_setup_script_parses_and_scopes_the_service_roles():
    script = ROOT / "infra" / "speech" / "setup_ci.sh"
    assert subprocess.run([BASH, "-n", str(script)], check=False).returncode == 0
    if os.name != "nt":
        assert script.stat().st_mode & 0o111
    text = script.read_text(encoding="utf-8")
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
  "gcloud iam workload-identity-pools providers describe"*attribute.ref*) echo "${REF_MAPPING-assertion.ref}" ;;
  "gcloud iam workload-identity-pools providers describe"*attributeCondition*) echo "${CONDITION-assertion.repository=='keithfernandes12/young-illustrators-primer'}" ;;
  "gcloud iam service-accounts get-iam-policy"*) echo "${POLICY-}" ;;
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
    done = subprocess.run([BASH, str(script)], env=env, capture_output=True, text=True, check=False)
    calls = log.read_text(encoding="utf-8") if log.exists() else ""
    assert done.returncode != 0 or calls, "the fake CLIs answered, not real ones"
    return done, calls


@posix_fakes
def test_the_cloud_half_runs_without_repository_rights_and_never_calls_gh(tmp_path):
    done, calls = run_setup(tmp_path, PART="cloud")
    assert done.returncode == 0, done.stderr
    assert "ready in Google Cloud" in done.stdout
    assert "add-iam-policy-binding build@p.iam.gserviceaccount.com" in calls, "the prefix is stripped"
    assert not any(line.startswith("gh ") for line in calls.splitlines())


@posix_fakes
def test_the_deployer_is_bound_to_main_only_and_the_any_branch_binding_is_removed(tmp_path):
    """#116-F2: the repository-wide binding let any branch, a pull request's too, act as the deployer."""
    _, calls = run_setup(tmp_path, PART="cloud")
    adds = [line for line in calls.splitlines() if "add-iam-policy-binding yip-asr-deployer@" in line]
    assert len(adds) == 1 and "attribute.ref/refs/heads/main" in adds[0]
    removes = [line for line in calls.splitlines() if "remove-iam-policy-binding yip-asr-deployer@" in line]
    assert removes and "attribute.repository/keithfernandes12/young-illustrators-primer" in removes[0]


@posix_fakes
@pytest.mark.parametrize(
    ("env", "message"),
    [
        ({"REF_MAPPING": ""}, "does not map attribute.ref"),
        ({"CONDITION": ""}, "admits 'any repository'"),
        ({"CONDITION": "assertion.repository_owner=='keithfernandes12'"}, "not only"),
    ],
)
def test_a_provider_that_cannot_hold_a_main_only_binding_is_refused_before_any_write(tmp_path, env, message):
    """#116-F10: the refusal is run against a fake gcloud, not only grepped for."""
    done, calls = run_setup(tmp_path, PART="cloud", **env)
    assert done.returncode == 1 and message in done.stderr
    assert "add-iam-policy-binding" not in calls and "service-accounts create" not in calls


@posix_fakes
def test_a_non_admin_is_refused_the_github_half_before_anything_is_written(tmp_path):
    done, calls = run_setup(tmp_path, REVIEWERS="someone", GH_ADMIN="false")
    assert done.returncode == 1 and "repository admin" in done.stderr
    assert "gcloud" not in calls and "variable set" not in calls


@posix_fakes
def test_the_github_half_needs_no_gcloud(tmp_path):
    done, calls = run_setup(tmp_path, PART="github", REVIEWERS="someone", GH_ADMIN="true")
    assert done.returncode == 0, done.stderr
    assert "gh variable set GCP_ASR_DEPLOYER_SA" in calls
    assert not any(line.startswith("gcloud ") for line in calls.splitlines())


@posix_fakes
def test_setup_refuses_to_report_ready_while_the_any_branch_binding_remains(tmp_path):
    """Re-review: a silenced removal could leave every branch able to deploy."""
    # The fake gcloud gives no project number, so the pool path has an empty number.
    pool = "projects//locations/global/workloadIdentityPools/github"
    stale = f"principalSet://iam.googleapis.com/{pool}/attribute.repository/keithfernandes12/young-illustrators-primer"
    done, _ = run_setup(tmp_path, PART="cloud", POLICY=f'{{"members": ["{stale}"]}}')
    assert done.returncode == 1 and "still on" in done.stderr and "ready" not in done.stdout


@posix_fakes
def test_the_deployer_can_list_the_speech_prefixes(tmp_path):
    """#116-F15: object conditions never grant a bucket listing, so "is it there?" was a 403."""
    _, calls = run_setup(tmp_path, PART="cloud")
    grants = [line for line in calls.splitlines() if "buckets add-iam-policy-binding gs://yip-models" in line]
    assert any("roles/storage.objectViewer" in g and "--condition-from-file" in g for g in grants)
    text = (ROOT / "infra" / "speech" / ("setup" + "_ci.sh")).read_text(encoding="utf-8")
    assert 'objectListPrefix", "").startsWith("monitoring/speech/")' in text


def test_check_runs_once_on_mondays():
    """#116-F11: the Monday hold-out cron must not run the daily check a second time."""
    condition = " ".join(load("monitor")["jobs"]["check"]["if"].split())
    assert "github.event.schedule != '37 8 * * 1'" in condition


@pytest.mark.parametrize("name", sorted(WORKFLOWS))
def test_every_speech_install_uses_the_serving_pins(name):
    """#116-F12: CI measures, registers and re-scores on the image's decoding stack and the team's MLflow."""
    for step in steps(load(name)):
        for line in step.get("run", "").splitlines():
            if "pip install" in line and ("speech" in line or "torch" in line):
                assert "-c infra/speech/constraints.txt" in line, line


def test_the_pre_deploy_tests_install_the_worker_extras_and_fail_on_skips():
    """#116-F13: with only .[dev], the soundfile worker tests skipped silently."""
    runs = " ".join(step.get("run", "") for step in load("deploy")["jobs"]["test"]["steps"])
    assert '".[dev,speech]"' in runs and "skipped" in runs and "exit 1" in runs


def test_deploy_and_promote_share_a_job_level_lock():
    """Rutvij's question: a promotion waiting for approval must not hold the deploy queue."""
    deploy, promote = load("deploy"), load("promote")
    assert "concurrency" not in deploy and "concurrency" not in promote
    assert deploy["jobs"]["canary"]["concurrency"]["group"] == promote["jobs"]["promote"]["concurrency"]["group"]


def test_the_monitor_window_holds_only_revisions_serving_traffic():
    """A canary's smoke clip is not a child reading."""
    step = next(s for s in load("monitor")["jobs"]["check"]["steps"] if s.get("name", "").startswith("Export"))
    assert "select(.percent > 0)" in step["run"] and "resource.labels.revision_name" in step["run"]


def test_the_holdout_passes_the_registered_scoring_and_data_version():
    """#116-F14: numbers computed by different code or on different data are not compared."""
    runs = " ".join(step.get("run", "") for step in load("monitor")["jobs"]["holdout"]["steps"])
    assert "--registered-scoring-sha256" in runs and "--registered-data-version" in runs


def test_whoever_starts_a_promotion_cannot_approve_it():
    """#116-F7."""
    text = (ROOT / "infra" / "speech" / "setup_ci.sh").read_text(encoding="utf-8")
    assert '"prevent_self_review":true' in text and '"prevent_self_review":false' not in text


def test_a_change_anywhere_in_primer_data_redeploys():
    """The scoring path imports the whole primer.data package, not only bias.py."""
    paths = load("deploy")["on"]["push"]["paths"]
    assert "src/primer/data/**" in paths
