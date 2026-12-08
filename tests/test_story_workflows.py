"""The story workflows' promotion guard, run from the workflow file itself against a fake `gh`.

`story-deploy.yml`'s `promote` job reads the `yip-story` environment before anything else and stops
unless it has required reviewers (PR #121 review F3) and prevents self-review (#121-T2): DEPLOY.md and
ci.md promise that whoever triggered the run cannot approve it. The step's script is taken from the
YAML, so the test checks what CI runs, not a copy.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

WORKFLOW = Path(__file__).resolve().parents[1] / ".github" / "workflows" / "story-deploy.yml"
STEP = "Refuse unless yip-story has required reviewers and prevents self-review"

pytestmark = pytest.mark.skipif(sys.platform == "win32" or not (shutil.which("bash") and shutil.which("jq")),
                                reason="needs bash and jq, as on the GitHub runner")

# Prints $ENVIRONMENT_JSON for the environment call, and fails (as `gh api` does on a 404 or a bad token)
# when it is empty. Every call is logged.
FAKE_GH = """#!/usr/bin/env bash
echo "$*" >> "$GH_LOG"
[[ "$*" == "api repos/o/r/environments/yip-story" && -n "$ENVIRONMENT_JSON" ]] || { echo "gh: HTTP 404" >&2; exit 1; }
echo "$ENVIRONMENT_JSON"
"""  # noqa: E501

USERS = [{"type": "User", "reviewer": {"login": "DiyaKaswa11"}},
         {"type": "User", "reviewer": {"login": "keithfernandes12"}}]
BRANCHES = {"type": "branch_policy"}


def environment(reviewers: list | None = None, prevent_self_review: object = True) -> dict:
    """An environment as `GET /repos/{owner}/{repo}/environments/{name}` returns it."""
    rule: dict = {"type": "required_reviewers", "reviewers": USERS if reviewers is None else reviewers}
    if prevent_self_review is not None:
        rule["prevent_self_review"] = prevent_self_review
    return {"name": "yip-story", "protection_rules": [BRANCHES, rule]}


def step_script() -> str:
    jobs = yaml.safe_load(WORKFLOW.read_text())["jobs"]
    steps = jobs["promote"]["steps"]
    assert steps[0]["name"] == STEP, "the guard must be promote's first step, before any credential"
    return steps[0]["run"]


def run_guard(tmp_path: Path, env_json: dict | None) -> tuple[subprocess.CompletedProcess[str], list[str]]:
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    gh = bin_dir / "gh"
    gh.write_text(FAKE_GH)
    gh.chmod(0o755)
    log = tmp_path / "gh.log"
    log.touch()
    env = {**os.environ, "PATH": f"{bin_dir}{os.pathsep}{os.environ['PATH']}", "GH_LOG": str(log),
           "REPO": "o/r", "GH_TOKEN": "unused", "ENVIRONMENT_JSON": json.dumps(env_json) if env_json else ""}
    # The shell GitHub uses for `run:` on Linux.
    result = subprocess.run(["bash", "--noprofile", "--norc", "-eo", "pipefail", "-c", step_script()],
                            capture_output=True, text=True, env=env, check=False)
    calls = log.read_text().splitlines()
    assert calls == ["api repos/o/r/environments/yip-story"], "the fake gh was not the one called"
    return result, calls


def test_reviewers_and_self_review_prevented_lets_promotion_go_on(tmp_path):
    result, _ = run_guard(tmp_path, environment())
    assert result.returncode == 0, result.stdout + result.stderr
    assert "2 listed" in result.stdout and "prevents self-review" in result.stdout


@pytest.mark.parametrize("prevent", [False, None, "true"], ids=["off", "missing", "string-not-bool"])
def test_self_review_allowed_stops_promotion(tmp_path, prevent):
    """#121-T2: turning the flag off (or a response without it) stops promotion, reviewers or not."""
    result, _ = run_guard(tmp_path, environment(prevent_self_review=prevent))
    assert result.returncode == 1
    assert "does not prevent self-review" in result.stdout and "Nothing was promoted" in result.stdout


@pytest.mark.parametrize("env_json", [
    environment(reviewers=[]),
    {"name": "yip-story", "protection_rules": [BRANCHES]},
    {"name": "yip-story", "protection_rules": []},
    {"name": "yip-story"},
], ids=["no-reviewers", "no-reviewer-rule", "no-rules", "no-rules-key"])
def test_no_required_reviewers_stops_promotion(tmp_path, env_json):
    result, _ = run_guard(tmp_path, env_json)
    assert result.returncode == 1
    assert "no required reviewers" in result.stdout


def test_a_failed_environment_read_stops_promotion(tmp_path):
    result, _ = run_guard(tmp_path, None)
    assert result.returncode != 0
    assert "yip-story requires a reviewer" not in result.stdout


def test_the_record_emails_get_the_record_and_project_they_name():
    """#104-F17: notify's "NOT recorded" and "record NOT written" emails give commands for the real record,
    so notify refuses to send them without --record and --project. Every call in the monitor workflow
    passes both (the workflow-level env values), or the email step itself would fail."""
    monitor = WORKFLOW.with_name("story-monitor.yml")
    runs = [step.get("run", "") for job in yaml.safe_load(monitor.read_text())["jobs"].values()
            for step in job.get("steps", [])]
    calls = [" ".join(chunk.replace("\\\n", " ").split())
             for run in runs for chunk in run.split("python -m primer.story.notify ")[1:]
             if chunk.startswith(("unrecorded", "record-skipped"))]
    assert {c.split()[0] for c in calls} == {"unrecorded", "record-skipped"}
    for call in calls:
        assert '--record "$RECORD"' in call and '--project "$YIP_SHARED_PROJECT"' in call, call


def signed_in_as() -> dict[str, str]:
    """Job name -> the service account its google-github-actions/auth step uses, over both workflows."""
    accounts = {}
    for name in ("story-deploy.yml", "story-monitor.yml"):
        for job_name, job in yaml.safe_load(WORKFLOW.with_name(name).read_text())["jobs"].items():
            for step in job.get("steps", []):
                if str(step.get("uses", "")).startswith("google-github-actions/auth@"):
                    accounts[f"{name}:{job_name}"] = step["with"]["service_account"]
    return accounts


def test_only_deploy_and_promote_sign_in_as_the_account_that_moves_traffic():
    """#121-F7: drift, retrain and record run unattended (retrain for ~3 h on an unpinned install), so
    they sign in as yip-story-monitor, which cannot deploy or move traffic (setup_ci.sh, step 6)."""
    deployer = {job for job, sa in signed_in_as().items() if sa == "${{ vars.GCP_STORY_DEPLOYER_SA }}"}
    monitor = {job for job, sa in signed_in_as().items() if sa == "${{ vars.GCP_STORY_MONITOR_SA }}"}
    assert deployer == {"story-deploy.yml:deploy", "story-deploy.yml:promote"}
    assert monitor == {"story-monitor.yml:drift", "story-monitor.yml:retrain", "story-monitor.yml:record"}


def test_the_monitor_reads_the_record_with_the_helper_that_stops_on_a_failed_read():
    """#121-F10: a plain copy ending in `|| true` made a failed read look like "no record"."""
    text = WORKFLOW.with_name("story-monitor.yml").read_text()
    assert text.count('bash src/primer/story/deploy/read_record.sh "$RECORD" "$YIP_SHARED_PROJECT" '
                      "work/production.json") == 2
    assert "storage cp \"$RECORD\"" not in text


def test_the_retrain_grid_installs_the_story_images_pins():
    """#121-T4: the retrain job selects a configuration, so it must run the versions the images serve."""
    import re

    retrain = yaml.safe_load(WORKFLOW.with_name("story-monitor.yml").read_text())["jobs"]["retrain"]
    install = "\n".join(s.get("run", "") for s in retrain["steps"] if "pip install" in s.get("run", ""))
    assert 'pip install -c src/primer/story/constraints.txt -e ".[story]"' in install
    serve = (WORKFLOW.parents[2] / "src" / "primer" / "story" / "serve.Dockerfile").read_text()
    assert re.search(r'"torch==([^"]+)"', install).group(1) == re.search(r'"torch==([^"]+)"', serve).group(1)


def test_the_deploy_tests_run_what_the_image_ships_and_fail_on_a_skip():
    """Keith's review of 080dd69: `.[dev,story-serve]` without `story` skipped the transformers and mlflow
    tests and ran the rest on unpinned versions."""
    import re

    test = yaml.safe_load(WORKFLOW.read_text())["jobs"]["test"]
    runs = "\n".join(s.get("run", "") for s in test["steps"])
    assert 'pip install -c src/primer/story/constraints.txt -e ".[dev,story,story-serve]"' in runs
    serve = (WORKFLOW.parents[2] / "src" / "primer" / "story" / "serve.Dockerfile").read_text()
    assert re.search(r'"torch==([^"]+)"', runs).group(1) == re.search(r'"torch==([^"]+)"', serve).group(1)
    assert "pytest tests/story -q -rs" in runs and "skipped' \"$RUNNER_TEMP/pytest.log\"" in runs


def test_a_retrain_that_times_out_is_emailed():
    """Keith's review of 080dd69: a job that reaches timeout-minutes is cancelled, and `failure()` is
    false."""
    retrain = yaml.safe_load(WORKFLOW.with_name("story-monitor.yml").read_text())["jobs"]["retrain"]
    [step] = [s for s in retrain["steps"] if s.get("name") == "Email — retrain failed"]
    assert step["if"] == "failure() || cancelled()"
    assert "--verdict" not in step["run"], "a timeout can leave a truncated verdict.json"
