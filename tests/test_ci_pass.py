"""ci-pass, the one required check: scripts/ci_pass.py's verdict and how ci.yml wires it (ci-hardening S2)."""

import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
WORKFLOWS = ROOT / ".github" / "workflows"
SCRIPT = ROOT / "scripts" / "ci_pass.py"

spec = importlib.util.spec_from_file_location("ci_pass", SCRIPT)
ci_pass = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ci_pass)


def _workflow(name):
    return yaml.safe_load((WORKFLOWS / name).read_text(encoding="utf-8"))


def _triggers(workflow):
    # PyYAML reads the bare key `on` as the boolean True.
    on = workflow.get("on", workflow.get(True))
    return on if isinstance(on, dict) else {key: None for key in ([on] if isinstance(on, str) else on)}


def _needs(**results):
    return {job: {"result": result, "outputs": {}} for job, result in results.items()}


ALL_GREEN = _needs(**{"test": "success", "pr-rules": "success", "checks": "success"})


def test_all_green_passes():
    assert ci_pass.verdict(ALL_GREEN, "pull_request")[0]


@pytest.mark.parametrize("job", ["test", "pr-rules", "checks"])
@pytest.mark.parametrize("result", ["failure", "cancelled", "skipped", ""])
def test_any_job_that_did_not_succeed_fails_it_on_a_pull_request(job, result):
    needs = {**ALL_GREEN, job: {"result": result}}
    ok, lines = ci_pass.verdict(needs, "pull_request")
    assert not ok
    assert any(line.startswith(f"{job}:") and "fails" in line for line in lines)


def test_pr_rules_may_be_skipped_only_outside_pull_requests():
    needs = {**ALL_GREEN, "pr-rules": {"result": "skipped"}}
    assert ci_pass.verdict(needs, "push")[0]
    assert not ci_pass.verdict(needs, "pull_request")[0]
    # The exception is pr-rules' alone: the tests skipped on a push still fail it.
    assert not ci_pass.verdict({**needs, "test": {"result": "skipped"}}, "push")[0]


def test_needing_nothing_is_not_a_pass():
    assert not ci_pass.verdict({}, "pull_request")[0]


def test_the_script_exits_non_zero_on_a_failure():
    def run(needs):
        env = {**os.environ, "NEEDS": json.dumps(needs), "EVENT": "pull_request"}
        return subprocess.run([sys.executable, str(SCRIPT)], env=env, capture_output=True, text=True,
                              check=False)
    assert run(ALL_GREEN).returncode == 0
    failed = run({**ALL_GREEN, "checks": {"result": "failure"}})
    assert failed.returncode == 1
    assert "checks: failure" in failed.stdout


def test_ci_pass_needs_every_other_job_and_always_runs():
    jobs = _workflow("ci.yml")["jobs"]
    gate = jobs["ci-pass"]
    assert set(gate["needs"]) == set(jobs) - {"ci-pass"}   # a new job is covered or this fails
    assert gate["if"] == "always()"                        # otherwise a failed need skips it, green
    assert "toJSON(needs)" in gate["steps"][-1]["env"]["NEEDS"]
    assert gate["steps"][-1]["run"] == "python3 scripts/ci_pass.py"


def test_pr_rules_and_checks_by_type_run_only_through_ci_yml():
    jobs = _workflow("ci.yml")["jobs"]
    assert jobs["pr-rules"]["uses"] == "./.github/workflows/pr-rules.yml"
    assert jobs["checks"]["uses"] == "./.github/workflows/checks-by-type.yml"
    # Their own pull_request or push trigger would run every job twice.
    assert set(_triggers(_workflow("pr-rules.yml"))) == {"workflow_call"}
    own = {"workflow_call", "schedule", "workflow_dispatch"}   # Mondays and manual runs start it alone
    assert set(_triggers(_workflow("checks-by-type.yml"))) == own


def test_ci_yml_reruns_when_a_pr_title_or_body_changes():
    pull_request = _triggers(_workflow("ci.yml"))["pull_request"]
    assert {"opened", "edited", "synchronize", "reopened", "ready_for_review"} <= set(pull_request["types"])


def test_ci_yml_grants_what_the_called_workflows_need():
    # A called workflow cannot have more than its caller; `changes` lists a PR's files via the API.
    assert _workflow("ci.yml")["permissions"] == {"contents": "read", "pull-requests": "read"}


def test_checks_by_type_concurrency_group_cannot_equal_one_ci_yml_holds():
    group = _workflow("checks-by-type.yml")["concurrency"]["group"]
    assert group.startswith("checks-by-type-")
    assert "github.workflow" not in group


def test_the_ruleset_requires_ci_pass_alone():
    ruleset = json.loads((ROOT / ".github" / "rulesets" / "protect-main.json").read_text(encoding="utf-8"))
    [checks] = [rule for rule in ruleset["rules"] if rule["type"] == "required_status_checks"]
    assert checks["parameters"]["required_status_checks"] == [{"context": "ci-pass"}]
