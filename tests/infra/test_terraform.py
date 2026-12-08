"""infra/*.tf adopts what exists, adds no person's access, and keeps yip-api from becoming yip-migrate.

These read the Terraform as text. They do not run it: CI's terraform job runs fmt and validate,
and only a person runs plan against the project (infra/README.md).
"""

import re
from pathlib import Path

import yaml

INFRA = Path(__file__).resolve().parents[2] / "infra"
FILES = {p.name: p.read_text(encoding="utf-8") for p in sorted(INFRA.glob("*.tf"))}
ALL = "\n".join(FILES.values())
CODE = "\n".join(line.split("#", 1)[0] for line in ALL.splitlines())   # comments dropped

RESOURCES = re.findall(r'^resource\s+"([\w-]+)"\s+"([\w-]+)"', ALL, flags=re.MULTILINE)
IMPORT_TARGETS = set(re.findall(r"^\s*to\s*=\s*([\w-]+\.[\w-]+)", ALL, flags=re.MULTILINE))


def _block(name):
    """The text of a `name = [ ... ]` or `name = { ... }` local, up to its matching bracket."""
    start = re.search(rf"^\s*{name}\s*=\s*([\[{{])", CODE, flags=re.MULTILINE)
    assert start, name
    opening = start.group(1)
    closing = {"[": "]", "{": "}"}[opening]
    depth, i = 0, start.end(1) - 1
    for j, ch in enumerate(CODE[i:], start=i):
        depth += {opening: 1, closing: -1}.get(ch, 0)
        if depth == 0:
            return CODE[i:j + 1]
    raise AssertionError(f"{name} is not closed")


def test_there_is_terraform_to_check():
    assert len(RESOURCES) >= 20, RESOURCES


def test_every_resource_is_imported_rather_than_created():
    # Everything here was made by hand first, so the first apply must create nothing.
    missing = {f"{kind}.{name}" for kind, name in RESOURCES} - IMPORT_TARGETS
    assert not missing, f"no import block for {sorted(missing)}"


def test_no_person_is_named():
    # The repository is public, and people's access is granted by hand.
    assert not re.search(r'"(user|group|domain):', CODE)
    emails = re.findall(r"[\w.+-]+@[\w.$-]+(?:\.[a-z]{2,})+", CODE)
    assert emails, "the pattern should at least find the Compute Engine default account"
    assert all(e.endswith(".gserviceaccount.com") for e in emails), emails


def test_grants_are_additive_only():
    # *_iam_policy and *_iam_binding replace a whole policy or role, removing the people's grants.
    kinds = {kind for kind, _ in RESOURCES}
    assert not {k for k in kinds if k.endswith(("_iam_policy", "_iam_binding"))}
    assert len({k for k in kinds if k.endswith("_iam_member")}) >= 5


def test_yip_api_cannot_act_as_yip_migrate():
    # yip-migrate holds DDL; an account that can act as it holds DDL too (mvp-cloud-deploy S1).
    sa_grants = _block("sa_grants_list")
    assert 'target = "yip-api"' in sa_grants            # the parser found the real list
    assert 'target = "yip-migrate"' not in sa_grants
    assert not re.search(r'service_account_id\s*=.*yip-migrate', CODE)

    # A project-wide grant of either role would reach every account, yip-migrate included.
    project_roles = _block("project_roles")
    for role in ("roles/iam.serviceAccountUser", "roles/iam.serviceAccountTokenCreator",
                 "roles/iam.serviceAccountAdmin", "roles/owner", "roles/editor"):
        assert role not in project_roles, role


def test_no_secret_value_or_billing_account_is_written():
    assert "google_secret_manager_secret_version" not in CODE
    assert not re.search(r"\b[0-9A-F]{6}-[0-9A-F]{6}-[0-9A-F]{6}\b", ALL)
    billing = re.search(r'variable "billing_account" \{.*?\n\}', ALL, flags=re.DOTALL).group(0)
    assert not re.search(r"^\s*default\s*=", billing, flags=re.MULTILINE)   # set per run, never committed


def test_the_deleted_instance_is_not_adopted():
    # yip-app was deleted the day it was made; the app's instance is yip-db (mvp-cloud-deploy S1).
    assert '"yip-app"' not in CODE
    assert 'name             = "yip-db"' in CODE


def test_what_cannot_be_remade_refuses_to_be_destroyed():
    for kind, name in RESOURCES:
        if kind in {"google_storage_bucket", "google_sql_database_instance", "google_compute_instance",
                    "google_service_account", "google_secret_manager_secret"}:
            body = re.search(rf'resource "{kind}" "{name}" \{{.*?\n\}}', ALL, flags=re.DOTALL).group(0)
            assert "prevent_destroy = true" in body, f"{kind}.{name}"


def test_apis_are_never_switched_off_from_here():
    body = re.search(r'resource "google_project_service" "enabled" \{.*?\n\}', ALL, flags=re.DOTALL).group(0)
    assert "disable_on_destroy = false" in body


def test_the_provider_lock_is_committed_and_state_is_not():
    assert (INFRA / ".terraform.lock.hcl").exists()
    ignored = (INFRA.parent / ".gitignore").read_text(encoding="utf-8").splitlines()
    assert {"infra/**/.terraform/", "*.tfstate", "*.tfstate.*", "*.tfvars"} <= set(ignored)
    assert not any("lock.hcl" in line for line in ignored)


def test_ci_fails_the_run_when_the_terraform_does_not_validate():
    # The one checks-by-type job that is not warn-only (docs/engineering/ci.md, KAN-165).
    workflow_file = INFRA.parent / ".github" / "workflows" / "checks-by-type.yml"
    job = yaml.safe_load(workflow_file.read_text(encoding="utf-8"))["jobs"]["terraform"]
    assert "continue-on-error" not in job
    run = "\n".join(step.get("run", "") for step in job["steps"])
    assert "terraform fmt -check -recursive" in run
    assert "validate" in run
    assert not re.search(r"\b(plan|apply)\b", run)   # CI has no credentials: never more than validate
