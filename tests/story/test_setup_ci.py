"""`deploy/setup_ci.sh` against a fake `gcloud`: no cloud, no IAM change.

The provider `github-repo` may already exist, made by the drawing runbook's step 5 without the
`attribute.ref` mapping. Then the main-only binding matches no token, so the script must stop before
granting anything instead of printing DONE.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[2] / "src" / "primer" / "story" / "deploy" / "setup_ci.sh"


def find_bash() -> str | None:
    """Git Bash on Windows (not the WSL launcher on PATH), bash elsewhere."""
    if sys.platform != "win32":
        return shutil.which("bash")
    override = os.environ.get("CLAUDE_CODE_GIT_BASH_PATH")
    candidates = [override] if override else []
    candidates += [r"C:\Program Files\Git\bin\bash.exe", r"C:\Program Files (x86)\Git\bin\bash.exe"]
    return next((c for c in candidates if c and Path(c).exists()), None)


BASH = find_bash()
pytestmark = pytest.mark.skipif(BASH is None, reason="needs bash")

# Every call is logged; the provider exists and reports MAPPING for `value(attributeMapping)`,
# CONDITION for `value(attributeCondition)`, and PROVIDERS as the pool's providers.
FAKE_GCLOUD = """#!/usr/bin/env bash
echo "$*" >> "$GCLOUD_LOG"
case "$*" in
  *"providers describe"*"value(attributeMapping)"*) echo "$MAPPING" ;;
  *"providers describe"*"value(attributeCondition)"*) echo "$CONDITION" ;;
  *"providers list"*) printf '%s\\n' $PROVIDERS ;;
esac
exit 0
"""
THIS_REPO = "assertion.repository=='keithfernandes12/young-illustrators-primer'"
WITH_REF = (
    "attribute.ref=assertion.ref;attribute.repository=assertion.repository;google.subject=assertion.sub"
)


def run_setup(tmp_path: Path, mapping: str, condition: str = THIS_REPO,
              providers: str = "github-repo") -> tuple[subprocess.CompletedProcess[str], list[str]]:
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    gcloud = bin_dir / "gcloud"
    gcloud.write_bytes(FAKE_GCLOUD.encode())
    gcloud.chmod(0o755)
    log = tmp_path / "gcloud.log"
    log.touch()
    # If the real gcloud were ever reached, it would find an empty config: no account, so no change.
    empty_config = tmp_path / "gcloud-config"
    empty_config.mkdir()
    env = {**os.environ, "GCLOUD_LOG": log.as_posix(), "MAPPING": mapping, "CONDITION": condition,
           "PROVIDERS": providers,
           "CLOUDSDK_CONFIG": str(empty_config), "FAKE_BIN": str(bin_dir)}
    # PATH must name the fake in bash's own form: on Windows a `C:/...` entry splits at the colon and
    # the real gcloud is found instead. cygpath turns `C:\\...` into `/c/...`.
    to_posix = '"$(cygpath -u "$FAKE_BIN")"' if sys.platform == "win32" else '"$FAKE_BIN"'
    command = (
        f'P={to_posix}; export PATH="$P:$PATH"; '
        '[[ "$(command -v gcloud)" == "$P/gcloud" ]] || '
        '{ echo "fake gcloud not first on PATH" >&2; exit 99; }; '
        'bash "$SETUP"'
    )
    assert BASH is not None
    result = subprocess.run([BASH, "-c", command], capture_output=True, text=True,
                            env={**env, "SETUP": SCRIPT.as_posix()}, check=False)
    assert result.returncode != 99, result.stderr
    calls = log.read_text().splitlines()
    assert calls, "the fake gcloud was not called"
    return result, calls


def test_an_existing_provider_without_attribute_ref_stops_setup_before_any_grant(tmp_path):
    mapping = "attribute.repository=assertion.repository;google.subject=assertion.sub"
    result, calls = run_setup(tmp_path, mapping)

    assert result.returncode != 0
    assert "SETUP_CI: DONE" not in result.stdout
    assert "does not map attribute.ref" in result.stderr and "update-oidc" in result.stderr
    assert not [c for c in calls if "add-iam-policy-binding" in c], "nothing is granted"


def test_an_existing_provider_with_attribute_ref_goes_on_to_the_grants(tmp_path):
    mapping = (
        "attribute.ref=assertion.ref;attribute.repository=assertion.repository;google.subject=assertion.sub"
    )
    result, calls = run_setup(tmp_path, mapping)

    assert result.returncode == 0, result.stderr
    assert "ok: provider github-repo maps attribute.ref" in result.stdout
    assert "SETUP_CI: DONE" in result.stdout
    assert [c for c in calls if "add-iam-policy-binding" in c]


@pytest.mark.parametrize(
    ("condition", "providers", "message"),
    [
        ("", "github-repo", "admits 'any repository'"),
        (
            "assertion.repository=='someone/else'",
            "github-repo",
            "not only keithfernandes12/young-illustrators-primer",
        ),
        (THIS_REPO, "github-repo other-provider", "holds providers other than github-repo"),
    ],
)
def test_the_main_only_binding_needs_a_pool_that_admits_only_this_repository(
    tmp_path, condition, providers, message
):
    """The binding names `refs/heads/main`, which is this repository's main only if the pool admits
    nothing else (review of the F5 fix): otherwise setup stops before any grant."""
    result, calls = run_setup(tmp_path, WITH_REF, condition, providers)

    assert result.returncode != 0 and "SETUP_CI: DONE" not in result.stdout
    assert message in result.stderr
    assert not [c for c in calls if "add-iam-policy-binding" in c], "nothing is granted"


def test_the_monitor_account_gets_no_role_that_deploys_or_moves_traffic(tmp_path):
    """PR #121 review F7: drift, retrain and record run unattended, so their account reads and writes
    the record but holds no run.developer, run.admin, actAs or Cloud Build role."""
    mapping = (
        "attribute.ref=assertion.ref;attribute.repository=assertion.repository;google.subject=assertion.sub"
    )
    result, calls = run_setup(tmp_path, mapping)
    assert result.returncode == 0, result.stderr
    monitor = [c for c in calls if "add-iam-policy-binding" in c and "yip-story-monitor@" in c]
    roles = sorted(c.split("--role=")[1].split()[0] for c in monitor)
    assert roles == ["roles/iam.workloadIdentityUser", "roles/logging.viewer", "roles/run.viewer",
                     "roles/serviceusage.serviceUsageConsumer", "roles/storage.objectUser",
                     "roles/storage.objectViewer"]
    assert all("refs/heads/main" in c for c in monitor if "workloadIdentityUser" in c)
    assert all("models/story/" in c for c in monitor if "objectUser" in c)
    assert "GCP_STORY_MONITOR_SA = yip-story-monitor@" in result.stdout
