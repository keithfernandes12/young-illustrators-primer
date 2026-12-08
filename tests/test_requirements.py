"""requirements.txt and the Airflow image's lock stay in step with pyproject.toml; the drawing extras pin
transformers."""

import re
import tomllib
from pathlib import Path

from packaging.requirements import Requirement
from packaging.utils import canonicalize_name

ROOT = Path(__file__).resolve().parents[1]


AIRFLOW_LOCK = ROOT / "infra" / "airflow" / "requirements.txt"
DOCKERFILE = ROOT / "infra" / "airflow" / "Dockerfile"


def _pins(path: Path = ROOT / "requirements.txt") -> dict[str, list[str]]:
    """Package name -> pinned versions (more than one when pinned per platform)."""
    pins: dict[str, list[str]] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.split("#", 1)[0].strip()
        if not line:
            continue
        req = Requirement(line)
        [spec] = req.specifier                       # exactly one specifier...
        assert spec.operator == "==", line           # ...and it is an exact pin
        pins.setdefault(canonicalize_name(req.name), []).append(spec.version)
    return pins


def _project() -> dict:
    return tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]


def test_requirements_pin_every_declared_dependency_within_its_range():
    project = _project()
    extras = project["optional-dependencies"]
    pins = _pins()
    for declared in project["dependencies"] + extras["dev"] + extras["dvc"]:
        req = Requirement(declared)
        name = canonicalize_name(req.name)
        assert name in pins, (
            f"{req.name} is in pyproject.toml but not pinned in requirements.txt: regenerate it"
        )
        for version in pins[name]:
            assert req.specifier.contains(version, prereleases=True), \
                f"requirements.txt pins {req.name}=={version}, outside pyproject.toml's {req.specifier}"


def test_the_airflow_lock_pins_every_runtime_dependency_within_its_range():
    pins = _pins(AIRFLOW_LOCK)
    for declared in _project()["dependencies"]:
        req = Requirement(declared)
        name = canonicalize_name(req.name)
        assert name in pins, (
            f"{req.name} is a runtime dependency but not in {AIRFLOW_LOCK.name}: regenerate it"
        )
        [version] = pins[name]                      # one Linux image, so one version
        assert req.specifier.contains(version, prereleases=True), \
            f"the Airflow lock pins {req.name}=={version}, outside pyproject.toml's {req.specifier}"


def test_the_airflow_image_installs_only_its_lock_under_one_airflow_version():
    dockerfile = DOCKERFILE.read_text(encoding="utf-8")
    [tag] = re.findall(r"^FROM apache/airflow:(\d+\.\d+\.\d+)-python3\.12$", dockerfile, re.MULTILINE)
    lock = AIRFLOW_LOCK.read_text(encoding="utf-8")
    assert f"constraints-{tag}/constraints-3.12.txt" in lock, \
        f"the lock was resolved for another Airflow than the image's {tag}: regenerate it"
    assert "COPY --chown=airflow:root infra/airflow/requirements.txt ./airflow-requirements.txt" in dockerfile
    install = " ".join(dockerfile.split("RUN ", 1)[1].split())
    assert '"apache-airflow==${AIRFLOW_VERSION}" -r airflow-requirements.txt' in install
    assert "pip install --no-cache-dir --no-deps -e ." in install, \
        "install the package with --no-deps, or pip may resolve versions the lock doesn't hold"


def _dags_job_installs() -> list[str]:
    """The ``pip install`` commands of checks-by-type.yml's dags job, in order."""
    workflow = (ROOT / ".github" / "workflows" / "checks-by-type.yml").read_text(encoding="utf-8")
    job = workflow.split("\n  dags:\n", 1)[1].split("\n  # ---", 1)[0]
    return [line.split("- run: ", 1)[1] for line in job.splitlines() if "- run: pip install" in line]


def test_the_dags_job_tests_what_the_airflow_image_installs():
    """The DAG tests run on the image's lock, so a passing job says something about the image."""
    dockerfile = DOCKERFILE.read_text(encoding="utf-8")
    tag = re.search(r"^FROM apache/airflow:(\d+\.\d+\.\d+)-", dockerfile, re.MULTILINE)
    assert tag
    installs = _dags_job_installs()
    assert len(installs) == 3, (
        f"expected the image's three installs (lock, package, dev tools), got {installs}"
    )
    image, package, dev = installs
    assert f'"apache-airflow=={tag[1]}" -r infra/airflow/requirements.txt' in image, \
        "install the image's lock under the image's Airflow version"
    assert f"constraints-{tag[1]}/constraints-3.12.txt" in image
    assert package == "pip install --no-deps -e .", "the package goes in with --no-deps, as in the image"
    assert f'"apache-airflow=={tag[1]}"' in dev and "--constraint infra/airflow/requirements.txt" in dev, \
        "the dev tools must not move a locked package"


MEASURED_TRANSFORMERS = "5.23.0"


def test_the_drawing_extras_pin_transformers_to_the_version_the_numbers_were_measured_on():
    """Every recorded drawing number was measured on one transformers release (mvp-cloud-deploy).

    The drawing extras are not in requirements.txt (`ci.yml` never installs torch, and
    `checks-by-type.yml` installs the extras from pyproject.toml), so the pin lives in pyproject.toml
    itself. A range would let a minor release move top-5 0.5436 without anyone
    changing a line here. Moving the pin means re-measuring, so it also means editing this constant.
    """
    extras = _project()["optional-dependencies"]
    for extra in ("drawing", "sheet"):
        [req] = [r for r in map(Requirement, extras[extra]) if canonicalize_name(r.name) == "transformers"]
        msg = f"the {extra} extra must pin transformers=={MEASURED_TRANSFORMERS} exactly, not {req.specifier}"
        assert len(req.specifier) == 1, msg
        [spec] = req.specifier
        assert spec.operator == "==" and "*" not in spec.version, msg
        assert spec.version == MEASURED_TRANSFORMERS, msg
