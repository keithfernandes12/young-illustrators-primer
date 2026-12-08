"""dvc.yaml runs the same sources, writing the same datasets, as the code and the Airflow DAG say.

Nothing here runs a stage. The last test builds DVC's graph (`dvc dag`) where DVC is installed.
"""

import importlib.util
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

from primer.data.orchestration import PIPELINE_SOURCES
from primer.data.sources import SOURCES

REPO = Path(__file__).resolve().parents[2]
PARAMS = yaml.safe_load((REPO / "params.yaml").read_text(encoding="utf-8"))
STAGES = yaml.safe_load((REPO / "dvc.yaml").read_text(encoding="utf-8"))["stages"]
SOURCE_PARAMS = {**PARAMS["sources"], **PARAMS["picture_books"]}


def test_dvc_runs_the_dags_sources():
    assert set(SOURCE_PARAMS) == set(PIPELINE_SOURCES)
    assert set(PARAMS["sources"]).isdisjoint(PARAMS["picture_books"])


def test_each_source_writes_the_datasets_its_class_declares():
    for key, item in SOURCE_PARAMS.items():
        cls = SOURCES[key]
        assert item["dataset"] == cls.dataset, key
        also = [item["also_writes"]] if "also_writes" in item else []
        assert also == list(cls.also_writes), key
        assert ("also_writes" in item) == (key in PARAMS["picture_books"]), key


def test_each_source_re_runs_when_its_own_module_changes():
    for key, item in SOURCE_PARAMS.items():
        module = SOURCES[key].__module__.replace(".", "/")
        assert item["code"] == f"src/{module}.py", key


def test_every_fixed_dependency_exists():
    for name, stage in STAGES.items():
        body = stage.get("do", stage)
        for dep in body["deps"]:
            if "${" not in dep:
                assert (REPO / dep).exists(), (name, dep)


def test_outputs_stay_in_the_data_root_and_out_of_dvcs_cache():
    for name, stage in STAGES.items():
        body = stage.get("do", stage)
        assert body["cmd"].startswith("primer-data --data-uri ${data_root} "), name
        for out in body["outs"]:
            [(path, options)] = out.items()
            assert path.startswith("${data_root}/"), (name, path)   # never the committed reports/bias/
            assert options["cache"] is False, (name, path)
    for name in ("source", "picture_books"):           # incremental: a re-run adds to what is there
        assert all(next(iter(o.values()))["persist"] for o in STAGES[name]["do"]["outs"])


def test_the_data_root_is_git_ignored_but_dvc_lock_is_not():
    ignored = (REPO / ".gitignore").read_text(encoding="utf-8").splitlines()
    assert f"{PARAMS['data_root']}/" in ignored
    assert not any("dvc.lock" in line for line in ignored)   # DVC refuses to run when it is ignored


def test_logs_is_kept_in_git_but_its_contents_are_not():
    ignored = (REPO / ".gitignore").read_text(encoding="utf-8").splitlines()
    assert (REPO / "logs" / ".gitkeep").exists()
    assert "logs/" not in ignored               # a folder ignored outright can't keep a file
    assert {"/logs/*", "!/logs/.gitkeep"} <= set(ignored)


@pytest.mark.skipif(importlib.util.find_spec("dvc") is None, reason="DVC is not installed (the dvc extra)")
def test_dvc_builds_the_pipeline_graph():
    done = subprocess.run([sys.executable, "-m", "dvc", "dag", "--dot"], cwd=REPO, capture_output=True,
                          text=True, check=False)
    assert done.returncode == 0, done.stderr
    edges = {line.strip().rstrip(";").replace('"', "") for line in done.stdout.splitlines() if "->" in line}
    for key in PIPELINE_SOURCES:
        group = "picture_books" if key in PARAMS["picture_books"] else "source"
        assert f"{group}@{key} -> check_data" in edges
    assert "check_data -> bias_report" in edges
