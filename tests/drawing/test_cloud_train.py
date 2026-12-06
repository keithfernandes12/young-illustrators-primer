"""S6l: the cloud training entrypoint, its Vertex job spec and the tuned config. Hermetic: a fake
`train.main`, a local folder for the bucket, no torch, no GCS, no MLflow."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import yaml

from primer.data.config import REPO_ROOT
from primer.drawing import cloud_train, tracking, train
from primer.drawing.train import TrainConfig

SPEC = REPO_ROOT / "infra" / "vertex" / "drawing-train-tuned.yaml"


@pytest.fixture
def fake_train(monkeypatch):
    calls = []

    def fake(argv):
        calls.append(argv)
        out = Path(argv[argv.index("--out") + 1])
        out.mkdir(parents=True)
        (out / train.WEIGHTS).write_bytes(b"w" * 64)
        (out / train.MANIFEST).write_text("{}", encoding="utf-8")
        record = {"stopped_by": "max_steps", "data_version": "v1.1", "encoder": "e", "git_sha": "abc1234"}
        (out / train.RECORD).write_text(json.dumps(record), encoding="utf-8")
        return 0

    monkeypatch.setattr(train, "main", fake)
    return calls


def run(tmp_path, *extra, environ=None):
    dest = (tmp_path / "bucket" / "runs" / "drawing" / "r1").as_posix()
    argv = ["run", "--train-config", "c.yaml", "--data-version", "v1.1", "--upload-to", dest, *extra]
    return cloud_train.main(argv, environ or {"YIP_WHERE": "vertex", "PRIMER_IMAGE_URI": "img:abc"}), Path(
        dest
    )


def test_run_trains_stamps_where_it_ran_and_uploads_the_folder(tmp_path, fake_train):
    code, dest = run(tmp_path, "--device", "cuda")

    assert code == 0
    assert sorted(p.name for p in dest.iterdir()) == [train.MANIFEST, train.RECORD, train.WEIGHTS]
    record = json.loads((dest / train.RECORD).read_text(encoding="utf-8"))
    assert record["where"] == "vertex" and record["image_uri"] == "img:abc"
    assert fake_train[0][-2:] == ["--device", "cuda"]
    assert not Path(fake_train[0][fake_train[0].index("--out") + 1]).exists(), "the local copy is temporary"


def test_a_run_logged_later_from_a_laptop_keeps_where_it_ran(tmp_path, fake_train, monkeypatch):
    _, dest = run(tmp_path)
    monkeypatch.setenv("YIP_WHERE", "local")
    record = json.loads((dest / train.RECORD).read_text(encoding="utf-8"))

    assert tracking.run_tags(record, owner="p", kind="train")["where"] == "vertex"


def test_a_destination_that_already_holds_weights_is_refused_before_training(tmp_path, fake_train):
    run(tmp_path)
    assert len(fake_train) == 1

    code, _ = run(tmp_path)

    assert code == 2
    assert len(fake_train) == 1, "the retry must not pay for a second training run"


def test_the_data_bucket_is_refused_before_training(tmp_path, fake_train):
    argv = [
        "run",
        "--train-config",
        "c.yaml",
        "--data-version",
        "v1.1",
        "--upload-to",
        "gs://young-illustrators-primer-data/runs/x",
    ]
    assert cloud_train.main(argv, {}) == 2
    assert fake_train == [], "refused before an hour of training, not after"


def test_a_run_that_wrote_no_record_uploads_nothing(tmp_path, monkeypatch):
    monkeypatch.setattr(train, "main", lambda argv: 1)
    code, dest = run(tmp_path)
    assert code == 1 and not dest.exists()


def test_log_reads_the_uploaded_record_and_logs_it_as_a_train_run(tmp_path, fake_train, monkeypatch):
    from primer.drawing import evaluate

    monkeypatch.setenv("MLFLOW_TRACKING_URI", "http://localhost:5000")
    _, dest = run(tmp_path)
    logged = {}
    monkeypatch.setattr(
        evaluate,
        "log_to_mlflow",
        lambda kind, record, path, owner, name: logged.update(
            kind=kind, where=record["where"], owner=owner, name=name, exists=path.is_file()
        ),
    )

    assert cloud_train.main(["log", dest.as_posix(), "--owner", "rishiparekh"]) == 0
    assert logged == {
        "kind": "train",
        "where": "vertex",
        "owner": "rishiparekh",
        "name": "s6k-vertex-train",
        "exists": True,
    }


# ------------------------------------------------------------------- the job spec and the config


def container():
    spec = yaml.safe_load(SPEC.read_text(encoding="utf-8"))
    return spec, spec["workerPoolSpecs"][0]


def test_the_job_specs_arguments_are_ones_cloud_train_accepts():
    _, pool = container()
    args = pool["containerSpec"]["args"]
    assert args[0] == "primer.drawing.cloud_train"
    parsed = cloud_train.parser().parse_args(args[1:])
    assert parsed.command == "run" and parsed.upload_to.startswith("gs://yip-models/runs/drawing/")
    assert (REPO_ROOT / parsed.train_config).is_file(), "the config the job names must ship in the image"


def test_the_job_runs_on_an_l4_and_says_it_is_vertex():
    _, pool = container()
    assert (
        pool["machineSpec"]["acceleratorType"] == "NVIDIA_L4" and pool["machineSpec"]["acceleratorCount"] == 1
    )
    env = {item["name"]: item["value"] for item in pool["containerSpec"]["env"]}
    assert env["YIP_WHERE"] == "vertex"
    assert env["PRIMER_IMAGE_URI"] == pool["containerSpec"]["imageUri"]


def test_the_tuned_config_is_the_s6k_winner_inside_both_caps():
    config = TrainConfig.from_yaml(REPO_ROOT / "src/primer/drawing/configs/drawing_train_tuned.yaml")
    assert (config.learning_rate, config.weight_decay, config.max_country_share) == (3.0e-5, 0.1, 0.25)
    assert (config.max_steps, config.warmup_steps, config.wall_clock_minutes) == (2000, 100, 30)


# ------------------------------------------------------------------- review follow-ups


def test_a_run_the_clock_stopped_uploads_but_does_not_exit_zero(tmp_path, monkeypatch):
    def fake(argv):
        out = Path(argv[argv.index("--out") + 1])
        out.mkdir(parents=True)
        (out / train.WEIGHTS).write_bytes(b"w")
        (out / train.RECORD).write_text(json.dumps({"stopped_by": "wall_clock"}), encoding="utf-8")
        return 0  # train.main treats wall_clock as a clean stop

    monkeypatch.setattr(train, "main", fake)
    code, dest = run(tmp_path)

    assert code == cloud_train.INCOMPLETE
    assert (dest / train.WEIGHTS).is_file(), "kept for diagnosis"


def test_a_training_failure_with_a_record_still_returns_trains_code(tmp_path, monkeypatch):
    def fake(argv):
        out = Path(argv[argv.index("--out") + 1])
        out.mkdir(parents=True)
        (out / train.RECORD).write_text(json.dumps({"stopped_by": "interrupt"}), encoding="utf-8")
        return 1

    monkeypatch.setattr(train, "main", fake)

    assert run(tmp_path)[0] == 1


def test_run_without_a_device_leaves_it_to_train(tmp_path, fake_train):
    run(tmp_path)

    assert "--device" not in fake_train[0]


def test_the_environment_can_name_a_second_data_bucket_that_is_refused(tmp_path, fake_train):
    argv = [
        "run",
        "--train-config",
        "c.yaml",
        "--data-version",
        "v1.1",
        "--upload-to",
        "gs://other-data/runs/x",
    ]

    assert cloud_train.main(argv, {"PRIMER_DATA_URI": "gs://other-data"}) == 2
    assert fake_train == []


def test_stamp_without_yip_where_records_local(tmp_path):
    path = tmp_path / train.RECORD
    path.write_text("{}", encoding="utf-8")

    assert cloud_train.stamp(path, {})["where"] == "local"


def test_log_refuses_without_a_tracking_uri(tmp_path, fake_train, monkeypatch, capsys):
    from primer.drawing import evaluate

    _, dest = run(tmp_path)
    monkeypatch.delenv("MLFLOW_TRACKING_URI", raising=False)
    monkeypatch.setattr(evaluate, "log_to_mlflow", lambda *a: pytest.fail("must not log"))

    assert cloud_train.main(["log", dest.as_posix(), "--owner", "me"]) == 2
    assert "MLFLOW_TRACKING_URI" in capsys.readouterr().err


def test_log_of_a_missing_record_returns_one(tmp_path, monkeypatch):
    monkeypatch.setenv("MLFLOW_TRACKING_URI", "http://localhost:5000")

    assert cloud_train.main(["log", (tmp_path / "nothing").as_posix(), "--owner", "me"]) == 1


def test_the_train_run_carries_its_image_as_a_param():
    record = {
        "train_config": {"max_steps": 2000},
        "prompt_template": "p",
        "stopped_by": "max_steps",
        "data_uri": "gs://d",
        "image_uri": "img:abc",
    }

    assert tracking.train_params(record)["image_uri"] == "img:abc"
    assert "image_uri" not in tracking.train_params({k: v for k, v in record.items() if k != "image_uri"})


def test_put_file_copies_into_folders_that_do_not_exist_yet(tmp_path):
    from primer.data.storage import Store
    from primer.drawing.register import put_file

    source = tmp_path / "w.bin"
    source.write_bytes(b"abc")
    store = Store((tmp_path / "bucket").as_posix())

    put_file(store, source, "models/drawing/x/w.bin")

    assert store.read_bytes("models/drawing/x/w.bin") == b"abc"
