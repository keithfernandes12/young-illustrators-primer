"""S6d-1's `train.py`: the caps, the stopping, the record and the logging, with no torch and no weights.

The loop takes its step as a function, so a fake step and a fake clock exercise every way a run can
stop. `main` is run end to end with a fake trainer and fake splits; the real `SiglipTrainer` is
proven by the capped GPU run recorded in the plan, not here.
"""

from __future__ import annotations

import ast
import hashlib
import inspect
import io
import json
import math
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import yaml
from drawing_fakes import safetensors_bytes
from PIL import Image

from primer.drawing import data, tracking, train
from primer.drawing.model import DrawingConfig, flattened, read_candidate
from primer.drawing.preprocess import prepare_drawing
from primer.drawing.render import render_strokes, render_strokes_png
from primer.drawing.train import (
    LoopResult,
    TrainConfig,
    build_record,
    check_out,
    learning_rate_at,
    loss_fell,
    run_loop,
    top_k_hits,
)

SQUARE = [[[10, 200, 200, 10, 10], [10, 10, 200, 200, 10]]]


def settings(**overrides):
    raw = yaml.safe_load(train.TRAIN_CONFIG_PATH.read_text(encoding="utf-8"))
    raw.update(overrides)
    return raw


def write_settings(tmp_path, **overrides):
    raw = settings(**overrides)
    for key, value in list(raw.items()):
        if value is None:
            del raw[key]
    path = tmp_path / "train.yaml"
    path.write_text(yaml.safe_dump(raw), encoding="utf-8")
    return path


class Clock:
    """A clock that moves ``tick`` seconds each time it is read."""

    def __init__(self, tick: float = 1.0):
        self.now, self.tick = 0.0, tick

    def __call__(self):
        self.now += self.tick
        return self.now


# ------------------------------------------------------------------------------------- config


def test_the_shipped_config_carries_both_caps_within_the_adr():
    config = TrainConfig.from_yaml()

    assert config.max_steps >= 1
    assert 0 < config.wall_clock_minutes <= 30


@pytest.mark.parametrize("cap", ["max_steps", "wall_clock_minutes"])
def test_a_config_without_a_cap_is_refused_naming_the_adr(tmp_path, cap):
    with pytest.raises(ValueError, match=f"no {cap}.*clause 2"):
        TrainConfig.from_yaml(write_settings(tmp_path, **{cap: None}))


@pytest.mark.parametrize(
    "override, message",
    [
        ({"wall_clock_minutes": 31}, "at most 30"),
        ({"wall_clock_minutes": 0}, "above 0"),
        ({"max_steps": 0}, "max_steps"),
        ({"max_steps": True}, "max_steps"),
        ({"wall_clock_minutes": True}, "wall_clock_minutes"),
        ({"val_seed": -1}, "val_seed"),
        ({"seed": 1.5}, "seed"),
        ({"warmup_steps": 300}, "warmup_steps"),
        ({"learning_rate": 0}, "learning_rate"),
    ],
)
def test_a_config_that_would_break_the_cap_or_the_schedule_is_refused(override, message):
    with pytest.raises(ValueError, match=message):
        TrainConfig(**settings(**override))


def test_the_rate_warms_up_then_decays_to_zero_at_the_cap():
    config = TrainConfig(**settings(max_steps=100, warmup_steps=10, learning_rate=1.0))

    assert learning_rate_at(0, config) == pytest.approx(0.1)
    assert learning_rate_at(9, config) == pytest.approx(1.0)
    assert learning_rate_at(55, config) == pytest.approx(0.5)
    assert learning_rate_at(100, config) == 0.0


# --------------------------------------------------------------------------------------- loop


def test_the_step_cap_stops_the_run():
    result = run_loop(lambda i: 1.0 / (i + 1), max_steps=25, deadline=math.inf, log_every=10)

    assert (result.steps, result.stopped_by) == (25, "max_steps")
    assert [step for step, _ in result.history] == [10, 20, 25], "every log_every steps, and the last"


def test_the_wall_clock_stops_the_run_before_another_step_starts():
    calls = []
    clock = Clock(tick=1.0)

    result = run_loop(
        lambda i: calls.append(i) or 1.0, max_steps=1_000, deadline=5.5, log_every=1, clock=clock, started=0.0
    )

    assert result.stopped_by == "wall_clock"
    assert result.steps == len(calls) < 1_000, "no step starts after the deadline"


def test_a_deadline_already_past_runs_no_step():
    result = run_loop(
        lambda i: pytest.fail("stepped"), max_steps=10, deadline=0.0, log_every=1, clock=Clock()
    )

    assert (result.steps, result.stopped_by, result.history) == (0, "wall_clock", [])


def test_ctrl_c_stops_the_run_and_keeps_what_it_has():
    def step(i):
        if i == 7:
            raise KeyboardInterrupt
        return 2.0

    result = run_loop(step, max_steps=100, deadline=math.inf, log_every=5)

    assert (result.steps, result.stopped_by) == (7, "interrupt")
    assert result.history == [(5, 2.0), (7, 2.0)]


def test_a_loss_that_is_not_finite_stops_the_run():
    result = run_loop(lambda i: math.nan if i == 3 else 1.0, max_steps=100, deadline=math.inf, log_every=10)

    assert (result.steps, result.stopped_by) == (4, "non_finite_loss")


def test_a_diverged_step_takes_no_optimiser_step():
    torch = pytest.importorskip("torch")

    class Tiny(train.SiglipTrainer):
        """The real `step`, on a stand-in tower, so no checkpoint is needed."""

        def __init__(self, logit_fn):
            self.vision = torch.nn.Linear(4, 3)
            self.optimizer = torch.optim.AdamW(self.vision.parameters(), lr=0.1)
            self.device, self._logit_fn = "cpu", logit_fn

        def pixels(self, images):
            return torch.as_tensor(np.asarray(images, dtype=np.float32))

        def logits(self, pixel_values):
            return self._logit_fn(self.vision, pixel_values)

    def weights(trainer):
        return {k: v.clone() for k, v in trainer.vision.state_dict().items()}

    images, labels = [[0.0] * 4, [1.0] * 4], [0, 2]

    nan_loss = Tiny(lambda vision, x: vision(x) * math.nan)
    before = weights(nan_loss)
    assert not math.isfinite(nan_loss.step(images, labels, 0.1))
    assert all(torch.equal(before[k], v) for k, v in weights(nan_loss).items()), "NaN loss moved the tower"

    # A finite loss whose gradient is not: |0| ** 0.5 has an undefined slope at zero.
    def sqrt_at_zero(vision, x):
        return (vision.weight.abs() ** 0.5).sum(dim=1).unsqueeze(0).expand(len(x), 3)

    nan_grad = Tiny(sqrt_at_zero)
    with torch.no_grad():
        nan_grad.vision.weight.zero_()
    before = weights(nan_grad)
    assert not math.isfinite(nan_grad.step(images, labels, 0.1)), "a non-finite gradient is reported"
    assert all(torch.equal(before[k], v) for k, v in weights(nan_grad).items()), (
        "NaN gradient moved the tower"
    )

    finite = Tiny(lambda vision, x: vision(x))
    before = weights(finite)
    assert math.isfinite(finite.step(images, labels, 0.1))
    assert not all(torch.equal(before[k], v) for k, v in weights(finite).items()), "a finite step trains"


def test_a_tie_at_the_fifth_place_is_broken_in_vocabulary_order_like_scoring():
    from primer.drawing.evaluate import TOP_K, scored

    ties = np.ones((2, 8))  # a saturated sigmoid: every label ties
    assert top_k_hits(ties, [TOP_K - 1, TOP_K]) == 1, "label 4 is fifth, label 5 is sixth"

    rng = np.random.default_rng(0)
    rows = rng.integers(0, 4, size=(300, 12)) / 3  # coarse values, so ties are everywhere
    labels = rng.integers(0, 12, size=300).tolist()
    expected = sum(label in scored(list(row)).ranking[:TOP_K] for row, label in zip(rows, labels))
    assert top_k_hits(rows, labels) == expected


def test_a_row_that_is_not_finite_is_a_miss():
    assert top_k_hits(np.array([[np.nan, 0.1, 0.2]]), [0]) == 0


def test_loss_fell_compares_the_first_and_last_logged_losses():
    falling = [(i, 10.0 - i) for i in range(1, 9)]

    assert loss_fell(falling) is True
    assert loss_fell(list(reversed(falling))) is False
    assert loss_fell(falling[:5]) is None, "too short to say"


# -------------------------------------------------------------------------------------- --out


def test_an_out_inside_the_repository_is_refused_unless_it_is_local_data(tmp_path):
    with pytest.raises(ValueError, match="inside the repository"):
        check_out(train.ROOT / "runs" / "s6d1")
    check_out(train.LOCAL_OUT / "s6d1")
    check_out(tmp_path / "s6d1")


def test_an_out_that_already_holds_weights_is_refused(tmp_path):
    (tmp_path / train.WEIGHTS).write_bytes(b"x")

    with pytest.raises(ValueError, match="already holds"):
        check_out(tmp_path)


# ------------------------------------------------------------------------------- preprocessing


def test_a_training_item_is_the_pixels_scoring_gives_the_same_drawing():
    """The one preprocessing path (KAN-31). Training prepares a greyscale canvas; scoring decodes a
    PNG and composites it to RGB first. Without augmentation the two must reach the processor
    identical, or the tower is trained on pixels it is never scored on."""
    frame = pd_frame()
    item, _ = data.build_splits(frame, labels=("cat",), augment=False)["train"][0]

    decoded = flattened(Image.open(io.BytesIO(render_strokes_png(SQUARE))), 255)
    scored = prepare_drawing(np.asarray(decoded))

    assert np.array_equal(item, scored)
    assert np.array_equal(item, prepare_drawing(render_strokes(SQUARE)))


def pd_frame():
    import pandas as pd

    count = 40
    return pd.DataFrame(
        {
            "record_id": [f"quickdraw:{i}" for i in range(count)],
            "source": ["quickdraw"] * count,
            "source_id": [str(6_000_000_000 + i) for i in range(count)],
            "label": ["cat"] * count,
            "strokes": [json.dumps(SQUARE)] * count,
            "license": ["CC-BY-4.0"] * count,
            "attribution": ["Google Creative Lab, Quick, Draw! dataset"] * count,
        }
    )


# ------------------------------------------------------------------------------------ logging


def record(**overrides):
    config = DrawingConfig.from_yaml()
    loop = LoopResult(steps=20, stopped_by="max_steps", seconds=12.3, history=[(10, 3.0), (20, 2.0)])
    result = build_record(
        config=config,
        train=TrainConfig(**settings()),
        version="v1.1",
        loop=loop,
        val_top5_start=0.5,
        val_top5_end=0.6,
        trained_drawings=640,
        device="cuda",
        dtype="bfloat16",
        peak_vram_bytes=4_000_000_000,
        checkpoint_roundtrip=True,
        git=("abc1234", False),
        data_uri="gs://bucket",
    )
    result.update(overrides)
    return result


def test_the_record_is_never_gate_eligible_and_says_what_it_proves():
    result = record()

    assert result["gate_eligible"] is False and result["split"] == "train"
    assert "wiring, not the model" in result["note"]


def test_a_training_run_logs_its_settings_its_curve_and_the_shared_tags(fake_mlflow, tmp_path):
    out = tmp_path / "train.json"
    out.write_text("{}", encoding="utf-8")

    tracking.log_run(kind="train", result=record(), metrics_path=out, owner="m1", run_name="s6d1-train")

    calls = fake_mlflow.calls
    tags = next(c[2] for c in calls if c[0] == "start")
    params = next(c[1] for c in calls if c[0] == "params")
    metrics = next(c[1] for c in calls if c[0] == "metrics")
    assert tags == tracking.run_tags(record(), owner="m1", kind="train")
    assert tags["gate_eligible"] == "false" and tags["git_sha"] == "abc1234"
    assert params["train.max_steps"] == "300" and params["train.wall_clock_minutes"] == "30"
    assert params["stopped_by"] == "max_steps" and params["split"] == "train"
    assert (
        params["prompt_count"] == "345" and len(params["prompts_sha256"]) == 64 and params["device"] == "cuda"
    )
    assert metrics["final_loss"] == 2.0 and metrics["val_top5_end"] == 0.6
    assert [c[1:] for c in calls if c[0] == "point"] == [("loss", 3.0, 10), ("loss", 2.0, 20)]
    assert ("artifact", "train.json", "eval") in calls


def test_only_the_train_kind_has_a_series():
    assert tracking.SERIES.keys() == {"train"}


def test_train_logs_through_the_shared_rules_and_imports_no_heavy_package():
    tree = ast.parse(inspect.getsource(train))
    top_level = {
        alias.name.split(".")[0] for node in tree.body if isinstance(node, ast.Import) for alias in node.names
    } | {(node.module or "").split(".")[0] for node in tree.body if isinstance(node, ast.ImportFrom)}
    everywhere = {
        alias.name.split(".")[0]
        for node in ast.walk(tree)
        if isinstance(node, ast.Import)
        for alias in node.names
    } | {(node.module or "").split(".")[0] for node in ast.walk(tree) if isinstance(node, ast.ImportFrom)}

    assert "mlflow" not in everywhere, "logging goes through tracking.log_run"
    assert not top_level & {"torch", "transformers", "safetensors"}, (
        "ci.yml's test job has no torch; import it lazily"
    )
    from primer.drawing import evaluate

    assert train.log_to_mlflow is evaluate.log_to_mlflow


# ------------------------------------------------------------------------------------------ CLI


@pytest.fixture
def no_bucket(monkeypatch):
    def boom(*args, **kwargs):
        raise AssertionError("the bucket must not be read before every refusal has had its chance")

    monkeypatch.setattr(data, "read_datasets", boom)
    monkeypatch.setattr(train, "SiglipTrainer", boom)


@pytest.mark.parametrize(
    "extra, env, message",
    [
        (["--mlflow"], {"MLFLOW_TRACKING_URI": "http://localhost:5000"}, "--owner is required"),
        (["--mlflow", "--owner", "m1"], {}, "MLFLOW_TRACKING_URI"),
    ],
    ids=["no-owner", "no-tracking-server"],
)
def test_a_bad_mlflow_request_is_refused_before_the_bucket(
    no_bucket, monkeypatch, tmp_path, capsys, extra, env, message
):
    monkeypatch.delenv("MLFLOW_TRACKING_URI", raising=False)
    for key, value in env.items():
        monkeypatch.setenv(key, value)

    with pytest.raises(SystemExit):
        train.main(["--data-version", "v1.1", "--out", str(tmp_path / "o"), *extra])
    assert message in capsys.readouterr().err


def test_a_config_without_a_cap_is_refused_before_the_bucket(no_bucket, tmp_path, capsys):
    path = write_settings(tmp_path, max_steps=None)

    with pytest.raises(SystemExit):
        train.main(["--data-version", "v1.1", "--out", str(tmp_path / "o"), "--train-config", str(path)])
    assert "clause 2" in capsys.readouterr().err


def test_a_config_with_other_labels_is_refused_before_the_bucket(no_bucket, tmp_path, capsys):
    raw = yaml.safe_load(train.CONFIG_PATH.read_text(encoding="utf-8"))
    labels_file = tmp_path / "labels.txt"
    labels_file.write_text("cat\ndog\n", encoding="utf-8")
    raw["labels_file"] = str(labels_file)
    other = tmp_path / "other.yaml"
    other.write_text(yaml.safe_dump(raw), encoding="utf-8")

    with pytest.raises(SystemExit):
        train.main(["--data-version", "v1.1", "--out", str(tmp_path / "o"), "--config", str(other)])
    assert "labels differ" in capsys.readouterr().err


def test_an_out_in_the_repository_is_refused_before_the_bucket(no_bucket, capsys):
    with pytest.raises(SystemExit):
        train.main(["--data-version", "v1.1", "--out", str(train.ROOT / "runs")])
    assert "inside the repository" in capsys.readouterr().err


class FakeTrainer:
    def __init__(self, config, settings, device=None):
        self.device, self.dtype, self.steps = "cuda", "torch.bfloat16", 0

    def top5(self, images, labels):
        return 0.5 + 0.01 * self.steps

    def step(self, images, labels, learning_rate):
        assert len(images) == len(labels) == 4 and learning_rate > 0
        self.steps += 1
        return 5.0 / self.steps

    def peak_vram_bytes(self):
        return 123

    def save(self, out):
        (out / train.WEIGHTS).write_bytes(safetensors_bytes())
        return True


def test_main_trains_to_the_cap_writes_its_record_and_logs_it(monkeypatch, tmp_path):
    code, out, logged = _main_with(monkeypatch, tmp_path, FakeTrainer)

    assert code == 0
    result = json.loads((out / train.RECORD).read_text(encoding="utf-8"))
    manifest = json.loads((out / train.MANIFEST).read_text(encoding="utf-8"))
    assert (result["steps"], result["stopped_by"]) == (12, "max_steps")
    assert [step for step, _ in result["history"]] == [5, 10, 12]
    assert result["loss_fell"] is None and result["checkpoint_roundtrip"] is True
    assert (result["val_top5_start"], result["val_top5_end"]) == (0.5, pytest.approx(0.62))
    shipped = DrawingConfig.from_yaml()
    assert manifest == {
        "weights": train.WEIGHTS,
        "module": "vision_model",
        "encoder": shipped.encoder,
        "encoder_revision": shipped.encoder_revision,
        "prompt_template": shipped.prompt_template,
        "prompts_sha256": hashlib.sha256("\n".join(shipped.prompts()).encode()).hexdigest(),
        "data_version": "v1.1",
        "steps": 12,
        "git_sha": "abc1234",
        "git_dirty": False,
    }
    assert result["prompts_sha256"] == manifest["prompts_sha256"] and result["prompt_count"] == 345
    assert {"device", "dtype", "scoring"} <= result.keys(), "the same provenance as every other file"
    assert set(result["preprocessing"]) == {"prepare", "augment", "render"}
    assert result["data_uri"] == "memory://test"
    ((kind, logged_record, path, owner, run_name),) = logged
    assert (kind, owner, run_name, path) == ("train", "m1", "s6d1-train", out / train.RECORD)
    assert logged_record["dtype"] == "bfloat16"


def test_what_main_writes_is_what_the_scorer_reads(monkeypatch, tmp_path):
    # The two halves of the checkpoint contract, run against each other: `main` writes the folder
    # and `read_candidate` (S6d-2a) must accept it and identify it by what `main` recorded.
    _, out, _ = _main_with(monkeypatch, tmp_path, FakeTrainer)

    identity = read_candidate(out, DrawingConfig.from_yaml())

    assert identity["weights"] == train.WEIGHTS
    assert identity["weights_sha256"] == hashlib.sha256((out / train.WEIGHTS).read_bytes()).hexdigest()
    assert (identity["steps"], identity["data_version"]) == (12, "v1.1")
    assert (identity["git_sha"], identity["git_dirty"]) == ("abc1234", False)


def test_a_run_that_goes_non_finite_writes_nothing_and_logs_nothing(monkeypatch, tmp_path, capsys):
    class DivergingTrainer(FakeTrainer):
        def step(self, images, labels, learning_rate):
            self.steps += 1
            return math.nan if self.steps == 3 else 1.0

    code, out, logged = _main_with(monkeypatch, tmp_path, DivergingTrainer)

    assert code == 1 and logged == []
    assert not out.exists() or not any(out.iterdir()), "no weights, manifest or record for a diverged run"
    assert "non_finite_loss" in capsys.readouterr().err


def _main_with(monkeypatch, tmp_path, trainer, **overrides):
    # Each drawing's pixels are its index, so a trainer can say which drawings a batch held.
    items = [(np.full((224, 224, 3), i, np.uint8), i % 3) for i in range(20)]

    class Split:
        # Half the drawings from one country: the cap, when a test sets it, has something to do.
        frame = pd.DataFrame({"country_code": ["US"] * 10 + ["GB", "DE", "FR", "JP", "BR"] * 2})

        def __len__(self):
            return len(items)

        def __getitem__(self, i):
            return items[i]

    the_store = SimpleNamespace(uri="memory://test")

    def read_datasets(version, seeds, *, store=None):
        assert store is the_store, "the data is read from the store whose uri the record names"
        return {name: Split() for name in seeds}

    monkeypatch.setattr(data, "read_datasets", read_datasets)
    monkeypatch.setattr(train, "Store", lambda: the_store)
    monkeypatch.setattr(train, "SiglipTrainer", trainer)
    monkeypatch.setattr(train, "git_state", lambda package: ("abc1234", False))
    logged = []
    monkeypatch.setattr(train, "log_to_mlflow", lambda *args: logged.append(args) or "run-1")
    monkeypatch.setenv("MLFLOW_TRACKING_URI", "http://localhost:5000")
    settings_path = write_settings(
        tmp_path,
        **{"max_steps": 12, "warmup_steps": 2, "batch_size": 4, "val_size": 6, "log_every": 5, **overrides},
    )
    out = tmp_path / "run"
    code = train.main(
        [
            "--data-version",
            "v1.1",
            "--out",
            str(out),
            "--train-config",
            str(settings_path),
            "--mlflow",
            "--owner",
            "m1",
        ]
    )
    return code, out, logged


def _recording_trainer(batches):
    class Recording(FakeTrainer):
        def step(self, images, labels, learning_rate):
            batches.append([int(image[0, 0, 0]) for image in images])  # the drawings' indexes
            return super().step(images, labels, learning_rate)

    return Recording


US_DRAWINGS = range(10)  # `_main_with`'s split: the first ten of twenty drawings are from the US


def test_main_samples_the_training_drawings_by_the_country_cap(monkeypatch, tmp_path):
    batches: list[list[int]] = []

    code, out, _ = _main_with(
        monkeypatch, tmp_path, _recording_trainer(batches), max_steps=200, max_country_share=0.3
    )

    drawn = [j for batch in batches for j in batch]
    us_share = sum(j in US_DRAWINGS for j in drawn) / len(drawn)
    assert code == 0 and len(drawn) == 800
    # Uniform would give the US 0.5 of 800 draws; the cap gives it 0.3 (standard error 0.016).
    assert 0.2 < us_share < 0.4
    shares = json.loads((out / train.RECORD).read_text(encoding="utf-8"))["country_shares"]
    assert shares["US"] == pytest.approx(0.3) and sum(shares.values()) == pytest.approx(1.0)


def test_main_without_a_cap_draws_exactly_as_s6d1_did(monkeypatch, tmp_path):
    batches: list[list[int]] = []

    _, out, _ = _main_with(monkeypatch, tmp_path, _recording_trainer(batches), max_steps=20)

    rng = np.random.default_rng(settings()["seed"])
    assert batches == [[int(j) for j in rng.integers(0, 20, size=4)] for _ in range(20)]
    shares = json.loads((out / train.RECORD).read_text(encoding="utf-8"))["country_shares"]
    assert shares["US"] == pytest.approx(0.5), "the shares are recorded even when nothing is capped"


def test_a_cap_below_one_over_the_countries_is_a_usage_error_before_the_trainer_exists(
    monkeypatch, tmp_path, capsys
):
    class NoTrainer:
        def __init__(self, *args, **kwargs):
            raise AssertionError("the trainer, and so the GPU, must not be touched")

    with pytest.raises(SystemExit):  # six countries cannot each hold under 1/6
        _main_with(monkeypatch, tmp_path, NoTrainer, max_country_share=0.1)

    assert "can't cap 6 groups" in capsys.readouterr().err
    assert not (tmp_path / "run").exists()


def test_the_wall_clock_stops_main_cleanly_and_saves(monkeypatch, tmp_path):
    monkeypatch.setattr(train, "CLOCK", Clock(tick=1.0))  # 30 s of a fake clock, one second a read

    code, out, logged = _main_with(
        monkeypatch, tmp_path, FakeTrainer, max_steps=1000, warmup_steps=2, wall_clock_minutes=0.5
    )

    result = json.loads((out / train.RECORD).read_text(encoding="utf-8"))
    assert code == 0 and result["stopped_by"] == "wall_clock" and 0 < result["steps"] < 1000
    assert (out / train.WEIGHTS).exists() and len(logged) == 1


def test_an_interrupt_is_saved_and_logged_but_exits_non_zero(monkeypatch, tmp_path):
    class Interrupted(FakeTrainer):
        def step(self, images, labels, learning_rate):
            if self.steps == 3:
                raise KeyboardInterrupt
            return super().step(images, labels, learning_rate)

    code, out, logged = _main_with(monkeypatch, tmp_path, Interrupted)

    result = json.loads((out / train.RECORD).read_text(encoding="utf-8"))
    assert code == 1 and (result["steps"], result["stopped_by"]) == (3, "interrupt")
    assert (out / train.WEIGHTS).exists() and (out / train.MANIFEST).exists() and len(logged) == 1


def test_a_run_that_completed_no_step_writes_and_logs_nothing(monkeypatch, tmp_path, capsys):
    monkeypatch.setattr(train, "CLOCK", Clock(tick=1e6))  # the bucket read ate the whole clock

    code, out, logged = _main_with(monkeypatch, tmp_path, FakeTrainer, wall_clock_minutes=1)

    assert code == 1 and logged == []
    assert not out.exists() or not any(out.iterdir())
    assert "after 0 steps" in capsys.readouterr().err


def test_a_checkpoint_that_does_not_read_back_equal_is_refused(monkeypatch, tmp_path, capsys):
    class BadRoundTrip(FakeTrainer):
        def save(self, out):
            super().save(out)
            return False

    code, out, logged = _main_with(monkeypatch, tmp_path, BadRoundTrip)

    assert code == 1 and logged == []
    assert not (out / train.MANIFEST).exists() and not (out / train.RECORD).exists()
    assert not (out / train.WEIGHTS).exists(), "the bad checkpoint is removed, so --out can be reused"
    assert "did not read back equal" in capsys.readouterr().err


def test_the_weights_are_saved_before_the_closing_check(monkeypatch, tmp_path):
    class InterruptedCheck(FakeTrainer):
        calls = 0

        def top5(self, images, labels):
            type(self).calls += 1
            if type(self).calls == 2:  # the closing check; the first is the opening one
                raise KeyboardInterrupt
            return super().top5(images, labels)

    with pytest.raises(KeyboardInterrupt):
        _main_with(monkeypatch, tmp_path, InterruptedCheck)

    assert (tmp_path / "run" / train.WEIGHTS).exists(), "a finished run's weights survive a Ctrl-C"


def test_a_val_size_beyond_the_split_is_refused_with_a_message(monkeypatch, tmp_path, capsys):
    with pytest.raises(SystemExit):
        _main_with(monkeypatch, tmp_path, FakeTrainer, val_size=500)
    assert "val_size 500" in capsys.readouterr().err
