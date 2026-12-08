"""Fine-tune the recogniser's vision tower, inside the training ADR's two caps (S6d-1).

    python -m primer.drawing.train --config src/primer/drawing/configs/drawing_baseline.yaml \\
        --data-version v1.1 --out .local-data/s6d1 [--train-config drawing_train.yaml] \\
        [--mlflow --owner NAME]

**The objective is the scoring arithmetic.** `SiglipEncoder.encode` scores a drawing as
``normalised image @ text.T * exp(logit_scale) + logit_bias`` against the 345 prompts of
``--config``'s template. Training uses exactly that, with SigLIP's own sigmoid loss (binary
cross-entropy against the one-hot label). Only the vision tower trains: the text tower is frozen and
its prompt features are computed once, and ``logit_scale`` / ``logit_bias`` stay as published, so a
candidate is scored by swapping in its vision weights and nothing else.

**Two caps, both required** (`docs/adrs/bounded-local-training-for-agents.md`, clause 2):
``max_steps`` from ``--train-config`` and a wall clock of at most 30 minutes counted from process
start, so the bucket read counts against it. A config missing either is refused before the bucket
is read. The wall clock gates the start of each step: the closing ``val`` check and the save run
after it, so a run can overrun it by their length. When either cap fires, or on Ctrl-C, the run
stops, saves what it has and says which stopped it (``stopped_by``). A capped run proves the wiring,
never the model.

**What is saved.** ``max_steps`` and ``wall_clock`` exit 0. ``interrupt`` saves and logs the weights
as they stand and exits 1 (a Ctrl-C inside an optimiser step can leave that step half applied). A
run that completed no step, or stopped on ``non_finite_loss``, writes and logs nothing and exits 1,
as does a checkpoint that does not read back equal. The weights are saved before the closing ``val``
check, so a Ctrl-C there still leaves them (but not the manifest). `SiglipTrainer.step` takes no
optimiser step on a non-finite loss or gradient, but a run that went non-finite is a bug or a
divergence, and its weights are not a candidate.

**Outputs**, all in ``--out``, which may not be inside the repository except under the gitignored
``.local-data/``: the vision weights (``vision.safetensors``), ``manifest.json`` (what S6d-2 needs
to load them) and ``train.json`` (the record: settings, loss history, the in-loop ``val`` check,
peak VRAM). With ``--mlflow`` the record is logged through `tracking.py` as kind ``train``; the
weights are never logged and never committed.

The loop (`run_loop`) takes the step as a function, so the caps, the stopping and the record are
tested without torch. ``torch`` and ``transformers`` are imported only inside `SiglipTrainer`.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from primer._git import git_state
from primer.data.config import REPO_ROOT
from primer.data.storage import Store
from primer.drawing.evaluate import (
    PACKAGE,
    add_mlflow_arguments,
    check_mlflow_arguments,
    hits_from_ranks,
    log_to_mlflow,
    scored,
    scored_under,
    write_atomic,
)
from primer.drawing.model import CONFIG_PATH, DrawingConfig, pooled, scaled_logits, text_features
from primer.drawing.preprocess import default_augment_config, default_prepare_config
from primer.drawing.render import default_config as default_render_config

ROOT = REPO_ROOT
TRAIN_CONFIG_PATH = PACKAGE / "configs" / "drawing_train.yaml"
#: The training ADR's wall-clock ceiling for an agent's local run, in minutes.
WALL_CLOCK_CEILING = 30
#: Where ``--out`` may be inside the repository: the gitignored local data folder, nowhere else.
LOCAL_OUT = ROOT / ".local-data"
WEIGHTS = "vision.safetensors"
MANIFEST = "manifest.json"
RECORD = "train.json"
#: The run's clock, read as ``CLOCK()`` so a test can replace it. Nothing else reads time.
CLOCK: Callable[[], float] = time.monotonic
#: The ways a run can stop that still leave weights worth saving. A non-finite loss is not one.
SAVED_STOPS = ("max_steps", "wall_clock", "interrupt")
#: The ways a run can stop that are the run doing what it was asked: exit 0.
CLEAN_STOPS = ("max_steps", "wall_clock")


@dataclass(frozen=True)
class TrainConfig:
    """The training settings, read from `configs/drawing_train.yaml`. Each one is logged as a param."""

    name: str
    max_steps: int
    wall_clock_minutes: float
    batch_size: int
    learning_rate: float
    weight_decay: float
    warmup_steps: int
    seed: int
    val_size: int
    val_seed: int
    log_every: int
    #: The most of the drawings trained on that any one country may supply (S6g's mitigation,
    #: `CARD.md` Slices; S6d-2a). None trains on `train` uniformly, as S6d-1 did. Optional in the
    #: yaml, so a config written before it still loads and means "off".
    max_country_share: float | None = None

    def __post_init__(self) -> None:
        share = self.max_country_share
        if share is not None and (
            isinstance(share, bool) or not isinstance(share, int | float) or not 0 < share <= 1
        ):
            raise ValueError(f"max_country_share must be null or above 0 and at most 1, not {share!r}")
        for field in ("max_steps", "batch_size", "val_size", "log_every"):
            value = getattr(self, field)
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(f"{field} must be a whole number of at least 1, not {value!r}")
        for field in ("seed", "val_seed"):
            value = getattr(self, field)
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ValueError(f"{field} must be a whole number of at least 0, not {value!r}")
        if isinstance(self.wall_clock_minutes, bool) or not 0 < self.wall_clock_minutes <= WALL_CLOCK_CEILING:
            raise ValueError(
                f"wall_clock_minutes must be above 0 and at most {WALL_CLOCK_CEILING} "
                f"(docs/adrs/bounded-local-training-for-agents.md, clause 2), not {self.wall_clock_minutes!r}"
            )
        if not 0 <= self.warmup_steps < self.max_steps:
            raise ValueError(
                f"warmup_steps must be at least 0 and below max_steps, not {self.warmup_steps!r}"
            )
        if not self.learning_rate > 0 or self.weight_decay < 0:
            raise ValueError("learning_rate must be above 0 and weight_decay at least 0")

    @classmethod
    def from_yaml(cls, path: Path = TRAIN_CONFIG_PATH) -> TrainConfig:
        raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        # Named first: a config without a cap is the one thing clause 2 forbids, so it gets its own
        # message rather than a bare KeyError.
        missing_caps = [cap for cap in ("max_steps", "wall_clock_minutes") if cap not in raw]
        if missing_caps:
            raise ValueError(
                f"{path} has no {' or '.join(missing_caps)}: an agent may train only inside both caps "
                "(docs/adrs/bounded-local-training-for-agents.md, clause 2)"
            )
        optional = {"max_country_share"}
        missing = [f.name for f in fields(cls) if f.name not in raw and f.name not in optional]
        if missing:
            raise ValueError(f"{path} lacks {missing}")
        return cls(**{f.name: raw[f.name] for f in fields(cls) if f.name in raw})


def country_sampling(frame: Any, max_share: float | None) -> tuple[Any, dict[str, float]]:
    """Each training drawing's probability of being drawn, and the countries' effective shares.

    ``max_share`` None gives ``(None, shares)``: sample uniformly, exactly as S6d-1 did, so its runs
    reproduce. Otherwise the weights are `primer.data.bias.capped_weights` over ``country_code``
    (read through `slices.slice_values`, a missing code as ``unknown``), so no country supplies more
    than ``max_share`` of the drawings in expectation. The shares returned are the ten largest,
    after the cap, for `train.json`.
    """
    from primer.data.bias import capped_weights, effective_shares
    from primer.drawing.slices import slice_values

    countries = slice_values(frame, "country_code").reset_index(drop=True)
    if max_share is None:
        return None, effective_shares(countries).to_dict()
    weights = capped_weights(countries, max_share)
    probabilities = (weights / weights.sum()).to_numpy()
    return probabilities, effective_shares(countries, weights).to_dict()


def learning_rate_at(step: int, config: TrainConfig) -> float:
    """Linear warm-up to ``learning_rate``, then linear decay to zero at ``max_steps``. ``step`` counts
    from 0."""
    if step < config.warmup_steps:
        return config.learning_rate * (step + 1) / config.warmup_steps
    remaining = config.max_steps - config.warmup_steps
    return config.learning_rate * max(0.0, (config.max_steps - step) / remaining)


# ------------------------------------------------------------------------------------------- loop


@dataclass
class LoopResult:
    steps: int
    stopped_by: str
    seconds: float
    #: ``(step, loss)`` every ``log_every`` steps, and at the last step.
    history: list[tuple[int, float]]


def run_loop(
    step: Callable[[int], float],
    *,
    max_steps: int,
    deadline: float,
    log_every: int,
    clock: Callable[[], float] = time.monotonic,
    started: float | None = None,
) -> LoopResult:
    """Call ``step(i)`` until ``max_steps`` or ``deadline`` (a ``clock`` reading), or Ctrl-C.

    ``step`` returns the batch's loss. The deadline is checked before each step, so a step is never
    started after it; a step already running finishes (one step is seconds, not minutes). A loss
    that is not finite stops the run: it is a bug or a divergence, and the steps after it would be
    noise. The loop only records it: keeping it out of the weights is ``step``'s job
    (`SiglipTrainer.step` takes no optimiser step on it), and `main` writes nothing for such a run.
    """
    started = clock() if started is None else started
    history: list[tuple[int, float]] = []
    done = 0
    stopped_by = "max_steps"
    loss = math.nan
    try:
        while done < max_steps:
            if clock() >= deadline:
                stopped_by = "wall_clock"
                break
            loss = step(done)
            done += 1
            if not math.isfinite(loss):
                stopped_by = "non_finite_loss"
                history.append((done, loss))
                break
            if done % log_every == 0:
                history.append((done, loss))
    except KeyboardInterrupt:
        stopped_by = "interrupt"
    if done and (not history or history[-1][0] != done) and math.isfinite(loss):
        history.append((done, loss))
    return LoopResult(steps=done, stopped_by=stopped_by, seconds=clock() - started, history=history)


def loss_fell(history: Sequence[tuple[int, float]], k: int = 3) -> bool | None:
    """Whether the mean of the last ``k`` logged losses is below the first ``k``. None if too short to say."""
    if len(history) < 2 * k:
        return None
    first = sum(loss for _, loss in history[:k]) / k
    last = sum(loss for _, loss in history[-k:]) / k
    return last < first


def top_k_hits(confidences: np.ndarray, labels: Sequence[int]) -> int:
    """How many rows rank their label within the top five, ties in vocabulary order.

    The ranking is `evaluate.scored`'s and the hit is `evaluate.hits_from_ranks`'s, so there is one
    definition of each. A row that is not finite is a miss here, where `scored` would raise.
    """
    ranks = [
        scored(row.tolist()).ranking.index(label) if np.isfinite(row).all() else sys.maxsize
        for row, label in zip(confidences, labels, strict=True)
    ]
    return sum(hits_from_ranks(ranks))


def _write_json(path: Path, value: Mapping[str, Any]) -> None:
    write_atomic(path, json.dumps(value, indent=2) + "\n")


# ---------------------------------------------------------------------------------------- trainer


def one_hot(labels: Sequence[int], classes: int) -> Any:
    """Targets for the sigmoid loss: 1 at each drawing's label, 0 at every other prompt."""
    import torch

    targets = torch.zeros(len(labels), classes)
    targets[torch.arange(len(labels)), torch.as_tensor(list(labels))] = 1.0
    return targets


class SiglipTrainer:
    """The vision tower of ``config``'s checkpoint, trained against its frozen prompt features."""

    def __init__(self, config: DrawingConfig, train: TrainConfig, device: str | None = None) -> None:
        import torch
        from transformers import AutoModel, AutoProcessor

        self.config, self.train_config = config, train
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.dtype = torch.bfloat16 if self.device == "cuda" else torch.float32
        self.processor = AutoProcessor.from_pretrained(config.encoder, revision=config.encoder_revision)
        # fp32 master weights: AdamW applied straight to bf16 weights rounds most updates away.
        # bf16 is used for the arithmetic only, under autocast.
        self.model = AutoModel.from_pretrained(
            config.encoder, revision=config.encoder_revision, dtype=torch.float32
        ).to(self.device)
        for parameter in self.model.parameters():
            parameter.requires_grad_(False)
        self.vision = self.model.vision_model
        for parameter in self.vision.parameters():
            parameter.requires_grad_(True)
        self.optimizer = torch.optim.AdamW(
            [p for p in self.vision.parameters() if p.requires_grad],
            lr=train.learning_rate,
            weight_decay=train.weight_decay,
        )
        self.text = self._text_features(config.prompts())
        if self.device == "cuda":
            torch.cuda.reset_peak_memory_stats()

    def _text_features(self, prompts: Sequence[str]) -> Any:
        return text_features(self.model, self.processor, self.config, prompts, self.device)

    def pixels(self, images: Sequence[Any]) -> Any:
        """The processor's tensor for prepared drawings, as `SiglipEncoder.encode` builds it."""
        return self.processor(images=list(images), return_tensors="pt")["pixel_values"].to(self.device)

    def logits(self, pixel_values: Any) -> Any:
        """``encode``'s scoring arithmetic, for a batch, in fp32 at the end."""
        import torch

        with torch.autocast(device_type=self.device, dtype=self.dtype, enabled=self.device == "cuda"):
            raw = pooled(self.model.get_image_features(pixel_values=pixel_values))
        return scaled_logits(raw.float(), self.text, self.model)[1]

    def step(self, images: Sequence[Any], labels: Sequence[int], learning_rate: float) -> float:
        import torch

        self.vision.train()
        for group in self.optimizer.param_groups:
            group["lr"] = learning_rate
        logits = self.logits(self.pixels(images))
        targets = one_hot(labels, logits.shape[1]).to(self.device)
        # SigLIP's loss: a sigmoid per (drawing, prompt) pair, summed over prompts, averaged over drawings.
        loss = torch.nn.functional.binary_cross_entropy_with_logits(logits, targets, reduction="sum") / len(
            labels
        )
        value = float(loss.detach())
        if not math.isfinite(value):
            # Backward on a NaN loss writes NaN into every gradient, and AdamW writes it into the tower.
            return value
        self.optimizer.zero_grad(set_to_none=True)
        loss.backward()
        # An infinite max norm only measures: nothing is clipped.
        grad_norm = float(torch.nn.utils.clip_grad_norm_(self.vision.parameters(), math.inf))
        if not math.isfinite(grad_norm):
            # A finite loss can still carry a non-finite gradient, and AdamW would write it into the tower.
            self.optimizer.zero_grad(set_to_none=True)
            return math.nan
        self.optimizer.step()
        return value

    def top5(self, images: Sequence[Any], labels: Sequence[int], batch: int = 64) -> float:
        import torch

        self.vision.eval()
        hits = 0
        with torch.no_grad():
            for start in range(0, len(images), batch):
                logits = self.logits(self.pixels(images[start : start + batch]))
                # Confidences, as `evaluate` ranks them: sigmoid saturates, so ties are real.
                confidences = torch.sigmoid(logits).cpu().numpy()
                hits += top_k_hits(confidences, labels[start : start + batch])
        return hits / len(images)

    def peak_vram_bytes(self) -> int | None:
        import torch

        return int(torch.cuda.max_memory_allocated()) if self.device == "cuda" else None

    def save(self, out: Path) -> bool:
        """Write the vision weights, read them back, and say whether every tensor came back equal."""
        import torch
        from safetensors.torch import load_file, save_file

        state = {
            name: tensor.detach().contiguous().cpu() for name, tensor in self.vision.state_dict().items()
        }
        path = out / WEIGHTS
        save_file(state, str(path))
        loaded = load_file(str(path))
        return loaded.keys() == state.keys() and all(torch.equal(loaded[k], state[k]) for k in state)


# ------------------------------------------------------------------------------------------- CLI


def check_out(out: Path) -> None:
    """Refuse an ``--out`` that would put weights where git could commit them."""
    resolved = out.resolve()
    if resolved.is_relative_to(ROOT) and not resolved.is_relative_to(LOCAL_OUT):
        raise ValueError(
            f"--out {out} is inside the repository; weights go outside it or under the gitignored "
            f"{LOCAL_OUT.relative_to(ROOT)}/, never where they could be committed"
        )
    if resolved.exists() and not resolved.is_dir():
        raise ValueError(f"--out {out} is a file, not a folder")
    if resolved.is_dir() and (resolved / WEIGHTS).exists():
        raise ValueError(
            f"--out {out} already holds {WEIGHTS}; use a new folder rather than overwrite a candidate"
        )


def check_labels(config: DrawingConfig) -> None:
    """Refuse a ``--config`` whose labels are not the dataset's.

    `data.read_dataset` indexes labels by the default config's vocabulary, while the prompts, logits
    and targets here come from ``--config``: with different labels the targets would be wrong with
    no error.
    """
    if config.labels() != DrawingConfig.from_yaml().labels():
        raise ValueError(
            "--config's labels differ from the default config's, which index the dataset; "
            "train against the dataset's own vocabulary"
        )


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="train", description="fine-tune the recogniser's vision tower (S6d-1)")
    p.add_argument("--config", type=Path, default=CONFIG_PATH, help="the scoring config (DrawingConfig yaml)")
    p.add_argument(
        "--train-config", type=Path, default=TRAIN_CONFIG_PATH, help="the training settings and caps"
    )
    p.add_argument("--data-version", required=True, help="the frozen data version, e.g. v1.1")
    p.add_argument("--out", required=True, type=Path, help="a new folder for the weights and the record")
    p.add_argument("--device", choices=("cpu", "cuda"), default=None, help="default: cuda if available")
    add_mlflow_arguments(p)
    return p


def build_record(
    *,
    config: DrawingConfig,
    train: TrainConfig,
    version: str,
    loop: LoopResult,
    val_top5_start: float,
    val_top5_end: float,
    trained_drawings: int,
    device: str,
    dtype: str,
    peak_vram_bytes: int | None,
    checkpoint_roundtrip: bool,
    git: tuple[str, bool | None],
    data_uri: str,
) -> dict[str, Any]:
    """``train.json``: everything the run did, in the shape `tracking.log_run` reads."""
    return {
        "stage": "drawing",
        "kind": "train",
        "data_version": version,
        "split": "train",
        "encoder": config.encoder,
        "encoder_revision": config.encoder_revision,
        "prompt_template": config.prompt_template,
        # device, dtype, scoring, prompt_count and prompts_sha256, as every other drawing file records
        # them, so `tracking.run_params` logs the same params and the runs compare.
        **scored_under(config, device, dtype),
        # What the drawings were rendered, augmented and prepared with, and where they were read from:
        # each changes the weights, and `tracking.run_params` logs them as ``preprocessing.<name>``.
        "preprocessing": {
            "prepare": asdict(default_prepare_config()),
            "augment": asdict(default_augment_config()),
            "render": asdict(default_render_config()),
        },
        "data_uri": data_uri,
        "git_sha": git[0],
        "git_dirty": git[1],
        "gate_eligible": False,
        "train_config": asdict(train),
        "steps": loop.steps,
        "stopped_by": loop.stopped_by,
        "seconds": round(loop.seconds, 1),
        # Draws, not distinct drawings: batches are sampled with replacement.
        "trained_drawings": trained_drawings,
        "history": [[step, loss] for step, loss in loop.history],
        "loss_fell": loss_fell(loop.history),
        "val_top5_start": val_top5_start,
        "val_top5_end": val_top5_end,
        "peak_vram_bytes": peak_vram_bytes,
        "checkpoint_roundtrip": checkpoint_roundtrip,
        "note": "a capped local run proves the wiring, not the model (training ADR, clause 2)",
    }


def main(argv: list[str] | None = None) -> int:
    started = CLOCK()
    cli = parser()
    args = cli.parse_args(argv)
    check_mlflow_arguments(cli, args)
    # Every refusal before the bucket: a bad cap, a bad --out or a bad scoring config costs nothing.
    try:
        train = TrainConfig.from_yaml(args.train_config)
        check_out(args.out)
        config = DrawingConfig.from_yaml(args.config)
        check_labels(config)
    except (OSError, ValueError, KeyError, TypeError) as error:
        cli.error(str(error))
    deadline = started + train.wall_clock_minutes * 60

    from primer.drawing.data import read_datasets

    # One catalog read for both splits: the frame is the whole frozen version, inside the clock.
    store = Store()
    splits = read_datasets(args.data_version, {"train": train.seed, "val": train.val_seed}, store=store)
    train_split, val_split = splits["train"], splits["val"]
    # How many countries the split has is known only once its frame is read, so this is the earliest
    # a cap below 1/(number of countries) can be refused: before the trainer is built and the GPU is
    # touched, as a usage error rather than a traceback.
    try:
        probabilities, country_shares = country_sampling(train_split.frame, train.max_country_share)
    except ValueError as error:
        cli.error(str(error))
    if train.val_size > len(val_split):
        cli.error(f"val_size {train.val_size} is more than the val split holds ({len(val_split)})")
    val_rng = np.random.default_rng(train.val_seed)
    val_items = [
        val_split[int(i)] for i in val_rng.choice(len(val_split), size=train.val_size, replace=False)
    ]
    val_images, val_labels = [image for image, _ in val_items], [label for _, label in val_items]

    trainer = SiglipTrainer(config, train, device=args.device)
    val_top5_start = trainer.top5(val_images, val_labels)
    rng = np.random.default_rng(train.seed)

    def draw() -> Any:
        # Uniform when the cap is off: the same call S6d-1 made, so its runs reproduce.
        if probabilities is None:
            return rng.integers(0, len(train_split), size=train.batch_size)
        return rng.choice(len(train_split), size=train.batch_size, p=probabilities)

    def step(i: int) -> float:
        # One epoch is far beyond any capped run, so drawings are sampled with replacement and the
        # augmentation seed stays the epoch-0 one.
        batch = [train_split[int(j)] for j in draw()]
        return trainer.step(
            [image for image, _ in batch], [label for _, label in batch], learning_rate_at(i, train)
        )

    loop = run_loop(
        step,
        max_steps=train.max_steps,
        deadline=deadline,
        log_every=train.log_every,
        clock=CLOCK,
        started=started,
    )
    if loop.stopped_by not in SAVED_STOPS or loop.steps == 0:
        print(
            f"stopped by {loop.stopped_by} after {loop.steps} steps: no weights, manifest or record "
            "written, nothing logged",
            file=sys.stderr,
        )
        return 1
    args.out.mkdir(parents=True, exist_ok=True)
    roundtrip = trainer.save(args.out)
    if not roundtrip:
        (args.out / WEIGHTS).unlink(missing_ok=True)  # not a candidate, and --out can be reused
        print(
            f"{WEIGHTS} did not read back equal to the trained weights: it was removed, and no "
            "manifest or record was written and nothing logged",
            file=sys.stderr,
        )
        return 1
    val_top5_end = trainer.top5(val_images, val_labels)
    git = git_state(PACKAGE)
    dtype = str(trainer.dtype).removeprefix("torch.")
    record = build_record(
        config=config,
        train=train,
        version=args.data_version,
        loop=loop,
        val_top5_start=val_top5_start,
        val_top5_end=val_top5_end,
        trained_drawings=loop.steps * train.batch_size,
        device=trainer.device,
        dtype=dtype,
        peak_vram_bytes=trainer.peak_vram_bytes(),
        checkpoint_roundtrip=roundtrip,
        git=git,
        data_uri=store.uri,
    )
    # Who the drawings trained on came from, after any cap: the ten largest countries' shares.
    record["country_shares"] = country_shares
    _write_json(
        args.out / MANIFEST,
        {
            "weights": WEIGHTS,
            "module": "vision_model",
            "encoder": config.encoder,
            "encoder_revision": config.encoder_revision,
            "prompt_template": config.prompt_template,
            "prompts_sha256": record["prompts_sha256"],
            "data_version": args.data_version,
            "steps": loop.steps,
            "git_sha": git[0],
            "git_dirty": git[1],
        },
    )
    _write_json(args.out / RECORD, record)
    print(
        f"{loop.steps} steps ({loop.stopped_by}, {loop.seconds:.0f}s): loss "
        f"{loop.history[0][1] if loop.history else 'n/a'}"
        f" -> {loop.history[-1][1] if loop.history else 'n/a'}; val top-5 {val_top5_start:.4f} -> "
        f"{val_top5_end:.4f}"
        f" on {train.val_size} drawings; peak VRAM {record['peak_vram_bytes']}; checkpoint round trip "
        f"{roundtrip}"
    )
    if args.mlflow:
        log_to_mlflow("train", record, args.out / RECORD, args.owner, "s6d1-train")
    return 0 if loop.stopped_by in CLEAN_STOPS else 1


if __name__ == "__main__":
    sys.exit(main())
