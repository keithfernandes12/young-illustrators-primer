"""The recording encoder the drawing tests run against. No weights, no network, no `torch`.

The recogniser's one dependency on a checkpoint sits behind `model.Encoder`, so every test injects
this instead. That is also what proves the seam is real: if `analyse` ever reached a tower
directly, these tests would need a 1.6 GB download to run.

A module rather than a conftest fixture because the tests use `RecordingEncoder` as a class --
several build one per case inside a loop.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from pathlib import Path
from types import SimpleNamespace

from primer.drawing.model import Encoding

#: A short vocabulary for tests that assert on specific labels. The real file has 345.
TEST_LABELS = ("cat", "dog", "house", "dragon", "tree", "sun", "boat")


class RecordingEncoder:
    """Returns the scores it was given and remembers how it was called.

    ``scores`` is positional, like the real encoding: index *i* is the prompt at index *i*. A test
    that wants "dog" to win puts the highest number at the index of "dog", which is exactly the
    pairing a reordering bug would break.
    """

    def __init__(self, scores: Sequence[float], dimensions: int = 4) -> None:
        self.scores = tuple(scores)
        self.dimensions = dimensions
        self.calls: list[tuple[bytes, tuple[str, ...]]] = []
        #: The `box` each call asked for, in call order; None is the whole drawing.
        self.boxes: list[object] = []

    def encode(self, image: bytes, prompts: Sequence[str], *, box: object = None) -> Encoding:
        self.calls.append((image, tuple(prompts)))
        self.boxes.append(box)
        return Encoding(
            confidences=self.scores,
            # Deterministic and already normalised in magnitude, so a test can assert on it.
            embedding=tuple(round(1 / (index + 2), 8) for index in range(self.dimensions)),
        )

    @property
    def prompts(self) -> tuple[str, ...]:
        """The prompts of the last call."""
        return self.calls[-1][1]


#: The characters MLflow accepts in a metric or param name (checked on the 3.x client's validators).
LEGAL = re.compile(r"^[A-Za-z0-9_\-. /]+$")


class FakeMlflow:
    """Stands in for the `mlflow` module: records each call the drawing loggers make, in order.

    Used through the `fake_mlflow` fixture in `conftest.py`. One fake for every test that checks what
    `tracking.log_run` logs, so a change to what it calls is made here and not in each test.
    """

    def __init__(self):
        self.calls: list[tuple] = []

    def set_experiment(self, name):
        self.calls.append(("experiment", name))

    def start_run(self, run_name=None, tags=None):
        self.calls.append(("start", run_name, dict(tags)))
        calls = self.calls

        class Run:
            info = SimpleNamespace(run_id="run-1")

            def __enter__(self):
                return self

            def __exit__(self, *exc):
                calls.append(("end",))
                return False

        return Run()

    def log_params(self, params):
        self.calls.append(("params", dict(params)))

    def log_metrics(self, metrics):
        self.calls.append(("metrics", dict(metrics)))

    def log_metric(self, name, value, step=None):
        self.calls.append(("point", name, value, step))

    def log_artifact(self, path, artifact_path=None):
        self.calls.append(("artifact", Path(path).name, artifact_path))


# ------------------------------------------------------------------------------ a candidate folder


def safetensors_bytes(names: Sequence[str] = ("weight",), padding: int = 0) -> bytes:
    """A valid safetensors file: a header naming one float32 scalar per tensor, then the data.

    ``padding`` appends bytes the header does not mention, to make a file big enough that reading
    it in chunks is a real act. Enough for the header reader, `read_candidate` and `file_sha256`;
    not for a real tower, which needs torch.
    """
    import json
    import struct

    header = {
        name: {"dtype": "F32", "shape": [1], "data_offsets": [4 * i, 4 * i + 4]}
        for i, name in enumerate(names)
    }
    raw = json.dumps(header).encode()
    return struct.pack("<Q", len(raw)) + raw + b"\0" * (4 * len(names)) + b"\0" * padding


def write_candidate(folder: Path, config, weights_bytes: bytes | None = None, **overrides) -> Path:
    """An S6d-1 checkpoint folder that matches ``config``: a manifest and a weights file."""
    import json

    from primer.drawing.model import CANDIDATE_MANIFEST, prompts_sha256

    folder.mkdir(parents=True, exist_ok=True)
    (folder / "vision.safetensors").write_bytes(
        safetensors_bytes() if weights_bytes is None else weights_bytes
    )
    manifest = {
        "weights": "vision.safetensors",
        "module": "vision_model",
        "encoder": config.encoder,
        "encoder_revision": config.encoder_revision,
        "prompt_template": config.prompt_template,
        "prompts_sha256": prompts_sha256(config.prompts()),
        "data_version": "v1.1",
        "steps": 300,
        "git_sha": "abc1234",
        "git_dirty": False,
    }
    manifest.update(overrides)
    (folder / CANDIDATE_MANIFEST).write_text(json.dumps(manifest), encoding="utf-8")
    return folder
