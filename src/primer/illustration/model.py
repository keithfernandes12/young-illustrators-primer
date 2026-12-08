"""The real illustration implementation. Weights load lazily, never at import time.

Importing this module must stay cheap: the serving layer imports every area, and a test that
imports it must not pull a checkpoint off disk or out of GCS. ``torch`` and ``diffusers`` are
imported only inside ``DiffusersPipeline``, and only when the first page is generated; they come
from the ``illustration`` extra (``pip install -e ".[illustration]"``), which ``ci.yml``'s test job
does not install; ``checks-by-type.yml``'s ``model-extras`` job does.

This is the pretrained baseline (KAN-42, plan slice S7a): Stable Diffusion 1.5 conditioned on the
child's sketch through ControlNet-Scribble, one image per page, written to a local folder or a
``gs://`` prefix. ``worker.py`` serves it over HTTP for Cloud Run (S7b). ``consistency()`` scores a
finished book with the stage 6 scorer (KAN-105). Versioned LoRA candidates load only when their
config binds the adapter bytes. IP-Adapter on characters and reposing remain outside this path;
see `docs/plans/mvp-cloud-deploy.md`.

Generated images are not safety-checked here. Diffusers' built-in checker is turned off because it
replaces a flagged image with a black one and reports nothing upward; the check belongs in serving,
after `illustrate()`, so its verdict reaches `Book.safety` (KAN-94). Until that lands, run this only
on synthetic inputs.
"""

from __future__ import annotations

import hashlib
import io
import logging
import re
import uuid
from collections.abc import Callable
from dataclasses import MISSING, dataclass, fields
from pathlib import Path
from typing import Any, Protocol
from urllib.parse import urlparse
from urllib.request import url2pathname

import yaml
from PIL import Image

from primer.drawing.interface import Character
from primer.illustration.consistency.scorer import ConsistencyResult, ConsistencyScorer
from primer.illustration.interface import Illustration
from primer.illustration.sketch import load_drawing, prepare_sketch

CONFIG_PATH = Path(__file__).parent / "configs" / "illustration_baseline.yaml"

#: Where pages may be written. Local folders for development and the smoke run; ``gs://`` on Cloud Run.
WRITABLE_SCHEMES = ("file", "gs")


@dataclass(frozen=True)
class IllustrationConfig:
    """The generation settings, read from `configs/illustration_baseline.yaml`."""

    base_model: str
    base_revision: str
    controlnet: str
    controlnet_revision: str
    seed: int
    steps: int
    guidance: float
    controlnet_scale: float
    size: int
    negative_prompt: str
    lora_sha256: str | None = None

    def __post_init__(self) -> None:
        if self.lora_sha256 is not None and (
            not isinstance(self.lora_sha256, str) or not re.fullmatch(r"[a-f0-9]{64}", self.lora_sha256)
        ):
            raise ValueError("LoRA must be bound by a full content SHA256")

    @classmethod
    def from_yaml(cls, path: Path = CONFIG_PATH) -> IllustrationConfig:
        raw = yaml.safe_load(path.read_text(encoding="utf-8"))
        return cls(
            **{
                f.name: raw[f.name] if f.default is MISSING else raw.get(f.name, f.default)
                for f in fields(cls)
            }
        )


@dataclass(frozen=True)
class GenerationRequest:
    """Everything one diffusion call needs. The control image is already white-on-black."""

    prompt: str
    negative_prompt: str
    control_image: Image.Image
    seed: int
    steps: int
    guidance: float
    controlnet_scale: float
    size: int


@dataclass(frozen=True)
class ModelVersion:
    """Which model produced a page: the pinned weights plus the exact settings file.

    The illustration stage trains nothing, so its versioned artifact is the config, not a checkpoint:
    two pages with the same ``config_sha256`` came from the same weights, seed and sampler settings.
    The code that runs them is the image's, which pins diffusers and transformers (see the Dockerfile).
    The worker reports this on ``/readyz`` and on every page, so a deployed revision can be matched to
    the config it was built from, and registration (``register.py``) will key on the same hash.
    """

    name: str
    config_sha256: str
    base_model: str
    base_revision: str
    controlnet: str
    controlnet_revision: str

    @classmethod
    def from_yaml(cls, path: Path = CONFIG_PATH) -> ModelVersion:
        data = path.read_bytes()
        raw = yaml.safe_load(data)
        return cls(
            name=raw["name"],
            config_sha256=hashlib.sha256(data).hexdigest(),
            base_model=raw["base_model"],
            base_revision=raw["base_revision"],
            controlnet=raw["controlnet"],
            controlnet_revision=raw["controlnet_revision"],
        )


def _write_gs(uri: str, data: bytes) -> None:
    import fsspec  # imported here so a local write never touches the GCS client

    with fsspec.open(uri, "wb") as handle:
        handle.write(data)


class Pipeline(Protocol):
    """One diffusion call. The real one wraps diffusers; tests pass a recording fake."""

    def __call__(self, request: GenerationRequest) -> Image.Image: ...


def keep_prompts_out_of_logs() -> None:
    """Raise diffusers' log threshold to ERROR, so no warning can carry page text to the logs.

    CLIP reads 77 tokens. When a prompt is longer, the ControlNet pipeline logs a WARNING that quotes
    the part it cut off -- the end of the page text -- and on Cloud Run stderr is Cloud Logging. Call
    this after diffusers is imported: its first logger sets the library's level from
    ``DIFFUSERS_VERBOSITY`` (default WARNING) once, and would undo an earlier setting.
    """
    logging.getLogger("diffusers").setLevel(logging.ERROR)


class DiffusersPipeline:
    """SD 1.5 + ControlNet-Scribble through diffusers, loaded on the first call.

    ``require_gpu`` makes ``load`` raise ``RuntimeError`` when CUDA is unavailable, instead of falling
    back to CPU. The worker sets it: on CPU every page would take minutes and time out, while
    ``/readyz`` said the model was ready. Local runs (``smoke.py``) leave it off and use MPS or CPU.
    """

    def __init__(
        self,
        config: IllustrationConfig,
        device: str | None = None,
        weights_dir: Path | None = None,
        *,
        require_gpu: bool = False,
    ) -> None:
        self.config = config
        self.device = device
        #: A versioned model directory: ``base/`` and ``controlnet/`` hold the pinned
        #: snapshots, so loading never reaches the Hub. None reads the Hugging Face cache instead.
        self.weights_dir = weights_dir
        self.require_gpu = require_gpu
        self._pipe: Any = None

    def check_device(self) -> None:
        """Pick the device, and raise ``RuntimeError`` when ``require_gpu`` is set and it is not CUDA.

        Run before any weights are read: by ``load``, and by the worker before it hashes a weights
        package, so an instance without its GPU fails without reading gigabytes first. A missing GPU,
        or a driver too old for this torch build's CUDA (torch then reports CUDA unavailable rather
        than failing), both land here.
        """
        import torch

        if self.device is None:
            self.device = (
                "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
            )
        if self.require_gpu and not self.device.startswith("cuda"):
            raise RuntimeError(f"a CUDA GPU is required, and the device is {self.device!r}")

    def load(self) -> None:
        if self._pipe is not None:
            return
        if self.config.lora_sha256 is not None:
            if self.weights_dir is None:
                raise ValueError("LoRA inference requires a verified versioned package")
            from primer.illustration.adapter import adapter_for_config

            adapter_for_config(self.weights_dir / "adapter", self.config)
        import torch
        from diffusers import ControlNetModel, StableDiffusionControlNetPipeline, UniPCMultistepScheduler

        keep_prompts_out_of_logs()
        self.check_device()
        assert self.device is not None
        # Always the fp16 files: they are the ones pinned, measured and cached, and the full-precision
        # files are another ~5 GB that an offline run cannot fetch. On CPU they are upcast to fp32,
        # because fp16 arithmetic on CPU is slow or unsupported.
        dtype = torch.float32 if self.device == "cpu" else torch.float16
        variant = "fp16"
        if self.weights_dir is None:
            sources: dict[str, Any] = {
                "controlnet": (self.config.controlnet, {"revision": self.config.controlnet_revision}),
                "base": (self.config.base_model, {"revision": self.config.base_revision}),
            }
        else:
            # Plain folders: no revision lookup, no lock files, so a read-only mount works.
            local = {"local_files_only": True}
            sources = {
                "controlnet": (str(self.weights_dir / "controlnet"), local),
                "base": (str(self.weights_dir / "base"), local),
            }
        controlnet_source, controlnet_options = sources["controlnet"]
        base_source, base_options = sources["base"]
        controlnet = ControlNetModel.from_pretrained(
            controlnet_source,
            variant=variant,
            torch_dtype=dtype,
            **controlnet_options,
        )
        pipe = StableDiffusionControlNetPipeline.from_pretrained(
            base_source,
            **base_options,
            variant=variant,
            controlnet=controlnet,
            torch_dtype=dtype,
            # See the module docstring: a silent black page is worse than no check at all.
            safety_checker=None,
            requires_safety_checker=False,
        ).to(self.device)
        pipe.scheduler = UniPCMultistepScheduler.from_config(pipe.scheduler.config)
        if self.config.lora_sha256 is not None:
            assert self.weights_dir is not None
            pipe.load_lora_weights(
                str(self.weights_dir / "adapter"),
                weight_name="pytorch_lora_weights.safetensors",
                adapter_name="kan42",
            )
            pipe.set_adapters("kan42", adapter_weights=1.0)
        pipe.set_progress_bar_config(disable=True)
        self._pipe = pipe

    def __call__(self, request: GenerationRequest) -> Image.Image:
        import torch

        self.load()
        # A CPU generator gives the same starting noise for a seed on every device. The image can
        # still differ slightly between devices, because fp16 arithmetic differs.
        generator = torch.Generator("cpu").manual_seed(request.seed)
        result = self._pipe(
            request.prompt,
            image=request.control_image,
            negative_prompt=request.negative_prompt,
            num_inference_steps=request.steps,
            guidance_scale=request.guidance,
            controlnet_conditioning_scale=request.controlnet_scale,
            generator=generator,
            height=request.size,
            width=request.size,
        )
        image: Image.Image = result.images[0]
        return image


@dataclass(frozen=True)
class RenderedPage:
    """A page plus what it was conditioned on, for the worker's quality signals. Never persisted."""

    illustration: Illustration
    control_image: Image.Image
    image: Image.Image


class IllustratorModel:
    """The production illustration implementation. Satisfies ``interface.Illustrator``.

    ``consistency()`` is the stage 6 score (KAN-105): each page against the character's
    parent-approved reference, through ``ConsistencyScorer``. The scorer is ``scorer`` when one is
    passed, otherwise ``consistency.embedders.default_scorer()``: the registered ``scorer.json`` named
    by ``$PRIMER_CONSISTENCY_SCORER``, or the pinned CLIP B/32 baseline with no threshold. Its weights
    load on the first book, not here.

    Each page is conditioned on the child's sketch: the in-memory ``sketch`` when serving passes it,
    otherwise the drawing re-read from ``drawing_ref``. The image is written under ``output_dir``
    with a random name -- never one derived from the drawing -- and returned as a ``file://`` URI, or
    as a ``gs://`` URI when ``output_dir`` is a ``gs://`` prefix.
    """

    def __init__(
        self,
        output_dir: Path | str,
        config: IllustrationConfig | None = None,
        *,
        pipeline: Pipeline | None = None,
        readers: dict[str, Callable[[str], bytes]] | None = None,
        gs_writer: Callable[[str, bytes], None] = _write_gs,
        new_id: Callable[[], str] = lambda: uuid.uuid4().hex,
        scorer: ConsistencyScorer | None = None,
    ) -> None:
        self._scorer = scorer
        # A plain path, a file:// URI or a gs:// prefix. Anything else is refused here, at
        # construction, rather than after the first page has spent its GPU time.
        self.output_prefix: str | None = None
        self.output_dir: Path | None = None
        scheme = (
            urlparse(str(output_dir)).scheme if isinstance(output_dir, str) and "://" in output_dir else ""
        )
        if scheme == "gs":
            self.output_prefix = str(output_dir).rstrip("/")
        elif scheme == "file":
            # url2pathname: a Windows file URI's path is `/C:/...`, which Path does not read as a drive.
            self.output_dir = Path(url2pathname(urlparse(str(output_dir)).path))
        elif scheme:
            raise ValueError(f"output scheme {scheme!r} is not writable; expected one of {WRITABLE_SCHEMES}")
        else:
            self.output_dir = Path(output_dir)
        self._gs_writer = gs_writer
        self.config = config or IllustrationConfig.from_yaml()
        self._pipeline = pipeline
        self._readers = readers
        self._new_id = new_id

    def pipeline(self) -> Pipeline:
        """The diffusion pipeline, created on first use so construction stays cheap."""
        if self._pipeline is None:
            self._pipeline = DiffusersPipeline(self.config)
        return self._pipeline

    def prompt(self, page_text: str, style: str, subject: str | None) -> str:
        parts = ["children's storybook illustration", f"{style} style", "bright colors"]
        if subject:
            parts.append(f"featuring a {subject}")
        parts.append(page_text.strip())
        return ", ".join(part for part in parts if part)

    def illustrate(
        self,
        page_index: int,
        page_text: str,
        style: str,
        subject: str | None = None,
        drawing_ref: str | None = None,
        sketch: bytes | None = None,
        characters: tuple[Character, ...] = (),
    ) -> Illustration:
        """One page, conditioned on the sketch. ``characters`` is unused until IP-Adapter lands."""
        return self.render(
            page_index, page_text, style, subject, drawing_ref, sketch, characters
        ).illustration

    def render(
        self,
        page_index: int,
        page_text: str,
        style: str,
        subject: str | None = None,
        drawing_ref: str | None = None,
        sketch: bytes | None = None,
        characters: tuple[Character, ...] = (),
    ) -> RenderedPage:
        """``illustrate()``, also returning the control image and the page, both in memory only."""
        if sketch is None:
            if not drawing_ref:
                raise ValueError("illustrate() needs the sketch, or a drawing_ref to read it from")
            sketch = load_drawing(drawing_ref, self._readers)

        request = GenerationRequest(
            prompt=self.prompt(page_text, style, subject),
            negative_prompt=self.config.negative_prompt,
            control_image=prepare_sketch(sketch, self.config.size),
            seed=self.config.seed,
            steps=self.config.steps,
            guidance=self.config.guidance,
            controlnet_scale=self.config.controlnet_scale,
            size=self.config.size,
        )
        image = self.pipeline()(request)

        illustration = Illustration(
            page_index=page_index,
            image_ref=self._write(image, f"page-{page_index:03d}-{self._new_id()}.png"),
            alt_text=page_text.strip(),
            subject=subject,
            conditioned_on_sketch=True,
            identity=None,  # no IP-Adapter yet, so no page is conditioned on a character identity
        )
        return RenderedPage(illustration, request.control_image, image)

    def _write(self, image: Image.Image, name: str) -> str:
        if self.output_prefix is not None:
            buffer = io.BytesIO()
            image.save(buffer, format="PNG")
            uri = f"{self.output_prefix}/{name}"
            self._gs_writer(uri, buffer.getvalue())
            return uri
        assert self.output_dir is not None
        self.output_dir.mkdir(parents=True, exist_ok=True)
        path = (self.output_dir / name).resolve()
        image.save(path, format="PNG")
        return path.as_uri()

    def consistency(self, illustrations: list[Illustration], characters: tuple[Character, ...] = ()) -> float:
        """The book's stage 6 score, 0..1. See ``consistency_result`` for what it is made of.

        Also writes the book's monitoring record (numbers only) as one JSON line to stdout, through
        ``consistency.monitor.log_book``. This is the one place the full result exists:
        ``build_book`` keeps only the float, which cannot tell an unjudged 0.0 from a judged one.
        """
        from primer.illustration.consistency.monitor import log_book

        result = self.consistency_result(illustrations, characters)
        log_book(result)
        return result.score

    def consistency_result(
        self, illustrations: list[Illustration], characters: tuple[Character, ...] = ()
    ) -> ConsistencyResult:
        """Each page against the closest parent-approved reference: score, per page, weakest page, verdict.

        Only references that ``has_approved_reference`` may be scored against, the same rule as
        IP-Adapter conditioning. An unapproved render, the child's crop and ``Character.embedding``
        (SigLIP 2, another space) are never used.

        A book with no approved reference is **not judged**: score 0.0 and ``consistent`` None even
        once a threshold exists, because there was nothing to hold the character to, which is not the
        same as a character that drifted. ``Book.complete`` does not depend on the score, so the book is
        still served. Pages are read in ``page_index`` order through the same vetted ``gs://`` /
        ``file://`` readers as the drawing, and the book is embedded in one batch.
        """
        references = [c.reference_image_ref for c in characters if c.has_approved_reference]
        pages = sorted(illustrations, key=lambda illustration: illustration.page_index)
        if not references or not pages:
            # No embedder is loaded for a book that cannot be judged.
            return ConsistencyResult(
                score=0.0, identity=tuple(0.0 for _ in pages), cohesion=None, judged=False
            )
        scorer = self._scorer
        if scorer is None:
            from primer.illustration.consistency.embedders import default_scorer

            scorer = self._scorer = default_scorer()
        return scorer.score(
            [load_drawing(ref, self._readers) for ref in references],
            [load_drawing(page.image_ref, self._readers) for page in pages],
        )
