"""IllustratorModel: the sketch reaches the diffusion call, and a page reference comes back.

A recording pipeline stands in for diffusers, so nothing here loads weights or reaches the network.
"""

import logging
import re
import subprocess
import sys
import types
from io import BytesIO
from pathlib import Path
from urllib.parse import urlparse
from urllib.request import url2pathname

import pytest
from PIL import Image

from primer.drawing.interface import Character
from primer.illustration.interface import Illustration, Illustrator
from primer.illustration.model import (
    DiffusersPipeline,
    GenerationRequest,
    IllustrationConfig,
    IllustratorModel,
    keep_prompts_out_of_logs,
)
from primer.illustration.sketch import prepare_sketch

SRC = Path(__file__).resolve().parents[2] / "src" / "primer" / "illustration"


class RecordingPipeline:
    def __init__(self) -> None:
        self.requests: list[GenerationRequest] = []

    def __call__(self, request: GenerationRequest) -> Image.Image:
        self.requests.append(request)
        return Image.new("RGB", (request.size, request.size), (200, 220, 255))


@pytest.fixture
def pipeline() -> RecordingPipeline:
    return RecordingPipeline()


@pytest.fixture
def model(tmp_path, pipeline) -> IllustratorModel:
    return IllustratorModel(tmp_path / "pages", pipeline=pipeline, new_id=lambda: "fixed")


def _control_pixels(request: GenerationRequest) -> bytes:
    return request.control_image.convert("L").tobytes()


def test_the_model_satisfies_the_illustrator_contract(model):
    assert isinstance(model, Illustrator)


def test_the_in_memory_sketch_conditions_the_generation(model, pipeline, child_style_sketch):
    page = model.illustrate(0, "a house on a cloud", "crayon", "house", sketch=child_style_sketch)

    [request] = pipeline.requests
    expected = prepare_sketch(child_style_sketch, model.config.size)
    assert _control_pixels(request) == expected.convert("L").tobytes()
    assert page.conditioned_on_sketch


def test_without_bytes_the_sketch_is_read_from_the_drawing_ref(tmp_path, model, pipeline, child_style_sketch):
    upload = tmp_path / "upload.png"
    upload.write_bytes(child_style_sketch)

    model.illustrate(0, "a house on a cloud", "crayon", "house", drawing_ref=upload.as_uri())

    [request] = pipeline.requests
    assert _control_pixels(request) == prepare_sketch(child_style_sketch, 512).convert("L").tobytes()


def test_the_in_memory_sketch_wins_over_re_reading_the_ref(tmp_path, pipeline, child_style_sketch):
    """`drawing_ref` is the durable handle for the same image; it is not read when bytes are here."""

    def must_not_read(ref: str) -> bytes:
        raise AssertionError("the drawing was re-read although the bytes were passed")

    model = IllustratorModel(
        tmp_path, pipeline=pipeline, readers={"gs": must_not_read, "file": must_not_read}
    )
    model.illustrate(0, "p", "crayon", drawing_ref="gs://drawings/d1.png", sketch=child_style_sketch)
    assert len(pipeline.requests) == 1


def test_a_page_with_neither_sketch_nor_ref_is_refused(model, pipeline):
    with pytest.raises(ValueError, match="sketch"):
        model.illustrate(0, "a page", "crayon")
    assert pipeline.requests == [], "nothing is generated without the child's drawing"


def test_the_page_reference_points_at_the_written_image(tmp_path, model, child_style_sketch):
    page = model.illustrate(3, "a house on a cloud", "crayon", "house", sketch=child_style_sketch)

    assert isinstance(page, Illustration)
    assert page.page_index == 3
    parsed = urlparse(page.image_ref)
    assert parsed.scheme == "file"
    written = Path(url2pathname(parsed.path))  # `/C:/...` on Windows is not a drive path
    assert written.parent == (tmp_path / "pages").resolve()
    assert written.name == "page-003-fixed.png"
    with Image.open(written) as image:
        assert image.size == (512, 512)


def test_the_page_is_not_named_after_the_drawing(tmp_path, model, child_style_sketch):
    """A child's drawing must not leak into an object name, even through its file name."""
    upload = tmp_path / "zip-the-dragon-by-maya.png"
    upload.write_bytes(child_style_sketch)

    page = model.illustrate(0, "p", "crayon", drawing_ref=upload.as_uri())
    assert "zip" not in page.image_ref and "maya" not in page.image_ref


def test_the_baseline_settings_reach_the_diffusion_call(model, pipeline, child_style_sketch):
    model.illustrate(0, "a house on a cloud", "soft watercolor", "house", sketch=child_style_sketch)

    [request] = pipeline.requests
    config = IllustrationConfig.from_yaml()
    assert (request.seed, request.steps, request.guidance, request.controlnet_scale, request.size) == (
        config.seed,
        config.steps,
        config.guidance,
        config.controlnet_scale,
        config.size,
    )
    assert "a house on a cloud" in request.prompt
    assert "featuring a house" in request.prompt
    assert "soft watercolor style" in request.prompt
    assert request.negative_prompt == config.negative_prompt


def test_a_page_without_a_recognised_subject_still_gets_a_prompt(model, pipeline, child_style_sketch):
    model.illustrate(0, "a sunny day", "crayon", None, sketch=child_style_sketch)
    assert "None" not in pipeline.requests[0].prompt


def test_no_identity_is_claimed_without_ip_adapter(model, child_style_sketch):
    """Characters are accepted but not conditioned on yet, so the page must not say otherwise."""
    cat = Character(label="cat", confidence=1.0, embedding=(0.1, 0.2))
    page = model.illustrate(0, "p", "crayon", "cat", sketch=child_style_sketch, characters=(cat,))
    assert page.identity is None


def test_the_config_pins_the_measured_model_revisions():
    config = IllustrationConfig.from_yaml()
    assert config.base_model == "stable-diffusion-v1-5/stable-diffusion-v1-5"
    assert config.controlnet == "lllyasviel/control_v11p_sd15_scribble"
    assert len(config.base_revision) == 40 and len(config.controlnet_revision) == 40


def test_importing_the_model_loads_no_ml_framework():
    """Serving imports every area; torch and diffusers must wait until a page is generated.

    The frameworks are blocked outright rather than looked for afterwards: `ci.yml`'s test job does
    not install them (`checks-by-type.yml` does), so "not in sys.modules" would hold there even if
    model.py imported torch at the top.
    """
    code = (
        "import sys\n"
        "for name in ('torch', 'diffusers', 'transformers'):\n"
        "    sys.modules[name] = None  # any import of it now raises ImportError\n"
        "import primer.illustration.model, primer.illustration.smoke\n"
    )
    result = subprocess.run([sys.executable, "-c", code], check=False, capture_output=True, text=True)
    assert result.returncode == 0, f"importing the area pulled in an ML framework:\n{result.stderr}"


class _Recorder:
    """Stands in for a diffusers class: records `from_pretrained` calls, returns a fake pipeline."""

    def __init__(self, calls: list[tuple[str, dict]]) -> None:
        self.calls = calls

    def from_pretrained(self, name, **kwargs):
        self.calls.append((name, kwargs))
        return _FakeDiffusersPipe()

    def from_config(self, config):
        return "scheduler"


class _FakeDiffusersPipe:
    scheduler = types.SimpleNamespace(config={})

    def to(self, device):
        self.device = device
        return self

    def set_progress_bar_config(self, **kwargs):
        pass


@pytest.fixture
def stub_frameworks(monkeypatch):
    """Fake `torch` and `diffusers` modules, so `DiffusersPipeline.load()` runs with no weights."""
    calls: list[tuple[str, dict]] = []
    torch = types.ModuleType("torch")
    torch.float16, torch.float32 = "float16", "float32"
    torch.cuda = types.SimpleNamespace(is_available=lambda: False)
    torch.backends = types.SimpleNamespace(mps=types.SimpleNamespace(is_available=lambda: False))
    diffusers = types.ModuleType("diffusers")
    recorder = _Recorder(calls)
    diffusers.ControlNetModel = recorder
    diffusers.StableDiffusionControlNetPipeline = recorder
    diffusers.UniPCMultistepScheduler = recorder
    monkeypatch.setitem(sys.modules, "torch", torch)
    monkeypatch.setitem(sys.modules, "diffusers", diffusers)
    return calls


@pytest.mark.parametrize("device,dtype", [("cpu", "float32"), ("mps", "float16"), ("cuda", "float16")])
def test_every_device_loads_the_pinned_fp16_files(stub_frameworks, device, dtype):
    """Only the fp16 files are pinned and cached; a CPU run asking for fp32 files fails offline."""
    config = IllustrationConfig.from_yaml()
    DiffusersPipeline(config, device=device).load()

    controlnet, base = stub_frameworks
    assert controlnet[0] == config.controlnet and base[0] == config.base_model
    for _, kwargs in (controlnet, base):
        assert kwargs["variant"] == "fp16"
        assert kwargs["torch_dtype"] == dtype
    assert controlnet[1]["revision"] == config.controlnet_revision
    assert base[1]["revision"] == config.base_revision
    assert base[1]["safety_checker"] is None, "see model.py: the check belongs in serving (KAN-94)"


def test_a_weights_package_is_loaded_from_its_folders_never_the_hub(stub_frameworks, tmp_path):
    """On Cloud Run the package is a read-only mount: no revision lookup, no network, no lock files."""
    DiffusersPipeline(IllustrationConfig.from_yaml(), weights_dir=tmp_path).load()

    (controlnet, controlnet_kwargs), (base, base_kwargs) = stub_frameworks
    assert controlnet == str(tmp_path / "controlnet") and base == str(tmp_path / "base")
    for kwargs in (controlnet_kwargs, base_kwargs):
        assert kwargs["local_files_only"] is True
        assert "revision" not in kwargs
        assert kwargs["variant"] == "fp16"


def test_without_a_gpu_the_pipeline_falls_back_to_cpu(stub_frameworks):
    pipeline = DiffusersPipeline(IllustrationConfig.from_yaml())
    pipeline.load()
    assert pipeline.device == "cpu"


def test_a_pipeline_that_requires_a_gpu_refuses_to_load_without_one(stub_frameworks):
    """The worker's setting: on CPU it would say ready and then time out on every page."""
    with pytest.raises(RuntimeError, match="CUDA GPU is required"):
        DiffusersPipeline(IllustrationConfig.from_yaml(), require_gpu=True).load()

    assert stub_frameworks == [], "refused before any weights were read"


def test_a_pipeline_that_requires_a_gpu_loads_on_one(stub_frameworks, monkeypatch):
    monkeypatch.setattr(sys.modules["torch"].cuda, "is_available", lambda: True)
    pipeline = DiffusersPipeline(IllustrationConfig.from_yaml(), require_gpu=True)

    pipeline.load()

    assert pipeline.device == "cuda"


@pytest.fixture
def diffusers_log_level():
    """Put the `diffusers` logger's level back, so one test's setting does not leak into the next."""
    logger = logging.getLogger("diffusers")
    level = logger.level
    logger.setLevel(logging.NOTSET)
    yield logger
    logger.setLevel(level)


def test_loading_keeps_the_prompt_truncation_warning_out_of_the_logs(stub_frameworks, diffusers_log_level):
    """CLIP reads 77 tokens; diffusers logs the cut-off end of a longer prompt -- the page text."""
    truncation = logging.getLogger("diffusers.pipelines.controlnet.pipeline_controlnet")
    assert truncation.isEnabledFor(logging.WARNING), "precondition: the warning would be logged"

    DiffusersPipeline(IllustrationConfig.from_yaml()).load()

    assert not truncation.isEnabledFor(logging.WARNING)
    assert truncation.isEnabledFor(logging.ERROR), "real errors still reach the log"


def test_the_real_diffusers_pipeline_loggers_stay_silenced(diffusers_log_level):
    """Against the installed diffusers: its loggers sit under `diffusers`, and a later import keeps it."""
    pytest.importorskip("diffusers", reason="diffusers comes from the `illustration` extra; CI omits it")
    from diffusers.pipelines.controlnet import pipeline_controlnet

    keep_prompts_out_of_logs()
    from diffusers.pipelines.stable_diffusion import pipeline_stable_diffusion

    for module in (pipeline_controlnet, pipeline_stable_diffusion):
        assert not module.logger.isEnabledFor(logging.WARNING), module.__name__


def test_the_image_pins_the_libraries_that_decide_the_output():
    """ModelVersion promises one config hash, one output; a rebuild must not change the libraries."""
    text = (SRC / "Dockerfile").read_text(encoding="utf-8")
    code = "\n".join(line for line in text.splitlines() if not line.strip().startswith("#"))
    # The pins live in the constraints file the install is run against (`pip install -c ...`).
    constraints = SRC.parents[2] / "infra" / "illustration" / "constraints.txt"
    assert "COPY infra/illustration/constraints.txt" in code and " -c " in code, (
        "the install is not constrained"
    )
    pins = constraints.read_text(encoding="utf-8")
    for library in ("diffusers", "transformers", "accelerate"):
        assert re.search(rf"^{library}==\d", pins, re.MULTILINE), f"{library} is not pinned in the image"


def test_build_book_completes_a_book_with_the_model_now_consistency_is_wired(
    model, child_style_sketch, monkeypatch
):
    """build_book calls consistency() on every book (KAN-105). With no approved reference -- every book
    until references are rendered -- the book is complete, scores 0.0, and no embedder is loaded."""
    from primer.drawing.interface import FakeDrawingRecognizer
    from primer.illustration.consistency import embedders
    from primer.readability.interface import FakeReadabilityScorer
    from primer.safety.interface import FakeSafetyClassifier
    from primer.serving.book import build_book
    from primer.speech.interface import FakeSpeechSynthesizer
    from primer.story.interface import FakeStoryWriter, StoryRequest

    def no_weights(**options):
        raise AssertionError("a book with nothing to judge must not load the consistency embedder")

    monkeypatch.setattr(embedders, "default_scorer", no_weights)
    book = build_book(
        request=StoryRequest(prompt="a house on a hill", age=5, target_words=("house",)),
        drawing=child_style_sketch,
        drawing_ref="gs://yip-drawings/test/house.png",
        recognizer=FakeDrawingRecognizer(label="house"),
        writer=FakeStoryWriter(),
        scorer=FakeReadabilityScorer(grade_value=1.0),
        classifier=FakeSafetyClassifier(),
        illustrator=model,
        synthesizer=FakeSpeechSynthesizer(),
    )
    assert book.complete
    assert book.consistency == 0.0
    assert model.consistency([]) == 0.0


def test_style_and_subject_precede_long_page_text(model, pipeline, child_style_sketch):
    text = "The house floated across the sky. " * 40
    model.illustrate(0, text, "watercolor", subject="house", sketch=child_style_sketch)
    prompt = pipeline.requests[0].prompt
    assert prompt.startswith("children's storybook illustration, watercolor style")
    assert prompt.index("featuring a house") < prompt.index(text.strip())


def test_vignetted_paper_keeps_only_the_ink():
    image = Image.new("L", (400, 300))
    image.putdata(
        [
            round(235 - 65 * ((x - 200) ** 2 / 200**2 + (y - 150) ** 2 / 150**2) / 2)
            for y in range(300)
            for x in range(400)
        ]
    )
    _outline(image, 30, (140, 110, 260, 210))  # a drawing-sized house body, about 1.6% of the photo
    _outline(image, 30, (180, 150, 220, 210))  # and its door
    control = prepare_sketch(_png(image)).convert("L")
    assert control.getpixel((0, 256)) == 0
    assert 0 < control.histogram()[255] < control.width * control.height * 0.06


def _outline(image: Image.Image, ink: int, box: tuple[int, int, int, int], width: int = 4) -> None:
    """A rectangle's outline, pasted as four strips: no rasteriser outside `primer.drawing.render`."""
    x0, y0, x1, y1 = box
    for strip in (
        (x0, y0, x1, y0 + width),
        (x0, y1 - width, x1, y1),
        (x0, y0, x0 + width, y1),
        (x1 - width, y0, x1, y1),
    ):
        image.paste(ink, strip)


def test_a_dark_object_in_frame_does_not_erase_a_pencil_drawing():
    # A pen on the page is the darkest thing in the photo. Judging "strongest ink" from too few pixels
    # sets the threshold from the pen alone, and the grey pencil falls below it.
    image = Image.new("L", (400, 300), 235)
    _outline(image, 170, (140, 110, 260, 210))
    image.paste(0, (20, 250, 120, 258))  # the pen, 0.7% of the photo
    control = prepare_sketch(_png(image)).convert("L")
    # The house body's top edge: y 110 of 300, padded by 50 and scaled by 512/400.
    assert control.crop((200, 200, 300, 212)).getextrema()[1] == 255


def test_alt_text_is_the_whole_page_text(model, child_style_sketch):
    text = "  The little house floated across the sky until it found a soft cloud to rest on.  "
    page = model.illustrate(0, text, "watercolor", sketch=child_style_sketch)
    assert page.alt_text == text.strip()


def test_dark_table_covering_much_of_the_photo_is_refused():
    image = Image.new("L", (400, 300), 105)
    image.paste(235, (30, 30, 370, 270))
    image.paste(30, (170, 130, 230, 136))
    buffer = BytesIO()
    image.save(buffer, format="PNG")
    with pytest.raises(ValueError, match="more than 25%"):
        prepare_sketch(buffer.getvalue())


def _png(image: Image.Image) -> bytes:
    buffer = BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue()


def test_thin_strip_of_dark_table_is_refused_rather_traced():
    # Under the 25% cap on its own: the table is a thin frame, which would become a white border.
    image = Image.new("L", (400, 300), 105)
    image.paste(235, (12, 12, 388, 288))
    image.paste(30, (170, 130, 230, 136))
    with pytest.raises(ValueError, match="edge of the drawing"):
        prepare_sketch(_png(image))


def test_page_coloured_in_past_half_is_refused_rather_traced_inside_out():
    # The median is the ink here, so the paper margin would be read as the stroke.
    image = Image.new("L", (400, 300), 240)
    image.paste(50, (20, 20, 380, 280))
    image.paste(240, (40, 147, 360, 153))
    with pytest.raises(ValueError, match="edge of the drawing"):
        prepare_sketch(_png(image))


def test_lines_that_run_off_the_page_are_kept(scribble_style_sketch):
    # Like the baseline sketch's sun rays: a few strokes touching the edge is a drawing, not a frame.
    image = Image.open(BytesIO(scribble_style_sketch)).convert("L")
    image.paste(255, (0, 60, 40, 64))
    image.paste(255, (196, 0, 200, 30))
    control = prepare_sketch(_png(image)).convert("L")
    # The 200x120 sketch is padded to 200x200 (40 px above), then scaled by 2.56: y 60-64 lands at 256-266.
    assert control.crop((0, 250, 8, 272)).getextrema()[1] == 255


def test_a_file_uri_output_writes_locally(tmp_path, pipeline, child_style_sketch):
    model = IllustratorModel((tmp_path / "pages").as_uri(), pipeline=pipeline, new_id=lambda: "fixed")

    page = model.illustrate(0, "a house on a cloud", "crayon", "house", sketch=child_style_sketch)

    assert page.image_ref == (tmp_path / "pages" / "page-000-fixed.png").resolve().as_uri()


def test_an_output_scheme_it_cannot_write_is_refused_before_any_page(pipeline):
    with pytest.raises(ValueError, match="output scheme 's3' is not writable"):
        IllustratorModel("s3://bucket/pages", pipeline=pipeline)
