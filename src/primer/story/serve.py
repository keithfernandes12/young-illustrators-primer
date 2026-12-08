"""`yip-story`: the story writer behind HTTP, for Cloud Run (CPU). Deploy steps: `DEPLOY.md`.

    uvicorn primer.story.serve:app --host 0.0.0.0 --port 8080

- `GET /health` (and `/healthz`, which the shared `smoke_test.sh` calls) -- the served model, its
  pinned revision and the label **"best available, demo only, not gate-passing"**.
- `POST /story` -- a `StoryRequest` in, the story out. 200 with the story when all three retry checks
  pass (`writer.py`); 422 with `status: generation_failed` and the attempt outcomes when no attempt
  did. The writer never returns a story that failed a check, and neither does this endpoint.

Every request writes exactly one JSON log line (`telemetry.py`), with no child text.

The served configuration is `configs/story_serve.yaml`. Three environment variables may override it,
which is how a retrained choice is deployed without a code change: `STORY_MODEL` (must be one of the
pinned models in `story_grid.yaml`), `STORY_TEMPERATURE`, `STORY_MAX_NEW_TOKENS`.

`fastapi` comes from the `story-serve` extra; `create_app` imports it, so importing this module's
config helpers does not need it.
"""

# No `from __future__ import annotations`: FastAPI must resolve the request model, which is defined
# inside create_app (so this module imports without fastapi), from a real annotation, not a string.
import os
import sys
import time
import uuid
from collections.abc import Callable, Mapping
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import yaml

from primer.story.guardrails import AvoidListGuardrail
from primer.story.interface import StoryRequest
from primer.story.model import HFChatBackend, ModelSpec
from primer.story.telemetry import request_record, to_line
from primer.story.writer import GenerationSettings, LLMStoryWriter

CONFIGS = Path(__file__).parent / "configs"
DEFAULT_CONFIG = CONFIGS / "story_serve.yaml"
SERVICE = "yip-story"


@dataclass(frozen=True)
class ServeConfig:
    label: str
    gate_passing: bool
    spec: ModelSpec
    settings: GenerationSettings
    max_attempts: int
    production_metrics: dict[str, Any]

    def describe(self) -> dict[str, Any]:
        """What `/health` reports and every log line carries."""
        return {
            "service": SERVICE,
            "label": self.label,
            "gate_passing": self.gate_passing,
            "model": self.spec.name,
            "model_repo": self.spec.repo,
            "model_revision": self.spec.revision,
            "temperature": self.settings.temperature,
            "max_new_tokens": self.settings.max_new_tokens,
            "max_attempts": self.max_attempts,
        }


def pinned_models(grid_config: Path) -> dict[str, ModelSpec]:
    raw = yaml.safe_load(grid_config.read_text(encoding="utf-8"))
    return {m["name"]: ModelSpec(**m) for m in raw["models"]}


def load_serve_config(path: Path = DEFAULT_CONFIG, env: Mapping[str, str] | None = None) -> ServeConfig:
    """The serving config, with the `STORY_*` overrides applied. Refuses a model that is not pinned."""
    env = os.environ if env is None else env
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    models = pinned_models(path.parent / str(raw["models_from"]))
    name = env.get("STORY_MODEL") or str(raw["model"])
    if name not in models:
        raise ValueError(f"model {name!r} is not pinned in {raw['models_from']}; pinned: {sorted(models)}")
    settings = GenerationSettings(
        temperature=float(env.get("STORY_TEMPERATURE") or raw["temperature"]),
        max_new_tokens=int(env.get("STORY_MAX_NEW_TOKENS") or raw["max_new_tokens"]),
        top_p=float(raw["top_p"]),
        seed=int(raw["seed"]),
    )
    metrics = dict(raw.get("production_metrics") or {})
    if (name, settings.temperature, settings.max_new_tokens) != (
            str(raw["model"]), float(raw["temperature"]), int(raw["max_new_tokens"])):
        # The config's numbers were measured on the config's choice, not on an override; a retrained
        # choice's numbers are in the production record and the retrain verdict instead.
        metrics = {"note": "served configuration overrides story_serve.yaml; see the production record"}
    return ServeConfig(
        # A retrained choice carries its own label (the production record's, via deploy.sh), so /health
        # says what is served. gate_passing stays the config's: nothing on CPU is release-gated.
        label=env.get("STORY_LABEL") or str(raw["label"]), gate_passing=bool(raw["gate_passing"]),
        spec=models[name],
        settings=settings, max_attempts=int(raw["max_attempts"]),
        production_metrics=metrics,
    )


def default_writer(config: ServeConfig) -> LLMStoryWriter:
    """The real writer: the pinned Hugging Face model on CPU, loaded now rather than on first request,
    so a revision is ready before Cloud Run sends it traffic.

    Torch's thread count is set from `STORY_TORCH_THREADS` (the deploy passes the vCPU count): inside a
    container, torch can see the host's cores rather than the instance's and oversubscribe them.
    """
    import torch

    torch.set_num_threads(int(os.environ.get("STORY_TORCH_THREADS") or os.cpu_count() or 1))
    backend = HFChatBackend(config.spec, device="cpu")
    backend._load()
    return LLMStoryWriter(backend=backend, settings=config.settings, max_attempts=config.max_attempts)


def emit(line: str) -> None:
    print(line, file=sys.stdout, flush=True)


def create_app(
    config: ServeConfig | None = None,
    writer_factory: Callable[[ServeConfig], LLMStoryWriter] = default_writer,
    log: Callable[[str], None] = emit,
    clock: Callable[[], float] = time.perf_counter,
) -> Any:
    """The FastAPI app. Tests pass a writer over a scripted backend, a list's `append` as `log`, and a
    fake clock."""
    from contextlib import asynccontextmanager

    from fastapi import FastAPI
    from fastapi.responses import JSONResponse
    from pydantic import BaseModel, Field

    cfg = config or load_serve_config()
    state: dict[str, LLMStoryWriter] = {}
    # This endpoint is called directly, not through serving/book.py's build_book, so the request's free
    # text gets its own check before it reaches the model (review of PR #104 by rutvijsurti, #104-F6).
    # The avoid-list is the only check here: primer.safety's model is still a stub (CARD.md).
    input_guard = AvoidListGuardrail()

    class StoryIn(BaseModel):
        # Only Learn to Read (3-5) is built (presets.py); anything else is a 422 from validation.
        age: int = Field(ge=3, le=5)
        target_words: list[str] = Field(default_factory=list, max_length=10)
        prompt: str = Field(default="", max_length=500)
        character_name: str | None = Field(default=None, max_length=40)
        setting: str | None = Field(default=None, max_length=80)
        reading_level: float | None = Field(default=None, ge=0, le=12)

    @asynccontextmanager
    async def lifespan(_: Any) -> Any:
        state["writer"] = writer_factory(cfg)
        yield

    app = FastAPI(title="yip-story", lifespan=lifespan)
    served = cfg.describe()

    def health() -> dict[str, Any]:
        # Always "ok": the lifespan loads the model before the app takes requests, so there is no
        # "loading" state to report.
        return {"status": "ok", **served, "production_metrics": cfg.production_metrics}

    app.get("/health")(health)
    app.get("/healthz")(health)

    @app.post("/story")
    def story(body: StoryIn) -> Any:
        request = StoryRequest(
            prompt=body.prompt,
            age=body.age,
            target_words=tuple(w.strip() for w in body.target_words if w.strip()),
            character_name=body.character_name,
            setting=body.setting,
            reading_level=body.reading_level,
        )
        request_id = uuid.uuid4().hex
        start = clock()
        free_text = " ".join([body.prompt, body.character_name or "", body.setting or "", *body.target_words])
        verdict = input_guard.check(free_text)
        if verdict.flagged:
            # Refused before generation. The log and the body name the category only, never the word.
            log(to_line(request_record(request_id=request_id, request=request, report=None,
                                       latency_s=clock() - start, serving=served,
                                       refused_category=verdict.category or "unknown")))
            return JSONResponse(status_code=422, content={
                "status": "refused_input", "category": verdict.category, "request_id": request_id,
                "label": cfg.label, "model": cfg.spec.name})
        try:
            report = state["writer"].write_with_report(request)
        # Any failure is one 500 and one log line naming the class only: a message can echo the input.
        except Exception as exc:  # noqa: BLE001
            log(to_line(request_record(request_id=request_id, request=request, report=None,
                                       latency_s=clock() - start, serving=served, error=type(exc).__name__)))
            # The label rides on every answer, failures included, so no response reads as a gated model.
            return JSONResponse(status_code=500, content={"status": "error", "request_id": request_id,
                                                          "label": cfg.label, "model": cfg.spec.name})
        latency = clock() - start
        log(to_line(request_record(request_id=request_id, request=request, report=report,
                                   latency_s=latency, serving=served)))
        common = {"request_id": request_id, "label": cfg.label, "model": cfg.spec.name,
                  "attempts": [asdict(a) for a in report.attempts], "latency_s": round(latency, 3)}
        if report.story is None:
            return JSONResponse(status_code=422, content={"status": "generation_failed", **common})
        return {"status": "ok", "story": {"title": report.story.title, "pages": list(report.story.pages)},
                **common}

    return app


def __getattr__(name: str) -> Any:
    """`primer.story.serve:app` for uvicorn, built on first access so importing this module is cheap."""
    if name == "app":
        return create_app()
    raise AttributeError(name)

