# yip-story: the story writer on Cloud Run, CPU only (KAN-39 deploy; DEPLOY.md).
#
# Not the area's training image (Dockerfile, KAN-146). Built by deploy/cloudbuild.yaml with the repo
# root as context, like every area image (it copies pyproject.toml, README.md and src/).
FROM python:3.11-slim

ENV PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    HF_HOME=/opt/hf

WORKDIR /app

# 1. Weights first, from the grid config alone, so this ~4 GB layer is rebuilt only when
#    story_grid.yaml changes (any edit to it, not only a pin), never on a code change.
#    Every pinned model (both), because the retraining job may switch between them with an env var
#    and no rebuild. The served weights are then fixed by the image digest, and a cold start reads
#    local disk instead of Hugging Face.
COPY src/primer/story/configs/story_grid.yaml /tmp/story_grid.yaml
COPY src/primer/story/deploy/prefetch.py /tmp/prefetch.py
RUN pip install "huggingface_hub==2.4.0" "pyyaml==6.0.3" \
 && python /tmp/prefetch.py /tmp/story_grid.yaml

# 2. CPU torch from PyTorch's own index: PyPI's default Linux wheel bundles CUDA (~2 GB more) that
#    Cloud Run CPU never uses. No `|| true`: a failed install must stop the build.
RUN pip install --index-url https://download.pytorch.org/whl/cpu "torch==2.15.0"

# 3. The package with the story and serving extras.
COPY pyproject.toml README.md ./
COPY src ./src
RUN pip install ".[story,story-serve]"

ENV HF_HUB_OFFLINE=1
RUN useradd --system --no-create-home primer
USER primer

EXPOSE 8080
# Shell form so Cloud Run's $PORT is honoured; exec so uvicorn gets SIGTERM directly. One worker: a
# generation uses every vCPU, and the service runs at concurrency 1.
CMD ["sh", "-c", "exec uvicorn primer.story.serve:app --host 0.0.0.0 --port ${PORT:-8080} --workers 1"]
