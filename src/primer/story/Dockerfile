# The story area. One image runs locally and on Vertex AI, which is what makes a registered
# run reproducible (docs/adrs/where-model-training-happens.md).
#
# Build from the repository root, naming the commit, whether src/ had uncommitted changes, and the
# data pointers (an installed package has no .git, so `primer._git` reads PRIMER_GIT_SHA and the grid
# reads PRIMER_GIT_DIRTY and PRIMER_DVC_TAGS instead; without them a run records `unknown` and
# `unavailable`, PR #124 review F2):
#
#   docker build -f src/primer/story/Dockerfile \
#     --build-arg GIT_SHA=$(git rev-parse --short HEAD) \
#     --build-arg GIT_DIRTY=$(test -z "$(git status --porcelain -- src pyproject.toml README.md)" && echo false || echo true) \
#     --build-arg DVC_TAGS="$(python -m primer.story.grid --print-dvc-tags)" \
#     -t story:$(git rev-parse --short HEAD) .
#
# Run the grid with the git-ignored .local-data mounted at /work/.local-data. It holds the validation
# requests the grid reads (.local-data/story/validation_requests.jsonl, written by primer.story.data),
# and it is where the MLflow store (.local-data/mlflow.db, .local-data/mlartifacts) and the outputs
# (.local-data/story/grid) are written. .dockerignore keeps .local-data out of the image, so without
# the mount the run stops at a missing requests file and its MLflow runs vanish with the container.
# Pass --experiment yip-story-image: mlflow.db stores each experiment's artifact root as an absolute
# path, so the `yip-story` experiment a native run created points at a host path (/Users/..., C:/...)
# that the container would create inside itself and lose with --rm, as root on Linux (PR #124 review
# F3). An experiment of the image's own keeps /work/.local-data/mlartifacts, inside the mount, on any
# host, Windows included. The grid stops at start if an experiment's root does not match:
#
#   docker run --rm -v "$PWD/.local-data:/work/.local-data" -v "$HOME/.cache/huggingface:/hf" \
#     story:<sha> --owner <github-user> --experiment yip-story-image
#
# On a Linux host add `--user "$(id -u):$(id -g)"`, or the files written to .local-data belong to root
# (Docker Desktop on a Mac maps the owner itself).
#
# CPU only for now: the move to a CUDA base is slice S7 of docs/plans/story-generation-llm.md. The
# layout below is the part that has to be right whatever the base.
FROM python:3.11-slim

WORKDIR /work

# Everything the editable install reads must be present BEFORE pip runs: pyproject.toml names
# README.md as the project readme, and the package lives under src/. Installing first and copying
# afterwards produced an image with no `primer` package in it.
COPY pyproject.toml README.md ./
COPY src ./src

# CPU torch from PyTorch's own index, pinned to the serving image's version (serve.Dockerfile):
# PyPI's default Linux wheel bundles CUDA this base cannot use. Then the package with the `story`
# extra (transformers, mlflow, matplotlib), which the grid and `primer.story.train` need; `.[dev]`
# alone left them out (KAN-146). constraints.txt holds every other package, the extra's transitive
# ones included (tokenizers, huggingface-hub, safetensors), so a rebuild cannot pick up a new
# tokenizer or generation default and change the grid's numbers (PR #124 review F1). torch is already
# satisfied above, so pip keeps the CPU build. No `|| true`: a failed install must stop the build
# rather than leave an image that looks fine and has nothing installed.
RUN pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu "torch==2.15.0" \
 && pip install --no-cache-dir -c src/primer/story/constraints.txt -e ".[dev,story]"

ARG GIT_SHA=unknown
ARG GIT_DIRTY=
ARG DVC_TAGS=
ENV PRIMER_GIT_SHA=${GIT_SHA} \
    PRIMER_GIT_DIRTY=${GIT_DIRTY} \
    PRIMER_DVC_TAGS=${DVC_TAGS} \
    # Keep the model cache on a mount: these downloads are gigabytes, and on Windows hosts a long
    # default path hits the 260-character limit (docs/engineering/model-containers-on-windows.md).
    HF_HOME=/hf \
    # Print the grid's progress as it happens in `docker logs`, not when a buffer fills.
    PYTHONUNBUFFERED=1

# The container runs the zero-shot grid: train.py is a stub until QLoRA (slice S7). Pass grid.py's
# own arguments after the image name, e.g. `--owner <github-user>`. CI's smoke test imports
# primer.story.train directly, whatever the entrypoint.
ENTRYPOINT ["python", "-m", "primer.story.grid"]
