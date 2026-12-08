# The illustration area: the yip-illustrate GPU worker on Cloud Run (mvp-cloud-deploy S7b), and the
# same image for local runs, so what is measured locally is what is served.
#
# Build from the repository root, from a clean checkout, naming the commit (an installed package has
# no .git, so `primer._git` reads PRIMER_GIT_SHA instead):
#
#   docker build -f src/primer/illustration/Dockerfile --build-arg GIT_SHA=$(git rev-parse --short HEAD) \
#     -t illustration:$(git rev-parse --short HEAD) .
#
# Run the worker locally against cached weights (Git Bash on Windows, for the GPU):
#
#   docker run --gpus all -p 8080:8080 -v "$HF_HOME:/hf" -e HF_HUB_OFFLINE=1 \
#     -v "$PWD/.local-data:/data" illustration:<sha> \
#     primer.illustration.worker --output-uri /data/pages --allow-file-refs
#
# No NVIDIA base image: PyTorch's CUDA wheels carry their own CUDA runtime, so the host needs only
# the driver (a member's GPU through Docker Desktop, or the L4 on Cloud Run).
FROM python:3.13-slim AS runtime

WORKDIR /work

# The shared layer, first and on its own, with the same line as the drawing image: identical layers
# are stored once in Artifact Registry for every area (model-development.md, "Six copies of a
# multi-gigabyte CUDA image").
RUN pip install --no-cache-dir torch==2.14.1 --index-url https://download.pytorch.org/whl/cu130

# Everything the editable install reads must be present BEFORE pip runs: pyproject.toml names
# README.md as the project readme, and the package lives under src/. Installing first and copying
# afterwards produced an image with no `primer` package in it.
COPY pyproject.toml README.md ./
COPY src ./src
COPY infra/illustration/constraints.txt /tmp/illustration-constraints.txt

# The diffusion stack, plus stage 6's scorer, called by `consistency()` (KAN-105). torch is
# already satisfied above, so pip keeps the CUDA build. No `|| true`: a failed install must stop the
# build rather than leave an image that looks fine and has nothing installed.
#
# diffusers, transformers and accelerate are pinned by infra/illustration/constraints.txt, to the
# versions the KAN-42 baseline was measured with. ModelVersion promises that one config hash means one
# output; the extra's ranges would let a rebuild pick up a new scheduler or tokenizer and change the
# pages under the same hash. Bump them there deliberately, together with a re-run of the smoke check.
RUN pip install --no-cache-dir -c /tmp/illustration-constraints.txt -e ".[illustration,consistency]"
RUN pip check

ARG GIT_SHA=unknown
ENV PRIMER_GIT_SHA=${GIT_SHA} \
    # The weights cache. On Cloud Run a Cloud Storage FUSE volume of the pinned snapshots is mounted
    # here, with HF_HUB_OFFLINE=1, so a cold start never downloads from the Hub. Locally, mount your
    # own cache; on Windows a long default path hits the 260-character limit
    # (docs/engineering/model-containers-on-windows.md).
    HF_HOME=/hf \
    PYTHONUNBUFFERED=1 \
    PORT=8080

EXPOSE 8080

# The worker by default; local runs override the command (e.g. `primer.illustration.smoke`).
ENTRYPOINT ["python", "-m"]
CMD ["primer.illustration.worker"]

# Explicit target for a person-run training job; default builds still end at serving below.
FROM runtime AS training
RUN pip install --no-cache-dir --no-deps torchvision==0.29.1 --index-url https://download.pytorch.org/whl/cu130
RUN pip install --no-cache-dir -c /tmp/illustration-constraints.txt -e ".[illustration-train]"
RUN pip check
CMD ["primer.illustration.train"]

FROM runtime AS serving
