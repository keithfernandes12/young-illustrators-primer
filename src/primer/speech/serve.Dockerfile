# The read-aloud worker, yip-asr, for Cloud Run (KAN-194). The area's own `Dockerfile` is the
# training and evaluation image; this one serves the selected recogniser and nothing else.
#
# Build from the repository root, from a clean checkout, naming the commit (an installed package has
# no .git, so `primer._git` reads PRIMER_GIT_SHA instead):
#
#   docker build -f src/primer/speech/serve.Dockerfile --build-arg GIT_SHA=$(git rev-parse --short HEAD) \
#     -t speech-worker:$(git rev-parse --short HEAD) .
#
# Run it locally, with a selected run's package in ./models (recognizer.json, weights/ and the
# manifest.json that binds the two; see primer/speech/manifest.py):
#
#   docker run -p 8080:8080 -v "$PWD/models:/models:ro" speech-worker:<sha>
#
# On Cloud Run the same /models layout is mounted read-only from Cloud Storage (KAN-195), so a cold
# start never downloads from the Hub. CPU only: the selected candidates are small enough.
FROM python:3.13-slim

WORKDIR /work

# The decoding stack is pinned by infra/speech/constraints.txt, so one model_config_sha256 means one
# output: the extra's ranges would let a rebuild change Whisper's decoding under the same hash.
COPY infra/speech/constraints.txt /tmp/speech-constraints.txt

# CPU torch first, on its own layer, from PyTorch's CPU index: PyPI's default wheel for Linux bundles
# CUDA, gigabytes this image would never use. The constraint's plain version matches the CPU wheel's
# `+cpu` local version.
RUN pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu \
    -c /tmp/speech-constraints.txt torch

# Everything the editable install reads must be present BEFORE pip runs: pyproject.toml names
# README.md as the project readme, and the package lives under src/. Installing first and copying
# afterwards produced an image with no `primer` package in it.
COPY pyproject.toml README.md ./
COPY src ./src

# The speech-serve extra only: what the worker imports, without the training extra's MLflow and
# plotting, and no dev tools. torch is already satisfied above, so pip keeps the CPU build. No
# `|| true`: a failed install must stop the build rather than leave an image that looks fine and has
# nothing installed.
RUN pip install --no-cache-dir -c /tmp/speech-constraints.txt -e ".[speech-serve]" \
 && pip check

# A user with no login and no home to write to: the worker reads its config and weights and writes
# nothing, and a child's audio never touches the disk.
RUN useradd --system --no-create-home --shell /usr/sbin/nologin worker

ARG GIT_SHA=unknown
# HF_HUB_OFFLINE and TRANSFORMERS_OFFLINE: the weights are the mounted snapshot, so a missing file
# fails the load (and /healthz) instead of quietly downloading something else. --manifest checks every
# weights file against the package's manifest before loading, so swapped weights fail it too.
ENV PRIMER_GIT_SHA=${GIT_SHA} \
    HF_HOME=/hf \
    HF_HUB_OFFLINE=1 \
    TRANSFORMERS_OFFLINE=1 \
    PYTHONUNBUFFERED=1 \
    PORT=8080

USER worker
EXPOSE 8080

CMD ["python", "-m", "primer.speech.worker", "--config", "/models/recognizer.json", "--model-dir", "/models/weights", \
     "--manifest", "/models/manifest.json"]
