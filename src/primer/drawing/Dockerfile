# The drawing area. One image runs locally and on Vertex AI, which is what makes a registered
# run reproducible (docs/adrs/bounded-local-training-for-agents.md, clause 4).
#
# Build from the repository root, from a clean checkout, naming the commit (an installed package has
# no .git, so `primer._git` reads PRIMER_GIT_SHA instead):
#
#   docker build -f src/primer/drawing/Dockerfile --build-arg GIT_SHA=$(git rev-parse --short HEAD) \
#     -t drawing:$(git rev-parse --short HEAD) .
#
# No NVIDIA base image: PyTorch's CUDA wheels carry their own CUDA runtime, so the host needs only
# the driver (a member's GPU through Docker Desktop, or a Vertex GPU machine).

# The same Python as the member machines the recorded drawing numbers were measured on (3.13).
FROM python:3.13-slim

WORKDIR /work

# The shared layers, first and on their own: the same lines in every area's Dockerfile give
# identical layers, which Artifact Registry stores once for all of them (model-development.md, "Six
# copies of a multi-gigabyte CUDA image"). That needs the same base image too, and the other areas
# are python:3.11-slim today (CI tests 3.11; this image runs 3.13, where the numbers were measured),
# so nothing is shared until they adopt these lines. The version and CUDA build are the member
# machines' (torch 2.14.1+cu130, 2026-12-04); a different build can move near-tie rankings.
RUN pip install --no-cache-dir torch==2.14.1 --index-url https://download.pytorch.org/whl/cu130

# A C compiler, because Linux torch hands some backward kernels to Triton, which compiles a small
# GPU launcher the first time it runs; without one, training stopped at the first `loss.backward()`
# with "Failed to find C compiler" (2026-12-04). Windows runs never take that path. After torch, so
# the 3 GB torch layer above stays cached when this changes.
RUN apt-get update \
    && apt-get install -y --no-install-recommends gcc libc6-dev \
    && rm -rf /var/lib/apt/lists/*

# Everything the editable install reads must be present BEFORE pip runs: pyproject.toml names
# README.md as the project readme, and the package lives under src/. Installing first and copying
# afterwards produced an image with no `primer` package in it.
COPY pyproject.toml README.md ./
COPY src ./src

# The drawing extra pins transformers==5.23.0, the version the drawing numbers were measured on, and
# constraints.txt holds every other package to the versions of image 16a1be2, whose 300-step container
# check matched the laptop run (a rebuild gets the same Python packages, not whatever is newest; the base image tag, the apt
# packages and torch's own dependencies stay unpinned). torch is already satisfied above, so
# pip keeps the CUDA build. No `|| true`: a failed install must stop the build rather than leave an
# image that looks fine and has nothing installed.
RUN pip install --no-cache-dir -c src/primer/drawing/constraints.txt -e ".[drawing]"

ARG GIT_SHA=unknown
ENV PRIMER_GIT_SHA=${GIT_SHA} \
    # Keep the model cache on a mount: these downloads are gigabytes, and on Windows hosts a long
    # default path hits the 260-character limit (docs/engineering/model-containers-on-windows.md).
    HF_HOME=/hf \
    PYTHONUNBUFFERED=1

# Local training and evaluation override the command; a cloud job runs `cloud_train run`, which
# trains and then copies the outputs to the artifact bucket.
ENTRYPOINT ["python", "-m"]
CMD ["primer.drawing.cloud_train", "--help"]
