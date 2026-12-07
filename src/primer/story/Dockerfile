# The story area. One image runs locally and on Vertex AI, which is what makes a registered
# run reproducible (docs/adrs/where-model-training-happens.md).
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
# extra (transformers, mlflow, matplotlib), which `primer.story.train` needs; `.[dev]` alone left
# them out (KAN-146). The extra's packages are pinned to the versions the story tests pass on, so a
# rebuild cannot pick up a new tokenizer or generation default and change the grid's numbers. No
# `|| true`: a failed install must stop the build rather than leave an image that looks fine and
# has nothing installed.
RUN pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu "torch==2.15.0" \
 && pip install --no-cache-dir -e ".[dev,story]" \
      "transformers==5.23.0" "mlflow==3.18.0" "matplotlib==3.11.2"

# Keep the model cache on a mount: these downloads are gigabytes, and on Windows hosts a long
# default path hits the 260-character limit (docs/engineering/model-containers-on-windows.md).
ENV HF_HOME=/hf

# The container runs the zero-shot grid: train.py is a stub until QLoRA (slice S7). Pass grid.py's
# own arguments after the image name, e.g. `--owner <github-user>`. CI's smoke test imports
# primer.story.train directly, whatever the entrypoint.
ENTRYPOINT ["python", "-m", "primer.story.grid"]
