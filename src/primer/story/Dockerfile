# The story area. One image runs locally and on Vertex AI, which is what makes a registered
# run reproducible (docs/adrs/where-model-training-happens.md).
#
# CPU image: the story grid runs zero-shot on CPU (docs/plans/story-generation-llm.md). For QLoRA
# (plan S7), swap in a CUDA base that matches the driver and drop the CPU torch index below.
FROM python:3.11-slim

WORKDIR /work

# Everything the editable install reads must be present BEFORE pip runs: pyproject.toml names
# README.md as the project readme, and the package lives under src/. Installing first and copying
# afterwards produced an image with no `primer` package in it.
COPY pyproject.toml README.md ./
COPY src ./src

# No `|| true`. A failed install must stop the build rather than leave an image that looks fine
# and has nothing installed.
# CPU torch from PyTorch's own index first: PyPI's default Linux wheel bundles CUDA (~2 GB more) that
# a CPU run never uses. Then the [story] extra (KAN-146), pinned to the versions the story tests
# pass on, so a rebuild cannot pick up a new tokenizer or generation default and change the grid's
# numbers. torch matches serve.Dockerfile's pin (PR #104).
RUN pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu "torch==2.15.0" \
 && pip install --no-cache-dir -e ".[dev,story]" \
      "transformers==5.23.0" "mlflow==3.18.0" "matplotlib==3.11.2"

# Keep the model cache on a mount: these downloads are gigabytes, and on Windows hosts a long
# default path hits the 260-character limit (docs/engineering/model-containers-on-windows.md).
ENV HF_HOME=/hf

# The container runs the zero-shot grid (KAN-146): train.py is a stub until QLoRA (plan S7).
# Pass grid.py's own arguments after the image name, e.g. `--owner <github-user>`.
ENTRYPOINT ["python", "-m", "primer.story.grid"]
