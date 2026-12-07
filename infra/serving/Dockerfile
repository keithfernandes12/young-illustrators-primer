# yip-api, the serving gateway (src/primer/serving/app.py, KAN-136). CPU only: no model runs here.
# The drawing recogniser and the illustrator are separate private workers it calls over HTTPS.
#
# Build from the repository root, from a clean checkout, naming the commit:
#
#   docker build -f infra/serving/Dockerfile --build-arg GIT_SHA=$(git rev-parse --short HEAD) \
#     -t yip-api:$(git rev-parse --short HEAD) .
#
# Here, not under src/primer/serving/: checks-by-type.yml's smoke test treats
# src/primer/<area>/Dockerfile as a model area and imports primer.<area>.train, which serving has no
# reason to own. Under infra/ it is smoke-tested with `import primer.serving.app`.
FROM python:3.13-slim

WORKDIR /work

# Everything the install reads must be present before pip runs: pyproject.toml names README.md as
# the readme, and the package lives under src/. No `|| true`: a failed install stops the build.
COPY pyproject.toml README.md ./
COPY src ./src
RUN pip install --no-cache-dir ".[serving]"

ARG GIT_SHA=unknown
ENV PRIMER_GIT_SHA=${GIT_SHA} \
    PYTHONUNBUFFERED=1 \
    PORT=8080

# Not root: the gateway needs no privileges.
RUN useradd --create-home --uid 10001 api
USER api

# One worker: the database pool is sized per instance (app-database plan). --no-access-log because
# uvicorn's access log prints the full path and query string, which carry ids (serving/AGENTS.md).
CMD ["sh", "-c", "exec uvicorn primer.serving.app:app --host 0.0.0.0 --port ${PORT} --workers 1 --no-access-log"]
