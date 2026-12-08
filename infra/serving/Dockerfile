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

# The web app, served by the gateway itself so the browser has one origin: `app/js/api.js` fetches
# /v1/... relative, and the session cookie is SameSite=Strict, so a separately hosted front end
# could not authenticate at all. Copied AFTER the install on purpose -- these files change far more
# often than the dependencies, and this way editing a stylesheet does not rebuild the install layer.
#
# The same list `app/Dockerfile` copies, not `app/` wholesale: the mount serves whatever is under
# the directory, and `Dockerfile`, `nginx.conf.template`, `DESIGN.md` and `README.md` have no
# business on a child-facing origin. `tests/serving/test_app_static.py` pins the two lists together.
COPY app/index.html app/account.html app/dashboard.html app/parent.html app/library.html \
    app/mailbox.html app/dev.html ./app/
COPY app/themes/ ./app/themes/
COPY app/css/ ./app/css/
COPY app/js/ ./app/js/
COPY app/fixtures/ ./app/fixtures/
COPY app/fonts/ ./app/fonts/

ARG GIT_SHA=unknown
# PRIMER_APP_ROOT is explicit because `pip install` above is not editable: `primer.serving.app` lives
# in site-packages, so it cannot find /work/app from its own location. A wrong value fails startup.
ENV PRIMER_GIT_SHA=${GIT_SHA} \
    PRIMER_APP_ROOT=/work/app \
    PYTHONUNBUFFERED=1 \
    PORT=8080

# Not root: the gateway needs no privileges.
RUN useradd --create-home --uid 10001 api
USER api

# One worker: the database pool is sized per instance (app-database plan). --no-access-log because
# uvicorn's access log prints the full path and query string, which carry ids (serving/AGENTS.md).
CMD ["sh", "-c", "exec uvicorn primer.serving.app:app --host 0.0.0.0 --port ${PORT} --workers 1 --no-access-log"]
