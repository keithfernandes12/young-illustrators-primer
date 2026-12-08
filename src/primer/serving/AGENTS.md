# `primer.serving`: what must never be logged

`yip-api` sees every child's request. Its logs are read by people who must never learn anything
about a child from them, and they are kept for weeks. So the rule is strict, and a test enforces it
(`tests/serving/test_app.py`).

## Never logged, anywhere in this package

- **Request or response bodies,** of any route.
- **The drawing,** its bytes, a data URL, or anything derived from it: labels, candidates,
  descriptions, embeddings, keypoints, crop or mask references.
- **The child's nickname, age or `child_id`,** or a parent's email.
- **The prompt, the story, target words,** or narration text.
- **A path or query string.** Ids travel there (`/v1/drawings?child_id=`), so log the **route
  template**, never `request.url`.
- **Tokens, cookies, API keys,** or an `Authorization` header.

## What is logged

One JSON line per request, on stdout, which Cloud Logging parses: `method`, the route template,
`status`, `latency_ms`, and, when the request failed, `error`: the exception's **type** (for a
refusal from the drawing worker, `HTTPError <code>`). Nothing else. An exception no route handles
is caught in the request-log middleware, answered as a 500 in the `{error, message}` shape, and
logged the same way, so its text never reaches uvicorn's traceback. uvicorn's access log is off
(`--no-access-log` in `infra/serving/Dockerfile`), because it prints the full path with its query
string. Cloud Run's own request log may still record the URL; KAN-223 checks that, and must
land before `child_id` carries a real child.

## Errors

- **Outward:** a fixed message, the `{error, message}` shape `app/js/api.js` reads. Never an
  exception's text, which can quote the input.
- **Inward:** at most the exception's **type**.

## Also

- `primer.serving.db` is the only module that knows how to reach the database (app-database plan).
- `primer.serving` never imports `tools/`.
- No model area imports `primer.serving`.

## Before wiring a model into the gateway

Read **"What must be running to build one book"** in `docs/plans/mvp-cloud-deploy.md`. It is the
one place that says, per stage, whether a model exists, whether a service runs it, and whether a
client can reach it — and two of the six have no implementation at all, so a Fake there is not a
switch waiting to be flipped.

A new client imports `authenticated_transport` and `identity_token` from `src/primer/illustration/client.py` (as `drawing/client.py` does) rather than inventing its own transport:
an identity token for the service's **canonical audience**, redirects refused, and, for
bytes, object references returned instead of the bytes. That convention was decided when the first private worker
landed; the map says why each part of it is there.
