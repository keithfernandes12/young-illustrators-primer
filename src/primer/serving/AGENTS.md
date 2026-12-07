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
`status`, `latency_ms`. Nothing else. uvicorn's access log is off (`--no-access-log` in
`infra/serving/Dockerfile`), because it prints the full path with its query string.

## Errors

- **Outward:** a fixed message, the `{error, message}` shape `app/js/api.js` reads. Never an
  exception's text, which can quote the input.
- **Inward:** at most the exception's **type**.

## Also

- `primer.serving.db` is the only module that knows how to reach the database (app-database plan).
- `primer.serving` never imports `tools/`.
- No model area imports `primer.serving`.
