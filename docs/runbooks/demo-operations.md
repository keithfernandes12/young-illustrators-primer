---
title: Run the live demo, and find what broke it
type: runbook
created: 2026-12-08
status: active
author: rishiparekh
jira: [KAN-136]
tags: [serving, deployment, operations, debugging]
related: [serving-deployment, drawing-worker-setup, mvp-cloud-deploy, app-database]
---

# Run the live demo, and find what broke it

## When to use it

When the deployed product has to work for someone watching — a showcase, a demo to the team — and
when it does not and you have to find out why.

`serving-deployment` is the gateway's build and deploy. **This is the whole pipeline**: four
services, two buckets, a database and a laptop, and what each one looks like when it fails. Read
that runbook for the commands; read this one for which commands to run, in what order, and what
their output actually means.

**Three of the failures below produce no error anywhere.** That is the reason this document
exists. A deploy that reports success and changes nothing, a health check that passes without
reaching the code, and a field dropped in silence between two services each cost hours on
2026-12-08, and none of them would be found by reading logs for errors.

## Before you start

- `gcloud` authenticated on `young-illustrators-primer`, region `us-central1`. Check with
  `gcloud config get account`: the account needs `roles/run.invoker` on `yip-api` to verify a
  private revision.
- Docker running, for the build.
- **Git Bash, not PowerShell**, for anything in this document that uses `$(…)`, `mktemp` or
  `git archive | tar`. PowerShell has none of them, and it mangles one command in a way that
  looks like success — see *A comma is not a separator* below.
- A person runs every step marked **PERSON**. An agent prepares them and stops. `guard_cloud.py`
  refuses `gcloud auth`, IAM policy writes and traffic moves from an agent, which is why.

## The pipeline

What calls what, and who owns each piece.

| Piece | Where | Reached by | Fails as |
|---|---|---|---|
| `app/` (the web app) | served by `yip-api` itself | the browser | blank page, 404 on a page |
| `yip-api` (gateway) | Cloud Run, public | the browser, with a session cookie | 500, or a route 404 |
| Drawing recogniser | **a laptop**, through an ngrok tunnel | `yip-api`, metadata ID token | 503 `recogniser_unavailable` |
| `yip-story` | Cloud Run, private | `yip-api`, metadata ID token | 502 `story_failed`, 503 `story_unavailable` |
| `yip-illustrate` | Cloud Run, private | **nothing yet** | not wired |
| Cloud SQL `yip-db` | private, IAM auth | `yip-api` through the connector | 500 on the first request that needs it |
| `gs://yip-user-content` | bucket | `yip-api` stores drawings | 503, log says `NoDrawingsBucket` |

**The recogniser is somebody's laptop.** A Cloud Run service was planned and dropped on
2026-12-07 when the L4 quota was refused, so the model serves from a machine on a desk behind a
reserved ngrok domain. It needs no secret: `yip-api` mints an identity token for the tunnel URL
from the metadata server, and the worker verifies it. See `drawing-worker-setup`. If the laptop
sleeps, drawings stop. Nothing else in the product notices.

## Deploying

Follow `serving-deployment` for the commands. What that runbook does not say, and this does:

### 1. Decide what you are deploying, and say so out loud

`serving-deployment` builds from `origin/main`, with a paragraph explaining why. A demo branch
that merges unmerged pull requests is **not** that case. It is legitimate — somebody has to
decide a demo is worth unreviewed code — but it is a decision, so write down which branch and
why, in the PR or in the chat where it was agreed. The runbook's step 1 exists because a build
from a feature worktree has already nearly shipped unreviewed code once.

### 2. Every environment variable, every time

`--set-env-vars` **replaces the whole list**. A variable set some other way is gone after the
next deploy from the runbook. All of these go in one `--set-env-vars`, or the feature they
control turns off silently:

| Variable | Without it |
|---|---|
| `PRIMER_CLOUD_SQL_INSTANCE`, `_IAM_USER`, `_DATABASE` | 500 on the first request that touches the database |
| `DRAWING_WORKER_URL` | `/v1/drawings` → 503 `recogniser_unavailable` |
| `DRAWINGS_BUCKET` | `/v1/drawings` → 503, **the same code**; the log says `NoDrawingsBucket` |
| `STORY_WORKER_URL` | every story comes from `FakeStoryWriter`, and nothing says so |

`--set-secrets` is separate and carries `PRIMER_IDENTITY_API_KEY`. Omit it and sign-in fails with
`IdentityNotConfigured`.

**Never `gcloud run services replace infra/serving/service.yaml`.** That manifest sets
`DRAWING_WORKER_URL` to `""`, has no `STORY_WORKER_URL`, and carries no `secretKeyRef`. Applying
it would turn off drawings, turn off the story worker and break sign-in in one command.

### 3. PERSON: move traffic, and check that it moved

This is the step that looks done when it is not.

```bash
gcloud run services update-traffic yip-api --project young-illustrators-primer \
  --region us-central1 --to-latest
gcloud run services describe yip-api --project young-illustrators-primer \
  --region us-central1 --format='value(status.traffic)'
```

**`yip-api` pins traffic to a named revision.** It does not serve its latest revision. So
`gcloud run deploy` and `gcloud run services update` both create a revision that receives
**nothing**, and both print a line naming the revision that is *serving*:

> Service [yip-api] revision [yip-api-00003-j4r] has been deployed and is serving 100 percent of
> traffic.

On 2026-12-08 two `services update --update-env-vars` calls created `yip-api-00004-c9b` and
`yip-api-00005-nlp`, both Ready, both holding the new values, while 100% stayed on
`yip-api-00003-j4r`, which had started without them. `/v1/drawings` answered 503 the whole time.
The second line above is the only one that tells the truth.

### 4. For an environment change alone, update rather than redeploy

`--update-env-vars` merges into the current values and leaves the secret alone:

```bash
gcloud run services update yip-api --project young-illustrators-primer --region us-central1 \
  --update-env-vars "DRAWING_WORKER_URL=…,STORY_WORKER_URL=…"
```

It still makes a new revision, so step 3 still applies.

#### A comma is not a separator

In **PowerShell**, `A=1,B=2` unquoted is an array, and native-command argument passing joins it
with a space into one argument. The result:

```text
DRAWING_WORKER_URL = "https://…ngrok-free.dev STORY_WORKER_URL=https://…run.app"
```

One variable, holding a malformed URL with a second assignment glued on, and `STORY_WORKER_URL`
never set at all. The deploy succeeds, the revision is Ready, and the drawing route points at a
host that does not exist. Quote the whole value, or use Git Bash.

## Checking it works

### The health check that is not one

**`GET /healthz` on a Cloud Run URL never reaches the container.** Google's front end answers it.
It will return 200 for a service running Google's placeholder image, which `yip-api` did until
2026-12-08.

Use a route the application defines, and read 401 as the pass:

```bash
curl -s -o /dev/null -w '%{http_code}\n' \
  -H "Authorization: Bearer $(gcloud auth print-identity-token)" \
  "https://yip-api-gcrq5dtgma-uc.a.run.app/v1/me"
```

- **401** — the container answered: you are not signed in, which is true. This is the pass.
- **404 with `{"detail":"Not Found"}`** — FastAPI answered, but that route is not in this image.
- **An HTML body** — the front end answered. The container was never reached.

`/healthz` *is* meaningful on the drawing worker's tunnel, because that is the worker's own
server and no Cloud Run front end sits in front of it:

```bash
curl -s https://borax-drum-amperage.ngrok-free.dev/healthz     # {"status": "ok"}
```

### One pass through the product

Open `https://yip-api-gcrq5dtgma-uc.a.run.app/` and do the whole thing. Nothing below replaces
this: three of today's bugs were invisible to every automated check and obvious on the screen.

1. Create an account → **a link arrives by email**, not a code. Open it.
2. Sign in.
3. The gate asks for a PIN; a new account has none, so it offers to set one. **Do it within ten
   minutes of signing in** — `gate.py` refuses a PIN set from an older session with
   `403 sign_in_again`.
4. Add a child, grant consent.
5. Open the child's books, draw something **recognisable**, and pick what Pip guesses.
6. Wait. Then approve the story from the dashboard, behind the gate.
7. Read it, and check **the story is about what you drew**.

Step 7 is not a formality. See *The silent failures* below.

## If something goes wrong

### Read the right log

```bash
# The gateway: one JSON line per request — method, route template, status, latency.
gcloud logging read 'resource.type="cloud_run_revision"
  AND resource.labels.service_name="yip-api"' \
  --project young-illustrators-primer --limit 40 \
  --format='value(timestamp,jsonPayload.route,jsonPayload.status,jsonPayload.error)'

# The story worker: it logs its own generation, and a cold start takes about a minute.
gcloud logging read 'resource.type="cloud_run_revision"
  AND resource.labels.service_name="yip-story"' \
  --project young-illustrators-primer --limit 25 \
  --format='value(timestamp,textPayload)'
```

**`severity>=WARNING` on `yip-api` is mostly not errors.** Cloud Run logs every 4xx as a warning,
and this product answers 4xx on purpose: `409` from `gate:check` is "no PIN yet, go and choose
one", `403` from `/v1/sessions` is "you have not opened the emailed link". A clean run through
sign-up produces both.

**No child data is in any of this.** The gateway logs the route *template*, never the URL, and a
failed build stores nothing from the exception because a worker's message can quote a child's
words. If you need to know why a build failed, that is a gap to fix, not a log to go and find.

### By symptom

| What you see | What it is | Where to look |
|---|---|---|
| A merged feature does nothing | The image predates it, or traffic is pinned to an older revision | `status.traffic`, then the image tag on that revision |
| 503 `recogniser_unavailable` | `DRAWING_WORKER_URL` **or** `DRAWINGS_BUCKET` unset | the log line's `error` says `NoDrawingsBucket` when it is the bucket |
| 503 "Drawing recognition is resting" | The laptop or the tunnel is down | `curl` the tunnel's own `/healthz` |
| 502 `recogniser_error` | The worker refused, usually a token audience mismatch | the gateway log's `error`, e.g. `HTTPError 401` |
| 401 on `/v1/drawings` with a valid identity token | Correct. The route needs a signed-in **parent**, not an invoker | by design; use the web app |
| Sign-in fails, logs say `IdentityNotConfigured` | Deployed without `--set-secrets` | redeploy with it |
| 500 on the first database request, revision Ready | A half-filled Cloud SQL configuration. The engine is built lazily, so the startup probe passes | `PRIMER_CLOUD_SQL_*` |
| A book sits on `building` for ever | The build thread lost its CPU, or the instance went away | see *CPU after the response* |
| The story is not about the drawing | Was a dropped field; fixed. If it returns, check the request body the client sends | `primer/story/client.py` |

### CPU after the response

`POST /v1/books` answers 202 and builds in a background thread. `infra/serving/service.yaml` has
no `run.googleapis.com/cpu-throttling: 'false'`, so **outside a request Cloud Run throttles the
CPU**, and with `min-instances 0` the instance can go away entirely. The page polling the shelf
every few seconds is what keeps it alive; a parent who closes the tab removes that.

On 2026-12-08 a real build survived this: `POST /v1/books` at 15:03:26, `yip-story` cold start
until 15:04:29, generation returning 200 at 15:05:34 — while the shelf polled throughout. It is
not a guarantee. If books stall, this is the first thing to change.

### The silent failures

Four classes of bug here produce no error, no warning and no log line. Each one cost hours.

**1. A deploy that reports success and changes nothing.** Covered above: traffic is pinned, and
the success message names the serving revision. *Check `status.traffic` after every deploy.*

**2. A check that does not reach the code.** `/healthz` is answered by the Cloud Run front end.
A service running Google's placeholder image passes it. *Verify with a route the app defines.*

**3. A field dropped between two services.** `yip-story`'s request model has six fields and
`subject` is not one of them. The gateway set `StoryRequest.subject` to what the child drew;
`RemoteStoryWriter` did not put it in the request body; Pydantic ignores unknown fields. A child
drew an apple and read a story about a mouse. Every test passed — the test asserted the subject
reached the *writer*, and it did. Nothing reached the worker.

**4. A verification measuring the wrong thing.** The demo harness and `tests/app` open the same
SQLite file, `.local-data/demo/primer-demo.db`. A harness left running — started to look at a
page in a browser, never stopped — made **37 tests fail** on a branch whose only changes were CSS
and HTML. Nothing said "the database is busy"; the failures read as a broken branch, and one of
them was about session-token digests. Stopping the server and re-running the same file on the
same commit gave 45 passed.

*Stop any `preview_start` server before trusting a test run, and distrust a failure list whose
members have nothing to do with the change.* That mismatch is what makes this findable at all.

The general shape of all four: **two parties agreeing on a name, where one of them is not
reading, not listening, or not the one you think.** Pydantic ignoring extras, a dropped
`--set-env-vars` entry, a manifest with `""` in it, a front end answering for a container, a
server holding a file a test wants. The only check that catches the whole class is using the
product and looking at what comes out.

## What is not wired

So that nobody spends an afternoon looking for a bug in something that was never built:

- **Illustrations.** `yip-illustrate` is deployed and nothing in the gateway calls it on the book
  path. It takes a `drawing_ref` — a `gs://` handle, never image bytes — so it needs the drawing
  stored, which is now done, plus the route that composes the handle and calls it. That is
  `mvp-cloud-deploy` S9b.

  **What a child does see on a story page is their own drawing**, served by
  `src/primer/serving/media.py` from the object `/v1/drawings` stored. Before that route there
  was nothing at all: the page showed a backdrop the Primer had invented, under a caption
  admitting the illustrations were not built. If a page shows no picture, check the book's
  `drawing_ref` — books written before the link existed carry `drawing_id` null and never will.
- **Narration.** There is no `yip-tts`.
- **Speech in.** `yip-asr` is deployed. No gateway route calls it.
- **The story's quality.** The deployed model is 1.5B and returned a story for 2 of 5 requests in
  the measured run (`story/DEPLOY.md`), with a median of 69.9 s. A failed generation is the
  product working as measured, not a bug to chase.

## If something goes wrong (undo)

- **Roll back traffic.** The fastest undo, no rebuild: `update-traffic --to-revisions
  <previous>=100`. Revisions are immutable and the old one is still there. **PERSON.**
- **An environment mistake** is undone by another `--update-env-vars` and another traffic move.
- **A pushed image cannot be usefully deleted.** Push a new tag instead; a revision pins a
  digest.
- **The tunnel** has no undo: start the worker and ngrok again on the laptop
  (`drawing-worker-setup`), and confirm with its own `/healthz`. If the model was promoted since
  the worker started, restart the worker — it resolves the alias once, at startup.
