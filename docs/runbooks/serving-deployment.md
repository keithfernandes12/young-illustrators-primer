---
title: Build, deploy and verify the serving gateway
type: runbook
created: 2026-12-08
status: active
author: rishiparekh
jira: [KAN-136]
tags: [serving, deployment]
related: [mvp-cloud-deploy, app-database, where-secrets-live]
---

# Build, deploy and verify the serving gateway

## When to use it

When `yip-api` needs a new revision: after a merge that changes `src/primer/serving/`, or to
roll back. A change to `infra/serving/service.yaml` is **not** deployed by this runbook, which does
not apply the manifest (see step 7 and KAN-259).

**Read this first if you have never deployed it.** Until 2026-12-08 `yip-api` had never been
deployed at all. The service existed and served Google's `us-docker.pkg.dev/cloudrun/container/hello`
placeholder at revision 00001 with no environment variables, and no `yip-api` image had ever been
pushed to Artifact Registry. Everything merged for it — sign-up and sign-in, the parent gate,
`/v1/books:dryRun`, `/v1/drawings`, the Cloud SQL connector — was sitting upstream of a deploy that
had not happened. If you are wondering why a merged feature does not work, check which revision is
serving before you look anywhere else.

## Before you start

- `gcloud` authenticated on the shared project, and Docker running.
- The repository at the commit you intend to ship, **and read "Build from `main`" below before you
  build anything**.
- `$YIP_SHARED_PROJECT=young-illustrators-primer`, `$YIP_REGION=us-central1`.

**This runbook and the `deploy-cloud-run` skill.** `.claude/skills/deploy-cloud-run/` also builds,
deploys a tagged canary, smoke-tests and promotes services generically. For `yip-api` **this runbook
is authoritative**: it knows the Cloud SQL variables, the secret and the build-from-`main` rule, and
the skill's scripts do not. The skill's `smoke_test.sh` is useful for what it checks (it posts
`tests/fixtures/smoke_book_request.json`, and `promote.sh` refuses to move traffic if the canary tag
has moved since the smoke test), but that protection covers only a revision deployed with the
skill's `deploy_canary.sh` (tag `canary`); a revision from this runbook is tagged `main-$SHA`, so
mixing the two paths gets none of it. `promote.sh` and `rollback.sh` are refused for an agent by
`guard_cloud.py`. `smoke_test.sh` mints an identity token inside the script, where no hook sees it,
and the same token is refused when typed directly. Do not use a script to do what the hook refused:
step 6 stays a person's.

**Steps only a person may run.** The hooks in `.claude/hooks/` refuse these for an agent, and the
refusals are correct — do not work around them:

| Step | Why it is a person's | Refused by |
|---|---|---|
| `gcloud auth configure-docker`, `gcloud auth print-identity-token` | changes or mints credentials | `guard_bash.py` (any `gcloud auth`) and the `settings.json` deny rule. `guard_cloud.py` also refuses `configure-docker` (no project named) but allows `print-identity-token`, so do not look there for that one |
| Moving traffic (`gcloud run services replace`, `update-traffic`) | takes the live service with it | `guard_cloud.py` |
| `gcloud run services update`, anything with `delete` | changes or removes what is serving | `guard_cloud.py` |
| Any IAM policy write | grants standing access | `guard_cloud.py` |

`gcloud run deploy --no-traffic` is allowed; a plain `gcloud run deploy` is not. `docker push` is not
a cloud tool, so no hook sees it.

An agent **may** build, push, and deploy a revision with `--no-traffic`, once prerequisite 1 below
exists. That is the split this runbook is written around: an agent can get a verified revision
ready, and a person decides it serves.

**Three prerequisites that the gateway does not work without.** The first two are a person's and
not this runbook's to do; the third is a flag in step 5. Without them you get a service that starts,
becomes `Ready` and serves `/healthz` and the web app, and fails on the first request that touches
identity or the database:

1. `roles/secretmanager.secretAccessor` on `primer-identity-api-key` for
   `yip-api@$YIP_SHARED_PROJECT.iam.gserviceaccount.com`. On 2026-12-08 that secret first had **no IAM
   bindings at all**, so sign-in failed; a person granted the role later that day, and this runbook
   does not know the state you are in, so check it. Check with
   `gcloud secrets get-iam-policy primer-identity-api-key --project $YIP_SHARED_PROJECT`; an
   `etag` and nothing else means nobody can read it. **Do this before step 5**: Cloud Run checks
   that the service account can read a secret it is asked to expose, so a revision created with
   `--set-secrets` before this does not come up (a failed deploy or a revision that never becomes
   ready; Google's documentation does not say which).
2. The migrations and the grants (step 3, "Split the privileges") applied to the `primer` database
   (`docs/runbooks/app-database-identities.md`). `alembic upgrade head` refuses unless
   `PRIMER_DML_ROLE` or `PRIMER_NO_DML_ROLE=1` is set, which is deliberate.
3. **The key has to reach the revision as an environment variable.** The gateway reads the Identity
   Platform key from `PRIMER_IDENTITY_API_KEY` and nowhere else (`primer/serving/identity.py`
   raises `IdentityNotConfigured` without it; nothing in `src/primer/serving` calls Secret
   Manager). Step 5 passes it with `--set-secrets`. Prerequisite 1 alone is not enough: it lets the
   service account read the secret, and nothing then asks it to. Revision `yip-api-00002-xek` was
   deployed without the flag, so it has no key whatever the IAM says; `yip-api-00003-j4r` is the
   revision that was built with it.

## Steps

### 1. Build from `main`, not from your branch

This is the step most likely to go wrong, because a feature worktree builds without complaint and
the result looks identical. Export the commit you mean to ship rather than building the working
tree:

```bash
git fetch origin                      # a stale origin/main builds, tags and ships an old commit
REF=origin/main                       # the one place the commit is chosen
SRC=$(mktemp -d)
git archive "$REF" | tar -x -C "$SRC"
SHA=$(git rev-parse --short "$REF")
```

`REF` is `origin/main` for a normal deploy. A hotfix that has to ship before it is on `main` is not
this runbook's case: say so in the PR and have a person decide, because that is the build this
step exists to prevent.

Building from a feature branch ships unreviewed code to a real service. It has already nearly
happened once: a build taken from a worktree carrying an unmerged safety policy behaved differently
from `main` in a way only a side-by-side smoke test showed.

### 2. Build and tag with the commit

```bash
IMG="$YIP_REGION-docker.pkg.dev/$YIP_SHARED_PROJECT/yip/yip-api:$SHA"
docker build -f "$SRC/infra/serving/Dockerfile" --build-arg GIT_SHA="$SHA" -t "$IMG" "$SRC"
```

About 1.26 GB and a minute on a warm cache. The tag is the short commit, as the `deploy-cloud-run` skill uses (the illustration image is tagged
with the full SHA), so a running revision names the source it came from. `GIT_SHA` is needed because
a `git archive` export has no `.git` to read it from.

### 3. Smoke-test the image before it leaves the machine

```bash
docker rm -f yip-smoke 2>/dev/null    # a failed earlier run leaves the name taken
docker run -d --name yip-smoke -e PORT=8080 -p 8111:8080 "$IMG"
sleep 6
curl -s http://localhost:8111/healthz
curl -s -o /dev/null -w 'app %{http_code}\n' http://localhost:8111/
curl -s -w ' <- gated %{http_code}\n' -X POST http://localhost:8111/v1/books:dryRun \
  -H "Content-Type: application/json" --data '{}'
docker rm -f yip-smoke
```

`/healthz` returns `{"status":"ok"}` **here and only here** — see step 6 for why the same request
fails through a Cloud Run URL. `/` must answer **200**: that is the web app being served from the
image, and it is the check that would have caught the image shipping without it (the build copies
`app/` and `PRIMER_APP_ROOT=/work/app` points at it; a wrong path stops the container instead).
The dry run must answer **401 `not_signed_in`**: since #167 it needs a signed-in parent, so it no
longer returns a book on Fakes, and a bare container cannot sign anyone in (that needs the database).
Do this locally rather than after deploying: a container that will not start is cheaper to find
here than in Cloud Run.

### 4. Push

```bash
docker push "$IMG"
```

If this fails on authentication, a person runs `gcloud auth configure-docker $YIP_REGION-docker.pkg.dev`
once. An agent cannot.

### 5. Deploy a revision that serves nothing yet

```bash
gcloud run deploy yip-api --project "$YIP_SHARED_PROJECT" --region "$YIP_REGION" \
  --image "$IMG" --no-traffic --tag "main-$SHA" \
  --service-account "yip-api@$YIP_SHARED_PROJECT.iam.gserviceaccount.com" \
  --concurrency 8 --timeout 300 --cpu 1 --memory 1Gi \
  --max-instances 4 --min-instances 0 --no-allow-unauthenticated \
  --set-secrets "PRIMER_IDENTITY_API_KEY=primer-identity-api-key:latest" \
  --set-env-vars "PRIMER_CLOUD_SQL_INSTANCE=$YIP_SHARED_PROJECT:$YIP_REGION:yip-db,PRIMER_CLOUD_SQL_IAM_USER=yip-api@$YIP_SHARED_PROJECT.iam,PRIMER_CLOUD_SQL_DATABASE=primer"
```

It prints the revision name and `serving 0 percent of traffic`, plus a tag URL of the shape
`https://main-<sha>---yip-api-<hash>-uc.a.run.app`.

Until a person has done prerequisite 1 this command fails or gives a revision that never becomes
ready, which is the check working: leaving the flag out would give a revision that starts and cannot sign anyone in.
Check the state with the `get-iam-policy` command in prerequisite 1 rather than assuming it.
`infra/serving/service.yaml` carries no `secretKeyRef`, which is why step 7 below does not use it.

`--set-env-vars` and `--set-secrets` set exactly what they list and clear the rest, so a variable
added to the service some other way is dropped by the next deploy from this runbook. In particular
`/v1/drawings` answers 503 until **both** `DRAWING_WORKER_URL` and `DRAWINGS_BUCKET` are set
(`primer/serving/app.py`; the worker and its tunnel are in `docs/runbooks/drawing-worker-setup.md`):
append `,DRAWING_WORKER_URL=<url>,DRAWINGS_BUCKET=yip-user-content` to the `--set-env-vars` list in
this command, and keep both there on every later deploy.

`DRAWINGS_BUCKET` is where the child's drawing is kept, and the route refuses rather than
recognise a drawing and store nothing, so a deploy that sets the worker but not the bucket turns
drawings **off** — the 503 reads `recogniser_unavailable` either way, but the request log says
`NoDrawingsBucket` when it is this one. The service account also needs object create **and
delete** on the bucket. Delete is not optional: if the database row cannot be written after the
upload, the route removes the object it just wrote, and without delete a failed write leaves a
child's drawing in the bucket that no deletion walk can reach. That cleanup is **best effort**,
not a guarantee: it runs whatever the failure was, but if the delete fails too the object stays,
and the log says `…+StorageFailed` (never the object's name). It also errs towards deleting: if a
commit's acknowledgement is lost after the server committed, the object goes and the drawing will
not load, which is recoverable; an object no row names is not.

No predefined role is create-and-delete only. Read on 2026-12-08 with `gcloud iam roles describe`,
`roles/storage.objectUser` has object create, delete, get, list, update, move and restore;
`roles/storage.objectAdmin` adds the object IAM and retention permissions (`getIamPolicy`,
`setIamPolicy`, `setRetention`, `overrideUnlockedRetention`), which this service has no use for.
`objectUser` is the narrower fit, and it includes `get`, which the media route that serves the
bytes back will need:

```
gcloud storage buckets add-iam-policy-binding gs://yip-user-content \
  --member=serviceAccount:yip-api@young-illustrators-primer.iam.gserviceaccount.com \
  --role=roles/storage.objectUser --project=young-illustrators-primer
```

The numbers are not arbitrary and are not yours to tune here: `maxScale 4` with a pool of 2 per
instance is what keeps the gateway inside `yip-db`'s connection budget (`app-database`, decision
2), and `containerConcurrency 8` is sized for drawing-upload memory in 1 Gi (review of #139, F4).
**The service is public, and `--no-allow-unauthenticated` above is still right.** Those are not
in tension: the flag grants no invoker, so a revision deployed by step 5 is private until somebody
binds one. The binding is step 8, after the revision is verified.

This runbook used to say "never add `allUsers`, because `/v1/drawings` would then let anyone send
images to the drawing worker". That was true when it was written. It is quoted rather than deleted
because it carries the condition that makes it true again: `/v1/drawings` and `/v1/books:dryRun`
now require a signed-in parent, and **if either is ever opened, this service must go private with
it**. The order matters and is not cosmetic: the gating landed before the service was ever
public (`mvp-cloud-deploy`, decision of 2026-12-08).

Why public at all: the gateway serves `app/` from its own origin, so a browser reaches it, and a
browser cannot present a Google identity token. Cloud Run's invoker check therefore cannot be the
boundary; the session cookie is.

### 6. Verify the revision — a person, with an identity token

> **Do not verify with `/healthz`. It cannot work through a Cloud Run URL.** Google's front end
> answers `/healthz` itself and never forwards it to the container, so it returns Google's HTML
> 404 under every condition — authenticated, unauthenticated, public, private, through
> `gcloud run services proxy`, from Cloud Shell. Measured on 2026-12-08 against this service:
>
> | path | status | body | who answered |
> |---|---|---|---|
> | `/v1/me` | 401 | `{"error":"not_signed_in",…}` | the app |
> | `/docs` | 404 | `{"detail":"Not Found"}` | FastAPI |
> | `/healthz` | 404 | Google HTML | the front end, never the app |
>
> `/healthz` still works **locally** against the container (step 3), which is what makes this a
> trap: the same request succeeds on a laptop and fails through Cloud Run, so it reads as a broken
> deployment. It cost an evening here. The route is fine and `app.py:273` defines it; it is the URL
> that will not carry it.

```bash
URL="https://main-$SHA---yip-api-<hash>-uc.a.run.app"
curl -s -o /dev/null -w '%{http_code}\n' \
  -H "Authorization: Bearer $(gcloud auth print-identity-token)" "$URL/v1/me"
```

**401 is the pass.** It means the request reached the application and the app answered — anything
else means it did not. A 404 with an HTML body is the front end; a 403 is an authorisation
failure; a connection error is the URL.

The two gated routes answer the same way for a caller with an identity token and no session:

```bash
for route in /v1/books:dryRun "/v1/drawings?child_id=x"; do
  curl -s -o /dev/null -w "$route %{http_code}\n" -X POST "$URL$route" \
    -H "Content-Type: application/json" \
    -H "Authorization: Bearer $(gcloud auth print-identity-token)" --data '{}'
done
```

Both must print 401. The dry run itself no longer runs without a session (#167), so it cannot be
exercised here with a token alone; do that by signing in through the app once the binding is
granted, or through `/v1/sessions` for a parent whose address is verified.

`Ready: True` on the revision only tells you the container started and listens. It is not evidence
that a route works, and a request with no cookie reads no application table on any route above, so
none of them is evidence the database is reachable. For that, exercise a route that reads the database **after**
the three prerequisites are done.

### 7. Move traffic — a person

```bash
gcloud run services update-traffic yip-api --project "$YIP_SHARED_PROJECT" \
  --region "$YIP_REGION" --to-revisions "<revision>=100"
```

**Promote with `update-traffic`, not `services replace`, until the manifest carries the secret.**
`update-traffic` moves traffic to the revision step 6 verified. `services replace` creates a *new*
revision from `infra/serving/service.yaml`, one nobody tested, and sends it 100% of traffic at once;
it is not a canary. Worse, the manifest has no `secretKeyRef`, so that revision has no
`PRIMER_IDENTITY_API_KEY` and sign-in breaks again, undoing step 5. It probably does not carry the
`main-$SHA` tag, and `sed ... infra/serving/service.yaml` would read the manifest from whatever
branch is checked out rather than from `$SRC`.

The flags and the manifest are therefore not the same revision, and the flags are the one this
runbook verifies: the revision built by step 5 sets `maxScale` and the three `PRIMER_CLOUD_SQL_*`
variables as the manifest does, but it has the platform default TCP startup probe where the
manifest sets an HTTP `/healthz` one, and it lacks the manifest's empty `DRAWING_*` variables. The follow-up is
to make the manifest the single source (a canary variant of it, or a check that the flags match it)
and give it the secret (KAN-259). A `Ready` revision proves neither the secret nor the database:
revision `yip-api-00002-xek` was `Ready` and, on 2026-12-08, serving 100% of traffic with no key.
It is the same trap as "merged but it does not work", a step later.

**The manifest's HTTP startup probe on `/healthz` is not affected by step 6's warning**, and the
difference is worth holding on to: a startup probe is delivered to the container directly on its
port, where `/healthz` answers normally. Only requests through the public URL are intercepted. The
flags-based revision of step 5 uses the platform default TCP probe instead, which is a difference
between the two revisions but not a fault in either.

### 8. Grant the invoker binding — a person, and only once the routes are gated

The service is reached by a browser, so it needs a public invoker. Nothing before this step is
public: step 5 deploys with `--no-allow-unauthenticated`, which grants no invoker at all.

```bash
gcloud run services add-iam-policy-binding yip-api --project "$YIP_SHARED_PROJECT" \
  --region "$YIP_REGION" --member=allUsers --role=roles/run.invoker
```

**Check this before you run it, every time**, because the binding is only safe while it is true:
`/v1/drawings` and `/v1/books:dryRun` both refuse a caller with no session. A request with no
session must answer 401 from the application, on both routes. **Send an identity token**: before
the binding the service is IAM-private, so a request without one never reaches the app and answers
Cloud Run's own 403 or 404, which is not the answer you are checking for. The token gets the
request past IAM, and the app then sees no session cookie.

```bash
for route in /v1/books:dryRun "/v1/drawings?child_id=x"; do
  curl -s -w " <- $route %{http_code}\n" -X POST "$URL$route" \
    -H "Content-Type: application/json" \
    -H "Authorization: Bearer $(gcloud auth print-identity-token)" --data '{}'
done
```

Both must print 401 with `"error":"not_signed_in"` in the body (a body that is HTML is the front
end, not the app). **Anything else and you must not grant the binding** — `/v1/drawings` forwards
a child's drawing to a paid GPU worker, and that is what the binding would expose.

IAM takes up to about two minutes to propagate. A request in the meantime answers with the same
HTML 404 as an unauthorised one, so wait before concluding anything from a failure.

**What going public changes for children's data: two separate gates, decided separately.**

- **The platform request log: accepted, with a date.** On a public service Cloud Run's own request
  log records the full URL, including `?child_id=` on `/v1/drawings`. The owner accepted that
  knowingly on **2026-12-08** (owner decision, recorded via the session that asked), and **KAN-223 tracks removing it** rather than merely noting it. It is
  defensible because `child_id` is an opaque 36-character id (`models.py`, `CHILD_ID`) that
  identifies nothing without the database, and `children.nickname` never reaches a URL. **The
  application's own logging is already right and must not be loosened to match the platform's:**
  `app.py` never logs bodies, the drawing, labels, the prompt, the story, `child_id` or any query
  string, its one log line carries the route template and never the path, and uvicorn's access log
  is off. The gap is Cloud Run's log, which the application does not control.
- **Real children's drawings: unchanged.** The plan has always gated them on KAN-94, the safety
  check on generated illustrations ("real children's drawings before KAN-94", `mvp-cloud-deploy`);
  no issue tracks consent on its own yet. Sessions exist now;
  consent does not (`accounts.POLICY_VERSION` records which policy text was current, not that
  anyone agreed to it). Making the service public is not a decision about either, and does not
  repeal that gate.

## If something goes wrong

- **Roll back.** Revisions are immutable and the old one is still there:
  `gcloud run services update-traffic yip-api --project "$YIP_SHARED_PROJECT" --region "$YIP_REGION" --to-revisions "<previous-revision>=100"`
  (a person, like any traffic move). This is
  the fastest undo and needs no rebuild.
- **The revision will not become ready.** Read the logs:
  `gcloud run services logs read yip-api --project "$YIP_SHARED_PROJECT" --region "$YIP_REGION" --limit 50`.
  A container that starts locally and not in Cloud Run is usually a missing environment variable
  rather than the image.
- **Sign-in fails.** Two different causes, and they look alike. If the logs say
  `IdentityNotConfigured`, the revision has no `PRIMER_IDENTITY_API_KEY`: prerequisite 3 (it was
  deployed without `--set-secrets`, or promoted through `services replace`). If the revision
  failed to deploy, or never became ready, and the logs complain about the secret, prerequisite 1.
- **The first database request fails but the revision is `Ready` and `/v1/me` answers 401.**
  Expected if prerequisites are not done: the engine is built on the first request that needs it, not at startup, so a half-filled
  configuration passes the startup probe and fails later (`primer/serving/db.py`, and KAN-256,
  which moves this into a lifespan hook).
- **Pushing an image cannot be undone usefully.** A tag can be moved by a later push of the same name, so the digest is what a revision
  really pins. Push a new tag rather
  than deleting, so that a revision referring to a digest never loses its image.
