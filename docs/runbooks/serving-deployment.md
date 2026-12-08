---
title: Build, deploy and verify the private serving gateway
type: runbook
created: 2026-12-08
status: active
author: rishiparekh
jira: [KAN-136]
tags: [serving, deployment]
related: [mvp-cloud-deploy, app-database, where-secrets-live]
---

# Build, deploy and verify the private serving gateway

## When to use it

When `yip-api` needs a new revision: after a merge that changes `src/primer/serving/`, after a
change to `infra/serving/service.yaml`, or to roll back.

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

**Steps only a person may run.** `.claude/hooks/guard_cloud.py` refuses these for an agent, and the
refusals are correct — do not work around them:

| Step | Why it is a person's |
|---|---|
| `gcloud auth configure-docker`, `gcloud auth print-identity-token` | changes or mints credentials |
| Moving traffic (`gcloud run services replace`, `update-traffic`) | takes the live service with it |
| Any IAM policy write | grants standing access |

An agent **may** build, push, and deploy a revision with `--no-traffic`. That is the split this
runbook is written around: an agent can get a verified revision ready, and a person decides it
serves.

**Two prerequisites that are not this runbook's, and that the gateway does not work without.**
Deploying without them gets you a service that answers `/healthz` and `/v1/books:dryRun` on Fakes
and fails on the first request that touches identity or the database:

1. `roles/secretmanager.secretAccessor` on `primer-identity-api-key` for
   `yip-api@$YIP_SHARED_PROJECT.iam.gserviceaccount.com`. As of 2026-12-08 that secret had **no IAM
   bindings at all**, so sign-in fails. Check with
   `gcloud secrets get-iam-policy primer-identity-api-key --project $YIP_SHARED_PROJECT`; an
   `etag` and nothing else means nobody can read it.
2. The migrations and the §6 grants applied to the `primer` database
   (`docs/runbooks/app-database-identities.md`). `alembic upgrade head` refuses unless
   `PRIMER_DML_ROLE` or `PRIMER_NO_DML_ROLE=1` is set, which is deliberate.

## Steps

### 1. Build from `main`, not from your branch

This is the step most likely to go wrong, because a feature worktree builds without complaint and
the result looks identical. Export the commit you mean to ship rather than building the working
tree:

```bash
SRC=$(mktemp -d)
git archive origin/main | tar -x -C "$SRC"
SHA=$(git rev-parse --short origin/main)
```

Building from a feature branch ships unreviewed code to a real service. It has already nearly
happened once: a build taken from a worktree carrying an unmerged safety policy behaved differently
from `main` in a way only a side-by-side smoke test showed.

### 2. Build and tag with the commit

```bash
IMG="$YIP_REGION-docker.pkg.dev/$YIP_SHARED_PROJECT/yip/yip-api:$SHA"
docker build -f "$SRC/infra/serving/Dockerfile" -t "$IMG" "$SRC"
```

About 1.26 GB and a minute on a warm cache. The tag is the short commit, as the other images in
the repository use, so a running revision names the source it came from.

### 3. Smoke-test the image before it leaves the machine

```bash
docker run -d --name yip-smoke -e PORT=8080 -p 8111:8080 "$IMG"
sleep 6
curl -s http://localhost:8111/healthz
curl -s -X POST http://localhost:8111/v1/books:dryRun -H "Content-Type: application/json" \
  --data '{"child":{"age":5},"drawing":{"expected_label":"cat"},"story":{"prompt":"a cat","target_words":["cat"]},"options":{"pages":1,"style":"crayon"}}'
docker rm -f yip-smoke
```

`/healthz` returns `{"status":"ok"}`. The dry run returns a book on Fakes. Do this locally rather
than after deploying: the service is private, so verifying it in Cloud Run needs a person's
identity token, and a container that will not start is cheaper to find here.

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
  --set-env-vars "PRIMER_CLOUD_SQL_INSTANCE=$YIP_SHARED_PROJECT:$YIP_REGION:yip-db,PRIMER_CLOUD_SQL_IAM_USER=yip-api@$YIP_SHARED_PROJECT.iam,PRIMER_CLOUD_SQL_DATABASE=primer"
```

It prints the revision name and `serving 0 percent of traffic`, plus a tag URL of the shape
`https://main-<sha>---yip-api-<hash>-uc.a.run.app`.

The numbers are not arbitrary and are not yours to tune here: `maxScale 4` with a pool of 2 per
instance is what keeps the gateway inside `yip-db`'s connection budget (`app-database`, decision
2), and `containerConcurrency 8` is sized for drawing-upload memory in 1 Gi (review of #139, F4).
`--no-allow-unauthenticated` keeps the service private; **never add `allUsers`**, because
`/v1/drawings` would then let anyone send images to the drawing worker.

### 6. Verify the revision — a person, with an identity token

```bash
URL="https://main-$SHA---yip-api-<hash>-uc.a.run.app"
curl -H "Authorization: Bearer $(gcloud auth print-identity-token)" "$URL/healthz"
```

`Ready: True` on the revision only tells you the container started and listens. It is not evidence
that a route works, and `/healthz` touches no database, so it is not evidence the database is
reachable either. For that, exercise a route that reads the database **after** the two
prerequisites are done.

### 7. Move traffic — a person

```bash
gcloud run services update-traffic yip-api --project "$YIP_SHARED_PROJECT" \
  --region "$YIP_REGION" --to-revisions "<revision>=100"
```

Or apply the manifest, which is what `infra/serving/service.yaml` documents and which also carries
the startup probe and annotations the flags above do not:

```bash
sed "s/IMAGE_TAG/$SHA/" infra/serving/service.yaml > /tmp/service.yaml
gcloud run services replace /tmp/service.yaml --project "$YIP_SHARED_PROJECT" --region "$YIP_REGION"
```

`services replace` routes 100% to the new revision immediately. It is not a canary.

## If something goes wrong

- **Roll back.** Revisions are immutable and the old one is still there:
  `gcloud run services update-traffic yip-api --to-revisions "<previous-revision>=100"`. This is
  the fastest undo and needs no rebuild.
- **The revision will not become ready.** Read the logs:
  `gcloud run services logs read yip-api --project "$YIP_SHARED_PROJECT" --region "$YIP_REGION" --limit 50`.
  A container that starts locally and not in Cloud Run is usually a missing environment variable
  rather than the image.
- **Sign-in fails with the secret unreadable.** Prerequisite 1 above.
- **The first database request fails and `/healthz` is fine.** Expected if prerequisites are not
  done: the engine is built on the first request that needs it, not at startup, so a half-filled
  configuration passes the startup probe and fails later (`primer/serving/db.py`, and KAN-256,
  which moves this into a lifespan hook).
- **Pushing an image cannot be undone usefully.** Tags are cheap and immutable; push another rather
  than deleting, so that a revision referring to a digest never loses its image.
