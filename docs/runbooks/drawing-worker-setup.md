---
title: Set up GCP for the private drawing-recogniser GPU service
type: runbook
created: 2026-12-07
status: active
author: rishiparekh
tags: [drawing, cloud-run, gpu, iam, serving, KAN-38]
related: [mvp-cloud-deploy, illustration-deployment, drawing-vertex-training, app-database-and-bookshelf]
---

# Set up GCP for the private drawing-recogniser GPU service

## When to use it

Use it to stand up `yip-drawing`: a private Cloud Run service on one L4 GPU that recognises a child's
drawing for the gateway (`yip-api`). It runs the label path (SigLIP 2) and the character sheet
(Florence-2, SAM 2.1, ViTPose), so it returns the description the story writer uses. Plan slice
**S6m** in `docs/plans/mvp-cloud-deploy.md` has the decisions.

**Two phases.**
- **Steps 1–4 can be done now.** They create the identity, its read access and check the quota.
- **Steps 5–8 wait for S6m's code:** the worker and its image. Until then there is nothing to
  deploy.

**Every step is an admin's.** Each one creates a resource or changes IAM, which the guard hooks
refuse from an agent session.

**Git Bash.** The commands use `$VAR` and `\` line continuations, which PowerShell does not.

## Before you start

- Sign in as yourself: `gcloud auth login`. Use no service-account key files.
- **Check the project ID.** It is `young-illustrators-primer`, with two l's in "illustrators". A
  typo makes GCP report "permission denied … (or it may not exist)".
- Set these once per shell:

```bash
export PROJECT=young-illustrators-primer
export REGION=us-central1
export SA=yip-drawing@$PROJECT.iam.gserviceaccount.com
export GATEWAY_SA=yip-api@$PROJECT.iam.gserviceaccount.com
gcloud config set project $PROJECT
```

## Steps

### 1. Create the service's own identity

```bash
gcloud iam service-accounts create yip-drawing --project=$PROJECT \
  --display-name="yip-drawing recogniser (Cloud Run runtime)"
```

- **Expect:** `Created service account [yip-drawing]`.
- **If it says it already exists,** someone made it: skip to step 2.

### 2. Let it read the model weights, and nothing else in that bucket

The service reads `models/drawing/aliases.json` and the weights the `baseline` alias points to.

```bash
gcloud storage buckets add-iam-policy-binding gs://yip-models \
  --member=serviceAccount:$SA --role=roles/storage.objectViewer
```

- **Read-only.** It never writes to `yip-models`, so it gets no write role.

### 3. Let it read the drawings it is asked about

A request carries a `gs://` reference to the uploaded drawing; the service reads it.

- **For staging, before real uploads exist,** use a synthetic prefix in `yip-models`, as the
  illustration worker did (`illustration-staging/`). Step 2 already covers it:
  `gs://yip-models/drawing-staging/drawings/`.
- **For real children's drawings,** the uploads bucket is **`gs://yip-user-content`**. The
  app-database work owns it (`docs/briefs/app-database-and-bookshelf.md`), and it does not exist
  yet. When it does, grant read on it, and only on it:

```bash
gcloud storage buckets add-iam-policy-binding gs://yip-user-content \
  --member=serviceAccount:$SA --role=roles/storage.objectViewer
```

- **No real child's drawing goes to the service before that bucket's owner approves it** (KAN-94).

### 4. Check the GPU quota for Cloud Run services

- **Where:** in the Console, **IAM & Admin → Quotas & System Limits**. Filter for **Cloud Run** and
  **nvidia_l4_gpu_allocation_no_zonal_redundancy**, region us-central1.
- **What Google says:** a project's first Cloud Run L4 deployment in a region is automatically
  granted 3 GPUs, with zonal redundancy off. `yip-illustrate` runs on a different GPU type
  (`nvidia-rtx-pro-6000`, per `illustration-deployment.md`), so it does not use this L4 quota.
- **If the limit shows 0** and the first deployment does not lift it, request 1.

### 5. Push the image (after S6m's code exists)

S6m's PR names the tag. Build and push it as in `drawing-vertex-training.md`, step 1–2:

```bash
export TAG=<the commit S6m names>
export IMAGE=$REGION-docker.pkg.dev/$PROJECT/yip/drawing-worker:$TAG
gcloud auth configure-docker $REGION-docker.pkg.dev
docker push $IMAGE
```

### 6. Deploy the service: private, GPU, scales to zero

```bash
gcloud run deploy yip-drawing --project=$PROJECT --region=$REGION \
  --image=$IMAGE --service-account=$SA \
  --no-allow-unauthenticated \
  --gpu=1 --gpu-type=nvidia-l4 --no-gpu-zonal-redundancy \
  --cpu=8 --memory=32Gi --no-cpu-throttling \
  --min-instances=0 --max-instances=1 --concurrency=1 --timeout=300
```

- **`--no-allow-unauthenticated`:** only callers granted `run.invoker` (step 7) can reach it.
- **The GPU and its size:** one L4. Google requires at least 4 CPU and 16 GiB, and recommends 8 CPU
  and 32 GiB.
- **`--no-cpu-throttling`:** instance-based billing, which Google requires for GPU services.
- **`--min-instances=0`:** decided 2026-12-07. Nothing runs while idle, and the GPU is billed only
  while an instance is alive. The first call after a quiet spell waits for a cold start; that is
  fine because the book is built in the background. Check the current L4 rate at
  <https://cloud.google.com/run/pricing> before raising it. One warm L4 is roughly $16 a day for
  the GPU alone.
- **`--max-instances=1`:** a cost ceiling. It must stay below the region's GPU quota.

### 7. Let only the gateway call it

```bash
gcloud run services add-iam-policy-binding yip-drawing --project=$PROJECT --region=$REGION \
  --member=serviceAccount:$GATEWAY_SA --role=roles/run.invoker
```

**Check:**

```bash
gcloud run services get-iam-policy yip-drawing --project=$PROJECT --region=$REGION
```

- **Expect** exactly one `roles/run.invoker` member, `serviceAccount:yip-api@…`, and **no
  `allUsers` or `allAuthenticatedUsers`**.

### 8. Smoke-check it

As an admin you can call it with your own identity token:

```bash
URL=$(gcloud run services describe yip-drawing --project=$PROJECT --region=$REGION --format='value(status.url)')
curl -sS -H "Authorization: Bearer $(gcloud auth print-identity-token)" "$URL/healthz"
```

- **Expect** `ok` and the model the `baseline` alias resolved to. The first call may take minutes
  while the instance starts and loads its weights.
- **Expect a call without the header to return 403.**

## If something goes wrong

- **"permission denied … or it may not exist":** check the project ID first (two l's).
- **Step 6 fails on quota:** go back to step 4.
- **403 from `yip-api`:** step 7 is missing, or `yip-api` is deployed with another account. Check
  `gcloud run services describe yip-api --format='value(spec.template.spec.serviceAccountName)'`.

**Undo, in reverse order:**

```bash
gcloud run services remove-iam-policy-binding yip-drawing --project=$PROJECT --region=$REGION \
  --member=serviceAccount:$GATEWAY_SA --role=roles/run.invoker
gcloud run services delete yip-drawing --project=$PROJECT --region=$REGION
gcloud storage buckets remove-iam-policy-binding gs://yip-models \
  --member=serviceAccount:$SA --role=roles/storage.objectViewer
gcloud iam service-accounts delete $SA --project=$PROJECT
```

- **Deleting the service stops all billing for it.** Scaling to zero already does while it is
  idle.
- **Prefer disabling the service account to deleting it** (`gcloud iam service-accounts disable
  $SA`) if you might come back. A new account created under the same name is a different
  identity, and none of the old grants carry over to it.
