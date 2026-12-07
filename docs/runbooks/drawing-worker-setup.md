---
title: Serve the drawing recogniser from a member's GPU, privately, for yip-api
type: runbook
created: 2026-12-07
status: active
author: rishiparekh
tags: [drawing, serving, gpu, tunnel, iam, KAN-38]
related: [mvp-cloud-deploy, illustration-deployment, drawing-vertex-training, app-database-and-bookshelf]
---

# Serve the drawing recogniser from a member's GPU, privately, for yip-api

## When to use it

Use it to run the drawing worker (`python -m primer.drawing.worker`, plan slice **S6m**) on the
member's laptop GPU, reachable by `yip-api` and nobody else.

**Why a laptop.** The KAN-38 owner decided this on 2026-12-07. The project's one RTX PRO 6000
(quota 1000 milli-GPU) is `yip-illustrate`'s, and L4 quota for Cloud Run was denied. On the
member's RTX 4060 the whole character sheet measured 2.00 GiB of VRAM and 0.82 s a drawing.

**What it costs instead.**
- **It serves only while the laptop is on, awake, online and running the worker.**
- **The drawings reach a personal machine,** so use synthetic or consented drawings only (KAN-94).
- **It runs the laptop's environment,** not a deployed image revision.

If GPU quota is granted later, the same worker runs on Cloud Run; see the last section.

**Git Bash.** GPU work runs from Git Bash on this machine; PowerShell doesn't reliably reach the
GPU.

## Before you start

- **The project's virtual environment** with the `drawing` and `sheet` extras: torch with CUDA,
  transformers 5.23.0, torchvision. The SigLIP 2, Florence-2, SAM 2.1 and ViTPose weights should
  already be in your Hugging Face cache from earlier runs.
- **Your own Google credentials:** `gcloud auth application-default login`. The worker reads
  `gs://yip-models` (the alias file and the weights) and writes crops and masks with them. Use no
  key files.
- **Free memory.** The worker needs about 3–4 GB of RAM and 2 GiB of VRAM.
  - Pause OneDrive.
  - Keep Docker Desktop capped at 6 GB (`%USERPROFILE%\.wslconfig`), or quit it.
  - Don't train on the GPU while serving: a training run takes another 5.3 GB of VRAM.
- **A tunnel program,** installed by you. One of:
  - [`cloudflared`](https://developers.cloudflare.com/cloudflare-one/connections/connect-networks/downloads/)
    (no account for a quick tunnel);
  - [`ngrok`](https://ngrok.com/download) (a free account gives one fixed address).
- **Which model it serves.** The worker serves the model the **`baseline`** alias names in
  `gs://yip-models/models/drawing/aliases.json`. On 2026-12-07 that was still the **pretrained**
  model (top-5 0.5436). The tuned one (0.9440) was only the `challenger`. To serve the tuned one,
  either promote it first (`python -m primer.drawing.register comparison promote …`, a person's
  step), or pass `--weights-folder .local-data/s6k-winner`.

## Steps

### 1. Start the tunnel and note its address

```bash
cloudflared tunnel --url http://127.0.0.1:8080
```

- **Expect** a line like `https://<random-words>.trycloudflare.com`. That's the worker's public
  address.
- **A quick tunnel's address changes every time it restarts.** For one that doesn't, use a named
  Cloudflare tunnel on your own domain, or ngrok's free fixed domain:
  `ngrok http --url=<your-domain>.ngrok-free.app 8080`.

### 2. Start the worker, with that address as its audience

In a second Git Bash window, from the repository root:

```bash
export URL=https://<the address from step 1>
.venv/Scripts/python.exe -m primer.drawing.worker --audience "$URL" \
  --artifact-uri .local-data/drawing-worker-artifacts
```

- **Expect:** `"listening"`, then, after a minute or two, `"weights loaded"` with the model id.
- **Only `yip-api` may call it.** It accepts a request only with a Google-signed identity token for
  `$URL`, issued to `yip-api@young-illustrators-primer.iam.gserviceaccount.com`. It recognises that
  account by its email, or by its unique id `100198409963848080841` (the token's `sub`), which is
  there even when a token carries no email. Every other request gets 401, even though the address
  is public.
- **It listens on `127.0.0.1` only.** The tunnel connects from this machine; nothing else on your
  network can reach it.
- **Where crops and masks go is undecided, and that is the owner's call.** They are derived from a
  child's own drawing, so they are child data. `gs://yip-models` is for model artifacts and has no
  retention rule, so do not point `--artifact-uri` there. `gs://yip-user-content` was proposed by the
  app-database brief and **does not exist** (checked 2026-12-07); creating a bucket is a region
  choice that cannot be undone. Until the owner decides, the folder above keeps them on this laptop.
  Omit `--artifact-uri` and they stay in memory and vanish when the worker stops.
- **The tunnel's provider sees every drawing.** It terminates the TLS connection, so the drawing's
  bytes pass through its infrastructure in the clear. That makes the provider (Cloudflare or ngrok) a
  processor of child data; the consent and privacy documents have to name it before real children's
  drawings are sent (KAN-94 allows synthetic or consented ones only until then).
- **The worker serves whatever `baseline` names.** The KAN-38 owner promoted the tuned model
  (`0254249274d310d4`) to `baseline` on 2026-12-07, so that is what it serves. Every later promotion
  or rollback changes which model recognises children's drawings at the worker's next start, so
  only the owner moves the alias. To pin a model regardless of the alias, serve a fixed folder with
  `--weights-folder`.
- **To serve the tuned model** without promoting it, add `--weights-folder .local-data/s6k-winner`.

### 3. Check it from outside

```bash
curl -s "$URL/healthz"
curl -s -o /dev/null -w "%{http_code}\n" -X POST --data-binary "not-a-drawing" "$URL/v1/drawings:analyse"
```

- **Expect** `{"status": "ok"}`, then **401** for the unauthenticated POST. The token is checked
  before the body is read (at the HTTP layer, so an unauthenticated body is never held in memory),
  so the body needn't be a drawing.

**Optional, to test with the real identity:** let yourself mint `yip-api`'s token for a few
minutes, call the worker as `yip-api`, then remove the grant. It's powerful, so don't leave it in
place.

```bash
gcloud iam service-accounts add-iam-policy-binding yip-api@young-illustrators-primer.iam.gserviceaccount.com \
  --member=user:<your Google account> --role=roles/iam.serviceAccountTokenCreator --project=young-illustrators-primer
TOKEN=$(gcloud auth print-identity-token --include-email \
  --impersonate-service-account=yip-api@young-illustrators-primer.iam.gserviceaccount.com --audiences="$URL")
curl -s -H "Authorization: Bearer $TOKEN" "$URL/readyz"
gcloud iam service-accounts remove-iam-policy-binding yip-api@young-illustrators-primer.iam.gserviceaccount.com \
  --member=user:<your Google account> --role=roles/iam.serviceAccountTokenCreator --project=young-illustrators-primer
```

### 4. Point yip-api at it

`yip-api` uses `primer.drawing.client.RemoteRecognizer("$URL")` as `build_book`'s recogniser. Wiring
it in, and the setting that holds the URL, is S9 / KAN-136's. Give that owner the address. With a
quick tunnel, give the new address every time the tunnel restarts.

### 5. While it's serving

- **Keep the laptop plugged in,** with sleep off, and both windows open.
- **Watch the worker's log lines:** one per request, with route, status, latency, model and the
  number of characters found. Never a drawing, label or description.

## If something goes wrong

- **Every call gets 401:**
  - check that `--audience` is exactly the address callers use, with no trailing path;
  - check that the caller is `yip-api@…`. A token without an `email` claim (gcloud impersonation
    without `--include-email`) is still accepted by the account's unique id. Naming any caller with
    `--allowed-caller` or `--allowed-caller-id` replaces **both** defaults, so a worker started that
    way no longer admits `yip-api` unless you list it;
  - check the caller fetched its token for that audience.
- **`/readyz` stays 503:** the weights are still loading, or they failed. A failure shows as
  `"weights failed to load"` with an error type.
  - **No baseline alias:** the alias file has no `baseline`.
  - **OSError:** a missing Hugging Face file.
  - **ValueError:** the downloaded weights' sha256 doesn't match the one in the model's record
    (the worker fetches the file once more before it refuses). The log's `detail` field says which
    cause it was.
- **CUDA out of memory:** something else is on the GPU. Stop any training run.
- **The laptop ran out of memory or slept:** see *Before you start*. Restart the tunnel and the
  worker, and with a quick tunnel, give `yip-api` the new address.

**Undo:**
- Ctrl-C in both windows. The tunnel's address stops working at once, and nothing in GCP changed.
- Crops and masks written under `--artifact-uri` stay until a person deletes them (delete
  `.local-data/drawing-worker-artifacts/` when you are done).

## If GPU quota is granted later: Cloud Run

The same worker runs as a private Cloud Run service, with two flags the laptop does not need: it
must listen on all interfaces (`--host 0.0.0.0`; the default is loopback, for the tunnel) and it
needs `--audience` set to the service's URL. Cloud Run's own IAM then does the caller check too;
keep the worker's own check as well.

1. **A runtime account** `yip-drawing@…`, with `roles/storage.objectViewer` on `gs://yip-models`.
   Add read on `gs://yip-user-content` once that bucket exists (the app-database work owns it).
2. **Push an image** with the worker. S6l's drawing image, with a serving entrypoint, is a
   follow-up.
3. **Deploy:**
   ```bash
   gcloud run deploy yip-drawing --no-allow-unauthenticated --service-account=yip-drawing@… \
     --gpu=1 --gpu-type=nvidia-l4 --no-gpu-zonal-redundancy --cpu=8 --memory=32Gi \
     --no-cpu-throttling --min-instances=0 --max-instances=1 \
     --args=--host=0.0.0.0,--audience=https://<the service's URL>
   ```
   The `--audience` is the service's own URL. Per Google's GPU page (read 2026-12-07), a GPU service
   needs instance-based billing and at least 4 CPU and 16 GiB.
4. **Only `yip-api` may invoke it:** `gcloud run services add-iam-policy-binding yip-drawing
   --role=roles/run.invoker --member=serviceAccount:yip-api@…`, with no `allUsers`.
