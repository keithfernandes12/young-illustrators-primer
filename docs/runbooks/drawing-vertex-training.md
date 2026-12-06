---
title: Train the tuned drawing recogniser on Vertex AI from the drawing image
type: runbook
created: 2026-12-04
status: active
author: rishiparekh
tags: [drawing, vertex, gpu, docker, training, KAN-38]
related: [mvp-cloud-deploy, model-development, bounded-local-training-for-agents, drawing-candidate-ci-setup, mlflow-server]
---

# Train the tuned drawing recogniser on Vertex AI from the drawing image

## When to use it

Use it to produce the drawing stage's first **registration-eligible** run. The training ADR's
clause 4 admits only a run reproducible on Vertex from the area's container, against the frozen
data version. It trains S6k's winner (`src/primer/drawing/configs/drawing_train_tuned.yaml`:
learning rate 3e-5, weight decay 0.1, country cap 0.25, 2,000 steps), whose laptop run scored
`drawing_top5_acc` 0.9440 on `test`.

**Every cloud step is a person's** (clause 1). An agent built and tested the image locally; a
person pushes it, launches the job and logs the result.

**Git Bash only.** The commands use `$VAR`, `\` continuations and `$(...)`.

## Before you start

The run is in the **shared project**, `young-illustrators-primer`, not in a member's compute
project (the owner's decision of 2026-12-04). `docs/runbooks/drawing-candidate-ci-setup.md`
step 1 records it, and step 4, "The training service account", has the commands for what the
project owner must have set up:
- push to the Artifact Registry repository `yip` (us-central1);
- `roles/aiplatform.user` for you on the project (unless you are an Owner or Editor), to start the
  job, and `roles/iam.serviceAccountUser` on `yip-trainer`;
- the service account `yip-trainer@young-illustrators-primer.iam.gserviceaccount.com`, which can
  **read** `gs://young-illustrators-primer-data` and `gs://yip-models`, **write** only under
  `gs://yip-models/runs/drawing/`, and write logs (step 4 of the setup runbook sets it up this way;
  the read on `yip-models` is what lets the upload check for an existing run first);
- the Vertex AI API enabled (`gcloud services enable aiplatform.googleapis.com`);
- custom-training quota for **one NVIDIA L4** in us-central1.

**An L4, not a T4.** `train.py` stops every run at 30 minutes (the ADR's ceiling, which it enforces
for everyone). The same config took 1,428 s on an RTX 4060 laptop GPU; a T4 is slower and would be
stopped before 2,000 steps. A run the clock stops trains less than the config says and is not the
run S6k selected.

**Cost.** One job is about 30 minutes of one `g2-standard-8` with one L4, billed to the shared
project. It is **unpriced here**: check the current Vertex AI custom-training price for that machine
before launching, and tell the owner the figure. Nothing is billed when no job runs.

```bash
export PROJECT=young-illustrators-primer
export REGION=us-central1
export SHA=$(git rev-parse --short HEAD)
export IMAGE=$REGION-docker.pkg.dev/young-illustrators-primer/yip/drawing:$SHA
export RUN_NAME=tuned-$SHA-$(date +%Y%m%d)
```

## Steps

### 1. Build the image from a clean checkout

```bash
git status --short        # must print nothing: the image records $SHA as its code
docker build -f src/primer/drawing/Dockerfile --build-arg GIT_SHA=$SHA -t $IMAGE .
```

- **A container cannot prove the checkout was clean.** `git_dirty` is `unknown` in the record,
  because an installed package has no `.git`; the `git status` above is the only check.
- **The Python packages are pinned.** `src/primer/drawing/constraints.txt` holds the versions of the
  image `16a1be2`, so a rebuild installs the same Python packages as the one whose 300-step check
  matched the laptop (the S6k winner's 0.9440 was measured on a laptop, not in that image). The base
  image tag, the apt packages and torch's own dependencies are not pinned. Its header says how
  to regenerate it; do that, and rerun the 300-step check below, whenever a pin moves.
- **Expect** an image of about 10.7 GB uncompressed (measured 2026-12-04; `docker images` shows
  the uncompressed size, and the push is compressed). The first build downloads `python:3.13-slim`
  and torch 2.14.1+cu130 with its CUDA libraries, and took about 4 minutes after the downloads.
- **Docker Desktop needs memory headroom.** On a 15 GB laptop its WSL VM grew to 10 GB during the
  first build and the machine ran out; capping it (`memory=6GB` under `[wsl2]` in
  `%USERPROFILE%\.wslconfig`, then `wsl --shutdown`) let the build finish.
- **Check it on your GPU first** with S6d-1's 300-step wiring config (about 6 minutes; your own
  gcloud credentials are mounted read-only so it can read the data bucket; `MSYS_NO_PATHCONV=1`
  stops Git Bash rewriting the container's paths, `docs/engineering/model-containers-on-windows.md`):

  ```bash
  MSYS_NO_PATHCONV=1 docker run --rm --gpus all -e PRIMER_DATA_URI=gs://young-illustrators-primer-data \
    -v "$APPDATA/gcloud:/root/.config/gcloud:ro" -v drawing-hf:/hf $IMAGE \
    primer.drawing.train --train-config /work/src/primer/drawing/configs/drawing_train.yaml \
    --data-version v1.1 --out /tmp/smoke --device cuda
  ```

  It should end `300 steps (max_steps, …)` with a rising `val` top-5 and `checkpoint round trip
  True`. Measured 2026-12-04 on image `16a1be2` (RTX 4060, Docker Desktop): 289 s, `val` top-5
  0.5527 to 0.8320 on 512 drawings, 5.27 GB peak VRAM, the same as S6d-1's laptop run of this config
  (0.555 to 0.832).

### 2. Push it

```bash
gcloud auth configure-docker $REGION-docker.pkg.dev
docker push $IMAGE
```

- **Expect** the torch layer to upload once; another area's image built on the same first lines
  reuses it.
- **Undo:** `gcloud artifacts docker images delete $IMAGE`.

### 3. Fill in the job spec

In a copy of `infra/vertex/drawing-train-tuned.yaml`, replace `GIT_SHA` (twice) with `$SHA` and
`RUN_NAME` with `$RUN_NAME`. The project and the service account are already the shared project's.
Check the field names first: `gcloud help ai custom-jobs create`.

### 4. Launch

```bash
gcloud ai custom-jobs create --project=$PROJECT --region=$REGION \
  --display-name=drawing-$RUN_NAME --config=<your copy of the spec>
gcloud ai custom-jobs stream-logs <JOB_ID> --project=$PROJECT --region=$REGION
```

- **Expect** the log to end with `uploaded manifest.json, train.json, vision.safetensors to
  gs://yip-models/runs/drawing/$RUN_NAME (stopped by max_steps, where=vertex)`.
- **If the job ends Failed with `incomplete: stopped by wall_clock`,** the machine was too slow:
  the run is not the selected configuration. The folder was uploaded for diagnosis. Do not
  register it.
- **A hung job bills while it runs:** `gcloud ai custom-jobs cancel <JOB_ID> --project=$PROJECT
  --region=$REGION`.

### 5. Log it to MLflow (tunnel open)

The job cannot reach MLflow (IAP only), so it wrote its record to the bucket. With the tunnel open
(`docs/runbooks/mlflow-server.md`):

```bash
MLFLOW_TRACKING_URI=http://localhost:5000 MLFLOW_EXPERIMENT_NAME=yip-drawing \
  python -m primer.drawing.cloud_train log gs://yip-models/runs/drawing/$RUN_NAME --owner <you>
```

- **Expect** a `train` run tagged `where=vertex`: the job wrote it into `train.json`, so it holds
  whichever machine logs it. It also carries an `image_uri` param.
- `log` refuses without `MLFLOW_TRACKING_URI`, and logging the same folder twice makes two runs:
  log it once.

### 6. Measure and compare it

Download the folder and run S6i's comparison against the current baseline, as for any candidate
(`python -m primer.drawing.compare … --mlflow`). Its accuracy file is then a Vertex run's, which is
what a registration reads.

## What this does not do

- **Register anything.** The MLflow Model Registry path of `register.py` is still a stub.
- **Promote anything.** The comparison baseline moves only by `register comparison promote`.
- **Price the run, or time the first steps on an L4.** Both are deferred, to KAN-206 (price) and KAN-207 (timing): the cost
  is unpriced above, and the claim that an L4 finishes inside the 30-minute clock rests on the
  laptop's 1,428 s, not on a measurement on an L4.

## If something goes wrong

- **`docker run --gpus all` finds no GPU:** Docker Desktop's WSL 2 backend must be on, with a
  current NVIDIA driver.
- **The job fails reading the data bucket:** the service account lacks `objectViewer` on it.
- **`refused: … already holds vision.safetensors`:** choose a new `RUN_NAME`; runs are never
  overwritten.
