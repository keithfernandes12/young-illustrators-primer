---
title: Deploy and verify the private illustration worker
type: runbook
created: 2026-12-05
updated: 2026-12-08
status: active
author: Adit-Vakil
jira: [KAN-42, KAN-94, KAN-105]
tags: [illustration, deployment]
related: [mvp-cloud-deploy, model-development]
---

# Deploy and verify the private illustration worker

## Current evidence

On Dec 5 (America/New_York), Cloud Build produced and import-tested the CUDA container from commit
`1be0f0d1db5ffaa7ddefe145cb9c4cfeafde4b2c`. Build
`3da3602b-bfab-4503-93b9-a43065f14f11` succeeded in about 10 minutes. Its immutable image is
`us-central1-docker.pkg.dev/young-illustrators-primer/yip/yip-illustrate@sha256:034787bd56ec2a7d2137722ec9fd9eb5d523506c932da2a83abfebf3d917aa5c`.
The build used no GPU. Later source fixes are not contained in that image: rebuild and repeat smoke
before releasing a different source revision. The immutable model package
`24a20f3ffe0e7e26` was materialized from the local cache, file hashes checked, files made read-only,
and one page generated with networking disabled. CPU load was 8.79 s and generation 80.39 s.
This validates offline packaging/loading on CPU, not L4 performance. Three builds cost an estimated
$0.44 in build compute, excluding storage/logs and the CPU demo; actual billing was inaccessible.
The authorized test budget is $5 total.
After the first completed test phase, recorded billable instance time plus three build estimates totaled
approximately **$3.46 in compute**. Storage/logs, discounts and ingestion lag are excluded; this is
not an invoice. That phase ended with GPU routing cleanup. A final current-source build and smoke
must be recorded separately rather than attributed to the earlier image.

Google denied the requested Cloud Run L4 serving quota in `us-central1`. The approved Vertex
training quota does not cover Cloud Run. The alternative L4 request in `us-east4` was also denied.
On Dec 6, Google approved 1000 milliGPU (one full GPU) of Cloud Run RTX PRO 6000 quota in
`us-central1`. An explicitly authorized,
private CPU demo uses four CPUs, 16 GiB, minimum zero and maximum one instance, with the same
pinned model. The first revision, `yip-illustrate-00001-6sw`, generated and stored a valid 512x512 PNG
in 594.8 seconds, but the client timed out without its response. That is not an end-to-end PASS.
Revision `yip-illustrate-00002-ruh` is a zero-traffic canary with four OpenMP/MKL threads. Its
server logged HTTP 200 after 601.5 seconds; the client did not receive that response promptly.
Thread limits did not improve latency. Do not promote this CPU fallback or assume it meets the
frontend's timeout. No complete request/response smoke PASS is recorded for it.

Runtime access and the 30-day lifecycle for `illustration-staging/pages/` are configured. The
latency log metric and a 2% server-error alert with an owner email channel are installed; notification
delivery has not been tested. IAM contains no public invoker grant. Gateway invocation still needs
the gateway's actual service-account identity. Quality validation, real retraining, a production
release, and the recorded fresh-environment demonstration remain open. Synthetic staging promotion
and rollback were subsequently verified as recorded below.

## Verified RTX staging canary

Under the owner's explicit approval, revision `yip-illustrate-00003-kix` uses one
`nvidia-rtx-pro-6000`, 20 CPUs and 80 GiB in `us-central1`, with the immutable image and package
above, the existing runtime account, and the same synthetic input/output prefixes. It has no
`--allow-cpu` flag. CUDA readiness passed. An IAM-authenticated synthetic house page returned
HTTP 200 in **7.43 seconds**, with **7304 ms** generation; the response's config SHA matched the
selected package and `conditioned_on_sketch` was true. The stored PNG was downloaded, checked for
its PNG signature and visually opened. End-to-end single-page GPU smoke: PASS. This is one page,
not a p95, a quality evaluation or a full-book measurement.

The initial canary used `https://canary---yip-illustrate-gcrq5dtgma-uc.a.run.app`, requiring IAM.
At the end of the bounded test, its tag was removed and the original CPU route was restored.
The ordinary service URL must not be handed to the frontend as a verified GPU endpoint. Immutable
GPU revisions remain available for a later authorized release; there is no active GPU route now.
All invocations remain synthetic until the safety gate is implemented.

### Six-page sample and staging rollback

The same model/image was deployed as `yip-illustrate-00004-muk`; only a verification label in the
environment differed. Six sequential pages through `PageClient`, from the same synthetic house
sketch with six page texts, completed in **15.0 s**, including stored-PNG reads. All six PNGs were
decoded and verified. Observed response times were 8.2277, 1.0575, 1.0441, 1.0668, 1.0307 and
1.0788 seconds: sample p50 **1.062 s**, nearest-rank sample p95 **8.228 s**, which with six samples is simply the slowest (first, cold)
page. Six observations from
one sketch do not establish a production SLO or the whole story/readability/safety/narration path.
Interactive developer credentials were used; gateway service-account invocation remains untested.

On this private synthetic staging service, `promote.sh` sent normal routing to `00004-muk`.
An actual page then returned and its stored PNG verified in **2.252 s** (2116 ms generation).
`rollback.sh` restored the previously tested GPU revision `00003-kix`. The first readiness call
returned 429 because the newer revision's retained `canary` tag still occupied the one-instance
limit. Removing that tag drained the competing revision; the next bounded check returned a real
page and verified PNG in **8.539 s** (8471 ms generation). Staging promotion/rollback smoke: PASS
with an explicit drain step, **not a zero-downtime guarantee**.

For a one-instance rollback, remove the newer canary tag, run the existing rollback script with
the exact previously verified GPU revision, then check readiness before generating a page:

```bash
gcloud run services update-traffic yip-illustrate --project young-illustrators-primer \
  --region us-central1 --remove-tags=canary
YIP_SHARED_PROJECT=young-illustrators-primer YIP_REGION=us-central1 \
  bash .claude/skills/deploy-cloud-run/scripts/rollback.sh yip-illustrate "$PREVIOUS_GPU_REVISION"
```

These route changes need the deployment owner's authorization. Bound readiness polling; on
continued capacity errors stop rather than automatically retrying billed generation or increasing
the instance cap. At test completion, routing was restored to `00001-6sw`, all GPU tags removed,
and private IAM rechecked. No ongoing GPU workload was enabled.

Measurements and the complete pinned worker config were logged to the shared MLflow experiment
`yip-illustration`, run **`bbd8cf74a899458fb240c856881f3187`**, through the existing IAP tunnel.
The run is `evaluation_kind=deployment_smoke`, `selected=false`, `quality_validated=false`, and
records synthetic input provenance. No model was retrained or registered from these numbers.

For replication, pass `--gpu-type nvidia-rtx-pro-6000` to the renderer; L4 remains the default.
Both the service-wide and revision-wide maxima must be one. A leftover service maximum of three
caused resource validation to request 60 CPUs/240 GiB and fail despite the revision maximum being
one. For subsequent deployment through the existing canary script, explicitly use:

```bash
YIP_SHARED_PROJECT=young-illustrators-primer YIP_REGION=us-central1 \
  bash .claude/skills/deploy-cloud-run/scripts/deploy_canary.sh yip-illustrate "$IMAGE_BY_DIGEST" \
  --gpu=1 --gpu-type=nvidia-rtx-pro-6000 --cpu=20 --memory=80Gi \
  --no-gpu-zonal-redundancy --no-cpu-throttling --min=0 --max=1 \
  --min-instances=0 --max-instances=1 --timeout=300 \
  --args=primer.illustration.worker,--config,/models/config.yaml,--config-sha256,"$CONFIG_SHA256",--weights-dir,/models
```

The explicit args remove the CPU fallback flag if a previous revision was a CPU demo. Preserve
the private IAM policy, model mount, output prefix and offline environment. This image is the
already built `1be0f0d` snapshot, not a claim that newer unbuilt source or the Stage 6 stack was
deployed. Before scoring complete books offline, mirror the selected consistency embedder too;
the current SD/ControlNet package does not include its CLIP/DINO weights.

At published Iowa on-demand rates, GPU + 20 CPUs + 80 GiB cost approximately $3.19 per allocated
instance-hour ($0.80 per 15 minutes), before storage/logs and discounts. Minimum zero allows idle
scale-down but is not a hard spending cap. The authorized test budget remains $5 total; no ongoing
traffic or automatic paid builds are authorized.

## Current-source worker verification

Cloud Build `a3347d40-d81f-4f0a-b5e2-8231f1c0d676` built commit
`8ed90c3c222238532b6e9f41ad45a7f707e5a210` successfully with a 900-second build limit. The immutable
image is `us-central1-docker.pkg.dev/young-illustrators-primer/yip/yip-illustrate@sha256:b7949ef98ef3713d51ae10c7e68273f0e8cb7604824be3f7ca263c53efc80d25`.
The existing immutable package passed the current stricter file/SHA checks, including tokenizer
metadata, so no model contents were overwritten. Revision `yip-illustrate-00009-kol` ran that exact
image with the same RTX configuration. CUDA readiness and one synthetic page passed: HTTP 200 in
**6.54 s**, generation **6393 ms**, matching model config SHA and a downloaded PNG.
Shared MLflow run `1b0cd05fdd034ac397a5cbded17bc3ec` in `yip-illustration` records that exact
source/image smoke as deployment evidence, with `selected=false` and no registry promotion.

The runner checked recorded compute against a reserve before generation and removed only its own
test tag in `finally`. The ordinary route stayed on `00001-6sw`; no GPU tag remained afterward.
This is the current-source baseline, not a trained LoRA or a production-quality release. Further
book-consumer work still needs the actual gateway runtime identity; none exists in the project at
this checkpoint, so no account was invented or granted access.

## Temporary CPU demo

Pass `--cpu-demo` to `prepare_service.py` only for the synthetic fallback. It removes GPU requests,
adds `--allow-cpu`, limits CPU threads to four, labels the service `yip-mode=cpu-demo`, and sets the
server request deadline to 900 seconds. The normal template remains GPU-only. Use the explicit
`--timeout 900` option with the release smoke command for this demo; `PageClient(..., timeout=900)`
is available to an asynchronous job consumer. Neither setting changes the browser's timeout or
establishes acceptable latency. A timed-out generation is not automatically retried because its
image may already have been stored. Do not run CPU generation inside a synchronous book request.
Use the team's existing gateway job/database work under KAN-136; it must return job status promptly
and authorize page image access before production integration.

## Before you start

Use a clean clone and Python >=3.11. Install the package with `pip install -e '.[dev,illustration,consistency]'`.
A person runs `gcloud auth login` and `gcloud auth application-default login`. No credential JSON keys.
Verify the shared project's billing credits and spending authorization with its owner before a paid run.

Keith must confirm the region, output bucket with lifecycle, and runtime account, and grant scoped
model/drawing reads and output creates. Project Editor does not prove access to the registry's
MLflow server behind IAP or permission to impersonate every runtime account. For the synthetic staging test, the owner can review and run
`DEPLOYER_MEMBER=user:YOUR_EMAIL bash infra/illustration/bootstrap-runtime.sh`. It creates the dedicated account and scopes reads
and creates to model, synthetic input and staging-page prefixes in `yip-models`. Adit and Diya are both authorized deployers for this runtime account. The staging
output is `gs://yip-models/illustration-staging/pages/`; real uploads still need their separately
approved bucket and retention. The worker service must require IAM authentication; grant the gateway identity `roles/run.invoker` on that service.
The artifact model bucket exists as `gs://yip-models`; use only its synthetic staging prefixes for the bounded test.
Use synthetic sketches until generated-image safety is wired under KAN-94.

## Release procedure

1. Run verification in the clone's virtualenv.
   ```bash
   .venv/bin/python .claude/skills/verify/scripts/verify.py
   ```
   Require PASS on the final source. Reconcile with current `main` and record the commit.

2. Produce a real-model evaluation. The current illustration evaluator is still a stub. The
   `clip_consistency` release threshold is ≥ 0.6883 (KAN-48), a page-pair placeholder that is re-set
   from generated books. The owner must implement the evaluator before a release can be called
   quality-validated. Log `illustration.yaml` and
   `clip_consistency` to shared MLflow, with tags `stage=illustration`, `selected=true`,
   `evaluation_kind=real`, and `model_config_sha256` equal to the exact file SHA256.
   Registration checks these fields, the numerical score, and both pinned model revisions.
   ```bash
   python -m primer.illustration.register --run-id "$RUN_ID" --min-consistency "$APPROVED_THRESHOLD"
   ```
   This publishes `primer-illustration` and moves only the candidate alias. Moving production or
   rollback requires the person's `--confirm`. Synthetic plumbing metrics cannot qualify a release.

3. Freeze the deployment selection to a numeric registry version and hash.
   ```bash
   python -m primer.illustration.registry --version "$REGISTRY_VERSION" \
     --sha256 "$CONFIG_SHA256" --out /tmp/illustration.yaml
   ```
   The destination must not exist. A hash mismatch refuses startup. Package that exact config with
   the pinned fp16 SD snapshot under `base/` and ControlNet under `controlnet/`, from the local cache:
   `python -m primer.illustration.artifact --offline --config /tmp/illustration.yaml --out .local-data/illustration-models`.
   It writes `.local-data/illustration-models/CONFIG_ID/` (`CONFIG_ID` is the first 16 characters of
   the config's SHA-256), with the config as `config.yaml`, and refuses a folder that already exists.
   The package verifies file sizes and SHA256 digests; a person publishes the folder using
   `gcloud storage rsync --recursive LOCAL_PACKAGE gs://yip-models/models/illustration/CONFIG_ID`.
   Check that the destination does not already exist before publishing; never rewrite a version. Never upload into the frozen data bucket.

4. With a confirmed budget, build the final clean commit remotely.
   ```bash
   export YIP_SHARED_PROJECT=young-illustrators-primer YIP_REGION=us-central1
   SHA=$(git rev-parse HEAD)
   IMAGE="$YIP_REGION-docker.pkg.dev/$YIP_SHARED_PROJECT/yip/yip-illustrate:$SHA"
   gcloud builds submit --project "$YIP_SHARED_PROJECT" --region "$YIP_REGION" \
     --config infra/illustration/cloudbuild.yaml \
     --substitutions "_GIT_SHA=$SHA,_IMAGE=$IMAGE" --timeout 1800s .
   ```
   The import check must succeed and an immutable digest must be recorded. Direct inference
   dependencies are constrained to measured versions; transitive dependencies are not fully locked.
   Redeploy the verified digest, not a moving image tag. This build uploads no model weights.

5. Render `infra/illustration/service.yaml` using the selected release, for example
   `python infra/illustration/prepare_service.py --image "$IMAGE_BY_DIGEST" --config-sha256 "$CONFIG_SHA256" --service-account "$RUNTIME_SA" --model-bucket yip-models --model-prefix "models/illustration/$CONFIG_ID" --output-uri "$OUTPUT_URI" --out /tmp/illustration-service.yaml`.
   Select the digest, config SHA256,
   model bucket/prefix, output prefix and runtime account. Search for all remaining uppercase
   placeholders before applying. The template uses 4 vCPU/16GiB, one L4, concurrency 1, min 0/max 1,
   instance billing, read-only model mount and startup/liveness probes. Region and limits require
   confirmation. The startup probe allows 240 seconds for the worker to check every weight file's SHA-256
   and then load them, both over the read-only mount; measure the two on the L4 and raise
   `failureThreshold` if they need longer. The template never passes `--allow-file-refs`.
   A person bootstraps the first revision with `gcloud run services replace /tmp/illustration-service.yaml --project young-illustrators-primer --region us-central1` after reviewing it.
   Subsequent canaries use the existing `deploy_canary.sh` script with `--no-traffic --tag`, preserving
   all service settings. First deployment starts serving traffic and is person-only under the repo's
   deploy-cloud-run skill.

6. Verify one synthetic page, including reading the stored output PNG.
   ```bash
   umask 077
   TOKEN_FILE=$(mktemp)
   gcloud auth print-identity-token > "$TOKEN_FILE"
   python -m primer.illustration.release --url "$CANARY_URL" --token-file "$TOKEN_FILE" \
     --drawing-ref "$SYNTHETIC_DRAWING_REF" --config /tmp/illustration.yaml
   rm -- "$TOKEN_FILE"
   ```
   Require PASS and record generation time. The caller needs invoke permission plus read access
   to the output artifact. An authenticated non-person identity must mint a token for the worker's
   audience. Do not use a real child's input for this test.
   Add `--pages 6` to sample six sequential page indices, verify every stored PNG and report sample
   p50/p95 response times (with at most six pages, the p95 is the slowest page). The CLI refuses more than six requests and stops at the first failure;
   it performs no generation retry. This command repeats the fixed synthetic smoke text, while
   the dated live sample above used six different page texts through `PageClient`. Its aggregation
   and request bound were checked hermetically; the new CLI profile itself was not rerun live after
   the budgeted GPU test ended. Obtain a fresh token and ADC/storage-read access as above before a
   future authorized replay. A small sample is not a production SLO or a full-book measurement.

7. Collect enough requests for p50/p95, failure rate, cold start and cost per page. A single
   request is smoke evidence, not a latency percentile or quality evaluation. The worker writes
   request latency/status and aggregate sketch quality without prompt text or input references.
   `infra/illustration/latency-metric.yaml` defines the log distribution; `error-alert.json` defines
   a 2% error-ratio condition. The owner installed both, the alert with an email channel (see the
   status above). The committed `error-alert.json` stays a template, disabled and with no channel, so
   a fresh install from it must attach a channel and enable it. Calibrate quality/drift limits with approved data before use.
   The worker logs one "page quality" record per page. Export a window of them with
   `gcloud logging read 'resource.type="cloud_run_revision" AND resource.labels.service_name="yip-illustrate" AND jsonPayload.message="page quality"' --project young-illustrators-primer --freshness 7d --format json > window.json`;
   `monitor` reads that export as it is, or a file of plain rows.
   ```bash
   python -m primer.illustration.monitor --baseline baseline.json --observed window.json \
     --policy approved-monitor-policy.json --out retraining-request.json
   ```
   Policy shape is `{"min_samples": 100, "mean_shift": {"sketch_lift": 0.1,
   "stroke_share": 0.1, "bbox_share": 0.1}}`. These numbers only illustrate the file shape;
   they are not approved defaults. Insufficient data or a breach exits nonzero. A breach produces
   a retraining request; it does not train or deploy anything.

8. A person promotes/rolls back using the existing scripts after the actual-candidate gate and smoke.
   ```bash
   bash .claude/skills/deploy-cloud-run/scripts/promote.sh yip-illustrate
   bash .claude/skills/deploy-cloud-run/scripts/rollback.sh yip-illustrate
   ```
   Promotion uses the revision tested by the canary. Test rollback against a previously working
   revision and repeat smoke before calling rollback verified. The first deployment has no previous
   revision to roll back to. Never change the model alias to conceal a bad revision.

## Repository automation and frontend

`infra/illustration/trigger.yaml` prepares the main-branch Cloud Build trigger for illustration files.
It is disabled to prevent unbounded spend during the $5 test. Keith connects GitHub and enables it
only after approving an ongoing budget and service identity. It automates build/import checks,
not deployment. CI-to-canary release still needs the real candidate evaluator/gate and runtime IAM.
A person owns live traffic promotion under the current ADR. Document that policy exception when
presenting the course's automatic production redeployment requirement.

`PageClient` refreshes an IAM token for each page and verifies the selected model hash and returned
page. The gateway must enqueue book jobs and return an accepted/job status response promptly, then
poll or stream page readiness. Current frontend's 90-second whole-book wait cannot be assumed to
fit local six-page generation. Measure the L4 before setting a final timeout. Serve generated PNGs
through a parent-authorized gateway route, or issue short-lived URLs after authorization; `gs://`
references cannot be used directly by a browser. This PR supplies the page client, not the gateway
job/database implementation owned by KAN-136. KAN-105 consistency handling is still required.

## Gateway integration handoff

After KAN-105/#110 and its monitoring follow-up #111 land, the asynchronous book consumer can use:

```python
import os
from primer.illustration.client import PageClient, RemoteIllustrator
from primer.illustration.model import IllustratorModel

# These are explicitly selected deployment settings, not browser-controlled request parameters.
service_url = "https://yip-illustrate-gcrq5dtgma-uc.a.run.app"
request_url = os.environ["ILLUSTRATION_WORKER_URL"]  # a currently verified GPU route, selected by the deployer
config_sha = "24a20f3ffe0e7e26881952b3e4bb2fe0d2f761058997eb1cb78cb749859cedc5"
book_scorer = IllustratorModel("/tmp/unused-illustration-output")
illustrator = RemoteIllustrator(
    PageClient(request_url, config_sha, audience=service_url),
    consistency=book_scorer.consistency,
)
# Supply illustrator to build_book from the background job consumer, not a browser request.
```

The bounded test's GPU tag is no longer configured. Recreate and verify a GPU canary with the
approved image and budget before setting `ILLUSTRATION_WORKER_URL`; the current normal URL targets
CPU and is not the final integration setting.

The scoring-only model does not render or load diffusion weights; its `consistency` method owns
the approved-reference policy and monitoring record. Configure `PRIMER_CONSISTENCY_SCORER` and
cache its pinned CLIP/DINO weights on this **book consumer**, not on the page-only worker. Until
KAN-105 lands, main's method raises; do not replace it with a made-up score to mark a book complete.

Cloud Run requires the canonical service URL as the ID-token audience even when the request uses
a traffic-tag URL ([service authentication](https://docs.cloud.google.com/run/docs/authenticating/service-to-service)).
`PageClient.audience` defaults to its request URL for ordinary service calls; set it explicitly for
a canary. Default token acquisition uses the consumer's attached service account, with no keys.
Grant that actual account `roles/run.invoker` on the worker once the serving owner supplies it.
An interactive user's successful token smoke does not verify the future gateway's IAM.

The gateway must persist the upload/job before dispatch, store each returned `image_ref`, and
return job status promptly. Only `gs://` references enter the page worker; the `sketch` and
`characters` arguments stay local to book composition. This pretrained baseline still does not
condition IP-Adapter identity. Read generated pages through a parent-authorized gateway route or
authorize before issuing a short-lived image URL. Never place `gs://` in a browser image source.
Do not add a second consistency log record in serving: #111 writes it once in the callback.
No automatic generation retry is supplied: a timed-out call may already have stored a page.

## Retraining requirement

Illustration is pretrained. Monitoring can detect aggregate quality decay or changed input shape,
but does not establish ground-truth accuracy. Actual retraining needs a team-owned fine-tuning
pipeline (for example style LoRA), a frozen licensed dataset, an approved held-out evaluation and
candidate-vs-production comparison. `train.py` now performs bounded real UNet LoRA optimization;
`evaluate.py` compares paired public-page reconstructions with pinned CLIP, but deliberately emits
no gated book-consistency score. The measured ten-step training and two-page comparison are
recorded in `src/primer/illustration/CARD.md`, with shared MLflow run IDs. Keep the full requirement
open until approved quality evaluation, notification and redeployment have been implemented and
observed. Configuration tuning is not training. Agent sessions cannot launch cloud training under
the current ADR; a person launches the job. Do not demonstrate a fake run as completion.

### Bounded local LoRA reproduction

1. In a fresh Python 3.13 environment, install `pip install -e '.[dev,illustration,illustration-train]'`.
   Connect to the existing shared MLflow server as documented in `mlflow-server.md`, then set
   `MLFLOW_TRACKING_URI` to that connection. No second tracking server is needed.
2. Prepare an offline base package using the earlier packaging steps. Prepare a manifest whose
   `data_version` is the frozen version, `kind` is `public-storybook`, and `examples` each contain
   `book_id`, `source`, shared `split`, readable `image_ref`, full `image_sha256`, caption,
   permissive license and attribution. The trainer refuses missing splits and cross-split identical
   images; all books use `primer.data.splits`. These inputs are required external artifacts,
   not downloaded or synthesized by the trainer. Preserve their provenance when replicating.
3. Run training with explicit paths and a new output directory:
   ```bash
   python -m primer.illustration.train --manifest /data/pages.json --data-version v1.1 \
     --weights-dir /data/base-package --train-config /data/bounded-training.yaml \
     --out /data/lora-run --owner YOUR_OWNER --device cuda
   ```
   The configuration requires `max_steps` and `wall_clock_minutes` (at most 30). `--smoke` means
   one actual optimizer step. Exit 124 means process deadline exceeded: never select that run.
4. Evaluate with the same manifest/package and a new output directory:
   ```bash
   python -m primer.illustration.evaluate --model /data/base-package --adapter /data/lora-run \
     --manifest /data/pages.json --data-version v1.1 --split test \
     --out /data/lora-evaluation --owner YOUR_OWNER --device cuda
   ```
   It checks adapter bytes and base identity before loading, generates baseline/candidate pairs with
   identical seeds/prompts/outlines, saves PNGs locally, and logs the measured report to MLflow.
   Expect `gate_eligible: false`: reference-derived public-page reconstruction is not the approved
   book benchmark and must not be passed to `register.py` as a real release evaluation.

The CUDA build recipe is `docker build --platform linux/amd64 --target training -f src/primer/illustration/Dockerfile -t illustration-training .` from the repository root. Run the
same commands in that image with `--gpus all` and `/data` mounted; manifest `file://` references must
name container-visible paths. The local proof used MPS, not this CUDA target. The training target
built successfully and passed container import checks at `18d3c9c` (image manifest
`sha256:b03a6645d5401d52fac9d7a306e0a841b0fc683f17d478472aa1bcae3b044ff1`). The amd64 container
imported torch 2.14.1+cu130 / torchvision 0.29.1+cu130, diffusers 0.43.0 and PEFT 0.22.0; CUDA build
13.0, CUDA available false on this Mac. This does not verify NVIDIA execution or person-run Vertex
reproduction. Default CI builds the serving target. Do not claim cloud training from laptop proof.

The historical source checkpoint `5b6405c` was also built locally, image manifest
`sha256:6eac499c5b518aee6902aa3cac043f1b3eb3989b25c6eaee791fb827bea008fa`.
Its disposable amd64 container ran `tests/illustration/test_lora_backend.py`: one passed in
8.49 s, with pytest 9.2.0 installed only for that test. This exercises a real tiny UNet/ControlNet
optimizer and exact adapter export on the CUDA-compiled stack running on CPU emulation. CUDA was
unavailable, so it still does not establish NVIDIA/Vertex execution. Later commits recording this
evidence were followed by main merges and review fixes. That digest does not represent the current tree; rebuild before deployment.

### Immutable candidate and drift workflow

Create a versioned candidate from an already verified base package and completed adapter:
```bash
python -m primer.illustration.candidate --base /data/base-package \
  --adapter /data/lora-run --out /data/candidates
```
It copies pinned snapshots, adapter metadata and safetensors, binds adapter SHA256 into a new
config identity, and checks the resulting manifest. A LoRA package's distinct manifest kind is
intentionally incompatible with old workers that would ignore the adapter. Baseline packages keep
their original kind and identity. Nothing is uploaded or registered by this command.

For a local synthetic smoke, select that package explicitly and log the evidence:
```bash
python -m primer.illustration.smoke --config /data/candidates/ID/config.yaml \
  --weights-dir /data/candidates/ID --drawing-ref file:///data/synthetic-house.png \
  --out /data/candidate-smoke --mlflow --owner YOUR_OWNER
```
Expect the new model config SHA and adapter SHA in the output, a decoded PNG, and an unselected
MLflow smoke run. Actual package `926e0a320ae1d139` passed MPS inference at `18d3c9c` (7.1 s load,
55.3 s generation), run `89390b32ef5c492a9a817eafe7fb3b4c`; this is not a deployed LoRA endpoint.

`monitor --notify` sends numeric aggregate breaches (email and configured Slack webhook) through the team's existing `primer.data.alerts`
settings. Delivery success is recorded explicitly; configuration and real delivery remain to verify.
Do not include raw drawings, captions, storage references or per-user rows in the alert input.
An approved monitor policy is a prerequisite; a demonstration trigger is not evidence of live drift.
Consume a `BREACH` report through the local bounded workflow:
```bash
python -m primer.illustration.retrain --request /data/monitor-report.json \
  --manifest /data/pages.json --data-version v1.1 --base /data/base-package \
  --train-config /data/bounded-training.yaml --out /data/retraining-run \
  --owner YOUR_OWNER --device cuda
```
It runs actual training, paired diagnostics, and immutable packaging in sequence. Failed commands
stop later steps. Its 30-minute deadline kills the owned process group, including the optimizer
child. This process-tree guarantee requires POSIX: Windows users run it inside the Linux training
container. The output starts and ends on release HOLD; reconstruction diagnostics cannot authorize
registration or deployment. No scheduler, cloud training job, alias update or production deploy is
enabled. A cloud job and production promotion remain person-only actions under the existing ADR.

On 2026-12-08, a full local run at `ba683d8` consumed a **synthetic trigger**, not production drift.
It reproduced the ten-step adapter hash exactly, generated four comparison PNGs, packaged the
candidate and wrote `workflow_completed: true`, `status: HOLD`, `selected: false`, `deployed: false`.
Training run `7b46b82a4ca94c899239bb542e1eea25`; evaluation run
`0a954007ac7f4c55901682b6af0a89e9`. Corrected shared-control reference similarity was 0.8209
baseline / 0.8213 candidate: no meaningful quality improvement is established. Approved generated-
book evaluation and actual person-run cloud reproduction/release remain dependencies.

## Fresh-environment video, 5–10 minutes

Record a clean machine or disposable environment. Show clone and dependency setup, registry
version/hash selection, the automated build, the deployed private endpoint, one synthetic page and
its stored PNG, monitoring, and the tested rollback. Show the actual elapsed build separately if the
video is edited. Demonstrate a real training/release event only when that pipeline exists. Redact
identity tokens. A script and local tests do not replace the recorded deployment demonstration.

## Undo and limits

A failed canary keeps existing traffic. A failed release check blocks promotion. Never delete models,
versions, output buckets or service revisions to recover a test. Stop further compute when the test
budget is exhausted and ask the owner to remove unused billable resources or apply retention.
Cloud Build's timeout bounds compute; retained images/logs/storage have separate ongoing charges.

Training precision: the bounded local evidence used fp32 on Apple MPS. NVIDIA peak VRAM was not measured; an 8 GB CUDA claim is not established. Measure peak allocation in the person-run CUDA reproduction before selecting training hardware.
