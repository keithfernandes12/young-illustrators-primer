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
delivery has not been tested. IAM contains no public invoker grant. The gateway's runtime account
`yip-api@young-illustrators-primer.iam.gserviceaccount.com` now holds `roles/run.invoker` (see
**Live state, 2026-12-07**). Quality validation, real retraining, a production
release, and the recorded fresh-environment demonstration remain open. Synthetic staging promotion
and rollback were subsequently verified as recorded below.

## Live state, 2026-12-07

Read back by an agent from read-only service and IAM descriptions, request logs and Cloud
Monitoring. Nothing was sent to the worker, and nothing was changed.

| Item | State |
|---|---|
| Ordinary traffic | 100% to `yip-illustrate-00001-6sw`, the CPU demo (4 vCPU, 16 GiB, `--allow-cpu`, 900 s timeout). Not a GPU endpoint. |
| GPU revision | `yip-illustrate-00009-kol`, ready, 0% traffic, **no tag**: image `sha256:b7949ef…`, one `nvidia-rtx-pro-6000`, 20 vCPU, 80 GiB, no CPU throttling, concurrency 1, service and revision max 1, min 0, 300 s timeout, config `24a20f3f…`. |
| Authentication | `roles/run.invoker` has one member, `serviceAccount:yip-api@…`, and no `allUsers`. Ingress is `all`, so authentication is the only boundary; the logs show unauthenticated `GET /` requests getting 403. |
| Gateway | On 2026-12-07 `yip-api` ran as `yip-api@…` but served the placeholder image `us-docker.pkg.dev/cloudrun/container/hello`, with no environment. **Changed 2026-12-08:** a real gateway image (`main` at `c456d43`) now serves 100% as revision `yip-api-00003-j4r`, with the Cloud SQL variables and `PRIMER_IDENTITY_API_KEY` (KAN-136, `docs/runbooks/serving-deployment.md` on `main`). Still true: `src/primer/serving/app.py` on `main` passes `FakeIllustrator`, while #150 adds `RemoteIllustrator` only for the operator check, not the product book route. |
| Gateway token | The operator account cannot impersonate `yip-api@` (its policy grants only `serviceAccountUser`), so a workstation cannot mint a token for the gateway identity. |
| Last worker request | 2026-12-06 23:02 UTC, the `00009-kol` smoke. None has come from the gateway. |

So the invoker grant is in place, but there is no gateway-to-worker call to test, and no GPU route
for one to reach. Before an end-to-end check: merge and redeploy the gateway with #150 (the live image predates the check), give the
GPU revision a tag, and set the `ILLUSTRATION_*` settings (below). Then make one synthetic page
request through `POST /v1/illustrations:check`. The check needs no book consumer (KAN-136).

**Spend against the $5 total, from billed instance seconds:** the $3.464 recorded above, plus
`00009-kol` 360 s at the RTX rate (about $0.32), 360 more seconds on `00001-6sw` (about $0.04) and
build `a3347d40` (9 min 45 s on `E2_HIGHCPU_8`, about $0.15). That is **about $3.97, leaving about
$1.03**. Revisions `00005` to `00008` billed nothing. Storage, logs and discounts are excluded, and the
operator cannot read the billing account, so this is not an invoice. One GPU smoke billed 360 s
(about $0.32) including the cold start, so the estimate covers about three attempts, with no
margin for error in the estimate.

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
poll or stream page readiness. Set the frontend's timeout from the RTX PRO 6000 staging numbers
above (7.43 s for the first page after readiness; six-page sample 15.0 s, p50 1.062 s, slowest 8.228 s, n=6), not from
the 39–44 s per page measured on an Apple M4 laptop, and not from an L4, whose quota was denied. A six-page
sample is not a full-book p95 with story, safety and narration, so the job/status flow is still
needed. Serve generated PNGs
through a parent-authorized gateway route, or issue short-lived URLs after authorization; `gs://`
references cannot be used directly by a browser. This PR supplies the page client, not the gateway
job/database implementation owned by KAN-136. KAN-105's consistency callback is merged (#110, #111);
see the handoff below for what a judged book still lacks.

## Gateway integration handoff

KAN-105 (#110) and its monitoring follow-up (#111) are merged. `src/primer/serving/illustration.py`
builds the adapter from deployment settings, never from a request:

| Setting | Value |
|---|---|
| `ILLUSTRATION_WORKER_URL` | the origin requests go to: a verified GPU route, a tag URL for a canary |
| `ILLUSTRATION_WORKER_AUDIENCE` | the canonical service URL, required when the request URL is a tag |
| `ILLUSTRATION_CONFIG_SHA256` | the selected config, e.g. `24a20f3ffe0e7e26881952b3e4bb2fe0d2f761058997eb1cb78cb749859cedc5` |
| `ILLUSTRATION_TIMEOUT_S` | per page, default 240, under `yip-api`'s 300 s request timeout |
| `ILLUSTRATION_CHECK_DRAWING_REF` | the synthetic `gs://` sketch for the one-page check |
| `ILLUSTRATION_CHECK_CALLERS` | who may call the check: emails or numeric account ids, comma-separated |
| `ILLUSTRATION_CHECK_AUDIENCE` | the `aud` the caller's token carries: `yip-api`'s URL for a service account, gcloud's OAuth client id for a person (read it from your own token) |
| `ILLUSTRATION_CHECK_MAX_CALLS` | worker calls per `yip-api` instance, default 1, at most 3 |

`remote_illustrator_from` returns `RemoteIllustrator(PageClient(...), consistency=...)` with KAN-105's
scoring-only `IllustratorModel(...).consistency`. A malformed setting fails `yip-api`'s startup probe.

**The one-page check.** With the worker settings and all three `ILLUSTRATION_CHECK_*` safeguards set, `POST /v1/illustrations:check` on `yip-api` runs one page
through `build_book`: the real illustrator, the other stages Fakes, the deployer's synthetic sketch.
It answers with the stored page's `gs://` reference and the config hash; refusals are fixed answers
(401/403 → 502 `illustrator_denied`, 429/503 → 503, timeout → 504, an untrusted page → 502), never
retried. It is the bounded end-to-end check of `yip-api@`'s identity reaching the worker. Every call
can start paid GPU time, so no smoke test or deploy script calls it. `tests/serving/test_illustration_check.py`
covers it hermetically (token minting and HTTPS replaced); that is not deployed verification.
A token that cannot be minted (no attached identity) answers 500 `server_error`, logged as its type.
The check's book is synthetic, so it is scored by `not_scored` (0.0, no record), never KAN-105's
callback: it adds no "book consistency" line and no row to the drift monitor.

**Latency is first page after readiness, not scale from zero.** 7.43 s was measured after `/readyz`
passed; instance start plus weight hashing is unmeasured, and the worker's startup probe allows
240 s for it, as long as the check's default 240 s timeout. So before calling the check, warm the
worker with an authenticated `GET /readyz` on the tagged URL. Call the check once and do not retry a
504: the worker (concurrency 1) still generates, stores and bills a page the gateway gave up on.

**Who can invoke `yip-api`, read 2026-12-07.** The service has no invoker binding of its own;
project roles grant invoke to one Owner and five Editors: four people and the project's **default
compute service account**, so any workload running as that account too. Cloud Run IAM alone is
therefore not "the operator". (`yip-api-deployer@` holds `roles/run.developer`, which has no invoke.)

**What protects the check, and how far each layer reaches:**

| Layer | Stops | Scope |
|---|---|---|
| Off by default | any call: the route answers 503 | every `services replace` from `infra/serving/service.yaml` ships the settings empty |
| Named callers | everyone IAM admits who is not in `ILLUSTRATION_CHECK_CALLERS` (403, before anything is spent) | verified in the app from the `Authorization: Bearer` token (signature, issuer, expiry, audience; the drawing worker's `google_token_verifier`). Holds even if `yip-api` is made public. A token sent in `X-Serverless-Authorization` is refused: Cloud Run strips its signature |
| One at a time | a second call while a page is in flight (429 `check_busy`) | **one `yip-api` instance**, in memory |
| Call budget | calls after `ILLUSTRATION_CHECK_MAX_CALLS` (429 `check_spent`); a timed-out call counts | **one `yip-api` instance**, in memory; a new instance (after scale-down or a redeploy) starts a fresh budget |
| Worker limits | more than one page generating at once | `yip-illustrate` concurrency 1, max 1 instance. Not a count: extra requests queue and each one generates |

The in-memory layers are **not a global limit**. The global bound comes from how the check is run:
a dedicated `yip-api` revision with `--max-instances 1`, reached only through its tag, with the
settings removed again straight afterwards. Then at most `ILLUSTRATION_CHECK_MAX_CALLS` pages can be
generated per instance that revision starts, and a person deciding to redeploy is the only way to
get more.

**Enabling it for one check** (a person; Keith or the deployer, after the budget decision):

1. Confirm the worker's bucket bindings (below) and tag the GPU revision with no traffic:
   `gcloud run services update-traffic yip-illustrate --project young-illustrators-primer --region us-central1 --set-tags check=yip-illustrate-00009-kol`.
2. Deploy a `yip-api` revision that serves no traffic, with one instance at most and the settings:
   `gcloud run deploy yip-api --project young-illustrators-primer --region us-central1 --image IMAGE_BY_DIGEST --no-traffic --tag check --max-instances 1 --update-env-vars ILLUSTRATION_WORKER_URL=https://check---yip-illustrate-gcrq5dtgma-uc.a.run.app,ILLUSTRATION_WORKER_AUDIENCE=https://yip-illustrate-gcrq5dtgma-uc.a.run.app,ILLUSTRATION_CONFIG_SHA256=24a20f3ffe0e7e26881952b3e4bb2fe0d2f761058997eb1cb78cb749859cedc5,ILLUSTRATION_CHECK_DRAWING_REF=gs://yip-models/illustration-staging/input/baseline-house.png,ILLUSTRATION_CHECK_CALLERS=OPERATOR_EMAIL,ILLUSTRATION_CHECK_AUDIENCE=OPERATOR_TOKEN_AUD,ILLUSTRATION_CHECK_MAX_CALLS=1`.
   `OPERATOR_TOKEN_AUD` is the `aud` claim of the token the operator will send (decode
   `gcloud auth print-identity-token` locally); `--max-instances` is a revision setting that later
   revisions inherit, so restore the template's value (4) in step 5.
3. Warm the worker: `curl -fsS -H "Authorization: Bearer $(gcloud auth print-identity-token)" https://check---yip-illustrate-gcrq5dtgma-uc.a.run.app/readyz`.
4. Call the check **once**: `curl -sS -X POST -H "Authorization: Bearer $(gcloud auth print-identity-token)" https://check---yip-api-gcrq5dtgma-uc.a.run.app/v1/illustrations:check`.
   Expect 200 with one `illustrations[0].image_ref` under `illustration-staging/pages/`; open that PNG.
   Do not retry a 504 or a 5xx; record the answer instead.
5. Switch it off: remove both `check` tags, and redeploy `yip-api` from `infra/serving/service.yaml`
   (settings empty) or with `--remove-env-vars` for all eight `ILLUSTRATION_*` names, restoring its
   max instances. Record the result and the spend under **Live state**.

Use the existing synthetic sketch, `ILLUSTRATION_CHECK_DRAWING_REF=gs://yip-models/illustration-staging/input/baseline-house.png`
(5,304 bytes, created 2026-12-06; listed 2026-12-07, not downloaded). Never a child's drawing.

**Access the check needs, and nothing wider:**

| Who | Needs | State |
|---|---|---|
| `yip-api@` (gateway) | `roles/run.invoker` on `yip-illustrate` only. It reads no object for the check: the worker reads the sketch, and the gateway passes back the page reference without opening it. | granted; read back 2026-12-07 |
| `yip-illustrate@` (worker) | object read on `yip-models/models/illustration/` and `illustration-staging/input/`; object create on `illustration-staging/pages/`; bucket metadata/list for the FUSE model mount (`infra/illustration/bootstrap-runtime.sh`) | worked in the 2026-12-06 `00009-kol` smoke; current policy not read back (below) |
| the person verifying the check | object read on the one returned `illustration-staging/pages/` object, to open the PNG | a person's own access |

`yip-api@` needs no `yip-models` access until it scores judged books (pages and approved references)
or serves page media; both wait on KAN-136 and the approval step. Agent sessions cannot read bucket
IAM: the guard hook refuses `gcloud storage buckets get-iam-policy` ("changes the bucket; a person
runs it"), so a person confirms the worker's bindings before the check.

The product book route is not wired: `RemoteIllustrator` needs a durable `gs://` upload, and the
gateway has no upload bucket yet (mvp-cloud-deploy S9b, KAN-136).

The bounded test's GPU tag is no longer configured. Recreate and verify a GPU canary with the
approved image and budget before setting `ILLUSTRATION_WORKER_URL`; the current normal URL targets
CPU and is not the final integration setting.

The scoring-only model does not render or load diffusion weights; its `consistency` method owns
the approved-reference policy and monitoring record. **What is still missing for a judged book:**
nothing in the gateway produces a parent-approved `reference_image_ref` (`Character.approve` has no
caller), so every book is unjudged (0.0, no verdict) and loads no embedder. Once approval exists, the
book consumer also needs `PRIMER_CONSISTENCY_SCORER`, the scorer's pinned CLIP/DINO weights and the
`consistency` extra, and read access to the stored pages and references. The `yip-api` image installs
only `serving` (checked 2026-12-07 in a local `linux/amd64` build: no torch). `book_consistency`
refuses to start when `PRIMER_CONSISTENCY_SCORER` is set without torch and transformers. That guard
covers only the explicit case: with the variable unset, the CLIP B/32 baseline scorer needs torch
too, so an image without it still fails on its first approved book. Whoever adds the approval step
adds the extra. Do not replace the score with a made-up one to mark a
book complete.

Cloud Run requires the canonical service URL as the ID-token audience even when the request uses
a traffic-tag URL ([service authentication](https://docs.cloud.google.com/run/docs/authenticating/service-to-service)).
`PageClient.audience` defaults to its request URL for ordinary service calls; set it explicitly for
a canary. Default token acquisition uses the consumer's attached service account, with no keys.
That account is `yip-api@`, which holds `roles/run.invoker` on the worker (read back 2026-12-07).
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
candidate-vs-production comparison. `train.py` and `evaluate.py` remain stubs. Keep this requirement
open until real training, evaluation, notification and redeployment have been implemented and
observed. Configuration tuning is not training. Agent sessions cannot launch cloud training under
the current ADR; a person launches the job. Do not demonstrate a fake run as completion.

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
