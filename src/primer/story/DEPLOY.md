# Deploying the story writer: `yip-story` on Cloud Run

How the story model (KAN-39) is served, deployed, watched and retrained. Owner: DiyaKaswa11. Model
details: `CARD.md`; plan: `docs/plans/story-generation-llm.md` (Decisions, 2026-12-05).

> **Best available, demo only, not gate-passing.** The served configuration is Qwen2.5-1.5B-Instruct
> at temperature 0.7, the best of the 2026-11-15 grid, where **no configuration passed `selection@1`**.
> It returns a story for about 1 request in 5 and uses 20% of the target words, against a release
> gate of 95%. It is deployed to show the deployment, monitoring and retraining loop working end to
> end, not as a model ready for children. `/health` says so on every call.

## What runs

| Piece | Where | What it does |
|---|---|---|
| `yip-story` service | Cloud Run, `us-central1`, project `young-illustrators-primer` | `serve.py`: `POST /story`, `GET /health` (and `/healthz`). Private: callers need `roles/run.invoker` |
| Image | Artifact Registry `yip/yip-story:<git sha>` | `serve.Dockerfile`: CPU torch, both pinned models baked in (~4 GB layer, cached across code changes) |
| Build | Cloud Build, as `yip-story-build` | `deploy/cloudbuild.yaml` |
| Deploy | `deploy/deploy.sh` → shared `deploy-cloud-run` scripts | build, 0% canary, smoke test; never promotes by itself |
| CI/CD | `.github/workflows/story-deploy.yml` | on a push to `main` touching `src/primer/story/**`: tests, canary, smoke test, promote or roll back |
| Monitoring | `deploy/monitoring/` | 4 log-based metrics, a dashboard and 3 email alert policies, applied by `apply.sh` |
| Drift and retraining | `.github/workflows/story-monitor.yml` | daily: `drift.py`; if triggered, `retrain.py`; redeploy only if production is beaten |
| Email | `notify.py` → `primer.data.alerts` | retrain triggered, new model deployed, retrain rejected, deploy failed |

Sizing: 8 vCPU, 16 GiB, concurrency 1 (one generation uses every vCPU), 600 s request timeout,
0-2 instances (scales to zero when idle), CPU boost at start-up, runtime account `yip-story` with no
roles.

### The API

```bash
POST /story   {"age": 4, "target_words": ["cat", "sun"], "reading_level": 0.5,
               "character_name": "Zip", "setting": "the garden", "prompt": ""}   # only age is required
```

- `200` `{"status": "ok", "story": {"title", "pages": [...]}, "attempts": [...], "latency_s", "label", ...}`
- `422` `{"status": "generation_failed", "attempts": [{"outcome": "invalid_json" | "missing_words" | "unsafe"}...]}`:
  no attempt passed the writer's three checks. The writer never returns a story that failed one.
  A `422` with a `detail` field instead is input validation: ages are 3-5 only (Learn to Read).
- `500` `{"status": "error"}`: a crash, logged with the exception class only.

## Model choice: 1.5B, and how it was checked against Cloud Run CPU

The rule, set before measuring: serve 1.5B unless it takes over about 60 s a story on Cloud Run CPU, in
which case serve 0.5B and record why.

Measured with `python -m primer.story.latency` on the first 5 validation requests at the serving
settings (temperature 0.7, 512 new tokens, up to 3 attempts), CPU only, torch limited to 4 threads on
the owner's M4 MacBook Air (2026-12-05):

| Model | per story, mean (max) | per attempt, mean | stories returned | load |
|---|---|---|---|---|
| Qwen2.5-0.5B | 16.5 s (21.2 s) | 5.5 s | 0 of 5 | 2.6 s |
| Qwen2.5-1.5B | 35.5 s (45.9 s) | 14.8 s | 2 of 5 | 4.9 s |

A Cloud Run vCPU is slower than an M4 core, so the service gets **8 vCPU** rather than 4. The decision
is confirmed on the deployed revision itself, right after the first deploy:

```bash
python -m primer.story.latency --url "$URL" --requests 5 --out .local-data/story/latency_cloudrun.json
```

The plan was: if the median `per_story_served` is over 60 s, switch to 0.5B with no rebuild (both
models are in the image). To switch at any time, put `STORY_MODEL=qwen2.5-0.5b-instruct` in the
environment and redeploy with `deploy.sh`, or change `model:` in `configs/story_serve.yaml` and merge,
which redeploys through CI.

**Cloud Run result** (2026-12-06, revision `yip-story-00001-hvw`, 8 vCPU, 5 validation requests,
`.local-data/story/latency_cloudrun.json`):

| Request | 1 | 2 | 3 | 4 | 5 |
|---|---|---|---|---|---|
| status | ok | generation_failed | generation_failed | generation_failed | ok |
| served, s | 57.0 | 78.0 | 69.9 | 109.8 | 63.5 |

Per story: mean 75.7 s, **median 69.9 s**, max 109.8 s (end to end: median 70.2 s, max 110.1 s).
Stories returned: 2 of 5.

**Decision (Diya, 2026-12-06): keep 1.5B, overriding the 60 s rule.** The 60 s threshold was set
*before* measuring, and 1.5B misses it: the median is 69.9 s. It is overridden for success rate.
0.5B returned a story for 0-10% of requests in the grid (0.05 at t0.3, 0.10 at t0.7, and 0 of 5 in
the local latency run), against 20% for 1.5B, so a 0.5B demo would almost always end in
`generation_failed`. A slower story that arrives sometimes is worth more to the demo than a faster
failure. The 600 s request timeout covers the measured maximum (~110 s) with room to spare. The cost
is latency: about 70 s typical and up to ~110 s when all three attempts run. The p95 latency alert was
raised from 120 s to **180 s** on the same day (Diya). 120 s sat just above the measured maximum and
would have fired on ordinary three-attempt requests; 180 s fires only on real slowdowns.

## Fresh machine

```bash
git clone https://github.com/keithfernandes12/young-illustrators-primer && cd young-illustrators-primer
python3.11 -m venv .venv && .venv/bin/pip install -e ".[dev,dvc,story,story-serve]"
git config core.hooksPath .githooks
.venv/bin/pytest tests/story -q                       # no weights, no network
# Google Cloud SDK, then:
gcloud auth login && gcloud auth application-default login
gcloud components install alpha beta                  # alert policies (alpha) and channels (beta)
export YIP_SHARED_PROJECT=young-illustrators-primer YIP_REGION=us-central1
```

Run the service locally on the real model (downloads ~4 GB once into `~/.cache/huggingface`):

```bash
STORY_TORCH_THREADS=4 .venv/bin/uvicorn primer.story.serve:app --port 8089
curl -s localhost:8089/health
curl -s -X POST localhost:8089/story -H 'Content-Type: application/json' \
  --data @src/primer/story/deploy/smoke_story_request.json
```

On 2026-12-05 that returned a 4-page story with both target words in 31.9 s (2 attempts).

The drift check needs its own environment, because evidently does not import on pandas 3:
`python3.11 -m venv .venv-drift && .venv-drift/bin/pip install -e ".[dev,story-drift]"`.
Its one real-Evidently test lives apart, in `tests/story_drift/`: `.venv-drift/bin/pytest tests/story_drift`.

## One-time cloud setup

A person runs every command below; agents do not change IAM or move traffic. Checked on 2026-12-05:
the APIs for Run, Cloud Build, Artifact Registry, IAM credentials, Logging and Monitoring are on; the
repository `yip` and the account `yip-ci` exist (with **no** roles). The `github` pool and provider,
the STS API, the accounts `yip-story` and `yip-story-build`, and every binding below did not exist yet.
Granting roles needs IAM admin on the project; if your account cannot, Keith (S1 owner) can.

```bash
export PROJECT=young-illustrators-primer PROJECT_NUMBER=163092123071 REGION=us-central1
export REPO=keithfernandes12/young-illustrators-primer
export CI=yip-ci@$PROJECT.iam.gserviceaccount.com
export RUNTIME=yip-story@$PROJECT.iam.gserviceaccount.com
export BUILDER=yip-story-build@$PROJECT.iam.gserviceaccount.com

# 1. The STS API, which Workload Identity Federation exchanges tokens through
gcloud services enable sts.googleapis.com --project=$PROJECT

# 2. The runtime account (no roles: the service reads nothing) and the build account
gcloud iam service-accounts create yip-story --display-name="yip-story runtime" --project=$PROJECT
gcloud iam service-accounts create yip-story-build --display-name="yip-story image builds" --project=$PROJECT
gcloud artifacts repositories add-iam-policy-binding yip --location=$REGION --project=$PROJECT \
  --member="serviceAccount:$BUILDER" --role=roles/artifactregistry.writer
gcloud projects add-iam-policy-binding $PROJECT --member="serviceAccount:$BUILDER" \
  --role=roles/logging.logWriter --condition=None
gcloud storage buckets add-iam-policy-binding gs://${PROJECT}_cloudbuild \
  --member="serviceAccount:$BUILDER" --role=roles/storage.objectViewer
```

Then build and deploy the first revision (next section), and come back for the CI part. Steps 1, 3
and 4 below are scripted, safe to re-run, and print each step: `bash src/primer/story/deploy/setup_ci.sh`.
The commands are listed here so you can see what it does:

```bash
# 3. Workload Identity Federation: the runbook's pool and provider
#    (docs/runbooks/drawing-candidate-ci-setup.md, step 5), plus one extra mapping, attribute.ref
gcloud iam workload-identity-pools create github --location=global --project=$PROJECT \
  --display-name="GitHub Actions"
gcloud iam workload-identity-pools providers create-oidc github-repo --location=global \
  --workload-identity-pool=github --issuer-uri=https://token.actions.githubusercontent.com \
  --attribute-mapping="google.subject=assertion.sub,attribute.repository=assertion.repository,attribute.ref=assertion.ref" \
  --attribute-condition="assertion.repository=='$REPO'" --project=$PROJECT
# yip-ci only from main. The pool admits this repository only, so ref == main means "this repo's
# main". The runbook binds by repository (any branch); a deploy account should not be reachable
# from an unmerged branch's workflow.
gcloud iam service-accounts add-iam-policy-binding $CI --role=roles/iam.workloadIdentityUser --project=$PROJECT \
  --member="principalSet://iam.googleapis.com/projects/$PROJECT_NUMBER/locations/global/workloadIdentityPools/github/attribute.ref/refs/heads/main"

# 4. What yip-ci may do: deploy and move traffic on Cloud Run, submit builds, read logs
for role in roles/run.developer roles/cloudbuild.builds.editor roles/serviceusage.serviceUsageConsumer roles/logging.viewer; do
  gcloud projects add-iam-policy-binding $PROJECT --member="serviceAccount:$CI" --role=$role --condition=None
done
gcloud iam service-accounts add-iam-policy-binding $RUNTIME --project=$PROJECT \
  --member="serviceAccount:$CI" --role=roles/iam.serviceAccountUser
gcloud iam service-accounts add-iam-policy-binding $BUILDER --project=$PROJECT \
  --member="serviceAccount:$CI" --role=roles/iam.serviceAccountUser
gcloud storage buckets add-iam-policy-binding gs://${PROJECT}_cloudbuild \
  --member="serviceAccount:$CI" --role=roles/storage.admin           # upload the build source
gcloud storage buckets add-iam-policy-binding gs://young-illustrators-primer-data \
  --member="serviceAccount:$CI" --role=roles/storage.objectViewer    # rebuild validation requests
gcloud storage buckets add-iam-policy-binding gs://yip-models \
  --member="serviceAccount:$CI" --role=roles/storage.objectAdmin \
  --condition="expression=resource.name.startsWith('projects/_/buckets/yip-models/objects/models/story/'),title=story-production-record"
gcloud run services add-iam-policy-binding yip-story --region=$REGION --project=$PROJECT \
  --member="serviceAccount:$CI" --role=roles/run.invoker            # smoke tests (after the first deploy)

# 5. GitHub: variables (not secrets: neither is a credential) and the mail secrets
gh variable set GCP_WIF_PROVIDER --body "projects/$PROJECT_NUMBER/locations/global/workloadIdentityPools/github/providers/github-repo"
gh variable set GCP_CI_SA --body "$CI"
gh secret set PRIMER_ALERT_EMAILS     # comma-separated team addresses
gh secret set PRIMER_SMTP_USER        # the sending Gmail account
gh secret set PRIMER_SMTP_PASSWORD    # its app password
```

Optional: in GitHub Settings → Environments → `yip-story`, add required reviewers to turn every CI
promotion into a manual approval (`docs/engineering/ci.md`, "Deploys that move traffic").

## First deploy (a person, once)

`deploy_canary.sh` only adds revisions to a service that already exists, so the first revision is
created by hand. It takes all traffic, which is why a person runs it.

```bash
bash src/primer/story/deploy/deploy.sh --build-only        # Cloud Build; prints IMAGE (first build ~20 min)
bash src/primer/story/deploy/deploy.sh --print-bootstrap "$IMAGE"   # prints the command below
gcloud run deploy yip-story --project young-illustrators-primer --region us-central1 --image "$IMAGE" \
  --set-env-vars STORY_TORCH_THREADS=8 \
  --service-account yip-story@young-illustrators-primer.iam.gserviceaccount.com --cpu 8 --memory 16Gi \
  --concurrency 1 --timeout 600 --min-instances 0 --max-instances 2 --cpu-boost \
  --execution-environment gen2 --port 8080 --no-allow-unauthenticated
```

## Verify

```bash
URL=$(gcloud run services describe yip-story --region us-central1 --project young-illustrators-primer --format='value(status.url)')
TOKEN=$(gcloud auth print-identity-token)
curl -s -H "Authorization: Bearer $TOKEN" "$URL/health"     # status ok, label "...demo only...", pinned revision
curl -s -H "Authorization: Bearer $TOKEN" -H 'Content-Type: application/json' \
  --data @src/primer/story/deploy/smoke_story_request.json "$URL/story"
```

A `200` with a story or a `422` with `"status": "generation_failed"` both show the model loaded,
generated and was checked. The first request after idle waits for a cold start (image pull and
model load). Then measure latency for the model decision (above).

## Routine deploys

- **Automatic.** Merge a PR that touches `src/primer/story/**` (Markdown excepted). `story-deploy.yml`
  runs the story tests, then `deploy.sh` (build, canary at 0%, smoke test on the canary URL), then
  the shared promotion script if the smoke test passed, or the shared rollback script if it failed.
  The job summary and the `yip-story-deploy-log` artifact hold every `DEPLOY_STATUS:` line.
- **By hand.** `bash src/primer/story/deploy/deploy.sh` stops after the smoke test and prints
  `STORY_SMOKE_RESULT: PASS|FAIL`; a person then runs
  `bash .claude/skills/deploy-cloud-run/scripts/promote.sh yip-story`. Rolling back is
  `bash .claude/skills/deploy-cloud-run/scripts/rollback.sh yip-story` (to the revision saved
  before the canary) or `... rollback.sh yip-story <revision>`.
- **What is served** is passed in full on every deploy: `STORY_MODEL` / `STORY_TEMPERATURE` /
  `STORY_MAX_NEW_TOKENS` from the environment, else the production record
  `gs://yip-models/models/story/production.json` (written only after a retrained choice is promoted),
  else `configs/story_serve.yaml`. Only models pinned in `configs/story_grid.yaml` are accepted.

## Monitoring

Every request writes one JSON line (`telemetry.py`): status, attempts, retries, outcome codes, valid
JSON on the first and on any attempt, safety flag and category, target words wanted and included,
inclusion, pages, FK grade, latency, the served model, and request features (age, word count, mean
word length, target level, whether a name or setting was given). **Never** the prompt, the words,
the name, the setting or any story text.

```bash
bash src/primer/story/deploy/setup_monitoring.sh <team address>   # installs alpha/beta if needed, then apply.sh
ALERT_EMAIL=<team address> bash src/primer/story/deploy/monitoring/apply.sh    # after editing a file
gcloud logging read 'resource.labels.service_name="yip-story" AND jsonPayload.event="story_request"' \
  --project young-illustrators-primer --freshness 1d --limit 20 --format json   # the raw lines
```

| Log-based metric | From | Dashboard tile |
|---|---|---|
| `story_requests` (count; labels status, model, first_attempt_valid_json, valid_json, safety_flagged) | every line | requests by status; first-attempt valid JSON; safety-flagged requests |
| `story_latency` (distribution, s) | `latency_s` | p50 and p95 per story |
| `story_target_word_inclusion` (distribution) | `target_word_inclusion` | mean inclusion |
| `story_retries` (distribution) | `retries` | mean retries |

The dashboard "yip-story (KAN-39)" adds instance count and CPU. Alerts, emailed to the
"yip-story alerts" channel: **server errors** (any `status=error` in 5 min), **p95 latency over 180 s**
for 15 min, and the **safety guardrail tripping** on more than 3 requests in an hour. A
`generation_failed` is not alerted: at this model's 20% success rate it is the normal case, and decay
in it is the drift job's to catch.

## Drift and retraining

`story-monitor.yml` runs daily at 07:23 UTC, and by hand (Actions → story-monitor → Run workflow,
optionally with `force_retrain`). Thresholds: `configs/story_monitor.yaml`.

1. **Drift and decay** (`drift.py`). Reads the last `window_days` (7) of request lines. With fewer than
   `min_requests` (30) it decides nothing. Otherwise it compares the live request features with the
   features of the validation requests production was measured on, rebuilt from the bucket at that
   data version (Evidently `DataDriftPreset`; a column drifts at p < 0.05; retrain when half the
   columns drift). It also compares live inclusion, success and first-attempt valid-JSON rates with
   production's (retrain when one falls more than 0.10 below), and retrains when the raw safety flag
   rate exceeds 0.2. Writes `decision.json` and Evidently's HTML report (artifact `story-drift`).
2. **Retrain** (`retrain.py`). On CPU, retraining means **re-running the zero-shot grid**: validation
   requests are rebuilt from the latest `data-v*` version, and both pinned models run at temperatures
   0.3 and 0.7 on 10 requests (about an hour on a GitHub runner). Production's own configuration is
   always one of the grid points, so candidate and production are measured on the same requests in
   the same run. **QLoRA fine-tuning needs a CUDA GPU** (plan S7) and is not part of this loop.
3. **Validate and decide.** The candidate is the grid's `selection@1` pick, or the best available
   under the same rule without its success filter (marked not gate-passing). It replaces production
   only if it is a different configuration, its inclusion is at least 0.02 higher, its success rate is
   no lower, and it passes the safety filters. Otherwise production stays ("retrain rejected").
4. **Redeploy** (only on promote). `story-deploy.yml` with the new choice: canary, smoke test, promote
   or roll back. Only after a promotion is the choice written to the production record, so later
   push deploys keep serving it.

## Notifications

`notify.py` emails through `primer.data.alerts` (`PRIMER_ALERT_EMAILS`, `PRIMER_SMTP_USER`,
`PRIMER_SMTP_PASSWORD`, set as repository secrets): **retraining triggered** (with the reasons),
**new model deployed** (revision, configuration, metrics, what it replaced), **retrain rejected**
(candidate against production, and why, including a failed canary), and **deploy failed** for push
deploys. Without the secrets the alert is printed in the job log instead, and the job still passes.

## Known limits

- The model is not gate-passing (see the top). Most requests return `422 generation_failed`.
- 1.5B takes about 70 s a story on Cloud Run CPU (median, 8 vCPU), over the 60 s threshold set
  beforehand. It is kept for its success rate (see "Model choice", decision of 2026-12-06).
- `smoke_test.sh` gets an identity token with no audience. That is enough for a person's account; a
  service account through Workload Identity Federation may need one. If the first CI run's `/healthz`
  check fails with 401 or 403 while `deploy.sh`'s own `/health` check would pass, fix the shared script.
  This PR does not change it.
- The decay check compares live traffic with rates measured on validation requests; real parents'
  requests differ (the `prompt` is always empty in validation), so the drift report is the better
  first signal.
- The retrain grid is small (10 requests) so it fits a free runner; its numbers are noisier than the
  20-request grid behind `CARD.md`.
