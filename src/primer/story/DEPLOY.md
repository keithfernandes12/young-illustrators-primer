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
| Deploy | `deploy/deploy.sh` → shared `deploy-cloud-run` scripts | build, 0% canary, smoke test; never promotes |
| CI/CD | `.github/workflows/story-deploy.yml`, in the CI-only PR that merges after this one | on a push to `main` touching what the image holds: tests, build, 0% canary, smoke test; **promotion waits for a person** to approve it on the `yip-story` environment. The approved promotion is its only traffic move |
| Monitoring | `deploy/monitoring/` | 4 log-based metrics, a dashboard and 3 email alert policies, applied by `apply.sh` |
| Drift and retraining | `.github/workflows/story-monitor.yml`, in the same CI-only PR | daily: `drift.py`; if triggered, `retrain.py`; a candidate that beats production is **proposed**, never promoted by itself: emailed, canaried at 0%, and promoted only on the same approval |
| Email | `notify.py` → `primer.data.alerts` | retrain triggered, retrain proposal (approval needed), new model deployed, retrain rejected, deploy failed |

**Until the CI-only PR merges, every deploy is by hand** ("Routine deploys", "By hand"). Merging this PR
runs no workflow.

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
- `422` `{"status": "refused_input", "category", "label", "model"}`: an avoid-list word in the prompt,
  name, setting or target words. Refused before the model runs; the log line names the category, never
  the word. The avoid-list is the only check on this endpoint (`CARD.md`, "Safety guardrails"). Refused requests
  are left out of the drift job's rates, since the model never saw them.
- `500` `{"status": "error", "request_id", "label", "model"}`: a crash, logged with the exception class only.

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

**Cloud Run result** (2026-12-06, revision `yip-story-00001-hvw`, 8 vCPU, 5 validation requests; the
raw result is committed as `deploy/latency_cloudrun_2026-12-06.json`. It goes to the shared MLflow,
experiment `yip-story`, with `python -m primer.story.latency --log <that file> --owner <you>
--data-version v1.1`, run by a person while the IAP tunnel is open. **Not logged yet**; its
`MLFLOW_RUN` id goes here once it is):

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

The model-comparison grid can also run from the story training image, `src/primer/story/Dockerfile`
(its grid entrypoint and build arguments come with #124; build it as the Dockerfile's comment says).
Mount the git-ignored `.local-data`, which holds the requests the grid reads and is where its outputs
and the MLflow store (`mlflow.db`, `mlartifacts`) are written. `.dockerignore` keeps it out of the
image, so without the mount the run stops at a missing requests file and its runs are lost. Give the
container its own MLflow experiment: `mlflow.db` stores each experiment's artifact root as an absolute
path, so the native `yip-story` experiment's root (`/Users/...`, `C:/...`) does not exist inside the
container, and the grid stops at start on such a mismatch (PR #124 review F3):

```bash
docker run --rm -v "$PWD/.local-data:/work/.local-data" -v "$HOME/.cache/huggingface:/hf" \
  story:<sha> --owner <github-user> --experiment yip-story-image   # --experiment comes with #124
```

## One-time cloud setup

A person runs every command below; agents do not change IAM or move traffic. Granting roles needs IAM
admin on the project; if your account cannot, Keith (S1 owner) can.

**State on 2026-12-06.** Diya created the STS API, the `github` pool and `github-repo` provider (with
`attribute.ref`), and the accounts `yip-story` and `yip-story-build`, and deployed revision
`yip-story-00001-hvw` by hand from image `yip-story:cf49c14` (built by `deploy.sh --build-only` at
commit `cf49c14`). That first `setup_ci.sh` gave the shared `yip-ci` project-wide Cloud Run and Cloud
Build roles. PR #104's review (F5) replaced it with a dedicated account, `yip-story-deployer`, and the
grants to `yip-ci` are removed ("Moving off `yip-ci`", below).

```bash
export PROJECT=young-illustrators-primer PROJECT_NUMBER=163092123071 REGION=us-central1
export REPO=keithfernandes12/young-illustrators-primer
export DEPLOYER=yip-story-deployer@$PROJECT.iam.gserviceaccount.com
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
and 4 are scripted, safe to re-run, and print each step: `bash src/primer/story/deploy/setup_ci.sh`.
What it does:

- **3. Workload Identity Federation.** The drawing runbook's pool and provider
  (`docs/runbooks/drawing-candidate-ci-setup.md`, step 5), plus one extra mapping, `attribute.ref`.
  If the provider exists without it, the script stops and prints the `update-oidc` command that adds
  it, rather than reporting success while the main-only binding matches no token (review F15,
  KAN-190). It then creates `yip-story-deployer` and lets only this repository's `main` act as it.
  The pool admits this repository only, so `ref == main` means "this repo's main". The drawing
  runbook binds `yip-ci` by repository (any branch). A deploy account should not be reachable from
  an unmerged branch's workflow.
- **4. What `yip-story-deployer` may do.**
  - `roles/run.developer` and `roles/run.invoker` **on the `yip-story` service only**, so it can
    deploy, move traffic on and call no other Cloud Run service.
  - `roles/cloudbuild.builds.editor`, `roles/serviceusage.serviceUsageConsumer` and
    `roles/logging.viewer` on the project. Cloud Build has no per-resource roles, and the build runs
    as `yip-story-build`.
  - `roles/iam.serviceAccountUser` on `yip-story` and `yip-story-build`.
  - `roles/storage.objectUser` and `roles/storage.legacyBucketReader` on the Cloud Build bucket.
    These read and write the source, but cannot change the bucket's IAM.
  - `roles/storage.objectViewer` on the data bucket.
  - `roles/storage.objectUser` on `gs://yip-models/models/story/` only.
- **4b. `yip-story-monitor` (`setup_ci.sh` step 6/6), for the unattended monitor jobs** (drift,
  retrain, record; PR #121 review F7; the workflows sign in as it from #121 on). Bound to `main` the
  same way. `roles/logging.viewer` (which reads every service's logs in the project, as the
  deployer's does) and `roles/serviceusage.serviceUsageConsumer` on the project, `roles/run.viewer` on
  `yip-story` only (to check what serves), `roles/storage.objectViewer` on the data bucket and
  `roles/storage.objectUser` on `gs://yip-models/models/story/` only. It holds no role that deploys,
  builds, acts as another account or moves traffic, so a bad release of a package the 3-hour retrain
  installs cannot reach production. Only `story-deploy`'s deploy and promote jobs sign in as the deployer.

**5. GitHub.** The variables are not secrets: neither is a credential. `GCP_WIF_PROVIDER`, `GCP_CI_SA`
(the drawing workflow's) and the three mail secrets were set on 2026-12-06. The story workflows add
one variable, and the `yip-story` environment whose reviewers approve every promotion. Creating an
environment needs admin on the repository; if yours cannot, Keith can.

```bash
gh variable set GCP_STORY_DEPLOYER_SA --body "$DEPLOYER"
gh variable set GCP_STORY_MONITOR_SA --body "yip-story-monitor@$PROJECT.iam.gserviceaccount.com"
gh api -X PUT repos/$REPO/environments/yip-story --input - <<'JSON'
{"reviewers": [{"type": "User", "id": 166542390}, {"type": "User", "id": 133400799}],
 "prevent_self_review": true,
 "deployment_branch_policy": {"protected_branches": false, "custom_branch_policies": true}}
JSON
gh api -X POST repos/$REPO/environments/yip-story/deployment-branch-policies -f name=main -f type=branch
gh api repos/$REPO/environments/yip-story \
  --jq '[.protection_rules[] | select(.type == "required_reviewers") | {prevent_self_review, reviewers: [.reviewers[].reviewer.login]}]'
```

The ids are DiyaKaswa11 (166542390) and keithfernandes12 (133400799), from `gh api users/<login>`.
**Self-review is prevented** (Keith's suggestion on #121): the person whose push or merge started the
run cannot approve its promotion, so the other reviewer does. GitHub blocks whoever triggered the run,
not the change's author: the person who merged or pushed cannot approve, and the author can if
someone else merged. Either way two people take part, the one who merged or pushed and the one who
approves. The cost is that a deploy waits while the other reviewer is away. `promote` checks the
flag before it runs, so if someone turns it off, promotion stops until it is back on. A retrain
proposal runs as whoever last edited `story-monitor.yml`'s schedule, so that person cannot approve
it either. Only `main` may deploy to the environment.

### Moving off `yip-ci` (once, after `setup_ci.sh` has made `yip-story-deployer`)

The first `setup_ci.sh` gave `yip-ci` the grants below. This removes exactly those. The drawing
runbook's own grants to `yip-ci` stay: its repository-wide `workloadIdentityUser` binding, and its
*conditioned* reader role on the data bucket. The unconditioned one removed here is ours.

```bash
export CI=yip-ci@$PROJECT.iam.gserviceaccount.com
gcloud iam service-accounts remove-iam-policy-binding $CI --project=$PROJECT --role=roles/iam.workloadIdentityUser \
  --member="principalSet://iam.googleapis.com/projects/$PROJECT_NUMBER/locations/global/workloadIdentityPools/github/attribute.ref/refs/heads/main"
for role in roles/run.developer roles/cloudbuild.builds.editor roles/serviceusage.serviceUsageConsumer roles/logging.viewer; do
  gcloud projects remove-iam-policy-binding $PROJECT --member="serviceAccount:$CI" --role=$role --condition=None
done
for account in $RUNTIME $BUILDER; do
  gcloud iam service-accounts remove-iam-policy-binding $account --project=$PROJECT \
    --member="serviceAccount:$CI" --role=roles/iam.serviceAccountUser
done
gcloud storage buckets remove-iam-policy-binding gs://${PROJECT}_cloudbuild --member="serviceAccount:$CI" --role=roles/storage.admin
gcloud storage buckets remove-iam-policy-binding gs://young-illustrators-primer-data --member="serviceAccount:$CI" \
  --role=roles/storage.objectViewer --condition=None
gcloud storage buckets remove-iam-policy-binding gs://yip-models --member="serviceAccount:$CI" --role=roles/storage.objectAdmin \
  --condition="expression=resource.name.startsWith('projects/_/buckets/yip-models/objects/models/story/'),title=story-production-record"
gcloud run services remove-iam-policy-binding yip-story --region=$REGION --project=$PROJECT \
  --member="serviceAccount:$CI" --role=roles/run.invoker
gcloud projects get-iam-policy $PROJECT --flatten=bindings --filter="bindings.members:$CI" --format="value(bindings.role)"
```

The last line should print nothing: `yip-ci` again "holds no project-level Cloud Run role", as the
drawing runbook says.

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

- **Automatic, with a person's approval** (once the CI-only PR has merged). Merge a PR that touches
  what the image holds. `story-deploy.yml` runs the story tests, then `deploy.sh`: build, canary at
  0%, and a smoke test on the canary URL. If the smoke test passes, the **promote** job waits on the
  `yip-story` environment until a reviewer approves it in the run (Review deployments). Only then does
  it run the shared promotion script, for the exact revision that was tested. If the smoke test fails,
  nothing is promoted and nothing waits. The canary never held traffic, so there is nothing to roll
  back, and a "deploy failed" email goes out. The job summary and the `yip-story-deploy-log` artifact
  hold every `DEPLOY_STATUS:` line.
- **By hand.** `bash src/primer/story/deploy/deploy.sh` stops after the smoke test and prints
  `STORY_SMOKE_RESULT: PASS|FAIL`; a person then runs
  `bash .claude/skills/deploy-cloud-run/scripts/promote.sh yip-story`. Rolling back is
  `bash .claude/skills/deploy-cloud-run/scripts/rollback.sh yip-story` (to the revision saved
  before the canary) or `... rollback.sh yip-story <revision>`.
- **What is served** is passed in full on every deploy: `STORY_MODEL` / `STORY_TEMPERATURE` /
  `STORY_MAX_NEW_TOKENS` / `STORY_LABEL` from the environment, else the production record
  `gs://yip-models/models/story/production.json` (written only after a retrained choice is promoted),
  else `configs/story_serve.yaml`. Only models pinned in `configs/story_grid.yaml` are accepted. The
  label travels with the choice, so `/health` names what is served. `gate_passing` stays `false`:
  it means the release gate, which nothing on CPU passes.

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
"yip-story alerts" channel: **server errors** (any `status=error` line, or any 5xx in Cloud Run's own
request count, such as a 504 timeout or a crashed instance, in 5 min), **p95 latency over 180 s**
for 15 min, and the **safety guardrail tripping** on more than 3 requests in an hour. A
`generation_failed` is not alerted: at this model's 20% success rate it is the normal case, and decay
in it is the drift job's to catch.

## Drift and retraining

`story-monitor.yml` (in the CI-only PR) runs daily at 07:23 UTC, and by hand (Actions → story-monitor
→ Run workflow, optionally with `force_retrain`; a person starts it; agents must not, and the hooks refuse only the direct forms). Thresholds:
`configs/story_monitor.yaml`.

1. **Drift and decay** (`drift.py`). Reads the last `window_days` (7) of request lines. With fewer than
   `min_requests` (30) it decides nothing. Otherwise it compares the live request features with the
   features of the validation requests production was measured on, rebuilt from the bucket at that
   data version (Evidently `DataDriftPreset`; a column drifts at p < 0.05; retrain when half the
   columns drift). It also compares live inclusion, success and first-attempt valid-JSON rates with
   production's (retrain when one falls more than 0.10 below), and retrains when the raw safety flag
   rate exceeds 0.2. Writes `decision.json` and Evidently's HTML report (artifact `story-drift`).
2. **Retrain** (`retrain.py`). On CPU, retraining means **re-running the zero-shot grid**: validation
   requests are rebuilt from the latest `data-v*` version, and both pinned models run at temperatures
   0.3 and 0.7 on all 30 requests (75 target words; about 3 hours on a GitHub runner). Production's own configuration is
   always one of the grid points, so candidate and production are measured on the same requests in
   the same run. **QLoRA fine-tuning needs a CUDA GPU** (plan S7) and is not part of this loop.
3. **Validate and decide.** The candidate is the grid's `selection@1` pick (`selection_passing:
   true`), or the best available under the same rule without its success filter. It is **proposed**
   only if all of these hold:
   - it is a different configuration;
   - its inclusion is at least **0.15** higher (at least 12 of 75 words, 9 of 60), and that gain is not noise: in a
     paired bootstrap over the requests, its lower bound is above zero;
   - its success rate is no lower;
   - it passes the safety filters;
   - there were at least 20 requests and 60 target words to measure.

   The noise test is over **requests**, not words, because a request's 2-3 words share one story and
   succeed or fail together (review F16). Its level is 5% split over the configurations the candidate
   was picked from (1.7% each for the grid's 4 points), so a configuration no better than production is
   proposed at most about 5% of the time, however much a request's words move together. 0.15 is the
   smallest gain worth a person's review, not the noise bound. The reasoning and the simulation behind
   these numbers are in `story_monitor.yaml`. Otherwise production stays ("retrain rejected").
4. **Propose, then a person decides.** A proposal is emailed ("approval needed") with both
   configurations' numbers. `story-deploy.yml` deploys the candidate as a 0% canary and smoke-tests it.
   Then it **waits for a reviewer's approval** on the `yip-story` environment, the same gate as every
   deploy. Nothing in this loop has passed the release gate, so approve only for the demo. Only after
   the promotion is the choice written to the production record, so later push deploys keep serving
   it.
5. **The record is written only for what serves** (`record.py`). Promotion and the record write are
   separate jobs, so runs can finish out of order (PR #121 review, Adit). The write is refused unless
   the promoted revision serves 100% of traffic now. A later promotion or push deploy replaced it
   otherwise, and its record would make the next push deploy put the older choice back. The copy uses
   `--if-generation-match` with the generation read before that check, so a concurrent write makes
   it fail instead of overwriting. A failed copy is retried from the start, up to 3 times, so the
   newest serving revision wins even if an older run copied first. A refused write is emailed ("record NOT written") and the run
   shows red. The record is left as is: check it against what serves before changing it by hand.

   **If a promotion is NOT recorded** (email "deployed but NOT recorded": the write failed for another
   reason, such as a `gcloud` error), the new choice serves but the record still names the old one, so
   the next push deploy would put the old one back. Write it by hand with the same script, so it gets
   the same checks and the same `revision` and `recorded_at` fields. Copy the commands from the email,
   which has the run's id, revision, record and project filled in. Their shape:

   ```bash
   gh run download <run id> --name story-retrain --dir work/retrain
   python -m primer.story.record --candidate work/retrain/candidate_record.json \
     --revision <promoted revision> --uri <record URI> --project <project>
   ```

   The record URI is the production record named in "Routine deploys" above.
   `RECORD_OUTCOME=written` is done. `stale` means another revision serves now: leave the record as it is. `conflict` means
   someone else was writing it: run the command again. Never copy `candidate_record.json` over the
   record with `gcloud storage cp`, which skips both checks.

   The retrain's MLflow store (`mlflow.db`, the grid's runs) is uploaded with the run's artifacts,
   because a GitHub runner cannot reach the IAP-only shared server.

## Notifications

`notify.py` emails through `primer.data.alerts` (`PRIMER_ALERT_EMAILS`, `PRIMER_SMTP_USER`,
`PRIMER_SMTP_PASSWORD`, set as repository secrets): **retraining triggered** (re-selection on CPU; with the reasons),
**retrain proposal** (approval needed: both configurations' numbers, and the run to approve it in),
**new model deployed** (revision, configuration, metrics, what it replaced), **retrain rejected**
(candidate against production, and why, including a failed canary), **deploy failed** for push
deploys, **deployed but NOT recorded** (the record write failed; the email gives the command), and
**record NOT written** (the write was refused as stale or as a concurrent write; check before fixing). Without the secrets the alert is printed in the job log instead, and the job still passes.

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
- The retrain grid covers all 30 validation requests, but at about 3 hours it uses half a free
  runner's 6-hour job limit. A larger grid needs a bigger runner or a GPU.
