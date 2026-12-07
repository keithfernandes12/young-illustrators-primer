---
title: Deploy and verify the read-aloud ASR worker (yip-asr)
type: runbook
created: 2026-12-06
status: active
author: kushpatel02
jira: [KAN-195, KAN-194, KAN-145]
tags: [speech, asr, deployment, cloud-run]
related: [illustration-deployment, mlflow-server, model-development]
---

# Deploy and verify the read-aloud ASR worker (yip-asr)

## When to use it

To put a registered read-aloud recogniser on Cloud Run, from a fresh machine, or to redeploy after a new model or a code change. The service is **`yip-asr`**: CPU-only Cloud Run in `young-illustrators-primer` / `us-central1`, private by IAM. It serves `POST /v1/readings:score` (page text and a WAV clip in, misread words out), with `/health` and `/ready`. Code: `src/primer/speech/worker.py`; infra: `infra/speech/`.

**What is automated:** `infra/speech/deploy_asr.sh` runs every step from "pull the model from the registry" to "smoke-test the canary", and logs each step. **What is a person's:** signing in, the one-time IAM, applying a service YAML (it can move traffic), and promoting.

## Before you start

- A clean clone, Python 3.11 or later, `git`, and the Google Cloud CLI:
  ```bash
  git clone https://github.com/keithfernandes12/young-illustrators-primer.git && cd young-illustrators-primer
  python3 -m venv .venv && .venv/bin/pip install -e ".[dev,speech]"
  ```
- Sign in as yourself (no JSON keys), and point gcloud at the shared project:
  ```bash
  gcloud auth login
  gcloud auth application-default login
  gcloud config set project young-illustrators-primer
  ```
- Your account needs `roles/run.developer`, `roles/cloudbuild.builds.editor`, `roles/artifactregistry.writer` and object create on `gs://yip-models/models/speech/`. Keith granted admin on the project on 5 Dec 2026.
- For `--alias` (the registry), open the MLflow tunnel and set `MLFLOW_TRACKING_URI` as `docs/runbooks/mlflow-server.md` describes. Without it, use `--recognizer FILE` (step 3).
- Cost: CPU only, `min-instances 0`, so an idle service costs nothing. One build is about 10 minutes of `E2_HIGHCPU_8`.

## Steps

### One-time setup (a person, once per project)

1. **Runtime identity.** Creates `yip-asr@…`, which may read only `gs://yip-models/models/speech/`:
   ```bash
   DEPLOYER_MEMBER=user:YOUR_EMAIL bash infra/speech/bootstrap-runtime.sh
   ```
   You should see `BOOTSTRAP: yip-asr@young-illustrators-primer.iam.gserviceaccount.com can read gs://yip-models/models/speech/ only`.
2. **Monitoring.** Two log-based metrics and the error alert (5xx above 2% for 5 minutes):
   ```bash
   gcloud logging metrics create asr_score_latency --config-from-file=infra/speech/latency-metric.yaml
   gcloud logging metrics create asr_runaways --config-from-file=infra/speech/runaway-metric.yaml
   gcloud alpha monitoring policies create --policy-from-file=infra/speech/error-alert.json
   ```
   Then add your email as a notification channel on the policy in the Cloud Console (Monitoring → Alerting).

### Register the model (a person, on the machine with the data)

3. **Measure and register.** Needs #112 merged: its `register.py` writes the `model_config_sha256` tag that step 5's registry pull checks, and adds `--allow-below-target`. The deployed model, `whisper-small-en-guarded`, is pinned to Hub commit `e8727524…` in `src/primer/speech/configs/speech_baseline.yaml`. Open the MLflow tunnel, run it with logging on, then register the run `selection.json` names:
   ```bash
   .venv/bin/python -m primer.speech.train --out .local-data/speech/release --only whisper-small-en --only whisper-small-en-guarded --no-sensitivity
   .venv/bin/python -m primer.speech.register --run-id <best_available run id from selection.json> --allow-below-target
   ```
   You should see `registered primer-speech version N as 'candidate' (gate_passing=false)`. No model meets WER 0.25 yet, so the registered version is a labelled demo; `register.py` refuses anything not better than the `production` version (KAN-145).

### Deploy

4. **First revision** (once; it takes all traffic, so it is a person's step). Run it from your own terminal: the script refuses inside an agent session.
   ```bash
   bash infra/speech/deploy_asr.sh --first
   .venv/bin/python -m primer.speech.register --promote <version it printed> --confirm
   ```
   The second line records the version that now serves as MLflow's `production`.
5. **Every later deploy** (a new model on `candidate`, or a code change with `--alias production`):
   ```bash
   bash infra/speech/deploy_asr.sh
   ```
   Each step prints a `DEPLOY_STATUS:` line, also appended to `.local-data/deploy/yip-asr.deploy.log` and written to Cloud Logging as log `yip-deploy`:
   `resolve` (registry pull, hash checked) → `package` (pinned weights plus SHA-256 manifest) → `upload` (to `gs://yip-models/models/speech/<id>/`, skipped if present) → `build` (Cloud Build, image by digest) → `render` → `apply` (new revision tagged `canary` at 0% traffic) → `smoke`. It ends with `SMOKE_RESULT: PASS` and the two promotion commands. Every deploy names its revision `yip-asr-<git sha>-<time>` and checks the `canary` tag is on that name.
6. **Promote** the exact revision that passed, then record its model as `production` (a person, both lines):
   ```bash
   YIP_SHARED_PROJECT=young-illustrators-primer bash .claude/skills/deploy-cloud-run/scripts/promote.sh yip-asr <canary revision printed by deploy_asr.sh>
   .venv/bin/python -m primer.speech.register --promote <model version printed by deploy_asr.sh> --confirm
   ```
   The first moves Cloud Run's traffic. The second moves MLflow's `production` alias to that version and keeps the old one on `rollback`, so the next `register.py` compares against what really serves, and `--alias production` redeploys it.

### Verify

7. **Smoke test** any revision yourself:
   ```bash
   URL=$(gcloud run services describe yip-asr --region us-central1 --format='value(status.url)')
   .venv/bin/python -m primer.speech.release --url "$URL" --expect-sha <model_config_sha256>
   ```
   `SMOKE_RESULT: PASS` means `/health` and `/ready` answered, `/ready` reported the expected model hash, and a synthetic clip was scored with no heard words in the response.
8. **Logs and metrics.** One JSON line per scored request, counts only (never audio, transcript or page text):
   ```bash
   gcloud logging read 'resource.labels.service_name="yip-asr" AND jsonPayload.route="/v1/readings:score"' --limit 5 --format json
   gcloud logging read 'logName:"yip-deploy"' --limit 10
   ```
   The `asr_score_latency` and `asr_runaways` metrics appear in Metrics Explorer once requests arrive.

## If something goes wrong

- **A step failed:** `deploy_asr.sh` logs `result=failed` for that step and stops. Nothing it did before moves traffic: the canary takes 0%, the package and image are immutable and reused next time.
- **Roll back** after a promote (a person): `bash .claude/skills/deploy-cloud-run/scripts/rollback.sh yip-asr`, which returns traffic to the revision `deploy_asr.sh` saved in `.local-data/deploy/yip-asr.prev`. To roll back the model, swap the registry's `production` and `rollback` aliases (`python -m primer.speech.register --rollback --confirm`; promoting to `production` always keeps the version it replaced on `rollback`), then redeploy it with `bash infra/speech/deploy_asr.sh --alias production` and promote that canary. Pointing `production` at an older version with `--alias production` does not work: `register.py` refuses any model that is not better than production.
- **Startup probe fails:** the weights did not mount. Check the runtime account's bucket access (step 1) and that `gs://yip-models/models/speech/<id>/manifest.json` exists.
- **Cannot be undone:** a pushed image tag and an uploaded package are kept on purpose (immutable). Deleting them is a person's choice and breaks rollback to them.

## Fresh-environment video (5–10 minutes)

Record on a machine with nothing installed: the clone and install above, sign-in, step 5 (`deploy_asr.sh`, with its `DEPLOY_STATUS` lines), step 6, and step 7 against the live URL showing `SMOKE_RESULT: PASS`. Then show step 8's log line and the metrics.

## Limits

- Accuracy: WER 0.260 on Speechocean762 (0.400 on children aged 6-8), short of the 0.25 target; served as a labelled demo (`gate_passing=false`). See `src/primer/speech/CARD.md`.
- Monitoring of drift and the retraining trigger are KAN-196; the GitHub Actions that run this on a push are KAN-197.
