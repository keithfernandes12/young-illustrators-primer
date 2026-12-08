---
title: Monitor yip-asr for drift and decay, and act on a retraining request
type: runbook
created: 2026-12-06
status: active
author: kushpatel02
jira: [KAN-196, KAN-145]
tags: [speech, asr, monitoring, drift, retraining]
related: [illustration-deployment, model-development, speech-deployment]
---

# Monitor yip-asr for drift and decay, and act on a retraining request

## When to use it

After `yip-asr` is deployed (`docs/runbooks/speech-deployment.md`): weekly, whenever the worker's alert fires, or when a retraining request arrives by email. The daily GitHub Actions job (KAN-197) runs steps 2 and 3; this runbook is how a person runs or checks them by hand.

**What is watched** (thresholds and their reasons: `src/primer/speech/configs/speech_monitor.yaml`, each checked on load):

| Signal | Kind | Breach when | Asks for retraining? |
|---|---|---|---|
| Clip length, page length | Input drift (KS test against the baseline) | Both differ at p < 0.01 | Yes |
| Runaway rate (the recogniser inventing words) | Decay | At least 3 runaways and 2 points above the baseline's own rate | Yes |
| Mean misread rate | Decay | Up more than 0.15 on the baseline | Yes |
| Mean words heard over page words | Decay (the model dropping words) | Down more than 0.2 on the baseline | Yes |
| 5xx share, p95 latency | Operations, on all requests (at least 20) | At least 3 errors and above 2%; above 15 s | No: an outage, which retraining cannot fix |
| WER on the clips the model was registered on, same scoring code and data version | Reproducibility | Up more than 0.01 on the registered WER | No: a broken image or changed weights |

Only the baseline's model is judged: records from another model (a canary, or a model promoted since the baseline) are left out and named in `decision.json`. The worker logs counts only, so nothing here reads a child's audio, words or page text.

**Nothing retrains or deploys by itself.** A model breach emails the owner a retraining request, at most once a week while it lasts. A person decides what to change and runs step 4.

## Before you start

- The deployment runbook's "Before you start": the repo installed, gcloud signed in, `MLFLOW_TRACKING_URI` set for step 4.
- `pip install -e ".[speech-monitor]"` for steps 1 to 3 (the KS test); `.[speech]` for the hold-out and step 4.
- For email, `PRIMER_ALERT_EMAILS`, `PRIMER_SMTP_USER` and `PRIMER_SMTP_PASSWORD` (`src/primer/data/alerts.py`). Without them the request is logged instead of emailed.

## Steps

1. **Save the baseline**, about a week after a promotion, and again after every promotion:
   ```bash
   gcloud logging read 'resource.labels.service_name="yip-asr" AND jsonPayload.route="/v1/readings:score"' --freshness=7d --format=json > .local-data/speech/monitor/baseline-logs.json
   .venv/bin/python -m primer.speech.monitor baseline --logs .local-data/speech/monitor/baseline-logs.json --model-config <first 12 characters of the serving model's config hash> --out .local-data/speech/monitor/baseline.json
   ```
   You should see `BASELINE: … scored=N model_config=…`. `/ready` on the serving revision reports the hash. Without `--model-config`, a window holding two models' records is refused.
2. **Check the latest window** (what the daily job does):
   ```bash
   gcloud logging read 'resource.labels.service_name="yip-asr" AND jsonPayload.route="/v1/readings:score"' --freshness=7d --format=json > .local-data/speech/monitor/window.json
   .venv/bin/python -m primer.speech.monitor check --logs .local-data/speech/monitor/window.json --baseline .local-data/speech/monitor/baseline.json --out .local-data/speech/monitor/decision.json
   ```
   It prints `MONITOR_RESULT: PASS|BREACH|INSUFFICIENT_DATA` and `RETRAIN: true|false`. `decision.json` splits `model_reasons` from `operational_reasons`, and gives each feature's p-value. Fewer than 30 scored requests of the baseline's model either side means the model is not judged.
3. **Send the retraining request** for a model breach (the daily job does this too):
   ```bash
   .venv/bin/python -m primer.speech.monitor request --decision .local-data/speech/monitor/decision.json --state .local-data/speech/monitor/request-state.json
   ```
   It prints `RETRAIN_REQUEST: sent|logged|suppressed|none`. `suppressed` means a request was emailed within the last 7 days; `logged` (mail off) does not start the cooldown.
4. **Act on a request (a person).** Re-running selection on the same candidates and data picks production again, so first change what it chooses from: add a candidate to `configs/speech_baseline.yaml`, or move to a new data revision (KAN-112) or children's speech (KAN-101). Then:
   ```bash
   .venv/bin/python -m primer.speech.retrain --out .local-data/speech/retrain/$(date +%Y%m%d)
   ```
   It re-scores the baseline, production's configuration (read from the registry) and the candidates on the same clips production was measured on, then runs `register.py`, which **registers nothing unless the result beats production** (KAN-145). A model below the WER target is registered only if you add `--allow-below-target`. It prints `RETRAIN_RESULT:`:
   - **registered**: a better model is on `candidate`. Deploy it as a canary yourself (`docs/runbooks/speech-deployment.md`, step 5), then promote in two steps.
   - **rejected**: production kept, with register.py's reason.
   - **failed**: something broke (MLflow down, train.py crashed). Nothing was registered.
5. **Hold-out reproducibility check** (after a deploy, or when something looks off; it scores 500 clips, about 10 minutes on a laptop):
   ```bash
   pip install -e ".[speech]" -c infra/speech/constraints.txt   # the serving image's decoding stack
   .venv/bin/python -m primer.speech.monitor holdout --recognizer <served recognizer.json> --registered-wer <its asr_wer> \
     --registered-scoring-sha256 <its scoring_sha256 tag> --registered-data-version <its data_version tag> --out .local-data/speech/monitor/holdout.json
   ```
   The three registered values are on the production version's run in MLflow. If the scoring code or the data version differ, it prints `INSUFFICIENT_DATA` (not comparable) rather than judging.

## If something goes wrong

- **A false breach** (a holiday, a new book series): read `decision.json`'s reasons. If the traffic changed for a good reason, save a new baseline (step 1). Nothing was retrained or deployed.
- **An operational breach**: follow the deployment runbook's "If something goes wrong". The 5xx alert in Cloud Monitoring fires on the same signal.
- **No emails:** check the three `PRIMER_*` settings. `send_alert` never fails the job, so it logs the request instead, and prints `RETRAIN_REQUEST: logged`.

## Limits

- The data source is fixed (Speechocean762) until MyST (KAN-101, KAN-112), so a re-selection cannot yet learn from new children's speech.
- Drift is judged against the baseline window, which is only as good as that window's traffic.
