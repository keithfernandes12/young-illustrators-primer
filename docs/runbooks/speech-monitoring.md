---
title: Monitor yip-asr for drift and decay, and retrain on a breach
type: runbook
created: 2026-12-06
status: active
author: kushpatel02
jira: [KAN-196, KAN-145]
tags: [speech, asr, monitoring, drift, retraining]
related: [illustration-deployment, model-development]
---

# Monitor yip-asr for drift and decay, and retrain on a breach

## When to use it

After `yip-asr` is deployed (`docs/runbooks/speech-deployment.md`): weekly, or whenever the worker's alert fires. The daily GitHub Actions job (KAN-197) runs these same commands; this runbook is how a person runs or checks them by hand.

**What is watched** (thresholds and their reasons: `src/primer/speech/configs/speech_monitor.yaml`):

| Signal | Kind | Breach when |
|---|---|---|
| Clip length, page length, words heard against page words | Input drift (KS test against the first week after deploy) | At least half the features differ at p < 0.01 |
| Runaway rate (the recogniser inventing words) | Decay | Above 2% of scored requests |
| Mean misread rate | Decay | Up more than 0.15 on the baseline week |
| 5xx share, p95 latency | Decay | Above 2%; above 15 s |
| WER on 100 labelled hold-out clips | Decay, the only labelled check | Up more than 0.03 on the registered WER |

The worker logs counts only, so nothing here reads a child's audio, words or page text.

## Before you start

- The deployment runbook's "Before you start": the repo installed, gcloud signed in, `MLFLOW_TRACKING_URI` set for retraining.
- For notifications, `PRIMER_ALERT_EMAILS`, `PRIMER_SMTP_USER` and `PRIMER_SMTP_PASSWORD` (`src/primer/data/alerts.py`). Without them every alert is logged instead of emailed.
- Retraining re-runs model selection and, if the result is better, deploys a canary: it needs everything a deploy needs. Promotion is still a person's step.

## Steps

1. **Save the baseline**, once, about a week after a deploy:
   ```bash
   gcloud logging read 'resource.labels.service_name="yip-asr" AND jsonPayload.route="/v1/readings:score"' --freshness=7d --format=json > .local-data/speech/monitor/baseline-logs.json
   .venv/bin/python -m primer.speech.monitor baseline --logs .local-data/speech/monitor/baseline-logs.json --out .local-data/speech/monitor/baseline.json
   ```
   You should see `BASELINE: … scored=N`. Save a new one after each promotion.
2. **Check the latest window** (what the daily job does):
   ```bash
   gcloud logging read 'resource.labels.service_name="yip-asr" AND jsonPayload.route="/v1/readings:score"' --freshness=7d --format=json > .local-data/speech/monitor/window.json
   .venv/bin/python -m primer.speech.monitor check --logs .local-data/speech/monitor/window.json --baseline .local-data/speech/monitor/baseline.json --out .local-data/speech/monitor/decision.json
   ```
   It prints `MONITOR_RESULT: PASS|BREACH|INSUFFICIENT_DATA` and `RETRAIN: true|false`. `decision.json` lists every reason and each feature's p-value. Fewer than 30 scored requests either side gives `INSUFFICIENT_DATA`: nothing is judged.
3. **Re-score on the hold-out** (weekly; it runs the model on about 100 clips, a few minutes on a laptop):
   ```bash
   .venv/bin/python -m primer.speech.monitor holdout --recognizer <served recognizer.json> --registered-wer <its asr_wer in MLflow> --out .local-data/speech/monitor/holdout.json
   ```
4. **Retrain on a breach.** `retrain.py` reads a decision and does nothing unless it says `RETRAIN: true`:
   ```bash
   .venv/bin/python -m primer.speech.retrain --decision .local-data/speech/monitor/decision.json --out .local-data/speech/retrain/$(date +%Y%m%d)
   ```
   It emails that retraining started. It then re-runs `train.py` on the configured data for the candidates in `retrain.candidates`, and runs `register.py`, which **registers nothing unless the result beats production** (KAN-145). If it is better, `deploy.sh` deploys it as a 0% canary and smoke-tests it. A last email reports the outcome:
   - **rejected**: production kept.
   - **deployed**: the email holds the `promote.sh` command for a person.
   - **failed**: something broke along the way.

   The outcome is in `verdict.json` and printed as `RETRAIN_RESULT:`.

## If something goes wrong

- **A false breach** (a holiday, a new book series): look at `decision.json`'s reasons. If the traffic changed for a good reason, save a new baseline (step 1). Nothing was deployed without a person promoting it.
- **Retraining deployed a canary you do not want:** do nothing. It serves 0% traffic until promoted. Remove the tag with `gcloud run services update-traffic yip-asr --remove-tags canary --region us-central1` (a person).
- **No emails:** check the three `PRIMER_*` settings. `send_alert` never fails the job, so it logs the alert instead.

## Limits

- The data source is fixed (Speechocean762) until MyST (KAN-101, KAN-112), so retraining re-selects on the same data; it cannot yet learn from new children's speech.
- Drift is judged against the first deployed week, which is only as good as that week's traffic.
