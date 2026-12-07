---
title: Deploying the read-aloud ASR worker (yip-asr)
type: plan
created: 2026-12-07
status: active
author: kushpatel02
jira: [KAN-44, KAN-194, KAN-195, KAN-196, KAN-197]
tags: [speech, asr, deployment, cloud-run, monitoring, ci]
related: [mvp-cloud-deploy]
---

# Deploying the read-aloud ASR worker (yip-asr)

## Where things stand

The speech area (stage 8, `src/primer/speech/`) chooses and registers a recogniser:
`whisper-small-en-guarded` is `primer-speech` v1, a labelled demo (`gate_passing=false`, WER 0.260
against the 0.25 target). This plan serves it on Cloud Run as `yip-asr`, deploys it with a script,
watches it, and wires CI. `mvp-cloud-deploy.md` says it carries no speech slice, so this plan is
where those slices live. Jira: KAN-44 (the epic), with KAN-194 to KAN-197 as the four slices.

## Sources read

- `AGENTS.md`, `docs/plans/AGENTS.md`, `docs/plans/mvp-cloud-deploy.md` (the "Not doing" line).
- `src/primer/speech/*` on the four branches, and `src/primer/illustration/{worker,artifact,monitor}.py`
  as the patterns.
- The review threads on PRs 113 to 116 (Keith, Rutvij, Adit), read 2026-12-06 and 2026-12-07.
- **Not read**: yip-api's recording code. Whether it sends 16 kHz mono is an open question below.

## Contract

- **Target behaviour**:
  - `yip-asr` on Cloud Run serves `GET /health`, `GET /ready` and `POST /v1/readings:score`. No
    route ends in "z", because Cloud Run's frontend answers `/healthz` with its own 404.
  - The score body is JSON with exactly `page_index` (0 to 31), `page_text` (at most 2000
    characters) and `audio_wav_base64`: a WAV or FLAC clip of at most 1 MiB and 30 s, sampled at
    8 to 48 kHz. Stereo is mixed to mono. The body is at most
    1.5 MiB.
  - `/ready` stays at 503 until the weights load and match `manifest.json`. That file must list
    every file under `weights/`, and an unlisted file fails the load.
  - Each request writes one JSON line to stdout. A scored request carries `route`, `status`,
    `latency_ms`, `model_config` (the first 12 characters of the config hash), `audio_s`,
    `page_words`, `heard_to_page_ratio`, `misread_rate` and `runaway`. The monitor (S3) reads these
    names, so renaming one is a contract change.
  - A person moves traffic. Agents and CI deploy a canary with no traffic, and promotion is a
    command a person runs.
- **Not doing**: GPU serving (the small model runs on CPU), streaming audio, and a children's
  speech model (KAN-101).
- **Privacy**: no log line, fixture or commit carries audio, page text, heard words or a request
  reference (COPPA). A 500 logs the exception type only.
- **Patterns to follow**: `illustration/worker.py` (a standard-library HTTP server, a background
  load, a manifest). The helpers the workers share live in `primer/_serving.py`.
- **Test plan**: the worker runs against `FakeSpeechRecognizer` and a loopback server. The deploy
  scripts run against a fake `gcloud` on PATH. The monitor reads fixture log entries with counts
  only.

## Slices

### S1 · Serving worker

*size: medium*

`worker.py`, `release.py` (the smoke client), `manifest.py` and `serve.Dockerfile`.

- **Acceptance**: `/ready` is 503 while loading and on a manifest mismatch, and 200 after.
  Oversized, malformed or extra-field bodies get 4xx without decoding the clip.
- **Depends on**: nothing (KAN-145 is merged).
- **Jira**: KAN-194.

### S2 · Deploy script and runbook

*size: medium*

Package the registered model, build the image, deploy a no-traffic canary, smoke-test it, and
print the promotion command. Runbook: `docs/runbooks/speech-deployment.md` (added by S2). Promotion is two commands: Cloud Run's traffic, then MLflow's `production` alias (`register.py --promote`).

- **Acceptance**: a deploy from a dirty tree or with the MLflow tunnel closed stops in preflight
  with one line saying why. The canary receives no traffic.
- **Depends on**: S1.
- **Jira**: KAN-195.

### S3 · Monitoring and the retraining request

*size: medium*

`monitor.py` compares a window of the worker's log lines with a baseline. On a breach it emails a
retraining request to the owner. `retrain.py` is a person-run re-selection that stops after
register and prints the deploy command.

- **Acceptance**: one runaway or one 5xx in 30 requests is not a breach; a window where every request
  failed is an outage, not INSUFFICIENT_DATA; records of another model are left out. Nothing in S3
  retrains by itself, deploys or moves traffic.
- **Depends on**: S1, S2.
- **Jira**: KAN-196.

### S4 · CI workflows

*size: medium*

Deploy on push to `main`, a daily monitor, and a promote workflow behind a protected environment.
The CI identity is bound to `refs/heads/main` only.

- **Acceptance**: the promote gate fails closed when the environment is missing or has no
  reviewers. A workflow on any other branch cannot act as the deployer.
- **Depends on**: S1 to S3, and `setup_ci.sh` having run.
- **Jira**: KAN-197.

## Status

| Slice | State | PR | Notes |
|---|---|---|---|
| S1 | in review | #113 | Fixes for Rutvij's F7 to F10 made 2026-12-07. |
| S2 | in review | #114 | Revision `yip-asr-00003-rxc` serves 100% (promoted by Kush). Fixes for F8 to F11 and Adit's package staging made 2026-12-07; the script is now `deploy_asr.sh`. |
| S3 | in review | #115 | Changed 2026-12-07: a model breach emails a request (with a 7-day cooldown), an outage never asks for retraining, and `retrain.py` stops after register. Fixes for F1 to F13 and Adit's 5xx check. |
| S4 | in review | #116 | Fixes for F1 to F15 made 2026-12-07: a fail-closed gate, a main-only deployer, no retrain job. The cloud half of `setup_ci.sh` must be re-run for the main-only binding. Merges after S1 to S3. |

## Decisions

- **2026-12-07**: a monitor breach emails a retraining request instead of retraining and deploying.
  `retrain.py` stays a manual re-selection that stops after register, and `allow_below_target`
  defaults to false. Decided by Kush, because an unattended retrain on a below-target model would
  turn "only when a person says so" into an automatic step (#115-F7).
- **2026-12-07**: the CI deployer is one identity bound to `main` only (`attribute.ref`), and the
  promote environment sets `prevent_self_review`. Decided by Kush (#116-F2, F7).
- **2026-12-07**: the hash, JSON log line, background load and JSON reply move to
  `primer/_serving.py` instead of a fourth copy (#113-F8). Illustration and drawing can switch later.

## Verified facts

- **2026-12-06**: `gcloud builds submit` without a `.gcloudignore` reads `.gitignore`'s `data/*` as
  any `data` folder and drops `src/primer/data/`. Seen as a ModuleNotFoundError on the canary.
- **2026-12-06**: MLflow server 2.17 with client 3.x returns 404 from `register_model` on a plain
  artifact. `create_model_version` works.

## Open questions

- **The clip cap and the request body (needs owner: Keith).** 1 MiB is about 10.9 s of 48 kHz
  mono 16-bit WAV, and 5.5 s in stereo, not the 30 s the cap allows. Browsers record at 48 kHz by
  default. Recommended: yip-api downsamples to 16 kHz mono (about 32 s in 1 MiB) or sends FLAC,
  and keeps the audio in the body rather than a bucket reference. The team decides; the worker
  limits stay as they are until then.

## Out of scope

- The illustration and drawing workers switching to `primer/_serving.py`: their owners' call.
- Text-to-speech narration (`SpeechSynthesizer`): another owner.
