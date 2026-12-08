---
title: Deploying the read-aloud ASR worker (yip-asr)
type: plan
created: 2026-12-07
updated: 2026-12-08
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
    1.5 MiB. The caller (the app or `yip-api`) sends 16 kHz mono 16-bit WAV, so 30 s fits in
    1 MiB (Decisions, 2026-12-08). A 48 kHz clip is still accepted, but only up to about 11 s.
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
- **Boundaries**: the worker imports `primer.speech` and `primer._serving` only, never another
  model area, and the gateway reaches it over HTTP alone. `primer._serving` imports no model area.
  The log field names above, the three routes and the body fields must not change without a new
  entry under Decisions, because the monitor (S3) and the gateway depend on them. Nothing under
  `src/primer/speech/` writes audio, page text or heard words to disk, a bucket or a log.
- **Test plan**: the worker runs against `FakeSpeechRecognizer` and a loopback server. The deploy
  scripts run against a fake `gcloud` on PATH. The monitor reads fixture log entries with counts
  only.

## Slices

### S1 · Serving worker

*size: medium*

`worker.py`, `release.py` (the smoke client), `manifest.py` and `serve.Dockerfile`.

- **Why separate**: the worker, its smoke client and its image are what S2 to S4 build on, and they
  can be reviewed and tested with no cloud at all.
- **Touches**: `src/primer/speech/{worker,release,manifest,model,register}.py`,
  `src/primer/speech/serve.Dockerfile`, `src/primer/_serving.py`, `infra/speech/constraints.txt`,
  `pyproject.toml` (the `speech-serve` extra), the area README and this plan.
- **Acceptance**: `/ready` is 503 while loading and on a manifest mismatch, and 200 after.
  Oversized, malformed or extra-field bodies get 4xx without decoding the clip.
- **Testing**: `tests/speech/test_speech_worker.py` (probes, caps, bad bodies, the manifest, the
  log line, a loopback server), `tests/speech/test_speech_release.py` (the smoke client) and
  `tests/test_serving_helpers.py`. Removing the header check in `decode_clip` fails the
  sample-rate tests; dropping the unlisted-file check in `manifest.verify` fails
  `test_a_file_added_under_weights_after_packaging_fails_the_load`.
- **Depends on**: nothing (KAN-145 is merged).
- **Jira**: KAN-194.

### S2 · Deploy script and runbook

*size: medium*

Package the registered model, build the image, deploy a no-traffic canary, smoke-test it, and
print the promotion command. Runbook: `docs/runbooks/speech-deployment.md` (added by S2). Promotion is two commands: Cloud Run's traffic, then MLflow's `production` alias (`register.py --promote`).

- **Why separate**: it is the first slice that touches the cloud, so it needs a person's review of
  IAM and traffic apart from the worker's code.
- **Touches**: `infra/speech/` (the deploy, bootstrap and service files, Cloud Build, the alert and
  metrics), `src/primer/speech/artifact.py`, `.gcloudignore`, `.claude/hooks/guard_cloud.py` and
  the runbook.
- **Acceptance**: a deploy from a dirty tree or with the MLflow tunnel closed stops in preflight
  with one line saying why. The canary receives no traffic.
- **Testing**: `tests/speech/test_speech_deploy.py` and `test_promotion.py`, with the deploy scripts
  run against a fake `gcloud` on PATH, and `tests/agent_hooks/test_guard_cloud.py`. A render that
  moves traffic to the canary fails `test_a_canary_render_keeps_all_traffic_on_the_serving_revision`.
- **Depends on**: S1.
- **Jira**: KAN-195.

### S3 · Monitoring and the retraining request

*size: medium*

`monitor.py` compares a window of the worker's log lines with a baseline. On a breach it emails a
retraining request to the owner. `retrain.py` is a person-run re-selection that stops after
register and prints the deploy command.

- **Why separate**: monitoring reads the worker's log contract and decides on retraining. That is a
  separate decision from deploying, and it was changed in review (Decisions, 2026-12-07).
- **Touches**: `src/primer/speech/{monitor,retrain}.py`, `src/primer/speech/configs/speech_monitor.yaml`
  and `docs/runbooks/speech-monitoring.md`.
- **Acceptance**: one runaway or one 5xx in 30 requests is not a breach; a window where every request
  failed is an outage, not INSUFFICIENT_DATA; records of another model are left out. Nothing in S3
  retrains by itself, deploys or moves traffic.
- **Testing**: `tests/speech/test_speech_monitor.py` on fixture log entries with counts only.
  Lowering the minimum request count fails `test_too_few_requests_judge_nothing`; treating an
  outage as decay fails `test_an_outage_is_a_breach_but_never_a_retraining_request`.
- **Depends on**: S1, S2.
- **Jira**: KAN-196.

### S4 · CI workflows

*size: medium*

Deploy on push to `main`, a daily monitor, and a promote workflow behind a protected environment.
The CI identity is bound to `refs/heads/main` only.

- **Why separate**: `AGENTS.md` and `docs/engineering/ci.md` require `.github/` changes in their
  own PR.
- **Touches**: `.github/workflows/speech-{deploy,monitor,promote}.yml`, `infra/speech/setup_ci.sh`
  and `docs/engineering/ci.md`.
- **Acceptance**: the promote gate fails closed when the environment is missing or has no
  reviewers. A workflow on any other branch cannot act as the deployer.
- **Testing**: `tests/test_speech_workflows.py` pins read-only permissions, commit-pinned actions,
  `main`-only entry jobs, and a deploy that never promotes. It also runs the gate step against a
  fake `gh`, so a gate that passes on a missing environment fails it.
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
- **2026-12-08**: the clip travels in the request body, is scored in memory and is discarded. That
  is an accepted exception to the inputs-by-reference rule, because a `gs://` reference would mean
  storing a child's voice, which the privacy rules forbid. Decided by Keith (owner).
- **2026-12-08**: the worker's limits stay at 1 MiB and 30 s, at 8 to 48 kHz. The caller (the app
  or `yip-api`) downmixes to 16 kHz mono 16-bit WAV before sending, which fits about 32 s in
  1 MiB at the rate Whisper uses anyway. Raising the cap to fit 48 kHz WAV (about 3 MiB) and
  requiring FLAC were both considered and rejected: the first costs memory per request and a worker
  change, and the second needs an encoder in the browser and still may not reach 30 s. Decided by
  Keith (owner). Nothing on `main` records audio yet, so this is the contract the recording code
  must follow.

## Verified facts

- **2026-12-06**: `gcloud builds submit` without a `.gcloudignore` reads `.gitignore`'s `data/*` as
  any `data` folder and drops `src/primer/data/`. Seen as a ModuleNotFoundError on the canary.
- **2026-12-06**: MLflow server 2.17 with client 3.x returns 404 from `register_model` on a plain
  artifact. `create_model_version` works.
- **2026-12-08**: `yip-asr-00003-rxc` serves 100% of `yip-asr`'s traffic, and it also carries the
  `canary` tag. Read back with `gcloud run services describe yip-asr` (read-only); the S2 status row
  rests on this.

## Open questions

- **The clip cap and the request body (needs owner: Keith).** 1 MiB is about 10.9 s of 48 kHz
  mono 16-bit WAV, and 5.5 s in stereo, not the 30 s the cap allows, and browsers record at 48 kHz
  by default. **Answered 2026-12-08 by Keith** (see Decisions): the audio stays in the body, and the
  caller sends 16 kHz mono 16-bit WAV.

## Out of scope

- The illustration and drawing workers switching to `primer/_serving.py`: their owners' call.
- Text-to-speech narration (`SpeechSynthesizer`): another owner.
