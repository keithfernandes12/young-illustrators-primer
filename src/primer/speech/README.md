# Speech: read-aloud ASR (stage 8)

The speech area listens to a child read a page aloud and reports which words they misread or skipped, so the next story can adapt. It is the optional read-aloud mode in `docs/project_scoping.md` (section 5.4, P5), switched on or off by the parent. The same area also holds the text-to-speech narration interface (`SpeechSynthesizer`), which another member owns.

**Owner:** Kush Patel. **Jira:** [KAN-44](https://northeastern-team-12.atlassian.net/browse/KAN-44), with one subtask per step below. **Status:** the code for steps 0 to 5 is merged, and the evaluation has run on real audio. On 6 Dec 2026 eight candidates were measured on 500 Speechocean762 test clips and logged to MLflow (`CARD.md`). **No candidate meets the 0.25 WER target.** The best available, `whisper-small-en-guarded`, scores WER 0.260 and misread F1 0.576, and is registered as a labelled demo (`gate_passing=false`), not as a pass. Still open: the sensitivity run (KAN-115), a pinned dataset revision (KAN-112), the phoneme-level check (KAN-113) and children's speech data from MyST (KAN-101).

## What exists today

| Piece | File | State |
|---|---|---|
| `SpeechRecognizer` Protocol: `transcribe(samples, sample_rate, prompt=None)`; `Transcript`, `ReadingResult`, `FakeSpeechRecognizer` | `interface.py` | Done |
| `align(page_index, page_text, transcript)`: labels each page word correct, misread, skipped or inserted | `alignment.py` | Done |
| `WhisperRecognizer`, `Wav2Vec2Recognizer`, `RecognizerConfig`: weights load on first `transcribe`; runaway guards | `model.py` | Done; run on 500 real clips |
| Candidate grid and the bias-aware selection rule | `configs/speech_baseline.yaml` | Done; eight candidates measured |
| Speechocean762 loader (fallback for MyST), split by speaker, plus synthetic misread and skip labels | `data.py` | Done; dataset revision not pinned yet (KAN-112) |
| WER, misread precision, recall and F1, real-time factor, per-slice metrics, the contract file | `evaluate.py` | Done |
| Age-band and gender slices, the 100-clip floor, gaps, a bias report | `slices.py` | Done |
| Added noise and speed perturbation on the winner | `sensitivity.py` | Code done; **not run** (KAN-115) |
| Run every candidate, one MLflow run each, select the best, write the comparison | `train.py` | Done; the full grid ran on 6 Dec 2026 |
| Register the selected configuration, refuse anything unselected, off target or unpinned; register only if better than `production`, keep a `rollback` (KAN-145) | `register.py` | Done; run `7880ba8a` registered on the team MLflow server as `primer-speech` version 1, alias `candidate`, a labelled demo |
| CPU image | `Dockerfile` | Written, not built |
| Serving worker `yip-asr`: `/health`, `/ready`, `POST /v1/readings:score`; smoke client; serving image (KAN-194) | `worker.py`, `release.py`, `serve.Dockerfile` | Deployed (KAN-195): `yip-asr` on Cloud Run, revision `yip-asr-00003-rxc` serving since 7 Dec 2026; the smoke test passes on the live URL |
| Model card: every candidate's metrics, slices, mitigations and limitations | `CARD.md` | Done, proposed pending team approval |
| Tests | `tests/speech/` | Pass, in CI |

## Run the comparison (on your machine)

```bash
pip install -e ".[dev,speech]"
python -m primer.speech.train --smoke --out .local-data/speech/smoke          # no download, checks the path
python -m primer.speech.train --no-mlflow --max-clips 50 --only whisper-small-en --out .local-data/speech/try
python -m primer.speech.train --out .local-data/speech/run1                   # every candidate, 500 clips, MLflow
```

The first real run downloads Speechocean762 and each checkpoint into the Hugging Face cache. `--only NAME` (repeatable) runs a subset; the baseline must be run first or be in the same `--out`. Without `MLFLOW_TRACKING_URI`, MLflow writes to `./mlruns` (git-ignored); `mlflow ui` shows it. Exit code 1 means no candidate met `max_wer` and `max_rtf`.

Output, per candidate: `metrics.json`, `bias_report.md`, `recognizer.json`; overall: `comparison.md`, `comparison.png`, `selection.json`; on the winner: `sensitivity.md`. Copy the numbers into `CARD.md`.

Then register the winner, after pinning `revision` in the config to a commit sha and re-running it:

```bash
python -m primer.speech.register --run-id <run id from selection.json>
```

Selection rejects a candidate whose WER gap between age bands is over `selection.max_slice_gap`. While no model meets the WER target, `selection.json` names a `best_available` run instead; register it as a labelled demo with `--allow-below-target` (the version is tagged `gate_passing=false`). Either way, `register.py` compares the run with the version on the `production` alias and registers nothing unless it is better under the config's `promotion` rule: at least 0.02 lower WER, misread F1 down by no more than 0.01, the runaway rate up by no more than 0.004 and the age gap wider by no more than 0.02 (KAN-145). The comparison is made only on the same data, clips and scoring code (`data_version`, the run's `data.*` params and `asr_clips`, and `scoring_sha256`), using production re-measured in the same `train.py` batch when its own run differs, and the verdict is logged on the candidate's run: `refused`, `failed` (registration raised part-way) or, once the version and its alias exist, `registered`. Each version is tagged with `model_config_sha256`, the hash of its `recognizer.json`. Promoting to `production` (`--alias production --confirm`) keeps the replaced version on `rollback`; `register.py --rollback --confirm` swaps them back.

## Serving

`worker.py` puts the selected recogniser behind HTTP for Cloud Run, on the same pattern as the illustration worker: standard-library server, no FastAPI, private behind an identity token, one JSON log line per scored request.

**Deploying it** is `infra/speech/deploy_asr.sh`: registry pull, pinned-weights package (`artifact.py`), upload, Cloud Build, a zero-traffic canary on Cloud Run as `yip-asr`, and the smoke test, each step logged. A person promotes. Step by step, from a fresh machine: [docs/runbooks/speech-deployment.md](../../../docs/runbooks/speech-deployment.md).

**Monitoring** reads those log lines: `monitor.py` checks a window for input drift and decay against a baseline, and on a breach emails the owner a retraining request. It never retrains or deploys. `retrain.py` is the step a person runs on that request: it re-runs selection on the same clips as production and registers only a better model, then prints the deploy command. Thresholds: `configs/speech_monitor.yaml`. Runbook: [docs/runbooks/speech-monitoring.md](../../../docs/runbooks/speech-monitoring.md).

| Route | Answer |
|---|---|
| `GET /health` | 200 while alive; 503 once the weights failed to load, so Cloud Run replaces the instance |
| `GET /ready` | 503 while loading; 200 with `model_config_sha256` (SHA-256 of `recognizer.json`), `name` and `device` |
| `POST /v1/readings:score` | Body `{"page_index", "page_text", "audio_wav_base64"}`; answer `{"page_index", "misread_words", "words": [{"expected", "status"}], "model_config_sha256"}` |

**The audio travels in the request body**, a deliberate exception to the team's inputs-by-reference rule. A reference would mean storing the clip first, and a child's voice is never stored. The clip lives only in that request's memory. The heard words never leave the worker: the answer gives each page word a status, never what was heard. Caps: a 1.5 MB body, a 1 MB clip of at most 30 s, WAV or FLAC at 8–48 kHz (the header is checked before decoding), mixed to mono. At 48 kHz, 1 MB holds only about 11 s of mono 16-bit WAV, so the caller sends 16 kHz mono 16-bit WAV, which fits about 32 s (decided 2026-12-08, `docs/plans/speech-deployment.md`). Page text is at most 2,000 characters. Errors: 400 for a body that is not JSON or not base64, 413 for one too big, 422 for a missing or wrong field or an unusable clip, 503 while loading, and a generic 500 that logs only the exception type.

The log line carries counts for the drift monitor (KAN-196): `audio_s`, `page_words`, `heard_words`, `heard_to_page_ratio`, `misread_count`, `misread_rate`, `runaway`. It never carries the audio, the page or a word.

Run it locally on a real model, with a `recognizer.json` from a `train.py` run (the weights come from the Hugging Face cache, or from a local snapshot with `--model-dir`):

```bash
pip install -e ".[speech-serve]"
python -m primer.speech.worker --config .local-data/speech/run1/whisper-small-en/recognizer.json --port 8080
python -m primer.speech.release --url http://127.0.0.1:8080 --allow-http \
  --expect-sha "$(shasum -a 256 .local-data/speech/run1/whisper-small-en/recognizer.json | cut -d' ' -f1)"
```

On the fake, with no weights at all, build the worker in Python: `Worker(FakeSpeechRecognizer, sha, "fake")`, then `make_server(worker, "127.0.0.1", 8080)`. `tests/speech/test_speech_worker.py` and `test_speech_release.py` do this. Against a deployed URL, `release.py` gets its token from `gcloud auth print-identity-token` and requires HTTPS. It prints `SMOKE_RESULT: PASS|FAIL`.

`serve.Dockerfile` is the serving image: CPU torch, the `speech-serve` extra (no MLflow or plotting), the decoding stack pinned by `infra/speech/constraints.txt`, a non-root user, offline Hugging Face. It expects a package under `/models`, which Cloud Run will mount from Cloud Storage (KAN-195): `recognizer.json`, the checkpoint snapshot in `weights/`, and `manifest.json` (`manifest.py`), which lists the config's SHA-256 and every weights file's SHA-256 and size. The image runs the worker with `--manifest /models/manifest.json`: in the background load, before the model loads, every file is checked, and a package built for another config, with a changed file, or with a file under `weights/` that the manifest does not list leaves the worker failed (`/ready` and `/health` 503) instead of serving other weights under the reported hash. `--expect-config-sha256 <hex>` also fails the load when `recognizer.json` is not the one the release selected. The area's `Dockerfile` stays the training image.

## How the alignment decides

```python
from primer.speech.alignment import align
from primer.speech.interface import FakeSpeechRecognizer

transcript = FakeSpeechRecognizer("the dog sat").transcribe([])  # samples are ignored by the fake
result = align(0, "The cat sat.", transcript)
result.misread_words  # ("cat",)
```

- Case and punctuation are ignored; apostrophes inside words are kept.
- Two words with a difflib similarity of at least `NEAR_MISS = 0.8` count as the same word, so "dragon" heard as "dragin" is correct. This is deliberately lenient so accents and young speech are not marked wrong (scoping section 9). **0.8 is a guess** until it is measured on real children's speech.
- A word on the page the child did not say is `skipped` and counts as a misread word.
- A word the child added is `inserted` and is never held against them.

## The plan, one subtask per step

The steps come from `docs/engineering/model-development.md`. ASR is a pretrained stage, so it skips training (step 5 there) and does not fine-tune unless the baseline is beaten and time allows.

| Jira | Step | What |
|---|---|---|
| KAN-95 | S0 | Interface, types, fake, alignment. **Done** (merged) |
| KAN-96 | S1 | Whisper baseline as a named frozen configuration (`whisper-small-en`), word error rate on a hold-out. **Done**: baseline WER 0.416 |
| KAN-97 | S2 | `evaluate.py` writes the shared `metrics.json` shape. **Done** (merged) |
| KAN-98 | S3 | Bias slices (age band, gender; accent needs other data) and a report. **Done**: age gap 0.250 for the chosen model (`CARD.md` → Slices) |
| KAN-99 | S4 | Sensitivity analysis (added noise, speed perturbation). Code done; the run is KAN-115 |
| KAN-100 | S5 | MLflow tracking, registry, container, complete `CARD.md`. **Done**; the promotion rule and rollback are KAN-145 |
| KAN-101 | S6 | Get MyST access and a fallback evaluation set. Fallback: Speechocean762 in `data.py`. MyST request still to send |

## Known gaps and risks

- **Fallback data only.** MyST (children's speech) is access-by-request from Boulder Learning and has no ingestion pipeline. Until it arrives, Speechocean762 stands in: about half children, but every speaker is Mandarin-L1 and the text is short prompts. It is read from Hugging Face directly, not through `primer-data`, which is a gap against the repo's data rules.
- **Synthetic misreads.** Misread labels come from editing the page, not from real misreading; partial and mispronounced words are not covered.
- **No ASR metric in the shared contract.** `primer.evaluation.contract` has no word error rate key, so this stage's numbers go in `overall` of `metrics.json` as `asr_wer`, `asr_misread_precision`, `asr_misread_recall`, `asr_misread_f1`, `asr_rtf`, `asr_clips` and `asr_reference_words`, and in `CARD.md`. Precision or recall is `null` when undefined (nothing flagged, nothing labelled). Adding a gated key means changing `contract.py` and `.claude/skills/golden-gate/thresholds.json`, agreed with the team.
- **Whisper tends to auto-correct** what a child misreads, so a transcript alone can hide errors. Selection ranks by misread F1, not WER, for this reason, and the `-prompted` candidates measure how much the page prompt makes it worse. KAN-44's phoneme-level check is not built.
- **Real runs need a person.** Whisper weights, GPUs and the shared MLflow and registry services are not available to an agent session. Unit tests use the fake and never load weights.

## Rules for working here

- Branch `<type>/KAN-<n>-<slug>`; commit `type(scope): summary (KAN-<n>)`; open draft PRs; never merge your own PR. See the root `AGENTS.md`.
- **No child audio, names or recordings** in code, fixtures, logs or commits (COPPA). Audio is processed in memory and discarded; nothing here stores a waveform. Tests use synthetic samples.
- Importing `interface.py` must stay cheap: no weights, no network, no GCS. Weights load lazily in `model.py`.
- A model area never imports `primer.serving`; serving imports the area.
- Split any evaluation data by speaker, never by clip.
- Never write to the shared bucket from an agent session. Use `--data-uri .local-data`.

## Running the checks

```bash
pip install -e ".[dev]"
pytest tests/speech
ruff check .
mypy src
```

## For an AI assistant picking this up

Read, in order: the root `AGENTS.md`, `docs/engineering/model-development.md` (the seven steps and the metrics file shape), `docs/project_scoping.md` sections 5.4, 9 and 11, then this file. Then read `CARD.md`, which holds every measured number. The evaluation, selection and registration have run, and the model serves as `yip-asr`; what is left needs a person: the sensitivity run (KAN-115), pinning the dataset revision (KAN-112), the phoneme-level check (KAN-113) and the MyST request (KAN-101). Do not invent word error rate numbers, and say plainly what was not run. Ask before creating or moving Jira issues.
