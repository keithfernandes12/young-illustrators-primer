---
title: Calibrate, register, deploy and monitor the stage 6 consistency scorer
type: runbook
created: 2026-12-06
status: active
author: rutvijsurti
jira: [KAN-48, KAN-104, KAN-105, KAN-144, KAN-198]
tags: [illustration, consistency, deployment, monitoring]
related: [character-consistency, illustration-deployment, mvp-cloud-deploy]
---

# Calibrate, register, deploy and monitor the stage 6 consistency scorer

The character-consistency scorer (stage 6) is pretrained CLIP/DINOv2. It is not a service of its own:
it runs inside the illustration area, in `IllustratorModel.consistency()`, once per finished book.
"Deploying" it therefore means:

1. choosing a registered `scorer.json` (embedder, pinned revision, threshold);
2. pointing the illustration deployment at it with `$PRIMER_CONSISTENCY_SCORER`;
3. watching the books it scores.

The illustration service itself is deployed by `illustration-deployment`. This runbook covers what
stage 6 adds on top. Steps marked **person** read the bucket, talk to MLflow or change a deployment,
so an agent prepares them and a person runs them (`AGENTS.md`).

## When to use it

- First calibration (KAN-104), or a recalibration the monitor requested (KAN-198).
- Changing which scorer serving uses, or rolling that back.
- The weekly monitoring check.

## Before you start

- Python 3.11+, this repository, and a virtual environment:

  ```bash
  python -m venv .venv && source .venv/bin/activate
  pip install -e ".[dev,consistency]"
  ```

- **person:** Google Cloud credentials that can read `gs://young-illustrators-primer-data`:

  ```bash
  brew install --cask google-cloud-sdk
  gcloud auth application-default login
  gcloud storage ls gs://young-illustrators-primer-data/metadata/versions/   # expect v1.1.json
  ```

- **person:** for registration, `MLFLOW_TRACKING_URI` set to the shared server (`mlflow-server`).
- Check: `pytest tests/models/test_consistency.py tests/models/test_consistency_monitor.py
  tests/illustration/test_consistency_wiring.py` passes. It needs no network.

## 1. Calibrate: pick the embedder and threshold (person)

```bash
python -m primer.illustration.consistency.experiment --out .local-data/consistency --pairs 200 --mlflow
```

- **Expect:** `selected <embedder> at threshold <t>; test ROC-AUC …`, one verdict line per candidate,
  and `wrote: …consistency_report.json, …scorer.json, …slice_roc_auc.png`.
- **What it decided:** a challenger only replaces CLIP B/32 if it beats it on val ROC-AUC
  **without** widening the worst source/language gap (KAN-144). The report's `candidates.<name>.verdict`
  says why each one lost.
- **Laptop:** start with `--pairs 200 --candidates clip-vit-b32`. CLIP L/14 is slow on CPU.
- **Then:**
  - Copy the test metrics, the `slice_gaps` and the sensitivity results into
    `src/primer/illustration/consistency/CARD.md`.
  - Pin `revision` in `configs/consistency.yaml` to the commit in the report's `revisions`.
  - Re-run once, so the registered run carries the pinned revision.

## 2. Register the scorer (person)

```bash
python -m primer.illustration.consistency.register --run-id <the selected run's id>
```

- **Expect:** `registered primer-consistency version N as 'candidate'`.
- **Refused with a reason when:**
  - the run was not the selected one;
  - the revision is still `main`;
  - there is no threshold;
  - test ROC-AUC is under 0.70.
- **Promote** (moves what books are judged by, so it is a person's call):
  `… --alias production --confirm`.
- **Propose the gate value:** propose `clip_consistency` in `.claude/skills/golden-gate/thresholds.json`
  from the calibrated threshold, in a PR for the team to approve.

## 3. Deploy: point serving at the registered scorer (person)

1. Download the registered file. The run id is the one the `production` version points at; the
   registry page shows it.

   ```bash
   mlflow artifacts download --run-id <run id> --artifact-path scorer.json --dst-path .local-data/scorer
   ```

2. Set `PRIMER_CONSISTENCY_SCORER=/path/to/scorer.json` on the service that **runs `build_book`**:
   the API, `yip-api` (KAN-136), which calls `IllustratorModel.consistency()` once per finished book.
   Mount the file or bake it into that image. **Not** on `yip-illustrate`
   (`infra/illustration/service.yaml`): that worker serves one page per request and never calls
   `consistency()`, so the variable has no effect there.
3. **That service needs the embedder's weights.** It needs the `consistency` extra and either
   network access to Hugging Face on the first book, or the weights cached in the image at the pinned
   revision. With `HF_HUB_OFFLINE=1` and no cache, the first judged book fails to load the scorer.
   A book with no approved reference loads nothing, so this does not show until references exist.
   *Not yet checked against a built image.*
4. Without the variable, serving uses the pinned CLIP B/32 baseline with **no threshold**. Books still
   get a score, but no pass/fail.

## 4. Verify the deployment

- **Locally, on synthetic books:**

  ```bash
  pytest tests/illustration/test_consistency_wiring.py -q
  ```

  `consistent` and `two_characters` pass; `wrong_character` and `one_page_drifts` fail (page 2 is
  the weakest); books with no approved reference are not judged.
- **Against the deployed configuration:**

  ```bash
  PRIMER_CONSISTENCY_SCORER=.local-data/scorer/scorer.json python -c "from primer.illustration.consistency.embedders import default_scorer; s = default_scorer(); print(s.embedder.name, s.threshold)"
  ```

  It should print the registered embedder and threshold.
- **On the service:** a generated book's `Book.consistency` is a number in 0..1. A book without a
  parent-approved reference scores 0.0. That is every book until references are rendered
  (KAN-38/KAN-64), and it is expected.

## 5. Monitor for decay and drift (weekly, person)

Every book `IllustratorModel.consistency()` scores writes one JSON line to stdout
(`consistency.monitor.log_book`), and Cloud Logging stores it as a `jsonPayload` with message
`book consistency`. The record holds numbers only, never images, refs or text. It is written where
the full result exists, so no serving code has to change: `build_book` keeps only the float, which
cannot tell an unjudged 0.0 from a judged one.

```bash
gcloud logging read 'jsonPayload.message="book consistency"' --freshness=7d --format=json > .local-data/consistency/week.json
python -m primer.illustration.consistency.monitor --baseline .local-data/consistency/baseline.json --observed .local-data/consistency/week.json --out .local-data/consistency/decision.json --notify
```

- **Exit 0 / `PASS`:** nothing to do.
- **Exit 1 / `INSUFFICIENT_DATA`:** fewer than `min_samples` judged books in a window. Wait.
- **Exit 1 / `BREACH`:** decay (mean or pass rate fell) or drift (KS test on the scores). The
  decision file holds a recalibration request with the exact steps: go back to step 1 with fresh
  pairs, then steps 2–3. `--notify` emails it through `primer.data.alerts` when `PRIMER_ALERT_EMAILS`
  is set.
- **`input_shift: true`:** more books arrived without an approved reference. That is an upstream
  change, so tell the KAN-38/KAN-64 owners; it does not recalibrate the scorer.
- **Policy:** the limits are in `src/primer/illustration/consistency/configs/consistency_monitoring.yaml`.
  Re-set them from real served books once step 1 has a threshold.

## Undo and limits

- **Roll back the scorer:**
  1. Move `production` back to the previous version. This registers nothing:

     ```bash
     python -m primer.illustration.consistency.register --version <previous N> --alias production --confirm
     ```

     Do not use `--run-id` on the old run. That would create a duplicate version and leave
     `production` on the bad one.
  2. Download that version's `scorer.json` (step 3.1, with its run id), and point
     `PRIMER_CONSISTENCY_SCORER` on `yip-api` at it.
  3. Redeploy `yip-api`.
  The illustration image itself rolls back with `illustration-deployment` → *Undo and limits*.
- **Registration** adds a version and never deletes one. An unwanted `candidate` is ignored, not
  removed.
- **Limits:**
  - The threshold is calibrated on picture-book pages, not generated ones (`character-consistency`
    Decisions). Re-set it from generated books once they exist.
  - The monitor compares windows of scores. It does not see images, so a change that leaves scores
    unchanged is invisible to it.
