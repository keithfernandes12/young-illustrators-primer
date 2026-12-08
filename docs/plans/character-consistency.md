---
title: Character consistency (stage 6) with a pretrained CLIP score
type: plan
created: 2026-11-14
status: active
author: rutvijsurti
jira: [KAN-48, KAN-103, KAN-104, KAN-105, KAN-42]
tags: [models, illustration, consistency, clip, evaluation]
related: [model-development, model-stages-and-data-coverage, mvp-cloud-deploy, where-model-training-happens]
---

# Character consistency (stage 6) with a pretrained CLIP score

## Where things stand

Stage 6 of the model stage map: a pretrained CLIP similarity score, run once per book, deciding whether
a book's pages still look like the character the child drew. It feeds the gated `clip_consistency` key,
whose threshold in `.claude/skills/golden-gate/thresholds.json` is 0.6883 (KAN-48), a page-pair placeholder until S3. The stage lives in
`src/primer/illustration/` because `Illustrator.consistency()` and `contract.METRIC_OWNERS` put it
there. It sits in its own subpackage, `consistency/`, so the stage 6 owner and the KAN-42 illustration
owner never edit the same file. Jira: KAN-48 (the consistency benchmark) and KAN-42 (illustration,
where the score is called).

## Sources read

- `AGENTS.md`, `docs/plans/AGENTS.md`, `docs/adrs/where-model-training-happens.md`.
- KAN-42, KAN-38, KAN-48 and KAN-94 in Jira (read 2026-11-14).
- On `main` (KAN-89 merged 2026-11-14): `src/primer/illustration/*`, `src/primer/drawing/interface.py`,
  `src/primer/evaluation/contract.py`, `configs/golden/README.md`.
- On `docs/model-development-blueprint` (KAN-93, unmerged): `docs/engineering/model-development.md`,
  §2 (contract), §3 (steps and the illustration numbers) and §4 (ownership).
- The 2026-11-13 stand-up transcript and the model stage map (stage 06 row).
- `src/primer/data/schemas.py` (`STORYBOOK_PAGES`), `catalog.py`, `bias.py`.
- **Assumed**: an illustrated page's `image_uri` is readable with `fsspec` by whoever runs the
  experiment. **Not read**: `src/primer/serving/book.py` in depth, and the Dockerfiles.

## Contract

- **Target behaviour**:
  - `ConsistencyScorer.score(references, pages)` returns a 0..1 book score. The primary part is
    identity (each page against the closest reference); the secondary part is cohesion (the pages
    against each other). It also returns a per-page breakdown, the weakest page, and a verdict once a
    threshold is set.
  - `python -m primer.illustration.consistency.experiment` compares embedders on same-book against
    other-book page pairs, split by book. It picks the embedder and threshold on `val`, reports `test`
    metrics per slice plus sensitivity, writes `consistency_report.json` and can log to MLflow.
- **Not doing**:
  - Editing `illustration/interface.py`, `model.py` or `evaluate.py` (the KAN-42 owner's).
  - Setting the threshold in `thresholds.json`, which needs team approval.
  - Generating images.
  - Running the experiment from an agent session.
- **Patterns to follow**: the area layout in `model-development.md` §2; Protocol plus Fake, as in
  `illustration/interface.py`; lazy weights, as in `illustration/model.py`; `primer.data.bias.SMALL_SLICE`
  for judging a slice.
- **Boundaries**: `consistency.scorer` imports neither torch nor `primer.data`, because it runs at
  request time. Only `experiment` imports `primer.data`. Weights load on first `embed()`.
- **Test plan**: `tests/models/test_consistency.py`, on `FakeEmbedder` and in-memory bytes. No weights,
  network or bucket.

## Slices

### S1 · Scorer and threshold experiment

*size: medium*

`consistency/scorer.py` (score, result, `summarise`, `FakeEmbedder`), `embedders.py` (CLIP B/32, CLIP
L/14 and DINOv2 from Hugging Face, loaded lazily), `experiment.py`, `configs/consistency.yaml`,
`CARD.md`, and the `consistency` extra in `pyproject.toml`.

- **Why separate**: everything after this needs the score and the report; none of it needs images.
- **Touches**: `src/primer/illustration/consistency/`, `tests/models/test_consistency.py`, `pyproject.toml`.
- **Acceptance**:
  - Six identical pages of the wrong character score below 0.5 while their cohesion is 1.0.
  - A book is embedded in one call.
  - The experiment selects a candidate only when it beats the baseline on `val`.
  - Importing the scorer loads neither torch nor `primer.data`.
- **Testing**: each acceptance line has a test. Weighting cohesion alone (`identity_weight=0`) fails the
  wrong-character test. Selecting on `test`, or letting a tie replace the baseline, fails the selection
  tests.
- **Depends on**: KAN-89 (the illustration area and the contract), merged 2026-11-14.
- **Jira**: KAN-103 (sub-task of KAN-48).

### S2 · Run the experiment and propose the threshold

*size: small*

A person runs:

```
pip install -e ".[consistency]"
python -m primer.illustration.consistency.experiment --out .local-data/consistency --mlflow
```

Then copies the selected embedder, its weights revision, the test metrics, the slice gaps and the
sensitivity results into `CARD.md`, pins `revision` in the config, and proposes the `clip_consistency`
threshold in `thresholds.json` for the team to approve.

- **Acceptance**: `CARD.md` has no _pending_ metric rows; the run ids are in it.
- **Depends on**: S1, read access to the bucket, and the shared MLflow server.
- **Jira**: KAN-104 (sub-task of KAN-48).

### S3 · Score real books in serving and on the golden set

*size: medium*

With the KAN-42 owner: `IllustratorModel.consistency()` calls `ConsistencyScorer.score()`, using the
approved reference images (`reference_image_ref`, KAN-38) and the generated pages. Illustration's
`evaluate.py` reports `clip_consistency = summarise(...)` over the golden books. The threshold is then
re-set from the spread of real generated books, not picture books.

- **Depends on**: S1, KAN-42 generating pages, and KAN-38's `reference_image_ref`.
- **Jira**: KAN-105 (sub-task of KAN-48), with KAN-42.

### S4 · Fairlearn slices with a chart, bias-aware selection, and registering the scorer

*size: medium*

This slice closes the course-audit gaps in KAN-144, before S2's run, so that run produces them.

- **Slices**: computed with a Fairlearn `MetricFrame`, the way `primer.data.bias` and
  `drawing/bias_report.py` do.
- **Chart**: a per-slice ROC-AUC bar chart, written next to the report and logged to MLflow.
- **Selection**: a challenger must beat the baseline on val ROC-AUC, as before, **and** must not
  widen the worst judged val slice gap beyond the baseline's.
- **Registration**: the selected run logs `scorer.json` (embedder, pinned revision, threshold and
  scorer settings). `consistency/register.py` registers that file as `primer-consistency`, following
  `speech/register.py`. It refuses an unselected run, a `main` revision and a run with no threshold.
  `embedders.load_scorer()` rebuilds a scorer from the file, for S3.
- **Metric names**: slice metrics are logged as `slice/<key>/<value>/<metric>`, the form
  `model-development.md` fixes. The `:` that fails on Windows clients is gone (seams-2026-11-24 N3).

- **Why separate**: it changes what the experiment decides and records. Nothing in it needs the
  bucket, so it can land before S2.
- **Touches**: `consistency/experiment.py`, a new `consistency/register.py`, `embedders.py`,
  `CARD.md`, the `consistency` extra (adds `matplotlib`) and `tests/models/test_consistency.py`.
- **Acceptance**:
  - The slices match the hand-computed numbers.
  - A challenger with a better val ROC-AUC but a wider worst-slice gap is rejected, and the report
    says why.
  - The chart file exists when matplotlib is installed, and the run still completes without it.
  - `register.refusal()` refuses each bad run, with its reason.
  - `load_scorer()` round-trips the `scorer.json` the experiment writes.
- **Depends on**: S1.
- **Jira**: KAN-144 (under KAN-48).

### S5 · Monitor served books for decay and drift, notify, and request recalibration

*size: small*

`consistency/monitor.py`:

- **Book record:** `book_record(result)` is one numbers-only record per served book.
  `IllustratorModel.consistency()` writes it as a JSON line through `log_book` (see the 2026-12-06 decision).
- **Decay:** the mean judged score fell, or the pass rate fell once a threshold exists.
- **Drift:** a two-sample KS test on the judged scores.
- **Input shift, reported only:** the share of books with no approved reference rose. It never
  recalibrates on its own.
- **On a breach:** the decision carries a recalibration request with the exact commands (S2's
  experiment, then `register.py`), and the CLI exits 1 so a scheduler can act on it. `--notify`
  emails it through `primer.data.alerts`.
- **Policy:** the limits are in `configs/consistency_monitoring.yaml`.

`ConsistencyResult.judged` marks a book scored against no reference. The runbook
`docs/runbooks/consistency-scorer.md` covers calibrate, register, deploy, verify, monitor and roll back.

- **Why separate**: it is deployment guidelines §5 and §6.3, monitoring and the retraining trigger;
  it needs nothing from the bucket.
- **Touches**: `consistency/monitor.py`, `consistency/scorer.py` (`judged`),
  `configs/consistency_monitoring.yaml`, `illustration/model.py` (one argument),
  `tests/models/test_consistency_monitor.py`, and the runbook.
- **Acceptance**:
  - PASS on the same distribution.
  - BREACH on a falling mean, a wider spread or a falling pass rate.
  - INSUFFICIENT_DATA under `min_samples`.
  - A rise in unjudged books is reported without a recalibration request.
  - The CLI exits 0 or 1 and notifies once.
- **Depends on**: S3 (stacked). **Deploy note**: `PRIMER_CONSISTENCY_SCORER` goes on `yip-api`, the service that runs `build_book`, and that image needs the embedder weights.
- **Jira**: KAN-198 (under KAN-48).

## Status

| Slice | State | PR | Notes |
|---|---|---|---|
| S1 | merged 2026-11-14 | [#24](https://github.com/keithfernandes12/young-illustrators-primer/pull/24) | KAN-103; merged by kushpatel02 (`61cf4e4`) |
| S2 | merged 2026-12-06 | [#120](https://github.com/keithfernandes12/young-illustrators-primer/pull/120) | KAN-104; merged by keithfernandes12 (`633506e`); run 2026-12-06 by rutvijsurti, registered as `primer-consistency` v1 (`candidate`) |
| Gate | merged 2026-12-08 | [#129](https://github.com/keithfernandes12/young-illustrators-primer/pull/129) | KAN-48; `clip_consistency >= 0.6883` in `thresholds.json`, merged by rutvijsurti (`7aa6448`). `primer-consistency` v1 moved to `production` the same day. Follow-ups KAN-254, KAN-255 |
| S3 | merged 2026-12-06 | [#110](https://github.com/keithfernandes12/young-illustrators-primer/pull/110) | KAN-105; merged by keithfernandes12 (`dd7725b`); `IllustratorModel.consistency()` wired. Golden-set `clip_consistency` from generated books, and re-setting the threshold from them, wait on S2 and on rendered references |
| S4 | merged 2026-12-06 | [#109](https://github.com/keithfernandes12/young-illustrators-primer/pull/109) | KAN-144; merged by keithfernandes12 (`8803cf7`); its `register.py` 2.17 fix also landed for the illustration model in #118 (KAN-200) |
| S5 | merged 2026-12-06 | [#111](https://github.com/keithfernandes12/young-illustrators-primer/pull/111) | KAN-198; merged by keithfernandes12 (`2b0aeeb`); review #111-F1 to F3 fixed |

## Decisions

**2026-11-14**: Stage 6 code goes in `src/primer/illustration/consistency/` rather than a new area.
`clip_consistency` is owned by `illustration` in the contract, and `model-development.md` §4 says stage
6 cannot leave `illustration/`. The subpackage gives the stage its own files, so the meeting's split of
stages 5 and 6 between two people causes no shared edits.

**2026-11-14**: The threshold is calibrated on picture-book page pairs (same book against another book
from the same source), because no generated books exist yet. It is a starting value, re-set in S3.

**2026-11-14**: The book score is identity alone (`identity_weight=1.0`); cohesion is reported next to
it. Page-to-page similarity scores six identical pages of the wrong character at 1.0
(`model-development.md`). The experiment calibrates on page pairs, which is what identity measures. A
0.75/0.25 blend was tried first and dropped, because of the smoke-test result below.

**2026-12-06** (S4, KAN-144): Selection is bias-aware. A challenger that beats the baseline's val
ROC-AUC but widens the worst judged val slice gap (beyond `max_gap_increase`, 0 by default) is
rejected. A better average bought by getting worse for one origin or language is not an improvement,
and §8.6 of the course guidelines asks for selection after the bias check. A per-slice threshold was
considered and not applied: serving does not know a generated book's origin, so it could not pick one.

**2026-12-06** (S4): What is registered is `scorer.json`, the frozen configuration, not weights. This
follows `speech/register.py`. The weights stay on Hugging Face at the pinned revision, so registration
refuses `revision: main`. The `MIN_ROC_AUC` floor of 0.70 is not a target; KAN-104 may raise it.

**2026-12-06** (S4): The slice-name and metric-name helpers are a local copy of `drawing/tracking.py`'s
rule, not an import of it, because model areas do not import each other. Generalising
`tracking.py` into a shared logger (seams-2026-11-24 N2) would remove the copy; that is a
cross-area decision, not this slice's.

**2026-12-06** (S3, KAN-105): A book with no parent-approved reference is *not judged*: score 0.0 and
`consistent` None even once a threshold exists, and no embedder is loaded for it. A missing reference
is not a drifted character, and failing it would mark every book a failure until references are
rendered (KAN-38/KAN-64). `Book.complete` does not read the score, so such a book is still served.
An unapproved render is never used as a reference, the same rule as IP-Adapter conditioning.

**2026-12-06** (S5, review #111-F1 to F3): The monitoring record is written by
`IllustratorModel.consistency()` itself, as one JSON line to stdout (`monitor.log_book`). It is not
left to serving: `build_book` keeps only the float, which cannot tell an unjudged 0.0 from a judged
one. The record dict has no `message` key, because stdlib logging refuses that in `extra=`.
`register.py --version N` moves an alias without registering, which is what a rollback needs.
The scorer's environment variable belongs on `yip-api`, not on the page worker.

**2026-12-06** (S2, KAN-104): The calibrated threshold is 0.6883 (CLIP B/32, Youden's J on 997 val
pairs). It is *proposed* as `clip_consistency ≥ 0.6883` (about 0.69, the registered scorer's own value),
not written into `thresholds.json`, because that gate needs the team's approval (KAN-42). At the
blueprint's ≥ 0.80, test recall on page pairs is 0.31. These are page-pair rates; book-level rates
wait on the golden set (S3).

**2026-12-07** (KAN-48): `thresholds.json` holds 0.6883 as a placeholder rather than `null` (#129). A
`null` key compares nothing, so `--only illustration` was INCONCLUSIVE and the group could not pass.
Merging #129 was the team's approval; a test pins the gate to the registered `scorer.json` threshold.
The gate compares a book's mean over its pages with a page-pair threshold, so a book where a third of
its pages fall below 0.6883 can still pass. S3 re-sets the value from generated books, and should
consider a per-book "fraction of pages above the threshold" as the gated metric (review #129).

## Verified facts

**2026-11-14**: The golden set (`configs/golden/scenarios.jsonl`, KAN-89) holds 100 text scenarios and
no images, so it cannot calibrate an image threshold by itself. Checked by reading the file's fields.

**2026-11-14**: Real `clip-vit-b32` runs through the scorer and `experiment.run()` on CPU (transformers
5.23, torch 2.15). It loads in about 3 s and scores a 4-page book in 0.07 s after that. On synthetic
shapes, the same character scored 0.99, while a different shape and colour still scored 0.77
(identity). The blueprint's proposed ≥ 0.80 would pass the wrong character, so the threshold has to
come from S2. transformers 5 returns an output object from `get_image_features`, which `embedders.py`
handles. Checked with a scratch script; synthetic images, not the dataset.

**2026-11-14**: `storybook_pages.image_uri` is a full URI (`Store.url(...)` in
`src/primer/data/sources/storybooks.py`), and `book_id` is only unique within a `source`.

**2026-11-14**: The reference question is settled on `main`. The `Illustrator` docstring in
`src/primer/illustration/interface.py` now says to condition IP-Adapter on `reference_image_ref` (the
parent-approved storybook render), after checking `has_approved_reference`. It says not to use
`crop_ref` (raw crayon) or `embedding` (a cache key in a different space from this score). The same
image is the scorer's reference. `Illustration.character_embedding` became `identity` (an opaque key);
this package never read it. Checked by reading the diff when `main` was merged in (`8e49be5`).

**2026-12-06** (S4): The Fairlearn `MetricFrame` slices equal `classification()` on each group's rows,
including `roc_auc: None` for a one-class group (`test_fairlearn_slices_match_classification_on_each_group`).
Real `clip-vit-b32` runs through the S4 path on CPU on synthetic shapes. It writes
`consistency_report.json`, `scorer.json` and `slice_roc_auc.png`, logs slice metrics as
`slice/<key>/<value>/<metric>` with no `:`, and `load_scorer()` rebuilds the scorer from the written
file. Checked with a scratch script; synthetic images, not the dataset.

**2026-12-06** (S2): The KAN-104 run on `v1.1`, 1,000 pairs per split (val 997 pairs from 350 books,
test 993 from 324), CLIP B/32 against DINOv2-small, CPU, git `e3e7bbe`:

- **Selected:** B/32, val ROC-AUC 0.871 and test 0.843. Test precision / recall / F1 at 0.688 are
  0.800 / 0.738 / 0.768.
- **Rejected:** DINOv2 (val 0.771, test 0.791). Its worst val slice gap was 0.107, against B/32's 0.034.
- **Slices:** source slices are both judged (474 and 519 pairs). StoryWeaver is worse (test ROC-AUC
  0.822 against 0.864, FPR 0.217 against 0.144). Language has one group (English only).
- **Sensitivity:** downscale −0.055, greyscale −0.049, crop −0.026, JPEG −0.021.
- **Evidence:** `consistency_report.json`, `scorer.json` (pinned, registrable) and `slice_roc_auc.png`
  are committed under `src/primer/illustration/consistency/results/2026-12-06/`.
- **MLflow:** the run was repeated with `--mlflow` through the IAP tunnel, with identical numbers.
  The runs are `bb9b477e…` (CLIP B/32) and `77d0a61f…` (DINOv2) in `yip-illustration`. `register.py`
  registered `primer-consistency` version 1 as `candidate` against the 2.17 server, so f6e2dfb's
  `create_model_version` path works live.

## Open questions

- *(Answered 2026-12-06.)* Does `Illustration` carry page bytes or only `image_ref`? Only the ref:
  `IllustratorModel.consistency_result()` reads it through the illustration area's own vetted readers.

## Out of scope

- The DINOv2 half of KAN-48 as a separate metric. It is a candidate embedder here.
- The LLM-as-judge and human rubric parts of KAN-48.
- Image safety (KAN-94).
