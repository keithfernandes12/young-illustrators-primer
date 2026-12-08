# Model card: character consistency (stage 6)

Pretrained, never trained. The tuned values are the threshold and the choice of embedder, both set by
`experiment.py` on held-out picture books. Every number below is copied from
`results/2026-12-06/consistency_report.json` (KAN-104's run), never typed by hand.

| Field | Value |
|---|---|
| Stage | 6 · character consistency, inside `illustration/` (owns no gated key of its own: `clip_consistency` belongs to `illustration` in `contract.METRIC_OWNERS`) |
| Purpose | Score each book: do the pages look like the character the child drew? One score per book, in the request path |
| Base model | Baseline **`clip-vit-b32`** (`openai/clip-vit-base-patch32`, image tower). Candidates `clip-vit-l14`, `dinov2-small` must beat it on val ROC-AUC without widening its worst val slice gap (see Slices) |
| Registry | `primer-consistency` in the MLflow Model Registry: the selected run's `scorer.json` (embedder, pinned revision, threshold, scorer settings), registered by `python -m primer.illustration.consistency.register --run-id <run>`. Moving `production` or `rollback` needs `--confirm`. `embedders.load_scorer()` rebuilds the scorer from that file. **Registered 2026-12-06: `primer-consistency` version 1, alias `candidate`**, from run `bb9b477e76224f2282aac883a3bcfb5d` (experiment `yip-illustration`, id 5) on the shared server. **`production` moved to version 1 on 2026-12-08** (`register --version 1 --alias production --confirm`), after the gate merged (#129); confirmed through the registry API. Version 1 carries both `candidate` and `production`. |
| Weights revision | `clip-vit-b32` at `3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268` (`dinov2-small` at `ed25f3a3…`), pinned per candidate in `configs/consistency.yaml` |
| Data version | `v1.1` (`storybook_pages`) |
| Threshold | **0.6883** (Youden's J on val). Gated in `thresholds.json` as `clip_consistency ≥ 0.6883` (about 0.69; KAN-48, approved by the team by merging #129), the same value the registered `scorer.json` uses, so the gate and the scorer agree. It is a page-pair operating point and a placeholder until S3 (see Sensitivity) |
| Owner | Rutvij Surti (stage 6, KAN-48); coordinates with the KAN-42 illustration owner |
| Jira | KAN-48 (benchmark): KAN-103 code, KAN-104 experiment run, KAN-105 serving and golden set; KAN-42 (where it is wired in) |

## How the score works

`ConsistencyScorer.score(references, pages)` embeds the character's reference images and every page in
one batch, then:

- **identity**: each page's cosine similarity to its closest reference, aggregated by `mean` (or the
  stricter `min`). This is the score.
- **cohesion**: the mean similarity of the pages to each other. It is reported, and weighted in only as
  a sensitivity knob (`identity_weight < 1`). CLIP cosines are compressed, so it lifts wrong-character
  books; see Sensitivity.
- No reference means a score of 0.

The references should be the parent-approved storybook-style reference (`reference_image_ref`, KAN-38),
not the raw crayon crop and not `Character.embedding`. That embedding is SigLIP 2, a different space,
so it is a latency cache key only.

## Metrics

Run: 2026-12-06, data `v1.1`, git `610ec17`, 1,000 pairs per split (val 997 pairs from 350 books, test
993 from 324), local CPU, logged to the shared MLflow in experiment `yip-illustration`. The runs are
`bb9b477e76224f2282aac883a3bcfb5d` (`clip-vit-b32`, selected, registered as version 1) and
`77d0a61f53794f1c9d16806ff212a723` (`dinov2-small`). The same pairs gave identical numbers in an earlier
unlogged run at `e3e7bbe`. Each candidate's threshold is set on its own val pairs.

| Metric | Split | Selected: `clip-vit-b32` (baseline) | Challenger: `dinov2-small` |
|---|---|---|---|
| ROC-AUC, same book vs other book | val | **0.871** | 0.771 |
| ROC-AUC, same book vs other book | test | **0.843** | 0.791 |
| Precision / recall / F1 at its threshold | test | 0.800 / 0.738 / 0.768 | 0.744 / 0.667 / 0.704 |
| False-positive rate at its threshold | test | 0.182 | 0.226 |
| Threshold | val | 0.688 | 0.447 |
| Worst val slice gap (ROC-AUC) | val | 0.034 | 0.107 |
| Verdict | | selected | rejected: val ROC-AUC 0.771 does not beat 0.871 |
| `clip_consistency` on golden books | golden | _blocked: needs generated pages with approved references (KAN-38/KAN-64)_ | |

`clip-vit-l14` was not compared: on a laptop CPU it is several times slower than B/32. A first run
(200 pairs per split, same day) gave B/32 test ROC-AUC 0.804 at threshold 0.735, so the larger run's
numbers are the ones to use.

## Slices

Every metric is computed per `source` (picture-book origin: African Storybook, StoryWeaver) and per
`language` with a Fairlearn `MetricFrame`, the same tool `primer.data.bias` and the drawing bias
report use. Slices under `primer.data.bias.SMALL_SLICE` (100) pairs are listed but not judged.
`slice_roc_auc.png` charts test ROC-AUC per slice, with unjudged slices hatched in grey. It is
written to `--out` and attached to the selected MLflow run, and the per-slice numbers are logged
as `slice/<key>/<value>/<metric>`.

| Slice (test, `clip-vit-b32`) | Pairs | ROC-AUC | Precision | Recall | FPR |
|---|---|---|---|---|---|
| source = african_storybook | 474 | 0.864 | 0.840 | 0.755 | 0.144 |
| source = storyweaver | 519 | 0.822 | 0.765 | 0.723 | 0.217 |
| language = en | 993 | 0.843 | 0.800 | 0.738 | 0.182 |

- **Named disparity:** StoryWeaver books are separated worse than African Storybook ones. The ROC-AUC
  gap is 0.042 on test and 0.034 on val, and the false-positive rate is half again as high (0.217
  against 0.144), so two StoryWeaver books are more often taken for the same character. A plausible
  cause, not measured: StoryWeaver's house illustration style is more uniform across books.
- **Language is not measured:** `storybook_pages` in `v1.1` is the English subset only, so the slice
  has one group. Say so rather than read it as "no language gap".
- `results/2026-12-06/slice_roc_auc.png` is the chart.

**Applied mitigation: selection after the bias check.** A candidate that beats the baseline on val
ROC-AUC is still rejected if it widens the worst judged val slice gap beyond the baseline's by more
than `max_gap_increase` (0 in `configs/consistency.yaml`). Each candidate's verdict and reason are in
the report and on its MLflow run as the `verdict` tag. In the KAN-104 run DINOv2 lost on ROC-AUC, and
its worst val gap (0.107) was three times the baseline's (0.034), so the gap rule would also have
rejected it. The trade-off: a model that is better on
average but worse for one origin or language does not ship. If every challenger is rejected that way,
the baseline stays.

**Considered and not applied:** a per-slice threshold, computed from the same val pairs. Serving does
not know a generated book's "origin", so it could not choose which threshold to use. A better embedder,
chosen under the rule above, is the fix that serving can actually use.

## Sensitivity

- **Threshold sweep** (test, `clip-vit-b32`): what moving the gate trades.

  | Threshold | 0.60 | 0.65 | **0.6883** (chosen) | 0.70 | 0.75 | 0.80 |
  |---|---|---|---|---|---|---|
  | Precision | 0.591 | 0.706 | 0.800 | 0.819 | 0.905 | 0.981 |
  | Recall | 0.919 | 0.842 | 0.738 | 0.708 | 0.519 | 0.310 |
  | F1 | 0.720 | 0.768 | 0.768 | 0.760 | 0.660 | 0.472 |

  At 0.80, the intuitive value the blueprint proposed, recall falls to 0.31: seven in ten same-book
  page pairs would fall below it.

  These are rates for single page pairs, which is what the experiment scores. Serving scores a book
  as the mean, over its pages, of each page's similarity to its closest reference. A mean over several
  pages varies less than one pair, so a book's pass and fail rates at the same threshold will differ
  from these. They are not measured until the golden set of generated books exists (S3).
- **Perturbations** applied to one image of each test pair (test ROC-AUC 0.843 clean):

  | Perturbation | ROC-AUC | Change |
  |---|---|---|
  | 64 px downscale | 0.788 | −0.055 |
  | greyscale | 0.794 | −0.049 |
  | centre crop | 0.817 | −0.026 |
  | JPEG, quality 15 | 0.822 | −0.021 |

  The score leans most on fine detail and on colour. That suits a child's purple dragon, but a heavily
  compressed or recoloured page can look like a different character, so serving should score pages at
  full resolution and in colour.
- **Raw CLIP cosines are compressed.** In a CPU smoke test on synthetic shapes (2026-11-14, not a
  measurement on real data), a purple circle scored 0.77 against green squares. Four green-square pages
  scored 0.83 as a book once cohesion was weighted at 0.25. The threshold must therefore come from the
  experiment: an intuitive 0.80 would pass the wrong character.
- SHAP and LIME do not apply: there is no feature vector to attribute.

## Deployment and monitoring

- **Where it runs:** inside `IllustratorModel.consistency()`, once per finished book (KAN-105). It
  scores against parent-approved references only. A book without one is not judged: score 0.0,
  `judged` False, no verdict.
- **Which scorer:** the registered `scorer.json` named by `$PRIMER_CONSISTENCY_SCORER`, or the pinned
  CLIP B/32 baseline with no threshold.
- **Monitoring (KAN-198):** `consistency/monitor.py` compares a window of served book records with a
  baseline window, for decay (mean or pass rate) and drift (KS test). A breach requests
  recalibration (re-run the experiment, then register) and can email it. Limits are in
  `configs/consistency_monitoring.yaml`.
- **Operating it:** `docs/runbooks/consistency-scorer.md` covers calibrate, register, deploy, verify,
  monitor and roll back.

## Limitations and trade-offs

- **The labels are a proxy.** "Same book" does not mean "same character on both pages", so the
  positives are noisy and ROC-AUC is a lower bound on how well the embedder tells characters apart.
- **Domain shift.** The pages are human-drawn illustrations, not diffusion output. Re-set the threshold
  from the spread of real generated books once KAN-42 produces them. That is the "set in experiments"
  step the stage map asks for.
- **Latency.** CLIP runs on every book. That is one image-tower pass per page plus the references, in one
  batch. L/14 costs several times what B/32 does, so it has to win on ROC-AUC by enough to pay for
  that. Fold the time into `p95_full_book_s` (owned by `system`), measured on the serving
  GPU.
- **Privacy.** Reference images are child data. The scorer keeps them in memory, and nothing here logs
  images or embeddings.
