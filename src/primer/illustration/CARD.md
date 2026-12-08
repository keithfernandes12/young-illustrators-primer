# Model card: illustration

Pretrained baseline (KAN-42, plan slice S7a in `docs/plans/mvp-cloud-deploy.md`). The deployed
worker remains pretrained. S7c-1 adds local attention-LoRA training; a ten-step run proves
optimization and export, not production quality. No LoRA model is registered or deployed.

## Local LoRA wiring proof

On 2026-12-07, source `940dd2e` completed ten rank-4 UNet attention-LoRA steps on MPS in
83.518 seconds at 128px, learning rate 0.0001, seed 42. VAE, text encoder, ControlNet and base
UNet weights stayed frozen. Eight licensed public v1.1 pages from eight books used the shared
book split (four train, two validation, two test). Identical held-out noise/timesteps produced
validation denoising MSE 0.459174 → 0.430419 and test MSE 0.397525 → 0.353948. These are
denoising diagnostics, not character-consistency or generated-image quality measurements.

Shared MLflow experiment `yip-illustration`, run `4c4356cda0634d13aa6eb9bea067f01c`, contains the
settings, sanitized provenance, losses and exported safetensors. Adapter SHA256:
`613adbaeae49f878d07a8703c652ac19803b0836239ac456f0501256697825b8`.
The run is explicitly unselected and quality-unvalidated.

Paired public-page reconstruction at source `8207b2d` rendered two disjoint test books at 512px,
25 steps and seeds 42/43, with identical captions and reference-derived outlines for baseline and
LoRA. The pinned CLIP B/32 scorer measured mean reference similarity 0.8155 baseline and 0.82805
candidate (shared MLflow run `581477e59acd49e5aefcb28dd23f68b1`). This two-page reconstruction
diagnostic is **not** character/book consistency or an independent sketch benchmark, and emits no
gated `clip_consistency` metric. It cannot select/register/deploy a model. Approved generated-book
evaluation remains open; candidate packaging evidence follows below.

The complete local workflow at `ba683d8` subsequently used the shared training/evaluation
RGB→resize→L control path. It reproduced the exact adapter hash and denoising losses above
(training run `7b46b82a4ca94c899239bb542e1eea25`), then measured 0.8209 baseline and 0.8213
candidate reference similarity (evaluation run `0a954007ac7f4c55901682b6af0a89e9`). The initial
`8207b2d` comparison used L→resize and remains a separate historical diagnostic. Neither tiny
comparison establishes improved illustration quality.

Candidate package `926e0a320ae1d139` binds the adapter in its config hash and has a distinct
`illustration-lora-model` manifest kind: old workers refuse it rather than ignore the adapter.
A synthetic packaged inference at `18d3c9c` passed on MPS: 7.1 s load, 55.3 s generation,
shared MLflow run `89390b32ef5c492a9a817eafe7fb3b4c`. It is not deployed or registered.
The complete workflow writes `release.json` with `status: HOLD`, `selected: false`, `deployed: false`.

| Field | Value |
|---|---|
| Stage | illustration |
| Purpose | illustrate each page so it keeps the shape of the child's drawing |
| Base model | `stable-diffusion-v1-5/stable-diffusion-v1-5` rev `451f4fe`, CreativeML OpenRAIL-M |
| Conditioning | `lllyasviel/control_v11p_sd15_scribble` rev `3564ec7` (OpenRAIL), on the child's sketch |
| Settings | `configs/illustration_baseline.yaml`: 25 steps, guidance 7.5, ControlNet scale 1.0, seed 42, 512×512. The UniPC sampler is fixed in `model.py`, not configurable |
| Measured with | torch 2.15.0, diffusers 0.43.0, transformers 5.23.0, accelerate 1.15.0, safetensors 0.8.0, Python 3.13.5 — inside the `illustration` extra's ranges, including `transformers>=5.0,<6` |
| Data version | not pinned: a pretrained model, used as published |
| Owner | Adit Vakil (KAN-42) |

## How a page is made

The sketch is the in-memory upload when serving passes it, or it is re-read from `drawing_ref` (`gs://`
or `file://`). `sketch.py` makes it white strokes on black, pads it to a square and resizes it. Children
draw dark on light, and the scribble model was trained on light on dark. One diffusion call follows, and
the PNG is written under a random name, in a local folder or under a `gs://` prefix. `characters` is
accepted but not yet used. On Cloud Run, `worker.py` serves one page per `POST /v1/pages:illustrate`
and reports the `ModelVersion` (the config's SHA-256 and the pinned revisions) with every page.

## Metrics

Gated keys this stage owns are listed in `evaluate.py` as `OWNED_METRICS`, taken from
`primer.evaluation.contract`. `clip_consistency` is gated at ≥ 0.6883 (KAN-48, a page-pair placeholder
from `consistency/CARD.md`). `evaluate.py` now measures public-page reconstruction only and
deliberately emits no gated consistency score. Measured locally, not gated:

| Measure | Value | How |
|---|---|---|
| Seconds per page | 39.3–44.2 | Apple M4, MPS, fp16, 25 steps, four runs (2026-11-13 to 2026-11-15; the last is `smoke.py` with the style-first prompt, 40.0 s) |
| Load from cache | 3.4–5.9 s | same |
| Edge recall against the sketch | 0.993, against 0.619 for the sketch rotated 180° | baseline run, 2026-11-13 |

## Slices

The two-page reconstruction diagnostic reports source slices (StoryWeaver and African Storybook).
Subject-category, skin-tone and origin-prompt quality slices remain unmeasured.

## Mitigations and trade-offs

- **No safety check on generated images here.** Diffusers' checker is off because it silently returns a
  black page. The check belongs in serving, after `illustrate()` (KAN-94). Synthetic inputs only until
  then.
- **Shapes are kept, and details drift.** In the baseline, a single round window became three windows,
  and cloud ellipses became coloured orbs. The scribble model follows outlines, not what they mean.
- **`consistency()` scores against approved references only.** It is the stage 6 `ConsistencyScorer`
  (KAN-105), wired in. A book with no parent-approved `reference_image_ref` scores 0.0 with no verdict,
  which today is every real book, since nothing renders references yet (KAN-38/KAN-64). KAN-104
  calibrated a threshold of 0.6883, which the registered `scorer.json` carries
  (`consistency/results/2026-12-06/`), and the release gate in `thresholds.json` uses the same value
  (KAN-48, #129; a page-pair placeholder until generated books exist, `consistency/CARD.md`). A
  deployment gets pass/fail only when `PRIMER_CONSISTENCY_SCORER` points at that file; without it,
  the baseline scorer has no threshold, so books get a score but no verdict.
- **Faint and unusual drawings.** The stroke threshold is set relative to the paper, so pencil, yellow
  crayon, transparent canvas exports and dim photos keep their strokes. The paper level is the median
  brightness, so a vignetted phone photo keeps only its ink. Three control images are refused rather
  than generated from: one with no strokes, one more than 25% stroke, and one whose outer edge is
  mostly stroke (a strip of dark table, or a page coloured in past half). The cost: a drawing that is
  heavily coloured in is refused too. Still traced without an error, on synthetic probes: a hard hand
  or phone shadow, a flash hotspot on dim paper (the image is not inverted and the control is a
  disc), dark table along one side only, and the ruled lines of notebook paper. Cropping to the paper
  and correcting the light is KAN-119; until then this is one more reason inputs stay synthetic.
- **No character identity across pages.** IP-Adapter on `characters` is follow-up work; pages return
  `identity=None`, so `clip_consistency` cannot be scored against a character yet.
- **Too slow for the latency target on a laptop.** About 4–5 minutes for a 6-page book, against the
  120 s `p95_full_book_s` target. S7b needs the L4 or a few-step sampler.
