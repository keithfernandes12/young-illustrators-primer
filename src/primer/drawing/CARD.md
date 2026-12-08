# Model card: drawing

The pretrained zero-shot baseline (KAN-38, plan slice S6a), the first fine-tuned candidate
(S6d-2b, #80), and the tuned candidate from the S6k sweep (#89). **Nothing is registered:** the
candidates are an agent's capped local runs, which can motivate a registration but never be one
(training ADR, clause 4). S6c measured the baseline's `drawing_top5_acc` over S6b's rendered test
split, S6d-2b the first candidate's and S6k the tuned candidate's (below).

| Field | Value |
|---|---|
| Stage | drawing |
| Purpose | recognise what a child drew |
| Base model | `google/siglip2-base-patch16-224` @ `75de2d55ec2d0b4efc50b3e9ad70dba96a7b2fa2` (Apache-2.0) |
| Method | fine-tuned vision tower (SigLIP sigmoid loss, country-capped sampling); scores are sigmoid image–text scores over the 345 Quick, Draw! categories. The zero-shot base is the baseline |
| Data version | `v1.1` (hashed 80/10/10 split, `data.py`) |
| Owner | _unassigned_ |

## Why this base model

`docs/briefs/drawing-recognition-model-candidates.md` compares SigLIP 2, OpenCLIP, DINOv2 and
DINOv3 for this output. SigLIP 2 wins on quality among the Apache-2.0 candidates; the **base**
checkpoint rather than a larger one is the local-GPU rule in `AGENTS.md` — the member machine this
is iterated on is an 8 GB laptop, and S6d has to fine-tune whatever is chosen here, not only run it.

DINOv3 was not taken: its custom licence is a product risk the brief flags, and nothing it offers
over SigLIP 2 is worth taking that on for a course MVP.

## Size, measured

Loaded and counted, not estimated (2026-11-14):

| | Parameters | fp32 | bf16 (the CUDA path) |
|---|---|---|---|
| Whole model | 375,187,970 | 1.398 GB | 0.699 GB |
| Vision tower (what S6d fine-tunes) | 92,884,224 | 0.346 GB | 0.173 GB |
| Text tower | 282,303,744 | 1.052 GB | 0.526 GB |

**VRAM, measured (2026-12-04):** the S6k tuned candidate's fine-tune peaked at 5,269,107,712 B
(5.27 GB, `max_memory_allocated`) at batch 32 in bf16 on the local GPU (an RTX 4060 Laptop, 8 GB,
per the plan; `train.json` records the device as `cuda`), so it fits the 8 GB machine; see the
plan's Verified fact for S6k-2. The sizes above were counted earlier on CPU, where `smoke.py`'s
`peak_vram_gb` was `null`.

## Metrics

Gated keys this stage owns are listed in `evaluate.py` as `OWNED_METRICS`, taken from
`primer.evaluation.contract`. Record the value, the baseline it beat, and the run id.

| Key | Value | Baseline | Run |
|---|---|---|---|
| `drawing_top5_acc` | 0.5436 over all 63,310 test drawings (**fails** the 0.85 gate) | chance 0.0145 (5 of 345); target 0.85 | MLflow `b72bc442f32f43cba857e9127f2b6c6f`, experiment `yip-drawing` |
| `drawing_top5_acc`, S6d-2b candidate | 0.9249 over the same 63,310 drawings (top-1 0.723) | the zero-shot 0.5436 above; target 0.85 | MLflow `bfc1d76de48144a48d144e6b6accf077`, experiment `yip-drawing-scratch` (not a registration) |
| `drawing_top5_acc`, S6k tuned candidate | 0.9440 over the same 63,310 drawings | S6d-2b's 0.9249 (same steps, cap and data; lr 3e-5 and wd 0.1 against 1e-5 and 0.01); target 0.85 | MLflow `8eda2e7808314867b51ce0d641133a9b`, experiment `yip-drawing-scratch` (not a registration); kiddraw 0.5713 [0.5522, 0.5908] (experiment `yip-drawing-scratch`, runs tagged `kind=s6k-kiddraw`) |

**The candidate's 0.9249 is on rendered Quick, Draw!, the gate's data.** On the kiddraw children's
drawings (7,100 held-out drawings, split by session; measured 2026-12-03, MLflow experiment
`yip-drawing`, runs tagged `kind=r3-kiddraw-zeroshot`) the same candidate scores **0.5679**, and
0.5475 on ages 3 to 8. That is above the base model's 0.4123 on the same drawings, so the fine-tune
transfers, but it is far below 0.85, and kiddraw is clean tablet ink, so photographs of paper will
likely score lower still. Quote 0.9249 (S6d-2b) and 0.9440 (the S6k tuned candidate) only with
their dataset: on the same kiddraw drawings the tuned candidate scores 0.5713 (S6k section below).

**How kiddraw's labels are scored.** kiddraw has 48 categories, and the model knows the 345 Quick,
Draw! labels, so the kiddraw top-5 figures here are scored against **347 labels: the 345 plus
`person` and `bowl`** (the 48-label figure is marked as such), with each kiddraw category mapped
to the label or labels that count as correct. A drawing is a top-5 hit when the best-ranked of its accepted labels is in the top 5.

| kiddraw category | Counted correct if the model says | Held-out drawings |
|---|---|---|
| 39 exact matches: airplane, apple, bear, bed, bee, bird, book, cactus, camel, car, cat, chair, clock, couch, cow, cup, dog, elephant, face, fish, frog, hand, hat, horse, house, ice cream, key, mushroom, octopus, piano, rabbit, scissors, sheep, snail, spider, tiger, train, tree, whale | the same label | 5,748 |
| TV | television | 165 |
| bike | bicycle | 90 |
| watch | wristwatch | 146 |
| bottle | wine bottle | 122 |
| lamp | floor lamp | 112 |
| phone | cell phone *or* telephone | 352 |
| boat | sailboat *or* speedboat *or* canoe *or* cruise ship | 139 |
| person | `person`, **added**: not one of the 345 | 144 |
| bowl | `bowl`, **added**: not one of the 345 | 82 |

Read the number with three things in mind:
- **Two labels are added at scoring time only.** No candidate was trained on `person` or `bowl`:
  the vision tower is fine-tuned against the 345 labels' text only. Those 226 drawings are 3.2% of
  the 7,100.
- **Two categories get more than one chance.** `phone` and `boat` accept two and four labels, so a
  hit is easier there (491 drawings, 6.9%).
- **Two near matches are narrower than the category.** `bottle` and `lamp` count only as `wine
  bottle` and `floor lamp`, so a child's table lamp is judged against "floor lamp". No
  per-category figure was measured for these two.

Top-5 cut by how a category is matched (measured 2026-12-03):

| Cut | Drawings | Base model | S6d-2b candidate |
|---|---|---|---|
| 39 exact matches | 5,748 | 0.4179 | 0.5762 |
| 7 near matches | 1,126 | 0.3464 | 0.5222 |
| 2 added (`person`, `bowl`) | 226 | 0.5973 | 0.5841 |

The cuts compare different categories, so they cannot isolate what any one caveat does. What they
show is how the fine-tune moved each: top-5 rose 15.8 points on the exact matches and 17.6 on the
near matches, and was roughly flat on the two added labels (-1.3 on 226 drawings, no interval).
Their top-1 did fall, from 0.4336 to 0.2345, while the exact matches' rose from 0.2756 to 0.3699.
That is consistent with the first caveat (the gain did not carry to two labels the vision tower
never trained against), not a measurement of it. No counterfactual was scored (`phone` and `boat`
on their first label only, `bottle` and `lamp` with wider labels), so how much the near matches help
or hurt is not measured.

**Comparing kiddraw figures.** Figures scored with the 347-label mapping, the same prompt and the
same split compare with each other. The 48-label figure (0.7349 for the candidate), a bare prompt
or another vocabulary do not compare with these. They are all scored in fp32 on cached features,
so they are not what `primer.drawing.evaluate` would print: the base model's top-5 is 0.4123 in
fp32 and 0.4110 in bf16, and the best accepted label's rank differs between the two on 38.3% of
drawings. The candidate's gap was not
measured.

Where the mapping is: `SYNONYMS` and `ADDED` are in `code/r3_eval.py`, an artifact of every
`r3-kiddraw/...` run in the `yip-drawing` MLflow experiment. The 347-label runs are named
`r3-kiddraw/<model>/347/ours/test`, and the 0.5679 is `r3-kiddraw/candidate-s6d2b/347/ours/test`.
The cut table is in the separate run `r3-kiddraw/supplement`, and the fp32/bf16 figures are in that
run's `eval/r3_results.json` artifact, key `precision_check`. The script is not in this repository.
The S6k runs (`kind=s6k-kiddraw`, experiment `yip-drawing-scratch`) use the same mapping: their
scorer, the artifact `code/r5_sweep_kiddraw.py`, imports `r3_eval` and first re-scores the S6d-2b
candidate against the 0.5679 above.

kiddraw: Long, Fan, Huey, Chai & Frank, *Nature Communications* 15:1191 (2024),
doi:10.1038/s41467-023-44529-9 (OSF `qymjr`). Used with the data owner's written permission for this
course project; the drawings are not redistributed.

Measured on 2026-11-16 with `python -m primer.drawing.evaluate`: data version v1.1, RTX 4060, bf16,
prompt template `a child's drawing of a {label}.`, commit `b749f34`. It is a number over **rendered
Quick, Draw! drawings**, not children's uploads, and only comparable with another run on the same
device, dtype and prompt (a CPU/fp32 run ranks near-ties differently and was not done).

**The previous figure, 0.4956** (2026-11-15, MLflow `c2b6818759af457e972d868b77019225`), was the
same model and split under the model card's template, `This is a photo of {label}.`. The template
was switched on S6f's `val` sweep (+4.3 points there), and the switch measured +4.8 on `test`. That
is a better prompt, not a better model: S6d's fine-tune must beat 0.5436.

**Do not read a number into the zero-shot setup.** The brief's survey of the sketch literature puts
plain CLIP near 43% top-1 on Quick, Draw!, and the gate wants 0.85 top-5. This baseline exists to
produce the floor S6d must beat and to prove the path end to end, not to clear the gate.

## Slices

Per-slice results for the keys in `slices.py` (`country_code`) and for category, and what was done about any gap.

The two keys `model-development.md` names for this stage are `country_code` and category (the
label). Both are reported by `python -m primer.drawing.bias_report` (S6g), from the per-drawing rows
of the S6c run. The rows must reproduce that run's metrics file exactly before anything is computed.
The run is v1.1 `test`, all 63,310 drawings, on GPU in bf16, under `a child's drawing of a {label}.`,
with top-5 0.5436. The figures below were scored by `evaluate` at commit `8e7bdb0`; their statistics
came from a pre-review draft of `bias_report.py` whose commit was not recorded. They were
reproduced by re-scoring from clean `9f04d06` and logging the report (with its rows file and the
file's hash) as MLflow run `f4dd9b8cb7204416aa9d86adecfc84d1` (`kind=bias`, scratch experiment):
nine countries were named under the uncorrected test. The run's `eval/` holds `bias.json` and
`rows.csv.gz`. **The figures below are S6g3's (KAN-135):** the same rows' statistics with each
label's p(1−p) estimated without bias. They were re-derived from a re-score at clean `bb15acc` that
reproduced top-5 0.5436 exactly, and on which `main`'s uncorrected code gives the nine and the
Holm p-values recorded before; only the variance changed. Logged as MLflow run
`1a83b23d1c2c48b78c6791496b784814` (`kind=bias`, scratch experiment, report commit `1642122`).

**Country: eight disparities named, so the earlier "within noise" is withdrawn.** 54 of 165
countries have at least `SMALL_SLICE` (100) drawings and are judged. Each is compared with what its
own label mix predicts, from each label's accuracy in the *other* countries, and tested with Holm's
correction at a family-wise 5%.
- **Below their label mix** (Holm p in brackets): RO −6.9 (0.035), SA −6.4 (0.0065), GB −3.2
  (4.1e-05) and **US −2.5** (1.7e-11, n=28,557).
- **Above it:** RU +4.6 (0.0037), KR +5.9 (0.0042), IN +7.0 (0.0095) and **JP +11.7** (1.3e-06).
- **Just missing:** TH +5.0 (0.051) and TW +6.8 (0.057). **TH was named before S6g3** (0.0495 under
  the uncorrected plug-in, which made its p-value slightly too small); every interval widened by at
  most 0.5%. TH is above its label mix, so this changes no rejection bar below.
- **Controlling for label mix reveals gaps rather than explaining them away.** The raw comparison
  against the other countries' rate names six (GB, US, TH, KR, IN and JP). It misses RO, SA and RU,
  and names TH, whose raw gap the label mix partly explains.
- **Why, is not measured here.** The likeliest cause is drawing style, since how people draw an
  object varies by country. The US and GB being *below* their label mix matters most: they are 52%
  of the split and the bulk of S6d's training data.
- **Mitigation, applied in S6d-2b (#80, 2026-12-03): re-sampling, then a bar.**
  - **The cap (re-sampling).** Training sampled through `capped_weights` with `max_country_share`
    0.25, so a fine-tune on a US-heavy split cannot buy US accuracy with the other countries'. It
    held: the US supplied 0.25 of the drawings trained on (about 45% of `train`), then GB 0.098
    (MLflow `c6e0226e035d47bebba65022c12aed2e`).
  - **The result: the candidate passes the bar** (MLflow `4eb3c21c77e44413a9ab32e4f803ae79`, held
    against `1a83b23d` above). Every country named below its label mix moved toward zero and was
    held: US −2.5 → −0.5 (baseline half-width 0.67), GB −3.2 → −0.8 (1.29), RO −6.9 → −2.4 (4.0),
    SA −6.4 → −4.0 (3.3). Only **SA** is still named (Holm p 0.0031), against eight before. The
    gaps above the label mix shrank too: JP +11.7 → +1.8, IN +7.0 → +1.0, KR +5.9 → +0.7,
    RU +4.6 → +1.1.
  - **The trade-off: the gaps shrank in points, not in ratio.** Top-5 rose from 0.54 to 0.92, so
    near the ceiling every absolute gap has less room, whether or not a country is treated more
    fairly. Relative disparity, a country's miss rate over the miss rate its label mix predicts,
    **did not improve**: US 1.056 → 1.067, GB 1.072 → 1.105, RO 1.151 → 1.345, SA 1.142 → 1.544.
    The bar below is in absolute points and is passed; whether it is the right bar near the
    ceiling is open for the KAN-38 owner.
  - **The bar now gates promotion** (S6i, `python -m primer.drawing.compare`): a candidate is
    promoted only on a strictly higher top-5 *and* a passing bar. The cap is a guard; this bar is
    the control. For a
    country named below its label mix (in the baseline or the candidate), reject a candidate whose
    difference falls by more than the baseline's 95% half-width (from
    `difference_low` to `difference_high` in the report, not adjusted for the number of
    countries); for one above its label mix, report the move and do not reject on it. A
    yardstick, not a test: the candidate's and baseline's differences are two noisy estimates on
    the same drawings, so S6d may tighten it. A country named below its label mix in one report
    and missing from the other's tests has no half-width to be held to (the baseline could not
    judge it, or the candidate has no row): it is `unmeasured` and fails. A baseline scored on
    other drawings or with other settings is refused, and so is a candidate's report passed as the
    baseline, unless it is a promoted baseline named by its weights hash (`--baseline-candidate`,
    S6h).
- **Read with three limits.** Drawings are treated as independent, and Quick, Draw! rows carry no
  drawer id, so a player who drew many items would make the p-values too small and this cannot be
  adjusted for. "Named" is statistical, not practical: at the US's size a gap of two or three
  points is named, so read the difference and its interval, not only the verdict (a minimum
  effect size is KAN-134). And the test is shown calibrated only as far down as it was simulated:
  with each label's p(1−p) estimated without bias (S6g3), worlds with no disparity were flagged in
  4.3% to 5.2% of cases down to an effective 2.4 outside drawings per label (the plug-in before it
  gave 18.5% there). A country below that line is flagged `thin_outside` and warned about, not
  refused (the KAN-38 owner, 2026-12-02). No judged country on v1.1 `test` is flagged: the smallest
  effective count is 98 (the US).

**Category: per-class difficulty, not a fairness gap.** All 345 categories are judged (146–227
drawings each). Top-5 runs from 0.00 to 0.996.
- **Hardest:** `garden` (0.00), `pool`, `postcard`, `beach`, `firetruck`, `pond` and `ocean`
  (0.02–0.04). These are scenes and near-synonyms the vocabulary also names.
- **Easiest:** `line`, `triangle` and `zigzag` (0.99 and above).
- **Mitigation, checked in S6d-2b:** report per-category accuracy for every candidate, and do not
  accept a gain that comes only from categories already above the median. It does not: of the 172
  categories below the baseline median (0.545), 171 improved, by +0.59 on average, against +0.18
  for the 173 at or above it. The hardest, `garden`, went from 0.00 to 0.12. **But 11 categories
  got worse**, most `squiggle` (0.94 → 0.75), then `stitches` (0.96 → 0.92) and `hexagon`
  (0.95 → 0.92); the one below-median category that did not improve is `The Great Wall of China`
  (0.156 → 0.123). This check is a reading of the two reports, not yet code that blocks.

## Mitigations and trade-offs

- **Zero-shot on sketches is weak**, and knowingly so — see above. S6d's fine-tune lifts top-5
  from 0.5436 to 0.9249 on rendered Quick, Draw!, but only to 0.5679 on children's drawings (see
  Metrics).
- **The fine-tune concentrates answers on children's drawings.** On S6c2's 1,000 Amateur Drawings,
  as published, the most common answer's share rose from 0.181 (`The Great Wall of China`) to
  0.311 (`yoga`), and distinct top-1 labels fell from 159 to 100, while the median top-1
  confidence fell (0.926 → 0.531), so the stability-rising-with-confidence signature is absent,
  which does not clear it (MLflow `6bbe8fa3` against
  `b215c5e0`). Many of those drawings are people, which the 345 labels cannot name (KAN-111). The
  vocabulary alone does not fix it: with a `person` label added, the candidate still says `yoga`
  on 22.7% of kiddraw's 770 drawings of a person, against 32.1% without (MLflow, runs tagged
  `r4-person-label`; the base model goes to 49.6% `person`), so closing KAN-111 for this
  model needs a retrain. Reported, not judged; the collapse check is report-only (the KAN-38 owner,
  2026-12-03). The S6k tuned candidate concentrates further: 0.360 (`yoga`), 86 distinct answers
  and a median top-1 confidence of 0.377 (S6k section below).
- **The prompt trades children's-drawing stability for the gate's number.** `a child's drawing of
  a {label}.` adds 4.8 top-5 points on rendered Quick, Draw!, but on S6c2's 1,000 children's
  drawings top-1 changes more often between preprocessing variants (34 / 66 / 50% against 25 / 50 /
  41%), the median top-1 confidence of an unbinarised upload is 0.93 rather than 0.10, and the
  most common answer is `The Great Wall of China` rather than `squiggle`. Kept knowingly
  (2026-11-16). A confidence near 1 from this model is not evidence the label is right.
- **Confidences are sigmoid, not softmax.** SigLIP's training loss is pairwise, so each score is
  "does this label fit", independent of the others. They do not sum to 1. Ranking is unaffected,
  which is all `drawing_top5_acc` reads, but anything that later thresholds a confidence must know
  which of the two it holds.
- **A transparent upload is composited onto white before scoring**, not flattened. `alpha_background`
  in `drawing_baseline.yaml` sets the grey level, and white is chosen to match what the model is
  measured on: the Quick, Draw! split is rendered as dark ink on white, and a photograph of a
  paper drawing is too. An upload composited onto anything else would be inverted relative to the
  split, so this is a setting that moves every confidence, not a display choice.
- **One character per drawing.** The whole image is the subject. A drawing with a child, a dog and
  a house returns one character until S6e adds detection, so the other two are silently lost.
- **The structural fields are empty**, not guessed: `body_type` stays `UNKNOWN`, which KAN-42 reads
  as "do not repose" rather than as a default branch, and `description` stays `""` rather than a
  sentence built from the label. S6e fills both from different models.
- **The vocabulary is fixed at the 345 Quick, Draw! categories.** An invented creature — which is
  what the product is *for* — can only come back as the nearest of those 345.
- **The embedding is a cache key (KAN-71), not the consistency signal.** KAN-48 measures
  consistency in DINOv2 + CLIP space. Reusing this one there would measure the encoder against
  itself.
- **That cache key is bound to the dtype it was taken at.** The tower runs in bf16 on CUDA and
  fp32 on CPU, and near a unit vector's typical component one bf16 step is 244 times the
  rounding `model.py` applies — so the same drawing analysed on a GPU and on a CPU produces two
  different `identity_key`s and two cache entries. Rounding cannot fix it: the two runs computed
  different numbers, rather than the same number with noise on top. Anything sharing a KAN-71
  cache across devices has to record which dtype the key came from.
- **The embedding is unit length in fp32, approximately so in bf16.** Measured on the real
  checkpoint, a bf16 embedding's norm is 1.0018 rather than 1.0 — the normalisation is exact in
  the arithmetic it is done in, and bf16 has eight bits of mantissa. Nothing here depends on the
  norm being exactly 1 (the ranking is a dot product of two vectors scaled the same way), but a
  consumer that assumes a unit vector should know it holds to three decimals, not to float
  precision.

## Sensitivity

Measured by `python -m primer.drawing.sensitivity` (S6f) on 2,000 `val` drawings of v1.1, on GPU in
bf16, under the shipped prompt `a child's drawing of a {label}.`. The run is MLflow
`dfaee7e263744e9e85ce939c30489128` (2026-11-16), and the full table is in the plan's Verified facts.
Each figure is the change in top-5 accuracy against the same drawings unperturbed, with a 95%
interval. Baseline top-5 on the sample is 0.518.

- **Missing strokes hurt most.** Dropping the last stroke costs 14.7 points [12.8, 16.6], and the
  last two cost 21.8 [19.6, 24.2]. A child who stops early, or a scan that loses faint lines, will
  cost far more accuracy than any change of pen.
- **Line thickness: no clear change for 1 and 5 px on this sample, and 7 px is worse.** 7 px
  costs 2.5 points [1.1, 3.8]. No equivalence margin is claimed, so this is consistent with 3 px,
  not proof that it is best. Top-1 still changes on 27–38% of drawings, so the label shown first
  is less stable than the gated number suggests.
- **The prompt is a real setting.** The shipped template beats the model card's `This is a photo of
  {label}.` by 4.3 points [2.9, 5.9], and `{label}` alone by 8.5. `a sketch of a {label}.` is
  within noise of it (-0.95 [-2.1, +0.25]).
- **The answer rests on a few regions.** In occlusion maps of 20 correctly ranked drawings, the
  three most important 32 px patches carry a median 58% of the confidence drop. The share counts
  positive drops only, and a drawing with three or fewer inked patches scores 1.0 trivially. Here
  the median drawing has 25.5 inked patches (range 12–37), so none is trivial, and no map had an
  undefined share (such a map reports `None`, is counted in `top3_share_undefined`, and is left out of the median).
- **Partial erasure is too weak to read.** The training erasure removes a median 0.5% of ink; on
  the 202 drawings that lost at least 5%, the change is -2.0 [-5.4, +1.0].
- **Uncorrected intervals.** About ten 95% intervals are reported with no multiplicity correction;
  the 7 px result is the one line-width interval that excludes zero, so treat it as suggestive
  given the uncorrected intervals.
- **Not covered here:** children's drawings, for which see S6c2's preprocessing stability, and
  training hyperparameters, which have their own section below.
- **History:** the first run (MLflow `d99d75b514934b18836e4ad94ddbc32f`, 2026-11-15) was under the
  old prompt and gave the same picture: -11.7 and -19.9 for strokes, no clear line-width change, and
  +4.3 for this prompt.

## Sensitivity to the training settings (S6k)

A grid of learning rate {3e-6, 1e-5, 3e-5} × weight decay {0, 0.01, 0.1} (the KAN-38 owner,
2026-12-04), each trial 1,000 steps of the S6d-2b settings (warm-up 50, not 100, at that length)
with the country cap fixed at 0.25, scored on the same 5,000 `val` drawings and selected on them
alone. MLflow sweep run `069489322738476c852f853f679608b0`; the full table is in the plan's
Verified facts.

- **Learning rate is the setting that matters, at 1,000 steps.** Mean `val` top-5 is 0.836, 0.890
  and 0.925 at the three rates: 8.9 points at that budget, against a 0.96-point range for the
  winner across three seeds. It is not a property of the rate alone: at 2,000 steps the tuned
  candidate (lr 3e-5) leads S6d-2b (lr 1e-5) by 1.9 points on `test` (0.9440 against 0.9249), and
  learning rate and step count largely substitute. S6d-2b ended at `val` 0.9258 (lr 1e-5, 2,000
  steps), close to the sweep's lr 3e-5 at 1,000 steps (0.9272), though on a 512-drawing `val`
  sample (standard error about 1.2 points, against 0.4 for 5,000), so that is suggestive only.
- **No clear effect of weight decay was detected in this grid, at the tested step budget.**
  0.8831, 0.8839 and 0.8840: 0.09 points, inside the seed range. wd 0.1 won among values that
  cannot be told apart (at lr 3e-5, 0.9272 against 0.9254 for wd 0.01: 0.18 points, standard error
  about 0.37 per score). Decoupled decay's direct shrinkage of the weights is small, roughly
  lr × wd × steps, about 3e-5 × 0.1 × 1,000 = 0.3%, but that does not bound its effect through the
  rest of the optimisation, so this is no evidence that weight decay cannot matter.
- **The best rate is the highest one tried,** so the grid did not find the peak. At 1,000 steps a
  higher rate may do better; at 2,000 steps, where 1e-5 already reaches a similar `val`, the gain
  from a still higher rate has not been tried.
- **On children's drawings the effect is much smaller.** By main-effect means kiddraw top-5 is
  0.5464, 0.5586 and 0.5605 at the three rates (cells 0.5459 to 0.5618): 1.4 points, which still
  exceeds the 0.46-point range of the winner's seeds (0.5618 / 0.5617 / 0.5572), while 1e-5
  against 3e-5 (0.19 points) is within it. The tuned candidate retrained at 2,000 steps scores
  0.9440 on Quick, Draw! `test` (S6d-2b: 0.9249) but 0.5713 on kiddraw [0.5522, 0.5908] (S6d-2b:
  0.5679 [0.5498, 0.5866]; 7,100 drawings, experiment `yip-drawing-scratch`, runs tagged
  `kind=s6k-kiddraw`, 26 runs; the scoring script is not in the repository, each run logs it as the
  artifact `code/r5_sweep_kiddraw.py`): within the seed range, intervals overlapping. Tuning on
  Quick, Draw! improved Quick, Draw!.
- **What else moved with it** (S6i, MLflow `a273b92eac80475fa73f2bc8b0069365`). S6i's PROMOTE is
  **against the zero-shot baseline** (`verdict.json`: baseline top-5 0.5436, `baseline_candidate`
  null). S6i was not run with `--baseline-candidate` against S6d-2b's reports, so the bias bar
  against S6d-2b is not checked, though 0.9440 is strictly higher than 0.9249.
  - The bar against the zero-shot baseline passes, with only SA named (−2.9). Gaps in points,
    zero-shot → S6d-2b → tuned: US −2.5 → −0.5 → −0.0, GB −3.2 → −0.8 → −0.6, RO −6.9 → −2.4 →
    −0.5, SA −6.4 → −4.0 → −2.9.
  - Relative disparity (miss rate over the label mix's), zero-shot → S6d-2b → tuned: US 1.056 →
    1.067 → 1.003, GB 1.072 → 1.105 → 1.102, RO 1.151 → 1.345 → 1.106, SA 1.142 → 1.544 → 1.527.
    Against zero-shot, US and RO improved and GB and SA worsened, but the ratio rises mechanically
    as the miss rate falls (the label mix's expected miss rate fell from about 0.45 to about 0.055
    as accuracy rose from 0.54 to 0.94), so GB and SA must be read with the point gaps, which both
    shrank (SA −6.4 → −2.9, GB −3.2 → −0.6). The US and RO moves are single-seed. US's, GB's and
    RO's tuned 95% intervals include zero (RO −0.0055, [−0.026, +0.015], on 452 drawings; US
    −0.0001, [−0.0038, +0.0035]; GB −0.0057, [−0.0125, +0.0011]); SA's, [−0.0464, −0.0120], is the
    one named.
  - On S6c2's children's drawings `yoga` rose to 36% of answers (S6d-2b 31%), 86 distinct answers
    against 100.
