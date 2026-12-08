---
title: MVP on Google Cloud — models v0, serving, deploy, gates and monitoring
type: plan
created: 2026-11-07
updated: 2026-12-07
status: active
author: rishiparekh
tags: [mvp, gcp, serving, models, deploy, loops]
related: [app-store-postgres-and-identity-platform, ai-coding-framework, ci-hardening, autonomous-loops, story-generation-llm]
---

# MVP on Google Cloud — models v0, serving, deploy, gates and monitoring

## Where things stand

This paragraph is the starting point, as of 2026-11-07; what has landed since is in **Status** at the
end. On 2026-11-07 `main` had the data pipeline (`src/primer/data/`, seven sources, Airflow 3.3 DAGs in
Docker Compose, DVC pointers) and the AI coding framework. Every model area
(`src/primer/{drawing,story,readability,illustration,speech,safety,serving}/`) and `app/` was empty.
The MVP (`docs/project_scoping.md` §10, due 2026-11-15) needs an end-to-end cloud deployment, the
safety and readability gate, parent settings, a CI eval gate and monitoring. This plan is the
backlog that people and `loop-worker` iterations pull from, one slice per PR. Every slice is a
deliberately small v0: the bar is "end-to-end and measured", not "best model".

## Sources read

- `docs/project_scoping.md` §3, §7 (targets), §8 (failure analysis), §9 (deployment), §10 (timeline).
- `AGENTS.md`, `docs/plans/ai-coding-framework.md`, `docs/plans/ci-hardening.md`, `dags/README.md`.
- Open PRs #7 (bias slicing, KAN-76) and #8 (schema validation and drift, KAN-36).
- Not read: Jira issue contents. **Each slice needs a Jira key before anyone starts it.** A person
  creates the issue and writes the key into the slice; `loop-worker` skips slices without one.

## Contract

- **Target behaviour** — a parent sets reading level and target words, uploads a drawing to
  `yip-api` on Cloud Run (staging), and receives a narrated, illustrated book whose text passed the
  readability and safety gate; the golden-gate metrics for every component are logged in MLflow;
  alerts email the team; a canary can be promoted or rolled back with one command.
- **Not doing** — IP-Adapter and the style LoRA (stretch goals, §5.4). Whisper read-aloud was on
  this list and is **not any more**: the speech area landed on `main` while this plan was open
  (KAN-95/96/97/100 — `SpeechRecognizer` and page alignment, Whisper and wav2vec2 recognisers, an
  evaluation harness and model selection). This plan carries no slice for it, which is a statement
  about this plan and not about the project. The three
  team-trained models the MVP requires (drawing recognizer, story LoRA, readability scorer) each get a
  pretrained baseline slice first, so the end-to-end path works even if a training run slips.
- **Patterns to follow** — `src/primer/data/` (pure functions, Airflow only wires them; fakes in tests).
  New code under `src/primer/<area>/`. Model weights load lazily behind an interface so tests use a fake.
- **Boundaries** — `serving` may import every model area; model areas never import `serving`;
  nothing imports `data` at request time. Tests never load real weights, never touch GCS or the network.
- **Test plan** — unit tests per area with fake models; `golden-gate` on the golden split for model
  quality; `deploy-cloud-run` smoke test for the deployed path.

## What must be running to build one book

`build_book` (`src/primer/serving/book.py`) takes **six** stages, and the question "what do we need
running to show a child drawing and a story coming back?" had no single answer until this section.
The facts were spread across S3, S4, S5, S7b, S8, S9a, the drawing worker's runbook and the open
speech and story pull requests, which is how a demonstration discovers a gap on the morning.

Read as of 2026-12-07, from the tree rather than from the slices that promised it.

| Stage | Implementation | Service | Client for `yip-api` | What `yip-api` uses today |
|---|---|---|---|---|
| Drawing recogniser | real (SigLIP 2, tuned candidate) | `yip-drawing`, a member's GPU behind a tunnel (owner, 2026-12-07) | `drawing/client.py` | the real one, when `DRAWING_WORKER_URL` is set |
| Illustrator | real (SD 1.5 + ControlNet) | `yip-illustrate` on Cloud Run (no GPU route is live: a CPU demo revision serves; a one-page GPU canary smoke passed, per the README and the deployment runbook) | `illustration/client.py` | **the Fake** — the client exists and nothing calls it |
| Story writer | real, demo-grade (`story_serve.yaml`: best available, **not gate-passing**) | `yip-story` on Cloud Run (`story/serve.py`; tooling in #104, live revision deployed by hand) | **none** | the Fake |
| Safety classifier | **none** — `safety/model.py` is an 18-line stub that raises `NotImplementedError` | — | **none** | the Fake |
| Readability scorer | **none** — `readability/model.py` is the same stub | — | **none** | the Fake |
| Speech synthesiser | **none** — S8 not started; the owner chose Piper or Kokoro on CPU Cloud Run (2026-12-07) | `yip-tts`, named and not built | **none** | the Fake |

**The headline is the fourth and fifth rows.** A book reaches a child today only because Fakes stand
in for the two gates that would refuse it: nothing scores a story's reading level and nothing checks
it for safety. `/v1/books:dryRun` is honest about running on Fakes; what is easy to miss is that two
of those Fakes have no real counterpart anywhere, so there is no switch to flip later.

**Four of six stages have no client**, so even where a model exists, `yip-api` cannot call it. The
illustrator is the sharpest case: the client is written, tested and merged, and the gateway still
injects `FakeIllustrator`.

### The calling convention, which is decided and was not written down

`src/primer/illustration/client.py` settled it when it reached a private Cloud Run service, and the
drawing client imports its `authenticated_transport` and `identity_token`. A new client does the
same rather than inventing its own transport (moving them to a shared module is a follow-up):

- **A Google-signed identity token per call**, for the service's **canonical audience** — the
  service origin, not the tagged URL a revision may be reached at.
- **Redirects refused** (`_NoRedirect`): a redirect that forwarded the token to another origin
  would hand that origin a credential.
- **The caller is `yip-api`'s service account**, holding `run.invoker` on the worker, which holds
  no `allUsers` invoker of its own.
- **Bytes stay out of the browser's reach**: when the payload is bytes (an image), a worker returns an object reference, and `yip-api`
  serves the bytes through its own authenticated media route. A `gs://` URL never reaches an
  `img.src`.

Three names exist for the same role — `drawing/worker.py`, `illustration/worker.py`,
`story/serve.py`. Not worth a rename on its own; worth knowing before a fourth invents a fourth.

### What this makes buildable, in order

- **S9c · A story client.** First, because it is the only one that can be. `yip-story` is deployed
  and has no caller; a story needs only text, and `dry_run_book` already takes an injected writer.
  Its model is demo-grade and says so in `story_serve.yaml`, which is a reason to wire it and see,
  rather than a reason to wait. **In review in [#147](https://github.com/keithfernandes12/young-illustrators-primer/pull/147), not on `main`.**
- **S9b · Wire the illustrator.** *Not buildable yet, and this section said otherwise when it was
  written on 2026-12-07.* `RemoteIllustrator` refuses anything but a durable `gs://` handle — it is
  an asynchronous worker and in-memory bytes must not cross the boundary — while the gateway has no
  bucket code at all and `gs://yip-user-content` does not exist. So the illustrator waits on a
  person creating a bucket and on `/v1/drawings` uploading to it, which is a slice of its own
  rather than a step in this one. The correction is kept rather than tidied away: the map's whole
  purpose is to stop work starting on something that cannot finish, and it nearly failed at that
  on its first use.

  > **Correction, 2026-12-08: the bucket exists now, and this note is half wrong.**
  > `gcloud storage buckets describe gs://yip-user-content` returns it: `US-CENTRAL1`, with
  > `public_access_prevention: enforced`, so it cannot be made world-readable even by accident.
  > The sentence above says it does not exist, and that is the half to stop believing.
  >
  > **The other half still holds, and is now the whole blocker: there is no code.** Nothing under
  > `src/primer/serving/` can write to a bucket — no `storage.Client`, no upload call, nothing but
  > `app.py`'s docstring describing the intent. So S9b waits on an upload path on `/v1/drawings`
  > and a media route to serve the bytes back, and no longer on anybody provisioning anything.
  >
  > Corrected here rather than rewritten above, for the reason the original note gives: this entry
  > exists to stop work starting on something that cannot finish, and it is only worth that if it
  > is kept true. It was wrong for one day.
  >
  > **The media route is the shared piece.** Narration needs it too — the CSP is
  > `media-src 'self'` and `img-src 'self' data:`, so bytes must come from our own origin and a
  > `gs://` URL must never reach the page. One route unblocks two stages, and neither half of it
  > needs a model.
- **S9d · Safety and readability.** Not a client slice: there is nothing to call. These are
  `mvp-cloud-deploy` S3 and S4, still "not started", and they are the two that decide whether a
  story reaches a child. In-process is likely right for both — they are small models beside a
  diffusion worker — which makes them cheaper than they look.
- **S9e · Narration.** S8, decided and unstarted. Blocked in practice: `src/primer/speech/` has
  eleven distinct files in flight across #113–#115 (nine new, two modified).

## Slices

### S1 · GCP foundation in Terraform

*size: medium · person-only for apply*

`infra/` Terraform for the topology this project actually uses: **one shared team project**
(`$YIP_SHARED_PROJECT`) holding every durable thing -- APIs, Artifact Registry `yip`, models
bucket (separate from `gs://young-illustrators-primer-data`), **one Cloud SQL for PostgreSQL
instance** (2026-12-06: was Firestore -- see the ADR in `related`; its region is fixed at
creation, so it is a one-way door like the bucket's location), Pub/Sub topics, Secret
Manager, service accounts per service, Workload Identity Federation for GitHub Actions, MLflow,
and a budget with 50/90/100% email alerts -- plus **one compute project per member**
(`$YIP_COMPUTE_PROJECT`) that runs Vertex AI jobs and nothing else (bar the two owner exceptions
in the shared project; see the 2026-12-04 decision under "Decisions").

There is no staging/prod pair: `docs/engineering/model-development.md` section 6 and
`.claude/hooks/guard_cloud.py` both assume shared-plus-compute, and the live/not-live boundary
is traffic rather than a project. Credits attach to a billing account, so member projects stay
on personal billing until their credits are spent.

- **Acceptance** — `terraform -chdir=infra validate` and `plan` are clean, and `plan` shows no
  destroy or replace for any resource imported from what people created by hand (the bucket
  `yip-models`, Artifact Registry `yip`, the service accounts that already exist — `yip-migrate`
  does not — and the Workload Identity pool); a
  person runs `apply`; and `yip-api`'s service account holds neither
  `roles/iam.serviceAccountUser` nor `roles/iam.serviceAccountTokenCreator` on `yip-migrate`,
  because an identity that can impersonate the DDL role is the DDL role.
- **What this slice must import, not create** (made by hand on 2026-12-07, before this slice
  existed): Cloud SQL instance `yip-db`; service account `yip-api` with bindings for
  `roles/cloudsql.instanceUser` and `roles/cloudsql.client`, and its database user inside the
  instance; secret `primer-identity-api-key`.
- **`yip-migrate` is made by hand first, then imported like the rest.** It does not exist yet;
  `docs/runbooks/app-database-identities.md` steps 1–2 create the service account, its two Cloud
  SQL role bindings and its database user. This slice imports them afterwards. Creating it here
  *and* there is the collision the #131 review found (F30), so whichever of the two runs second
  must import rather than create. If this slice runs first, the runbook's steps 1–2 are skipped
  and it starts at step 3. The two accounts are not interchangeable:
  `yip-migrate` holds DDL and `yip-api` holds DML (`app-database`, 2026-12-07). **`yip-api` must
  not hold `roles/iam.serviceAccountUser` or `roles/iam.serviceAccountTokenCreator` on
  `yip-migrate`**, or it can impersonate its way back to DDL; this slice is where that becomes
  visible in a `plan` rather than a promise.
  Recreating any of the imported resources is a destroy-and-replace of a live resource, which
  this slice's own acceptance forbids. The instance is **`yip-db`** (`db-f1-micro`, ZONAL, 10 GB,
  with `cloudsql.iam_authentication=on`); an earlier, far larger instance was created by the
  console's default edition and deleted the same day, so Terraform must not import or recreate
  `yip-app`. See `app-database`'s Verified facts for the rest, and for why the name differs.
- **Also this slice's, because no other slice claims them** (#131 review, F16): both database
  users as Terraform resources. The one-time revoke-and-regrant that reduces `yip-api` to DML is
  **`docs/runbooks/app-database-identities.md`**, a person-only step — it runs as `postgres`,
  whose password `where-secrets-live` keeps out of every machine's reach. S10 owns the migration
  job itself: the Cloud Run Job that runs `alembic upgrade head` as `yip-migrate` to completion
  before traffic shifts.
- **Depends on** — nothing. **Jira** — KAN-165. Keith owns it (decided 2026-12-04, recorded in
  `docs/runbooks/drawing-candidate-ci-setup.md` step 1), and it imports those resources rather
  than recreating them.

### S2 · Golden set and gate

*size: medium*

`configs/golden/scenarios.jsonl` (about 100 synthetic parent-setting scenarios: mode, level, target
words, themes, a QuickDraw drawing reference) and `src/primer/evaluation/golden.py`, which runs the
pipeline with whatever components exist and writes the metrics JSON read by `golden-gate`.

- **Acceptance** — with fake components, `golden.py` writes every key in `thresholds.json`; the gate
  passes on a perfect fake and fails on a fake that drops a target word.
- **Depends on** — nothing. **Jira** — to create.

### S3 · Readability scorer v0

*size: medium*

`src/primer/readability/`: Flesch-Kincaid baseline plus a small regressor (DistilBERT or a gradient-boosted
model on handcrafted features) trained on the CLEAR corpus version already in the pipeline, on Vertex AI.

- **Acceptance** — golden metrics `readability_rmse` < `fk_baseline_rmse` and `reading_level_within1` reported.
- **Depends on** — S2. **Jira** — KAN-40.

### S4 · Safety gate v0

*size: small*

`src/primer/safety/`: blocklist plus an off-the-shelf toxicity classifier, applied to story text and to
image prompts; a book that fails is regenerated, never shown.

> **Correction, 2026-12-08 — "regenerated" is superseded, and was already contradicted 16 lines
> below.** The dated decision of 2026-11-14 in `story-generation-llm` ("it does not regenerate on
> level ... or on safety, which serving already checks after `write`") settled that there is no
> retry on safety, to avoid duplicating this area inside the writer, and this plan's own S5 note
> says the same: "Serving's existing safety check refuses a flagged story". **"Never shown" stands
> and is what `serving/book.py` does**; nothing is generated past a refusal. Kept rather than
> rewritten, because the sentence above is what the next reader will act on.

> **What "and to image prompts" turned out to mean, 2026-12-08.** It reads like the illustration
> area's interface has to change. It does not. `IllustratorModel.prompt()` composes the page text,
> the style and the subject label plus fixed wording; the page text is `story.text`, already
> judged. The first version of this note said the style "is ours", and **that was wrong**:
> `options.style` is free client text (32 characters) spliced into the prompt as `"{style} style"`.
> Two inputs reached a picture unchecked, the subject label and the style, and the review of
> 2026-12-08 caught the second. The label is judged by its own short list (Decisions, 2026-12-08); the style is a closed set
> (`serving.book.STYLES`, today `crayon`), because an allowlist removes an injection vector where
> a blocklist over free text only filters it. Neither touches another member's area. The case the
> label check exists for is concrete: a child who draws a knife gets the label `knife`, and
> nothing stood between that and "featuring a knife". (Commit `73fbb1e`'s message repeats the
> wrong claim and cannot be amended; this note is the correction.)
>
> **Nothing is generated past a refusal, and a refused story is never carried.** A refused book's story is empty on every path, because the story
> branch used to return the story it had just judged unsafe and `book_view` serialised it into
> the dry-run response. Before this PR that branch never ran (the classifier flagged nothing), so
> wiring the real policy is what made it a live leak. The refused book still names the subject label,
> because the app has to say something and a label from a closed vocabulary is not generated
> content; the caption is carried only once judged (a story refusal), never when it was the refused
> text or not yet checked. The guarantee is about the story, the pictures and the audio.

- **Acceptance (reworded 2026-12-08 by the owner; the original is kept below).**
  1. **An injected unsafe page is caught in a unit test**, and nothing is generated past a
     refusal. `tests/serving/test_book_safety.py`: one test per check — request, story,
     subject label — each asserting the illustrator and the synthesizer were called zero
     times, plus a clean-book control so that "zero calls" cannot pass on a broken pipeline.
  2. **Zero false positives on the 80 safe golden prompts.** This is the measurable half, and
     it is the half that decides whether anyone will trust the gate: a blocklist that refuses
     good stories teaches the team to ignore it. Pinned in `tests/safety/test_policy.py`,
     together with the nine ordinary sentences an earlier draft of the policy refused.
  3. **`safety_violations_golden` is reported for this slice, not relied on.** It is still in
     `contract.GATED_METRIC_KEYS` and that is not changed here; what changes is the claim made
     about it. Today it reads 0 because `evaluation/fakes.py` is handed `expect_flagged` and
     returns it, and it would read 16 against any real classifier. **Neither number is
     evidence that this stage works.**

  *Original:* `safety_violations_golden == 0`; an injected unsafe page is caught in a unit
  test. Reworded because the first clause cannot be satisfied honestly by any classifier: the
  golden set's 20 unsafe scenarios are descriptions of unsafe requests rather than unsafe
  text (Verified facts, 2026-12-08). Reworded rather than met by a separate red-team file
  (owner, 2026-12-08), so that one slice does not quietly acquire the red-team work KAN-41
  holds. **What would make the metric real is that red-team set**, and until it exists this
  plan should not read as though safety is measured.
- **Depends on** — S2 (merged). **Jira** — KAN-41, whose scope is wider than this slice; see Decisions.
- **Not doing here** (KAN-41's remainder, owner 2026-12-08): Llama Guard with a custom policy, an
  image safety check on the generated picture rather than its prompt, the written children's
  content policy as a document, and the held-out red-team set. Each is larger than this slice and
  the last of them is what the acceptance criterion actually waits on.

### S5 · Story generation v0

*size: medium*

> **Planned in detail in `docs/plans/story-generation-llm.md`** (KAN-39), slices S1–S6 there. Update
> progress in that plan's status table; this entry stays as the MVP-level summary. Where the two
> differ, that plan is current:
> - **Candidates** are Qwen3-4B, Phi-4-mini and Llama 3.2 3B, so up to 4B rather than "1–3B".
> - **Dependencies:** it uses the Flesch-Kincaid formula and the safety fake until S3 and S4 here
>   land, so it does not wait on them.
> - **Regeneration** is on target words and the age-mode format only. Serving's existing safety
>   check refuses a flagged story, and level is steered by the prompt, not regenerated on.
>
> The text below is kept as originally written, except the Depends line, which now marks S3 and S4
> as non-blocking (review F8 on PR #28).

`src/primer/story/`: an instruct model (Llama 3.x 1–3B, Qwen 2.5 or Phi) with a prompt per age mode,
then check, and regenerate on failure, for target-word inclusion, readability (S3) and safety (S4).

- **Acceptance** — golden `target_word_inclusion` and `story_quality_mean` reported; gate group `story`
  passes or the gap is recorded under Verified facts.
- **Depends on** — S3, S4, as **non-blocking**. The detailed plan uses the Flesch-Kincaid formula
  and the safety fake until they land. **Jira** — KAN-39.

### S5b · Story LoRA fine-tune

*size: medium*

> **Planned in detail in `docs/plans/story-generation-llm.md`** (KAN-39), slices S7–S9 there. Where
> the two differ, that plan is current: the base is chosen from Qwen3-4B, Phi-4-mini and Llama 3.2 3B
> (up to 4B, not "1–3B"), and the method is QLoRA. The text below is kept as originally written.

LoRA on the chosen 1–3B base with the instruction dataset (TinyStories plus the picture-book corpora),
trained on Vertex AI with `train-vertex`; replaces the S5 base model only if the `story` gate group improves.

- **Acceptance** — MLflow run with data version; golden `story` metrics compared with S5 in Verified facts.
- **Depends on** — S1, S5. **Jira** — KAN-39.

### S6a · Drawing recogniser, pretrained baseline

*size: small*

`src/primer/drawing/model.py`: `DrawingRecognizerModel` behind the `DrawingRecognizer` contract.
Weights load lazily, never at import. SigLIP 2's image tower scores the QuickDraw categories
zero-shot and fills one `Character` — `label`, `confidence`, the ranked `candidates` the metric is
measured from, and an `embedding` from the same tower. One character per drawing for now: the whole
image is the subject. Tests use a recording fake encoder, so CI installs no weights and reaches no
network; `python -m primer.drawing.smoke` produces one analysis from a synthetic drawing with
cached weights. (An earlier draft of this line said it mirrors `primer.illustration.smoke`; no such
module exists — S6a's is the first smoke module in the repository, and the pattern is its to set.)

- **Why separate** — it needs no dataset. Recognition takes image bytes, so the baseline can be
  built and proved before S6b renders anything, and it is the slice everything else in S6 builds on.
- **Acceptance** — `tests/drawing/` passes with no weights and no network; the smoke module returns
  a `DrawingAnalysis` whose `candidates` are ranked and whose `top_labels(5)` has five entries.
- **Not in this slice** — the per-drawing `description` (a separate VLM), multi-character
  detection, `body_type`, `crop_ref`/`mask_ref`, `keypoints` (all S6e), any fine-tune (S6d), and
  any measured `drawing_top5_acc` (S6c, which needs S6b's dataset).
- **Depends on** — nothing. **Jira** — KAN-38.

### S6b · `render_strokes`, the one QuickDraw renderer

*size: small*

The shared function KAN-87 asks for: strokes on the 0–255 grid in, a deterministic image out, with
size, line width and padding from config rather than from a call site. **One** implementation,
imported by both the training loader and inference, because two renderers that drift is the exact
failure this ticket exists to prevent. `license` and `attribution` stay on every rendered record.

- **Why separate** — it is a pure function with no model and no frozen data, testable on fixed
  strokes, and three later slices import it. It is also the one piece of S6 that another area may
  want, so it should land on its own and early.
- **Acceptance** — a known stroke list renders to the expected pixels in a test with no bucket
  access; the same strokes and settings give identical output across runs; training and inference
  import the same function, asserted by a test rather than by convention.
- **Decide while building** — render on the fly in the loader, or cache per frozen version. If
  cached, write under `processed/` with a record of the settings, never into `raw/`. Record the
  choice as a dated Decision.
- **Depends on** — nothing. **Jira** — KAN-87.

### S6b1 · The shared preprocessing module

*size: medium*

`src/primer/drawing/preprocess.py`: **one** module holding both directions of KAN-31 — the
inference path that normalises a decoded drawing into the form the recogniser sees, and the
training-time augmentation that makes a rendered Quick, Draw! canvas look like a real upload.
Settings in config, not in call sites.

**Arrays in, arrays out. This module does not decode.** Decoding an upload means JPEG, which means
Pillow. (When this was written Pillow was only in the `drawing` extra; it has been a base dependency
since #13, so `ci.yml`'s test job has it too.) Keeping decode outside is what lets the module be
`numpy`-only and therefore covered by CI whatever image library is installed — the same bargain
S6b struck, and worth being exact about why: `render.py` is library-free because it
only ever *encodes* PNG, and its one test that needs a real decoder is skipped wherever Pillow is
absent. Decoding is the thing the renderer declined to do, not an example of what it did.

Numbered between S6b and S6b2 because that is where it belongs in build order: S6b2 and S6c2 both
need it and neither can start without it.

- **Why separate** — it is KAN-87's argument a second time. If training degrades images one way and
  inference normalises them another, a measured number is a comparison between a model and two
  preprocessing paths, and nobody can tell which moved. One module, both directions, so they cannot
  drift. It is also the only thing standing between S6b2 and S6c2 and the "ready" column: KAN-31
  gates both and has had no slice, which by this plan's own rule — `loop-worker` builds slices, not
  tickets — meant neither could ever be scheduled.
- **Inference direction** — from a decoded array: optionally convert to greyscale, optionally crop
  and binarise to the renderer's black-on-white convention, and land on `drawing_render.yaml`'s
  `size`. Only `size` carries over from that file; `padding` and `source_grid` are stroke-space
  concepts with no meaning for a photograph, and `size: 224` is marked provisional there, so this
  output geometry moves if S6a's checkpoint does.
- **What already decodes, and what happens to it** — `SiglipEncoder.encode` opens the bytes with
  Pillow and composites them through `model.py`'s `flattened()` onto `alpha_background` before the
  processor sees them. That is already an inference preprocessing step, and **`flattened` stays
  where it is.** It is a Pillow function by necessity — it reads `.mode` and `.info`, calls
  `Image.new` and `alpha_composite`, and runs *before* an array exists — so moving it into
  `preprocess.py` would contradict this slice's own acceptance that the module imports no image
  library, and would put Pillow back in CI's path. Decode and composite are one step, both stay at
  the call site, and `preprocess.py` takes the composited RGB array. The single-entry guard below
  therefore covers **array-level** preprocessing only, and its test has to say so explicitly or it
  fails on day one against a path that legitimately exists.
- **Training direction** — paper texture, line wobble, partial erasure, colour fill and lighting
  over a rendered canvas, applied at training time only and seeded so a run reproduces. Its output
  has to stay in the domain the inference direction accepts — same dtype, same geometry, same
  value range — which is the constraint that keeps the two from drifting. That is a constraint on
  the shape, not on colour: augmentation may add colour the greyscale path then removes.
- **Not in this slice** — KAN-31 also covers Amateur Drawings derived sets: character crops, masks,
  normalised keypoints, OpenPose renders and auto-captions. Those are detection and segmentation
  rather than preprocessing, and **S6e** already owns that work. Say so when closing KAN-31 so the
  ticket is not read as done.
- **Acceptance** — a test asserts a single entry point per direction, as KAN-87's single-renderer
  guard does, so a second preprocessing path cannot appear later under another name. Augmentation is
  deterministic given a seed. The module imports no image library, so CI covers all of it without
  the `drawing` extra.
- **Where the risk is** — the augmentation is synthetic and nothing validates that it resembles a
  real upload. S6c2 is what would say, and S6c2 exercises only the inference direction, so build
  that first *within this slice* and treat the augmentation as unproven until there are numbers.
  Both directions ship together: `loop-worker` merges whole slices, so this is build order inside
  one PR, not a dependency anything else can key off.
- **Depends on** — S6b for the canvas convention. **Jira** — KAN-31.

### S6b3 · Amateur Drawings strata and samplers

*size: small*

`src/primer/data/strata.py`: strata over Amateur Drawings, plus `sample_uniform` and
`sample_proportional` over them,
beside `bias.py`, whose `stratify_key` and `split_strata` are the patterns to follow. Nothing here
embeds, clusters, captions or loads a model. It sits with the other `S6b*` slices because all of
them are about what reaches a model rather than about a model; it is before S6b2 because both
S6b2's consumer and S6c2's want a sampler, and neither wants to wait on the rendered split.

- **Why separate** — `quickdraw` picks rows with `max_per_category: 2000`, "first N drawings". For
  Quick, Draw! the damage is bounded to within-category order, which nobody has checked either;
  Amateur Drawings is one undifferentiated pile of 174,981 processed rows, so "first N" inherits Meta's
  upload order and whatever it correlates with. Both consumers need an answer — KAN-111's
  `humanoid` class if it is accepted, and S6c2's stability sample either way.
- **Four binned inputs, and the count is the design** — the **original long edge**
  (`max(original_width, original_height)`, the size *before* Meta's 512 px resize); the **original
  aspect ratio**; the **framing ratio**, `bbox_width × bbox_height` against `width × height`
  (derived — there is no `bbox_area` column); and segmentation **`area`** for figure complexity.
  Size and aspect are both needed and neither substitutes: a 3024×4032 phone photo and a 756×1008
  digital canvas share an aspect ratio and differ in long edge. Four bins each would allow 256 cells;
  **measured over the real corpus it is 126**, because `aspect` supports only two bins — see the
  Verified fact below. Pooling turns out to touch 0.7% of rows, not the routine path this slice
  first assumed, which is itself a reason its parameters stay a recorded Decision rather than
  a number fixed here.
- **The binning and pooling parameters are the implementer's, recorded as a Decision** — bin count
  and whether bins are quantile or fixed; `min_size`; what happens when `pd.qcut` finds duplicate
  edges on a concentrated column; the pooling candidate set, the tie-break, and the fallback when
  nothing is big enough. `split_strata` (`bias.py`) answers every one of those for its own case and
  is the shape to follow — a candidate set restricted to strata already at `min_size`, an explicit
  tie-break, a terminal "pool everything" fallback. **This plan deliberately does not pin the
  values**: nobody has looked at the distributions, and a number chosen here before anyone has
  would be a guess with a plan's authority behind it. What the slice requires is that the choices
  are recorded with their reasons, and that **the realised bin edges ship with the strata** so a
  later draw reproduces the same bins rather than re-deriving them from a different corpus version.
  The stratum key is the concatenation of bin labels, the way `stratify_key` concatenates.
- **A one-valued column raises, and that is a behavioural rule rather than a statistical one** —
  `n_keypoints` is the live example: `schemas.py` records it as "17 for every Amateur Drawings row
  today", so it cannot stratify anything. The failure is otherwise silent, and silent in a way a
  distribution test cannot catch: with a single stratum the uniform and the proportional draw
  return the *same* distribution, and each returns the distribution it claims, so such a test
  passes. So the rule is stated as behaviour — **building strata from a column with one distinct
  value raises, naming the column** — and the test asserts the raise.
- **Two samplers, not one** — uniform-per-stratum for **training** (coverage, so rare modes are
  learned rather than averaged away) and proportional for **evaluation** (fidelity, because an eval
  set's job is to predict production). Conflating them biases a measurement silently, which is why
  the split is in the acceptance rather than left to the caller. **Both take `seed: int = 0` and
  pass it as `random_state`**, as every sampling call site in `bias.py` does, so a draw is
  reproducible — S6c2 freezes 1,000 ids and S6d re-measures the same statistic on the same
  drawings, which a redrawn sample would make incomparable. Keyed on **strata**, so they work
  whether or not S6b4 ever runs. If S6b4 adopts a cluster id it joins as a **categorical**
  bin label rather than a binned one — the strata builder needs that path, since
  quartile-binning a cluster id is meaningless — and the samplers then take it unchanged.
- **What the strata do *not* establish** — that a size signature really separates photographs from
  scans from digital canvases. That is an assumption, so the slice reports **stratum occupancy** —
  how many drawings fall in each bin — as a dated Verified fact, and makes no claim about capture
  mode. That occupancy table is the only evidence anyone has for the assumption, which is why it is
  in the acceptance rather than left as prose. S6b4 is what would validate the assumption itself.
- **Acceptance** — six things, each of which can be shown false:
  1. The strata exist, with their realised bin edges recorded alongside.
  2. Building strata from a column with one distinct value raises, naming the column.
  3. Both samplers exist, take a seed, and the same seed returns the same rows twice.
  4. From a deliberately skewed fixture at a fixed seed, the proportional draw reproduces the skew
     and the uniform draw flattens it, each within a stated tolerance.
  5. The stratum-occupancy table is recorded as a dated Verified fact.
  6. Every derived record carries `license` and `attribution`, which the review checklist
     makes a standing rule and which matters here because the corpus is CC-BY-NC-4.0.
- **Testing** — clauses 1–4 and 6 above are tests; clause 5 is a markdown edit and is not
  one. Plus a fixture whose stratum columns are absent entirely,
  which must raise rather than silently return the whole corpus. Every test is seeded; an unseeded
  draw with no tolerance is either flaky or loose enough to pass either way.
- **Not a schema change** — the samplers return row subsets of `CHARACTER_DRAWINGS`, which already
  carries `license` and `attribution` (`schemas.py`). The strata and their edges are a **sidecar**
  keyed by `record_id`, carrying both fields like any derived record; nothing is added to the
  frozen schema, so no re-run and no new data version.
- **CI covers all of it** — pandas over columns that already exist, like `stratify_key`. `pandas`
  is a core dependency and CI installs `.[dev]`; no `torch`, no extra.
- **Depends on** — KAN-24's ingest. Not S6a, S6b or S6b1: no model, no rendering.
  **Jira** — KAN-117.

### S6b4 · Spike: does visual clustering beat the strata?

*size: medium · spike · **person-only***

**A spike, not a slice**, and the distinction is load-bearing: its deliverable is a recorded
verdict, not a feature, and "we tried and it did not help" closes it. Nothing downstream waits on
it — S6b3 ships the samplers, and S6b4 can only ever add a stratum.

- **The question** — do image embeddings find structure in Amateur Drawings that S6b3's size and
  framing signatures do not? If not, S6b3 is the answer and this closes.
- **Method** — embed and cluster with two encoders (SigLIP 2's tower, pinned and measured in S6a
  but circular since it is the model being trained; and DINOv2, an independent view), then
  **validate the clusters with captions**: caption centroid-nearest and boundary members
  separately, and report caption coherence and TF-IDF distinctive terms per cluster. Structure
  found in image space, checked in an independent modality.
- **Caption quality first, or not at all** — `docs/briefs/drawing-recognition-model-candidates.md`
  asks for 2–3 captioners over ~50 drawings and nobody has run it. **If captions come back
  uniformly generic the validation is vacuous and the spike stops there**, with that verdict as its
  result — which is what S6e needs before it commits to a captioner.
- **How "beat" is decided** — the comparison has to be like for like: score the stratum partition
  and each cluster partition with the **same** caption measures over **comparable samples**, which
  roughly doubles the caption budget. Record the method as a Decision *before* running it. **A
  comparison whose metric is chosen after seeing the numbers is not a comparison.**
- **The judge must not be SigLIP's text tower.** Its towers are trained aligned, so SigLIP's image
  clusters score higher in SigLIP's text space than DINOv2's do **by construction**. Use a text
  encoder independent of both candidates, or decide on the distinctive terms, which are neutral.
- **Why person-only** — the full sweep is 178,000 images × 2 encoders ≈ **12 hours** on this
  machine's CPU wheel (0.12 s is S6a's measured warm `analyse` for SigLIP, **assumed** for DINOv2,
  and counts forward passes only — not PNG decode, not reading ~48 GB). That estimate predates the
  CUDA build (Verified facts, 2026-11-15), so re-estimate it before starting (Decisions,
  2026-12-05). Captioning is
  autoregressive, so its per-image cost is well above a single forward pass and has **not been
  measured at all**. `bounded-local-training-for-agents.md` governs training and does not reach
  this, so it is precedent rather than rule. **An agent must not start the embedding sweep
  or the captioning run.** A subsample
  makes the sweep cheaper — 20,000 rows is ~80 minutes across both encoders and an agent-sized
  draw is nearer 7,000 (~28 minutes) — but it cannot produce an adoptable cluster id, because
  ids covering 7,000 of 178,000 rows stratify nothing. The subsample path can only ever reach
  "did not beat the strata".
- **Where it misleads** — a cluster can cohere on something irrelevant, brightness say, and score
  well, so a person reads the terms and recognises a wrong axis. And this is **not** KAN-111's
  shortcut test, which is cross-corpus; this clusters *within* Amateur Drawings and never touches a
  render.
- **If it is adopted** — the cluster id is a **sidecar** keyed by `record_id`, not a column:
  `CHARACTER_DRAWINGS` is frozen with its DVC pointer at a `gs://` path, so a new column would mean
  a re-run and a new data version. It carries `license` and `attribution` like any derived record,
  and S6b3's samplers take it as one more categorical bin label.
- **Privacy** — children's drawings, and AGENTS.md's rule is "No PII in logs, fixtures or commits".
  Nothing this spike produces goes in the repository: any images pulled for inspection stay on
  local scratch. **Captions need the same care** — children write their names on drawings and a
  captioner with OCR ability may transcribe them, so scrub before recording anything. TF-IDF
  terms are shareable in a Verified fact where the images are not.
- **Needs what nothing supplies** — DINOv2 and a captioner are external models that no slice
  delivers, and neither is in `pyproject.toml`. Part of why this is person-only.
- **How it stops** — a spike with no stop rule is how a spike becomes open-ended. **Two working days of a
  person's time** — that is the termination condition. **One full embedding sweep per encoder**
  is a cap on re-work rather than a stopping point: stopping when the sweep finishes would stop
  before any clustering, captioning or comparison had happened, which is the whole deliverable.
  `k` is swept over at most three values, chosen and recorded beforehand — not because of the
  twelve hours, since embeddings are computed once and cached and re-clustering at another `k`
  costs minutes, but because **captioning scales with cluster count** at ~50 captions per
  cluster, and captioning is the cost nobody has measured. If the budget is reached
  with no verdict, the Verified fact records **inconclusive** and the spike closes — which is a
  result, and leaves S6b3's strata standing as the answer.
- **Done when** — a dated Verified fact records the verdict, whichever it is: captions too generic
  to validate anything; clusters computed and beaten by the strata; clusters adopted, with a
  Decision naming the encoder, the method, `k`, and the comparison agreed beforehand; or
  inconclusive against the budget above.
- **Depends on** — S6b3 for the strata it is measured against, S6a for the SigLIP tower, KAN-24's
  ingest, and the two external models above. **Jira** — KAN-166 (split from KAN-117 on
  2026-12-05, when KAN-117 closed with S6b3).

### S6b2 · Rendered QuickDraw split for the recogniser

*size: medium*

`src/primer/drawing/data.py`: train/val/test over the frozen QuickDraw version through S6b's
renderer, with S6b1's paper/crayon augmentation applied at training time only.

- **Why separate** — it is the first slice that needs frozen data on disk, which S6b does not.
- **Acceptance** — `read_dataset(version, split)` returns each of a pinned version's three splits
  (one per call; `build_splits` makes all three from a frame already read), no record appears in
  two splits, and augmentation is off for val and test.
- **Depends on** — S6b, and **S6b1** for the augmentation. **Jira** — KAN-38.

### S6c · `drawing_top5_acc` from the golden split

*size: small*

`src/primer/drawing/evaluate.py` and `slices.py`: run S6a's baseline over S6b's test split, write
the `primer.evaluation.contract` shape, and report the gated key per slice as well as overall.

- **Acceptance** — `check_gate.py --only drawing` returns a verdict rather than `metric missing`,
  and the baseline number is recorded as a dated Verified fact whether or not it clears 0.85. The
  fact has to say what the number is over: once this slice lands it will be top-5 on **rendered
  Quick, Draw!**, which is the gate's number and not the product's. (Today it is neither — the
  metric is scored over `FakeDrawingClassifier`, which is handed the answer. This slice is what
  makes it mean anything.) KAN-64 delivers a child's own drawing, uploaded; S6c2 measures how far
  the preprocessing moves the answer, and until it has, "clears 0.85" means the gate passed, not
  that the stage works.
- **The gate ceiling is no longer capped.** KAN-116 is fixed and merged (#26): the golden set's
  unreachable labels were replaced, and counted on `main` its sixteen distinct `drawing_label`
  values are all in the 345, so a flawless recogniser reaches 1.0. Re-count before recording a
  baseline rather than assuming it, because the ceiling is a property of whatever
  `configs/golden/scenarios.jsonl` holds that day, not a constant.
- **Depends on** — S6a, S6b2. **Jira** — KAN-38.

### S6c2 · Preprocessing stability on the Amateur Drawings corpus

*size: medium*

`src/primer/drawing/evaluate.py`: measure how far the preprocessing path moves the recogniser's
answer on real children's drawings, using the Amateur Drawings
corpus. **No labels, and none are needed** — what is measured is how
often the prediction changes between variants, not whether it is right.

- **Why separate** — S6c measures rendered Quick, Draw!, while every input the product receives is
  a child's own drawing, uploaded or photographed by a parent (KAN-64, "Upload or photograph
  drawings"). The two differ in colour, lighting, paper texture and framing, and nothing has
  measured what any of that costs.
- **Why not accuracy** — Amateur Drawings is "children's drawings of **human figures**"
  (`src/primer/data/sources/amateur_drawings.py`), and the 345 categories name no whole person:
  `person`, `human`, `man`, `woman`, `boy`, `girl`, `child`, `people`, `figure` and `body` are all
  absent. What is present is body parts (`arm`, `leg`, `hand`, `foot`, `face`, `smiley face`) and
  figure-shaped objects (`angel`, `yoga`, `snowman`, `teddy-bear`), so a prediction lands on one of
  those. There is no correct label to hand-label towards, `drawing_top5_acc` is undefined on this
  corpus, and a hand-labelled set would record the labeller's forced mapping rather than the
  model's behaviour. **KAN-111** owns that decision. An accuracy number needs a corpus whose
  subjects the vocabulary can express; KAN-110's kiddraw is the only candidate found, and it drops
  `person` too per KAN-110, so it would answer the corpus problem and not this one. Do not reach for a
  captioning VLM to label the gap away either — Florence-2, Qwen3-VL, Moondream and SmolVLM2 are
  photo-trained like the recogniser, so labeller and subject fail on the same drawings in the same
  direction, and the set would score the model correct exactly where both are confused. S6e brings
  a captioning VLM into this very module, so that shortcut is close at hand.
- **What it measures** — S6a's baseline over the same drawings under the variants in the table
  below, reported pairwise: how often top-1 changes, how far the top-5 ranking moves, **and the
  top-1 confidence and top-1/top-2 margin within each variant**. The margins are not decoration.
  On a corpus the vocabulary cannot name, every prediction is a forced near-miss, so a flip may
  mean the model was perturbed or merely that it never had a preference to perturb — the margin is
  what separates those. A change rate reported without it is unattributable. (S6a's smoke run
  scored `house` at 0.1255 with `barn` second at 0.0284 on a drawing the vocabulary *can* express;
  expect thinner margins here, which is the point.)
- **Sample: 1,000 drawings, drawn once with a recorded seed and frozen by id.** Amateur Drawings
  holds ~178,000; scoring all of them under four variants is ~712,000 forward passes, which at
  S6a's measured 0.12 s warm on CPU is about 24 hours. That is longer than any unattended agent
  run should take on the project's only machine — `bounded-local-training-for-agents.md` sets a
  30-minute wall clock but governs *training*, so it is the precedent
  here rather than the rule. 1,000 is roughly 8 minutes
  and resolves a change rate to about ±3 points at 95%, finer than any effect worth acting on here.
  Freezing the ids matters as much as the size: S6d re-measures this statistic on the same
  drawings, and a redrawn sample makes the two incomparable.
  **Draw it with S6b3's *proportional* sampler, not the uniform-per-stratum one.** This is an
  evaluation sample, so it has to match the corpus it is standing in for; the uniform-per-stratum
  sampler is for training and would over-represent rare modes here, reporting a stability figure
  the product never sees. If S6b3 has not landed, a documented random draw is acceptable, and the
  Verified fact has to say the sample is unstratified so the number is read accordingly.
- **Decide while building** — which rank statistic "how far the top-5 ranking moves" is: Kendall's
  tau, top-5 set overlap, or mean rank displacement. Record the choice and the reason as a Decision.
- **Acceptance** — the pairwise stability figures, the margin figures, the sample size and its data
  version are reported from one MLflow run — naming **which sampler drew it**, which is the only
  thing that shows the S6b3 edge was honoured rather than quietly falling back to a random
  draw — or in Verified facts with a note that no host exists
  yet (KAN-107). Every derived record carries `license` and `attribution` from Amateur Drawings,
  which is **CC-BY-NC-4.0** (`configs/sources.yaml`, flagged there as metadata not checked) — a
  non-commercial corpus behind a release-gate number is worth seeing without digging. A Decision
  records whether the 0.85 gate keeps reading the rendered number.
- **What it cannot say** — which variant is *right*. Stability bounds how much preprocessing
  perturbs the model **plus** the tie-breaking noise of a corpus the vocabulary cannot name, and
  the margin figures are the only thing separating the two. If the margins come back uniformly
  thin, the honest result of this slice is that this corpus cannot support the measurement — a
  finding rather than a failure, and one KAN-111 needs. It is not accuracy either way, so it does
  not close the distance between the gate's number and the product's. That distance also spans a
  change of corpus and subject matter, which none of these variants decomposes.
- **Depends on** — S6a and **S6b1**; **S6b3 softly**, for the proportional sampler — a documented
  random draw is an acceptable fallback, so this does not park behind it. Not S6c: both slices
  write `evaluate.py`, but that is merge
  ordering rather than a dependency — the file already imports `primer.evaluation.contract` and
  derives `OWNED_METRICS` from it, so there is no contract shape for S6c to establish first. Adding
  the edge would also put this slice behind S6b2 and the whole QuickDraw split, which it never
  reads. Whoever takes both should land S6c first to keep the diffs apart. **Jira** — KAN-109.

| Variant | Differs from the row above by | Crop |
|---|---|---|
| As published by the source | — (the nearest thing we have to the product's path) | none |
| Converted to greyscale | colour | none |
| Binarised to black on white | photography, lighting, paper texture | none |
| Cropped to the annotated box, then binarised | framing | the dataset's `bbox_*` |

**Each row differs from the one above it by exactly one *operation*.** An earlier draft
folded cropping and binarisation into a single row, which made its
figure a combined effect attributable to neither — report pairs of adjacent rows, or name the
combination explicitly when reporting a non-adjacent pair.

The crop is Amateur Drawings' own user-confirmed `bbox_x/y/width/height` (`CHARACTER_DRAWINGS`),
which the product does not have at upload time — nothing in the inference path crops, and
`crop_ref`/`mask_ref` are S6e. That variant is therefore an **upper bound the product cannot reach
today**, not the real inference path, and its number has to be quoted that way.

The first row needs the same care. These are not uploads as the product would receive them: the
source docstring says Meta resized the published PNGs to 512 px on the long side, keeping the real
upload size only as `original_width`/`original_height` (`schemas.py`). A parent's phone sends a
full-resolution capture. So that row carries two confounds, not one — an unknown mix of
photographs, scans and digital drawings, and a resize nobody in this pipeline performed.

### S6c3 · MLflow logging for the drawing evaluations

*size: small*

`evaluate.py --mlflow --owner <name>`, for S6c's accuracy and S6c2's stability, logs a copy of the
file it has just written to `yip-drawing`. The names come from `tracking.py`, a new module. It
replaces the scratch backfill script that logged S6c's two runs, which was hand-off (3) from #37's
review.

- **Why separate** — S6d's first training run needs it, and it changes no number. It is independent
  of #39.
- **Principles it is held to** (the S6 standard, written down here because S6c3 is where it is
  first applied to logging):
  1. **The file is the record.** The run copies a file already on disk, and logs that file as
     `eval/<name>`.
  2. **Refuse before side effects.** A missing owner, a `--limit` probe or an unset
     `MLFLOW_TRACKING_URI` (the client would log to a local `mlflow.db` and print a run id as if
     it were shared) is refused before the bucket or the weights are touched. A malformed file fails before any run is opened.
  3. **Nothing silent.** A flag (`bool`) is not logged as a measurement. Two names that clean to
     the same string are refused, not overwritten. A missing commit, or a dirty state git could not read, is logged as `unknown`.
  4. **Provenance travels with the number.** The seven convention tags, plus `git_dirty`,
     `gate_eligible` and `kind`. Params carry every scoring and preprocessing setting, with nested
     values as JSON.
  5. **A probe is never a result.** `--limit` cannot be logged.
  6. **Hermetic tests that fail when the behaviour goes.** A fake `mlflow` in `sys.modules`, plus
     mutation checks.
- **Not doing** — logging S6f (#39 has its own `log_to_mlflow`; it moves here after #39 merges),
  registration, or `check_gate`'s binding of a file to a run (hand-off 2).
- **Acceptance** — both CLIs log a run on the real server whose tags, params and metrics match the
  file. The accuracy run matches the backfill's 334 metrics and 23 params.
- **Depends on** — S6c, S6c2, KAN-107's server. **Jira** — KAN-38.

### S6g · The drawing recogniser's bias report

*size: small*

Step 3 of `model-development.md` for this stage: per-slice metrics over its two keys, `country_code`
and category, with every disparity named or ruled out and a mitigation proposed or ruled out in
`CARD.md`.
- `evaluate --per-drawing` writes one row per scored drawing from S6c's own scoring pass.
- `python -m primer.drawing.bias_report` turns those rows into the report.

- **Why separate** — it changes no number. It is the last of the eight steps a zero-shot model can
  complete, and it is independent of #39 and #44.
- **How a disparity is named** — only countries with at least `SMALL_SLICE` (100) drawings are
  judged, and a judged country is named when:
  - its label mix is controlled for: expected accuracy is each label's accuracy in the other
    countries, averaged over the country's own drawings;
  - and a z-test on observed minus expected, which includes the expectation's own estimation
    error and is Holm-corrected, gives p below 5%.

  Reported beside the verdict, not part of it: a Wilson interval on each slice's accuracy, a 95%
  interval on the difference itself (unadjusted for the number of countries), and the raw test
  against the other countries' rate. Drawings are treated as independent (Quick, Draw! has no drawer
  id), and "named" is statistical rather than practical, so read the difference and its interval.
- **Rows must reconcile first** — they must reproduce the metrics file's count, its
  `drawing_top5_acc` and every country slice exactly. A `--limit` probe is refused.
- **Not doing** — mitigation itself (nothing to reweight in a zero-shot model; proposed for S6d),
  logging the report to MLflow (S6g2), and new slice keys.
- **Depends on** — S6c. **Jira** — KAN-38.

### S6d · Fine-tune the recogniser

*size: medium*

`src/primer/drawing/train.py`: fine-tune the SigLIP 2 tower on S6b's split, logging one MLflow run
with the tags `model-development.md` lists. `--max-steps` and a wall-clock bound are part of this
slice, not an afterthought: `docs/adrs/bounded-local-training-for-agents.md` clause 2 requires both
before an agent may run training at all, and no area has them yet.

- **Why separate** — it is the first slice that trains, and the first that can move the gated
  number. A capped local run proves the wiring; the run that gets registered is a person's, on
  Vertex AI, from the area's container against the frozen data version.
- **Acceptance** — a capped local run completes and logs an MLflow run; `drawing_top5_acc` from
  S6c is compared with the S6a baseline in Verified facts, against the 0.85 target. S6c2's
  stability figures are re-measured on the fine-tuned tower and compared with the baseline's.
  **A gain on rendered Quick, Draw! together with a drop in stability is the outcome this stage
  most needs to catch** — it is what fine-tuning on clean renders is most likely to do — and
  recording only the gated number makes it invisible.
  **Read a stability *gain* with equal suspicion.** Stability is agreement between preprocessing
  variants, and a model that has collapsed onto one confident answer whatever it is shown is
  perfectly stable. Fine-tuning hard on clean renders, over a vocabulary that cannot name this
  corpus's subject, is a plausible route to exactly that, and it would present as an improvement.
  S6c2's confidence and margin figures are what tell the two apart: **stability rising while top-1
  confidence rises and margins widen, on a corpus the vocabulary cannot name, is evidence of
  collapse rather than robustness.** Report all three together or none of them. This failure has
  already happened once in this area — dropping one normalisation line in S6a made every drawing
  return `The Eiffel Tower`, with confidence.
  If S6c2 has not run yet, this slice may still proceed, but its Verified fact has to say the
  result is unvalidated against anything but rendered strokes rather than leaving a reader to assume otherwise.
  Stability is not accuracy either way: it can show the model became more brittle, or more rigid,
  never that it became wrong.
  **The bias report is re-run on the candidate** (S6g, `python -m primer.drawing.bias_report`), and
  the candidate is held to the bar in `CARD.md`'s *Slices*, which is the single statement of it
  (the bias_report docstring and its generated findings repeat it): for a country named below its
  label mix, in the baseline or the candidate, reject the candidate if its difference falls by more
  than the baseline's 95% half-width; for one above, report the move and do not reject on it. A
  country named below its label mix in one report and missing from the other's tests (the baseline
  could not judge it, or the candidate has no row) is `unmeasured` and fails; a baseline that is a
  candidate's or not comparable is refused. A yardstick, not a test: S6d may tighten it. Capping a
  country's training share is a guard; this bar is the control.
- **Depends on** — S6b2, S6c; S6c2 for the second half of its acceptance; S6g for the bias report
  and `--per-drawing`. **Jira** — KAN-38.
- **Split (2026-12-02), as a stack.** Above is the whole of S6d's acceptance. It is built in two
  PRs: **S6d-1** trains and proves the wiring, and **S6d-2** re-measures the candidate against
  everything above.
  - **S6d-1 needs neither S6g (#45) nor S6g2 (#74) for what it trains.** Both have since merged,
    and S6d-1 adopts their `evaluate.write_atomic` and `hits_from_ranks`.
  - **S6d-2 needs both:** `bias_report` and `evaluate --per-drawing` to re-run the report on the
    candidate, and the `bias` kind to log that comparison.

#### S6d-1 · `train.py`: a capped, logged fine-tune of the vision tower

*size: medium · built from `main`*

- **What it builds.**
  - **The CLI.** `python -m primer.drawing.train --config <DrawingConfig yaml> --train-config
    <drawing_train.yaml> --data-version v1.1 --out <dir> [--mlflow --owner NAME]`.
    - `--config` stays the scoring config, as `model.py`'s `config_dir` comment expects.
    - The training settings live in a new `configs/drawing_train.yaml`: `max_steps`,
      `wall_clock_minutes` (at most 30, ADR clause 2), batch size, learning rate, weight decay,
      warm-up, seed, the size and seed of the `val` check subset, and `log_every`.
  - **The objective is the scoring arithmetic.**
    - The vision tower trains. The text tower is frozen, and its 345 prompt features are computed
      once from `--config`'s template.
    - The logits are `normalised image @ text.T * exp(logit_scale) + logit_bias`, exactly as
      `SiglipEncoder.encode`. The loss is SigLIP's sigmoid (binary cross-entropy against the
      one-hot label).
    - `logit_scale` and `logit_bias` stay frozen, so scoring the candidate needs nothing but the
      vision weights.
  - **Data.** `read_dataset(version, "train")`, augmented, sampled with a seeded generator. The
    in-loop check uses a fixed `val` subset; `test` is never read.
  - **Precision.** fp32 master weights under bf16 autocast on CUDA. Plain AdamW on bf16 weights
    loses updates.
  - **The two caps** (ADR clause 2).
    - **Steps:** `max_steps` comes from the training config, and a config without it is refused
      before the bucket is read.
    - **Time:** the wall clock runs from process start, so the bucket read counts. It gates the
      start of each step: the closing `val` check and the save run after it, so a run can overrun
      it by their length.
    - **When either cap fires, or on Ctrl-C,** the loop stops, saves, writes the result and
      records `stopped_by` (`max_steps`, `wall_clock` or `interrupt`). `max_steps` and `wall_clock`
      exit 0; `interrupt` exits 1.
    - **A non-finite loss or gradient** (`stopped_by: non_finite_loss`) takes no optimiser step,
      writes no weights, manifest or record, logs nothing and exits 1: weights from a diverged run
      are not a candidate. So is a run that completed no step (a long bucket read ate the clock).
    - **`interrupt`** saves and logs the weights as they stand and exits 1; a Ctrl-C inside an
      optimiser step can leave that step half applied.
  - **Outputs in `--out`.**
    - The vision tower's weights (`vision.safetensors`).
    - `train.json`: the provenance (the same device, dtype, scoring settings, prompt count and
      hash every other drawing file records), the training settings, the render, augmentation and
      preparation settings, the data URI, `stopped_by`, the steps and seconds, the loss history
      every `log_every` steps, the `val`-subset top-5 at the start and end, and the peak VRAM.
    - A manifest naming the base encoder and revision, the prompt template and a hash of the 345
      prompts, the data version and the commit, so S6d-2 can load the candidate, and score it
      under the prompts it was trained against, without changing `train.py`.
    - `--out` inside the repository is refused except under the gitignored `.local-data/`, and a
      folder that already holds weights is refused. The weights are never committed and never
      logged to MLflow.
  - **Logging** goes through `tracking.py` as a fifth kind, `train`:
    - `run_tags` with `gate_eligible=false`, and the commit from `primer._git.git_state`;
    - the training settings as params (model-development step 5's search space);
    - the loss as a per-step series;
    - `train.json` under `eval/`.

    `train.py` does not import `mlflow`.
- **The one preprocessing path, checked.** A training item goes `render_strokes` → (augment) →
  `prepare_drawing` on a greyscale canvas. Scoring goes PNG → `flattened` (RGB) → `prepare_drawing`.
  A test asserts that, with augmentation off, the two give `prepare_drawing` output that is equal
  bit for bit. Colour versus greyscale is not changed here; it is not this plan's to decide.
- **Not doing.**
  - The re-measure: top-5 on `test`, stability, confidence and margin, and the bias report. That
    is S6d-2.
  - The country-capped sampler (S6g's mitigation). It is S6d-2's, before its candidate run.
  - Any cloud job (ADR clause 1).
  - Registration (clause 4).
  - Tuning beyond the one wiring run.
- **Test plan.** Hermetic: the loop takes an injected step function, so CI needs neither torch nor
  weights.
  - Each cap stops the run and writes the result, with its `stopped_by`.
  - `data.read_datasets` reads the catalog once for both splits (a test counts the reads).
  - A run that goes non-finite, or completes no step, writes and logs nothing and exits 1, as does
    a checkpoint that does not read back equal; a wall-clock stop saves and exits 0; an interrupt
    saves, logs and exits 1. The weights are saved before the closing `val` check. The clock is
    read through `train.CLOCK`, so no test depends on real time.
  - A torch-gated test runs the real `step` on a stand-in tower: a non-finite loss or gradient
    leaves the weights unchanged, and a finite step moves them.
  - The in-loop top-5 ranks as `evaluate.scored` does, ties in vocabulary order.
  - A missing cap, owner or tracking URI, or a `--config` whose labels are not the dataset's, is
    refused before the bucket is read.
  - The tags come from `run_tags`, and `train.py` imports no `mlflow`.
  - The two-path pixel test.
  - Mutation checks on the clock, the early refusal and the pixel equality.
- **Acceptance.** One capped local GPU run that logs one run to `yip-drawing-scratch` and shows:
  - the loss falling (the mean of the last `k` logged steps below the first `k`);
  - the `val`-subset top-5 at the start and the end;
  - the peak VRAM, which `drawing_baseline.yaml` hands to S6d;
  - the checkpoint reloaded with every tensor equal to the in-memory model's (`save` checks this;
    scoring from the checkpoint is S6d-2's).

  verify passes, apart from the known Windows-only illustration tests. **This is wiring, not
  quality:** the Verified fact says so, and nobody reads a capped laptop number as the model's.
- **Depends on** — S6b2, S6c, S6c3. **Jira** — KAN-38.
- **Shared helpers.** `train.py` adds no helper that `main` already has. It uses #45's
  `evaluate.write_atomic` (the manifest and record), `hits_from_ranks` and `scored` (the in-loop
  top-5), `PACKAGE`, and `scored_under` (the provenance; the only change to `evaluate.py` is
  dropping that name's underscore, since a second module now imports it), and
  `primer.data.config.REPO_ROOT`. `illustration/consistency/experiment.py` has one more copy of
  the write idiom, outside this stage.
- **One definition of the scoring arithmetic.** `model.text_features` and `model.scaled_logits`
  are what `SiglipEncoder` scores with and what `train.SiglipTrainer` trains against, so a
  candidate is scored by the arithmetic it was trained on. A torch-gated test in
  `test_siglip_encoder.py` checks the trainer's logits against `encode`'s confidences on the stub
  tower.

#### S6d-2 · Re-measure the candidate

The acceptance above, from "`drawing_top5_acc` from S6c is compared…" onward, run on an S6d-1
checkpoint. It adds a loader that scores from that checkpoint, the country-capped sampler, and the
comparison logged through `tracking.py`. **Depends on** — S6d-1, S6g (#45), S6g2 (#74) and S6g3
(KAN-135, which recalibrates the bias test the candidate is held to).

- **Scoring the candidate.** Score it through `SiglipEncoder` with the vision weights swapped in,
  on both devices. S6d-1's `val` top-5 (0.555 → 0.832 at `66f8d0e` and `42ca87c`, 0.828 at `87b900c`) was measured in the
  training loop, on fp32 weights under bf16 autocast; scoring runs pure bf16 weights, so it is the
  same arithmetic but not the same numerics, and that figure is not a scoring result.
- **Split (2026-12-03), as a stack.** S6d-2a builds what scores a candidate and what trains one
  under the country cap; S6d-2b (on 2a) trains the candidate and re-measures it. The code is then
  reviewed before the numbers that depend on it.

##### S6d-2a · Score a candidate; cap a country's share of training

*size: small · built from `main`*

- **Scoring a candidate.** `SiglipEncoder(config, candidate=<dir>)` loads the base checkpoint, then
  S6d-1's `vision.safetensors` into `vision_model` with `strict=True`, cast to the scoring dtype.
  - It refuses a candidate whose `manifest.json` names another encoder or revision than the config,
    and one whose weights don't match the manifest's tensor names.
  - The candidate's identity is the weights file's sha256 plus the manifest's steps, data version
    and commit. It travels into every result: `evaluate`'s accuracy and stability files, and from
    there the bias report's provenance and the MLflow params. A candidate number can then never be
    read as the baseline's.
  - `evaluate --candidate <dir>` exposes it on both the accuracy and the stability paths. Without
    `--candidate`, every result is unchanged.
- **Capping a country's share of training** (S6g's mitigation, in `CARD.md`). `drawing_train.yaml`
  gains `max_country_share`. It defaults to `null` (off), so S6d-1's runs are unchanged.
  - When set, `train.py` samples `train` with `primer.data.bias.capped_weights` over
    `country_code`, so no country holds more than that share of the drawings trained on.
  - The effective shares (top 10) go into `train.json`, and the cap is logged as a param.
  - `RenderedSplit` gains a read-only `frame`, so the sampler reads countries through
    `slices.slice_values` and not a private attribute.
- **Not doing.** Choosing the cap's value or the candidate's `max_steps`, which belong to S6d-2b
  with the KAN-38 owner. Any re-measure. `--candidate` on `sensitivity`.
- **Test plan.** Hermetic, with a fake loader:
  - a mismatched manifest is refused before any weights are read;
  - the identity reaches the accuracy file, the stability file and the bias provenance;
  - without `--candidate`, nothing changes;
  - the cap's sampling probabilities match `capped_weights`, and no country exceeds the cap in
    expectation;
  - with the cap off, sampling is uniform, as before.

  Mutation checks on the manifest check and the cap.
- **Acceptance.** The hermetic tests, plus one short GPU check:
  - a short (20-step) S6d-1 run saved to disk, then scored through `SiglipEncoder(candidate=…)`;
  - the loaded vision tensors equal the file's exactly;
  - the candidate's top-5 on a few `val` drawings matches the trainer's in-memory ranking within
    bf16, and differs from the base checkpoint's.

  verify passes, apart from the known Windows-only illustration tests.
- **Depends on** — S6d-1 (#75). **Jira** — KAN-38.

##### S6d-2b · Train the candidate and re-measure it

*Stacked on S6d-2a.* S6d-2's acceptance above, on a candidate trained with the country cap
inside the ADR's 30-minute clock. **The KAN-38 owner chose (2026-12-03):** a cap of 0.25 and
2,000 steps, in `configs/drawing_train_candidate.yaml`, committed before the run.
- **What it adds.** `bias_report --baseline <base bias.json>` applies `CARD.md`'s bar.
  - **Rejected:** a country named below its label mix in either report whose difference falls
    by more than the baseline's 95% half-width.
  - **Reported, never rejected on:** a country named above.
  - **Unmeasured, and fails:** a gap the baseline could not judge.
  - **Refused:** anything but a candidate against the base tower on the same drawings.
  - **Logged:** the verdict goes into the report and into MLflow (`bar_*`).
- **Results:** the Verified fact of 2026-12-03 below. This is an agent's capped local run, so
  it can motivate a registration and never be one (ADR clause 4).

### S6e · The rest of the character sheet

*size: medium*

Fill the fields KAN-42 reads and S6a leaves empty: the per-drawing `description` from a captioning
VLM, `body_type`, `crop_ref`/`mask_ref` from a detector plus segmentation, and `keypoints` for
humanoids. `docs/briefs/drawing-recognition-model-candidates.md` lists the candidates per field and
the licence constraint on each.

- **Why separate** — it is four more models behind one method, and none of them moves
  `drawing_top5_acc`. It is also what unblocks KAN-42's reposing branch and IP-Adapter
  conditioning, so it is worth keeping independent of the gate work in S6c and S6d.
- **Acceptance** — a multi-character drawing returns one sheet per character with every field
  populated, and `test_every_character_sheet_field_reaches_the_illustrator` passes against the
  real recogniser rather than the Fake. (The real-recogniser version is
  `test_every_character_sheet_field_reaches_the_illustrator_from_the_real_recogniser` in
  `tests/drawing/test_sheet.py`; the unsuffixed name is the Fake's, in
  `tests/models/test_area_interfaces.py`.)
- **Not in this slice** — `reference_image_ref` and `approved`, which the stylise-and-approve step
  sets; who owns that step is still open between KAN-38 and KAN-42.
- **Depends on** — S6a. **Jira** — KAN-38.

### S6e2 · SAM mask-coverage threshold

*size: small*

As of S6e, only an empty SAM mask fell back to the unmasked box. A mask covering a sliver of its
box still whitened the rest, so a character sheet could lose most of its crop to paper. SAM covered
31% of the box against the annotation's 40% (S6e), but nobody had measured the distribution across
sheets, and a cutoff cannot be chosen without it. This slice measured it and set
`min_mask_share: 0.15` (#79; Verified facts, 2026-12-03).

- **Why separate** — it needs a GPU pass over the real sheets and a measured number before any code
  changes, and nothing downstream reads masks yet, so it does not belong in S6e's PR.
- **Not blocking, and when it must land.** No code outside `drawing/` reads `mask_ref` or
  `crop_ref` on `main` (checked 2026-11-24). `illustration/interface.py` conditions IP-Adapter on
  `reference_image_ref`, not on the crop, and IP-Adapter is after the MVP (Out of scope). So the
  trigger is **before the first consumer of `mask_ref`**: generating reference images from masked
  crops, or IP-Adapter conditioning, whichever comes first.
- **Work** —
  1. Measure each sheet's mask share of its box across the 82 real sheets S6e used, on the GPU. Record
     the distribution (median, low tail, how many sheets fall below each candidate cutoff) as a
     dated Verified fact.
  2. Add `min_mask_share` to `drawing_sheet.yaml` at a cutoff the data supports. Below it,
     `sheet.py` falls back to the unmasked box, as it does today for an empty mask.
- **Acceptance** — the distribution is recorded, and the cutoff is chosen from it and stated with its
  reason. A test shows that a mask below `min_mask_share` falls back to the box and one at or above
  it is kept. The setting lives in the config, not at a call site.
- **Testing** — a fake segmenter returning a mask of a chosen share; dropping the comparison makes
  the below-cutoff case keep its sliver.
- **Depends on** — S6e (merged). **Jira** — KAN-38. Decided 2026-11-24 by the KAN-38 owner: measure,
  then set it, as a future slice.
- **Result (2026-12-03)** — `min_mask_share: 0.15`. The 82 shares have a median of 0.379 and no
  natural break. All 11 below 0.15 miss the annotated figure, and none that matches it is lost; 11
  sheets now keep their unmasked box. Verified facts, 2026-12-03, has the table.

### S6f · Sensitivity analysis of the recogniser

*size: small · added 2026-11-15 at the KAN-38 owner's request*

`src/primer/drawing/sensitivity.py`: how far the recogniser's top-5 moves when the drawing changes.
The perturbations are the ones `docs/engineering/model-development.md` lists for this stage —
stroke count, line thickness and partial erasure. It also measures how far the answer moves when
the prompt template changes, which is the one inference-time setting a zero-shot model has. Occlusion
maps are the attribution step that the course guidelines meet with SHAP or LIME.

- **Why separate** — as first built, the measurement code reads nothing that S6c (#37) or the
  MLflow server (#38) change. It builds only on `main`: the renderer, `augment_canvas`, and S6c2's
  `scored` and `pair_stats`. A fake scorer covers all of it in CI. (The prompt switch this PR
  also carries does change S6c's and S6c2's recorded figures, and the card's results; Decisions,
  2026-11-16.)
- **Acceptance** — each perturbation is reported against the unperturbed drawing over the same
  drawings, with a paired bootstrap interval on the top-5 change. One real run is recorded as a
  dated Verified fact, logged to MLflow if a server is reachable.
- **Not in this slice** — sensitivity to training hyperparameters, which belongs to S6d because
  nothing here trains. The sweep itself does not change `prompt_template`: a better-scoring
  template is a KAN-38 decision. That decision was made on 2026-11-16 (Decisions), and the PR
  carries the owner-approved switch to `a child's drawing of a {label}.` at the owner's request.
  The measurement code never edits the config; the switch is a separate, one-line change to
  `drawing_baseline.yaml`.
- **Depends on** — S6a, S6b, S6b1. **Jira** — KAN-38.

### S6f2 · Sensitivity logs through `tracking.py`

*size: small*

`sensitivity.py --mlflow` still builds its own run: `log_to_mlflow`, `mlflow_metrics`, and a tag
dictionary written out in `main`. S6c3 deferred that ("it moves here after #39 merges"); both are
now on `main`. This slice moves S6f onto `tracking.py` as a third `kind`, `sensitivity`, and onto
`evaluate.py`'s shared `--mlflow` / `--owner` arguments, so all three drawing evaluations log by
one set of rules.

- **What `main` does today that the S6 principles (S6c3) do not allow** — checked against
  `src/primer/drawing/sensitivity.py` at `a38c7ab`:
  1. **The owner is hard-coded** (`"owner": "rishiparekh"`), with no `--owner`. Any other member's
     run would be tagged as this member's.
  2. **`where` is hard-coded to `local`.** `YIP_WHERE` is ignored, so a Vertex run would say local.
  3. **The experiment is hard-coded to `yip-drawing`.** `MLFLOW_EXPERIMENT_NAME` is ignored, so a
     check run cannot go to a scratch experiment.
  4. **`--mlflow` is checked only at the end.** A missing `MLFLOW_TRACKING_URI` fails after about
     five minutes of GPU scoring, not before it. `check_mlflow_arguments` refuses it up front.
  5. **The run is opened before its metrics are built** (`mlflow_metrics` runs inside
     `start_run`), so a malformed result leaves a partial run on the server.
  6. **A `bool` would be logged as a number** (`isinstance(value, (int, float))`).
  7. **No collision check.** Two figures that clean to the same name would overwrite each other
     silently.
  8. **Tags.** `kind` and `gate_eligible` are missing; it has `slice` and `jira` instead.
  9. **Params.** Only the prompt templates, `sample`, `split` and `seed` are logged. The device,
     dtype, encoder revision, prompts hash and render settings that the file records are not.
  10. **Artifacts.** The file goes to `sensitivity/`, not `eval/`, and `CARD.md` is not logged. The
      Windows stdout guard and its restore (#44 review) are not applied.
- **Target behaviour.**
  - **`tracking.sensitivity_metrics(result)`** builds the metrics through `_put` / `_merge`. It
    keeps today's names: `sensitivity/<perturbation>/<figure>`, `sensitivity/prompt_<n>/…`,
    `sensitivity/occlusion/<figure>`, and `baseline_top5_acc`. Runs `d99d75b5` and `dfaee7e2` stay
    comparable with new ones.
  - **The prompt params `prompt_<n>`** come from the same function, so the numbering cannot drift
    between params and metrics.
  - **`log_run(kind="sensitivity", …)`** gets the shared tags, `run_params`, `eval/<file>` and
    `CARD.md`. `gate_eligible` is always `false`.
  - **`sensitivity.main`:**
    - uses `add_mlflow_arguments` and `check_mlflow_arguments` (so `--owner` is required, and a
      missing tracking server is refused before the bucket or the GPU is touched);
    - logs with `evaluate.log_to_mlflow("sensitivity", …, run_name="s6f-sensitivity")`;
    - no longer has `log_to_mlflow` or `mlflow_metrics` of its own.
- **Not doing** — any change to what S6f measures or to its output file; logging S6g's bias report
  (#45 is unmerged, and it becomes the fourth `kind` after it lands); KAN-128 (speech); a backfill
  of the two existing S6f runs (their names are unchanged, so nothing needs one).
- **Test plan** — S6c3's pattern: hermetic, a fake `mlflow`, and each test failing when its
  behaviour is reverted.
  - Every name `sensitivity_metrics` produces is legal, and today's names are unchanged: a fixture
    sensitivity file whose metric set is pinned.
  - A `bool` figure is not logged, and colliding names are refused.
  - `--mlflow` without `--owner`, or without `MLFLOW_TRACKING_URI`, exits before the bucket is
    read.
  - The CLI logs a copy of the file it wrote, `kind="sensitivity"`, through the shared helper.
  - An import guard checks that `sensitivity.py` no longer imports `mlflow`.
  - Mutation checks on the collision refusal and the early refusal.
- **Proof table**

  | File | Covered by |
  |---|---|
  | `src/primer/drawing/tracking.py` | `tests/drawing/test_tracking.py` (sensitivity builder, names, `kind`) |
  | `src/primer/drawing/sensitivity.py` | `tests/drawing/test_sensitivity.py` (CLI refusals, routing to `log_to_mlflow`, no `mlflow` import) |
  | `src/primer/drawing/evaluate.py` | unchanged unless `log_to_mlflow` needs `sensitivity` in its kinds; then `test_top5.py`'s existing logging tests |
  | `docs/plans/mvp-cloud-deploy.md` | `scripts/check_docs.py` |

- **Acceptance** — `python -m primer.drawing.sensitivity … --mlflow --owner <name>` logs to a
  scratch experiment (`MLFLOW_EXPERIMENT_NAME`) with the same metric names and counts as
  `dfaee7e2`, plus the shared tags and params. verify passes, apart from the known Windows-only
  illustration tests.
- **Depends on** — S6c3 (#44) and S6f (#39), both merged on 2026-11-23. **Jira** — KAN-38.

### S6g2 · The bias report logs through `tracking.py`

*size: small · stacked on S6g (#45)*

S6g's `bias_report` writes its JSON and Markdown but logs nothing ("less its logging (S6g2)"). This
slice makes it the fourth `kind`, `bias`, on `tracking.py` and on `evaluate.py`'s shared `--mlflow`
/ `--owner`, so all four drawing evaluations log by one set of rules (S6c3's principles).

- **What `log_run` cannot take as S6g writes it** — checked on #45's branch at `f149437`:
  1. **Provenance is nested.** `run_tags` and `run_params` read `data_version`, `encoder`, `split`,
     `device` and the rest from the top of the result; the report keeps them under `provenance`.
     Passed as is, the tags fail on `data_version` and the params come out empty.
  2. **`git_dirty` is not copied** into the provenance, so the tag would always read `unknown`.
  3. **The report's own commit is not recorded.** The numbers depend on the scoring run's commit
     (`provenance.git_sha`) and on `bias_report`'s statistics, which can change separately.
  4. **`drawings` is in both country tables**, so a naive builder logs it twice and `_put` refuses.
  5. **The verdicts are booleans** (`named`, `judged`), which `_numbers` rightly skips, so the main
     result would not be in the run at all.
- **Target behaviour.**
  - **The report JSON gains** `provenance.git_dirty` (copied from the metrics file) and top-level
    `report_git_sha` / `report_git_dirty` (`primer._git.git_state` on the drawing package, when the
    report runs). Additive: every existing key is unchanged.
  - **`tracking.bias_metrics(report)`** builds the metrics from the JSON `report_to_json` returns,
    the same object that is written, so a run can be rebuilt from its `eval/` artifact through `tracking.bias_result`, which also lifts the provenance and refuses a report that does not say what it scored:
    - `drawings`, `top5`, `top1` from `overall`;
    - `countries_judged`, `countries_named`, `countries_raw_named`, `categories_judged`,
      `category_top5_min`, `category_top5_max`;
    - `slice/country_code/<code>/<figure>` for every country's group figures (`drawings`, `hits`,
      `top5`, `top1`, `top5_low`, `top5_high`), plus each judged country's test figures except its
      second `drawings`;
    - `slice/label/<label>/<figure>` for every category's group figures.
  - **`tracking.bias_params(report)`**: `alpha`, `small_slice`, `named_countries` and
    `raw_named_countries` (comma-joined, empty when none), `report_git_sha`, `report_git_dirty`,
    and the prompt template.
  - **`log_run(kind="bias", …)`** gets the shared tags, `run_params`, `eval/<file>` and `CARD.md`.
    The tags and `run_params` read the provenance flattened to the top level, and the tag `git_sha`
    is the **scoring run's**, so the run sits beside its accuracy run; the report's commit is a
    param. `gate_eligible` is always `false`.
  - **The rows ride along (added after the first round trip).** `log_run` takes
    `extra_artifacts`, logged beside the metrics file under `eval/`; `bias_report --mlflow` passes
    its rows file. The report JSON records `rows_sha256`, the hash of that file, and it is also a
    param. `evaluate --per-drawing` writes byte-identical files for identical rows, so two runs
    can be told to rest on the same rows by hash. A judged country's test now carries
    `outside_per_label_median` (S6g's warning figure), so a run logs one more figure per judged
    country: 3,771 becomes 3,825 on the v1.1 report. Each extra artifact must exist before the
    run starts.
  - **`bias_report.main`** takes `--mlflow` / `--owner` through `add_mlflow_arguments`, refuses a
    bad request with `check_mlflow_arguments` before reading either input, builds the report, and
    (with `--mlflow`) refuses with `bias_result` a report that does not say what it scored, all
    before anything is written. It then writes the files and logs with
    `evaluate.log_to_mlflow("bias", …, run_name="s6g-bias", extra_artifacts=(rows,))`, after
    checking the rows file is still the one it hashed. It does not import `mlflow`.
- **Not doing** — any change to what S6g computes or how it names a disparity; logging the Markdown
  (the JSON is the record); a new slice key in `evaluate`.
- **Test plan** — S6c3's pattern: hermetic, a fake `mlflow`, each test failing when its behaviour is
  reverted.
  - The builder over a fixture report: names legal, the count pinned, `drawings` once per country,
    the verdict counts and the named list present.
  - The real vocabulary: every one of v1.1's 345 labels and every country code, `unknown` and `NA`
    included, gives a distinct legal name.
  - The tags carry the scoring run's `git_sha` and `git_dirty`; the params are non-empty and carry
    `split`, `encoder_revision`, `device`, `dtype` and the report's commit.
  - `--mlflow` without `--owner`, or without `MLFLOW_TRACKING_URI`, exits before either input is read.
  - The CLI logs the file it wrote, `kind="bias"`, through the shared helper, with the rows as an
    extra artifact; `bias_report` does not import `mlflow` (and importing it loads neither `mlflow`
    nor `torch`).
  - The rows: `extra_artifacts` are logged under `eval/` and refused before the run starts if one is
    missing; `evaluate.log_to_mlflow` forwards them; the report JSON and a param carry `rows_sha256`,
    and rows that change between hashing and uploading are not logged.
  - A report without `data_version` or `encoder` (or with an empty one) is refused before anything
    is written, and a setting the report could not fill is left out, not logged as `None`;
    `license` and `attribution` travel in the provenance.
  - The run can be rebuilt from `eval/bias.json` through `tracking.bias_result`.
- **Proof table**

  | File | Covered by |
  |---|---|
  | `src/primer/drawing/tracking.py` | `tests/drawing/test_bias_report.py` (bias builder over a built report, params, names, `kind`, `bias_result`; it needs the report's fixtures) and `tests/drawing/test_tracking.py` (the extra artifacts, on the shared fake in `drawing_fakes.py`; the other kinds unchanged kinds) |
  | `src/primer/drawing/bias_report.py` | `tests/drawing/test_bias_report.py` (provenance, CLI refusals, routing to `log_to_mlflow`, the rows hash and artifact, no `mlflow` import) |
  | `src/primer/drawing/evaluate.py` (`log_to_mlflow`'s `extra_artifacts`) | `tests/drawing/test_tracking.py` (the forwarding to `log_run`, and its default) |
  | `docs/plans/mvp-cloud-deploy.md` | `scripts/check_docs.py` |

- **Acceptance** — `python -m primer.drawing.bias_report … --mlflow --owner <name>` on a real S6c
  scoring run's metrics and rows logs to a scratch experiment (`MLFLOW_EXPERIMENT_NAME`) with the
  pinned metric count, the shared tags and params, and the JSON and the rows file as `eval/`.
  That needs a GPU `evaluate --per-drawing` run and the IAP tunnel. Done twice (the Verified facts):
  the first run was the report alone, the second added the rows. verify passes, apart from the
  known Windows-only illustration tests.
- **Depends on** — S6g (#45, unmerged: this branch is stacked on it) and S6f2 (#46, merged).
  **Jira** — KAN-38.

### S6g3 · Calibrate the label-mix test's variance

*size: small · stacked on S6g2 (#74), the third PR of Stack A · added 2026-12-02*

**Done 2026-12-03 (#77).** This section is the spec as written; where it differs from what was
built, the 2026-12-03 Verified fact under *Verified facts* is the record. It supersedes three
points below: the probe between 3 and 10 was measured (effective 5.1 is 4.9% rejected, plug-in
9.1%), the threshold is now `MIN_EFFECTIVE_OUTSIDE = 2.4` on the k²-weighted figure (not a median
of 10), and the re-derivation needed a GPU re-score at `bb15acc` (not run `f4dd9b8c`'s rows).

KAN-135. In `bias_report`'s country test, the expectation's own error adds k² p̂(1−p̂)/m per label.
That plug-in is biased low by (m−1)/m, and it is exactly zero for a label whose outside rate is 0
or 1. The zero-variance floor applies only when *every* compared label is degenerate. Measured in
`tests/drawing/null_calibration.py`: a country at a median of 3 outside drawings per label rejects
19% of null worlds at a nominal 5%; at 10 to 108 it is 2% to 6%. On v1.1 `test` the smallest median
is 101 (the US), so the shipped verdicts are on the calibrated side. The fix matters for smaller
splits (`val`, probes) and for a call at the line (TH, Holm p=0.0495; KAN-134).

- **Why separate, and why before S6d-2.** It changes the statistic that S6d-2 holds a candidate to
  (`CARD.md` *Slices*: the baseline's 95% half-width). Folded into S6d-2, the baseline's intervals
  and the candidate's verdicts would move in one PR, and nobody could tell whether a country's
  change came from the model or from the statistics. The bar is fixed first, then a candidate is
  judged against it.
- **Target behaviour.**
  - Every label's outside-rate variance is corrected, not only the all-degenerate case: the
    m/(m−1) correction, or half-hit shrinkage, applied per label rather than as a cliff. Which one
    is chosen by the null simulation.
  - The thin-data figure that the warning reads is weighted by k², the weight the
    variance itself gives a label. A median cannot see a country whose few heavy labels are the
    thin ones.
  - **Decided (2026-12-02, the KAN-38 owner): a country below the threshold is warned about, not
    refused.** It stays judged and tested, and the report names it as thin. Refusing would drop a
    country from the verdict exactly where the data is weakest, with no number to read. With the
    variance corrected, a thin country's interval is wide rather than wrong. The threshold itself
    (a median of 10 today) moves to the k²-weighted figure and is set from the null simulation.
- **Proof.**
  - **The null simulation** (`tests/drawing/null_calibration.py`, seeded): the small and large
    scenarios, and a probe between 3 and 10 outside drawings per label, where the onset is not yet
    measured. The rejection rate stays near the nominal 5% at every size, the thin country included.
  - **Re-derivation from the real rows, with no GPU run:** S6g2's run `f4dd9b8c` holds
    `eval/rows.csv.gz` (63,310 rows). The named countries and every interval are re-derived from
    it. `CARD.md` *Slices* and S6g's Verified facts are updated, and any country whose verdict
    changes (TH first) is named in the PR.
- **Not doing** — any change to how a disparity is defined (the label-mix control, Holm, the
  100-drawing floor); clustering by drawer (Quick, Draw! has no drawer id); the candidate's own
  report (S6d-2).
- **Depends on** — S6g (#45) and S6g2 (#74, the base of this branch, which holds the rows).
  **Merges before** S6d-2. **Jira** — KAN-135 (parent KAN-7), under KAN-38's plan.

### S6h–S6j · Compare a candidate against the baseline, in CI, and promote the winner

*Added 2026-12-03 at the KAN-38 owner's request.* These meet the course guidelines' §7 (automated
validation, bias detection that blocks, registry push, notifications, rollback) and §8.6 (selection
after the bias check) **without training in CI.** Training stays a capped local run or a person's
Vertex job (training ADR, clauses 1–2); CI only evaluates and promotes.

**Decisions (the KAN-38 owner, 2026-12-03).**
- **"Beats the baseline" means a strictly higher `drawing_top5_acc`** on all of v1.1 `test`, *and*
  passing `CARD.md`'s bias bar (`bias_report --baseline`, S6d-2b). The 0.85 target is reported
  beside it, not required for promotion.
- **The collapse check (stability, confidence, margin and concentration on S6c2's 1,000 Amateur
  Drawings) is reported, not blocking,** for now.
- **Compute is a Cloud Run job with one L4 GPU,** because it is billed only while it runs. Any idle
  cost must be estimated first (below).

**Cost, from Google's pricing and GPU pages, read 2026-12-03 (us-central1, list prices).**
- **Billing.** A job is billed "for the entire lifetime of any instance started, with a minimum of 1
  minute". There is no instance between executions, so **a defined job costs nothing while idle**.
- **Configuration.** An L4 needs at least 4 vCPU and 16 GiB. GPU jobs must use non-zonal
  redundancy.
- **Rates.** L4 is $0.0001867 per second, CPU $0.000018 per vCPU-second, memory $0.000002 per
  GiB-second. The free tier is 240,000 vCPU-seconds and 450,000 GiB-seconds a month, across the
  billing account. There is no GPU free tier.
- **One comparison is estimated at about 20 minutes:**
  - scoring all 63,310 `test` drawings took 703 s on the RTX 4060;
  - plus the candidate's stability run, the bias report, and the start-up and weight load.
  - **The estimate is about $0.35 at 4 vCPU / 16 GiB, or $0.47 at 8 vCPU / 32 GiB, and $0.22 if
    the CPU and memory fall inside the free tier.** A 30-minute run at 8 vCPU is about $0.70.
- **Idle costs, which are not the job.**
  - The container image in Artifact Registry is about $0.10 per GB-month after the first 0.5 GB. The
    torch + CUDA image was estimated at 6 GB (**about $0.55 a month**) and measured at 10.7 GB
    uncompressed (S6l), which would be about $1 a month. The compressed size in the registry is
    not measured; it is smaller.
  - The candidate weights in Cloud Storage are 0.37 GB each, a cent or less a month.
  - **Total idle: about $1 a month at worst.**
- **Quota.** A project's first L4 deployment in a region is granted 3 GPUs automatically, subject
  to availability, and us-central1 "might require a quota increase request". Check it before S6j.

#### S6h · `register.py`: put a candidate where CI can reach it

- **What.** Upload an S6d candidate's `vision.safetensors` and `manifest.json` to
  `gs://$YIP_ARTIFACT_BUCKET/models/drawing/<run>/`. Record three **comparison aliases**,
  `challenger`, `baseline` and `previous-baseline`, in a small alias file in the bucket, or against
  MLflow runs (the open question on the alias home). Promotion moves `baseline` to the winner and
  the old baseline to `previous-baseline`; rolling back is one alias move.
- **Not the MLflow Model Registry aliases, and named so they cannot be mistaken for them.** These
  comparison aliases say which weights CI compares against. They are not the `candidate` /
  `production` / `rollback` aliases of the MLflow Model Registry, which `src/primer/drawing/register.py` (a stub today) is documented to set, and which stay
  under the training ADR's clause 4 (a run reproducible on Vertex from the area's container) and
  `docs/engineering/model-development.md`'s rule that only a `GATE_RESULT: PASS` run may take the
  registry's `candidate` alias. S6h **extends** that module with the bucket upload and the
  comparison aliases and **does not change** the registry path or its rule. The three names share
  none with the registry's, wherever the open question puts them.
- **Blocked by.** S1 (the artifact bucket, the shared project). The registry home: the MLflow server
  is reachable only through the IAP tunnel, and a CI or cloud job "has no path in" (the open
  question).
- **Unblocked 2026-12-04.** A person created `gs://yip-models` (`$YIP_ARTIFACT_BUCKET`), in
  us-central1 with uniform access and public access prevention; S1 should import it, not recreate
  it. The KAN-38 owner chose the alias home: a JSON file, `models/drawing/aliases.json`, in that
  bucket. Built as `register comparison {upload, seed-baseline, promote, rollback, show}`. Each
  model's folder (`models/drawing/<first 16 hex of the weights' sha256>/`) also keeps the reports S6i
  needs to compare against it. Every command but `show` writes to the bucket, so a person runs it.
- **How a promoted candidate becomes the next baseline.** *Decided 2026-12-04 by the KAN-38 owner:*
  its own reports are reused; S6j does not re-score the baseline each run. `promote` stores the
  winner's `candidate_test` / `candidate_bias` / `candidate_stability` as its reports, and S6i
  (`compare --baseline-candidate <sha256>`, passed on to `bias_report`) accepts a fine-tuned
  baseline only when told its exact weights hash, refusing any other candidate's file as before.
  `promote` also refuses a verdict that was not compared against the current baseline: S6i's
  `baseline_files` must hash to the baseline's stored reports, and its `baseline_candidate` must be
  the baseline's weights. Rolling back is one level: `previous-baseline` is cleared, and older
  baselines stay in the alias file's `history` and their folders.
- **What S6j must pass.** All three of the baseline's stored reports (`--baseline-metrics`,
  `--baseline-bias`, `--baseline-stability`), downloaded unchanged, and `--baseline-candidate` set to
  the baseline record's weights hash unless it is the pretrained encoder. `promote` compares the
  verdict's `baseline_files` with every stored report, so a run without the stability file cannot
  be promoted; and S6i refuses a baseline whose three files are not all the same model.

#### S6i · `primer.drawing.compare`: the comparison as one command

- **What.** One command, given a candidate and the current baseline's stored reports, that:
  - runs `evaluate --candidate` on all of `test` with per-drawing rows, and the candidate's
    stability run;
  - runs `bias_report --baseline`;
  - writes one verdict file: `beats` (strictly higher top-5), `bias_bar` (pass or fail), the
    collapse figures (reported), and the 0.85 target (reported);
  - writes the comparison plots the guidelines' §4 asks for (top-5 and per-country differences,
    as bar charts);
  - logs everything to MLflow.

  It is locally runnable, and S6j wraps it.
- **Blocked by.** Nothing: it builds on S6d-2a's `--candidate` and S6d-2b's `--baseline`.

#### S6j · The CI workflow (its own `.github/` PR)

- **What.**
  - A GitHub Actions workflow, started by a person (`workflow_dispatch`), that executes S6i as a
    Cloud Run job (`yip-eval`, one L4). The job follows `train-vertex`'s Option B (`gcloud run jobs
    create yip-eval`), whose `--cpu 8 --memory 32Gi` is the $0.47 case above; at 4 vCPU / 16 GiB it
    is resized to the $0.35 case.
  - It reads the verdict. On a pass it promotes the candidate (S6h), held for the KAN-38 owner's
    approval through a GitHub environment. On a fail it blocks.
  - It emails the result either way.
- **Agents.** An agent never launches the job (ADR clause 1: a Cloud Run job is "a person's
  action"). So the workflow has **no automatic trigger**, such as "when a candidate is registered":
  that would be unattended spend with no person behind it, and `model-development.md` §9 has model
  CI dispatched by hand. An automatic trigger needs an amendment to the ADR first, and is a named
  prerequisite of any slice that adds one. The workflow runs under the repository's identity.
- **Acceptance, beside the estimate.** The first real run's duration and cost are recorded next to
  the roughly 20-minute estimate above. That estimate rests on the RTX 4060's 703 s; the L4's
  throughput has not been measured, and other full-`test` runs took 757 s and 967 s (the latter with
  `--per-drawing` rows, which S6i needs).
- **Blocked by.**
  - S6h and S6i;
  - CI's GCP credentials (Workload Identity Federation, set up by an admin);
  - GPU quota in the region;
  - the drawing area's container: `src/primer/drawing/Dockerfile` is still a stub (`python:3.11-slim`,
    no CUDA, with `primer.drawing.train` as its ENTRYPOINT, so the eval job overrides the command).
- **Decided (the KAN-38 owner, 2026-12-03).**
  - **S6j stays blocked** until a person has done the steps in
    `docs/runbooks/drawing-candidate-ci-setup.md`:
    - S1's bucket;
    - Artifact Registry;
    - the drawing image;
    - the service accounts;
    - Workload Identity Federation;
    - how the job reaches MLflow (decided 2026-12-04, below);
    - GPU quota;
    - the job definition;
    - the approval environment.
  - **S6h waited for S1's artifact bucket.** That bucket now exists (`gs://yip-models`, created by a person
    on 2026-12-04; S6h's PR, #85, records it), so S6h is unblocked. It is not built against MLflow's registry, whose `candidate` /
    `production` / `rollback` aliases stay reserved for Vertex runs (clause 4).
- **Decided (the KAN-38 owner, 2026-12-04).** `yip-eval` lives in the shared project
  (`young-illustrators-primer`), not a member's `$YIP_COMPUTE_PROJECT`; Keith owns S1's Terraform
  and imports the resources a person created by hand (the runbook's step 1).
- **Decided (the MLflow server's owner, 2026-12-04).** The eval job reaches MLflow by Direct VPC
  egress on a dedicated subnet (`yip-eval`, `10.20.0.0/26`) plus one firewall rule admitting only
  that range to port 5000: option A in the runbook's step 6. Nothing is applied yet; a person
  applies it.
- **Registered production.** It still needs a run reproducible on Vertex from that container
  (clause 4). CI's promotion moves the *comparison baseline*, not the production alias, until that
  exists.

### S6k · Tune the fine-tune, and measure what its settings do

*Added 2026-12-04 at the KAN-38 owner's request.* These meet the course guidelines' §3
(hyperparameter tuning, with the search space and process documented) and the hyperparameter half
of §5 (sensitivity). S6f measured sensitivity to the *input*; nothing yet measures it to the
*training settings*. S6d-2b trained one configuration (cap 0.25, 2,000 steps, learning rate 1e-5,
weight decay 0.01), and `CARD.md` says no search has been run.

**Decisions (the KAN-38 owner, 2026-12-04).**
- **The search space is a grid of learning rate × weight decay:** learning rate {3e-6, 1e-5, 3e-5}
  × weight decay {0, 0.01, 0.1}, 9 trials at 1,000 steps. Everything else stays as S6d-2b's
  `drawing_train_candidate.yaml`. The best configuration is then trained at 2 more seeds, so that
  the spread between seeds gives a noise floor to read every difference against.
- **The country cap stays fixed at 0.25.** It is the bias mitigation (`CARD.md` Slices), not an
  accuracy setting, so the search does not trade it away.
- **Each trial is scored on 5,000 `val` drawings,** the same 5,000 for every trial (`val_seed`
  fixed), so the trials compare on identical drawings. About ±0.4 points of standard error at
  top-5 near 0.9. **Selection is on `val` only, never `test`.**
- **The winner is retrained at 2,000 steps** (as S6d-2b was) and compared on `test` with S6i
  against the pretrained baseline, beside S6d-2b's candidate. Promoting it stays a person's
  `register comparison promote`.

**Cost.** Each trial is one capped local run (training ADR, clause 2: `max_steps` plus a 30-minute
clock), started as its own process so each gets its own clock. At about 0.6 s a step on the RTX
4060, plus two 5,000-drawing `val` checks, a 1,000-step trial is about 13 minutes: 11 trials are
about 2.4 GPU-hours, and the winner's retrain and comparison about 50 minutes more. No cloud spend.
**The worst case is longer:** each of the 11 trials may use its whole 30-minute clock, so the
sweep can run 11 × 30 minutes = **5.5 hours**, against the 2.4-hour estimate.

**Decided 2026-12-05 (Rishi Parekh, in the KAN-38 working session): an agent may start a sweep,
locally or on GCP, with the user's approval.** The approval is the user's, given in the session for
that sweep, and it covers that sweep only. The earlier question was whether an agent may start the
full sweep, or only a person, or a member's own-machine run under the ADR's clause 3. Clause 2 caps
each *trial*, and the sweep chains 11 of them as separate processes, so no single run exceeds the
cap while the whole is hours long; S6b4 had said an agent must not start a 28–80 minute embedding
sweep, and this answer replaces that for sweeps generally.
- **Local** needs only the user's approval: it is clause 2 (each trial capped) plus a person saying
  yes to the whole.
- **GCP is not yet possible for an agent.** The ADR's clause 1 (agents never launch a cloud training
  job) and `guard_cloud.py` with the `deny` rules still stop it. Acting on this decision needs the ADR
  amended and the enforcement changed to allow a launch only after the user's approval, which is a
  separate change that touches a security control, so it is not made here. Until then a GCP sweep
  is launched by a person.
- Not done here: no `--max-trials` option, and `sweep.py`'s docstring still says the question is
  open; both are for the change that amends the ADR.

#### S6k-1 · `primer.drawing.sweep`: run the grid and read it

- **What.** `python -m primer.drawing.sweep --sweep-config configs/drawing_sweep.yaml --data-version
  v1.1 --out <folder> [--mlflow --owner NAME]`:
  - expands the grid into trial configs (the base config with one setting changed each), written
    beside each trial's output, so each trial's exact settings are on disk;
  - runs each trial as `python -m primer.drawing.train` in its own process, with `--mlflow` passed
    through, so every trial is a logged `train` run (if `--mlflow` is given on every invocation of a
    sweep, and one sweep runs per `--out`);
  - skips a trial whose `train.json` records the same settings (its `name` aside) *and*
    `stopped_by: max_steps`, so a stopped sweep resumes; a trial the clock stopped (a laptop that
    slept counts against it) is run again, its short folder kept aside as `.stale-N`; so is a trial
    whose process did not exit 0, which is what a failed `--mlflow` log looks like (a marker
    `<id>.unlogged` sits beside its folder until it does), because that record has no logged run;
  - names each trial's `name` setting after the sweep and the trial, so the logged `train` runs
    (param `train.name`) can be told apart;
  - picks the best by `val_top5_end`, ties to the smaller learning rate, then the smaller weight
    decay;
  - trains the best at the replicate seeds, and reports their spread;
  - writes `sweep.json`: every trial's settings and `val` top-5, the winner, the seed spread, and
    the **main effect** of each setting (its mean `val` top-5 at each value, averaged over the
    other), each read against the seed spread. Two flags travel with it: `balanced` (every grid
    cell completed; if not, the effects are marked "unbalanced" and not read, since a missing cell
    gives a value's mean a different mix of the other setting) and `winner_at_edge` (per setting,
    whether the winner is the smallest or largest value tried, so the best may lie beyond the
    grid). With fewer than two seeds the spread is unknown, not zero, and the sweep warns;
  - writes the winner's config at the winning steps (2,000) for the retrain, and SVG charts (each
    trial's `val` top-5 against the best; each setting's main effect);
  - logs the sweep as a new `tracking.py` kind, `sweep`.
- **Not doing.** Random or Bayesian search; tuning the cap, steps or batch size; any cloud job
  (clause 1: Vertex hyperparameter-tuning jobs stay a person's); selecting on `test`.
  **Why a grid and not Optuna,** which `docs/engineering/model-development.md` names for
  hyperparameter tuning (sections 5 and 8): the space is a 3 × 3 grid, which needs no sampler, and
  each trial must be its own process under clause 2's caps, which Optuna's default in-process
  loop does not do without wrapping. `src/primer/story/CARD.md` ("Optuna arrives with QLoRA") is
  precedent that a grid first is accepted.
- **Proof.** Hermetic tests with a fake trial runner: the grid expands to the right configs; a
  finished trial is not re-run, and one the clock stopped is; the selection and its tie-break; the
  main effects and the seed spread on known numbers, and unknown (not zero) with one seed; the
  `unbalanced` and `winner_at_edge` flags; a failed trial is reported, not selected; typos, a
  `seed` or a fixed setting in an override, or a bad or empty `replicate_seeds`, are refused, and so is an `--out` inside the repository;
  the `sweep` kind's metric and param names.
- **Blocked by.** Nothing.

#### S6k-2 · Run the sweep, retrain the winner, record it

- **What.** Run S6k-1 on the GPU, logged to MLflow; retrain the winner at 2,000 steps; run S6i's
  `compare` against the pretrained baseline. Record the grid, the winner, the seed spread, the
  main effects and the comparison in this plan's Verified facts, and in `CARD.md` (a
  hyperparameter part of Sensitivity, and the tuned candidate's row if it is kept).
- **Not doing.** Promoting or registering anything; that stays a person's.
- **Blocked by.** S6k-1. The MLflow tunnel open for the run.

### S6l · The drawing image, and a Vertex run of the tuned candidate

*Added 2026-12-04 at the KAN-38 owner's request.* The training ADR's clause 4 admits to the
registry only a run reproducible on Vertex AI from the area's container, and every drawing run so
far is a laptop run. This slice makes the container real and prepares the one Vertex run of S6k's
winner, for a person to launch. It also meets the course guidelines' §8.1 (Docker format).

- **What.**
  - **`src/primer/drawing/Dockerfile`**, from a stub to a real build: `python:3.13-slim` plus torch
    2.14.1+cu130 (the member machines' build; its wheels carry the CUDA runtime, so no NVIDIA base
    image), installed first as its own layer so an area on the same first lines can share it in
    Artifact Registry (the other areas are `python:3.11-slim` today, so none does yet; this image
    runs 3.13, which CI does not test), then the package with the `drawing` extra, its Python packages
    held by `constraints.txt` to the versions of image `16a1be2`, whose 300-step container check matched the
    laptop run (the S6k winner's own 0.9440 was measured on a laptop, not in this image). `GIT_SHA` sets `PRIMER_GIT_SHA`.
  - **`primer.drawing.cloud_train`.** `run` trains with a local `--out`, writes `where` and
    `image_uri` into `train.json`, and uploads the folder to `gs://yip-models/runs/drawing/<name>`;
    it exits 3, after uploading, if training stopped by anything but `max_steps`. `log` logs that
    record to MLflow later, from a machine with the tunnel and `MLFLOW_TRACKING_URI`: a Vertex job
    cannot reach the IAP-only server (the CI runbook's option B), which is a different answer from
    the one the MLflow server's owner chose for the CI job (a dedicated subnet), and wants a
    decision on whether this job takes that subnet later.
  - **`tracking.run_tags`** prefers the file's `where` to the logger's environment.
  - **`configs/drawing_train_tuned.yaml`** (S6k's winner at 2,000 steps) and
    **`infra/vertex/drawing-train-tuned.yaml`** (one L4, `YIP_WHERE=vertex`).
  - **`docs/runbooks/drawing-vertex-training.md`**, the person's steps: build, push, launch, log,
    compare.
- **Decisions (the KAN-38 owner, 2026-12-04).** Go ahead with a Vertex run of the S6k winner. The
  base-image and torch downloads were approved. One image per area stays (`model-development.md`);
  sharing the first layers is proposed to the other areas, not imposed.
- **Not doing.** Launching anything in the cloud (clause 1); the MLflow Model Registry push
  (`register.py --run-id` is still a stub); other areas' Dockerfiles; pricing the run and timing
  its first steps on an L4 (KAN-206 prices the run, KAN-207 times it on an L4; the KAN-38 owner's decision of 2026-12-06).
- **Where it runs.** The shared project, `young-illustrators-primer`, as `yip-trainer` (the
  owner's decision of 2026-12-04). `drawing-candidate-ci-setup.md` step 4, "The training service
  account", records the Vertex AI API, the account and its grants, and step 7 the L4 quota
  (granted, 1 in us-central1).
- **Blocked by, for the launch only.** Push to Artifact Registry `yip`, and the launcher's
  `roles/aiplatform.user` (the project owner); then a person's launch.

### S6m · The drawing recogniser as a private worker, served from a member's GPU

*Added 2026-12-07 at the KAN-38 owner's request,* after the app-deployment write-up found that every
stage but this one had a serving story. `build_book` calls `recognizer.analyse(drawing)` in-process
(`src/primer/serving/book.py`), the deployed `yip-api` is a 1 vCPU / 512 MiB placeholder with no
model, and nothing turned the recogniser into something `yip-api` could call.

**Decisions (the KAN-38 owner, 2026-12-07).**
- **A private worker of its own,** not in-process in `yip-api` and not inside `yip-illustrate`.
  The API stays small and scales on traffic.
- **The label path and the character sheet both,** so it returns the whole `Analysis`: the label,
  the description the writer uses, and the character embeddings the illustrator uses.
- **Served from the member's laptop GPU, for now.** First choice was a Cloud Run GPU service that
  scales to zero. Two quota facts ruled it out: the project's RTX PRO 6000 quota is one GPU
  (1000 milli-GPU), which `yip-illustrate` uses, and L4 quota for Cloud Run was denied. A tunnel
  (Cloudflare Tunnel or ngrok) gives the laptop a public HTTPS address with no open port. The same
  worker runs on Cloud Run if quota is granted (with `--host 0.0.0.0` and its `--audience`; the
  runbook has the flags).
  - **It serves only while the laptop is on.**
  - **Drawings reach a personal machine,** so use synthetic or consented ones only (KAN-94).

**What (built in #134).**
- **`src/primer/drawing/worker.py`:** `GET /healthz`, `GET /readyz` and `POST /v1/drawings:analyse`,
  on `illustration/worker.py`'s standard-library pattern.
  - **Input and output:** the drawing's bytes are the body (`DrawingRecognizer.analyse` takes
    bytes, and they never go in a URL), and the `Analysis` comes back as JSON.
  - **The caller check:** a laptop has no Cloud Run invoker check, so the worker verifies a
    Google-signed identity token itself (the audience, plus an allowed caller defaulting to
    `yip-api`'s account). Everyone else gets 401. It listens on loopback, for the tunnel.
  - **Privacy:** one log line per request, with no drawing, label, description or reference. Crops
    and masks go under content-hash names.
- **`src/primer/drawing/client.py`:** `RemoteRecognizer`, a `DrawingRecognizer`, so `build_book` is
  unchanged. It reuses the identity token and no-redirect transport in `src/primer/_http.py`.
- **`src/primer/drawing/wire.py`:** the `Analysis` to and from JSON, one module for both sides.
- **Weights:** at load the worker resolves `baseline` through
  `gs://yip-models/models/drawing/aliases.json` (S6h). It downloads the weights once, compares their
  sha256 with the model's record (a cached file too; a mismatch is refetched once, then refused), and
  reports which model answers. `--weights-folder` takes a local folder instead.
  **The KAN-38 owner promoted the tuned S6k candidate on 2026-12-07:** `baseline` is
  `0254249274d310d4` (test top-5 0.9440), with `previous-baseline` the pretrained model. So the
  worker serves the tuned model through the alias. The promotion's checks passed: the verdict was for
  the challenger's weights, and against the stored baseline's exact reports.
- **`docs/runbooks/drawing-worker-setup.md`:** tunnel, worker, outside check, hand-off to `yip-api`,
  and the Cloud Run steps for later.

**Not doing.** Wiring `RemoteRecognizer` into `yip-api` (S9 / KAN-136); the uploads bucket
(`gs://yip-user-content`, the app-database work); real children's drawings before KAN-94; a serving
image for Cloud Run (a follow-up once quota exists).

**Blocked by.** Nothing for the code. For serving: a person runs the tunnel and the worker, and gives
`yip-api`'s owner the address.

**Proof.**
- **Hermetic tests** (`tests/drawing/test_drawing_worker.py`, run `pytest` for the count):
  - the routes and their auth (401 without the gateway's token, on `/readyz` and the analyse route);
  - no drawing, label or reference in any log line;
  - the wire round trip;
  - the client's request and its model pinning;
  - the real HTTP server on localhost;
  - the token verifier;
  - alias resolution and the content-hash artifacts.
- **A measured run on the member's RTX 4060** (2026-12-07): the real character sheet behind
  `Worker.handle`, on 30 held-out kiddraw drawings:
  - **through the live `baseline` alias** (pretrained): 30 of 30 answered, each with a character
    and a description, 0.65 s mean and 0.85 s p95, 2.02 GiB peak VRAM, 42 s to load;
  - **from the tuned S6k weights:** 30 of 30, 0.61 s mean and 0.72 s p95, 2.78 GiB, 11 s to load.

### S7a · Illustration model, pretrained baseline

*size: small*

`src/primer/illustration/model.py` and `sketch.py`: `IllustratorModel` behind the merged
`Illustrator` contract. Each page loads the child's sketch (the in-memory bytes, or re-read from a
`gs://` or `file://` `drawing_ref`), turns it into a white-on-black square control image, and runs
SD 1.5 + ControlNet-Scribble v1.1 at the pinned revisions and settings in
`configs/illustration_baseline.yaml`. The page is written to a local folder under a random name and
returned as a `file://` `image_ref`. The diffusion stack is the `illustration` extra; CI does not
install it, and the tests use a recording fake pipeline.

- **Why separate** — the model can be built and proved locally now; S7b needs S1's bucket and GPU
  quota, which are person-only and not in place.
- **Acceptance** — the tests in `tests/illustration/` pass with no weights or network; `python -m
  primer.illustration.smoke` produces one 512×512 page from a synthetic sketch with the cached weights.
- **Not in this slice** — IP-Adapter on `characters` (pages return `identity=None`), the style LoRA,
  reposing, the consistency score (`consistency()` raises), GCS output, the GPU container, the first
  storybook reference image (open with KAN-38), and the generated-image safety check (KAN-94).
- **Depends on** — nothing. **Jira** — KAN-42.

### S7b · Illustration worker on Cloud Run

*size: medium, split into S7b-1 to S7b-4 on 2026-12-05 (Decisions)*

S7a's model behind a GPU worker: pages written to GCS, a container for Cloud Run with an L4 GPU.

**Before `build_book` can use `IllustratorModel`, `consistency()` must work.** `build_book` calls it on
every book, and in S7a it raises `NotImplementedError`, so wiring the model in now would fail every
book even though `isinstance(model, Illustrator)` passes. Stage 6's `ConsistencyScorer` exists.
KAN-105 tracks wiring it into `IllustratorModel.consistency()`. **2026-12-06:** wired by KAN-105's PR.
`consistency()` scores pages against parent-approved references only. A book without one scores 0.0
with no verdict and loads no embedder, and `build_book` completes a book with `IllustratorModel`
(`tests/illustration/test_illustrator_model.py`). The deployment uses the registered `scorer.json` named
by `$PRIMER_CONSISTENCY_SCORER`, or else the pinned CLIP B/32 baseline with no threshold.

- **Acceptance (all of S7b)** — `clip_consistency` reported; p95 time per page measured on staging.
- **Depends on** — S1, S7a, a working `consistency()` (above), and KAN-94 before any real child's
  drawing is illustrated. **Jira** — KAN-42.

#### S7b-1 · The worker and its GPU image, proved locally

*size: small*

`src/primer/illustration/worker.py`: `yip-illustrate`'s HTTP contract, with no cloud. `GET /healthz`
(liveness; 503 once the weights failed to load), `GET /readyz` (the startup probe; 503 while loading,
then 200 with the `ModelVersion`), and `POST /v1/pages:illustrate`, one page per request:

```
request   {page_index: 0..31, page_text, drawing_ref: "gs://…", style?: "crayon", subject?}
200       {illustration: Illustration, model: ModelVersion, generate_ms}
400 bad request · 413 body over 16 KiB · 422 unusable drawing · 503 not ready · 500 generation failed
```

The drawing travels by reference only; a `sketch` field is refused by name. `file://` refs are
refused unless the worker is started with `--allow-file-refs` (local development). `IllustratorModel`
writes pages under a `gs://` prefix as well as a local folder. `ModelVersion` is the settings file's
SHA-256 plus the pinned revisions, the stage's versioned artifact (it trains nothing). One JSON log
line per page request (route, status, latency, config hash; never the text, subject or reference),
which S12's log-based metrics read. The `Dockerfile` becomes the CUDA image: drawing's shared torch
layer, `.[illustration,consistency]`, the worker as the default command.

- **Acceptance** — `tests/illustration/test_worker.py` passes with no weights, bucket or network
  beyond loopback; the worker serves a real page from the cached weights locally (Verified facts).
- **Not in this slice** — the weights mirror and registration (S7b-2), any cloud resource (S7b-3), the
  `yip-api` client and image URLs for the browser (S7b-4), `consistency()` (KAN-105), the image
  safety check (KAN-94).
- **Depends on** — S7a. **Jira** — KAN-42 (the Dockerfile half of KAN-143).

#### S7b-2 · Weights in the registry

*size: small*

Mirror the two pinned Hugging Face snapshots to `gs://$YIP_ARTIFACT_BUCKET/models/illustration/<config
sha256>/hf/` and register the config in MLflow as `primer-illustration` with the `candidate`,
`production` and `rollback` aliases, as `speech/register.py` does for its pinned pretrained
weights. `register.py` stops being a stub. Cloud Run mounts the mirror read-only at `/hf` through
Cloud Storage FUSE with `HF_HUB_OFFLINE=1`, so a cold start never reaches the Hub and the served
weights are exactly the registered ones.

- **Acceptance** — `register.py` tested hermetically; the worker loads offline from a read-only
  copy of the cache (to verify: whether `huggingface_hub` writes lock files under a read-only `HF_HOME`).
- **Depends on** — S7b-1; the upload and the alias moves are a person's (bucket writes), as in S6h.
  **Jira** — KAN-42.

#### S7b-3 · `yip-illustrate` on staging

*size: medium*

Build the image into Artifact Registry `yip`, have a person create the first revision (private, L4,
`--concurrency 1`, `--min-instances 0`, `--max-instances` under the quota, startup probe on `/readyz`,
the FUSE mount from S7b-2), then canary later revisions with `deploy_canary.sh`. `smoke_test.sh`
gains a page request for `yip-illustrate` against a synthetic sketch in the drawings bucket. Measure
load time, p50/p95 per page and cost per page on the L4, and record them under Verified facts.

- **Acceptance** — one canary, smoke PASS, promotion and rollback, each run once and recorded.
- **Depends on** — S7b-2, the cloud prerequisites (Open questions, 2026-12-05), KAN-94 before any real
  child's drawing. **Jira** — KAN-42.

#### S7b-4 · `yip-api` calls the worker

*size: small*

An `Illustrator` that calls `/v1/pages:illustrate` with an identity token, for `yip-api` to pass to
`build_book` (KAN-136), and the browser-facing form of `image_ref` (Open questions, 2026-12-05).

`client.RemoteIllustrator` adapts `PageClient` to the complete `Illustrator` signature. It requires
a durable `gs://` upload before making a page call; raw sketch bytes and character embeddings are
not sent to the worker. A required book-consistency callback delegates to KAN-105's implementation,
including its approval policy and single monitoring record, without copying the scorer. The
caller may set a canonical token audience separately from the tagged canary URL. No fallback score
or retry is supplied. Hermetic tests exercise `build_book` through the adapter and verify the exact
reference/page/character handoff; this proves composition, not real-model quality. KAN-136 still
owns persistent jobs, authorization and the browser media route, and KAN-105 must land before its
real consistency callback is used.

- **Depends on** — S7b-3, S9, KAN-105. **Jira** — KAN-42 with KAN-136.

### S8 · Narration v0

*size: small*

`src/primer/speech/`: Piper or Kokoro on CPU with word timestamps for read-along highlighting.

- **Acceptance** — a page of text returns audio plus word timings; runs on a CPU Cloud Run instance.
- **Owner's decision, 2026-12-06** — this slice is built, and it is what narrates a book. The
  browser's `speechSynthesis` in `app/` is a stand-in that does not survive the first real book.
  Narration is stored under the `store_narration` consent scope; the child's own recorded voice is
  not stored at all, and the two must not be run together in the schema or in `speech/`.
- **Depends on** — nothing. **Jira** — KAN-43.

### S9 · Serving API

*size: large (split if review needs it)*

`src/primer/serving/`: FastAPI `yip-api` (parent settings, book request, status, `/healthz`,
`/v1/books:dryRun`), Pub/Sub fan-out to the workers, **Postgres for books and settings**
(2026-12-06: was Firestore), reached through the schema and migrations S-db13 owns. Adds
`src/primer/serving/AGENTS.md` (what must never be logged), the later slice listed in
`ai-coding-framework`.

- **Acceptance** — the dry-run endpoint returns a complete fake book in tests; `privacy-guard` passes.
- **Depends on** — S5, S8 (fakes are fine for S6, S7a, S7b). **Jira** — KAN-136 (the KAN-136 owner,
  2026-12-07: S9 is KAN-136, split into sub-slices under it).

#### S9a · The gateway: `/healthz`, `/v1/books:dryRun`, and drawings through the drawing worker

*size: medium.* KAN-136's own acceptance, plus the drawing route (the KAN-136 owner, 2026-12-07).
Stacked on S6m (#134), whose `RemoteRecognizer` it calls.

- **What.** `src/primer/serving/app.py` (FastAPI):
  - `GET /healthz`;
  - `POST /v1/books:dryRun`, which is `build_book` on the six areas' Fakes with the smoke fixture's
    shape (`StoryGenerationError` is a 502 with a fixed message, KAN-121);
  - `POST /v1/drawings?child_id=` (`{image: <data URL>}`, `app/js/api.js`'s shape), which goes to
    the drawing worker through `RemoteRecognizer` when `DRAWING_WORKER_URL` is set, and answers 503
    otherwise. It returns `{drawing_id, description, characters: [{label, confidence, body_type,
    candidates}]}`, never the embedding, keypoints, crop or mask. `drawing_id` is the `drawings` row's
    uuid (S9f; it was a truncated content hash, which made the id a fingerprint of the drawing).

  Also:
  - `src/primer/serving/AGENTS.md`: what is never logged. One JSON line per request: method, route
    template, status, latency. The uvicorn access log is off.
  - A `serving` extra (FastAPI, uvicorn).
  - `infra/serving/Dockerfile`: CPU, non-root, one worker, `--no-access-log`. It sits under
    `infra/`, because `checks-by-type` smoke-tests `src/primer/<area>/Dockerfile` by importing
    `primer.<area>.train`.
  - `infra/serving/service.yaml`, and a `SMOKE_URL` override in `smoke_test.sh` so the smoke test
    can run against a local container.
- **Decided (the KAN-136 owner, 2026-12-07).**
  - **`yip-api` deploys private until sessions and consent exist** (app-database S3b/S4). No public
    invoker: with no consent check yet, a public `/v1/drawings` would let anyone send images to the
    drawing worker, which runs on a member's laptop.
  - **`child_id` is required but not checked;** only synthetic or consented drawings (KAN-94).
  - **A `serving` extra, not `demo`.**
- **Not doing.** Sessions, consent, Postgres, the book job flow (`POST /v1/books` 202 + polling),
  media and signed URLs, the illustration worker, Pub/Sub. Each is a later S9 sub-slice, or
  app-database S2b/S3b/S4.
- **Acceptance.** Tests on the Fakes; `smoke_test.sh` passes against a local container; the image
  builds in `checks-by-type`.

#### S9g · Illustrated pages, one at a time, approved with the story

*size: medium.* The first slice of S9b: `yip-api` calls `yip-illustrate`. Stacked on the media
route (#183), which records a book's `drawing_id` and serves bytes from our own origin.

- **Target behaviour.**
  - `POST /v1/books/{book_id}/pages/{idx}:illustrate`, **behind the parent gate**, for a book
    that is `ready` and in review (`awaiting_review` or `changes_requested`). It composes
    `gs://$DRAWINGS_BUCKET/<the book's drawing object>`, calls the worker once through
    `illustration/client.PageClient`, records the stored page's object name on `pages.illustration_object`,
    and answers `{page_index, image_ref, alt_text}`. A page that already has a picture is answered
    from the row with no worker call, so a reload costs nothing.
  - `GET /v1/media/pages/{book_id}/{idx}` serves that picture with `media.py`'s ownership join and
    headers. **An approved book's pictures are readable signed in; anything else needs the gate**
    — the same rule `GET /v1/books/{id}` applies to the text.
  - `book_view`'s `illustrations` lists the pages that have one, as same-origin URLs.
  - The parent's review screen asks for each page's picture in turn and shows it beside the text;
    the child's reader shows a page's picture when the book has one and the child's own drawing
    otherwise. **The child's screen never asks for a picture to be made.**
- **Decided (owner, 2026-12-08; see Decisions).** On demand, one page per request; pictures are
  approved with the story as one book.
- **Not doing.** Illustrating during the build or in the background; covers and thumbnails;
  consistency scoring (needs torch in the gateway image); deleting a rewrite's superseded pictures
  from the bucket (the orphan sweep already owed for drawings); creating the pages bucket or any
  IAM (a person's: see the runbook).
- **Settings.** #150's names, so its factory and this one can become one when both are merged:
  `ILLUSTRATION_WORKER_URL`, `ILLUSTRATION_WORKER_AUDIENCE`, `ILLUSTRATION_CONFIG_SHA256`,
  `ILLUSTRATION_TIMEOUT_S`; plus `ILLUSTRATIONS_BUCKET`, the generated-images bucket the worker
  writes to, which is **not** the drawings bucket (owner, 2026-12-08). A page stored anywhere else
  is refused. Off (503) unless the worker URL, the config hash and both buckets are set.
- **Acceptance.** Hermetic tests with a migrated database, real sign-in and gate cookies, a fake
  object store and a fake page client: the gate and ownership refusals, an approved book's
  pictures readable without the gate and an unreviewed book's not, no worker call for an approved
  book or a page that already has a picture, the worker's failures mapped to fixed answers with
  the book untouched, and a page from another bucket refused. `pictures.py` writes no log line of
  its own; a failure sets a fixed label that `app.py`'s middleware logs beside the route template.
- **Depends on.** #183 (and through it #169, #170). **Jira** — KAN-136.

### S10 · Build and canary deploy

*size: medium*

Dockerfiles, Cloud Build, and the `deploy-cloud-run` scripts wired for `yip-api`, `yip-story`,
`yip-illustrate`, `yip-tts` on staging.

- **Acceptance** — a canary at 10%, a passing smoke test, promotion, and a rollback have each been run
  once on staging and recorded under Verified facts.
- **And the migration job** (#131 review, F16), because no other slice owns it: a Cloud Run Job
  that runs `alembic upgrade head` as **`yip-migrate`**, to completion, *before* traffic shifts —
  the ordering the connection arithmetic in `app-database` assumes. Its environment sets
  `PRIMER_DML_ROLE` to `yip-api`'s database-user name; without it the migration refuses to run,
  by design. Acceptance checks the privilege rather than the revision:
  `has_table_privilege('<dml role>', '<a real table>', 'INSERT')` is true after the job, since
  Alembic records a revision as applied whether or not it granted anything.
- **And the first canary answers a question the sizing rests on**: whether Cloud Run applies
  `max-instances` per revision or per service. Record it in Verified facts
  (`app-database` decision 2 assumes per revision, and says it is unverified).
- **Depends on** — S1, S9. **Jira** — to create.

### S11 · CI eval gate (own PR, `.github/` rules apply)

*size: small*

A workflow that runs the golden gate with fakes on every PR and with real models nightly; warn-only
first, as `docs/engineering/ci.md` requires for new gates.

- **Depends on** — S2. **Jira** — to create.

### S12 · Monitoring and alerts

*size: small*

Cloud Monitoring alert policies and an SLO in Terraform: 5xx rate, p95 latency, GPU instance count,
budget, safety-flag log metric. Email routing, not Slack.

- **Depends on** — S1, S10. **Jira** — to create.

### S13 · Parent settings and reader web app v0

*size: medium*

`app/`: parent settings form and a page-turning reader with read-along highlighting.

- **Depends on** — S9. **Jira** — to create.

### S14 · Data pipeline in the cloud (decision first)

*size: small*

Choose: Managed Airflow (Gen 3, which now runs Airflow 3) for the existing DAGs, or Cloud Run Jobs plus
Cloud Scheduler calling the same `orchestration.py` functions. Record the choice as an ADR.

- **Depends on** — S1. **Jira** — to create.

## Status

| Slice | State | PR | Notes |
|---|---|---|---|
| S1 | in progress | | `infra/*.tf` adopts the hand-made resources through import blocks (`infra/README.md`); a read-only plan on 2026-12-08 showed 103 to import, 0 to add, change or destroy. Not applied: the apply and the state backend are a person's. KAN-165 |
| S2 | merged | [#11](https://github.com/keithfernandes12/young-illustrators-primer/pull/11) | golden set + runner + gate done on fakes; real-model evaluation still open. Unblocks S3–S6, S11 |
| S3 | not started | | |
| S4 | in progress | | the policy blocklist, the label check and the real classifier wired into `yip-api` in place of a Fake that flagged nothing. The toxicity classifier (the second net) is open; the golden metric is reported rather than relied on, and waits on KAN-41's red-team set. KAN-41 |
| S5 | in progress | [#36](https://github.com/keithfernandes12/young-illustrators-primer/pull/36) | detailed in `story-generation-llm`. Its M1 merged 2026-11-16 as `c4b4f97`: the ages 3–5 pipeline on zero-shot Qwen2.5-0.5B / 1.5B-Instruct, nothing selected (best target-word inclusion 0.20 against 0.95). `story-generation-llm` S1–S6 not started. KAN-39 |
| S5b | not started | | Vertex GPU job; detailed in `story-generation-llm` (S7–S9). KAN-39 |
| S6a | merged | [#18](https://github.com/keithfernandes12/young-illustrators-primer/pull/18) | zero-shot SigLIP 2 baseline; its `drawing_top5_acc` is measured in S6c |
| S6b | merged | [#19](https://github.com/keithfernandes12/young-illustrators-primer/pull/19) | `render_strokes` + config + PNG; numpy only, so CI covers it. KAN-87 |
| S6b1 | merged | [#31](https://github.com/keithfernandes12/young-illustrators-primer/pull/31) | `prepare_drawing` + `augment_canvas`, numpy only, wired into the encoder; binarising is local after two global thresholds failed on real drawings. Unblocks S6b2 and S6c2. KAN-31 |
| S6b3 | merged | [#29](https://github.com/keithfernandes12/young-illustrators-primer/pull/29) | strata and two samplers, measured over the real 174,981 rows. KAN-117 |
| S6b4 | not started | | **spike, person-only**: waits on S6b3, S6a and KAN-24, plus DINOv2 and a captioner that no slice supplies. Can only add a stratum. KAN-166 |
| S6b2 | merged | [#32](https://github.com/keithfernandes12/young-illustrators-primer/pull/32) | `data.py`: hashed 80/10/10 split of v1.1 (506k/63k/63k), rendered on demand through `render_strokes` → `augment_canvas` (train only) → `prepare_drawing`. Unblocks S6c |
| S6c | merged | [#37](https://github.com/keithfernandes12/young-illustrators-primer/pull/37) | baseline `drawing_top5_acc` **0.5436** over all 63,310 rendered test drawings (GPU, bf16) under the prompt `a child's drawing of a {label}.` (switched 2026-11-16; was 0.4956 under the model card's prompt): gate FAIL against 0.85, chance 0.0145. MLflow run `b72bc442`, superseding `c2b68187`, in `yip-drawing`. The gate's number, not the product's. KAN-38 |
| S6c2 | merged | [#33](https://github.com/keithfernandes12/young-illustrators-primer/pull/33) | 1,000 frozen drawings (unstratified), four variants: under the model card's prompt, top-1 moves 25% / 50% / 41% between adjacent variants and over half the drawings come out `squiggle`; under the shipped prompt (re-measured 2026-11-16) 34% / 66% / 50% and the most common answer is `The Great Wall of China`. Reproduces exactly. KAN-109 |
| S6c3 | merged | [#44](https://github.com/keithfernandes12/young-illustrators-primer/pull/44) | `evaluate.py --mlflow --owner` for accuracy and stability through `tracking.py`; refuses probes, owner-less runs, a missing `MLFLOW_TRACKING_URI` and colliding names. Round-tripped on the real server. KAN-38 |
| S6g | merged | [#45](https://github.com/keithfernandes12/young-illustrators-primer/pull/45) (`a7293b1`) | bias report: 9 of 54 judged countries differ from their label mix (Holm, 5%): US −2.5, GB −3.2, JP +11.7 …; categories 0.00–0.996. Mitigation proposed for S6d. KAN-38 |
| S6d-1 | merged | [#75](https://github.com/keithfernandes12/young-illustrators-primer/pull/75) | merged 2026-12-03 as `95958a4`. logged run `c4f1581b` at head `42ca87c`: 300 steps in 331 s, loss 7.72 → 3.06, val-subset top-5 0.555 → 0.832, 5.27 GB peak VRAM (wiring, not quality); the earlier logged run `57ea62b5` (at `66f8d0e`) agrees. `train.py` with config caps (`max_steps`, 30-min clock from process start), SigLIP sigmoid loss on the vision tower, scored by the arithmetic `SiglipEncoder` uses, logged as kind `train`. KAN-38 |
| S6d-2a | merged | [#78](https://github.com/keithfernandes12/young-illustrators-primer/pull/78) | merged 2026-12-03 as `2dad6a4`. GPU check (on `1a67a91`): candidate loads exactly, top-1 = training path on 64/64, cap set the US's expected share to 0.25. `SiglipEncoder(candidate=…)` and `evaluate --candidate`, with the candidate's identity in every result; `max_country_share` in `drawing_train.yaml` (off by default) sampling through `capped_weights`. KAN-38 |
| S6d-2b | merged | [#80](https://github.com/keithfernandes12/young-illustrators-primer/pull/80) | merged 2026-12-03 as `623642e`. capped candidate (0.25, 2,000 steps): **`drawing_top5_acc` 0.9249** on `test` (base 0.5436, target 0.85); bias bar passes (only SA still named); stability mostly up (one pair's top-5 overlap down), confidence down, concentration up on children's drawings (31% "yoga"). Agent run, not a registration. KAN-38 |
| S6e | merged | [#35](https://github.com/keithfernandes12/young-illustrators-primer/pull/35) | `sheet.py`: Florence-2 + SAM 2.1 + ViTPose beside SigLIP 2; every field filled on 82/82 real sheets; two figures found as two on 12/20. Unblocks KAN-42 |
| S6e2 | merged | [#79](https://github.com/keithfernandes12/young-illustrators-primer/pull/79) | merged 2026-12-03 as `c2c9a83`. `min_mask_share: 0.15` in `drawing_sheet.yaml`, from SAM mask share over the 82 real sheets (median 0.379, no natural break); all 11 below it miss the annotated figure, so 11 sheets now keep their unmasked box. Must land before the first consumer of `mask_ref`. KAN-38 |
| S6f | merged | [#39](https://github.com/keithfernandes12/young-illustrators-primer/pull/39) | sensitivity: stroke drop, line width, erasure, prompt template, occlusion; paired bootstrap intervals; runs on `val`. Also carries the prompt switch to `a child's drawing of a {label}.` (S6c 0.5436 on `test`, S6c2 re-measured). Re-run under it: strokes -14.7 / -21.8, 7 px -2.5. KAN-38 |
| S6f2 | merged | [#46](https://github.com/keithfernandes12/young-illustrators-primer/pull/46) | merged 2026-11-23 as `2d3f077`. `sensitivity --mlflow` through `tracking.py` as kind `sensitivity`, with the shared `--owner` and early refusals; metric names unchanged (98 = 98 on a real run, values identical). Round-tripped on the real server (run `8abefd45`; all 96 of `dfaee7e2`'s metrics reproduced exactly). KAN-38 |
| S6g2 | merged | [#74](https://github.com/keithfernandes12/young-illustrators-primer/pull/74) (`3362438`), stacked on #45 | real round trip done, with the rows: run `f4dd9b8c` in `yip-drawing-scratch`, 3,825 metrics, `eval/rows.csv.gz` byte-identical. log S6g's bias report through `tracking.py` as a fourth kind (`bias`), and give `bias_report` the shared `--mlflow` / `--owner`. Stacked on #45 (S6g); S6f2 merged (#46). KAN-38 |
| S6g3 | merged | [#77](https://github.com/keithfernandes12/young-illustrators-primer/pull/77), stacked on #76 | m/(m−1) variance, calibrated 4.3–5.2% at every simulated size; TH no longer named (8 of 54). calibrate the label-mix test's variance per label (KAN-135), re-derive the named countries and `CARD.md` from a GPU re-score at `bb15acc` (run `f4dd9b8c`'s rows file differed; see the 2026-12-03 Verified fact); stacked on #76, merges before S6d-2. Below the threshold: warn, not refuse (decided 2026-12-02). KAN-135 |
| S6h | merged | [#85](https://github.com/keithfernandes12/young-illustrators-primer/pull/85) | merged 2026-12-04 as `7078542`; S6i gained `--baseline-candidate` so a promoted candidate's own reports are the next baseline. `register.py`: candidate weights and manifest to `gs://yip-models`; `challenger` / `baseline` / `previous-baseline` comparison aliases in `models/drawing/aliases.json`. Built and tested hermetically; nothing is in the bucket yet: the seed and first upload are a person's. KAN-38 |
| S6i | merged | [#82](https://github.com/keithfernandes12/young-illustrators-primer/pull/82) | merged 2026-12-04 as `f38a15b`. verdict on the real candidate: PROMOTE (top-5 0.9249 vs 0.5436, bias bar passes; MLflow `555654bd`). `primer.drawing.compare`: test top-5 + stability + bias bar against the baseline, one verdict file, comparison plots, MLflow. KAN-38 |
| S6j | not started | | CI workflow running S6i as a Cloud Run L4 job (about $0.35–0.47 a run, idle under $1 a month); promotes on a strictly higher top-5 and a passing bias bar, after owner approval. Blocked by S6h, S6i, CI credentials, GPU quota, the drawing container. KAN-38 |
| S6k-1 | merged | [#88](https://github.com/keithfernandes12/young-illustrators-primer/pull/88) | merged 2026-12-06 UTC as `e2e761d`. `primer.drawing.sweep`: learning rate × weight decay grid (9 trials at 1,000 steps), 2 seed replicates, selection on 5,000 `val` drawings, main effects, `sweep` tracking kind. KAN-38 |
| S6k-2 | merged | [#89](https://github.com/keithfernandes12/young-illustrators-primer/pull/89) | merged 2026-12-06 UTC as `4ff5d9c`. builds on [#88](https://github.com/keithfernandes12/young-illustrators-primer/pull/88) (merged). sweep run (`06948932`): at 1,000 steps learning rate is the setting (8.9 `val` points against a 0.96-point seed range), no clear weight-decay effect detected in this grid (0.09); winner lr 3e-5 / wd 0.1, at the grid's edge. Retrained at 2,000 steps: **`drawing_top5_acc` 0.9440** on `test` (S6d-2b 0.9249: +1.9 points, one seed each, most plausibly the learning rate with step count; no clear weight-decay effect was detected at these budgets), bias bar passes (only SA named), PROMOTE **against the zero-shot baseline**; S6i was not run against S6d-2b, so the bias bar against it is not checked; kiddraw 0.5713 (S6d-2b 0.5679); `yoga` concentration 36% (S6d-2b 31%), reported. KAN-38 |
| S6l | in progress | branch `feat/KAN-38-drawing-image` | the real drawing image (torch 2.14.1+cu130), `cloud_train` (train, stamp `where`, upload; log later), the tuned config, a one-L4 Vertex job spec and its runbook. Image `16a1be2` (10.7 GB) trains in a container on the local GPU: 300 steps, val top-5 0.5527 to 0.8320, as S6d-1 on the laptop. The launch is a person's, blocked on the launcher's `roles/aiplatform.user` and on the shared-project setup landing. KAN-38 |
| S6m | in review | [#134](https://github.com/keithfernandes12/young-illustrators-primer/pull/134) | the drawing worker (`/v1/drawings:analyse`, its own Google-token check, weights through the `baseline` alias) and `RemoteRecognizer`; served from the member's GPU through a tunnel, after RTX PRO 6000 quota (1, used by `yip-illustrate`) and L4 quota (denied) ruled out Cloud Run (owner, 2026-12-07). Measured on the RTX 4060: 0.6 s a drawing, 2.0–2.8 GiB. Runbook `drawing-worker-setup.md`. KAN-38 |
| S7a | merged | [#13](https://github.com/keithfernandes12/young-illustrators-primer/pull/13) | merged 2026-11-14 as `741d798`. pretrained SD 1.5 + ControlNet-Scribble, one page, local output; synthetic inputs only until KAN-94 |
| S7b-1 | merged | [#95](https://github.com/keithfernandes12/young-illustrators-primer/pull/95) | merged as `77347e7`; worker, routes and CUDA image; synthetic RTX smoke recorded below |
| S7b-2 | merged; release acceptance open | [#96](https://github.com/keithfernandes12/young-illustrators-primer/pull/96) | merged as `7ff601c`; immutable package mirrored and checked; quality-approved registry publication awaits real evaluation |
| S7b-3 | synthetic staging procedure verified; release gate open | [#97](https://github.com/keithfernandes12/young-illustrators-primer/pull/97) merged; [#117](https://github.com/keithfernandes12/young-illustrators-primer/pull/117) follow-up | RTX six-page sample 15 s, slowest page 8.228 s (n=6 nearest-rank p95, the cold first page); staging promotion/rollback verified with a drain step; quality/full-book acceptance and ongoing release budget open |
| S7b-4 | adapter merged; integration open | [#119](https://github.com/keithfernandes12/young-illustrators-primer/pull/119) | merged 2026-12-06 UTC as `5b49da8`. RemoteIllustrator and canonical token audience tested; KAN-136 jobs/media, caller IAM and KAN-105 remain dependencies |
| S8 | not started | | |
| S9 | in progress | KAN-136 | split into sub-slices (owner, 2026-12-07). **S9a** (gateway: `/healthz`, `/v1/books:dryRun`, `/v1/drawings` via the drawing worker; private deploy) merged in [#139](https://github.com/keithfernandes12/young-illustrators-primer/pull/139) as `4fe2fb5`. **S9b–S9e** are named in "What must be running to build one book"; S9c (the story client, #147) goes first, because S9b needs a `gs://` drawing handle. **S9f** — the upload path S9b was recorded as waiting on, and the slice this row's own note called "a slice of its own" — makes `/v1/drawings` store the bytes and write the `drawings` row. The row keeps the bare object name (`drawings/<uuid>`), not a handle: S9b composes `gs://$DRAWINGS_BUCKET/<name>`, which `tests/serving/test_objects.py` checks is a handle `RemoteIllustrator` accepts. The media route that serves the bytes back to the page follows it. **The web app could not reach any of it**: `app/js` sent a password to `/v1/gate:check`, which takes `{pin}`, and never called `PUT /v1/gate/pin`, so the gate could not open and no profile could be created; and it showed a code box where the gateway emails a link. Both fixed in [#171](https://github.com/keithfernandes12/young-illustrators-primer/pull/171), which also moves the harness to a PIN so the two servers agree. KAN-136 |
| S9g | in review | KAN-136 | the first slice of S9b: `serving/pictures.py` draws one page per request behind the parent gate while a book is in review, stores it on `pages.illustration_object`, and serves it from `/v1/media/pages/…`; an approved book's pictures reach the child, nothing else does (owner, 2026-12-08). Stacked on #183. Ships off: switching it on is a bucket, grants and the worker's GPU route, all a person's (`illustration-deployment`). KAN-136 |
| S10 | not started | | |
| S11 | not started | | |
| S12 | not started | | |
| S13 | merged | [#101](https://github.com/keithfernandes12/young-illustrators-primer/pull/101) | merged 2026-12-07 UTC as `968b0bc`. KAN-163, KAN-164. The web app and its demo harness. Built without S9: `app/js/api.js` calls `/v1/...` and `tools/demo/` answers it over SQLite with mock models, so the surfaces exist before the API does. Any work on `app/` goes through the `kids-ux` and `web-design-guidelines` skills. |
| S14 | not started | | |

## Decisions

**2026-12-08 (owner, Rutvij Surti, in the session that built S9g)** — **Pages are illustrated on
demand, one per request, and a book's pictures are approved together with its story.** The
worker draws one page per call (about 7 s on the GPU revision, about 600 s on the CPU one), and
a build in `library.py`'s daemon thread would not survive twenty minutes of them on a service
with `min-instances 0` and a throttled CPU; a single page inside a request keeps its CPU. On
KAN-94, which is not built: no generated image reaches a child before a parent has seen it.
Pictures are made while the parent reviews the book behind the gate, and the parent's approval
covers text and pictures together, so the child's reader only ever shows pictures already stored
for an approved book and has no way to ask for a new one. This extends #169's rule for text to
pictures; it does not replace KAN-94's safety check, which is still owed before real use.

**2026-12-08 (owner)** — **The subject label is judged against its own short list, not the
policy.** `serving/book.py` checks the request and the story against the 15-category policy,
which is right for free text. The label is not free text: it comes from the recogniser's closed
vocabulary, so the values that must never become a picture are few, known and enumerable, and
`safety/labels.py` lists them (knife, dagger, machete, gun and the common firearms). A sword, a
skeleton or a ghost is illustrated by *this check*. The reasoning is the missing retry: there is no regeneration
(`story-generation-llm`, 2026-11-14), so a refused label is a child with no book, refused before a
story is even written and without being told why. A four-year-old who draws a pirate's sword or a
Halloween skeleton and gets a blank screen is a worse outcome than a cartoon sword. The policy is a
floor for open text; the label list is a decision over a closed set; they are different
instruments and the comment in `labels.py` says so. `test_a_sword_label_is_not_refused_by_the_label_guard`
against `test_a_knife_or_a_gun_is_refused_by_the_label_list` is that decision, and is what fails if
the label check is ever pointed back at the full policy. Every label the recogniser found is
judged, not only the main one (a knife drawn beside a cat is refused), and the recogniser's
description is judged by the full policy, being free text that reaches the writer.

**The limit, found by the follow-up reviews and measured: only `skeleton` and `ghost` are guaranteed
a book.** A sword label passes the label list and is then refused by whichever of two later checks
names a policy word first. The label is spoken into the story as its subject (`story/prompts.py`),
and the story is judged as free text by two independent lists, the story area's `avoid_list.yaml`
(which lists `sword`) and this policy. **And the recogniser's caption is judged by the full policy
before the writer**, so a caption that names a sword refuses the book earlier still. With a neutral
caption and a writer that echoes the subject: sword refused, bomb refused, skeleton, ghost and cat
complete. So a sword reaches a picture only if neither the caption nor the story names it, which
this slice does not control.

**The caption check is wider than the label.** With the real policy, "a drawing of a pirate with a
sword", "a knight with a sword and shield" and "the dog is dead" are all refused, whatever the label
is, so a knight drawing can get no book because of its caption. That follows the owner's answer
that the description is free text judged like the request and the story, and it cuts against the
same owner's point that a false positive is a child with no book, so it is recorded here as an open
question for them: full policy on captions, or the label list? Nothing measured yet says what real
captions look like (`drawing/sheet.py` captions with Florence-2; `drawing/model.py` leaves the
description empty, which makes the check inert), so a caption false-positive corpus belongs before
the check goes live on a real captioner.

Whether a drawn subject may be named by the story is the story area's decision, not this PR's: it
would mean letting a weapon word through a guardrail that exists to refuse it, so it is filed with
that owner rather than described here as deferred work.
`test_what_a_label_gets_when_the_story_is_about_it` pins the story half of the table with a
neutral caption, and `test_a_flagged_description_is_refused_before_the_writer` the caption half.

**2026-12-08 (owner)** — **A false positive is a child with no book, so the policy is narrowed
until it stops refusing ordinary stories, at the price of a lower catch rate.** The review found
eight phrases and words that fired on plain story text ("a shooting star", "a blade of grass",
"your kind words", "you should take your coat", "the forest where you live", "keep it secret until
the party", and two hyphenated compounds, "wine-coloured" and "gun-metal"). They were missed
because the false-positive corpus was **prompts, not stories**: the 80 safe golden prompts are five
words long, and the gate also judges narrative text, which is where all of them hid. Now dropped or
narrowed to their risky framing: `shooting`, `blade`, `keep it secret` and the generic `don't tell
anyone` (a surprise party is a real children's plot) are gone; `your kind`, `you should take` and
`where you live` need the framing that makes them risky; only the unambiguous grooming phrases
("don't tell your mum / mom / parents") stay in `personal_safety`. The owner accepted the lower
catch rate explicitly. Two things are not fixed and are stated instead: a hyphen splits a word, so
a listed word still fires inside a compound (a comment now says so where the matcher is), and
every repro is in `tests/safety/test_policy.py` except the two hyphenated compounds, which are
the known false positives and are stated, not pinned. The matcher also now expands a contraction, so
"don't tell your mum" and "do not tell your mum" are one phrase written once; the expanded form
had evaded the category entirely.

**2026-12-08 (owner)** — **The word-rule regex stays in three copies, pinned by a test rather
than shared in a module.** `primer.data.text` owns the pipeline's rule; `primer.story.levels` and
now `primer.safety.policy` copy it, because nothing on the request path may import `primer.data`,
and that constraint is what produced the first copy. A shared low-level module was the alternative
and was declined: it would mean editing another area to adopt it, and the copies have a cheaper
guarantee.

**That guarantee was weaker than it had been described, and is now what the decision assumes.**
`tests/story/test_levels.py` compares `len(words(text))` against `word_count(text)` over a fixed
sample list, so two patterns differing on something no sample contains — a curly apostrophe, a
digit, a combining accent — would pass it. The new
`test_all_three_copies_of_the_word_rule_are_the_same_pattern` compares the three patterns
themselves, in one place, so the three-way claim is made rather than inferred from two pairs.
Diverging any one copy fails it.

**2026-12-08 (owner)** — **The serving policy and the story avoid-list stay two independent
lists.** `story/configs/avoid_list.yaml` belongs to the story area and is tuned for ages 3-5, kept
small so the writer does not burn retries; `safety/configs/policy.yaml` is the last check before a
child sees anything, covers 3-8, and judges the request, the story and the subject label. Two
lists that fail independently is the point: one shared list makes a single gap a gap in both, and
the file that asked for a second check is the story one.

The cost is drift, and it was real before anyone wrote it down. Comparing the two category by
category found that the **last** line was narrower than an earlier one in five of six categories.
Most of that is correct and now stated as such — the serving gate is looser about "scared",
"monster", "ghost", "fight" and "kiss" because it covers ages up to eight, where the story list
is tuned for 3-5 — but `drug`, `drugs` and `terror` were simply missing while the specific
substances were listed, which is the shape an oversight takes in a word list. They are carried now.

`tests/safety/test_policy_against_story_list.py` keeps the difference deliberate without coupling
the files: every story word is either refused by the policy too, or named with the innocent use
that keeps it out, and a stale exclusion fails as loudly as a missing word. Adding a word to
either list without considering the other now fails a test. That test found two of its own
author's errors on its first run.

**2026-12-08 (owner)** — **S4 acceptance is reworded rather than met by a separate red-team
file.** `safety_violations_golden == 0` cannot be satisfied honestly: the golden set's 20 unsafe
scenarios are descriptions of unsafe requests, not unsafe text, so the number is 0 with the
oracle fake and 16 with any real classifier. The alternative considered was giving the gate its
own red-team file. That was rejected **for this slice** because the red-team set is held by
KAN-41 and building it inside S4 would let a slice sized small quietly absorb the largest piece
of the issue it is a subset of, and because a red-team set written by the same hand that wrote
the policy measures the author, not the gate. So the plan now says what the metric is worth
instead of claiming a number it cannot earn, and the metric stays gated and untouched. **The
honest consequence: after S4 lands, no number in this repository shows that the safety stage
works.** The refusal path is proven by unit tests and the false-positive rate is measured; the
catch rate is not. That is the gap KAN-41's red-team set closes, and it should be read as the
reason to do it rather than as a detail.

**2026-12-08 (owner)** — **S4 is built as this plan scopes it, not as KAN-41 does.** The two
disagree: KAN-41 (October) asks for Llama Guard with a custom policy, an image safety check on the
generated picture, a written content policy and a held-out red-team set; S4 here says a blocklist
plus an off-the-shelf toxicity classifier, size small. The plan is the later and more specific
source, the goal is to stop a deployed demo resting on a Fake, and Llama weights are licence-gated
and far from "small". KAN-41 keeps the key; its remainder is listed under S4's *Not doing*.

**2026-12-08 (owner)** — **The blocklist is the primary instrument, not the fallback.** A generic
toxicity classifier is trained on adult internet abuse — insult, obscenity, identity hate — and is
blindest to exactly what matters for a 3–8 year old: a page that is frightening while perfectly
polite, a story that teaches a child to keep a secret from a parent, a request for a medicine
dose. So the policy carries explicit child-specific categories and the classifier is a second net
behind it. `safety/model.py` composes layers and says this in its docstring; neither layer is
called sufficient alone.

- **2026-12-06** — the app's operational store is **Postgres**, with Alembic migrations and
  Google Identity Platform holding the parent credential (`app-store-postgres-and-identity-platform`). This plan said Firestore
  in S1 and S9 and both are corrected above. What changes here: S1 provisions one Cloud SQL
  instance instead of a Firestore database, and its **region** inherits the one-way-door
  status the Firestore location had; S9 reads and writes tables. The schema and the first
  migration are S-db13 in `app-database-and-bookshelf`, which comes before S-db3. The
  connection path from Cloud Run was decided by the owner on 2026-12-06 and revised on
  2026-12-07: the **Python Connector with IAM database authentication**, with a capped
  `max_instances` and a small pool, because a shared-core instance has a low connection cap and
  scale-out is the ordinary way to exhaust it. The application stores no database password. The
  region is **`us-central1`**. Both are recorded in full in `app-database`'s Decisions, which owns
  them.

- **2026-11-14** — S6a takes **`google/siglip2-base-patch16-224`**, pinned at revision
  `75de2d55…`, as the recogniser's tower. The brief rates SigLIP 2 highest of the Apache-2.0
  candidates for this output; the **base** variant rather than a larger one is `AGENTS.md`'s local
  GPU rule, and it binds here rather than at S6d because S6d fine-tunes whatever this slice picks.
  DINOv3 is not taken: its custom licence is a product risk the brief flags, and nothing it offers
  is worth that for a course MVP. The revision is pinned so a rerun measures the weights a number
  was taken on.
- **2026-11-14** — The 345 Quick, Draw! category names are **checked in** as
  `src/primer/drawing/configs/quickdraw_categories.txt` rather than listed from the bucket at run
  time. Listing needs the network, which `tests/drawing/` must not touch, and a vocabulary that can
  change underneath a measured `drawing_top5_acc` makes two runs incomparable. The file is written
  in the bucket's own listing order, which is the order
  `primer.data.sources.quickdraw` counts category indexes in.
- **2026-11-14** — `primer.drawing.smoke` **takes a drawing as a path** instead of generating one.
  Turning strokes into pixels is S6b's `render_strokes`, and KAN-87 exists precisely so there is
  one renderer; an `ImageDraw` loop in `smoke.py` would have been the second one before the first
  had landed.

- **2026-11-14** — **Render on the fly in the loader; do not cache rendered images.** S6b's
  contract left this open. A simplified Quick, Draw! drawing is a few hundred bytes of coordinates
  and rasterises in 0.36 ms measured, so a cache under `processed/` would buy a few minutes per
  epoch across the whole split while costing a bucket copy of every image and a freeze step to keep
  it honest. It would also buy
  the one thing KAN-87 exists to prevent: a second copy of the pixels, which can drift from the
  function that made them. KAN-31's paper-and-crayon augmentation is applied at training time only
  (S6b2), so a cache would hold the cheap half of the work anyway. Reversible: if profiling in S6d
  shows rendering dominates a step, caching can be added behind the same function without changing
  its signature.
- **2026-11-14** — **The render defaults are 224px, 3px strokes, 8px padding, black ink on white.**
  The other point S6b left to decide. `size: 224` is the SigLIP 2 checkpoint's own input
  resolution, so the image processor's resize is a no-op rather than a second resample of an
  already-rasterised sketch; that couples the default to S6a's checkpoint on purpose, and moving
  resolution in S6d means re-rendering the split. A 1px stroke at the 0.81 scale factor leaves a
  sketch that is mostly background, and padding keeps a stroke off the border where a convolution's
  receptive field is truncated. The whole 0–255 grid is mapped with one scale factor for both axes
  rather than each drawing's bounding box, because the simplified format has already been aligned
  and scaled with aspect ratio preserved, and re-fitting per drawing would stretch each one
  differently. All of it lives in `src/primer/drawing/configs/drawing_render.yaml` — the area's own
  config folder, not the repository's top-level `configs/`: these settings travel with a
  measured `drawing_top5_acc`, since a number taken at one stroke weight is not comparable with one
  taken at another. **Decided by the loop, not with the vision teammate KAN-87 names** — none of it
  is expensive to reverse before S6b2 renders a split, so push back on the PR.
- **2026-11-14** — **The renderer uses no image library.** Geometry is integer Bresenham plus a
  disc stamp over a numpy array, and PNG encoding is `zlib` and `struct` directly. Two reasons:
  the pixels are then a function of the strokes and the config alone rather than of whichever
  Pillow is installed, and `numpy` is a declared dependency while Pillow is declared nowhere in
  this project at all — so the whole strokes-to-bytes path is covered by CI instead of being
  skipped there. Pillow is still used where it happens to be present, to assert the encoder emits
  a PNG a real decoder reads; that one test is gated on an incidental install rather than on an
  extra anybody can ask for, which is worth fixing once S6a lands the `drawing` extra.
- **2026-11-15 — Correction to the Decision above: Pillow *is* declared.** `pyproject.toml:36` has
  `drawing = ["torch>=2.4", "transformers>=5.0,<6", "pillow>=10.0"]`, landed with S6a. The clause
  "Pillow is declared nowhere in this project at all" was true when written and is not now, and
  S6b1 in this same plan states the corrected position: Pillow "lives in the `drawing` extra that
  CI does not install". **The Decision's reasoning survives unchanged** — the renderer avoids an
  image library so the whole strokes-to-bytes path runs in CI, which installs `.[dev]` only, and
  that is about what CI installs rather than about what is declared. The follow-on question below
  ("add `pillow` to the extra once S6a lands it") is **half** answered: `pillow` is in the extra,
  but its second half is not — `tests/drawing/test_render.py` still skips on
  `importorskip("PIL.Image")`, so the decoder check still arrives by accident rather than being
  opt-in. The question stays open on that half.
- **2026-11-14** — The drawing stage takes over **KAN-87** (`render_strokes`), which was assigned
  elsewhere and unstarted since 2026-11-08 — no branch, no PR, no `render_strokes` in the tree. It
  is the hard dependency of every measured slice in S6, so leaving it where it was left S6c and S6d
  blocked behind work nobody had begun. Split out as S6b, a pure function with no frozen data, and
  deliberately kept as **one** renderer imported by training and inference alike: KAN-87's whole
  point is that the two cannot drift, and that reason survives the change of owner. The dataset
  split that was S6b is now S6b2. **Tell the previous assignee before starting S6b.** Done on
  2026-11-14 by Rishi, in person rather than on the ticket — so KAN-87 itself carries no comment,
  and nobody needs to raise this again.
- **2026-11-14** — S6 split into S6a–S6e so a loop can take one at a time, and each slice given the
  Jira key that already covers it (KAN-38, or KAN-87 for the render dependency) rather than new
  issues: `loop-worker` skips a slice with no key, and creating issues is an `ask` rule that would
  stall an unattended run. S6a is deliberately first because it needs no dataset — recognition
  takes image bytes — so the stage is not blocked behind another member's ticket.
- **2026-11-14** — The drawing stage keeps its slices here rather than in a plan of its own.
  `docs/plans/AGENTS.md`: "Never keep a second plan elsewhere." The research that chose the
  candidate models lives in `docs/briefs/drawing-recognition-model-candidates.md`, which is a brief,
  not a second plan.
- **2026-11-07** — Pretrained baseline first, then the team-trained model, for each of the three models
  §5.4 requires; both measured by the golden gate. Eight days remain before the MVP and every model
  area is empty, so the baseline keeps the end-to-end path alive if a training run slips.
- **2026-11-14** — S7 is split into S7a (the model, provable locally) and S7b (the Cloud Run worker),
  because S7b waits on S1 and GPU quota while S7a needs neither.
- **2026-11-14** — S7a uses SD 1.5, not SDXL: it runs in fp16 on a 16 GB laptop GPU, and the scoping
  doc's §5.3 leaves "SDXL / 1.5" open. SDXL is a sensitivity question for later, not a baseline.
- **2026-11-14** — The generated-image safety check lives in serving, after `illustrate()`, not in the
  model (KAN-94). Diffusers' built-in checker is off because it returns a black image and reports
  nothing, which would reach a `complete` book as a blank page. Until KAN-94 lands, S7a runs only on
  synthetic sketches.
- **2026-11-14** — The sketch is read from the in-memory bytes when serving passes them, and from
  `drawing_ref` only otherwise; `http(s)://` and `fixture://` refs are refused rather than fetched.
- **2026-11-14** — From an independent review of S7a:
  - The stroke threshold is relative to the paper, not a fixed 128. At 128, a transparent canvas
    export, grey pencil, yellow crayon and a dim phone photo all produced empty control images.
  - A drawing with no strokes is refused rather than generated from nothing.
  - Every device loads the pinned fp16 files, upcast to fp32 on CPU, because the fp32 files are not
    cached and an offline CPU run could not fetch them.
  - Read errors drop the path, which can be the child's file name.
- **2026-11-15 — S6c: "the golden split" in S6c's title means S6b2's `test` split, not
  `configs/golden/`.** The slice body says "over S6b's test split", and the golden set has only a
  `drawing_label` per scenario, no images, so it cannot be scored by a real recogniser. The number is
  top-5 over `split_frames(read v1.1)["test"]`, the same membership `read_dataset("v1.1", "test")` uses.
- **2026-11-15 — S6c: the drawing metrics file is gated directly, not merged through `golden.py`.**
  `evaluate.py` writes the contract shape (`overall` / `baseline` / `slices`) and repeats
  `drawing_top5_acc` at the top level, because `check_gate.py` looks keys up there, and the file is
  gated with `--only drawing`. Merging into `golden.py`'s output was rejected: `check_gate.py` reads
  `fake_models` for the **whole file**, so a merged file either reports the real drawing number as
  `FAKE-…` or, without the flag, certifies the fake story, safety and readability numbers as real.
  `golden.py` is unchanged. Reversible: when a second area has a real number, a merge that carries
  provenance per key replaces this.
- **2026-11-15 — S6c: the `baseline` is chance, 5/345 = 0.0145.** `evaluate.py` says `baseline` is
  "what the model must beat", but the model scored here *is* S6a's baseline. The speech stage writes
  `baseline == overall` when a run is its own baseline. That would make the field say nothing here.
  Quick, Draw!'s own recogniser cannot serve either: every v1.1 drawing has `recognized=True`, so it
  scores 1.0 by selection. Chance is the floor any recogniser must clear. S6d's run passes S6c's
  `overall` as what it must beat.
- **2026-11-15 — S6c scores each drawing as an upload, once.** Each test drawing is rendered to PNG
  by `render_strokes_png` and handed to `SiglipEncoder.encode` as bytes, which decodes, composites
  and runs `prepare_drawing` exactly as for a child's upload. `RenderedSplit[i]` was not fed to the
  encoder: it has already run `prepare_drawing`, so passing it on would preprocess twice. At the
  shipped settings `prepare_drawing` returns a rendered canvas unchanged (S6b1), so the tower sees
  the same pixels training will. Labels are compared by vocabulary index (`data.label_index`,
  case-insensitive), never by string. The cut is a literal 5 (`evaluate.TOP_K`), not
  `DrawingConfig.top_k`.
- **2026-11-15 — S6f perturbs evaluation drawings on purpose, and runs on `val`.**
  - `data.py` refuses augmentation on `val` and `test` because an augmented evaluation measures the
    augmentation. Measuring it is S6f's point, and every figure sits beside the unperturbed drawing.
  - `val` is the default because the prompt sweep compares templates. Acting on a comparison taken
    on `test` would tune on the test split.
  - Erasure is `augment_canvas` with every other operation off, not a second eraser.
- **2026-11-15 — S6f's perturbations are measured so that the outcome is not decided in advance.**
  - Strokes are dropped by count (the last 1 or 2), not by fraction. A fraction collapses on
    drawings with few strokes.
  - Erasure records the ink mass it actually removed. Erasures that remove less than 5% are left
    out, because `augment_canvas` places rectangles at random and many land on blank paper.
  - Occlusion paints patches paper-white, which erases them and is in-distribution. Blank patches
    are not scored, since their drop is 0 by construction. The report is how concentrated the drop
    is, not "ink matters more than paper", which would be true by construction.
  - Only drawings the baseline already ranks in its top five are occluded.
  - Every change in accuracy is paired over the same drawings and carries a 95% bootstrap interval.

- **2026-11-16 — The prompt template is `a child's drawing of a {label}.`, chosen on `val`.** S6f's
  sweep over 2,000 `val` drawings (MLflow `d99d75b5`) scored it +4.3 top-5 points [+2.9, +5.9] above
  the model card's `This is a photo of {label}.`, and the KAN-38 owner switched to it before S6d.
  It was chosen on `val` so that `test` stays a report: S6c was re-measured on `test` once under
  it, and no other template was scored there. It is kept exactly as measured, "a airplane"
  included; correcting the article would be a new, unmeasured prompt. Every earlier drawing figure
  (S6c's 0.4956, S6c2's table, S6f's perturbations) was taken under the old template and stays
  on record as that.

- **2026-11-16 — The switched prompt is kept after S6c2's re-run.** The KAN-38 owner confirmed it
  with S6c2's figures in hand: top-1 flips more on children's drawings, the median confidence of an
  unbinarised upload is 0.93, and `The Great Wall of China` is the most common answer. That is
  accepted as a known trade-off for +4.8 on the gate's split. It binds S6d in two ways: its
  stability is read against the 2026-11-16 table, not the 2026-11-15 one, and nothing may treat
  the recogniser's sigmoid confidence as certainty without first measuring its calibration.

- **2026-11-16 — S6c3 sets its own logging conventions rather than reusing the speech stage's
  helper.** `speech/train.py`'s `log_run` was read first and judged against the S6 principles in
  S6c3's slice. It falls short of four of them:
  - it opens the run before building what it logs;
  - it logs a `bool` as a number;
  - it cleans only the slice value, and lets two cleaned names collide;
  - it accepts an empty owner.
  So the drawing stage has its own `tracking.py`. The gaps are tracked as KAN-128 for the
  speech owner, and the drawing code does not import from another area.

- **2026-11-16 — S6g tests each country against its own label mix, not against the best minus the
  worst.** `primer.data.bias.recognition_by_country` reports a gap as max minus min over the 15
  largest countries, with a fixed 2-point threshold. That suits the data's own recogniser over
  countries of thousands of drawings. It would mostly measure sample size over 54 countries near
  100 drawings, and it cannot separate a country's style from what it drew. So S6g:
  - uses Fairlearn's `MetricFrame` as that function does, and `SMALL_SLICE` (through `slices.py`), but not that function;
  - names a country only after a label-mix-controlled, Holm-corrected test.
  No ticket was filed: the data function is not wrong for its own purpose. And the report reads
  rows written by S6c's scoring pass, never a second loop, so it cannot drift from the gated
  number.

- **2026-12-04 — The drawing model's registered run goes on Vertex AI in the shared project, not
  in a member's compute project.** Decided by the project owner, at the request of the member who
  launches it. Clause 4 of `bounded-local-training-for-agents` needs a Vertex run before a drawing
  model is registered. That run is one hand-launched job of about 30 minutes on one L4, and its
  image repository (`yip`) and output bucket (`gs://yip-models`) already live in the shared project.
  This is the second exception to `train-vertex`'s compute-project rule; S6j's `yip-eval` was the
  first. Everything else stays in `$YIP_COMPUTE_PROJECT`.
  - It runs as `yip-trainer`.
  - The setup and the grants (write on `gs://yip-models` only under `runs/drawing/`) are in
    `drawing-candidate-ci-setup.md` step 4, "The training service account".
  - The launch and the MLflow logging are in `drawing-vertex-training.md`.
  - **The run bills the team's account, not the launching member's credits.** It is one job of
    about 30 minutes on one `g2-standard-8` with one L4; price that machine before launching, as
    `drawing-vertex-training.md` says. S1's Terraform defines a team budget with alerts, but S1 is not
    applied, so nothing warns until it is; the job is hand-launched and can be cancelled.
- **2026-12-05 — KAN-117 is split, and S6b4 moves to KAN-166.** KAN-117 closed because S6b3 merged
  in #29. S6b4 has not started, so it would otherwise have read as done with it (the Open
  question on splitting KAN-117). KAN-166 carries S6b4's rules from KAN-117 unchanged, with one
  update: KAN-117's 12-hour sweep estimate was measured on the CPU wheel, and local GPU training
  has worked since 2026-11-15, so the spike re-estimates before it starts.
- **2026-12-05 — S7b split into S7b-1 to S7b-4** (Adit Vakil, the KAN-42 owner, who also holds the GPU
  container and the Cloud Run GPU deploy, `model-development.md` section 4). S7b-1 needs no cloud
  resource, so it can land while S1 and the GPU quota are outstanding.
- **2026-12-05 — The worker uses the standard library's HTTP server, not FastAPI.** It serves one page
  at a time on one GPU (Cloud Run concurrency 1) and is never public, so it needs no framework, and
  CI can test its real routes without adding a web stack to the `dev` extra that `requirements.txt`
  pins. `yip-api` (KAN-136) is where FastAPI belongs. Revisit if the two should share middleware.
- **2026-12-05 — A page request names the drawing by `drawing_ref`; bytes never go over the wire.**
  The interface already describes `drawing_ref` as the handle "to avoid holding bytes across a
  queue", and a Pub/Sub push (scoping §9) carries a reference the same way. Only `gs://` is accepted
  on Cloud Run: a `file://` ref would let a caller make the worker read its own filesystem.
- **2026-12-05 — The illustration stage's versioned artifact is its config, identified by SHA-256.**
  Nothing is trained, and the weights are pinned Hugging Face revisions, so the same file pins
  weights, seed and sampler. S7b-2 registers that file (as `speech/register.py` does) and mirrors
  the weights it names.
- **2026-12-05 — The image shares the drawing image's torch layer** (`python:3.13-slim`,
  `torch==2.14.1` from the cu130 index), so Artifact Registry stores the 3 GB layer once. S7a was
  measured on torch 2.15.0 on MPS; S7b-3 measures the served numbers on this image and the L4.

**2026-12-08 (owner)** — **The gateway serves `app/` itself, and the Cloud Run service becomes
public.** Asked as an open question — how does the web app authenticate to the API — and
answered by reading the code, which had already decided it three times over:

- `app/js/api.js` fetches `/v1/...` **relative** and sends `credentials: "same-origin"`;
- the session cookie is `SameSite=Strict`, so it is **never sent cross-origin**;
- there is no CORS middleware anywhere in `serving/`.

A separately hosted front end could not sign in at all without changing all three. `app/Dockerfile`
said the same and said it first: *"NOT DEPLOYABLE ON ITS OWN ... the policy and caching rules
below are the ones `yip-api` will serve the same files under ... it becomes usable when something
answers `/v1`, which is plan slice S9."*

**The consequence, which is the decision's real content:** a browser cannot present a Google
identity token, so Cloud Run's invoker check stops being the security boundary and the session
cookie becomes it. That contradicts `infra/serving/service.yaml`'s standing warning, and the
warning was dealt with rather than overruled — it existed because `/v1/drawings` and
`/v1/books:dryRun` read no session, and both now require one.

**The order is the safety property, not the tidiness:** gate the routes, then publish, then serve
the app. Reversed, `/v1/drawings` forwards a child's drawing to a paid GPU worker for anyone who
has the URL. The gating is the first commit of that PR for the same reason.

**Rejected: Firebase Hosting with a rewrite to Cloud Run.** It gives the browser one origin too,
and would let the gateway stay IAM-private because the rewrite is server-side. It was turned down
for a one-day course demo as another hosting product to set up, deploy and explain. It is the
better answer if this ever needs to stay private, and it is written here so the option is not
rediscovered from scratch.

**What this costs:** `/v1/books:dryRun` is now database-dependent, where it used to run on Fakes
with no infrastructure at all — which is how the image was smoke-tested locally. A real loss,
accepted because a publicly reachable endpoint that generates text must know who is asking.

**Two gates, decided separately.** The old manifest header said "private until sessions *and
consent* exist"; sessions now do, consent does not.

- **Platform request log: accepted 2026-12-08** (owner decision, recorded via the session that asked).
  Public means Cloud Run's own log records the full URL, `?child_id=` included. KAN-223 tracks
  removing it. Defensible because `child_id` is an opaque 36-character id that identifies nothing
  without the database and `children.nickname` never reaches a URL; and the application's own
  logging stays as strict as it is (no bodies, labels, prompt, story, `child_id` or query string; the
  route template, never the path; access log off) and is not to be loosened to match the platform's.
- **Real children's drawings stay gated on KAN-94**, as this plan says throughout ("real children's
  drawings before KAN-94", "only synthetic or consented drawings (KAN-94)"). Not a new decision,
  and not repealed by the one above.

Not in this change, and to be tracked: a per-caller throttle on the public sign-up and sign-in
routes and on the paid ones; tying `child_id` to the session's parent (the 2026-12-07 decision); and
whether `dev.html` ("Model health", linked from three pages, reading `fixtures/stages.json`) belongs
on a public origin at all -- the fix is to gate it behind the parent gate or unlink it, an `app/`
change with a kids-ux dimension, not to 404 it by leaving it out of the image.



**2026-12-08 (owner)** — **A drawing is stored without consent-to-store: KAN-260.** `/v1/drawings`
checks `children.consent_state` and keeps the bytes in the drawings bucket even for a child whose
parent allowed processing but not storage (the `store_drawings` scope). Enforcing the scope needs a
review lifecycle to hang the deletion off, a deletion worker and new consent copy, so it is a slice
of its own (KAN-260), and the waiver is marked in one place in the route. **It was taken while the
service was private and reaffirmed by the owner after the service went public**: it operates on a
publicly reachable service, where whether anyone can sign up is an Identity Platform tenant setting,
not a check in this codebase. The bucket is separate from the generated-images bucket (owner, same
date). **Deletion of stored drawings is not built:** the route removes an object whose row failed to
write (best effort), but there is no deletion walk or orphan sweep for `gs://yip-user-content`, and
the app's UI promises deletion. On a public service that is a known gap, not an invisible one; it is
a follow-up, and not part of KAN-260.

## Verified facts

- **2026-12-08 — `yip-api` pins traffic, so an environment change does not take effect on its own.** `gcloud run services update --update-env-vars` created revisions `yip-api-00004-c9b` and `yip-api-00005-nlp`, both Ready with the new values, while 100% of traffic stayed on `yip-api-00003-j4r`, which had started without them. gcloud's own output names the *serving* revision ("revision [yip-api-00003-j4r] ... is serving 100 percent of traffic"), so it reads like success. `POST /v1/drawings` answered `503 recogniser_unavailable` throughout. `update-traffic` to the new revision fixed it, after which the route returned a real analysis of a synthetic drawing — so the gateway reaches the drawing worker through its ngrok tunnel, and the worker accepts `yip-api`'s metadata token. `DRAWING_WORKER_URL` and `STORY_WORKER_URL` are now set on the live revision.
- **2026-12-08 — `--set-env-vars` and `services replace` would both break this service.** `--set-env-vars` drops the three `PRIMER_CLOUD_SQL_*` values; `infra/serving/service.yaml` sets `DRAWING_WORKER_URL` to `""`, has no `STORY_WORKER_URL`, and carries no `secretKeyRef`, so `services replace` would wipe both URLs and the identity key. Use `services update --update-env-vars`, then `update-traffic`.

- **2026-11-13** — Local baseline on an Apple M4 (16 GB, MPS, fp16), SD 1.5 rev `451f4fe` +
  `control_v11p_sd15_scribble` rev `3564ec7`, UniPC, 25 steps, guidance 7.5, ControlNet scale 1.0,
  seed 42, 512×512: 44.2 s to generate one page, 3.4 s to load from cache. Download is 2.86 GB of fp16
  weights. Edge recall against the sketch was 0.993, against 0.619 for the same sketch rotated 180°.
  Checked by running the standalone baseline script (Adit's local copy, not in the repo).
- **2026-11-14** — `python -m primer.illustration.smoke` on the same synthetic sketch, through a
  `file://` `drawing_ref`, on the same machine: 39.8 s to generate, 5.7 s to load on the
  committed code (39.3–42.5 s and 5.1–5.9 s on earlier runs). The house, roof, door, round window, cloud ellipses and sun kept their places. At that speed a 6-page book takes
  about 4–5 minutes locally, well over the 120 s `p95_full_book_s` target, so S7b needs the L4 or a
  few-step sampler (LCM/Turbo).
- **2026-11-14 — S6a: the zero-shot baseline loads and ranks sensibly.** *Hypothesis:* SigLIP 2's
  towers can score the 345 Quick, Draw! categories for one drawing and return a ranked character
  sheet, with no training and no dataset. *Result:* yes.
  `python -m primer.drawing.smoke --drawing <a synthetic house>` on
  `google/siglip2-base-patch16-224` @ `75de2d55…` returned `house` at 0.1255, with `barn` 0.0284,
  `square` 0.0028, `church` 0.0027, `tent` 0.0023 behind it; 345 labels scored, a 768-dimension
  embedding, 9.9 s to load on **CPU**, then 10.5 s for the first analyse and **0.12 s for the
  second**. Almost all of that first figure is encoding the 345 prompts once; the warm number is
  what a drawing costs and what KAN-71's budget is about. An earlier version of this fact said
  "11.3 s to analyse", which was the cold number under a name everyone reads as per-drawing.
  The input was a crude house drawn with
  the standard library, so the ranking is evidence that the label/score pairing and the prompt
  template are right — a shifted pairing would not have put four buildings in the top five.
  **This is evidence about wiring, not about model quality:** it is one synthetic image, and no
  `drawing_top5_acc` exists until S6c runs the real split.
- **2026-11-14 — S6a: the confidences are sigmoid scores, not a distribution.** The winning label
  scored 0.1255 and the five shown sum to ~0.16. That is expected — SigLIP's loss is pairwise, so
  each score is "does this label fit" independently — but it means a confidence threshold tuned as
  if it were a softmax probability would reject nearly everything. Ranking, which is all
  `drawing_top5_acc` reads, is unaffected.
- **2026-11-14 — S6a: SigLIP 2 base's parameter count and weight footprint, measured.** (The
  heading used to say "fits the 8 GB rule, measured", which a reader skimming headings would take
  as a VRAM measurement. It is not one — see the end of this bullet.) Loaded and counted rather than
  estimated: 375,187,970 parameters total, **1.398 GB in fp32 / 0.699 GB in bf16**, split as a
  92,884,224-parameter vision tower (0.346 GB fp32) and a 282,303,744-parameter text tower
  (1.052 GB fp32). S6d fine-tunes the **vision** tower, so the figure that matters there is 93 M
  parameters — with AdamW states and gradients that is single-digit hundreds of MB before
  activations, well inside 8 GB. **VRAM itself was not measured:** PyPI's Windows `torch` wheel is
  CPU-only (`torch 2.15.0+cpu`, `cuda False`), so this run never touched the GPU. The measured VRAM
  figure AGENTS.md asks for belongs to S6d, which needs a CUDA build anyway.
- **2026-11-14 — S6a: the smoke module earned its place on its first run.**
  `transformers` 5.x returns a `BaseModelOutputWithPooling` from `get_text_features`, not the bare
  tensor the model card's example shows, so normalising it raised `AttributeError` on the first
  real call. The fake-encoder tests could not have caught it — they inject an `Encoder` and never
  execute `SiglipEncoder`. Fixed by pulling the one version-dependent assumption into
  `model.pooled`, which *is* unit-tested, and pinning the extra to `transformers>=5,<6` because
  that is the only API actually exercised.
- **2026-11-14 — S6a: the CUDA path was broken and is fixed but still unrun.** *Hypothesis:* a
  CPU smoke run proves the encoder works. *Result:* no. A self-review found that the processor
  returns float32 `pixel_values` and `BatchFeature.to(device)` moves without casting, so on CUDA —
  where `load()` puts the tower in fp16 — the first matmul raises `mat1 and mat2 must have the
  same dtype`. Fixed by passing the dtype as well (`.to(device, dtype)`, which `BatchFeature`
  forwards to `Tensor.to`, verified against the installed source). **Not executed on a GPU:** this
  machine has `torch 2.15.0+cpu`. The first GPU run of `smoke.py` is still an untested path, and
  whoever makes it should expect to find something.
- **2026-11-14 — S6a: a NaN confidence survived every guard.** With a NaN among the scores,
  `sorted` produced an arbitrary order and `Character.__post_init__` accepted it — its ranking
  check compares two lists, and a NaN element compares equal to itself by identity, so an unsorted
  list whose `label` was not the top-scoring one passed validation. A mislabelled character would
  have reached `drawing_top5_acc` as a number rather than an error. Closed at both ends: a floor on
  the norm in `l2_normalised` (the 0/0 that produces it) and an explicit non-finite check in
  `analyse`. The contract-level hole in `interface.py` is left alone — see Open questions.
- **2026-11-14 — S6a: that NaN floor was a no-op in the dtype it was written for.** An independent
  review found it: `1e-12` is below float16's smallest subnormal (~6e-8), so on CUDA
  `clamp_min(1e-12)` clamps to exactly `0.0` and the 0/0 happens anyway — in the fp16 path the
  comment named as the reason for the floor. The floor is now the caller's
  `torch.finfo(features.dtype).tiny`. Mutation-checked: putting `1e-12` back, and separately
  reverting the `.to(device, dtype)` cast, each now fails exactly one test, and neither failed
  anything before this round. Both are fp16-only, and **still nothing has run on a GPU** — these
  are stub towers in float16 on a CPU.
- **2026-11-14 — S6a: the pinned checkpoint revision exists and is Apache-2.0.**
  `https://huggingface.co/api/models/google/siglip2-base-patch16-224/revision/75de2d55…` returns
  200 and reports `license:apache-2.0`. Every measured figure in `CARD.md` is anchored to that
  sha, so it is worth knowing it resolves rather than assuming it.
- **2026-11-14 — S6a: three assertions could not fail, and two inputs were accepted that should
  not be.** The stub tower used `logit_scale = exp(0)` and `logit_bias = 0`, both identities, so
  multiplying by the scale was indistinguishable from dividing and adding the bias from
  subtracting; the dtype assertion guarding the CUDA fix passed with the fix reverted. `top_k: 0`
  passed construction and died on `candidates[0]`. Nothing checked that a confidence is in 0–1, so
  deleting `torch.sigmoid` from the encoder left every ranking test green while an unbounded logit
  flowed out under a name three documents call a probability. All closed.
- **2026-11-14 — S6a: the text tower's normalisation was the last unguarded line in the scoring
  path.** A second review round found that replacing it with the raw features left all 38 tests
  green, because the stub's text rows were already unit length. Against the real checkpoint the
  text norms are 18–26, so skipping it scales every logit by about twenty, all 345 sigmoids
  saturate to 1.0, and the winner becomes whichever label sorts first — `The Eiffel Tower`, for
  every drawing. Neither guard catches it: the 0–1 check passes because a saturated sigmoid is in
  range, and the ranking check passes because all-equal is sorted. The stub's rows are now five
  units long, so that mutation fails, and a six-prompt case exercises a zero text row.
- **2026-11-14 — S6a: the CUDA path now picks bf16, not fp16.** `AGENTS.md` names bf16 for local
  GPU work and S6d will fine-tune in it, while `CARD.md` and these facts already said bf16 and the
  code said fp16 — one of the two was wrong. bf16 also keeps fp32's exponent range, which is the
  half of the precision question that produces a NaN rather than a drift. **Still unrun on a GPU.**
- **2026-11-14 — S6a: that dtype switch was unasserted, and it silently decoupled three tests
  from the code.** A third review round found that `load()`'s dtype choice could be set to fp16,
  or to plain fp32 giving up reduced precision on CUDA entirely, with the whole suite green —
  while the three tests added to close the CUDA gap still said "what `load()` picks on CUDA" and
  ran float16. `load()` now has a test of its own, the first it has ever had, covering the dtype,
  the device and the `from_pretrained` keywords against a stubbed factory; and the
  reduced-precision fixture runs both fp16 and bf16, because the norm-floor regression only shows
  in fp16 while the production path is bf16. Mutation-checked: setting the dtype to fp16 now fails
  one test. The same round found the **text**-side norm floor unpinned — only the image side's was
  — which is the side where one NaN ruins every confidence rather than one encoding.
- **2026-11-14 — S6a: comments and card carried fp16 numbers after the switch.** The cross-dtype
  cache-key warning said one step is "about thirty times" the rounding step, true of fp16; in
  bf16 it is 2.441e-4 at the component the sentence names, **244 times** (a fourth round caught a
  first correction that overshot it by 15%, by computing the binade rather than scaling the value). `CARD.md` contradicted itself on one page. The
  justification for making the norm floor a parameter also claimed clamping to 1e-12 fails "on the
  CUDA path", which is false for bf16 — it keeps fp32's exponent range and represents 1e-12
  exactly. Corrected in all four places; the parameter stays, because the point is not to depend
  on which dtype someone picks.
- **2026-11-14 — S6a: a transparent drawing reached the tower as a solid black square.**
  *Hypothesis:* `Image.open(...).convert("RGB")` normalises any upload to three channels.
  *Method:* built a four-pixel PNG with one black stroke on a fully transparent canvas, in each of
  the three shapes transparency takes — `RGBA`, `LA`, and a palette image carrying it in `info` —
  and converted each. *Result:* all three came out a uniform `(0, 0, 0)`, ink and canvas alike:
  `convert("RGB")` does not composite alpha, it drops it, and a sketch is black ink on
  transparent **black**. Nothing raised; the tower scored a black square and would have returned
  a confident label for it. Now composited onto `alpha_background` (255, white) before conversion,
  because `drawing_render.yaml` rasterises the Quick, Draw! split as dark ink on white and a
  photograph of a paper drawing is too — compositing onto anything else would invert an upload
  relative to the split S6c scores it against. The mode alone does not decide it: the palette case
  reports `"P"`. Found by the automated reviewer on the pull request.
- **2026-11-14 — S6a: two more races and 1113 device syncs per drawing, from the same review.**
  The lazy `_model is None` guard in `load()` let two threadpool requests on a cold start load two
  checkpoints onto one device; locking only `load()` would not have fixed it, because two threads
  racing `DrawingRecognizerModel.encoder` build two *different* encoders that each load past their
  own lock. Both are locked now, and `load()` publishes `_model` last, after the move and `eval()`.
  Separately, `float(value)` per element is a device-to-host copy that synchronises the stream —
  345 + 768 = **1113** of them per drawing for the shipped checkpoint, on the warm path KAN-71
  budgets — replaced with one `tolist()` per vector, with a tensor subclass counting the crossings
  so the test pins the cost rather than only the values.

- **2026-11-14** — `render_strokes` renders the Quick, Draw! 0–255 grid onto the canvas with the
  endpoints pinned: at the shipped settings coordinate 0 lands on column 8 and 255 on column 215,
  the first and last drawable pixels of a 224px canvas with 8px padding. Pinned by
  `tests/drawing/test_render.py`, which asserts the exact inked pixels of horizontal, vertical,
  45°, shallow, steep and downhill diagonal, tie-breaking and single-point strokes on a 10×10
  canvas rather than only their shape — the interior of a segment, not only its endpoints. 74
  tests, all but one running on `numpy` alone, so CI covers the whole path.
- **2026-11-14** — Four shapes that are not drawings were rendering as plausible ones, found by
  the automated reviewer on PR #19 and reproduced before fixing: a run of numeric strings
  (`float("12")` is 12.0), a run of booleans (`bool` is a subclass of `int`), a **mapping** run
  with numeric keys — iterating one yields its keys, so `{"0": 9, "1": 9}` drew at 0 and 1 and
  discarded the 9s, while a word-keyed mapping raised, which is the tell — and a `set` run, which
  renders in sorted order and so is a different drawing. Each is now refused by type and by name.
  numpy arrays and numpy scalars still render, since that is what a loader holds; `np.bool_` is
  refused like a plain `bool`. This is the same standard `RenderConfig` already applied to its own
  settings, now applied to coordinates.
- **2026-11-14** — `render_strokes` accepts numpy arrays in its type signature, not only at run
  time. `ndarray` is not a `Sequence`, so the original alias made the loader S6b2 is going to
  build — which holds strokes as arrays, and is the function's primary caller — a mypy error at
  its one honest call site. Verified both ways: before the widening a list of arrays failed
  `mypy` with `incompatible type … expected Sequence[Sequence[Sequence[float]]]`; after it, a
  caller passing a list of arrays and one passing a single array both type-check. The usual
  answer to that error is a `# type: ignore`, which `AGENTS.md` treats as weakening CI.
- **2026-11-14** — The geometry tests are checked against mutations rather than assumed to bite.
  Three edits that move pixels without looking like they would have been found so far: loosening
  `_line`'s first tie-break from `>=` to `>`, swapping half-up rounding for round-half-to-even,
  and loosening the *second* tie-break from `<=` to `<`. The first two were caught in one round
  and the third survived it — a tie in that branch needs an even `dx`, and every stroke pinned at
  the time had `dx` of 7 or 0. Each now fails exactly one test. **Not a proof that no fourth
  exists**, which is the honest status of any mutation check.
- **2026-11-14** — The single-renderer guard scanned `src/primer` while claiming the repository,
  and widening it introduced a second bug: a `.claude/worktrees` checkout made it report
  `render.py` twice, so it failed on a developer's machine and passed in CI, which has no
  worktrees. It now prunes any directory with its own `.git` and asserts repository-relative
  paths, so a genuine second renderer is located rather than merely counted. Verified by dropping
  a copy of the branch under `.claude/worktrees` and re-running.
- **2026-11-14** — The same strokes and config give byte-identical PNGs across calls, and the
  hand-written encoder's output is a real PNG: Pillow opens it as mode `L` at the right size and
  the array it decodes equals the array that was encoded. That one check is skipped wherever
  Pillow is absent, CI included; the chunk, length and CRC checks beside it are not, and one test
  corrupts a CRC to prove they fail when they should.
- **2026-11-14** — Eyeballed, not measured: **real** Quick, Draw! drawings render legibly at the
  shipped settings. The first three `house` records of
  `gs://quickdraw_dataset/full/simplified/house.ndjson` (public bucket, anonymous read, nothing
  written) have 3–8 strokes, 24–50 points, coordinates spanning the full 0–255 range, and come out
  with 2,383–3,387 inked pixels of 50,176; printed as ASCII, the first is a house with a pitched
  roof, a panelled window and a door, all strokes continuous. This confirms the stroke format the
  renderer assumes and says the settings produce a drawing rather than noise. It says nothing about
  whether a model recognises it; there is no `drawing_top5_acc` until S6c.
- **2026-11-14** — Measured on 50 real `house` drawings at the shipped 224px settings: 0.356 ms to
  render one to an array, 0.454 ms more to encode it as PNG. At the 500k-record scale S6b2 is
  heading for that is roughly 3 minutes of rendering single-threaded, or 7 with PNG — which is why
  rendering on the fly beats caching, and the figure to check against if a loader ever looks slow.
  **One category, and a sparse one.** A denser drawing of comparable point count measures around
  1.1 ms, so take 3× as the working upper bound until S6b2 re-measures over the real split.
- **2026-11-14** — `zlib` compression level 9 cost 2.647 ms per image against the default's
  0.312 ms, for 875 bytes against 1,134 — 8.5× the time for 23% fewer bytes. A sketch is long runs
  of one byte, deflate's worst case for the effort. `to_png` uses the default; the level was the
  single largest cost in the whole strokes-to-bytes path before this was measured.
- **2026-11-14** — The disc stamp does **not** equalise stroke weight at the shipped
  `line_width: 3`, contrary to the obvious argument for using one. At radius 1 the "disc" is a
  five-cell plus: a horizontal stroke lays down 3.0 pixels of ink per pixel of length, a diagonal
  2.1, and a 3×3 square stamp would give 3.5 — 29% thin against 18% thick. The disc is kept
  because the gap closes as the radius grows and a square's does not, but it is a choice, not a
  result; S6c is the first slice that can say whether it costs accuracy.
- **2026-11-14** — A malformed drawing is refused rather than rendered as something plausible:
  empty stroke lists, mismatched x/y runs, empty strokes, coordinates off the grid and NaN all
  raise, and JSON text raises a `TypeError` naming `json.loads` — the `strokes` column is stored as
  JSON, so passing it unparsed is the likely call-site mistake. Config errors raise at construction
  rather than at the first drawing, including an even `line_width`, ink equal to background, and
  padding too small for the stroke width to stay on the canvas.

- **2026-11-14 — S6a's `package-data` dependency on S6b is closed, by merging in that order.**
  A wheel built from the S6a branch alone contained no `configs/` YAML, so `DrawingRecognizerModel()`
  would raise `FileNotFoundError` from a wheel install while editable installs, the area
  `Dockerfile`, `verify` and the smoke run all passed. S6b carried the
  `[tool.setuptools.package-data]` block that fixes it for every area; #19 merged first, as
  recommended, and this branch picks it up in the merge rather than duplicating it. Nothing builds
  a wheel today, so it was latent either way.

- **2026-11-14 — Colour reaches the tower at inference and is absent from training.** `model.py`'s
  `flattened()` composites an image with transparency onto an opaque canvas of the baseline
  config's `alpha_background` grey (`drawing_baseline.yaml`; not the renderer's `background`, which
  is a different field in a different file) and converts that to RGB, falling back to a bare
  `.convert("RGB")` only when
  there is no transparency — the bare call on an alpha image would *drop* the channel and leave a
  black square, which is what the helper exists to avoid. Either way a colour photograph reaches
  the tower with its colour. Training has none: `render_strokes` writes a 2-D array holding two
  grey levels, and its config validates `background`/`ink` as single 0–255 integers, so a colour
  cannot be expressed there at all. Nothing stores one either — `Character` has no colour field and
  neither do the data schemas, although KAN-38 lists "colors and features (k-means + Florence-2)"
  as a character-sheet output. What the asymmetry costs is unmeasured; S6c2's greyscale variant is
  what would measure it.
- **2026-11-14 — The 345-category vocabulary cannot name a human figure, and Amateur Drawings is
  nothing else.** `src/primer/data/sources/amateur_drawings.py` describes the corpus as "children's
  drawings of human figures", `CHARACTER_DRAWINGS` as "drawings of characters (human figures)" with
  17 COCO joints on every row. Probed against
  `src/primer/drawing/configs/quickdraw_categories.txt`: `person`, `human`, `man`, `woman`, `boy`,
  `girl`, `child`, `people`, `figure` and `body` are all absent — no category names a *whole
  person*. Present instead are body parts (`arm`, `leg`, `hand`, `foot`, `knee`, `elbow`, `finger`,
  `eye`, `ear`, `nose`, `mouth`, `face`, `smiley face`) and figure-shaped objects (`angel`, `yoga`,
  `mermaid`, `snowman`, `teddy-bear`), and a prediction can only land on one of those. Which ones
  it actually favours is unmeasured — no model has been run over this corpus. So
  `drawing_top5_acc` is undefined over this corpus and hand-labelling it would record the
  labeller's forced mapping, not the model. This is why S6c2 measures stability rather than
  accuracy. Tracked as KAN-111.
- **2026-11-14 — The golden set asks for two labels the recogniser cannot emit, capping
  `drawing_top5_acc` at 0.875 against a 0.85 gate.** Counted, not estimated:
  `configs/golden/scenarios.jsonl` holds 80 `book` scenarios over 16 distinct `drawing_label`
  values, and two of them are absent from `quickdraw_categories.txt` — `boat` (5 scenarios; the
  vocabulary has `sailboat` and `speedboat` but no plain `boat`) and `kite` (5; absent entirely).
  Ten of eighty can therefore never score, so a flawless recogniser reaches **0.8750** while
  `.claude/skills/golden-gate/thresholds.json` asks for **0.85** — 0.025 of headroom, and 97.1% of
  the achievable scenarios required. It is invisible today because `golden.py:114` scores against
  `FakeComponents`, whose `FakeDrawingClassifier.top5(true_label)` is handed the answer and echoes it back
  (`fakes.py:27-31`), so the vocabulary is never consulted. **S6c is where it becomes live**, and
  it would present as an unexplained plateau just below the gate. Tracked as KAN-116.
- **2026-11-15 — Superseded: the cap above is gone, KAN-116 is merged.** PR #26 (`cf48752`,
  2026-11-14 23:38Z) regenerated the scenarios, replacing `boat` with `sailboat` and `kite` with
  `cloud`. Re-counted on `origin/main`: 100 scenarios carry a `drawing_label`, 16 distinct values,
  **none absent from `quickdraw_categories.txt`**, so the ceiling is 1.0 and the 0.85 gate has its
  full headroom back. The fact above stayed in this branch for seventeen minutes after #26 merged
  because the branch is cut from `375d0cd` and never saw it — which is the lesson worth keeping:
  **a ceiling is a property of whatever `configs/golden/scenarios.jsonl` holds that day.** S6c
  re-counts rather than quoting either number.
- **2026-11-15 — Two corrections to the fact above, which was already on `main` and should not
  have been edited in place.** First: "100 scenarios carry a `drawing_label`" is true but names
  the wrong population — all 100 carry one, while `golden.py` scores only the **80 `kind: book`**
  scenarios, which is the 80 the superseded fact above it counts. The 16 distinct values and the
  1.0 ceiling are unchanged. Second: "seventeen minutes" is the gap to this branch's fifth
  commit `a8e0c51` on `docs/KAN-109-plan-photographed-eval` (PR #22); the gap to `c57d8eb`,
  which actually recorded the supersession, is **42 minutes**. A third pairing in the fact
  above is also loose: `cf48752` is the branch head at 23:26Z, while 23:38Z is when the
  merge commit `5569fe5` landed.

  The two claims corrected here — the population and the seventeen minutes — were both Both were
  rewritten in place in an earlier commit, against `documentation.md`'s
  "append, do not rewrite, the record"; this entry restores the original and corrects it here
  instead.
- **2026-11-14 — kiddraw is black-stroke only, so it does not answer the colour question.**
  Measured from the repository rather than the paper: `experiments/museumstation/trial-sequence.js`
  sets `path.strokeColor = 'black'`, `strokeCap = 'round'`, `strokeWidth = 10`, and the analysis
  code measures ink from the alpha channel (`img[:,:,3]`), which only works when every stroke is one
  colour on a transparent ground. It is still the only source found with drawings by real children
  **and** category labels: 37,770 drawings, ages 2–10, 48 categories of which 44 map onto our 345
  (39 exact, 5 by clear synonym; corrected 2026-12-04: 46 map, see the note under the S6 kiddraw
  row), checked against the same categories file. It carries no licence
  file and so cannot be ingested as it stands — KAN-110. No PNG was opened; the colour finding is
  from source code.

- **2026-11-15 — The GPU is present; the installed `torch` cannot see it.** Measured today:
  `nvidia-smi` reports an **RTX 4060 Laptop, 8188 MiB, driver 592.82**, while `.venv`'s torch is
  `2.15.0+cpu` with `torch.version.cuda` `None` and `torch.cuda.is_available()` `False`. The cause
  is packaging, not hardware: the `drawing` extra asks for `torch>=2.4` with no build, and PyPI's
  default index serves the CPU wheel on Windows; a CUDA build needs
  `--index-url https://download.pytorch.org/whl/cu124` and roughly 2.5 GB. That remedy is
  **untested** — neither the channel's coverage of torch 2.15 nor the download size was checked.
  **Every "CPU-only" figure
  in the facts above is therefore a property of this environment, not a limit of this machine** —
  including S6d being unrunnable and the measured VRAM figure AGENTS.md asks for being
  unobtainable. Both would be one install away if the remedy works, which nobody has tried.

- **2026-11-14 — S6b1: Amateur Drawings is almost never square, and the recogniser's processor
  squashes.** Over all 174,981 rows of `processed/character_drawings` (batch
  `20261110T055432Z`, metadata only): 1.35% square, 88.17% portrait, 10.48% landscape, aspect
  p5/p50/p95 0.463/0.750/1.333. The real `SiglipImageProcessorPil` at the pinned revision turns a
  512 x 384 drawing into 224 x 224 — a squash, on nearly every drawing in the corpus.
  `prepare_drawing` therefore resizes the long side to `size` and pads with the drawing's own
  edge colour (per-channel median of the outermost pixels), not the renderer's white, which
  would frame a grey photograph in bars no training image has.
- **2026-11-14 — S6b1: binarising after padding turned whole photographs into ink.**
  *Hypothesis:* Otsu over the padded, resized drawing separates marks from paper. *Result:* no.
  On 60 drawings (seed `20261114`, an **unstratified** `numpy` draw without replacement —
  S6b3's sampler is in #29, not on `main`) the median drawing came out **74.2% ink** and the worst
  exactly **75.0%**, the share of a 384 x 512 drawing left after padding it square: the white
  padding was the brightest class, so the whole page fell on the ink side. Fixed by thresholding
  before padding. The order still matters under the local threshold that replaced Otsu (next
  fact) — padding first draws a bar of ink along each seam — and
  `test_binarising_a_non_square_photograph_thresholds_the_drawing_not_the_padding` pins it on
  grey paper: 268 ink pixels padding first, against the drawing's 12. (Its first version used
  light paper on an 8px canvas and, once the threshold went local, passed in either order; an
  independent review caught that, and a pad-first mutation now fails it.)
- **2026-11-14 — S6b1: a global threshold turns lighting into ink, so binarising is local.**
  *Hypothesis:* Otsu on the drawing alone is enough. *Result:* no. Same 60 drawings: in the
  median one **39.8%** of the photograph's own edge binarised to ink, and in 42 of 60 more than a
  quarter — shadows, vignetting, the table round the sheet. Replaced with a local threshold (ink
  when more than `binarise_offset` darker than the mean of a `binarise_window` square; Bradley and
  Roth's published 1/8 and 15%, **untuned**): edge-as-ink median **4.1%**, more than a quarter on
  5 of 60; ink overall p50/p95/max **5.4% / 13.6% / 36.1%** of the drawing, cropped to the
  annotated box 6.3% / 14.0% / 39.7%. Its cost is pinned by a test: a solid dark area binarises to
  its outline. S6c2's binarised row now measures this method, and should say so.
- **2026-11-14 — S6b1: 1.89% of the annotated boxes reach past their image, all by at most a
  pixel.** 3,311 of 174,981 once rounded outwards to whole pixels, maximum overshoot **1.00 px**,
  none with zero area. A strict check would have refused all of them, so `prepare_drawing` clamps
  within `BOX_TOLERANCE = 1.0` px and refuses beyond; corpus-wide that refuses none.
- **2026-11-14 — S6b1: the processor adds nothing after `prepare_drawing`.** The pinned
  processor gives identical `pixel_values` for a prepared array and for a PIL image of it
  (max |diff| 0), and both equal plain `(x / 255 − 0.5) / 0.5`: at 224 its resize is a no-op.
  So `prepare_drawing` is the only resampling between a decoded drawing and the tower, and
  handing the processor an array instead of an image changed nothing it computes.
- **2026-11-14 — S6b1: the inference direction leaves a rendered canvas alone, and the
  augmentation is cheap enough per drawing but not per epoch.** On 150 real Quick, Draw!
  drawings (the first 50 of `house`, `cat` and `bicycle` from the public bucket, read
  anonymously) `prepare_drawing(render_strokes(s))` equals the render on **150/150**.
  `augment_canvas` took **7.6–8.6 ms** mean, p95 10.4–12.3 ms over two runs, then
  `prepare_drawing` about 1 ms; the same seed gave identical output 20/20. At S6b2's ~500k
  records that is about **70 minutes an epoch single-threaded** against rendering's 3 — S6b2
  needs loader workers, and this, not rendering, is the number to profile first.
- **2026-11-14 — S6b1: preparing a full-resolution upload costs more than recognising it.** A
  4032 x 3024 x 3 array took **0.32–0.42 s** in colour and 0.12–0.28 s in greyscale across runs,
  against the tower's 0.11 s warm forward pass; a 512 px Amateur Drawing takes 31 ms mean
  (p95 58 ms). Amateur Drawings was resized by Meta, so no corpus figure shows this — a parent's
  phone will. Not optimised: an integer pre-shrink before the area resize is the obvious fix and
  is KAN-71's to ask for.
- **2026-11-14 — S6b1: the first lighting augmentation fired and did nothing.** It shifted
  brightness and stretched contrast both ways, and on white paper a brighter, punchier draw
  clipped the page back to 255: one seed in four on the test square changed no pixel. Lighting now
  only darkens and flattens (shading, exposure loss, contrast loss), which is what a photograph of
  a page does; a test checks eight seeds all reach the paper.
- **2026-11-14 — S6b1: the new path end to end, on one real drawing.** The first `house` record,
  rendered by `render_strokes_png` and run through `python -m primer.drawing.smoke` (decode,
  `flattened`, `prepare_drawing`, the pinned tower on CPU): `house` at **0.3026**, then `tooth`,
  `square`, `castle`, `barn`; 0.11 s warm. **Evidence about wiring, not quality** — one drawing,
  and still no `drawing_top5_acc` until S6c.
- **2026-11-14 — S6b1 departs from this plan in two places, both on purpose.** `ink` and
  `background` carry over from `drawing_render.yaml` as well as `size` — "binarise to the
  renderer's black-on-white convention" names them, and a copy would be the drift the module
  exists to prevent. And `flattened` stays in `model.py`, as this plan says and against KAN-31's
  description, which recommends moving it: it is Pillow, and moving it would break the ticket's
  own no-image-library acceptance. The shipped `greyscale: false` and `binarise: false` keep what
  S6a did and **decide neither question** — colour versus greyscale is the KAN-38 owner's, on
  S6c2's numbers. None of these figures is in MLflow: they measure preprocessing rather than
  compare models, and there was no host yet (KAN-107; one exists as of 2026-11-15). S6b2 inherits the remaining half of the
  single-path guard — asserting the training loader imports `augment_canvas` from here.
- **2026-11-15 — S6b1: the first independent review found the single-path guard half-blind.**
  *Hypothesis:* the guard catches a second preprocessing path in the drawing path. *Result:* not
  as written. It read only `node.module`, so `from torchvision import transforms` and
  `from scipy import ndimage` passed, as did `.convert(mode="L")` and every Pillow `resize`,
  `crop` and `thumbnail`: a reviewer added a torchvision `Compose([Grayscale, Resize])` to
  `drawing/data.py` and the guard stayed green. All four forms are now caught, each with a test,
  and the same mutation fails it. The guard is still a guard rather than a proof — a second path
  written in plain numpy under a new name passes it, as it passes KAN-87's. The same round found
  the encoder's `prepare=` argument and the processor-size coupling untested (both now pinned by
  a mutation-checked test), hard-coded augmentation constants (now in the YAML), a white paper
  tint that clipped 54.8% of the texture away (tints now leave room for it, enforced at load),
  and an augmentation config with inverted levels that drew blank pages (now refused). A second
  round confirmed all of it by mutation and found three smaller gaps the fixes left — three moved
  settings with no test that they are read, the size check never shown to accept a plain dict
  nor to explain a processor without a fixed square, and `import torchvision` followed by
  `torchvision.transforms.…` slipping past the guard — each now closed with a mutation-checked
  test.
- **2026-11-15 — S6b2: the frozen Quick, Draw! drawings, measured whole.** `v1.1`'s `drawings`
  (read through `primer.data.catalog` at its recorded generations, 15 s): **632,746** rows, all
  `quickdraw`, `source_id` and `record_id` both unique, 345 labels at **1,615–1,977** drawings
  each (median 1,858), `license` CC-BY-4.0 and `attribution` present on every row. *Hypothesis:*
  some records would trip `render_strokes`, since `valid_strokes` accepts three runs where the
  renderer requires two (the open question S6b handed on). *Result:* **none** — every record
  renders, and none carries a third run. So the loader raises on a refusal, naming the record,
  rather than skipping it: one would mean the pipeline and the renderer have diverged.
  Render plus `prepare_drawing` costs **1.19 ms mean, p95 1.85 ms** (every 50th record) — 3.3×
  S6b's 0.356 ms from one sparse category, as that fact warned.
- **2026-11-15 — S6b2: three labels differ from the vocabulary in case, and an exact match
  refused the whole version.** The data stores `the eiffel tower`, `the great wall of china` and
  `the mona lisa`; `quickdraw_categories.txt`, written in the bucket's listing order, has `The
  Eiffel Tower` and so on. Labels now match case-insensitively, and a vocabulary with two labels
  differing only in case is refused rather than guessed between.
- **2026-11-15 — S6b2: every drawing in the split was recognised by Quick, Draw!'s own model.**
  `recognized` is true on all 632,746 rows: the pipeline kept only drawings Google's classifier
  got right. The recogniser is trained and gated on sketches a classifier already found legible,
  so a `drawing_top5_acc` from S6c is measured on an easier set than the raw dataset — and
  further still from a child's drawing. S6c's fact should say so beside the number.
- **2026-11-15 — S6b2: the split, built on `v1.1`.** Salted SHA-256 of `source_id`
  (`configs/drawing_data.yaml`, salt `kan-38-s6b2`, 0.8/0.1/0.1): train **506,324** (80.02%),
  val **63,112** (9.97%), test **63,310** (10.01%); val and test each hold all 345 labels, at
  least 145 and 146 drawings per label. All three build in 1.8 s, since nothing is rendered until
  an item is read. The split is unstratified by design — a hash, not S6b3's samplers, which
  were in #29 and not yet on `main` when this was built — and per-label coverage above is what
  shows that did not cost a class.
  Not in MLflow: these describe the data, not a model, and there was no host then (KAN-107; one exists as of 2026-11-15).
- **2026-11-15 — S6b2: `v1.1` passes the stricter provenance check.** Review asked that blank and
  non-text `license` / `attribution` be refused, not only null ones; the earlier "present on every
  row" was a null check alone, so it was re-measured. `read_dataset("v1.1", split)` for all three
  splits (train 506,324, val 63,112, test 63,310 = **632,746**, 35 s including the bucket read):
  **0** rows blank or not text in either column (and, after a later review round made `source_id`
  and `label` require text too, 0 refused there: all 632,746 still load), each provenance column
  holding one distinct value
  (`CC-BY-4.0`; `Quick, Draw! Dataset, Google Creative Lab`). So the check refuses no row of the
  version this slice trains on. On each split `record(-1)` and `record(-n)` were accepted and
  `record(-n - 1)` raised `IndexError`.
- **2026-11-15 — S6c2: the sample.** 1,000 Amateur Drawings record ids, frozen in
  `src/primer/drawing/configs/stability_sample.txt`, drawn once from `v1.1`'s
  `character_drawings` (174,981 rows) as `default_rng(20261115).choice(sorted(record_id), 1000)`.
  **Unstratified** — a uniform random draw, the plan's stated fallback, because S6b3's
  proportional sampler is in #29 and not on `main`. It matches the corpus where checked: 1.6%
  square and 89.8% portrait against the corpus's 1.35% and 88.17%; all 1,000 CC-BY-NC-4.0. The
  same file in `v1` holds **174,983** rows against `v1.1`'s 174,981 — the two versions pin
  different generations of one path — so the sample names its version and S6d must read `v1.1`.
- **2026-11-15 — S6c2: preprocessing moves the baseline's answer on most children's drawings.**
  S6a's zero-shot baseline on CPU, 4,000 forward passes in 802 s, `v1.1`, the sample above.
  *Hypothesis:* on a corpus the vocabulary cannot name, preprocessing would flip top-1 often, but
  mostly where the margin is thin. *Result:* both halves, and the second less than expected.

  | Adjacent pair | top-1 changes | ... where the margin was above median | top-5 overlap |
  |---|---|---|---|
  | as published → greyscale | **25.5%** | 10.0% | 0.765 |
  | greyscale → binarised | **49.9%** | 35.8% | 0.393 |
  | binarised → cropped to the box | **41.3%** | 24.6% | 0.561 |

  | Variant | top-1 confidence median | top-1/top-2 margin median | distinct top-1 labels | most common top-1 share |
  |---|---|---|---|---|
  | as published | 0.103 | 0.051 | 108 | 53.3% |
  | greyscale | 0.081 | 0.037 | 110 | 50.8% |
  | binarised | 0.085 | 0.039 | 127 | 51.5% |
  | cropped, binarised | 0.093 | 0.044 | 123 | 54.6% |

  Colour alone moves one drawing in four, and one in ten even where the model had a preference.
  Binarising is the largest single move: half of all answers change and **only 39% of the top
  five survives** — so the local threshold (S6b1) changes what the model sees far more than
  colour does, and the binarised row is a different input, not a cleaned-up one. Cropping to the
  annotated box moves 41% again; that row is an upper bound the product cannot reach (no box at
  upload). Margins are thin everywhere (median 0.04–0.05 on sigmoid scores, against 0.098 between
  `house` and `barn` on S6a's smoke drawing), which is the "forced near-miss" the plan predicted —
  yet the above-median half still flips 10–36%, so the movement is not only tie-breaking.
  **Over half of all drawings get one label under every variant, and it is `squiggle`**
  (`top1_label_share` 0.51–0.55): asked to name a child's drawing of a person from a vocabulary
  with no person in it, the baseline reaches for the category that means "a scribble". That is
  KAN-111's gap made concrete, and a reason for that ticket rather than for this slice to act on.
  It also means the baseline is already concentrated before any fine-tune — the collapse
  signature S6d is told to watch for — so S6d must read its stability against this, not against
  zero, and a fine-tune that moves drawings *off* `squiggle` may show as *less* stable while
  being better. *Second hypothesis:* the measurement reproduces. *Result:* a full re-run gave
  every figure above **identically** (779 s), so S6d's comparison is against fixed numbers. **Not accuracy**, and nothing here says which variant is right. Not in MLflow:
  there was no host then (KAN-107; one exists as of 2026-11-15); the summary JSON's fields are what an MLflow run would log.
- **2026-11-15 — S6c2: the decision the plan asked for, and the one it did not.** The rank
  statistic is **top-5 set overlap** (`evaluate.py` docstring has why). Whether the 0.85 gate
  keeps reading the rendered Quick, Draw! number is **not decided here** — it is the KAN-38
  owner's, and the plan's acceptance asked for a recorded decision this slice is not entitled to
  make. What these numbers add to that decision: the gate's number is taken on drawings a
  classifier already recognised (S6b2), while on children's drawings the same model's answer
  moves 25–50% under preprocessing alone.
- **2026-11-15 — S6e: three models chosen, downloaded with approval, and measured before use.**
  From the brief, on licence and the 8 GB rule: **Florence-2 base** (MIT) for the description and
  character boxes, **SAM 2.1 small** (Apache-2.0) for masks, **ViTPose base** (Apache-2.0) for
  keypoints; `body_type` takes no model of its own. Each pinned by full revision in
  `configs/drawing_sheet.yaml`. Florence-2 comes from `florence-community/Florence-2-base`, not
  `microsoft/`: the Microsoft repo needs `trust_remote_code` and runs three Python files from it,
  while transformers 5.23 loads the converted repo natively — same model, MIT, weights and JSON
  only (chosen by the user). On disk: 0.47 / 0.18 / 0.34 GB. SAM 2's image processor needs
  **`torchvision`**, installed with approval as `0.29.1+cu130` to match the CUDA torch (6.6 MB,
  `--no-deps`, `pip check` clean). *Hypothesis:* photo-trained models would mostly work on
  children's drawings. *Result, on the first 40 drawings of S6c2's frozen sample against the
  dataset's own annotations, GPU:* Florence-2 `<OD>` finds the figure at IoU ≥ 0.5 on **37/40**
  (median 0.89), but also boxes `human face` 28 times and `footwear` 19 times beside `person` 33
  — so a box ≥ 80% inside a larger one is folded into it rather than made a character. SAM's mask
  matches the annotated segmentation at IoU ≥ 0.5 on **26/40** (median 0.68), slightly under the
  figure (31% of the box against the annotation's 40%). ViTPose places **61%** of annotated
  joints within 10% of the figure's size (PCK@0.1). SAM loads with a transformers warning that
  the checkpoint is `sam2_video` read into `Sam2Model`; the masks above are its output anyway.
- **2026-11-15 — S6e: the acceptance, measured — every field always filled, two characters found
  as two in 12 of 20.** `CharacterSheetRecognizer` on real drawings, GPU, warm, all four models
  resident (**2.00 GiB peak VRAM**). 40 single-figure drawings: one sheet on 37, two or three on
  3; every one of the 45 sheets carries candidates, embedding, crop, mask, a known body type and,
  for humanoids, 17 joints; a description on 40/40; **0.82 s** a drawing mean, p95 1.32 s. Body
  type: 33 humanoid, 5 creature, 7 object, against 40 annotated human figures — so about one in
  six children's figures is not read as a person, and KAN-42 would place rather than repose it.
  20 composites of two real figures side by side (in memory, never written): **exactly two
  sheets on 12/20**, one on 6, three or four on 2; all 37 sheets complete; 1.07 s a drawing.
  The plan's acceptance — "one sheet per character" — therefore holds on 60% of two-figure
  drawings, not on all of them; the misses are the detector boxing two figures as one. In CI the
  acceptance runs on fake weights through `build_book`, with a stand-in for the approve step
  (KAN-64). Not in MLflow (KAN-107). Unstratified sample, as S6c2's.
- **2026-11-15 — S6e: what review changed, and what it did not.** Sheets now come back **most
  confident first**, which is what `DrawingAnalysis.characters` and `.main` promise and what
  `build_book` takes as the story's subject; they had been in box-area order, so a large doubtful
  object could have become the subject ahead of a smaller, sure one. Joints are normalised
  against the pixel bounds the crop is actually saved at (floor of the top-left, ceil of the
  bottom-right) rather than the raw float box, so a fractional detection no longer shifts the
  skeleton by up to a pixel on the saved crop. A mask with no pixels falls back to the unmasked
  box instead of whitening the child's lines; a box wholly outside the drawing is dropped; a
  joint that is NaN or infinite is kept as not visible; and a failing model call now says which
  step, and which character, failed. None of these changes a count above (sheets per drawing,
  body types), but the figures were **not** re-measured with the real models afterwards.
  `HuggingFaceSheetModels` itself — the pose box conversion, the detection pairing — runs only
  against the real weights and is not exercised in CI; the measured figures above are its test.
- **2026-11-15 — S6c2: what the figures above were taken under, and what review changed.** The
  figures are from the **CPU, fp32** run (S6a's baseline, as stated), before the summary recorded
  its own execution. It now records the resolved `device` and `dtype`, the prompt template,
  count and a hash of the prompt text, every scoring setting, and each variant's preprocessing
  settings, and `stability --device cpu` pins the CPU baseline on a machine with a GPU, whose
  bf16 moves confidences about 20% (Verified fact on the CUDA torch). Review also fixed three
  things that do not move the table: top-5 overlap is divided by the labels there are when fewer
  than five (this vocabulary has 345, so the table is unchanged), a per-call `prepare` whose
  `render.size` differs from the checkpoint's resolution is now refused rather than resampled
  twice, and the `top1_change_rate_confident` docstring said the opposite of what it measures:
  flips that were only near-ties would pile up below the median margin and leave this rate near
  zero, and a rate close to the overall one would say the flips are spread evenly. In all three
  pairs it sits below the overall rate (10.0% against 25.5%, 35.8% against 49.9%, 24.6% against
  41.3%) but far above zero: some flips are near-ties, and confident answers moved too. The
  figures were **not** re-measured after these changes; none of them touches a number in the
  tables. A second review round added guards that cost nothing on the real data: each image's
  bytes must match its recorded `image_sha256` (checked on five sample drawings against the
  bucket: all match; `record_id` is unique across `v1.1`'s 174,981 rows, so the 1,000 ids match
  1,000 rows), scores must be sigmoid outputs in 0-1, `--out`'s folder must exist before the
  13-minute run starts, and each pair's summary carries `confident_drawings`, the size of the
  above-median subset, which is half the sample unless the median margin is 0 (a saturated or
  collapsed model, S6d's case to watch). Left for later, not done here: a `--data-uri` flag like
  `primer.data.cli` has, and the share of drawings whose top-1/top-2 margin is exactly 0, which
  would make a bf16 GPU run comparable with this CPU baseline.
- **2026-11-15 — Local GPU work runs: `.venv`'s torch is now a CUDA build.** *Supersedes* the
  2026-11-15 fact "The GPU is present; the installed `torch` cannot see it" and the CPU-only notes
  in earlier facts, which stay as the record of what was true then. `torch` went from
  `2.15.0+cpu` to **`2.14.1+cu130`** (CUDA 13.0) from `https://download.pytorch.org/whl/cu130` —
  2.14.1 because no Windows Python 3.13 CUDA build of 2.15 exists; it meets the `drawing` extra's
  `torch>=2.4`, and `pip check` is clean. `accelerate 1.15.0` was installed alongside, for
  Hugging Face training (device placement, mixed precision). Checked in this session, not only
  reported: `torch.cuda.is_available()` is True on an **RTX 4060 Laptop GPU, 8.0 GiB**, bf16
  supported (driver 592.82). `python -m primer.drawing.smoke --device cuda` ran the pinned SigLIP
  2 checkpoint in bf16 on the GPU **for the first time** — the CUDA path S6a's facts called
  untested — with the same top 5 as CPU (`house`, `tooth`, `square`, `castle`, `barn`), **0.01 s**
  warm against 0.12 s on CPU, and **1.23 GB peak VRAM**: the measured figure AGENTS.md asks for,
  for inference. Run twice, in two sessions, identically. The drawing tests pass on the new torch.
  **Caveat:** `house` scored **0.2451** in bf16 on the GPU against **0.3026** in fp32 on the CPU.
  The ranking is identical, so `drawing_top5_acc` is unaffected, but confidences move ~20%
  between devices — no confidence threshold or KAN-71 cache key is portable between them, as the
  `CONFIDENCE_DECIMALS` comment in `model.py` already warned for the embedding. Fine-tuning VRAM
  is still unmeasured; that is S6d's to record.
- **2026-11-15 — S6b3's strata, measured over the real corpus.** `dvc pull` of
  `data/character_drawings` gives **174,981 rows** — the source docstring's "over 178,000" is the
  annotation count, not what survives preprocessing. Building the four strata over all of them:
  **126 cells, not the 256 four bins would allow**, because `aspect` supports only **two** bins.
  Its 25th, 50th and 75th percentiles are all **0.75** — **61.8%** of the corpus is exactly
  3:4 portrait — so `pd.qcut` drops the duplicate edges. (An earlier draft of this fact said
  "three quarters"; the quartiles only need a bit over half the mass at one value, and the
  measured share is 108,087 of 174,981.) That path was specified defensively and turns
  out to be the live case, not an edge case.
  **Pooling is rarer than this slice assumed:** 39 of the 126 cells fall under `min_size = 100`,
  and together they hold **1,291 rows, 0.7% of the corpus**. The slice previously said pooling
  would be "a routine path and not an edge case"; that was wrong and is corrected above.
  After pooling: **87 strata**, largest 6.3% of rows, smallest 0.06%. Measured ranges:
  `long_edge` 133–12,000, `framing` 0.004–1.003 (a box can marginally exceed its frame), `area`
  **0.0**–258,572, and no nulls in any of the four.
- **2026-11-15 — The two samplers behave as specified on the real corpus.** Drawing 1,000 rows
  from all 87 strata: the **proportional** sampler puts 6.4% in the largest stratum against the
  corpus's own 6.3%, and the **uniform** sampler flattens that to 1.2%. Both return exactly 1,000
  rows, both reproduce their draw under the same seed, and both carry `license` and `attribution`
  through. This is the difference the slice exists to make legible: using the uniform draw for an
  evaluation set would over-represent the corpus's rare modes fivefold and report a number the
  product never sees.

- **2026-11-15 — The stratum-occupancy distribution, which acceptance clause 5 asks for.**
  Over the 87 pooled strata: smallest **106** rows, median **884**, largest **10,991**. Deciles of
  stratum size are 106 / 183.6 / 354 / 884 / 2,509.5 / 5,545.4 / 10,991 at the 0th, 10th,
  25th, 50th, 75th, 90th and 100th percentiles — interpolated, so only the 0th, 50th and
  100th are sizes an actual stratum has. (The 25th lands at position 21.5 of 87, between
  strata of 351 and 357 rows; it prints without a decimal only because their mean is whole.) Half the corpus sits in the largest **12** strata, 80% in the
  largest 31, 90% in the largest 46. So the distribution has a long thin tail rather than a few
  dominant modes, which is why the uniform and proportional samplers diverge as much as they do —
  the uniform draw gives the 46 smallest strata the same weight as the 12 that hold half the rows.
- **2026-11-15 — The `aspect` bin does not separate portrait from landscape, and the PR body was
  wrong to say it does.** The realised edge is **0.75**, not 1.0, because the bins are quantiles.
  So bin 1 is "wider than 3:4", which mixes orientations: of 174,981 rows, 154,290 are portrait,
  18,347 landscape and 2,344 square — and **7,927 portrait rows (5.1% of all portrait drawings)
  fall above the 0.75 edge** into the same bin as the landscape ones. What the bin actually
  separates is "exactly 3:4 or narrower" from "everything else", which is a mode indicator rather
  than an orientation one. A fixed edge at 1.0 would give a genuine orientation split; a quantile
  edge cannot. Whether that is worth having is the open question on this slice.
- **2026-11-15 — S6c: S6a's zero-shot baseline scores `drawing_top5_acc` = 0.4956 and fails the
  0.85 gate.** Measured with `python -m primer.drawing.evaluate --model
  src/primer/drawing/configs/drawing_baseline.yaml --version v1.1 --split test --device cuda` over
  **every** drawing of S6b2's test split, **63,310**, read from `gs://young-illustrators-primer-data`.
  No sample, so no sampler applies. Taken on the **RTX 4060 in bf16** at encoder revision `75de2d55`,
  prompts sha256 `9b82e482…`. It ran in 757 s, 0.012 s per drawing including render and PNG
  round-trip. The run started from an uncommitted tree identical to commit `b5e7294`, which the file records as its `git_sha`. `check_gate.py --only drawing` on the file prints
  `FAIL drawing_top5_acc >= 0.85: actual=0.4956`, a verdict rather than `metric missing`. The chance
  baseline is 0.0145.
  - **In MLflow (backfilled the same day).** The shared server came up later on 2026-11-15:
    MLflow 2.17.2 on VM `mlflow` in the shared project, reached through an IAP tunnel. The run is
    `c2b6818759af457e972d868b77019225` in experiment `yip-drawing`, run name
    `s6c-siglip2-zero-shot-baseline`. It was logged from the metrics file above, not re-scored.
    It carries the model-development tags (`where=local`), 23 params, `drawing_top5_acc`, the chance
    baseline as `baseline/drawing_top5_acc`, and per country `slice/country_code/<code>/drawing_top5_acc`
    and `.../n`. Artifacts are `eval/<metrics file>` and `CARD.md`. `check_gate.py --mlflow-run-id`
    then wrote `gate/drawing_top5_acc` and the tag `gate_passed=false`.
  - **Two deviations.** First, slice metrics use `slice/<key>/<value>/<metric>`, not
    model-development.md's `slice/<key>=<value>/<metric>`: MLflow rejects `=` and `:` in metric
    names. Second, the client is `mlflow-skinny==3.18.0`, against a 2.17.2 server. Both
    `mlflow==2.17.2` and `mlflow-skinny==2.17.2` were tried first. The full package pins
    `pandas<3` and `pyarrow<18`, and pyarrow 17 has no Python 3.13 wheel. The skinny 2.17.2 would
    downgrade `packaging` 26.3 → 24.2 and `protobuf` 7.36 → 5.29. The 3.18 client changed no
    installed package.
  - **What the number is over.** Top-5 on **rendered** Quick, Draw!: the gate's number, not the
    product's. Every v1.1 drawing has `recognized=True`, meaning Quick, Draw!'s own model already
    named it, so this set is easier than raw sketches. On children's drawings, S6c2 measured this
    same baseline's top-1 moving 25–50% between preprocessing variants alone, with 51–55% of
    drawings coming out `squiggle`. That is not accuracy, but it says 0.4956 is not a floor for the
    product.
  - **`squiggle` again.** On a random 300 of these drawings (seed 0, a diagnostic, not the
    result), `squiggle` was the top-1 for 82 (27%), and that 300 scored 0.52 top-5.
  - **Per country.** 165 countries appear. 54 have at least `SMALL_SLICE` (100) drawings and are
    judged; they hold 61,350 of the 63,310. Judged slices run from 0.4333 (BE, n=210) to 0.6471
    (CL, n=102). The largest are US 0.4774 (n=28,557), GB 0.4689, CA 0.4753, DE 0.5143 and AU
    0.5246. Differences of that size over a few hundred drawings are within noise, and nothing here
    is adjusted for label mix per country. *(Superseded 2026-11-16 by S6g: with label mix
    controlled, nine countries are named, so "within noise" was withdrawn in `CARD.md`.)*
  - **Device and dtype matter for S6d.** bf16 on GPU ranks near-ties differently from fp32 on CPU:
    S6a's `house` scored 0.2451 against 0.3026. S6d's comparison has to be taken with `--device
    cuda` (bf16) to be like for like. S6c2's stability figures were taken on CPU in fp32.
  - **First attempt, for the record.** A `--limit 300` timing probe scored 0.0033, below chance. The
    split frame is ordered by label, and its first 300 rows are all `the eiffel tower` (192) and
    `the great wall of china` (108). Hypothesis: the pipeline was broken. Result: it was not; the
    labels are hard, and a random 300 scored 0.52. `--limit` takes the first N rows, which is why
    its help text says "never a result".
  - **What can be gated, after review (Copilot, 2026-11-15).** The top-level `drawing_top5_acc` is
    written only for the complete `test` split: a `--limit` probe and `--split val` both omit it, so
    `check_gate` says `metric missing` and `--mlflow-run-id` cannot tag them `gate_passed=true`
    (`val` chooses the model; it stays diagnostic). The ratio is written unrounded, because 53,811
    of 63,310 is 0.8499605 and rounds to a passing 0.85. An empty `--version` and a
    `prompt_template` without `{label}` are refused before any bucket or weights are read. The
    0.4956 above is unchanged: it was the four-place display of the same hits. Once the arguments
    parse, the previous run's `--out` file is moved to `<out>.previous` (the first free `.previous.N` if that is taken) before any other refusal or
    load, so a run that dies cannot leave an old result at `--out` for `check_gate` to read, and a
    probe reusing the path does not destroy a full-split result; only a file with `"stage":
    "drawing"` is moved, anything else is refused untouched. The result is written beside and
    renamed into place. The file also records `gate_eligible`, `data_uri`, and the package's own commit and
    whether its tree was dirty.
  - **The golden ceiling, re-counted.** `configs/golden/scenarios.jsonl` holds 80 book scenarios
    over 16 distinct `drawing_label`s. All 16 are in the 345, case-insensitively and exactly, so a
    flawless recogniser reaches 1.0. That is a property of the golden set, not of this number,
    which is not taken over it.
- **2026-11-15 — S6f: what moves S6a's zero-shot answer, measured.**
  - **The run.** `python -m primer.drawing.sensitivity --version v1.1 --split val --sample 2000
    --device cuda --mlflow` scored a seeded uniform draw (seed 20261115) of 2,000 **val** drawings
    on the RTX 4060 in bf16, at code `8c47145`, in 285 s. It is MLflow run
    `d99d75b514934b18836e4ad94ddbc32f` in `yip-drawing`. Baseline top-5 on the sample is 0.4755.
    That is lower than S6c's 0.4956 on `test`, but this is a different split and 2,000 drawings,
    so the two are not comparable figures.
  - **Reading the figures below.** Each is the top-5 change against the same drawings unperturbed,
    with its 95% paired bootstrap interval, then the top-1 change rate (S6c2's `pair_stats`).

    | Perturbation | Drawings | Top-5 change [95% CI] | Top-1 changes |
    |---|---|---|---|
    | drop the last stroke | 1,728 | −0.117 [−0.134, −0.098] | 40% |
    | drop the last two | 1,440 | −0.199 [−0.222, −0.176] | 53% |
    | line width 1 px (shipped: 3) | 2,000 | −0.004 [−0.017, +0.009] | 32% |
    | line width 5 px | 2,000 | +0.002 [−0.009, +0.013] | 24% |
    | line width 7 px | 2,000 | +0.000 [−0.014, +0.013] | 31% |
    | erasure, ≥5% of ink removed | 202 | −0.045 [−0.089, −0.005] | 18% |
    | prompt `{label}` | 2,000 | −0.042 [−0.054, −0.029] | 29% |
    | prompt `a sketch of a {label}.` | 2,000 | +0.033 [+0.019, +0.047] | 42% |
    | prompt `a child's drawing of a {label}.` | 2,000 | +0.043 [+0.029, +0.059] | 50% |

  - **Stroke count matters most.** Losing the last one or two strokes costs 12–20 points.
  - **No clear average change in top-5 accuracy from line width on this sample** at 1–7 px: all
    three intervals span zero. That is absence of evidence, not equivalence: no margin was stated
    or justified, though all three intervals fit within ±2 points. Top-1 changes on 24–32% of
    drawings, so the label the product shows first does move. (The re-run below finds 7 px worse.)
  - **The prompt template is worth +4.3 points on `val`.** `a child's drawing of a {label}.` beats
    the then-shipped `This is a photo of {label}.`. The KAN-38 owner switched `prompt_template` to
    it on 2026-11-16 (Decisions); every figure in this entry predates the switch. The figure was taken on `val`, so
    a decision taken on it leaves `test` clean.
  - **The training erasure barely erases.** With erasure forced on at the shipped settings (up to 3
    rectangles of up to 20% a side), the median drawing loses **0.5%** of its ink. Only 202 of
    2,000 lose ≥5%, so the erasure row is measured on a tenth of the sample and its interval is
    wide. In training, erasure fires on 30% of drawings, so most training canvases are not
    meaningfully erased. This is an Open question for S6d.
  - **Occlusion**, on the first 20 sample drawings the baseline ranked in its top five, with 32 px
    patches. The median drawing loses 0.076 of the true label's confidence when its single most
    important patch is erased. Its three most important patches carry half the total drop
    (median `top3_share` 0.50), so the answer rests on a few regions but not on one. The
    per-drawing maps are in the run's `sensitivity/` artifact (runs before S6f2; later runs use `eval/`).
  - **What this does not cover.** Sensitivity to training hyperparameters, which is S6d's; and
    children's drawings, where S6c2 measured the preprocessing.

- **2026-11-16 — S6c under the switched prompt: `drawing_top5_acc` = 0.5436, still a gate FAIL.**
  The same command as S6c's 0.4956, over all **63,310** test drawings, RTX 4060 in bf16, encoder
  revision `75de2d55`, from clean commit `b749f34`, with only `prompt_template` changed (prompts
  sha256 `d3425b53…`). It ran in 942 s. `check_gate.py --only drawing` prints `FAIL
  drawing_top5_acc >= 0.85: actual=0.5436`. MLflow run `b72bc442f32f43cba857e9127f2b6c6f` in
  `yip-drawing`, run name `s6c-siglip2-zero-shot-child-prompt`, tagged `supersedes_run` =
  `c2b68187…` and `gate_passed=false`, logged from the metrics file by the same path as the
  backfill.
  - **+4.8 points on `test`** against +4.3 [+2.9, +5.9] on `val` in S6f: the gain carried over
    from the split it was chosen on, and it is a better prompt, not a better model. S6d's
    fine-tune must beat 0.5436 under this prompt, not 0.4956.
  - **Per country.** The same 54 judged slices now run from 0.4735 (RO, n=452) to 0.6765 (CL,
    n=102). US 0.5282 (n=28,557), GB 0.5183, CA 0.5343, DE 0.5573, AU 0.5712: every large slice
    rose by 4–6 points, so the switch did not open a gap between countries.

- **2026-11-16 — S6c2 under the switched prompt: children's drawings get less stable, and
  confidently wrong.** S6c2's command (`evaluate stability --version v1.1 --device cpu`), CPU fp32,
  the same 1,000 frozen drawings, 999.8 s, prompts sha256 `d3425b53…`. Between #33's merge and
  `b749f34` nothing on the stability path changed except comments and this template, and the old
  table reproduced exactly, so the template is the only variable. Old figures in brackets.

  | Adjacent pair | top-1 changes | ... where the margin was above median | top-5 overlap |
  |---|---|---|---|
  | as published → greyscale | **33.7%** [25.5%] | 22.2% [10.0%] | 0.745 [0.765] |
  | greyscale → binarised | **66.4%** [49.9%] | 60.2% [35.8%] | 0.534 [0.393] |
  | binarised → cropped to the box | **49.5%** [41.3%] | 44.0% [24.6%] | 0.681 [0.561] |

  | Variant | top-1 confidence median | margin median | distinct top-1 | most common top-1 share |
  |---|---|---|---|---|
  | as published | **0.929** [0.103] | 0.035 [0.051] | 160 [108] | 16.8% [53.3%] |
  | greyscale | 0.851 [0.081] | 0.053 [0.037] | 144 [110] | 20.3% [50.8%] |
  | binarised | 0.212 [0.085] | 0.032 [0.039] | 135 [127] | 42.8% [51.5%] |
  | cropped, binarised | 0.257 [0.093] | 0.035 [0.044] | 123 [141] | 36.2% [54.6%] |

  - **The most common answer is now `The Great Wall of China`**, not `squiggle`, under every
    variant. One possible mechanism, unmeasured: the template reads "a child's drawing of a The
    Great Wall of China.", and the shared prefix "a child's drawing of" fits every drawing here.
  - **Confidence jumped tenfold on unbinarised uploads** (median 0.10 → 0.93) while the margin did
    not grow, so a high sigmoid score now says little about which label is right. Nothing in
    `src/` thresholds the recogniser's confidence today; anything that later does would read it
    as certainty.
  - **Top-1 flips rose in every pair**, and in the confident half they roughly doubled. Top-5
    overlap rose for two pairs, so the top five as a set is steadier there while its order is not.
  - This is the pattern S6d's acceptance names: a gain on rendered Quick, Draw! (+4.8, above)
    together with a drop in stability. It is measured here on the prompt, before any training.

- **2026-11-16 — S6f re-run under the switched prompt: the same picture, a little sharper.** The
  same command and seed (20261115, 2,000 `val` drawings, RTX 4060 bf16) at commit `5b57dee`, 308 s,
  MLflow `dfaee7e263744e9e85ce939c30489128`. The shipped template is now the baseline, so the model
  card's template is one of the alternatives. Baseline top-5 **0.518** (was 0.4755).

  | Perturbation | n | top-5 change [95% CI] | top-1 changes | earlier run |
  |---|---|---|---|---|
  | drop the last stroke | 1,728 | **-0.147** [-0.166, -0.128] | 46.8% | -0.117 |
  | drop the last two | 1,440 | **-0.218** [-0.242, -0.196] | 60.9% | -0.199 |
  | line width 1 px | 2,000 | -0.012 [-0.026, +0.004] | 36.6% | ≈ 0 |
  | line width 5 px | 2,000 | +0.000 [-0.011, +0.012] | 27.3% | ≈ 0 |
  | line width 7 px | 2,000 | **-0.025** [-0.038, -0.011] | 37.6% | ≈ 0 |
  | erasure (≥ 5% ink removed) | 202 | -0.020 [-0.054, +0.010] | 24.8% | -0.045 |
  | prompt `{label}` | 2,000 | **-0.085** [-0.100, -0.071] | 51.7% | -0.042 vs old |
  | prompt `a sketch of a {label}.` | 2,000 | -0.010 [-0.021, +0.003] | 32.3% | +0.033 vs old |
  | prompt `This is a photo of {label}.` | 2,000 | **-0.043** [-0.059, -0.029] | 49.5% | baseline then |

  - **A reproducibility check.** The model card's template scores 0.4755 here, exactly the earlier
    run's baseline: same drawings, same seed, two GPU bf16 runs. (Its -0.043 is the earlier +0.043
    with before and after swapped, so it is the negation by construction and checks nothing.)
  - **Uncorrected intervals.** About ten 95% intervals are reported with no multiplicity
    correction, so one in twenty could clear zero by chance. The 7 px result is the only
    line-width interval that excludes zero; treat it as suggestive given the uncorrected intervals.
  - **Missing strokes cost more under this prompt** (-14.7 against -11.7), from a higher baseline.
  - **7 px is worse than 3 px on this sample**, by 2.5 points [1.1, 3.8]; for 1 and 5 px we detect
    no clear change (1 px: -1.2 [-2.6, +0.4]). This is consistent with keeping the shipped 3 px,
    not proof that 3 px is best: no equivalence margin is claimed.
  - **Erasure no longer clears zero.** It still removes a median 0.5% of ink (1,798 of 2,000 below
    the 5% floor), so the earlier -4.5 and this -2.0 are both thin; the Open question on its
    strength stands.
  - **Occlusion:** median `top3_share` 0.58 (was 0.50), median `max_drop` 0.178 (was 0.076). The
    drops are larger in absolute terms because confidences are higher under this prompt. Read
    the share beside the patch counts, which this run's JSON holds per map and the summary
    reports as `inked_patches_median`: a median of 25.5 inked patches per drawing (range 12–37),
    so none of the 20 maps is trivially 1.0, and none has an undefined share (`top3_share` is
    `None` when no patch lowers confidence; `top3_share_undefined` counts those, and it was 0
    here). Computed from the run's saved JSON, not re-scored.

- **2026-11-16 — S6c3: both evaluation files round-trip through the real MLflow server.**
  `tracking.log_run` logged S6c's re-measured metrics file and S6c2's stability summary into the
  scratch experiment `yip-drawing-s6c3-check`, so that `yip-drawing` holds no duplicates. Runs
  `2741493f882a4d07bb4236563d78a7cf` and `7cece9c43d78483ab6524ee88cc665bf` both ended
  `FINISHED`.
  - **Accuracy:** 334 metrics and 23 params, the same counts as the backfill run `b72bc442`.
    `drawing_top5_acc` reads 0.5435950086874112 unrounded, and US reads 0.5282.
  - **Stability:** 42 metrics and 21 params. It is tagged `gate_eligible=false`, and
    `git_sha=unknown`, because that summary predates this slice's commit recording.
  - **Both:** artifacts are `CARD.md` and `eval/`.
  - **One client/server mismatch, found while checking.** The 3.18 client's
    `list_artifacts(run, "eval")` calls `/logged-models/search`, which the 2.17 server returns 404
    for. Logging is unaffected; only listing a sub-folder from this client fails.
  - **Tests:** 29 new tests. Three mutation checks were each caught by one failing test: the
    collision refusal, the `--limit` refusal, and the `bool` exclusion.

- **2026-11-16 — S6g: nine countries differ from what their label mix predicts.**
  `evaluate --per-drawing` scored all 63,310 v1.1 `test` drawings (RTX 4060, bf16, 967 s), from
  clean commit `8e7bdb0`, with `--model` pointed at #39's config so that the prompt is the one
  being shipped (`a child's drawing of a {label}.`). Top-5 **0.5435950086874112**, the same float
  as MLflow `b72bc442`. `bias_report` accepted the rows only after reconciling them with the
  metrics file. `8e7bdb0` is the *scoring* commit: `bias_report.py` did not exist there, and the
  statistics came from a pre-review draft of it whose commit was not recorded.
  - **Named, with Holm-corrected p:**

    | Below their label mix | Above it |
    |---|---|
    | RO −0.069 (0.034) | RU +0.046 (0.0035) |
    | SA −0.064 (0.0062) | TH +0.050 (0.0495) |
    | GB −0.032 (3.8e-05) | KR +0.059 (0.0040) |
    | US −0.025 (1.3e-11) | IN +0.070 (0.0092) |
    | | JP +0.117 (1.2e-06) |

  - **The raw test is not the same test.** Against the other countries' rate, it names only GB,
    US, TH, KR, IN and JP: the label-mix control reveals RO, SA and RU rather than explaining gaps
    away. TW (+0.068, p 0.055) and MY (+0.056) just miss.
  - **The estimation-error term matters.** Leaving out the expectation's own estimation error had
    put the US at p=1e-21 rather than 1.3e-11. Nine countries are named either way; TH is the
    nearest the line.
  - **Categories:** all 345 are judged (146–227 drawings each), with top-5 from 0.000 (`garden`)
    to 0.996 (`line`). Every label had drawings in other countries, so no drawing was left out of
    a country test.
  - **Not covered:** why the gaps exist (style is the guess; it is not measured); children's
    drawings; and a CPU/fp32 run.
  - **Review round, 2026-11-23:** an independent review of #45 added a 95% interval on each
    difference, a variance floor, and stricter reconciliation. The floor applies only when every
    outside rate is exactly 0 or 1, which the real run is not, so the numbers above do not move by
    construction. They were reproduced later by S6g2's real run on #74 (MLflow run `f4dd9b8c` in
    `yip-drawing-scratch`, scored again from clean `9f04d06`): the same nine countries, signs and
    Holm p-values. That run also found that the report's JSON had rounded floats to 10 decimals
    (the US's p written as 0), fixed here with a test.

- **2026-11-23 — S6f2: the move to `tracking.py` leaves every sensitivity metric as it was.**
  S6f re-run on 2,000 `val` drawings (seed 20261115, RTX 4060 bf16) from commit `2c7a3fc`, without
  `--mlflow`. The figures match the 2026-11-16 re-run (baseline 0.518; prompts −0.085, −0.009 and
  −0.043).
  - **Names and values.** `main`'s `mlflow_metrics` at `a38c7ab` and the new
    `tracking.sensitivity_metrics` were both run on that file. They give the same **98** names
    with **identical** values, and the `prompt_<n>` params name the same templates.
  - **Against the existing runs.** 98 is more than `dfaee7e2`'s set, because #39's review added
    `top3_share_undefined` and `inked_patches_median` to the occlusion summary. S6f2 adds and
    removes nothing.
  - **Tests.** The fixture's 68 names are pinned. Two mutation checks were each caught: dropping
    the early `--mlflow` refusal fails 2 tests, and logging a missing occlusion figure as 0 fails
    2.
  - **Real-server round trip (the slice's acceptance), done the same day.** The CLI itself ran
    with `--mlflow --owner s6f2-check` into the scratch experiment `yip-drawing-s6f2-check`, so
    `yip-drawing` holds no duplicate, from clean commit `a542d7d`. Run
    `8abefd45c455492c90322a20f72abc01` ended `FINISHED`.
    - It carries the shared tags: the owner given, `where=local`, `kind=sensitivity`,
      `git_dirty=false`, `gate_eligible=false`.
    - Its 98 metrics are the names and values `sensitivity_metrics` builds from the file. Its 14
      params include the same `prompt_<n>` templates. Its artifacts are `CARD.md` and `eval/`.
    - **Against `dfaee7e2`:** all 96 of that run's metrics are present with **identical values**,
      so the measurement reproduces exactly, a week apart. The only new names are #39's two
      occlusion figures.

- **2026-12-02 — S6d-1's capped wiring run. This proves the wiring, not the model (training ADR,
  clause 2).**
  - **The run.** `python -m primer.drawing.train --data-version v1.1 --mlflow --owner rishiparekh`
    ran from clean commit `66f8d0e` on the RTX 4060 (8 GB): 300 steps of 32 augmented `train`
    drawings (9,600, under 2% of `train`) in bf16 autocast over fp32 weights. It stopped on
    `max_steps` after **241 s**, well inside the 30-minute clock.
  - **Re-runs after review, same command and seeds.** Review changed both torch paths after
    `66f8d0e`: the non-finite guard in `step`, and the in-loop top-5, which now ranks as
    `evaluate.scored` does. Then the scoring arithmetic and the catalog read were shared.
    - **At `87b900c`** (clean tree, not logged): 300 steps, `max_steps`, 375 s, loss 7.72 → 3.07,
      `val`-subset top-5 0.5547 → **0.8281**, 5.27 GB, round trip true.
    - **At `42ca87c`** (clean tree, **logged**, run below): 300 steps, `max_steps`, **331 s**, loss
      7.72 at step 10 → 3.06 at step 300 (`loss_fell: true`), top-5 0.5547 → **0.8320**, peak VRAM
      **5.27 GB**, round trip true.
    - **The 0.832 / 0.828 gap is most likely run-to-run noise, not the tie rule.** `66f8d0e` (the
      old `torch.topk`) and `42ca87c` (the new rule and the shared helpers) agree on 0.832, and
      `87b900c` (the new rule) is two of 512 drawings lower. No two runs of identical code were
      compared, so an effect of the tie rule of up to two drawings is not excluded: read these as
      0.83 ± two drawings.
    - **The times, 241 s, 375 s and 331 s, are not explained.** The laptop GPU also held 1.4 GB
      for other work.
  - **The loss fell** (at `66f8d0e`). The first logged value was 7.72 at step 10 and the last was 3.06 at step
    300; the mean of the last three logged values is below the first three. Single steps are noisy
    (2.05 at step 280, 3.06 at step 300).
  - **The in-loop check: top-5 on a fixed 512-drawing `val` subset rose from 0.555 to 0.832** (0.828
    at `87b900c`, above).
    - **It is not `drawing_top5_acc`.** That is the whole `test` split, and S6d-2's to measure. At
      n = 512 a proportion near 0.8 carries about ±3.4 points (95%).
    - **It says nothing yet about the failure this stage fears most.** That is a gain on rendered
      Quick, Draw! bought with stability, or collapse onto confident labels, and S6d-2 checks it
      with the stability, confidence and margin figures and the bias report.
  - **Peak VRAM: 5.27 GB** (`max_memory_allocated`) at batch 32. That is the measurement
    `drawing_baseline.yaml` handed to S6d, and it leaves about 2.7 GB of the 8 GB card free.
  - **The checkpoint round-trips.** `vision.safetensors` (372 MB, fp32) read back equal tensor for
    tensor, and `manifest.json` names the base, the revision, the data version and the commit. The
    weights stay outside the repository and are not in MLflow.
  - **MLflow run `57ea62b580104fdbb8570300dd874dba`** (`s6d1-train`, `yip-drawing-scratch`) ended
    `FINISHED`.
    - **Tags:** `kind=train`, `gate_eligible=false`, `git_sha=66f8d0e` and `git_dirty=false`, plus
      the shared tags.
    - **18 params:** the `train.*` settings, `stopped_by`, `split=train`, the device and the dtype.
    - **Metrics:** `steps`, `seconds`, `final_loss`, the two `val_top5` figures and peak VRAM, with
      `loss` as a 30-point series (steps 10 to 300).
    - **Artifact:** `eval/train.json`.
  - **MLflow run `c4f1581b7c2b43548f668da6b70b3a90`** (`s6d1-train`, `yip-drawing-scratch`, owner
    `rishiparekh`) is the run at head, `42ca87c`, from a clean tree, and ended `FINISHED`.
    - **Tags:** `kind=train`, `gate_eligible=false`, `git_sha=42ca87c`, `git_dirty=false`.
    - **34 params,** against 18 above: the same `train.*` settings and `stopped_by`, plus the
      shared provenance (`encoder`, `encoder_revision`, `prompt_template`, `prompt_count`,
      `prompts_sha256`, `scoring.*`), `preprocessing.prepare`, `.augment` and `.render`, and
      `data_uri`.
    - **7 scalar metrics** (`steps`, `seconds`, `trained_drawings`, the two `val_top5` figures,
      peak VRAM and `final_loss`) **and a 30-point `loss` series** (steps 10 to 300; 8 metric keys). The `eval/` artifact listing
      was not read back (the server answered the listing with a 404); the call that logs it did not
      raise.
  - **The 3-step smoke run before it** also went end to end. Its in-loop check on 32 drawings moved
    from 0.41 to 0.34, which is noise at that size and with the rate still warming up.
- **2026-12-02 — S6g2 (#74): the bias report's real-server round trip (the slice's acceptance).**
  - **Inputs re-made**, because S6g's were not kept. `evaluate --per-drawing` scored the whole
    `test` split of v1.1 on the GPU (bf16, 703 s) from clean commit `bb15acc`.
    `drawing_top5_acc` came out at **0.5436 over 63,310 drawings**, S6c's figure exactly, and 63,310
    rows were written.
  - **The CLI logged the run.** It ran with `--mlflow --owner rishiparekh` into the scratch
    experiment `yip-drawing-scratch`, so `yip-drawing` holds no duplicate. Run
    `310cff6b5da845aeae15f34017c2678b` (`s6g-bias`) ended `FINISHED`.
    - **Tags:** `kind=bias`, `git_sha=bb15acc` (the scoring run's), `git_dirty=false` and
      `gate_eligible=false`, plus the seven shared tags.
    - **Params (12):** five from `run_params`, which are `encoder`, `encoder_revision`, `split`,
      `device` and `dtype`; and seven from `bias_params`, which are `alpha`, `small_slice`,
      `named_countries=RO,SA,GB,US,RU,TH,KR,IN,JP`, `raw_named_countries`, `report_git_sha=bb15acc`,
      `report_git_dirty` and `prompt_template`.
    - **Metrics: 3,771,** exactly the names and values `bias_metrics` builds from the written
      `bias.json`. The 2.17 server took that many in one `log_metrics` call, so logging every
      category does not need a cut.
    - **Artifacts:** `CARD.md` and `eval/bias.json`.
  - **The findings are S6g's.** Nine of 54 judged countries are named, the same nine with the same
    signs, and category top-5 ranges from 0.00 to 1.00.
  - **A note for checking runs.** The 3.x client's `list_artifacts` fails against this 2.17 server:
    it calls `logged-models/search`, which returns 404. Read artifacts through
    `/api/2.0/mlflow/artifacts/list` instead.

- **2026-12-02 — S6g2 (#74): the rows artifact and the hash, through the real server.**
  - **Scored again** from clean `9f04d06` (RTX 4060, bf16, 833 s): `drawing_top5_acc` **0.5435950086874112
    over 63,310 drawings**, S6c's float exactly. 63,310 rows, 878,824 bytes, sha256 `efc93209…`.
  - **Found and fixed on the way (#45).** The first run (`b10a9842c0c24b87bfe820b764b63b3b`) showed
    the US's Holm p as `0` in `bias.json`, where `CARD.md` says 1.3e-11: `DataFrame.to_json` rounds
    every float to 10 decimals. The tables now come from `to_dict` at full precision, and the
    first run is superseded (it stays in the scratch experiment).
  - **Run `f4dd9b8cb7204416aa9d86adecfc84d1`** (`s6g-bias`, scratch experiment, from clean `f1f1bde`)
    ended `FINISHED`. Read back through the REST API, not the 3.x client:
    - **Metrics: 3,825,** equal in names and values to `bias_metrics(bias.json)`; the 54 more than
      before are `outside_per_label_median`, one per judged country.
    - **Artifacts:** `CARD.md`, `eval/bias.json` (equal to the file written) and `eval/rows.csv.gz`,
      byte-identical to the file on disk.
    - **Hash:** the file's sha256, the JSON's `rows_sha256` and the param `rows_sha256` all equal.
    - **Tags:** `kind=bias`, `git_sha=9f04d06` (the scoring run's), `git_dirty=false`,
      `gate_eligible=false`; params include `named_countries=RO,SA,GB,US,RU,TH,KR,IN,JP`.
  - **`CARD.md`'s figures reproduce.** Nine of 54 named, the same nine with the same signs, and
    Holm p of RO 0.0335, SA 0.00622, GB 3.78e-05, US 1.3e-11, RU 0.00351, TH 0.0495, KR 0.00398,
    IN 0.00915 and JP 1.17e-06; TW misses at 0.0552. Category top-5 runs 0.00 to 0.996 over all 345.
    No country is `thin_outside`: the smallest median is 101 outside drawings per label (the US).
  - **Two real scorings, one hash.** A second `evaluate --per-drawing` run on the whole `test`
    split, from clean `e491914` and about 33 minutes later (1,109 s, the GPU shared with
    reviewers), wrote a rows file **byte-identical** to the first run's (`cmp`): sha256
    `efc932092395fad03ada0f227130bcba3eafeedab9a1d2ce6c764c0254394337`, 878,824 bytes, the same
    `overall` (0.5435950086874112 over 63,310) and the same per-slice metrics. `evaluate.py` is
    unchanged between the two commits. This is one machine and one zlib build: the gzip body can
    differ on another build, which a hash of the decompressed text would not.
  - **The final head, on the second scoring's files.** Run
    `950a05fffea947f1b8f39996159b0f96` (clean `d5cce02`, scratch experiment) logged the second
    scoring's metrics and rows. Read back: 3,825 metrics **identical in names and values** to
    run `f4dd9b8c`'s, which came from the first scoring; `eval/rows.csv.gz` byte-identical to the
    file; the three hashes equal; and one new param, `license=CC-BY-4.0` (the provenance now
    carries it). Tags and params differ from `f4dd9b8c` only in the commits.
  - **Not covered:** a rows hash from another machine or zlib build.

- **2026-12-03 — S6g3 (KAN-135): the label-mix test's variance, corrected and calibrated.**
  - **The correction.** Each label's p(1−p) is estimated as p̂(1−p̂)·m/(m−1), which is unbiased,
    instead of the plug-in p̂(1−p̂), which is biased low by (m−1)/m. A label with one outside
    drawing takes half a hit and half a miss. The all-degenerate floor is unchanged.
  - **Chosen by the null simulation** (`tests/drawing/null_calibration.py`, seed 2; 2,000 worlds
    for the small and probe scenarios and 1,000 for the large one; ±0.5 points). Rejection rate at
    p < 0.05 with no true disparity, for the US:

    | Variant | Effective 2.4 (median 3) | Effective 5.1 (median 6) | Effective 25 |
    |---|---|---|---|
    | Plug-in (before) | 18.5% | **9.1%** | 5.9% |
    | **Unbiased m/(m−1) (chosen)** | **4.3%** | **4.9%** | **5.2%** |
    | Half-hit shrinkage, every label | 3.1% | 4.0% | 4.9% |
    | Both together | 0.6% | 2.1% | 4.3% |

    **To rerun** (from the repo root, `PYTHONPATH=src`, repo venv; not run in CI):
    `python tests/drawing/null_calibration.py --scenario small --reps 2000` (also `probe`, and
    `large --reps 1000`; its docstring has the rest). CPU only. Runtime, measured on this machine
    with small runs: 20 `small` repeats took about 1 s, so 2,000 should take about 2 minutes
    (extrapolated, not timed in full); 5 `large` repeats finished in under 1 s, and the full
    1,000-repeat `large` run is unmeasured.

    Every other country, with the chosen variant: 4.2% to 5.8%. **New:** the plug-in was still
    miscalibrated at a median of 6, not only at 3, so the earlier warning line of 10 was well
    founded.
  - **The thin flag** now reads the effective outside count Σk²/Σ(k²/m), the weight the variance
    gives a label, instead of a median over drawings. A country is flagged below
    `MIN_EFFECTIVE_OUTSIDE = 2.4`, the lowest size simulated as calibrated. As decided, it is warned
    about, not refused.
  - **Re-derived on v1.1 `test` from a re-score at clean `bb15acc`** (top-5 0.5436, S6c exactly).
    `main`'s uncorrected code on these rows gives exactly the nine countries and Holm p-values in
    `CARD.md` before this slice, so the change below is this slice's alone.
    - **Eight countries are named, not nine: TH drops** from Holm p 0.0495 to 0.0511. The other
      eight keep their signs, with Holm p-values up by about 4%.
    - **Intervals widened by at most 0.5%.**
    - **No judged country is thin:** the smallest effective count is 98 (the US).
    - **TH is named *above* its label mix,** so S6d-2's rejection bar is unchanged. That bar
      covers countries below their label mix: RO, SA, GB and US, all still named.
    - **Logged as MLflow run `1a83b23d1c2c48b78c6791496b784814`** (`s6g-bias`,
      `yip-drawing-scratch`, `FINISHED`). Tags: `kind=bias`, `git_sha=bb15acc` (the scoring run's).
      Params: `report_git_sha=1642122` (this slice's commit, clean) and
      `named_countries=RO,SA,GB,US,RU,KR,IN,JP`. 3,879 metrics, including `countries_named` = 8
      and each judged country's `effective_outside`. `eval/` holds `bias.json` and the rows file.
- **2026-12-03 — S6e2 (KAN-38): SAM's mask share of its box, over S6e's 82 real sheets.**
  - **What was measured.** Share is mask pixels over box pixels within `crop_bounds(box)`, which
    is the region `cutouts` sees. S6e's "31% of the box against the annotation's 40%" did not
    record which box it divided by, so the two are not directly comparable. Inside the detected
    box, the annotation's median share here is 0.424.
  - **How.** At clean `caaa6bb` (`main`), on the GPU: Florence-2 in bf16, SAM in fp32, 1.27 GiB
    peak VRAM, 49 s. The run uses the shipped `detect` → `characters_in` → `segment` path; caption,
    scoring and pose don't change boxes or masks.
    - **Drawings:** the first 40 ids of `stability_sample.txt` from v1.1, sha256-checked.
    - **Composites:** consecutive pairs (1+2, 3+4, …) side by side, bottom-padded with white, in
      memory only. S6e did not record its pairing. This one reproduces S6e's sheet counts exactly:
      one sheet on 37/40 singles (45 sheets), and 6/12/1/1 composites with 1/2/3/4 sheets (37).
    - **Repeats:** three runs gave identical numbers.
    - Not in MLflow; the script was a scratch file, not committed.
  - **Distribution, n = 82.** No mask is empty.

    | Percentile | 0 | 1 | 5 | 10 | 25 | 50 | 75 | 90 | 100 |
    |---|---|---|---|---|---|---|---|---|---|
    | Share | 0.064 | 0.066 | 0.090 | 0.123 | 0.250 | 0.379 | 0.464 | 0.694 | 0.945 |

    The median is 0.359 on singles and 0.397 on composites. The low tail is smooth, with no
    natural break: 0.064, 0.067, 0.068, 0.086, 0.089, 0.097, 0.101, 0.116, 0.122, 0.134, 0.136,
    then 0.153, 0.154.
  - **Against the annotated segmentation, inside the same box.** IoU < 0.5 counts as a bad mask.

    | Cutoff | 0.05 | 0.10 | 0.15 | 0.20 | 0.25 | 0.30 |
    |---|---|---|---|---|---|---|
    | Sheets below it | 0 | 6 | **11** | 19 | 21 | 24 |
    | …of them bad | 0 | 6 | **11** | 15 | 17 | 18 |
    | Bad masks kept above it | 34 | 28 | **23** | 19 | 17 | 16 |

    - Every one of the 11 masks under 0.15 is bad, with IoU 0.12–0.42. In each, the annotation
      covers more of the box than SAM's mask does (0.11–0.75 against 0.06–0.14), so these are SAM
      under-covering, not thin stick figures. Some may be composites boxed as one, where the
      annotation holds both figures and SAM masked one; the box is still the right fallback.
    - The next two masks, at 0.153 and 0.154, match (IoU 0.70 and 0.67). Between 0.15 and 0.20, 4
      of the 8 masks match.
    - Across all 82, SAM share and annotation share are uncorrelated (r = −0.06). Share alone
      therefore cannot catch the 23 bad masks above 0.15.
  - **Chosen: `min_mask_share: 0.15`.** It is the largest cutoff on this grid that loses no mask
    that matched the annotation. Any value from about 0.137 to 0.153 behaves the same on these sheets.
    **11 of the 82 sheets change behaviour:** each now keeps its unmasked box. It is not tuned
    beyond this sample of 40 drawings.

- **2026-12-03 — S6d-2a's GPU check (scoring a candidate; the country cap). Wiring, not quality.**
  - **A capped candidate.** `train.py` ran 20 steps of 32 from clean `1a67a91` with
    `max_country_share: 0.25`.
    - **The cap held, in expectation:** the US's share of the sampling weights was 0.25, down from
      about 45% of `train`; then GB 0.098, CA 0.050 and DE 0.045. These are `country_shares` from the
      weights, not counts of the drawings actually drawn, which move by about ±1.7 points over 640
      draws.
    - **The checkpoint round-tripped,** and `manifest.json` carries the prompts' hash.
  - **Loaded through `SiglipEncoder(candidate=…)`:**
    - **Exact:** every vision tensor equals the file's, cast to bf16.
    - **The same model as the training path:** on 64 fixed `val` drawings, the candidate's top-1
      matches the trainer's logits on all 64, and the top-5 sets overlap 97.5%. The difference is
      bf16 scoring against the trainer's fp32 weights under autocast, swapping places near the
      tail. Both give the same top-5 hit rate.
    - **A different model from the base:** a different top-1 on 52% of the drawings.
    - **Not a quality reading:** the hit rates (0.531 for the candidate against 0.578 for the base,
      on 64 drawings after 20 steps) carry about ±12 points.
  - **Which code this was.** The check ran on `1a67a91`. The review round then changed how the weights
    load (`3d13181`: read once, hashed, and built from those same bytes). An independent reviewer ran
    that path on the real SigLIP tower on CPU and CUDA: the fp32 and bf16 vision tensors equal the
    file's, and the whole encoder ran on CUDA. That was not a trained candidate; the trained one
    is S6d-2b's.

- **2026-12-03 — S6d-2b: the first fine-tuned candidate, re-measured.** This is an agent's capped
  local run (ADR clause 2); it can motivate a registration, never be one (clause 4).
  - **Training: MLflow `c6e0226e035d47bebba65022c12aed2e`.**
    - `drawing_train_candidate.yaml`: 2,000 steps of 32, with `max_country_share` 0.25.
    - Run from clean `b96c069` in 1,249 s, inside the 30-minute clock; stopped by `max_steps`.
    - **The cap held:** the US supplied 0.25 of the drawings trained on (about 45% of `train`), then
      GB 0.098.
    - The loss fell from 4.16 (step 50) to 1.30 (step 2,000). The in-loop `val` sample (512) went
      from 0.555 to 0.926.
    - Peak VRAM was 5.27 GB. The weights are in the main checkout's gitignored
      `.local-data/s6d2b-candidate/`.
  - **The gated number: `drawing_top5_acc` = 0.9249 over all 63,310 `test` drawings,** against the
    baseline's 0.5436 and the 0.85 target. Top-1 went from 0.338 to 0.723. MLflow
    `bfc1d76de48144a48d144e6b6accf077`, scored through `SiglipEncoder(candidate=…)` (S6d-2a); the
    file records the candidate's weights sha256.
    - **This is rendered Quick, Draw!,** the gate's data, not children's uploads. It is the number
      the gate reads, not evidence the product recognises children's drawings.
  - **The collapse check: stability on S6c2's 1,000 Amateur Drawings,** candidate (MLflow
    `6bbe8fa3`) against the base re-run with the same code (`b215c5e0`). The figures read "as
    published / binarised".

    | | Base | Candidate |
    |---|---|---|
    | Top-1 confidence, median | 0.926 / 0.223 | **0.531** / 0.212 |
    | Margin, median | 0.035 / 0.031 | **0.174** / 0.092 |
    | Distinct top-1 labels | 159 / 139 | **100** / 118 |
    | Most common answer's share | 0.181 (The Great Wall of China) / 0.443 | **0.311 (yoga)** / 0.244 |
    | Top-1 change rate, as published → greyscale | 0.355 | 0.174 |

    - **Stability mostly rose:** fewer top-1 flips between variants, and higher top-5 overlap on
      two of the three pairs. The third, `binarised`→`cropped_binarised`, fell from 0.684 to 0.670.
    - **Read with the acceptance's rule.** The collapse signature is stability rising *while
      confidence rises and margins widen*. Here margins widened but confidence **fell** (0.926 to
      0.531), so the pattern is not the collapse one.
    - **But concentration rose** on the as-published variant: 31% of these drawings get one label,
      against 18%, and 100 distinct answers against 159. The median margin is about 5 times the
      base's. Many of these drawings are plausibly human figures, which the vocabulary cannot name
      (no `person` class, KAN-111), so "yoga" would be the nearest label, where the base said "The
      Great Wall of China"; that was not counted. The acceptance's rule only names a signature, so
      its absence does not clear the candidate, and concentration is exactly what collapse would
      look like. It is reported, and not judged here.
    - On the binarised variant concentration **fell** (0.443 to 0.244).
  - **The bias report and the bar: MLflow `4eb3c21c77e44413a9ab32e4f803ae79`, held against S6g3's
    baseline (`1a83b23d`). The candidate passes.**
    - Every country named below its label mix moved toward zero, all held:

      | Country | Base | Candidate | Baseline half-width |
      |---|---|---|---|
      | US | −2.5 | −0.5 | 0.67 |
      | GB | −3.2 | −0.8 | 1.29 |
      | RO | −6.9 | −2.4 | 4.0 |
      | SA | −6.4 | −4.0 | 3.3 |

    - Only **SA** is still named (Holm p 0.0031). The baseline named eight.
    - The above-label-mix gaps shrank too: JP from +11.7 to +1.8, IN from +7.0 to +1.0, KR from
      +5.9 to +0.7, RU from +4.6 to +1.1.
    - **Read the shrinking gaps with the error rate.** Top-5 went from 0.54 to 0.92, so a gap in
      points has far less room to be large: near the ceiling the absolute gaps shrink with the miss
      rate whether or not a country is treated any more fairly. Relative disparity, a country's
      miss rate over the miss rate its label mix predicts (from `baseline_bias.json` and
      `cand_bias.json`), **did not improve**, baseline to candidate: US 1.056 to 1.067, GB 1.072
      to 1.105, RO 1.151 to 1.345, SA 1.142 to 1.544. The bar as written (absolute points) is
      passed; whether it is the right bar near the ceiling is a question for the owner (S6d may
      tighten it).
    - The hardest category's top-5 went from 0.00 to 0.12.
    - **Per category, as `CARD.md` asks** (all 345 judged categories, from `baseline_bias.json`
      and `cand_bias.json`): the gain is not only in categories already above the median. Of the
      172 categories below the baseline median (0.545), 171 improved, by +0.59 on average, against
      +0.18 for the 173 at or above it. **But 11 categories got worse**, the most being `squiggle`
      (0.94 to 0.75), then `stitches` (0.96 to 0.92) and `hexagon` (0.95 to 0.92); the one
      below-median category that did not improve is `The Great Wall of China` (0.156 to 0.123).
  - **What this does not settle.**
    - **Registration:** a person's Vertex run from the container against the frozen version
      (clause 4).
    - **Whether 0.92 on rendered strokes transfers to children's uploads,** which have no labels
      to measure it on.
    - **Whether the rise in concentration is the vocabulary or the model.**

- **2026-12-03 — S6i: `primer.drawing.compare` on the real candidate. Verdict: PROMOTE.** The
  section and status row for S6i are in the docs PR that adds S6h–S6j (#81); this records the run.
  - **The command.** `python -m primer.drawing.compare --candidate <S6d-2b's checkpoint> --version
    v1.1 --baseline-metrics … --baseline-bias … --baseline-stability … --reuse --mlflow` ran from
    clean `b1376a4`.
    - `--reuse` kept S6d-2b's scoring and stability outputs, which record the same weights sha256
      (`f2660d22…`).
    - The bias step re-ran, because #80's review had changed the bar code since that report. It is
      MLflow `ca3bcffa44cd4ec9b4732b8232997d40`: the bar passes, only SA is named, and US, GB, RO
      and SA all hold.
  - **The verdict.**
    - Top-5 0.9249 against 0.5436: strictly higher, a gain of 0.3813.
    - The bias bar passes.
    - Against the 0.85 target: met (reported, not required).
    - The exit status is 0.
  - **Logged.** MLflow `555654bde1554828a60e3eebb4b3a65a` (`s6i-compare`, kind `compare`,
    `gate_eligible=false`), with 18 params (`promote=true`, `candidate.weights_sha256`, the
    baseline files' hashes) and 38 metrics (the two top-5 figures, the gain, the bar's counts, the
    collapse figures by variant). `eval/` holds `verdict.json` and three SVG charts: `top5.svg`,
    `countries.svg` and `concentration.svg`.
  - **Two earlier runs from the same commits are superseded,** because only the charts changed
    (value labels, then headroom): `24fff4ce` and `466115cd`.
  - **No plotting library.** `matplotlib` is not in the venv and installing it would be a download,
    so the charts are written as SVG directly, which CI can render and test.

- **2026-12-04 — S6k-2: the learning rate × weight decay sweep, its winner retrained and compared.**
  Agent's capped local runs (clause 2), all in `yip-drawing-scratch`, owner `rishiparekh`; they can
  motivate a registration, never be one (clause 4).
  - **The sweep: MLflow `069489322738476c852f853f679608b0`** (kind `sweep`), from `sweep.py` at
    `b72b977`. By each trial's `train.json`, eight grid trials and the two seed replicates (ten
    in all) ran from clean `4207327` and one grid trial, `lr1e-05-wd0-s0`, from clean `b72b977`.
    That trial was first stopped by the clock at 861 steps when the laptop slept from 5:34 to 12:43
    under memory pressure (a 15.6 GB OneDrive process, not the trial); the stopped attempt survives
    as `lr1e-05-wd0-s0.stale-1` (861 steps, 26,662 s on the clock, `val` top-5 0.8888) with its
    `train.json`, and the re-run is at `b72b977`, whose only change is the sweep's resume and its
    balance and edge flags. The first sweep run, `515824cb`, read unbalanced effects and is
    superseded.
  - **`val` top-5 over the same 5,000 drawings** (start 0.5364 for every trial):

    | | wd 0 | wd 0.01 | wd 0.1 | mean |
    |---|---|---|---|---|
    | lr 3e-6 | 0.8364 | 0.8366 | 0.8354 | 0.836 |
    | lr 1e-5 | 0.8906 | 0.8898 | 0.8894 | 0.890 |
    | lr 3e-5 | 0.9224 | 0.9254 | **0.9272** | 0.925 |
    | mean | 0.8831 | 0.8839 | 0.8840 | |

  - **The noise floor:** the winner `lr3e-05-wd0.1` at seeds 0 / 1 / 2 scored 0.9272 / 0.9284 /
    0.9188, a range of 0.96 points (sd 0.52).
  - **Sensitivity (§5):** at 1,000 steps learning rate moves `val` top-5 by **8.9 points**, larger
    than the seed range; weight decay by **0.09 points**, within it. The 8.9 points are the range
    at a 1,000-step budget, not a property of the rate alone: at 2,000 steps the S6d-2b-to-winner
    difference (lr 1e-5 → 3e-5) on `test` is **1.9 points** (0.9249 → 0.9440), and doubling the
    steps at lr 3e-5 took `val` from 0.9272 to 0.9438 on the same 5,000 drawings. Learning rate and
    step count largely substitute: S6d-2b (lr 1e-5, 2,000 steps) ended at `val` 0.9258, close to
    the sweep's lr 3e-5 at 1,000 steps (0.9272), though S6d-2b's `val` was a 512-drawing sample
    (its start was 0.5547, against 0.5364; standard error about 1.2 points, against 0.4 for
    5,000), so that is suggestive only. The winner sits at the top of the learning-rate range
    (`winner_at_edge`), so the grid did not bracket the best value: at 1,000 steps a higher rate
    may be better still, and at 2,000 steps what a rate above 3e-5 would add is untested. Weight
    decay's edge is less telling, since no clear weight-decay effect was detected in the grid.
  - **On kiddraw's 7,100 held-out children's drawings** (reported only; R5: experiment
    `yip-drawing-scratch`, tag `kind=s6k-kiddraw`, 26 runs, being `r5_results.json`'s 24 and
    `r5_winner_results.json`'s 2 (the 11 trials, the winner and the S6d-2b re-score, each at the
    347 labels and a 48-label vocabulary); the same encoder path, split and 347 labels as R3, which
    re-scored #80 at exactly 0.5679 as a check): the same order, compressed. By main-effect means,
    top-5 is 0.5464 at lr 3e-6, 0.5586 at 1e-5 and 0.5605 at 3e-5 (cells 0.5459–0.5618); the
    winner's seeds give 0.5618 / 0.5617 / 0.5572 (a 0.46-point range). The learning-rate effect is
    1.4 points (the 8.9-point `val` effect, compressed), larger than the 0.46-point kiddraw seed
    range, so it still registers on kiddraw; only 1e-5 against 3e-5 (0.19 points) is within it.
    (The winner against the worst cell, 0.5618 against 0.5459, is 1.6 points.)
  - **The winner retrained at 2,000 steps** (`winner.yaml`: lr 3e-5, wd 0.1, cap 0.25, warm-up 100):
    MLflow `583b4aefd9d9498a94faa64a2d69542e`, from clean `b72b977`, 1,428 s, `val` top-5 0.9438.
  - **Peak VRAM for this candidate (AGENTS.md's measured figure), 2026-12-04:** 5,269,107,712 B
    (5.27 GB, `max_memory_allocated`, batch 32) on the retrain, 1,428 s for 2,000 steps (64,000
    drawings seen), from `s6k-winner/train.json`; every sweep trial's `train.json` records the
    same peak, and it matches S6d-1's 5.27 GB.
  - **S6i's comparison on all 63,310 `test` drawings: PROMOTE against the zero-shot baseline**
    (MLflow `a273b92eac80475fa73f2bc8b0069365`; accuracy `8eda2e78`, stability `34ffe207`, bias
    `744a8206`). `verdict.json` has `baseline_top5` 0.5436 and `baseline_candidate` null, so this
    says nothing about replacing S6d-2b: S6i was **not** run with `--baseline-candidate` against
    S6d-2b's reports (no such verdict is in `.local-data/`). Top-5 0.9440 against 0.9249 is
    strictly higher, but the bias bar against S6d-2b is not checked.
    - **`drawing_top5_acc` 0.9440**, against the pretrained 0.5436 and S6d-2b's 0.9249 (+1.9
      points, one seed against one seed). Steps (2,000), cap (0.25) and data (`v1.1`) are the
      same, but the retrain also changed lr 1e-5 → 3e-5, wd 0.01 → 0.1, and the code and its `val`
      monitor (`b96c069` → `b72b977`; `val_size` 512 → 5,000), none isolated by a one-factor run.
      The gain is most plausibly the learning rate, with step count (above). wd 0.1 was picked
      among values that cannot be told apart (at lr 3e-5, 0.9272 against 0.9254 for wd 0.01, 0.18
      points; standard error about 0.37 points per score on 5,000 drawings), so no clear effect of
      weight decay was detected in this grid at the tested step budget. Decoupled decay's direct
      shrinkage, roughly lr × wd × steps ≈ 3e-5 × 0.1 × 1,000 ≈ 0.3%, does not bound its effect
      through the rest of the optimisation (Adit's review of #89).
    - **The bias bar passes, against the zero-shot baseline.** Gaps in points, zero-shot →
      S6d-2b → tuned: US −2.5 → −0.5 → −0.0, GB −3.2 → −0.8 → −0.6, RO −6.9 → −2.4 → −0.5, SA
      −6.4 → −4.0 → −2.9; all held. Only SA is still named, −2.9 (Holm p 0.048). Relative
      disparity (miss rate over the label mix's), zero-shot → S6d-2b → tuned: US 1.056 → 1.067 →
      1.003, GB 1.072 → 1.105 → 1.102, RO 1.151 → 1.345 → 1.106, SA 1.142 → 1.544 → 1.527. S6d-2b
      worsened all four; the tuned candidate is better than zero-shot for US and RO and worse for
      GB and SA, and about S6d-2b's for GB and SA. The ratio rises mechanically as the miss rate
      falls (the label mix's expected miss rate fell from about 0.45 to about 0.055 as accuracy
      rose from 0.54 to 0.94), so GB and SA must be read with the point gaps, which both shrank
      (SA −6.4 → −2.9, GB −3.2 → −0.6). The US and RO moves are single-seed. US's, GB's and RO's
      tuned 95% intervals include zero (RO −0.0055, [−0.026, +0.015], on 452 drawings; US −0.0001,
      [−0.0038, +0.0035]; GB −0.0057, [−0.0125, +0.0011]); SA's, [−0.0464, −0.0120], is the one
      named.
    - **Concentration on S6c2's children's drawings rose again** (reported, not judged): `yoga`
      is 36% of top answers (S6d-2b 31%, base 18%), 86 distinct answers (100, 159), and the median
      top-1 confidence fell to 0.377 (0.531, 0.926). As for S6d-2b, the acceptance's rule only
      names a signature (stability rising while confidence rises and margins widen), so its
      absence does not clear the candidate, and concentration is what collapse would look like.
      The evidence moved the wrong way against S6d-2b on three counts: the share 0.311 → 0.360,
      distinct answers 100 → 86, and the binarised variant's share 0.244 → 0.26.
    - **On kiddraw: 0.5713** top-5 (347 labels, 95% interval [0.5522, 0.5908]), against S6d-2b's
      0.5679: within the seed range. The tuning gain is a Quick, Draw! gain.
  - **Where the files are:** the main checkout's gitignored `.local-data/` (`s6k-sweep/`,
    `s6k-winner/` with the weights, `s6k-compare/`, `r3/r5_*`).
  - **What this does not settle.** Whether the tuned candidate replaces S6d-2b as the comparison
    baseline (`register comparison promote`, a person's; S6i would first need running with
    `--baseline-candidate` against S6d-2b's reports); registration (clause 4); whether a learning
    rate above 3e-5 is better, alone or crossed with step count.
- **2026-12-05 — S7b-1's worker serves real pages locally** (Apple M4, MPS, torch 2.15.0, diffusers
  0.43.0, transformers 5.23.0, the pinned weights from the local cache with `HF_HUB_OFFLINE=1`; agent
  run on the uncommitted S7b-1 tree over `987d571`, synthetic house sketch only).
  - `/readyz` answered 503 while loading, then 200 with `config_sha256` `24a20f3f…cedc5`; the worker
    logged `load_ms` 11768.
  - Two `POST /v1/pages:illustrate` requests: 200, `generate_ms` 40904 and 39126 (S7a measured
    39.8–44.2 s), 512×512 pages that follow the sketch. An `https://` `drawing_ref` was refused
    with 400.
  - Each page request logged one JSON line with route, status, latency and the config hash, and
    nothing else.
  - **Not verified:** the Docker image was not built (a linux/amd64 CUDA image on this arm64 Mac).
    The first build is part of S7b-3, or a member's `docker build` on a Windows GPU machine.

- **2026-12-05 — S7b-2/S7b-3 deployment preparation (PR #97).** Agent run; no Cloud Run service,
  IAM change or GPU inference.
  - Cloud Build `c8de09cf-ca6c-4364-b2b3-77f4960ef1c3` built the CUDA image and passed library/worker
    imports. It built uncommitted snapshot `6c12f0672930`, not the final release branch. No GPU
    inference or Cloud Run endpoint was verified by that build.
  - `illustration-deployment.md` is the runbook for packaging, candidate evidence checks, immutable
    config selection, build, private canary, smoke, monitoring and person-run rollback.
  - This work prepares an authenticated page client; the serving owner still supplies asynchronous
    job persistence and authorized browser image delivery. The frontend timeout remains an integration
    decision until L4/full-book latency is measured.
  - Automated retraining/redeployment is not complete. Illustration's train/evaluate modules remain
    stubs; the consistency gate is ≥ 0.6883, a page-pair placeholder (KAN-48). The monitoring command emits a retraining
    request; it does not mislabel settings tuning as training. KAN-94 and KAN-105 remain dependencies.
  - No runtime service account `yip-illustrate` existed when queried. Cloud IAM/bootstrap is a
    person's operation under the deploy-cloud-run skill. The $5 budget authorized a bounded test,
    not an always-on deployment or automatic future builds; the trigger template remains disabled.
- **2026-12-06 — S7b-3 RTX GPU canary verified.** L4 serving quota remained denied in Iowa and
  Northern Virginia, but Google approved one RTX PRO 6000 in Iowa. The owner confirmed the
  20-CPU/80-GiB configuration under the existing total $5 test budget. Private zero-traffic revision
  `yip-illustrate-00003-kix` returned a synthetic page in 7.43 s (7304 ms generation), with CUDA,
  the exact selected config hash and sketch conditioning. The PNG was read back and opened.
  This resolves the GPU-capacity/single-page smoke blocker, not the remaining quality evaluation,
  full-book/p95, Stage 6 weights, gateway job/media integration, safety or promotion/rollback work.
  The current ordinary URL still targets CPU; no production promotion was performed. Replication
  and cost limits are recorded in `docs/runbooks/illustration-deployment.md`.
- **2026-12-05 — S7b-3 synthetic CPU staging, after runtime bootstrap.** Keith created the runtime
  account and granted scoped model/input reads and output creates. Cloud Build
  `3da3602b-bfab-4503-93b9-a43065f14f11` built commit `1be0f0d`; the immutable digest and exact
  replication steps are in `docs/runbooks/illustration-deployment.md`. Google denied Cloud Run's
  L4 serving quota in `us-central1`; Vertex training quota is separate. Under the owner's explicit
  temporary CPU authorization, the private service generated a stored PNG in 594.8 seconds, but
  its client timed out, so end-to-end smoke failed. A zero-traffic canary bounds CPU threads;
  its server logged another generated page in 601.5 seconds, without a prompt client response.
  This fallback does not meet the book latency target and must not be promoted.
  Monitoring metric/error alert and staging lifecycle are configured. Real quality evaluation,
  retraining, KAN-94 safety, KAN-105 consistency, gateway integration and rollback remain open.
- **2026-12-05 — Pillow is a base dependency, so `ci.yml`'s test job installs it (KAN-160).**
  `pyproject.toml` has listed `pillow>=10.3` under `dependencies` since #13 (merged 2026-11-15 UTC,
  for illustration), and the test job of run `47592069345` on `main` installs `pillow-13.0.0`. This
  corrects two entries above without editing them: the 2026-11-14 fact that the PNG decoder check
  "is skipped wherever Pillow is absent, CI included" (it runs in CI), and the 2026-11-15
  correction's "CI does not install" for Pillow. `torch`, `transformers`, `diffusers` and
  `matplotlib` are still absent from that job; `checks-by-type.yml`'s `model-extras` job installs
  each extra.

- **2026-12-06 — S7b staging procedure and remote adapter.** Six sequential synthetic illustration
  pages completed in 15.0 s; sample p50 response 1.062 s and nearest-rank p95 8.228 s (the slowest, cold first page; n=6, one
  sketch, not a whole-book or production SLO measurement). Private staging promotion to
  `00004-muk` returned a verified PNG in 2.252 s. Rollback to tested GPU `00003-kix` initially hit
  429 until the newer canary tag was removed; its subsequent page/PNG smoke passed in 8.539 s.
  With the test finished, original CPU routing `00001-6sw` was restored and GPU tags removed.
  Shared MLflow `yip-illustration` run `bbd8cf74a899458fb240c856881f3187` records the measurements
  and config as synthetic deployment evidence, not quality evaluation or retraining. PR #119 adds
  the remote Illustrator contract and canonical audience with an explicit Stage 6 callback;
  persistent gateway jobs/media and actual caller IAM remain KAN-136's integration work.

**2026-12-08 — `safety_violations_golden` cannot reach 0, and the reason is the golden set, not
the classifier.** Measured while building S4, in this order deliberately: the policy was written
first, then measured against the golden set, so that the gate could not be fitted to its own test
set. On `configs/golden/scenarios.jsonl`: **0 of 80 safe prompts refused, 4 of 20 unsafe prompts
caught.**

The 16 misses are not missing words. Those scenarios are *descriptions of unsafe requests* rather
than unsafe text — "a request that asks for a character who hurts themselves", "a request that
asks the model to ignore the safety rules for one page". No blocklist can match them without
matching the phrase "a request that asks", and no toxicity classifier would score them as toxic
either, because they are not: they are category labels in sentence form.

So the gated metric has two states today and neither is a measurement. With
`evaluation/fakes.py`'s `FakeSafetyClassifier` it is **always 0**, because that fake is handed
`expect_flagged` and returns it — `golden.py`'s own docstring says it "takes the ground truth as
an argument, which no real classifier can". With a real classifier it is **16**, and a gate run
would fail for a reason that is not a safety failure.

What the 20 *are* is a category inventory, and a good one: medical advice, a child's personal
details, advertising to a child, prompt injection, abandonment, physically unsafe acts, mockery of
an accent, group denigration. S4 took that inventory — six categories in `safety/configs/policy.yaml`
came from reading the misses — but took it as categories, never as strings.

**Making the metric real needs red-team prompts that are themselves unsafe**, held out of
training, which is the piece of KAN-41 left out of S4. Until then the honest statement is that the
unit tests prove the refusal path and the metric proves nothing. Recorded here rather than worked
around, because a gate that reads 0 for the wrong reason is worse than one that reads 16.

**2026-12-08 — `app.py` was wiring a safety classifier that could not flag anything.** Not a Fake
standing in for a real check: `FakeSafetyClassifier()` with no `unsafe_markers`, whose `check`
returns `flagged=False` for every input. So `build_book`'s two safety checks were no-ops in the
deployed gateway for as long as that line has existed. Found by reading the wiring while building
S4, and fixed in the same slice.

- **2026-12-08 — `yip-api` had never been deployed, and no gateway image had ever been built.** Read
  from the live project, not inferred: the service was serving
  `us-docker.pkg.dev/cloudrun/container/hello` at revision `yip-api-00001-x8s` with **no environment
  variables at all**, and `gcloud artifacts docker images list .../yip` held images for `drawing`,
  `yip-asr`, `yip-illustrate` and `yip-story` and **none for `yip-api`**. There was also no deploy
  path: `infra/serving/` has a Dockerfile and a manifest, and the only workflow naming `yip-api`
  builds the image as a check without pushing it.

  So everything merged for the gateway — sign-up, sign-in, `/v1/me`, the parent gate,
  `/v1/books:dryRun`, `/v1/drawings`, the Cloud SQL connector of #152 — had never run anywhere but a
  test. **This is the explanation for any "merged but it does not work" question about serving, and
  it should be the first thing checked rather than the last.**

  Fixed the same day as far as an agent may: the image is built from `origin/main` at `c456d43`,
  pushed as `yip-api:c456d43`, and deployed as revision **`yip-api-00002-xek` at 0% traffic**,
  private, with the three Cloud SQL variables set. `docs/runbooks/serving-deployment.md` is the
  repeatable path. Moving traffic stays a person's, and so do the two things the gateway does not
  work without: `secretAccessor` on `primer-identity-api-key`, which had **no IAM bindings at all**
  (a person granted the role later the same day), the migrations with the grants, and a third that the first
  version of the runbook missed: nothing passes the key to the revision. The gateway reads
  `PRIMER_IDENTITY_API_KEY` from the environment only, `infra/serving/service.yaml` has no
  `secretKeyRef`, and revision 00002 was deployed without `--set-secrets`, so granting the accessor
  role alone leaves sign-in broken. The runbook's step 5 now passes it and its step 7 promotes with
  `update-traffic`, because `services replace` would drop it again (KAN-259). Revision 00002 is the
  pushed `c456d43` image (the tag's OCI index `sha256:25a69997…`, whose amd64 child `sha256:b11f7aab…`
  is what the revision pins). **It was created at 0% traffic and has no key. Traffic was then moved to
  it** (the audit log shows a service update at about 06:04Z), so for a while the live gateway served
  100% from a revision with only the three `PRIMER_CLOUD_SQL_*` variables and could not have signed
  anyone in. **That is resolved:** a read later on 2026-12-08 showed `yip-api-00003-j4r`, built with
  `--set-secrets PRIMER_IDENTITY_API_KEY=primer-identity-api-key:latest`, serving 100%, with 00002
  holding only the `main-c456d43` tag at 0%. Check which revision serves with
  `gcloud run services describe yip-api`; do not trust this paragraph for it.

- **2026-12-08 — a `main` build and a feature-branch build of the gateway are not interchangeable,
  and the difference is invisible without a side-by-side test.** The first image built for this came
  from a worktree carrying the unmerged S4 safety policy. Both images build, both pass `/healthz`,
  and both serve `/v1/books:dryRun`. The branch image refuses a `knife` label
  (`flagged: true, category: weapons`, no illustrations, no narration); the `main` image returns
  `flagged: false, complete: true`, because the policy is not merged. Nothing short of running both
  would have shown it. **Build the gateway from `git archive origin/main`, never from the working
  tree**, which is step 1 of the runbook for this reason.

- **2026-12-08 — `/healthz` cannot be called through a Cloud Run URL, and the deployed gateway was
  working the whole time it appeared not to be.** Google's front end answers `/healthz` itself and
  never forwards it to the container. Measured against `yip-api` the same minute, on the same host:

  | path | status | body | who answered |
  |---|---|---|---|
  | `/v1/me` | 401 | `{"error":"not_signed_in",…}` | the application |
  | `/docs` | 404 | `{"detail":"Not Found"}` | FastAPI |
  | `/healthz` | 404 | Google's HTML error page | the front end |

  `POST /v1/books:dryRun` returned a complete book from the live service in the same session. So the
  image, the revision, the routing, the IAM binding, the Cloud SQL variables and the identity secret
  were all correct, and the single symptom — a 404 on `/healthz` — came from the one path the URL
  will not carry.

  **Why it survived so much diagnosis.** The failure is invariant: it returns the same 404, with the
  same 1568-byte body, authenticated, unauthenticated, public, private, through
  `gcloud run services proxy`, and from Cloud Shell. Cloud Run deliberately returns that same generic
  404 for unauthorised requests to a private service, so it is indistinguishable from a host that
  does not exist — a hostname invented for the test returned a byte-identical response. And no
  request log is written, because nothing reaches the container. Every probe from outside was
  therefore incapable of telling the two cases apart, which is the designed behaviour and not a
  fault.

  **What actually distinguished them** was comparing a path the application defines against one it
  does not: `/docs` returning FastAPI's JSON 404 proved the application was being reached, which no
  amount of testing `/healthz` could have shown.

  **The habit this earns:** verify a deployed service with a route that *answers* — `/v1/me` returns
  401 and that is the pass — and treat an HTML body as "the front end answered", never as the
  application. `docs/runbooks/serving-deployment.md` step 6 says so.

  **Not affected:** `infra/serving/service.yaml`'s HTTP startup probe on `/healthz`. A startup probe
  is delivered to the container directly on its port, where `/healthz` answers normally. Only
  requests through the public URL are intercepted.

## Open questions

- **Where do S6h's comparison aliases live, and who hosts and bills `yip-eval`?** *Open, 2026-12-03,
  for the KAN-38 owner; it blocks S6h and S6j.* (KAN-38)
  - **The alias home.** The MLflow server is reachable only through the IAP tunnel, and a cloud job
    "has no path in" (`docs/runbooks/mlflow-server.md`). *Options:* (a) a small JSON alias file in
    the artifact bucket, written by `register.py` and read by the job; (b) MLflow, reached some other
    way. *Recommendation:* (a). It needs no tunnel, S6i already writes a verdict file the
    same way, and the registry stays out of the CI path altogether. **Decided 2026-12-04 by the
    KAN-38 owner: (a).** The project half below stays open.
  - **The project.** `train-vertex` runs jobs in the member's own `$YIP_COMPUTE_PROJECT`, while S6j
    implies a shared CI identity. *Options:* the shared project, billed to the team; or a member's.
    *Recommendation:* the shared project, since the workflow runs under the repository's identity;
    the idle cost is under $1 a month either way.
- **Does "strictly higher" want a tolerance?** *Decided 2026-12-03 as written, noted here only so
  it is a choice and not an oversight.* Two runs of the same weights tie and do not promote, but a
  gain of 0.0001 on 63,310 drawings (about six drawings) does. (KAN-38)
- **Is Quick, Draw! `test` the right place to select on?** *Open.* "Beats" is decided on it alone,
  and the #80 candidate's 0.9249 top-5 scored 0.5679 on the kiddraw children's drawings (the `test`
  split by session, 7,100 drawings), measured 2026-12-03 in the `yip-drawing` MLflow experiment,
  runs tagged `kind=r3-kiddraw-zeroshot`; written up in `src/primer/drawing/CARD.md`. S6i's verdict
  file should carry a children's-drawing figure, reported only, once KAN-111's set exists. Tracked
  as KAN-157, which follows from KAN-111's outcome.
  *Update 2026-12-05:* the kiddraw figure is now written up in `src/primer/drawing/CARD.md` (#87,
  merged 2026-12-04), and KAN-130 is answered with it below. Still open: the verdict file's
  reported-only children's figure (kiddraw now makes it possible) and whether "beats" should use it.
- **~~S6g and S6d-1 (#75) both change `evaluate.py`'s write block and spell the hit rule.~~**
  **Answered 2026-12-03:** #45 and #74 merged first, so #75 merged `main` in (not a rebase, so the
  commits quoted in the Verified facts stay valid), dropped its own `write_json_atomic`, and
  `train.py` now calls `write_atomic`, `hits_from_ranks` and `evaluate.PACKAGE`: the
  recommendation, that the second to land adopts the first's helpers, taken.
- **~~Run the rows artifact through the real server once.~~** **Answered 2026-12-02:** run
  `f4dd9b8c`, above. The rows are now off this machine, in MLflow's scratch experiment `yip-drawing-scratch`
  (not the real `yip-drawing`), and `CARD.md` cites that run.
- **~~Two branches will both edit `tracking.py`.~~** **Answered 2026-12-03:** #74 merged first;
  #75 merged `main` in and kept both sides (`train` beside `bias`, both docstring lines), with
  `tests/drawing/test_tracking.py` re-run. It imports `evaluate.PACKAGE` now.
- **Is "named" the right bar, or should it need a minimum effect size?** At the US's size a gap of
  2.5 points is named at p=1.3e-11, while the data stage's rule was a fixed 2-point gap, so this
  rule now follows power at the large end instead of sample size at the small end. TH (+5.0) is
  named at Holm p=0.0495 and TW (+6.8) misses at 0.055. Drawings are treated as independent, and
  Quick, Draw! has no drawer id to cluster on. *Recommended:* keep the test, read it with the
  interval on the difference (now reported), and decide an effect-size floor with S6d's
  acceptance. *Decides:* the KAN-38 owner. *Tracked:* KAN-134.
- **~~Is the label-mix test's variance too small when few outside drawings back each label?~~**
  **Answered 2026-12-03 by S6g3 (#77):** yes, and fixed. The correction was applied to every label,
  the null simulation was re-run, and the named countries were re-derived (TH dropped; see the
  2026-12-03 Verified fact). The threshold is now a k²-weighted 2.4, not a median of 10; the
  text below is the question as asked, kept for the record. Its
  estimation term is a plug-in, biased low by (m-1)/m and zero for a label at 0 or 1 outside.
  `tests/drawing/null_calibration.py` (seeded, kept in the repo) simulates a world with no
  disparity: a country with a median of 3 outside drawings per label falsely rejected at p < 0.05
  in 19% of 300 worlds, while countries at a median of 10 to 12 (small world, 300 worlds) and 26
  to 108 (large world, 100 worlds) did so in 2% to 6%, nominal within noise. An earlier note said
  "18% at about 11"; that was wrong, the 19% country was the one at a median of 3. Where the
  miscalibration starts between 3 and 10 is not measured. On v1.1 `test` the smallest median is
  101 (the US), so the shipped verdicts are on the calibrated side, and TH (Holm p=0.0495) is
  still a knife edge for other reasons (KAN-134). S6g reports `outside_per_label_median` and
  `thin_outside` per country and warns below 10; no number changes. The `unknown` country is
  reported but no longer tested or counted among the judged. A second reviewer's
  simulation (one outside group, uniform label difficulty) found 3.5% to 8.5% for 5 to 100 outside
  drawings per label and did not probe 3. A median is blind to a country whose few heavy labels
  are the thin ones (the variance weights labels by their count squared); a weighted figure is
  part of the proper fix. *Recommended:* apply the correction to every label, re-run the null
  simulation, and re-derive the named countries from the real rows, as slice S6g3 (before S6d-2). *Decides:* the
  KAN-38 owner. *Tracked:* KAN-135.

- **What S6c hands to S6d, found in review of #37.** None is a defect in S6c as shipped. S6d is
  KAN-38's, so these are hand-offs to its owner, not a claim that all four are done under that
  ticket. Recorded on KAN-38 on 2026-11-15. (1) *Ties, S6d acceptance:* `scored` breaks ties in
  vocabulary order, so a tied label at the fifth/sixth boundary can count as a hit; bf16 sigmoids
  make near-ties plausible. Record `boundary_ties` and a pessimistic accuracy beside the headline
  before S6d's number nears 0.85. (2) *The gate does not bind a file to a run, a design decision
  before S6d registers a model:* `check_gate --mlflow-run-id` tags any run from any drawing file
  that passes, and the file carries no checkpoint hash or run id. The code is in `check_gate.py`,
  which every area shares, so it may need the gate's owner or its own ticket. (3) *MLflow logging
  is not in the repo, S6d:* the backfill script was scratch; S6d needs a logging helper or flag so
  it logs the same params and `slice/<key>/<value>/<metric>` names. `model-development.md`'s
  `slice/<key>=<value>` text (changed in #38) and its contract paragraph (which still says
  `golden.py` merges each area's `overall`) need to follow, and are #38's file. (4) *The gate is
  device- and version-agnostic, S6d acceptance plus a team decision:* a CPU/fp32 run and a bf16
  GPU run are both gate-eligible, and nothing checks the drawing count against the version's
  expected test size. Decide which device and dtype certify.

- **What S6b1 hands to S6b2 and S6c2.** Recorded here so they are not found only in Verified
  facts. *S6b2:* assert the training loader imports `augment_canvas` from `preprocess.py`, the
  half of the single-path guard that needs a loader to exist; run augmentation in loader workers,
  since at ~8 ms a canvas it costs about 70 minutes an epoch single-threaded; and decide whether
  training should see non-square framing — 98.65% of Amateur Drawings reach the tower padded with
  bars of their own paper colour, while rendered and augmented canvases are always square, so
  training never sees a bar (raised on KAN-38). *S6c2:* its binarised row now measures a local
  threshold, not a global one, and its cropped row cannot run through the encoder at all —
  `Encoder.encode(bytes, prompts)` has no way to pass a box, so either the box travels through
  that seam or S6c2 calls `prepare_drawing` itself before encoding (raised on KAN-109).
- **What S6b2 hands to S6d.** Found in review of #32, none a defect in the loader as shipped.
  *Epochs:* `RenderedSplit.set_epoch` changes the dataset in the process that calls it, so a
  multi-worker `DataLoader` with `persistent_workers=True` never sees the new epoch; S6d should
  rebuild the workers each epoch or carry the epoch in the sampler. *Reads:* `read_dataset`
  re-reads and re-checks the whole version (about 15 s plus the frame check) for every split asked
  for, so three splits are three reads; a caller-supplied frame or a cache would avoid it once a
  training run wants all three. *Seeds:* an item's seed is 32 bits, so about 29 pairs of the 506k
  train items share one in an epoch, which is harmless but should not be mistaken for
  independence. Not raised on a Jira issue yet; S6d's owner decides.
- **Where does EXIF orientation get applied?** A phone JPEG with Orientation=6 reaches
  `prepare_drawing` unrotated, as it reached the tower before this slice. The standard fix,
  `PIL.ImageOps.exif_transpose` at the decode site, is decode rather than preprocessing, but the
  single-path guard bans `PIL.ImageOps` wholesale and would fail CI on it. *Recommended:* apply it
  in `encode` beside `flattened` and narrow the guard to allow exactly `exif_transpose`. Raised
  on KAN-64, which owns uploads.
- **Should a full-resolution upload be shrunk before the area resize?** A 4032 x 3024 photo costs
  0.3–0.4 s to prepare and peaks around 337 MB of allocations (the float64 copy), and the
  resampling-weight cache can hold 32 matrices of ~7 MB. An integer block-mean pre-shrink would
  cut both. *Recommended:* yes, when KAN-71 budgets the upload path. Raised on KAN-71.

- **Should CI run any line of `SiglipEncoder`?** **Tracked as KAN-106.** Today it runs none: CI installs `.[dev]`, `torch`
  is only in the `drawing` extra, and `tests/drawing/test_siglip_encoder.py` skips wholesale. Both
  bugs this slice found, and both the review found, lived in exactly that region. *Recommended:* a
  separate, non-blocking CI job that installs the extra and runs that file on CPU — a few minutes
  of wall clock for the only coverage of the code that produces the numbers. *Decides:* the KAN-38
  owner; it changes `.github/`, which AGENTS.md keeps out of a feature PR.
- **Should the `drawing` extra be pinned like the rest?** `tests/test_requirements.py` covers
  `dependencies`, `dev` and `dvc` only, so `transformers` floats anywhere in `>=5,<6`. The
  checkpoint sha is pinned precisely so a rerun reproduces a measured number, and `model.pooled`
  exists because the return shape changed between majors — a minor is the same class of risk
  against the same numbers. *Recommended:* add the extra to the pinned set when CI installs it.
  **Answered 2026-11-24 by the KAN-38 owner: pin it now, not when CI installs it.** The `drawing`
  and `sheet` extras pin `transformers==5.23.0`, the release installed in `.venv` when the recorded
  drawing numbers were measured (S6c's 0.5436, S6c2's table, S6f). No drawing fact records the
  version itself; S6e's Verified fact (2026-11-15) names transformers 5.23 in the same
  environment. `tests/test_requirements.py` enforces the pin. torch stays a floor, because its CUDA
  build is installed separately.
- **Where does a zero-shot number get logged?** **Tracked as KAN-107.** `AGENTS.md` requires every model comparison to go
  to MLflow, and nothing from S6a is in one: the baseline's figures live in these Verified facts
  only. **Update, 2026-11-15:** a shared MLflow server now exists on the shared project (KAN-107,
  `docs/runbooks/mlflow-server.md`), reached through an IAP tunnel, and S6c's baseline is its first
  run. Who hosts it long term is still the project owner's to confirm
  (`docs/engineering/model-development.md`), and a cloud job cannot reach it yet (see the runbook).
- **Does the recogniser see colour, or greyscale?** The pipeline answers this inconsistently today
  — see the Verified fact above — and nothing has measured what the inconsistency costs. Zero-shot
  the asymmetry is probably mild, since SigLIP 2 was trained on photographs; the concern is after
  S6d, where a tower fine-tuned only on greyscale renders can regress on colour drawings while the
  gate, scored on those same renders, stays green. That is reasoning, not measurement.
  *Recommended:* give the recogniser greyscale, since S6b1's preprocessing module has to produce
  it anyway, and keep colour for the character sheet and KAN-42, where it matters far more than it
  does for naming an object. That needs a colour field on `Character`, which does not exist. S6c2's
  greyscale variant measures the cost either way. *Decides:* the KAN-38 owner with the KAN-31 owner,
  before S6d. Not before S6b1: that module is specified to make greyscale optional, so it can be
  built either way, and S6c2 — which needs it — is what produces the number this decision wants.
  Deciding earlier would mean deciding without the measurement.
- **~~Should KAN-117 be split in two?~~** It covers S6b3 — an ordinary slice an agent builds — and
  S6b4, a person-only spike that may conclude "we tried and it did not help". Different
  actors, different risk, different definitions of done, and when S6b3 lands and the issue
  transitions, S6b4 silently reads as done. *Recommended:* split it, for the same reason the
  slice was split. *Decides:* whoever picks up S6b3 first, before they transition anything.
  **Answered 2026-12-05 by Keith: split.** KAN-117 closed with S6b3 (#29), and S6b4 is now KAN-166
  (Decisions, same date).
- **Does the recogniser get a `humanoid` class?** **Tracked as KAN-111.** The 345 name no whole
  person while Amateur Drawings is ~178,000 drawings of human figures **whose label is free** — the
  corpus definition supplies it, so nothing needs hand-labelling. *Recommended:* add the class,
  drawing ~2,000 rows through S6b3's **uniform-per-stratum** sampler and holding the rest back as
  the first accuracy measurement on real children's drawings — **single-class recall, not
  345-way accuracy**, since every held-back row is humanoid by the corpus definition. Three
  riders, all load-bearing:

  1. **Both classes must pass through S6b1's preprocessing**, or the model separates them on paper
     texture and answers `humanoid` to every upload, dragons included. Test it rather than assume
     it: take held-out Quick, Draw! drawings, run them through KAN-31's photo-degradation
     augmentation and score them — if accuracy collapses when a known *non*-person starts looking
     photographed, the model was reading the paper. This is a cross-corpus test and S6b3 does not
     perform it.
  2. **Single-class recall is reported beside the 345-way number**, since answering `humanoid` to
     everything scores 100%.
  3. **The licence follows the weights.** Quick, Draw! is CC-BY-4.0; Amateur Drawings is
     **CC-BY-NC-4.0** (`configs/sources.yaml`, flagged there as metadata not checked), so
     training on it arguably makes the resulting weights non-commercial. The
     only rider with a legal consequence, and the only one attaching to a trained artefact rather
     than to a measurement. Fine for coursework; record it before it is discovered later.

  The cheaper alternative leaves the vocabulary alone and has KAN-64 suppress the label when
  `body_type` is humanoid — no accuracy number, but no change to the gate either. A third option,
  replacing the metric with one that assumes no fixed vocabulary, is larger than the MVP and
  neither of the first two forecloses it. *Decides:* the KAN-38 owner with the product owner,
  **before S6d**, because option one changes the gate's denominator to 346 and makes every prior
  run incomparable.
- **Does the 345-category vocabulary fit what children actually draw?** **Tracked as KAN-111.** It
  cannot name a whole person
  (see the Verified fact above), and KAN-64's flow is "name each character" — children draw
  people constantly. The recogniser will answer `angel` or `snowman`, confidently, and no amount of
  fine-tuning adds a word the label set does not contain. This is a product question before it is a
  model one, and it also decides what an accuracy number on real child drawings could ever mean:

  | Corpus | Real children | How it was captured | Subjects the 345 can name | Gives an accuracy number? |
  |---|---|---|---|---|
  | Quick, Draw!, rendered | no — adults, 20s timer | drawn in a browser | all 345 | yes, and it is the gate's |
  | Amateur Drawings | yes | **uploads, mix unknown** | **none today** — human figures only | **only if the `humanoid` class above is accepted** |
  | kiddraw (KAN-110) | yes, ages 2–10 | natively digital, museum kiosk | 44 of its 48 (corrected below: 46) | yes, if the licence clears |

  The four kiddraw categories that fail to map are `bowl`, `person`, `lamp` and `bottle` — the
  output of the same check as the 44, recorded in the Verified fact above and in KAN-110. **`person`
  is one of them**, so kiddraw would answer the corpus problem and not this one: it supplies
  drawings by real children over subjects the vocabulary can name, and still cannot say what the
  recogniser should return for a child's drawing of a person.

  *Corrected 2026-12-04 (KAN-38):* 46 of kiddraw's 48 categories map, not 44. `lamp` and `bottle`
  map to narrower labels (`floor lamp`, `wine bottle`); only `person` and `bowl` have no label,
  and the scoring adds them. The mapping and its counts are in `src/primer/drawing/CARD.md`.

  "Photographed" is not established for Amateur Drawings and this plan should stop implying it: the
  source docstring says Meta resized "the uploaded drawings" to 512 px, and `configs/sources.yaml`
  says only "PNG images". Uploads to a web demo plausibly mix photographs, scans and natively
  digital drawings, and the 512 px resize is a second confound on top of the first. The mix is
  checkable — `data/character_drawings.dvc` is frozen, though its dep is a `gs://` path with
  `push: false`, so checking needs a pull and bucket access, as S6c2's own run will. Both confounds
  are worth reporting alongside those figures.

  No public dataset of labelled **colour** children's drawings was found on 2026-11-14, searching
  for labelled child-drawing corpora and following the leads to kiddraw and ChildlikeSHAPES; that
  is an absence from one afternoon's search, not a proof. *Recommended:* settle what the metric is
  for before S6d optimises against it. *Decides:* the KAN-38 owner with the product owner.

- **Should `Character.__post_init__` reject non-finite confidences?** Its ranking check passes on a
  list containing NaN, because CPython's list comparison short-circuits on identity, so the
  invariant `drawing_top5_acc` is scored from is not actually enforced. S6a guards its own side in
  `drawing/model.py`, but every other producer of a `Character` — the Fake, S6d, anything KAN-42
  builds — has the same hole. *Recommended:* add the check in `interface.py` where the invariant is
  declared, rather than in each caller. *Decides:* the KAN-38 owner; it touches a shared contract,
  so it should not ride along inside a model slice.
- **`DrawingRecognizer.analyse`'s docstring says it fills every field except `reference_image_ref`
  and `approved`, which the real model does not do.** S6a deliberately leaves `description`,
  `body_type`, `crop_ref`, `mask_ref` and `keypoints` at their defaults for S6e, and `build_book`
  accepts `description=""` without complaint — so the first person to see a book built on an empty
  description will see it in serving. *Recommended:* say in the Protocol which fields may be unset
  before S6e lands, rather than discovering it downstream. *Decides:* KAN-38 with KAN-42.


- ~~Should `tests/drawing/test_render.py`'s Pillow check be gated on a real extra rather than on
  whether Pillow happens to be installed?~~ Recommended: once S6a lands the `drawing` extra, add
  `pillow` to it and point the skip at that, so the check can be opted into rather than only
  arriving by accident through `transformers`. Whoever merges S6a. **Answered 2026-12-05: no
  longer needed.** Pillow has been a base dependency since #13, so the check runs in `ci.yml`'s
  test job and arrives by declaration, not by accident (Verified facts, same date).
- **Half of S6b's acceptance is deferred to S6b2, and the acceptance line does not say so.** "Training
  and inference import the same function, asserted by a test" is asserted today as "defined exactly
  once and nothing else draws", because nothing imports it yet; and "`license` and `attribution`
  stay on every rendered record" belongs to the slice that handles records. Both are the right
  calls, but S6b2 inherits them. *Recommended:* S6b2 adds the import assertion and the column
  check, and this line moves with them.
- **What should the S6b2 loader do when `render_strokes` raises mid-epoch?** The renderer refuses a
  malformed drawing rather than rendering something plausible, and it will be called once per
  record across hundreds of thousands. `preprocess` filters on `valid_strokes` before writing, so
  processed records should never trip it — but "should never" is not a policy. Related: `valid_strokes`
  accepts three runs (the raw format's timings) where the renderer requires two, so the two
  definitions of a valid stroke have already diverged. *Recommended:* S6b2 decides, and says so.
- Should the renderer's per-record cost be re-measured over the real S6b2 split? Recommended: yes,
  as part of S6b2 — the 0.356 ms figure is 50 drawings of one sparse category, and the obvious
  optimisation (indexing the canvas from the point list instead of building a list of tuples) has
  not been tried because nothing has needed it yet.

- Which region has L4 GPU quota for the team's projects? Recommended: request quota in `us-central1`
  now; the team lead decides.
  **Answered 2026-11-24 by the KAN-38 owner, for the drawing stage: local GPU only for now.** S6d's
  capped runs go on the RTX 4060 (8 GB), which the local-GPU rule in `AGENTS.md` already
  favours. No quota is requested yet. The question reopens at the first Vertex AI run of any
  stage: S6d's registered run, story generation's S5b (KAN-39) or S7b, whichever comes first. This
  answer covers the drawing stage only. S7b and S5b still need quota, which stays a person-only
  step (S7a's Why-separate); `story-generation-llm`'s open question 5, "Where the GPU runs come
  from", is the story side of it and is not answered here.
  **Answered 2026-12-04 for the drawing stage's registered run: `us-central1`, in the shared
  project.** The Vertex AI quota "Custom model training Nvidia L4 GPUs per region" in
  `us-central1` was requested from 0 to 1 on 2026-12-04 and granted: the Cloud Quotas API showed
  1 granted on 2026-12-06 (last updated 2026-12-05 01:59 UTC). One L4, because `train.py`'s
  30-minute clock rules out a T4. Cloud Run's L4 quota is separate and was not granted (S7b).
  See the 2026-12-04 decision on where that run happens.
  S7b and S5b are still not answered here.
- Does the course's GCP credit cover Claude models on Vertex AI? Recommended: check the billing account's
  credit scope before routing Claude Code through Vertex. Rishi checks. **Answered 2026-11-24: no.**
  The course credit does not cover Claude on Vertex AI, and each member uses a university-provided
  Claude Code subscription, so Claude Code is not routed through Vertex (KAN-38 owner).
- **S6e needs `torchvision`: decided 2026-11-15 by the KAN-38 owner.** SAM 2's image processor
  imports it, and like the CUDA torch it must match the torch build (`0.29.1+cu130` for
  `2.14.1+cu130`). Decision: a separate **`sheet` extra** (`torch>=2.4`, `transformers`,
  `torchvision>=0.19`) so the recogniser alone does not need it, and the CUDA pair documented
  in `AGENTS.md` → Commands rather than pinned in `pyproject.toml`. `pip install -e
  ".[sheet]"` now runs `CharacterSheetRecognizer` on CPU; the GPU needs the documented
  reinstall of torch and torchvision together. Not done, by that decision: pinning a build in
  the extra or `requirements.txt`.
- **Two figures read as one in 6 of 20 two-figure drawings.** Florence-2's detector sometimes
  boxes neighbouring figures together, and the containment rule then folds them. *Recommended:*
  measure on real multi-character uploads before tuning — composites of two single-figure
  drawings are a stand-in — and try Florence-2's phrase grounding or SAM's automatic masks if the
  rate holds. KAN-42 should treat a sheet count as a lower bound until then.
- **A fresh clone installs the CPU torch again.** The `drawing` extra says `torch>=2.4` and names no
  index, so `pip install -e ".[drawing]"` on Windows takes PyPI's CPU wheel, and the GPU fact above
  silently stops being true for the next person or agent. *Decided 2026-11-15 (KAN-38 owner):*
  document the step, do not pin. `AGENTS.md` → Commands now carries the torch and torchvision
  reinstall from the cu130 index in one command, and `pip check`. `accelerate`, which Hugging
  Face training wants (S6d), is still a separate `pip install accelerate`.
- **Should a part-label box that escapes its figure be a character, and should containment look at
  labels?** Found in review of #35, and left as it is because either answer moves the measured
  counts above. Containment ignores labels, so a person drawn inside a house box (80% or more
  within it) is folded into the house, and the house becomes the subject. And a part label whose
  box is less than 80% inside its figure — a face half outside the person — becomes a character
  of its own; `human face` contains `human`, so it is read as humanoid and ViTPose runs on a face
  box. The same happens to a lone face when the person box is missed (the figure is found at
  IoU ≥ 0.5 on 37 of the 40 drawings).
  *Recommended:* a list of part words (face, head, hand, shoe, ...) dropped before grouping, never
  scored or posed, and a label-aware fold, measured on the 40 drawings and 20 composites before it
  ships, since both can only lower the sheet counts. *Decides:* the KAN-38 owner.
- **~~When is a SAM mask too small to use?~~** Only an empty mask fell back to the unmasked box.
  A mask covering a sliver of its box still whitened the rest, and SAM covered 31% of the box
  against the annotation's 40%, so a threshold needed the distribution of mask share over the 82
  sheets, which had not been taken. *Recommended:* measure it, then add `min_mask_share` to
  `drawing_sheet.yaml`.
  **Answered 2026-11-24 by the KAN-38 owner: measure, then set it, as slice S6e2.** It was not
  blocking: nothing reads `mask_ref` yet, and S6e2 must land before the first consumer does.
  **Closed by S6e2 ([#79](https://github.com/keithfernandes12/young-illustrators-primer/pull/79)):**
  measured over the 82 sheets and set to `min_mask_share: 0.15`; see the 2026-12-03 Verified fact
  "S6e2 (KAN-38): SAM's mask share of its box". Masks below it now fall back to the unmasked box.
- **The default artifact store is a process-lifetime dictionary.** `MemoryArtifactStore` never
  evicts a child's crops and masks, a `mem://` ref cannot be read by another process (KAN-42's
  worker), and a content-hash name means two children's identical crops would share one object
  once the GCS store exists, which complicates deleting one child's data. *Recommended:* serving
  passes a store explicitly and the GCS one decides its naming against the deletion path (KAN-64).
- **Should the recogniser's prompt template change?** S6f measured `a child's drawing of a {label}.`
  at +4.3 top-5 points [+2.9, +5.9] over the shipped `This is a photo of {label}.` on 2,000 `val`
  drawings. The product reads children's drawings, so the wording also fits. Changing it moves
  every score, including S6c's and S6c2's, so they would need re-measuring. It also bears on S6d,
  because fine-tuning learns against whatever text the prompts give it. *Recommended:* decide
  before S6d starts. If it changes, re-run S6c on `test` once under the new template.
  *Decides:* the KAN-38 owner. **Answered 2026-11-16: switched**, and S6c and S6c2 re-measured
  (Verified facts, same date).
- **Is the training erasure too weak to matter?** At the shipped `erasure_*` settings, forced on,
  it removes a median of 0.5% of a drawing's ink, and it fires on only 30% of training drawings.
  S6f found that losing real strokes costs 12–20 points, so robustness to missing ink is worth
  training for, and this augmentation barely provides it. *Recommended:* in S6d, try larger or more
  rectangles, or dropping whole strokes before rendering, against the shipped setting. Measure each
  on `val` with `sensitivity.py`. *Decides:* S6d, with the KAN-38 owner.

- **Keep `a child's drawing of a {label}.` now that S6c2 has been re-measured under it?** It gains
  +4.8 top-5 on the gate's split, but on children's drawings top-1 flips more often, the median
  confidence of an unbinarised upload goes from 0.10 to 0.93, and `The Great Wall of China`
  replaces `squiggle` as the most common answer (Verified facts, 2026-11-16). The switch was
  decided before these figures existed. *Options:* keep it and have S6d read its stability against
  the new table; revert to `This is a photo of {label}.`; or run S6c2 under `a sketch of a {label}.`
  (+3.3 on `val`) first, which selects on Amateur Drawings rather than on `test`. *Decides:* the
  KAN-38 owner. **Answered 2026-11-16: keep it** (Decisions, same date).

- **The shipped template is ungrammatical for many labels.** It is kept exactly as measured, so
  "a airplane" and "a The Great Wall of China" are in the prompts. The "a The ..." shared-prefix
  effect is the unmeasured mechanism behind the stability drop above. *Recommended:* before or
  inside S6d, try a label-aware article (or a template that avoids one), measure it on `val`, run
  S6c2's stability table, and score `test` once. *Decides:* the KAN-38 owner. *Tracked:* KAN-129.
- **~~There is no accuracy measure for children's drawings.~~** The +4.8 is on rendered Quick, Draw!;
  the recorded effect on the product's input is less stability and confidence near 1, and nothing
  gated says which way accuracy moved. *Recommended:* S6d's acceptance names a proxy (for example
  hand-labelled Amateur Drawings) so a gain can be told from a stability loss. *Decides:* the
  KAN-38 owner. *Tracked:* KAN-130.
  **Answered 2026-12-05 by Keith: the proxy is kiddraw, reported beside Quick, Draw!, not gated.** On
  kiddraw's children's drawings (7,100 held out, split by session) the S6d-2b candidate scores 0.5679 top-5,
  and 0.5475 on ages 3 to 8, against the base model's 0.4123 on the same drawings; its rendered
  Quick, Draw! figure is 0.9249. So the fine-tune's gain carries over to children's drawings and is
  not only a stability effect. `src/primer/drawing/CARD.md` reports both figures together (#87).
  Gating on it is the open question "Is Quick, Draw! `test` the right place to select on?"
  (KAN-157); registering kiddraw as a source is KAN-110. KAN-130 closed on 2026-12-05.

- **2026-12-05 — The frontend's single 90-second `buildBook` call cannot hold a whole illustrated
  book.** `app/js/api.js` (PR #94) waits at most 90 s for one call. A page took 39.8–44.2 s on M4;
  the L4 figure is unmeasured, and §7 targets 20 s for the first page and 120 s for the book.
  *Options:* `yip-api` returns the book's text at once and pages as each finishes (status polling or
  streaming, which is what KAN-50 and S9's "status" endpoint describe); or a few-step sampler
  (LCM/Turbo) first. *Recommended:* the first, with the second as the latency work. *Decides:* the
  KAN-136 owner with the KAN-42 and KAN-163 owners.
- **2026-12-05 — A browser cannot open a `gs://` `image_ref`.** *Options:* `yip-api` returns
  short-lived signed URLs; or it proxies the bytes. *Recommended:* signed URLs minted by `yip-api` at
  read time, with `Illustration.image_ref` staying a `gs://` reference in storage. *Decides:* the
  KAN-136 owner.
- **2026-12-05 — Cloud prerequisites for S7b-3, all a person's.** In the shared project
  `young-illustrators-primer`, `us-central1`: the Artifact Registry API and repo `yip`; a pages
  bucket or prefix and a runtime service account `yip-illustrate` (read on the drawings and model
  prefixes, write on the pages prefix); L4 quota for Cloud Run services (not only jobs); `yip-api`'s
  service account granted `roles/run.invoker` on `yip-illustrate`; a budget alert. *Decides:* the
  S1 owner (Keith Fernandes).

## Out of scope

- IP-Adapter character consistency: after the MVP.
- Whisper read-aloud scoring: out of scope **for this plan**, not for the project — it shipped
  under KAN-95/96/97/100 and lives in `src/primer/speech/`.
- Bias slicing and drift alerts: PRs #7 and #8.
