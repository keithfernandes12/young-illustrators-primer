# Young Illustrator's Primer: a deep dive

This document covers the whole product: what it does, how a book gets made, the models behind each
step, the MLOps around them, and how far each part has got. The [README](../README.md) is the short
version, and the [product walkthrough video](https://www.youtube.com/watch?v=mnXSdwuxdCY) shows the
whole app in use.

**How current this is.** Everything here describes `main` as of **7 December 2026**. Each number
comes from a committed model card (`src/primer/<area>/CARD.md`), a runbook or a plan, and the file is
named beside it. A number that has not been measured is marked as not measured.

## Contents

1. [The product in one paragraph](#1-the-product-in-one-paragraph)
2. [Who uses it](#2-who-uses-it)
3. [A walk through the app](#3-a-walk-through-the-app)
4. [How a book is made](#4-how-a-book-is-made)
5. [The models, stage by stage](#5-the-models-stage-by-stage)
6. [Safety and privacy by design](#6-safety-and-privacy-by-design)
7. [MLOps: data, training, evaluation, deployment, monitoring](#7-mlops-data-training-evaluation-deployment-monitoring)
8. [Cloud infrastructure](#8-cloud-infrastructure)
9. [What is real today and what is a stand-in](#9-what-is-real-today-and-what-is-a-stand-in)
10. [What comes next](#10-what-comes-next)
11. [Run the demo yourself](#11-run-the-demo-yourself)

---

## 1. The product in one paragraph

A child draws a character. The Primer works out what it is and checks that with the child. It then
writes a short story around that character, at the child's reading level and using words a parent
wants them to learn. Each page shows the child's own drawing, and the text is read aloud with each
word lit up as it is spoken. Nothing reaches the child straight from a model: every story waits in a
parent's review queue, and only a story the parent approves goes on the child's bookshelf. The idea
comes from Y Combinator's request for *"The Primer"*, an adaptive AI reading tutor for children.
This is our team project for the IE 7374 MLOps course.

## 2. Who uses it

| User | What they do | Surface |
|---|---|---|
| **Child, ages 3–5** (*Learn to Read*) | draw a hero, confirm what it is, read and listen to their books | `index.html`, `library.html` |
| **Child, ages 5–8** (*Grow Vocabulary*) | longer stories with richer words and a glossary | planned: the story writer only makes 3–5 stories so far |
| **Parent** | add children, give consent, set each child's learning plan, review every story | `account.html`, `dashboard.html`, `parent.html` |
| **Our team** | see each stage's model health, from committed sources | `dev.html` ("Primer Ops") |

The child screens are built for someone who **cannot read yet**:

- Every action is a large picture button with a spoken label.
- Nothing on a child screen asks for typing.
- Each child's screens take a theme (moon observatory, comic panel, reef and others). The theme changes
  only how the screens look; it never reaches the story.

The rules for the child screens are in `.claude/skills/kids-ux/SKILL.md` and are checked by
`tests/app`.

## 3. A walk through the app

The screenshots below come from the **demo harness** (`tools/demo/`). The front end in `app/` is the
real one. Behind it sits a FastAPI server, a SQLite file and four stand-ins for the models. That is
why the striped banner says *"DEMO HARNESS · NO MODELS, SEEDED DATA"*. Section 9 lists exactly what
the stand-ins replace.

To see these screens in motion, watch the
[product walkthrough on YouTube](https://www.youtube.com/watch?v=mnXSdwuxdCY).

### 3.1 The child draws a hero

<img src="assets/readme/child-draw.png" alt="Draw your hero: a crayon cat on a lit drawing panel, six crayon colours, Undo, Again and Make my story buttons" width="760">

The design idea behind this screen is **"the light table"**: the app is a dark studio, and the
child's drawing sits on a panel lit from below, so the crayon colours are the brightest thing on
screen (`app/DESIGN.md`).

- There are six crayons, plus **Undo** and **Again** (start over).
- A child using a keyboard can draw too: the arrow keys move the pen and the space bar draws.

### 3.2 The child confirms what they drew

<img src="assets/readme/child-confirm.png" alt="Who is this? The drawing above five picture chips: octopus, rocket, fish, bird, something else" width="760">

The recogniser gives a ranked list of guesses. The child taps the one that is right, or taps
*something else*.

**Why this step exists.** Our best drawing model scores 0.9440 top-5 on Quick, Draw! doodles, but
only 0.5713 on real children's drawings (section 5.1). So the child's tap, not the model, has the
final say.

In this screenshot the demo's stand-in recogniser has guessed wrong (it calls the cat an octopus).
That is exactly the case this step is for.

### 3.3 Pip writes the story, and a grown-up reads it first

| | |
|---|---|
| <img src="assets/readme/child-making.png" alt="Pip is writing your story… with three glowing dots" width="420"> | <img src="assets/readme/child-sent.png" alt="Your story is on its way. A grown-up is reading it. Back to my books." width="420"> |

The child sees *"Pip is writing your story…"*. When the book is ready, the child is told that a
grown-up is reading it.

The parent then gets an email. The email deliberately says nothing about the story: no nickname, no
title, and no book id in the link. Once an email is sent it cannot be deleted, so it must not hold
anything we might later need to remove. In the demo, these emails appear on the mailbox page
instead of being sent.

<img src="assets/readme/parent-mailbox.png" alt="Mailbox: 'Something is ready for you to read', with no child name or story title" width="760">

### 3.4 The parent reviews it

<img src="assets/readme/parent-review.png" alt="Parent dashboard: 'Waiting for you to read', the story 'Tangle Is Not Afraid' page by page, with Approve, Ask for a change and Delete it" width="760">

The parent reads every page and then chooses one of three things:

- **Approve.** The book goes on the child's shelf.
- **Ask for a change.** The parent says what to change, and the writer makes a new draft. A book can
  go through up to four rounds; the card shows which round it is on ("ROUND 2 OF 4").
- **Delete.** The book is removed.

Under each story the card shows its reading level and the label the drawing was recognised as.

**The parent pages are locked behind a parent gate.** The parent must type their password again
before any parent page opens.

<img src="assets/readme/parent-gate.png" alt="Grown-ups only: type your password to reach the parent pages" width="640">

- The server checks the gate, not just the page. Each unlock lasts 15 minutes, and repeated failed
  attempts are slowed down with exponential backoff.
- Opening one of the child's screens locks the gate again.

### 3.5 The child's bookshelf and the reader

| | |
|---|---|
| <img src="assets/readme/child-shelf.png" alt="Wren's books: Draw a new one, two approved books, and one marked 'A grown-up is reading your story'" width="420"> | <img src="assets/readme/child-shelf-comic-theme.png" alt="The same shelf in the Comic Panel theme, including a 'This one did not work. Draw another!' tile" width="420"> |

The shelf shows each of the child's books in one of three states:

- **On the shelf:** the parent has approved it.
- **Waiting:** a grown-up is still reading it.
- **Did not work:** the book was refused. The child sees *"This one did not work. Draw another!"*
  and nothing more.

<img src="assets/readme/child-reader.png" alt="Reader: 'This is Tangle the octopus.' with 'This' highlighted as it is read aloud; the child's cat drawing placed in a sky scene" width="760">

In the reader:

- The child's drawing is placed in each scene.
- The play button reads the page aloud and lights up each word as it is spoken. The child can also
  tap any single word to hear it.
- A note under the picture says plainly that painted illustrations are still being built (section
  5.6).

### 3.6 The parent's learning plan and privacy controls

| | |
|---|---|
| <img src="assets/readme/parent-learning-plan.png" alt="Learning plan for Wren: pages per story slider, age mode Learn to read / Grow vocabulary (not built yet), narrator voice note" width="420"> | <img src="assets/readme/parent-privacy.png" alt="Privacy & data: what is true of this build, and what is not real yet" width="420"> |

For each child, the parent can set:

- how many pages a story has
- the age mode
- topics to keep stories away from
- whether read-aloud practice is on (it is off by default)

The **Privacy & data** panel is split in two lists:

- **What this build really does:** no ads, no third-party code, consent before any processing, and
  every story reviewed by the parent.
- **What is still only a commitment**, such as verifiable consent and storage the parent controls.

### 3.7 Model health for the team

<img src="assets/readme/model-health.png" alt="Primer Ops: where the project stands, and a card per stage with its gate metric, lifecycle progress and source" width="760">

`dev.html` has one card per stage, showing:

- how far the stage has got through its lifecycle
- its main metric, compared with the target
- the committed file that the number comes from

The page reads committed files rather than MLflow, because there is no live traffic to report yet.

---

## 4. How a book is made

```mermaid
flowchart LR
    D[Child's drawing] --> R[1 · Drawing recognition<br/>+ character sheet]
    R --> C{Child confirms<br/>the label}
    C --> S1[Safety check<br/>on the request]
    S1 -->|refused| X[Calm 'draw something else'<br/>never reaches review]
    S1 --> W[3 · Story writer<br/>reading level + target words]
    W --> S2[Safety check<br/>on the story]
    S2 --> I[6 · Illustration<br/>ControlNet on the sketch]
    I --> N[7 · Narration]
    N --> G[4 · Readability grade<br/>+ character consistency]
    G --> Q[(Parent review queue)]
    Q -->|approve| Shelf[Child's bookshelf]
    Q -->|ask for a change| W
```

The function that runs the whole book is `build_book` in `src/primer/serving/book.py`.

**Order of the stages:**

1. Recognise the drawing.
2. Check the request for safety. A refusal stops everything here.
3. Write the story.
4. Check the story for safety.
5. Illustrate each page and narrate each page.
6. Grade the reading level and score how consistent the character looks from page to page.

**Why safety is checked twice.** The two checks catch different problems. An unsafe request is
refused even if the writer happens to produce something harmless. A safe request can still produce
an unsafe story, so the story is checked as well. A refused book creates no pictures and no audio,
because making them would cost money and produce copies of the very thing we refused.

**What the recogniser's output feeds.** The recogniser produces two things:

- A **description**, which goes to the writer, so the story is about what the child drew.
- **Character embeddings**, which go to the illustrator, so page four looks like page one.

The sketch itself also goes to the illustrator, to guide the shape of each picture.

**What runs today.** `build_book` runs its stages one after another, synchronously. The planned
design has two more pieces, and neither is built yet:

- a request queue, so each page is generated in parallel
- the serving API, `yip-api` (plan slice S9, KAN-136): its first part (S9a, a private gateway with
  no models yet) is on `main`, and the rest is in progress

Until they exist, the demo harness answers the same routes the API will answer. Because of that,
the front end will not need to change when the API lands (`tools/demo/README.md`).

## 5. The models, stage by stage

| # | Stage | Model | Trained by us? | Headline result | Where it runs |
|---|---|---|---|---|---|
| 1 | Drawing recognition | SigLIP 2 base (`google/siglip2-base-patch16-224`) | **yes**, fine-tuned | top-5 **0.9440** on Quick, Draw! test (target 0.85); **0.5713** on children's drawings | not registered yet; training on Vertex AI is set up but no job has been launched |
| 2 | Character sheet | Florence-2-base + SAM 2.1 + ViTPose + SigLIP 2 | no, pretrained | figure found on 37/40 real children's drawings | local |
| 3 | Story writer | Qwen2.5-0.5B / 1.5B-Instruct | not yet; QLoRA fine-tuning deferred | target-word inclusion best **0.20** (gate 0.95), so no configuration selected | Cloud Run `yip-story`, private, CPU: the best configuration as a demo that does not pass the gate (`story/DEPLOY.md`) |
| 4 | Readability scorer | not chosen yet | — | not measured; a Flesch–Kincaid formula stands in | stub |
| 5 | Safety classifier | not chosen yet | — | not measured; a word avoid-list stands in | stub |
| 6a | Illustration | Stable Diffusion 1.5 + ControlNet-Scribble | no, pretrained | **7.43 s** for one page on an RTX PRO 6000 GPU canary | Cloud Run `yip-illustrate`, private staging; normal routing is on a CPU demo revision, no GPU route live |
| 6b | Character consistency | CLIP ViT-B/32 | **yes**, calibrated | ROC-AUC **0.843** on test | registered in MLflow (`primer-consistency` v1, `candidate`) |
| 7 | Narration (TTS) | — | — | no owner yet (KAN-43); the browser's own on-device voice stands in | — |
| 8 | Read-aloud speech recognition | Whisper small.en with guards | no, evaluated | WER **0.260** (target 0.25) | registered as a labelled demo, below its target |

### 5.1 Drawing recognition (KAN-38)

**Source:** `src/primer/drawing/CARD.md`.

**Model.** The vision tower of SigLIP 2 base, fine-tuned with SigLIP's sigmoid loss.

**Training data.** Quick, Draw! doodles rendered to images, from data version `v1.1`, with a hashed
80/10/10 split (506k train, 63k validation, 63k test). During training, no single country was
allowed more than 25% of the training weight.

**Results.** The metric is top-5 accuracy on all 63,310 test drawings; the target is 0.85.

| Model | Top-5 accuracy | Meets target? |
|---|---|---|
| Zero-shot (no fine-tuning) | 0.5436 | no |
| First candidate (S6d-2b) | 0.9249 (top-1 0.723) | yes |
| Tuned candidate (S6k: lr 3e-5, weight decay 0.1) | **0.9440** | yes |

**The catch.** On **kiddraw**, a set of 7,100 real children's drawings, the tuned candidate scores
**0.5713** (95% interval 0.5522–0.5908). This gap is why the child confirms the label (section 3.2).

**Bias.** We sliced the results by country with Fairlearn and Holm's correction for multiple tests.

- Before fine-tuning, eight countries scored measurably below the rest.
- After fine-tuning, only one still does, and only by 2.9 points.

### 5.2 Character sheet (S6e)

**Source:** `src/primer/drawing/sheet.py`.

The character sheet combines four pretrained models; none of them is trained by us.

| Model | Job |
|---|---|
| Florence-2-base | describe the drawing and find the figure |
| SAM 2.1 | cut the figure out (the mask) |
| ViTPose | find the joints |
| SigLIP 2 | the embedding |

**Measured on 40 real drawings from Amateur Drawings:**

- The figure is found (overlap of at least 0.5 with the annotation) in 37 of 40.
- The mask matches the annotated mask at that overlap in 26 of 40.
- 61% of joints land within 10% of the figure's size.

**Not done yet:** the step where a parent approves the character's reference image.

### 5.3 Story writer (KAN-39)

**Source:** `src/primer/story/CARD.md`.

**What was tried.** Qwen2.5-0.5B-Instruct and Qwen2.5-1.5B-Instruct, used as they come (zero-shot).
A grid of settings was run on 20 validation requests.

**Result.** The gated metric is target-word inclusion: the share of stories that use the parent's
target words. The target is **0.95**.

- The best setting reached **0.20** (the 1.5B model at temperature 0.7).
- The baseline reached 0.08.

So **no configuration passed**, and none was selected.

**Planned next (deferred):** QLoRA fine-tuning, constrained decoding, and the larger 4B candidates.

### 5.4 Readability scorer and 5.5 Safety classifier

Both are still stubs and neither has an owner (KAN-40 and KAN-41). For now:

- **Reading level** comes from a Flesch–Kincaid formula (`story/levels.py`), not a trained model.
- **Safety** is a word avoid-list, which includes the topics a parent lists on the learning plan.
- **The golden set** has 20 safety scenarios, all of them text. Nothing checks a generated image yet
  (KAN-94).

### 5.6 Illustration (KAN-42)

**Sources:** `src/primer/illustration/CARD.md` and `docs/runbooks/illustration-deployment.md`.

**Model.** Stable Diffusion 1.5 with ControlNet-Scribble, using the child's own sketch as the
control image. We do not train it. It runs 25 steps with guidance 7.5.

**Measured, but not yet gated:**

- On an M4 laptop: 39–44 seconds per page.
- How closely the picture keeps the sketch's lines: edge recall **0.993**. As a check, the same
  sketch rotated 180° scores only 0.619.

**Deployed** as the private Cloud Run service `yip-illustrate` on staging, and sent only synthetic
inputs so far:

| Setup | Result |
|---|---|
| CPU revision | 594.8 s for one page; the client timed out |
| RTX PRO 6000 GPU revision | **7.43 s** for one page |
| Six-page sample on the GPU | **15.0 s** in total; median **1.062 s**, p95 **8.228 s** |

Promoting a revision and rolling it back have both been tested.

**Not done yet:**

- keeping the same character across pages (IP-Adapter)
- our own illustration-style LoRA
- the quality gate for a full book

### 5.7 Character consistency (KAN-48)

**Source:** `src/primer/illustration/consistency/CARD.md`.

**Model.** CLIP ViT-B/32, which beat DINOv2-small in our comparison. It is calibrated on pairs of
pages from real picture books: two pages from the same book should show the same character.

**Results:**

- ROC-AUC 0.871 on validation and **0.843** on test.
- At threshold **0.6883**, test precision is 0.800, recall 0.738 and F1 0.768.

**Bias.** Sliced by data source with Fairlearn, the largest ROC-AUC gap is 0.042 (StoryWeaver).

**Status.** The model is registered in MLflow as `primer-consistency` v1, alias `candidate`. The
threshold has been proposed and is waiting for team approval.

### 5.8 Read-aloud speech recognition (KAN-44)

**Source:** `src/primer/speech/CARD.md`.

**Model.** `whisper-small-en-guarded`: Whisper small.en with guards that stop it from looping or
running on.

**Evaluation set.** 500 test clips from Speechocean762, with misreads mixed in on purpose.

**Results:**

- Word error rate (WER) **0.260**, against a target of 0.25. It misses the target.
- F1 for catching a misread word: 0.576.

**The age gap.** WER is **0.400** for children aged 6–8 but 0.150 for adults. The next step is
children's speech data (MyST, KAN-101).

**Status.** The model is registered as a labelled demo (`gate_passing=false`), not as a pass. The
read-aloud switch on the parent's page stays off.

## 6. Safety and privacy by design

This is a product for children under 13, so it follows COPPA (the US children's online privacy law).
These rules are enforced in code, not just written down:

1. **Consent comes before any processing.** The server checks consent before it reads the drawing
   upload at all. For that reason, `child_id` is sent in the query string of `POST /v1/drawings`, not
   in the body. Buffering a child's drawing and then deleting it would still count as processing it.
2. **Every story is reviewed by a parent.** Nothing a model generates reaches a child until a parent
   approves it. A refused or failed build never enters review and never sends an email.
3. **The parent gate is an authentication step, not just navigation.** The server requires an
   unexpired gate session on every parent endpoint, so hiding a page is not the only protection.
4. **Nothing identifying leaves the product.** The child's nickname is never put in a story, a
   picture, a file name, a URL or an email. The browser blocks requests to every other origin (a
   Content-Security-Policy), and all fonts are served from our own server.
5. **The microphone is off.** Read-aloud is off by default, and the browser's Permissions-Policy
   refuses the microphone outright until read-aloud is built.
6. **Deletion is followed through.** Deleting a profile removes the child's drawings and books. Each
   deleted drawing is written to a deletion record first, so it can be kept out of every future
   training dataset.

The rules for the app's database and accounts are in
[`docs/adrs/app-store-postgres-and-identity-platform.md`](adrs/app-store-postgres-and-identity-platform.md)
and [`docs/briefs/app-database-and-bookshelf.md`](briefs/app-database-and-bookshelf.md). The decision
is Postgres for storage and Google Identity Platform for parent accounts.

## 7. MLOps: data, training, evaluation, deployment, monitoring

| Concern | What we use | Where |
|---|---|---|
| **Data pipeline** | 8 open sources → ingest → validate → preprocess, Airflow 3.3, run in parallel | [Data pipeline §1–5](data-pipeline.md#1-the-data-pipeline-at-a-glance), `dags/` |
| **Data contracts** | Great Expectations schemas, statistical profiles, drift warnings, email and Slack alerts | `configs/schemas/`, `src/primer/data/profiling.py` |
| **Data versioning** | DVC version-aware pointers to GCS object generations; current version `v1.1` (2.65M rows) | `data/*.dvc`, [Data pipeline §6](data-pipeline.md#6-data-versioning-with-dvc) |
| **Splits** | split by book, never by page; a hash of the book's key decides the split, so it is reproducible | `src/primer/data/splits.py` |
| **Experiment tracking** | MLflow 2.17 on a small VM with Postgres, reachable only through IAP; artifacts in GCS | `docs/runbooks/mlflow-server.md` |
| **Model registry** | MLflow registry with aliases (e.g. `candidate`); a labelled demo is registered as such, not as a pass | each area's `register.py` |
| **Training** | one container per area, reproducible on Vertex AI from a frozen data version; agents may only run small, capped local runs | `src/primer/<area>/Dockerfile`, `docs/adrs/where-model-training-happens.md` |
| **Bias** | Fairlearn `MetricFrame` slices per model (country, source, language, age, gender) | each area's `CARD.md` and `bias_report.py` |
| **Evaluation gate** | a golden set of 100 scenarios, per-stage metrics compared with the targets in `thresholds.json` | `configs/golden/`, `src/primer/evaluation/golden.py` |
| **CI** | ruff, mypy, pytest on every PR; PR-title and commit-format checks; per-area checks on CPU; Docker image builds | `.github/workflows/`, `docs/engineering/ci.md` |
| **Deployment** | Cloud Build builds and import-tests the illustration image into Artifact Registry (its trigger is still disabled); a person deploys to Cloud Run with `deploy_canary.sh`. Canaries start with `--no-traffic`, and a person promotes them | `docs/runbooks/illustration-deployment.md` |
| **Monitoring** | illustration latency metric and an alert at 2% errors; a KS drift monitor for consistency scores, run by hand; pipeline drift emails | `src/primer/illustration/monitor.py` |

**How each model moves to production.** Every model area follows the same six lifecycle steps
(`docs/engineering/model-development.md`):

1. baseline
2. evaluation harness
3. bias slices
4. sensitivity analysis
5. train or tune
6. register

The `dev.html` page shows how far each area has got. A model is promoted only when the golden-set
gate passes.

**How the team works.** Work is planned as PR-sized slices in `docs/plans/`. Each PR gets an
independent review from an agent before the owner merges it, and our guard hooks keep agent sessions
from:

- writing to the shared data bucket
- moving live traffic
- launching cloud training

The rules are in [`AGENTS.md`](../AGENTS.md).

## 8. Cloud infrastructure

Everything runs on **Google Cloud**: one shared project for durable resources, plus one compute
project per team member.

| Service | Used for |
|---|---|
| Cloud Storage | the data bucket (versioned objects), the DVC remote, model artifacts, MLflow artifacts |
| Compute Engine | the MLflow server, reachable only through IAP |
| Artifact Registry + Cloud Build | container images, one per model area |
| Cloud Run | `yip-illustrate` (private staging: GPU revisions kept, normal routing on a CPU demo revision); `yip-story` (private, CPU, a demo configuration that does not pass its gate); `yip-api` (S9a, private, no models yet); the web app is next |
| Vertex AI | training jobs: quota and service accounts are ready, and no job has been launched yet |
| Cloud SQL (Postgres) + Identity Platform | decided for accounts and the bookshelf. The tables and identity client are written; the instance is not created yet |

## 9. What is real today and what is a stand-in

We would rather show an honest gap than a fake finish. Every gap below is also marked in the app,
where a user would look for it.

| Part | Today |
|---|---|
| Web app (child, parent, model-health screens) | **real**: `app/`, plain HTML/CSS/JS with no third-party code, tested from `tests/app` |
| Accounts, consent, review queue, bookshelf | **demo harness** (FastAPI + SQLite); `yip-api` with Postgres replaces it |
| Recognising the drawing | trained model exists (section 5.1); the demo uses a deterministic stand-in |
| Writing the story | the model pipeline exists but has not passed its gate; the demo uses sentence templates |
| Illustration | deployed on staging; the reader shows the child's drawing placed in a scene, and says so |
| Narration | the browser's on-device voice; no audio ever leaves the device |
| Readability and safety models | stubs; a formula and an avoid-list stand in |

## 10. What comes next

1. **`yip-api` (S9, KAN-136).** The serving API: the same routes the demo harness answers today,
   backed by Postgres and Identity Platform, with a request queue so pages are illustrated in
   parallel.
2. **A real model behind each stage**, in this order:
   - the trained drawing recogniser
   - the story writer after QLoRA fine-tuning and constrained decoding, so it uses the target words
   - illustration that keeps the same character across pages (IP-Adapter)
   - a narration voice
3. **Readability and safety models**, including a check on generated images.
4. **A CI evaluation gate (S11) and Cloud Monitoring alerts (S12).** These make the golden-set gate
   and the latency and error alerts automatic.
5. **Ages 5–8 *Grow Vocabulary* mode** and read-aloud practice once the speech model meets its target.

The full plan with every slice and its status: [`docs/plans/mvp-cloud-deploy.md`](plans/mvp-cloud-deploy.md).

## 11. Run the demo yourself

You need Python 3.11+. The demo needs no cloud account.

```bash
pip install -e ".[demo]"
python -m tools.demo.seed --reset                       # fictional parent, three children, a few books
python -m uvicorn tools.demo.server:app --port 8099
```

Open <http://127.0.0.1:8099/account.html> and sign in with the demo account in
[`tools/demo/README.md`](../tools/demo/README.md). The account only protects a database file on your
own machine.

- Emails the product would have sent appear at `/mailbox.html`.
- `app/README.md` describes each page.
