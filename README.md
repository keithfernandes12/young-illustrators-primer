<p align="center">
  <img src="docs/assets/logo.svg" alt="Young Illustrator's Primer logo: Pip, a glowing owl, over a crayon line" width="140">
</p>

<h1 align="center">Young Illustrator's Primer</h1>

<p align="center"><b>Your child draws the hero. The Primer writes the book.</b></p>

<p align="center">
  <a href="#watch-it-in-under-a-minute">Video</a> ·
  <a href="#how-it-works">How it works</a> ·
  <a href="docs/deep-dive.md"><b>Deep dive</b></a> ·
  <a href="#try-the-demo">Try the demo</a> ·
  <a href="#1-the-data-pipeline-at-a-glance">Data pipeline</a>
</p>

---

## What we do

**Young Illustrator's Primer** turns a child's drawing into a personalized picture book that helps
them learn to read. The child draws a character and taps to confirm what it is. The Primer then
writes a short story starring that character, at the child's reading level and around words their
parent wants them to learn. It places the drawing on every page and reads the story aloud,
highlighting each word as it is spoken. A parent reads every story before it reaches the child's
bookshelf.

| | |
|---|---|
| **Name** | Young Illustrator's Primer |
| **Logo** | [`docs/assets/logo.svg`](docs/assets/logo.svg) · [PNG, 512 px](docs/assets/logo.png): Pip, the owl who writes the stories |
| **For** | children aged 3–5 learning to read (5–8 *Grow Vocabulary* mode next), and their parents |
| **Built by** | Rutvij Surti · Kush Patel · Keith Fernandes · Rishi Parekh · Diya Kaswa · Adit Vakil |
| **Course** | IE 7374 MLOps, inspired by Y Combinator's *"The Primer"*: an adaptive AI reading tutor for kids |

## Watch it in under a minute

<!-- TODO: replace VIDEO_ID (in both links below) with the YouTube video id once the video is uploaded. -->
<a href="https://www.youtube.com/watch?v=VIDEO_ID">
  <img src="docs/assets/readme/child-draw.png" alt="Watch the one-minute demo on YouTube: a child's crayon cat on the Primer's drawing table" width="720">
</a>

▶ **[Watch the demo on YouTube](https://www.youtube.com/watch?v=VIDEO_ID)** *(link coming soon)*

## How it works

**1. The child draws a hero, then confirms what it is.**

| Draw | Confirm |
|---|---|
| <img src="docs/assets/readme/child-draw.png" alt="Draw your hero: a crayon cat on a lit drawing panel with six crayons" width="400"> | <img src="docs/assets/readme/child-confirm.png" alt="Who is this? Picture chips with the recogniser's guesses" width="400"> |

The screens are made for children who cannot read yet: big picture buttons and nothing to type. The
drawing model guesses what the character is, and the child taps the right answer. Children's
drawings are hard for models, so the child's tap is what counts.

**2. Pip writes the story, and a grown-up reads it first.**

| Pip writes | The parent reviews |
|---|---|
| <img src="docs/assets/readme/child-making.png" alt="Pip is writing your story…" width="400"> | <img src="docs/assets/readme/parent-review.png" alt="Parent dashboard: the new story page by page, with Approve, Ask for a change and Delete" width="400"> |

The story is written at the child's reading level and around the parent's target words. It is
checked for safety twice: once before it is written and once after. The parent then reads every page
and either approves it, asks for a change (up to four rounds) or deletes it.

**3. The book goes on the child's shelf, and they read along.**

| The bookshelf | The reader |
|---|---|
| <img src="docs/assets/readme/child-shelf.png" alt="Wren's books: approved books and one waiting for a grown-up" width="400"> | <img src="docs/assets/readme/child-reader.png" alt="The reader: the child's cat in a scene, with the word 'This' lit up as it is read aloud" width="400"> |

The child's own drawing is placed on every page. Each word lights up as it is read aloud, and the
child can tap any word to hear it.

**4. Parents stay in control, and we watch the models.**

| Learning plan and privacy | Model health (for the team) |
|---|---|
| <img src="docs/assets/readme/parent-privacy.png" alt="Privacy & data: what this build does today and what is not real yet" width="400"> | <img src="docs/assets/readme/model-health.png" alt="Primer Ops: one card per stage with its gate metric and source" width="400"> |

For each child, a parent sets the story length, the age mode and topics to avoid. Consent comes
before any drawing is processed, the parent pages sit behind a password gate, and the microphone
stays off. The team's model-health page shows each stage's measured metric, its target and the file
the number comes from.

> **About these screenshots.** They come from the **demo harness** (`tools/demo/`), with fictional
> data. The front end is the real app in `app/`; behind it, stand-ins replace the models, as the
> striped banner says. Where each trained model stands today is in the
> [deep dive](docs/deep-dive.md#5-the-models-stage-by-stage).

### Under the hood

```mermaid
flowchart LR
    D[Drawing] --> R[Recognise<br/>SigLIP 2, fine-tuned]
    R --> C{Child<br/>confirms}
    C --> S1[Safety<br/>check]
    S1 --> W[Write story<br/>Qwen2.5, reading level<br/>+ target words]
    W --> S2[Safety<br/>check]
    S2 --> I[Illustrate<br/>SD 1.5 + ControlNet]
    I --> N[Narrate]
    N --> G[Grade level +<br/>character consistency]
    G --> Q[(Parent<br/>review)]
    Q --> B[Bookshelf]
```

| Stage | Model | Where it stands |
|---|---|---|
| Drawing recognition | SigLIP 2 base, **fine-tuned by us** | top-5 **0.944** on Quick, Draw! (target 0.85); 0.571 on real children's drawings |
| Story writer | Qwen2.5-0.5B / 1.5B-Instruct | pipeline built; target-word inclusion 0.20 against a 0.95 gate, so fine-tuning is next. The best configuration is served as a demo that does not pass the gate: `yip-story`, private Cloud Run CPU |
| Illustration | Stable Diffusion 1.5 + ControlNet-Scribble | private Cloud Run staging: a one-page GPU canary smoke ran in **7.4 s**; normal routing is back on a CPU demo revision, so no GPU route is live |
| Character consistency | CLIP ViT-B/32, **calibrated by us** | ROC-AUC **0.843**; registered in MLflow |
| Read-aloud speech | Whisper small.en with guards | WER 0.260 against a 0.25 target; registered as a labelled demo |
| Readability · Safety · Narration | — | stand-ins today (formula, avoid-list, the browser's own voice) |

**MLOps stack:**

- Airflow, DVC and Great Expectations for data
- MLflow for experiment tracking and the model registry
- Fairlearn for bias slices, for every model
- GitHub Actions CI
- Google Cloud: Cloud Storage, Cloud Run, Vertex AI, Artifact Registry, Cloud Build

**→ [Read the deep dive](docs/deep-dive.md)** for every screen, the request flow, each model's data
and metrics, the safety and privacy design, the MLOps loop, and what comes next.

## Try the demo

You need Python 3.11+. No cloud account is needed.

```bash
pip install -e ".[demo]"
python -m tools.demo.seed --reset
python -m uvicorn tools.demo.server:app --port 8099
```

Open <http://127.0.0.1:8099/account.html> and sign in with the demo account in
[`tools/demo/README.md`](tools/demo/README.md). Emails the product would have sent appear at
`/mailbox.html`.

---

# Data pipeline reference

> **Status:** the **data pipeline** is built and running. Eight open sources are downloaded,
> validated, cleaned into six datasets and versioned with DVC. Seven of them are orchestrated with
> Airflow; Amateur Drawings, a 48 GB archive, is run once by hand from the CLI. The sections below
> document the pipeline end to end. For the models, serving and the app, see the
> [deep dive](docs/deep-dive.md).

## Contents

1. [The data pipeline at a glance](#1-the-data-pipeline-at-a-glance)
2. [Reproduce it on your machine](#2-reproduce-it-on-your-machine) (no cloud account needed)
3. [Data sources](#3-data-sources)
4. [Pipeline stages](#4-pipeline-stages): acquisition, validation, preprocessing, schemas, statistics and anomalies
5. [Orchestration with Airflow](#5-orchestration-with-airflow)
6. [Data versioning with DVC](#6-data-versioning-with-dvc)
7. [Tracking, logging and error handling](#7-tracking-logging-and-error-handling)
8. [Bias detection and mitigation](#8-bias-detection-and-mitigation)
9. [Tests and CI](#9-tests-and-ci)
10. [Code structure](#10-code-structure)
11. [Configuration and the shared bucket](#11-configuration-and-the-shared-bucket)
12. [Known gaps and next steps](#12-known-gaps-and-next-steps)
13. [More docs, contributing, team](#13-more-docs-contributing-team)

---

## 1. The data pipeline at a glance

```mermaid
flowchart LR
    subgraph Sources["8 open sources"]
        TS[TinyStories]
        QD[Quick, Draw!]
        AD[Amateur Drawings<br/>CLI only]
        CL[CLEAR]
        WL[Dolch / Fry / Kuperman]
        PB[StoryWeaver +<br/>African Storybook]
    end
    subgraph Pipeline["One Airflow task group per source (parallel)"]
        I[ingest<br/>raw/ unchanged] --> V[validate<br/>checks fail the run] --> P[preprocess<br/>processed/ Parquet]
    end
    Sources --> I
    P --> S[summarize<br/>run report]
    P --> C[check_data] --> B[bias report<br/>every run]
    B -.->|freeze_tag| D[(DVC versions<br/>data-v1.1)]
    D --> BV[bias report<br/>per frozen version]
    S --> T[tracker dashboard]
```

| Dataset (`processed/`) | Rows in `v1.1` | Used by |
|---|---|---|
| `stories_text` | 1,799,990 | story LLM |
| `drawings` | 632,746 | drawing recognizer |
| `character_drawings` | 174,981 | drawing understanding, character sheet |
| `word_lists` | 32,323 | target-word selection |
| `storybook_pages` | 7,142 pages (with illustrations) | illustration style, readability |
| `readability` | 4,723 | readability scorer |

Everything lives in the GCS bucket `gs://young-illustrators-primer-data` for the team, or in a local folder when you reproduce it (section 2).

## 2. Reproduce it on your machine

You need **Docker Desktop** (or Docker Engine with Compose v2.24+, about 4 GB of memory for Docker; running against the full bucket needs about 6 GB for Docker, which is not every machine's default; see [dags/README.md](dags/README.md#run-it)) and **git**. No Google Cloud account is needed to run the pipeline: by default everything is written to `.local-data/` inside the clone. Pulling the team's frozen versions (`dvc pull`, `read_dataset(version=...)`, section 6) is different: it reads the project bucket, so it needs read access to `young-illustrators-primer`.

```bash
git clone https://github.com/keithfernandes12/young-illustrators-primer.git
cd young-illustrators-primer
cp .env.example .env                 # on Linux, set AIRFLOW_UID to the output of `id -u`
docker compose up airflow-init       # once: builds the image, creates the Airflow DB and admin user
docker compose up -d                 # start Airflow 3.3
```

1. Open **http://localhost:8080** and sign in (the local login is set in `.env`; default `airflow` / `airflow`).
2. Unpause **`primer_data_pipeline`** and click **Trigger**.
3. For a quick first run, set `sources` to e.g. `["clear_corpus", "sight_words", "kuperman_aoa", "tinystories"]`. The two picture-book sources stream about 750 MB of images. `check_data` passes on this sample: the row floors in `configs/schemas/` describe the shared bucket's full datasets, so locally they show as warnings (section 4).
4. Watch the tasks in the **Grid** view; each task's log is one click away. Results land in `.local-data/processed/`, and the run report in `.local-data/metadata/reports/`.

```bash
docker compose down                  # stop (add -v to also delete the Airflow database)
```

**Without Docker** (Python 3.11+), for the CLI and tests:

```bash
pip install -r requirements.txt && pip install -e . --no-deps   # exact pinned versions
# or: pip install -e ".[dev,dvc]"                               # latest versions pyproject.toml allows
pytest                                                  # the test suite
primer-data --data-uri .local-data sources              # list sources
primer-data --data-uri .local-data run clear_corpus     # ingest + validate + preprocess one source
dvc repro                                               # or the whole pipeline, as dvc.yaml stages
dvc repro source@clear_corpus                           # one source's stage
```

`dvc repro` runs the chain the DAG runs (each source's `ingest → validate → preprocess`, then `check_data` and `bias_report`) into `.local-data/`, from [`dvc.yaml`](dvc.yaml) and [`params.yaml`](params.yaml) (section 6).

Dependencies are declared in [`pyproject.toml`](pyproject.toml) (extras: `dev`, `demo`, `dvc`, `dashboard`, `db` and `serving`, plus one per model area: `drawing`, `sheet`, `consistency`, `illustration`, `story` and `speech`, and the story service's `story-serve` and `story-drift`). The main `ci.yml` test job installs `dev` and `demo` only; `checks-by-type.yml` installs each of the six model extras on CPU torch when its area changes and every Monday, see [`docs/engineering/ci.md`](docs/engineering/ci.md#checks-by-type). [`requirements.txt`](requirements.txt) pins every package (those dependencies plus the `dev` and `dvc` extras) to exact versions for Python 3.11+ on Linux, macOS and Windows, so another machine gets the same environment. A test fails if it falls out of step with `pyproject.toml`, and its header gives the command to regenerate it. The Airflow image ([`infra/airflow/Dockerfile`](infra/airflow/Dockerfile)) installs `apache-airflow==3.3.2` and its own lock, [`infra/airflow/requirements.txt`](infra/airflow/requirements.txt): the runtime dependencies resolved under Airflow 3.3.2's constraints for Python 3.12 on Linux, so two builds install the same packages. It has its own test and regeneration command too.

## 3. Data sources

Only open datasets, downloaded by code. Seven sources need no manual steps. Amateur Drawings runs from the CLI only, not in the DAG: it streams Meta's ~48 GB archive, or reads a local copy from `PRIMER_AMATEUR_DRAWINGS_DIR` if you downloaded one first ([runbook](docs/runbooks/full-ingest.md)). Each processed record keeps its `license` and `attribution`.

| Source | What it gives us | How it's fetched | Kind |
|---|---|---|---|
| **TinyStories** (Eldan & Li, 2023) | ~2.1M short children's stories | Hugging Face dataset, streamed in batches | incremental |
| **Quick, Draw!** (Google) | doodles of 345 everyday objects | public GCS bucket, first 2,000 per category | incremental |
| **CLEAR Corpus** (CommonLit) | 4,724 excerpts with teacher-rated readability | spreadsheet in the CLEAR GitHub repo | snapshot |
| **Dolch / Fry** sight words | 220 + 1,000 words by grade / frequency | `lexicon` R package data files | snapshot |
| **Kuperman AoA** norms | age of acquisition for ~31k words | Brysbaert's OSF file | snapshot |
| **StoryWeaver** (Pratham Books) | 391 illustrated books, page text + images + captions | Global Storybooks GitHub mirror | snapshot |
| **African Storybook** | 367 illustrated books, page text + images | Global Storybooks GitHub mirror | snapshot |
| **Amateur Drawings** (Meta FAIR) | 178k+ drawings of human figures with box, joints and mask | Meta's download server, ~48 GB archive streamed into the bucket (CLI only, not in the Airflow DAG) | snapshot |

- **Incremental** sources continue where the last run stopped (position saved in `metadata/state/<source>.json`).
- **Snapshot** sources re-download a fixed file or repo and make a new batch only when it changed; otherwise the run reports "nothing new" and skips.
- **Pinned upstreams:** every source reads a fixed revision, so a fresh run downloads the same files as the last one:
  - the CLEAR and sight-word files at a commit, not `main` or `master`;
  - both picture-book repos at a commit each (`text_ref`, `image_ref`);
  - TinyStories at a Hugging Face commit (`hf_revision`);
  - Kuperman at an OSF file version.

  Taking a newer upstream is a reviewed one-line change to `sources.yaml`, and `tests/data/test_pinned_sources.py` fails on a branch name. Quick, Draw! (a static Google bucket) and Amateur Drawings (keyed to the files' ETags) have no revision to pin.

The registry with URLs, licenses and per-source settings is [`configs/sources.yaml`](configs/sources.yaml).

## 4. Pipeline stages

Every source implements the same three stages ([`src/primer/data/sources/base.py`](src/primer/data/sources/base.py)):

| Stage | What it does | Output |
|---|---|---|
| **ingest** (acquisition) | Download the next batch exactly as published | `raw/<source>/<batch_id>/` (never modified) |
| **validate** | Source-specific checks: record counts, required fields, unique ids, empty or malformed records, value ranges, image coverage and page/image alignment. **Any failed check fails the run** before anything reaches `processed/` | checks recorded in the run manifest |
| **preprocess** | Clean and transform into one schema per dataset type: Unicode/whitespace normalization, length filters, exact-duplicate removal (within the batch and against earlier batches), stroke and image metadata, page/illustration alignment, label normalization | `processed/<dataset>/source=<source>/batch=<id>.parquet` |

Schemas are defined once in [`src/primer/data/schemas.py`](src/primer/data/schemas.py) (`STORIES_TEXT`, `DRAWINGS`, `CHARACTER_DRAWINGS`, `READABILITY`, `WORD_LISTS`, `STORYBOOK_PAGES`) and every source is forced into them, so model code reads all sources of a dataset together:

```python
from primer.data.catalog import read_dataset
drawings = read_dataset("drawings")                    # current data
drawings_v11 = read_dataset("drawings", version="v1.1")  # exactly as frozen in a version
```

**Anomalies the checks have already caught** in real data: a README parsed as a story, back-cover blurbs hiding credits, empty stories in a mirror, a duplicated word in the Fry list, and nine CLEAR excerpts with no publication year. Tests caught two more before they reached real data: Excel turning "900" into "900.0", and same-second batches overwriting each other. Each one now has a regression test.

**Statistics, schema and anomaly detection** ([`profiling.py`](src/primer/data/profiling.py)). The checks above look at one batch; after every run, `check_data` looks at each dataset as a whole:

- **Statistics:** per column, the null fraction, min/max/mean/std/percentiles for numbers, and length, distinct count and category shares for text, saved to `metadata/profiles/<dataset>/<run_id>.json`.
- **Schema:** [`configs/schemas/<dataset>.json`](configs/schemas/) is each dataset's contract (exact columns, minimum rows, maximum null fraction, numeric ranges, non-empty text, allowed categories). It is inferred from known-good data with `primer-data profile --write-schemas`, reviewed and committed, so changing what counts as valid data goes through a PR. **Great Expectations** validates every dataset against it (long text columns such as the stories are checked from exact statistics streamed in chunks instead, so they never sit in memory whole; KAN-91); a failure is an **error and fails the run**, as is a dataset that lost all its rows or has no schema. Exceeding the top of a numeric range is only a warning, since growing sources legitimately do. The committed schemas describe the shared bucket's full datasets, so on any other data root (such as a first run into `.local-data/`) the row floor and the null limit of a column only some sources fill are **warnings**: a quick run of a few sources passes, and every check each row must pass is still an error.
- **Drift:** each profile is compared with the previous one. Rows down more than 5%, nulls up more than 5 points, a mean moving more than half a standard deviation (or at all, if it was constant), mean text length changing more than 30%, category shares moving more than 0.15 (total variation distance), or a column crossing between categorical and open-ended is a **warning**.
- Errors, warnings and failed tasks are **emailed** (section 7). `primer-data profile` runs the same check by hand and only reads.

## 5. Orchestration with Airflow

[`dags/primer_data_pipeline.py`](dags/primer_data_pipeline.py) runs one task group per source, all in **parallel**, then `summarize`, `check_data` and `bias_report`, and can freeze the result as a version:

```
tinystories        ingest → validate → preprocess ─┐
quickdraw          ingest → validate → preprocess ─┤
clear_corpus       ingest → validate → preprocess ─┤
sight_words        ingest → validate → preprocess ─┼──→ summarize, check_data
kuperman_aoa       ingest → validate → preprocess ─┤
storyweaver        ingest → validate → preprocess ─┤
african_storybook  ingest → validate → preprocess ─┘

check_data → bias_report ─┐
              summarize ─┴→ freeze_requested → freeze_version   (only with a freeze_tag)
```

- **Skips:** a source with nothing new skips its ingest and the rest of its group.
- **Failures:** a failed validation fails that source; `summarize` still writes the report (each source's outcome and row counts in `metadata/reports/`) and then **fails the run**, naming the failed sources.
- **Data check:** `check_data` profiles, validates and drift-checks every dataset (section 4); schema errors fail the run.
- **Bias report:** once the data checks pass, `bias_report` slices the data for bias (section 8) and writes the run's report to `metadata/reports/bias/runs/<run_id>/`.
- **Freeze:** with a `freeze_tag`, a clean run (every source succeeded, data checks passed) triggers `primer_freeze_version`, which records the version and its reproducible bias report (section 6). Without one, `freeze_version` is skipped.
- **Retries:** only downloads retry (3×, exponential backoff); validation never retries, because the data won't change.
- **Safety:** `max_active_runs=1` (incremental positions can't race), `schedule=None` and `catchup=False` (no surprise backfills), new DAGs start paused.
- **Trigger parameters:** `sources`, `tinystories_batch_size`, `quickdraw_categories`, `freeze_tag`, `freeze_message`.

[`dags/primer_freeze_version.py`](dags/primer_freeze_version.py) freezes a dataset version, from the UI or from the pipeline's `freeze_tag` (section 6). Every task calls a plain Python function in [`src/primer/data/orchestration.py`](src/primer/data/orchestration.py), so the logic is tested without Airflow. More: [`dags/README.md`](dags/README.md).

**Flow optimization.** The Gantt charts below come from real runs of this DAG on the local Docker stack. Their numbers, the exported runs and the full write-up are in [`reports/pipeline/`](reports/pipeline/README.md), and `primer-data gantt` redraws a chart from any exported run.

| Run (default parameters, all seven sources) | Wall time | All tasks added up | Slowest source group |
|---|---|---|---|
| Fresh data folder: every source ingests | 1 min 38 s | 4 min 27 s | `storyweaver`, 1 min 29 s |
| Re-run: the snapshot repos are unchanged | 21.8 s | 38.3 s | `quickdraw`, 16.1 s |

- **Parallel groups:** the source groups overlap, so a fresh run takes 1 min 38 s instead of the 4 min 27 s one chain would. Its critical path is the slowest group, then `summarize` and `check_data` (the last 9 s).
- **The bottleneck is `storyweaver.ingest`** (1 min 15 s), streaming a 702 MB image archive from GitHub, of which 535 MB is `large/` images the pipeline discards. `african_storybook.ingest` (54 s) is next. Both wait on GitHub's download speed.
- **Snapshot skip:** a source whose repo or file hasn't changed skips its whole group in 1 to 3.3 s, so a re-run takes 21.8 s, and the picture-book download is paid only when a repo changes.
- **Tried and dropped:** fetching only the wanted images file by file. Measured back to back, it is no faster than the archive unless GitHub's CDN already has the files cached, which it won't after a new commit. The two attempts are committed runs; the benchmark was a one-off script, and its numbers are in the write-up.

![Gantt of a fresh run](reports/pipeline/fresh_run.svg)

## 6. Data versioning with DVC

The bucket has **object versioning** on, so a replaced file keeps its old copy. A dataset version records the exact GCS object generation of every processed file:

```bash
primer-data version v1.2 -m "what changed"   # freeze; writes metadata/versions/v1.2.json
primer-data dvc-pointers                     # refresh data/*.dvc (no data downloaded or copied)
git add data/*.dvc && git commit -m "chore(data): data version v1.2 (KAN-<n>)" && git tag data-v1.2
```

- [`data/*.dvc`](data/) are DVC `import-url --version-aware` pointers: they record the same object versions **without storing any data in git or the DVC cache**.
- **[`dvc.yaml`](dvc.yaml) wraps the stages** for `dvc repro`: one stage per source (`source@<key>`, `picture_books@<key>`), then `check_data` and `bias_report`, all into the local data root from [`params.yaml`](params.yaml) (`.local-data/`). Airflow stays the orchestrator against the bucket; `dvc repro` is the same chain without Docker.
  - Outputs are `cache: false`, so no data is copied into DVC's cache, and the source outputs are `persist: true`, because the sources are incremental: a re-run (when a source's code or config changes) adds its next batch rather than reprocessing the earlier ones.
  - The `data/*.dvc` pointers are `frozen`, so `dvc repro` never touches them. The `dvc.lock` a run writes describes that machine's `.local-data/`, so leave it uncommitted.
- Versions are permanent (a tag can't be overwritten), so a fix means a new version:

  | Version | Git tag | What it holds |
  |---|---|---|
  | `v0.1` | `data-v0.1` | the first freeze: 2,754 stories, no Amateur Drawings |
  | `v1` | none | all sources; **superseded** by `v1.1` (it kept 3 zero-height Amateur Drawings boxes, found in review) |
  | **`v1.1`** | **`data-v1.1`** | **current**: all eight sources, 2.65M rows, the one to train on |

- Get a version back: `git checkout data-v1.1 && dvc pull data/drawings.dvc`, or in Python `read_dataset(..., version="v1.1")`. Both read the project bucket, so they need read access to `young-illustrators-primer` (team members have it).
- **Without bucket access:**
  - **See what a version holds.** Each `data/*.dvc` pointer in git lists every file of its dataset, with the file's size, etag and object version id. So `git show data-v1.1:data/drawings.dvc` shows exactly which files `v1.1` holds for `drawings`, without downloading anything or leaving your branch.
  - **Build and freeze a version of your own.** Run the pipeline locally (section 2). Then, with the package installed (`pip install -e .`), freeze the local data with `primer-data --data-uri .local-data version v-local -m "my run"`, and read it back with `read_dataset("readability", store=Store(".local-data"), version="v-local")`, where `Store` comes from `primer.data.storage`. Read a dataset your run made: `clear_corpus`, which both quick runs in section 2 include, makes `readability`. A dataset the version doesn't hold reads back as an empty table, with no error. A local root writes no DVC pointers. Local files have no object versions either, so a local version stays exact only while its batch files are kept in that folder.

Details: [`src/primer/data/README.md`](src/primer/data/README.md) → Versions.

## 7. Tracking, logging and error handling

- **Run manifests:** every stage run writes `metadata/runs/<run_id>.json` (status, timings, record counts in/out, validation checks, error message). Failures are recorded and re-raised, never swallowed.
- **Run reports:** `summarize` writes per-run outcomes and row counts to `metadata/reports/`.
- **Logs:** Python `logging` throughout; Airflow keeps every task's log (UI and `logs/`). A failure callback logs the task, run, try number and exception.
- **Alerts** ([`alerts.py`](src/primer/data/alerts.py)): a failed task sends the task, run and error (schema errors include the full anomaly list), and `check_data` sends drift warnings, to two channels. **Email** over plain SMTP (`PRIMER_ALERT_EMAILS`), and **Slack** through an incoming webhook (`PRIMER_SLACK_WEBHOOK_URL`; long messages are cut there, the email keeps everything). Each is configured in `.env` and off until set; a failed channel is logged rather than failing the task, and never stops the other. Test both with `primer-data test-alert`.
- **Tracker dashboard** ([`dashboards/tracker/`](dashboards/tracker/README.md)): a Streamlit page with a "what's happened" feed of pipeline batches and dataset versions, per-source status and record counts, and open tasks.
- **Error handling:** retries with backoff on network steps, validation that fails fast, the raw batch written before the source's position advances (so an interrupted download is fetched again rather than skipped), and same-second batch ids made unique so back-to-back runs can't overwrite raw files.

## 8. Bias detection and mitigation

`primer-data bias-report` slices every dataset with **Fairlearn** (`MetricFrame`) and writes [`reports/bias/bias_report.md`](reports/bias/bias_report.md). Our data has no information about people, so it slices on what the data does have:

| Slice | Finding | Mitigation |
|---|---|---|
| Drawings by **country** | the US is 44.9% of drawings; the game's own recognizer ranges from 89.5% (Thailand) to 95.5% (Brazil) | capped sample weights, no data dropped, at the 25% cap drawing training applies; the report reads it from `max_country_share` in [`drawing_train_candidate.yaml`](src/primer/drawing/configs/drawing_train_candidate.yaml) |
| Stories by **lead-character gender** | picture books skew male (African Storybook +19 points, StoryWeaver +14); TinyStories is balanced | gender-swap augmentation, balanced per source; computed, and applied once a model trains on stories (none does: the story stage selects a pretrained LLM) |
| Readability by **genre and era** | the Flesch-Kincaid baseline rates 1900–1949 texts too easy and modern texts too hard | splits stratified by genre × era, evaluated per slice |
| Picture books by **origin** | illustrations 55% African / 45% Indian | none needed; re-checked each time the report is regenerated |
| Children's figures (**Amateur Drawings**) by size, capture, page shape and pose | no data on the children; 6 rare slices under 10%, such as figures under 15% of the page (9.1%) and raised arms (2.4%) | a stratified evaluation sample with at least 100 figures per rare slice (proposed; no model trains on them) |

Every verdict in the report is derived from the numbers, so it stays true when regenerated; the report explains each finding, the mitigation and its trade-offs. The committed report reads frozen version `v1.1` (`primer-data bias-report --version v1.1`, reads only), and the freeze DAG writes each new version's report to `metadata/reports/bias/<tag>/`. Of the mitigations, only the country cap is applied so far, in drawing training; the gender-swapped stories, the genre × era split keys and the stratified character sample wait for a model that trains or is evaluated on them (KAN-80).

## 9. Tests and CI

```bash
pytest                         # all tests; no network, never touches the bucket
pytest tests/data              # pipeline tests only
ruff check . && mypy src       # lint and type-check
```

- **Pipeline tests** (`tests/data/`) run every source against fake fetchers and a temporary local store: edge cases, missing values, malformed records, failed validation, deduplication, versioning, and regression tests for every bug found in real data. A guard makes any test that tries to reach GCS fail.
- **DAG tests** (`tests/dags/`) load the DAGs with Airflow's `DagBag` and check the wiring, retries and parameters. CI runs them in `checks-by-type.yml`'s `dags` job (warn-only except on the weekly schedule). Airflow doesn't run on Windows, so locally they run inside the containers: see [`dags/README.md`](dags/README.md) → Tests.
- **CI** (GitHub Actions): `ruff`, `mypy` and `pytest` on every pull request and push to `main`, plus a check that PR titles and commits follow `type(scope): summary (KAN-<n>)`. See [`docs/engineering/ci.md`](docs/engineering/ci.md).

## 10. Code structure

Laid out like a Python library (one installable package, `primer`, with the pipeline in `primer.data`), plus the orchestration and infrastructure around it:

```
young-illustrators-primer/
├── src/primer/data/            the data pipeline package
│   ├── sources/                one module per source: ingest / validate / preprocess
│   ├── pipeline.py             runs a stage with a run manifest
│   ├── orchestration.py        Airflow-free entry points the DAGs call
│   ├── storage.py              one API for GCS or a local folder
│   ├── schemas.py              standard columns per dataset
│   ├── profiling.py            statistics, Great Expectations validation, drift
│   ├── alerts.py               email and Slack alerts
│   ├── catalog.py              read_dataset(), current or by version
│   ├── versioning.py           dataset versions + DVC pointers
│   ├── bias.py                 bias slicing (Fairlearn) and mitigations
│   ├── splits.py               the shared book-level train / validation / test split
│   ├── strata.py               strata and samplers over Amateur Drawings
│   ├── manifest.py, checks.py, text.py, config.py
│   └── cli.py                  the primer-data command
├── dags/                       Airflow DAGs (+ README)
├── configs/sources.yaml        dataset registry
├── configs/schemas/            per-dataset data contracts (Great Expectations)
├── data/*.dvc                  DVC pointers to versioned data (no data in git)
├── dvc.yaml, params.yaml       the pipeline's stages for `dvc repro`, into .local-data/
├── tests/                      pytest: one folder per package (data/, dags/, drawing/, story/, serving/, ...)
├── dashboards/tracker/         Streamlit tracker
├── app/                        the web app: child, parent and model-health screens (static HTML/CSS/JS)
├── tools/demo/                 demo harness: FastAPI + SQLite + model stand-ins behind app/
├── alembic/                    the app database's migrations (models in src/primer/serving/)
├── infra/airflow/Dockerfile    Airflow image with the package installed
├── docker-compose.yaml         Airflow (local data by default)
├── docker-compose.gcs.yaml     override: write to the shared bucket
├── pyproject.toml              the package and its dependencies (source of truth)
├── requirements.txt            the same dependencies pinned to exact versions
├── reports/bias/               generated bias report
├── docs/                       scoping, engineering process, plans
├── scripts/                    repo tooling: docs check, PR rules, duplicate scan (see below)
├── notebooks/                  empty (see below)
└── src/primer/{drawing,story,readability,illustration,speech,safety,serving}/   model packages
```

**Compared with the course's suggested layout** (`dags/`, `data/`, `scripts/`, `logs/`, `tests/`, `dvc.yaml`):
- **`dvc.yaml` runs the stages locally; no `dvc.lock` is committed.** Airflow is the orchestrator (section 5). `dvc repro` runs the same stages into `.local-data/` without Docker, and its lock describes one machine's run. DVC versions the team's data through the `data/*.dvc` import-url pointers (section 6).
- **`data/` holds only those pointers.** The data itself lives in the bucket, or in `.local-data/` for a local run.
- **`scripts/` holds repo tooling, not pipeline steps:** the docs check, the PR-rule check, the duplicate scan, the open-questions audit, and the golden-scenario generator. The pipeline's code is the `primer.data` package, and its entry points are the DAGs and the `primer-data` CLI.
- **`logs/` is in git but empty** (a `.gitkeep`); what Airflow writes there is gitignored. Airflow writes each task's log there. The pipeline's own record of every run is its run manifests in the data root (`metadata/runs/`, section 7).
- **`notebooks/` is empty.** The analysis is in generated outputs instead: the bias report (`reports/bias/`) and the dataset profiles that `check_data` writes each run (`metadata/profiles/`, section 4).

## 11. Configuration and the shared bucket

| Setting | Where | Default |
|---|---|---|
| Data root | `PRIMER_DATA_URI` env var or `--data-uri` | `.local-data/` in Docker; `gs://young-illustrators-primer-data` for the CLI |
| Dataset registry | `configs/sources.yaml` (or `PRIMER_SOURCES_FILE`) | — |
| Airflow user, login | `.env` (from `.env.example`) | `airflow` / `airflow`, local only |
| Alert emails | `PRIMER_ALERT_EMAILS`, `PRIMER_SMTP_*` in `.env` | off |
| Slack alerts | `PRIMER_SLACK_WEBHOOK_URL` in `.env` | off |

**Team members** with access to the `young-illustrators-primer` GCP project write to the bucket instead of the local folder: run `gcloud auth application-default login`, set `GCLOUD_CONFIG_DIR` in `.env`, and start Airflow with `docker compose -f docker-compose.yaml -f docker-compose.gcs.yaml up -d` (or put `COMPOSE_FILE=docker-compose.yaml;docker-compose.gcs.yaml` in `.env`). Credentials are mounted read-only into the scheduler only; no service-account keys are ever created.

## 12. Known gaps and next steps

Being explicit about what isn't done yet:

- **Alerts beyond email**: a Slack channel, and alerts for the model and serving side once those exist.
- **Feature engineering**: a safety filter for text, and mapping readability levels onto one scale, are next. (Rendering Quick, Draw! strokes to images is done: `src/primer/drawing/render.py`.)
- **Splits**: the shared by-book split helper exists (`primer.data.splits`, KAN-120); building each model area's splits with it is next. The golden evaluation set and its gate exist (`src/primer/evaluation/golden.py`), and score fakes only until real models are wired in.
- Follow-ups from code review (tracked on the merged PRs): bind the Airflow UI to localhost only, and unique run-manifest ids. (The DAG tests now run in CI, in `checks-by-type.yml`'s `dags` job.)

## 13. More docs, contributing, team

- **[Deep dive: how the product works](docs/deep-dive.md)**: every screen, the models, safety and privacy, MLOps.
- **[Project summary (1 page)](docs/project_scoping_tldr.md)** and the **[full scoping document](docs/project_scoping.md)**.
- **[Getting started as a new teammate](docs/engineering/onboarding.md)**: set up your clone, then what to read in which order. Working on the code? Read **[AGENTS.md](AGENTS.md)**, the rules everyone and every agent follows.
- **[Data pipeline reference](src/primer/data/README.md)** · **[Airflow DAGs](dags/README.md)** · **[Tracker dashboard](dashboards/tracker/README.md)**

**Contributing:** branch off `main` as `<type>/KAN-<n>-<slug>`, commit as `type(scope): summary (KAN-<n>)`, and open a draft pull request; an independent review round (an agent in a separate session) must have every finding dispositioned before the owner merges it, and a teammate's approval is welcome but not required. Never commit data, model weights, credentials, or `.env` files. Record each new dataset's source, license and attribution in `configs/sources.yaml`.

**Team:** Rutvij Surti · Kush Patel · Keith Fernandes · Rishi Parekh · Diya Kaswa · Adit Vakil
