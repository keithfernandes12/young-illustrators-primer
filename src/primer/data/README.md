# Data pipeline

Ingests, validates, and cleans the training datasets into the project bucket, `gs://young-illustrators-primer-data`. Each run writes a manifest that the [tracker dashboard](../../../dashboards/tracker/) shows.

## Setup

```bash
pip install -e ".[dev,dvc]"
gcloud auth application-default login
```

With access to the `young-illustrators-primer` GCP project, the CLI writes to the bucket by default. Without it (or to experiment safely), pass `--data-uri .local-data` to keep everything in a local folder.

## Using the data

```python
from primer.data.catalog import read_dataset

stories = read_dataset("stories_text")                     # TinyStories + picture books
pages = read_dataset("storybook_pages")                    # picture-book pages with illustrations
drawings = read_dataset("drawings")                        # Quick, Draw!
readability = read_dataset("readability")                  # CLEAR
words = read_dataset("word_lists", sources=["sight_words"])
drawings_v11 = read_dataset("drawings", version="v1.1")   # exactly as frozen in a version (current)
```

Train on a named version (see [Versions](#versions)) so results are reproducible.

| Dataset | Sources | Schema in `schemas.py` |
|---|---|---|
| `stories_text` | TinyStories, StoryWeaver, African Storybook | `STORIES_TEXT`: one row per story |
| `storybook_pages` | StoryWeaver, African Storybook | `STORYBOOK_PAGES`: page text, `image_uri` (GCS), caption, alignment |
| `drawings` | Quick, Draw! | `DRAWINGS`: strokes as JSON on a 0–255 grid, label, recognized |
| `character_drawings` | Amateur Drawings | `CHARACTER_DRAWINGS`: `image_uri` (GCS), PNG size and uploaded size, bounding box, 17 joints and segmentation polygon (COCO) |
| `readability` | CLEAR | `READABILITY`: text, `score` (BT_easiness, higher = easier), Flesch-Kincaid grade baseline |
| `word_lists` | Dolch, Fry, Kuperman | `WORD_LISTS`: `list_name`, word, level/rank, age of acquisition |

### Splitting by book

`primer.data.splits` is the shared book split for model areas that split books (KAN-120). The story
and illustration areas still have their own copies of it, and move to this one when their owners
switch. Areas that use the same fractions put a book in the same split; illustration's 0/50/50
lays the same hash out differently from story's 80/10/10, which is harmless because illustration
trains nothing:

```python
from primer.data.splits import SplitFractions, book_key, split_of

key = book_key("storyweaver", "storyweaver-12")        # "storyweaver/storyweaver-12"
split_of(key)                                           # "train" | "val" | "test", 80/10/10
split_of(key, SplitFractions(train=0.0, val=0.5, test=0.5))   # e.g. evaluation only
```

A book's split is a hash of its key alone (the first 8 bytes of SHA-256, over 2^64). It doesn't
depend on the other books, on any label such as reading level, or on a seed, and pages of one book
never straddle splits. The key includes the source, because a `book_id` is only unique within its
source. The hash matches the story and illustration areas' existing copies, so switching to this
module moves no book (tested).

## Commands

```bash
primer-data sources                 # registered sources and which have a pipeline
primer-data run <source>            # ingest + validate + preprocess one new batch
primer-data ingest <source>         # fetch the next batch into raw/
primer-data validate <source>       # check a raw batch (default: latest)
primer-data preprocess <source>     # clean a raw batch into processed/
primer-data version <tag> -m "..."  # freeze all processed datasets as a version
primer-data versions                # list versions
primer-data dvc-pointers            # refresh data/*.dvc to the current object versions
primer-data profile                 # statistics + schema validation + drift for every dataset (reads only)
primer-data profile --write-schemas # re-infer configs/schemas/*.json from the current data
primer-data test-alert              # send a test alert email
primer-data bias-report --version v1.1   # slice a frozen version for bias -> reports/bias/ (reads only)
```

The same stages run in **Airflow**, one parallel task group per source, triggered by hand for now (`schedule=None`): see
[`dags/README.md`](../../../dags/README.md). The DAG tasks call `orchestration.py`.

Sources with a pipeline: `tinystories`, `quickdraw`, `clear_corpus`, `sight_words`, `kuperman_aoa`, `storyweaver`, `african_storybook`, `amateur_drawings`. All but `amateur_drawings` also run in Airflow; its first ingest is a ~48 GB download, so it runs once by hand from the CLI (see Source notes).

- `--batch-size N` sets the batch size: records for TinyStories, categories for Quick, Draw! (defaults in `configs/sources.yaml`).
- `--data-uri <folder>` writes somewhere else, such as a local folder for testing.

## Two kinds of source

- **Incremental** (TinyStories, Quick, Draw!): each `run` fetches the next batch and continues where the last one stopped (position in `metadata/state/<source>.json`). The dataset is all batches together.
- **Snapshot** (CLEAR, sight words, Kuperman, StoryWeaver, African Storybook): the source is a fixed file or repo. `run` downloads it and makes a new batch only if the file changed, otherwise it reports "nothing new". The latest batch is the whole dataset.

`read_dataset` handles both.

## Bias report

`primer-data bias-report` slices every dataset for bias with Fairlearn and writes
[`reports/bias/bias_report.md`](../../../reports/bias/bias_report.md) (plus a JSON copy). It only
reads data, so it is safe to run against the bucket. The slices, findings and mitigations
(capped country weights, per-source gender-swap augmentation, genre × era split keys with small
strata pooled, and the Amateur Drawings figures by size, capture, page shape and pose) are in
`bias.py`, and every verdict in the report is derived from the numbers.

- **Versioned.** `--version <tag>` reads a frozen version, and the committed report uses one
  (`v1.1`). The freeze DAG writes each new version's report to `metadata/reports/bias/<tag>/`;
  commit it to `reports/bias/` with the DVC pointers. The pipeline DAG's `bias_report` task also
  writes one for every run that passes `check_data`, of the live data, to
  `metadata/reports/bias/runs/<run_id>/`.
- **The country cap** is the one drawing training applies, read from `max_country_share` in
  `src/primer/drawing/configs/drawing_train_candidate.yaml`, so the two can't drift apart. A test
  fails if the committed report's static text and the generator's disagree.
- **Applied so far:** only the country cap, in drawing training. The rest wait for a model that
  trains or is evaluated on that data (KAN-80); the report says why for each.

## Versions

`primer-data version v1.2 -m "what changed"` (the next unused tag; `v1.1` is current) freezes everything in `processed/` as a named version:

1. Every file in each dataset is recorded with its exact GCS object generation in `metadata/versions/v1.2.json`. The bucket has object versioning on, so a version reads back identically even if files are later replaced or re-processed. `read_dataset(..., version="v1.2")` reads those exact objects.
2. A `version` run manifest is written per source, so the dashboard shows which version each source is in.
3. DVC pointer files `data/<dataset>.dvc` are refreshed with `dvc import-url --version-aware --no-download`. They record the same object versions **without downloading or copying any data**. Commit them and tag the commit:

```bash
git add data/*.dvc
git commit -m "chore(data): data version v1.2 (KAN-<n>)"
git tag data-v1.2
```

To get a version's files onto a machine that needs local copies (e.g. a training VM): `git checkout data-v1.1 && dvc pull data/drawings.dvc`. This and `read_dataset(..., version=...)` read the bucket, so they need access to the GCP project.

**On a local data root** (`--data-uri .local-data`), `primer-data version` records the files' paths but no generations, and writes no DVC pointers. The version then reads back exactly only while those batch files are kept. This is how someone without bucket access freezes and reads back a version of their own run ([data pipeline reference](../../../docs/data-pipeline.md#6-data-versioning-with-dvc), section 6).

Versions can't be overwritten. Picture-book `image_uri`s point into `raw/`, which is never modified, so they stay valid for every version. Old copies of `metadata/` files are deleted after 30 days; old copies of datasets are kept.

## Bucket layout

```
raw/<source>/<batch_id>/           original data, never modified, plus _batch.json
processed/<dataset>/source=<source>/batch=<batch_id>.parquet
                                   cleaned data in a standard schema (schemas.py)
metadata/runs/<run_id>.json        one manifest per stage run (read by the dashboard)
metadata/state/<source>.json       where the next ingest continues / last snapshot hash
metadata/versions/<tag>.json       a frozen dataset version: every file and its GCS generation
metadata/profiles/<dataset>/<run_id>.json   statistics per column, one per data check
metadata/anomalies/<run_id>.json   schema errors and drift warnings from a data check
dvc/                               DVC remote, for anything DVC needs to push (e.g. models)
```

Every processed record keeps its `license` and `attribution`.

## Statistics, schema and anomalies

`profiling.py` checks each processed dataset as a whole (the stage checks above look at one batch):

1. **Statistics.** Per column: null fraction; min, max, mean, std and percentiles for numbers;
   length, distinct count and category shares for text. Saved to `metadata/profiles/`.
2. **Schema.** `configs/schemas/<dataset>.json` is the dataset's contract: exact column set,
   minimum row count, maximum null fraction (or "not entirely null" for mostly-null columns),
   numeric ranges, non-empty text and allowed categories. It is inferred from known-good data (`primer-data profile --write-schemas`),
   reviewed, and committed, so a change to the contract shows up in a pull request. A count whose
   range is fixed by what it counts gets that range instead of the observed one (`KNOWN_BOUNDS` in
   `profiling.py`: `n_keypoints` is 0–17, so a hidden joint is not an error).
   **Great Expectations** validates the data against it; any failure is an **error**. So is a
   dataset that had rows and now has none, a dataset with no schema, or a dataset that could not be
   read. The one exception is the top of a numeric range: growing sources (more Quick, Draw!
   categories, a longer book upstream) legitimately exceed what was seen, so that is a warning.
   The schemas are inferred from the shared bucket's full datasets, so on any other data root the
   two checks only that whole dataset can meet are warnings as well: the minimum row count, and the
   null limit of a column only some sources fill (titles, ages of acquisition). A first local run
   of a few sources passes; a column every row must fill is still an error everywhere.
3. **Drift.** The new profile is compared with the previous one. Rows falling by over 5%, nulls up
   by over 5 points, a numeric mean moving by over half a standard deviation (or at all, for a
   column that was constant), mean text length changing by over 30%, category shares moving by
   over 0.15 (total variation), or a column crossing between categorical and open-ended
   (25 distinct values) is a **warning**.

In Airflow, `check_data` runs this after every source: errors fail the run, warnings don't. Both are
sent by email and to Slack (see `alerts.py`, and `PRIMER_ALERT_EMAILS` and `PRIMER_SLACK_WEBHOOK_URL`
in `.env.example`), as is any failed task.

**Long text is never loaded whole** (KAN-91). A text column averaging over 200 characters is read
in batches instead (50,000 rows, though pyarrow may decode a whole row group at once). In `v1.1` that is `stories_text.text`, `readability.text`,
`drawings.strokes`, and `character_drawings.keypoints` and `segmentation`. The stream gives exact statistics: nulls and
min/mean/max length, plus how many values are shorter than the schema allows. Its contract (not
null, not empty) is checked from those statistics; every other column goes through Great
Expectations as before. The profiles are identical and the same checks fail as when checking the whole
table; only the wording of a failure's detail and the order of the anomalies can differ (tested, and on
`v1.1` every regenerated schema came out identical). Measured on all of `v1.1`: peak memory went
from 11.9 GB to 2.8 GB, and time from 83 s to 32 s.

When a source legitimately changes (a new column, a new source value), re-run
`primer-data profile --write-schemas`, review the diff, and commit it with the change.

## Stages

| Stage | What it does |
|---|---|
| `ingest` | Copies the next batch, unchanged, into `raw/` |
| `validate` | Source-specific checks: record counts, required fields, unique IDs, empty or malformed records, value ranges. Any failed check stops the pipeline |
| `preprocess` | Cleans the batch, removes duplicates, and writes Parquet in the dataset's schema |

## Source notes

- **Quick, Draw!** keeps the first 2,000 drawings of each of the 345 categories (50 categories per run), and only drawings the game's model recognized. Rendering strokes to images and augmenting them comes in a later step.
- **CLEAR** keeps all excerpts with a score. One exact duplicate excerpt is dropped.
- **Sight words:** Fry's list contains "hot" twice (#30 and #487). That's in the source, so it's listed under `allowed_duplicates` and the first position is kept. Any other duplicate fails validation.
- **StoryWeaver and African Storybook** come from the Global Storybooks GitHub mirrors ([pb-source](https://github.com/global-asp/pb-source), [asp-source](https://github.com/global-asp/asp-source) and their image banks): English Markdown stories plus medium-size illustrations, streamed from GitHub into the bucket. Each repo is pinned to a commit in `sources.yaml` (`text_ref`, `image_ref`), and a new batch is made only when either pin moves. A ref that names a branch instead is resolved to its latest commit. StoryWeaver here means Pratham Books' StoryWeaver titles as mirrored there (a 2016 snapshot).
  - Pages are matched to images by count: one extra image is the cover; two extra are cover and back cover; equal counts map one to one. Anything else is marked `unaligned` and gets no images rather than wrong ones.
  - Pratham's image bank describes every illustration; those descriptions become `image_caption` (useful for the illustration style model).
  - Neither mirror has reading levels, so `reading_level` is empty until the readability scorer fills it.
- **Kuperman** comes from Brysbaert's 51,715-word file on OSF; only the ~31,000 words with a Kuperman rating are kept.
- **Amateur Drawings** (Meta FAIR) is over 178,000 drawings of human figures with a bounding box, segmentation polygon and 17 joints each (COCO keypoints), published as a ~290 MB annotations file and a ~48 GB gzipped tar of PNGs.
  - A new batch is made only when either file's ETag changes (size and Last-Modified date if the server sends no ETag; with none of them ingest stops rather than download again), which a HEAD request checks without downloading.
  - If validation fails, the batch stays in `raw/` and `run` won't download it again; fix the cause and run `validate` and `preprocess` on it.
  - The archive is streamed image by image into `raw/amateur_drawings/<batch>/amateur_drawings/<x>/<uuid>.png` (the annotations' own paths), with `_files.jsonl.gz` listing each image's size and SHA-256. Rows point at those PNGs through `image_uri`.
  - Meta's PNGs are resized to 512 px on the long side, and the boxes, joints and polygons are in that resized frame, while the annotations' `width`/`height` are the uploaded size. So each PNG's real size is read from its header (recorded in `_files.jsonl.gz` at ingest; batches ingested before that read it back from the bucket, ~5 minutes per stage) and becomes `width`/`height`; the uploaded size is kept as `original_width`/`original_height`. Validation checks boxes against the PNG.
  - Validation requires one annotation per image and unique annotation ids (`record_id` comes from them). Preprocessing drops images missing from the archive, files that aren't readable PNGs, empty or malformed bounding boxes, malformed keypoints and byte-identical duplicates, using the same tests as validation, whose limits stop a batch where too many would go. The first batch lost 3 zero-height boxes and 3,182 duplicates, leaving 174,981 rows. The archive also holds 3,966 PNGs with no annotation; they stay in `raw/` but get no row.
  - Download both files first (`curl -C -` resumes a dropped download) and set `PRIMER_AMATEUR_DRAWINGS_DIR` to their folder; the source then reads them from there instead of the network, so a failed upload doesn't mean downloading 48 GB again. Steps: [`docs/runbooks/full-ingest.md`](../../../docs/runbooks/full-ingest.md).

## Adding a source

1. Add an `ingest:` block for the source in `configs/sources.yaml`.
2. Create `sources/<source>.py` with a `Source` subclass implementing `ingest`, `validate`, and `preprocess`. Use `tinystories.py` as the incremental template, or `clear_corpus.py` for a snapshot file.
3. Register it in `sources/__init__.py`.
4. Add tests under `tests/data/` that use a fake fetcher and a temporary local store. Tests never touch GCS.
