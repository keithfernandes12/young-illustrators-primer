# Airflow DAGs

The data pipeline runs on Apache Airflow 3.3 in Docker Compose. The DAGs only wire tasks together;
every task calls a function in [`src/primer/data/orchestration.py`](../src/primer/data/orchestration.py),
which is tested without Airflow (`tests/data/test_orchestration.py`).

## DAGs

### `primer_data_pipeline`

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

- The seven source groups run **in parallel**; inside a group the stages run in order.
- Amateur Drawings is not in the DAG: its first ingest is a ~48 GB download, so it runs once from
  the CLI (`primer-data run amateur_drawings`, see the
  [data README](../src/primer/data/README.md#source-notes)). `check_data` still validates its
  `character_drawings` dataset.
- **ingest** fetches the next batch into `raw/`. When a source has nothing new (an unchanged
  snapshot, or an incremental source that is fully ingested) the task is **skipped**, and so are the
  rest of that source's tasks. Downloads retry 3 times with exponential backoff.
- **validate** runs the source's checks. A failed check **fails** the task (no retry: the data won't
  change), so bad data never reaches `processed/`.
- **preprocess** writes the cleaned batch to `processed/` in the dataset's schema.
- **summarize** always runs once every source has finished. It records each source's outcome
  (`success`, `skipped`, or `failed` with the stage) and row counts per dataset and source in
  `metadata/reports/<run_id>.json`, then **fails the run** if any source failed, naming which ones.
  So a partial run is red but still leaves a report of what landed.
- **check_data** also runs once every source has finished. It profiles each processed dataset,
  validates it against `configs/schemas/<dataset>.json` with Great Expectations, and compares it
  with the previous profile. Schema **errors fail the run**; drift is a warning. Outside the
  shared bucket (`.local-data/`, say), the schema's row floor and its null limits for columns only
  some sources fill are warnings too, since only the bucket's full datasets can meet them. Results go to
  `metadata/profiles/` and `metadata/anomalies/` (see the [data README](../src/primer/data/README.md#statistics-schema-and-anomalies)).
  Long text columns (stories, strokes) are streamed for their statistics rather than loaded. In the
  running stack against the bucket, checking all of `v1.1` (about 2.65M rows) took the **scheduler
  container**, where the task runs, **to a peak of about 3.4 GB**, sampled every ~3 s. The other
  three containers (DAG processor, API server, postgres) use about 0.6 GB together when idle, which
  they are during the check, so **the whole stack peaks at about 4 GB**. The check took about
  2 minutes, most of it reading from GCS. That was run `manual__2026-11-16T01:05:43.903473+00:00`,
  with Docker at 7.6 GB. On a laptop against a local copy, the check alone peaks at 2.8 GB and takes
  32 s. Before KAN-91 it needed 11.9 GB, and the same task was killed (exit 137).
- **bias_report** runs once `check_data` passes. It slices the processed data for bias
  (`primer.data.bias`) and writes `metadata/reports/bias/runs/<run_id>/bias_report.{md,json}`.
  It reads the live data, so it is the run's record, not the committed report.
- **freeze_requested → freeze_version** freeze the result as a dataset version when the run has a
  `freeze_tag`. Only a clean run freezes: `freeze_requested` waits for `summarize` (every source
  succeeded) and `bias_report` (the data checks passed), then skips `freeze_version` when there is
  no tag, so the run still succeeds. `freeze_version` triggers `primer_freeze_version` with the tag
  and message and doesn't wait for it; that DAG alerts on its own failures (an existing tag, say).
- **Alerts:** any failed task sends the task, run and error (schema errors included) by email to
  `PRIMER_ALERT_EMAILS` and to the Slack channel behind `PRIMER_SLACK_WEBHOOK_URL`; drift warnings
  are sent by `check_data`. When `summarize` fails because a
  source did, it only logs, since that source task has already sent its alert; when it fails on its
  own (a store write, an unreadable file), it alerts like any other task. Each channel is off until
  set in `.env`, and one failing never stops the other.
- `max_active_runs=1`: incremental sources keep a position, so two runs at once would race on it.

Trigger parameters (the **Trigger** form in the UI):

| Param | Default | Meaning |
|---|---|---|
| `sources` | all seven | Run only these; the rest are skipped |
| `tinystories_batch_size` | 2000 | Stories fetched per run |
| `quickdraw_categories` | 5 | Quick, Draw! categories fetched per run (of 345, up to 2,000 drawings each) |
| `freeze_tag` | empty | Freeze the result as this version (e.g. `v1.2`) after a clean run; empty freezes nothing |
| `freeze_message` | empty | What the frozen version contains |

### `primer_freeze_version`

Freezes the current processed data as a named version (`tag`, the next unused one, e.g. `v1.2`) in
`metadata/versions/<tag>.json`, then `bias_report` writes that version's bias report to
`metadata/reports/bias/<tag>/`. Trigger it by hand, or give `primer_data_pipeline` a `freeze_tag`
and it is triggered after a clean run. Airflow has no git clone, so afterwards a person refreshes
the DVC pointer files and the committed bias report, and tags the commit:

```bash
primer-data dvc-pointers
primer-data bias-report --version v1.2
git add data/*.dvc reports/bias && git commit -m "chore(data): data version v1.2 (KAN-<n>)"
git tag data-v1.2
```

## Run it

Needs [Docker Desktop](https://docs.docker.com/get-docker/) (or Docker Engine with Compose v2.24+)
and about 4 GB of memory for Docker in local mode (`.local-data/`, small data). Against the full
bucket, give Docker **about 6 GB**: with `check_data` running on all of `v1.1`, the whole stack
peaks at about 4 GB (see `check_data` above), and the rest is headroom. That is not every machine's
default: Docker Desktop on Windows (WSL 2) gives Docker half the machine's RAM unless `.wslconfig`
says otherwise, so an 8 GB laptop gets about 4 GB. Check with `docker info --format "{{.MemTotal}}"`.
From the repo root:

```bash
cp .env.example .env                 # once; on Linux set AIRFLOW_UID to the output of `id -u`
docker compose up airflow-init       # once: builds the image, creates the database and admin user
docker compose up -d                 # start Airflow
```

Open http://localhost:8080 and log in as `airflow` / `airflow`. DAGs start **paused**: unpause
`primer_data_pipeline`, then **Trigger**. Each task's log is in the UI and in `logs/`.

Data goes to **`.local-data/`** in the repo (git-ignored), so no cloud account is needed. The
first full run downloads the two picture-book image banks from GitHub (about 750 MB to stream),
so for a quick check trigger with `sources` set to e.g. `["clear_corpus", "sight_words"]`. It
passes `check_data`, with the bucket-sized row floors reported as warnings.

```bash
docker compose down                  # stop
docker compose down -v               # stop and delete the Airflow database
```

### Against the shared bucket

Team members with access to the `young-illustrators-primer` GCP project can write to
`gs://young-illustrators-primer-data` instead. Run `gcloud auth application-default login` on the
host, set `GCLOUD_CONFIG_DIR` in `.env` (see `.env.example`), then:

```bash
docker compose -f docker-compose.yaml -f docker-compose.gcs.yaml up -d
```

## How it's put together

| File | Role |
|---|---|
| `docker-compose.yaml` | Postgres, API server (UI), scheduler (runs the tasks: LocalExecutor), DAG processor, one-off init |
| `docker-compose.gcs.yaml` | Override: point the scheduler at the bucket and mount your credentials |
| `infra/airflow/Dockerfile` | `apache/airflow:3.3.2-python3.12` plus the `primer` package (editable) |
| `.env.example` | Container user and login, alert email settings; copy to `.env` |

`dags/`, `src/` and `configs/` are mounted into the containers, so edits apply without rebuilding.
Rebuild (`docker compose build`) only after changing dependencies in `pyproject.toml`.

## Tests

`tests/dags/test_dags.py` checks the DAGs load and are wired as above. Airflow doesn't run on
Windows, so the test skips there; run it inside the containers:

```bash
docker compose run --rm airflow-cli bash -c "pip install -q pytest && cd /opt/primer && python -m pytest -q tests/dags"
```
