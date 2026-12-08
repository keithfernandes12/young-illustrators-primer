# Pipeline run timings and the Gantt charts

Four real runs of `primer_data_pipeline` on the local Docker Airflow stack (Airflow 3.3, LocalExecutor) on 2026-12-07. Each had the default trigger parameters: all seven sources, `quickdraw_categories=5`, `tinystories_batch_size=2000`. The charts are drawn from Airflow's own task-instance times. Each run's export is in [`runs/`](runs/), trimmed to the fields the chart uses. Redraw a chart with:

```bash
primer-data gantt reports/pipeline/runs/fresh_run.json --svg fresh_run.svg --md fresh_run.md
```

Export a new run from a running stack with `GET /api/v2/dags/primer_data_pipeline/dagRuns/<run id>/taskInstances?limit=100`. Airflow's UI shows the same Gantt under the run's **Gantt** tab.

| Run | Wall time | All tasks added up | Slowest source group | Chart, table |
|---|---|---|---|---|
| Fresh data folder: every source ingests | **1 min 38 s** | 4 min 27 s | `storyweaver`, 1 min 29 s | [svg](fresh_run.svg), [md](fresh_run.md) |
| Re-run: the snapshot repos are unchanged | **21.8 s** | 38.3 s | `quickdraw`, 16.1 s | [svg](rerun_unchanged.svg), [md](rerun_unchanged.md) |
| Experiment 1: images file by file | 2 min 00 s | 5 min 32 s | `storyweaver`, 1 min 51 s | [svg](per_file_attempt_1.svg), [md](per_file_attempt_1.md) |
| Experiment 2: files only where most of the archive is unwanted | 1 min 36 s | 4 min 59 s | `storyweaver`, 1 min 27 s | [svg](per_file_attempt_2.svg), [md](per_file_attempt_2.md) |

## Fresh run: the bottleneck

![Fresh run Gantt](fresh_run.svg)

- **Parallel groups.** The seven source groups overlap, so the run takes 1 min 38 s where one chain of the same tasks would take 4 min 27 s.
- **The critical path is the slowest source group, then the final tasks.** `primer-data gantt` names the source group with the longest span and how long the run went on after it: StoryWeaver's 1 min 29 s, then 9.1 s of `summarize` and `check_data`. It reads no dependency edges, which is right for this DAG: the source groups are independent chains, and the final tasks wait for all of them.
- **The bottleneck is `storyweaver.ingest`, at 1 min 15 s of that group's 1 min 29 s.** Its log shows where the time goes:
  - The story text arrives in 3.6 s.
  - The image bank is streamed as one archive from GitHub. It is 702 MB, of which 535 MB is `large/` images the pipeline discards.
  - The first 200 wanted images are uploaded 38 s after the stream starts. Those 38 s go on passing over `large/`.
- **The next longest is `african_storybook.ingest`, at 54 s.** Its archive holds only the images it keeps (151 MB), and arrives at about 3 MB/s.
- **Both are network-bound.** They wait on GitHub's download speed, not on the pipeline's code.

## Re-run: the snapshot skip

![Re-run Gantt](rerun_unchanged.svg)

The five snapshot sources skip their whole group when their source is unchanged. The two picture-book sources compare their repos' commits with the last snapshot's (in these runs each repo's latest commit, looked up through the GitHub API; `sources.yaml` now pins both commits, so the check needs no API call); CLEAR, sight words and Kuperman AoA download their file and compare it with the last snapshot. Each skip takes 1 to 3.3 s. Only the incremental sources fetch something new: TinyStories its next 2,000 rows, and QuickDraw its next 5 categories. The run drops from 1 min 38 s to **21.8 s**, and QuickDraw becomes the slowest group (16.1 s, its ingest 12.9 s). This is the pipeline's usual case: a picture-book repo changes rarely, and only then is its download paid.

## The experiment: fetching only the wanted images (dropped)

The fresh run suggested downloading only `medium/` and `metadata/` file by file, using the image repo's file list from the GitHub API, instead of streaming the whole archive. Two attempts were measured, then the change was dropped. It is not in the code.

1. **Every image as its own file, 16 at a time.**
   - The run got slower: 2 min 00 s.
   - Both picture-book ingests took 96 s, at about 53 files a second each.
   - `urllib`'s `urlopen` opens a new connection and TLS handshake per file. A benchmark on the same machine measured 58 files/s that way, and 137 files/s with one kept-alive connection per worker.
   - 32 workers were no faster than 16: `raw.githubusercontent.com` gave this machine about 4 MB/s in total. African Storybook, which discards nothing, now shared that cap with StoryWeaver, where before its archive came from another host.
2. **Kept-alive connections, and files only when the wanted files are under half the archive's bytes.**
   - StoryWeaver's wanted files are 22 % of its archive, so it fetched files. African Storybook streamed its archive.
   - StoryWeaver's image phase fell from 64 s to 49 s, and its ingest from 1 min 15 s to 1 min 10 s.
   - The run as a whole stayed at 1 min 36 s. The network was slower during this run: TinyStories' download, which was not changed, took 13.4 s against 8.1 s.

The deciding measurement ran outside Airflow, as a one-off script that is not in the repo; only its results are recorded here. The two attempts above are committed runs, but these numbers can't be re-derived from the repo. StoryWeaver's 4,322 wanted images were fetched both ways, back to back (A B B A), on the same machine:

| Way | First | Second |
|---|---|---|
| Stream the whole 702 MB archive | 33.1 s | 31.5 s |
| Fetch the 167 MB of wanted files | 30.0 s | 9.7 s |

The files are only 3× faster when GitHub's CDN already has them cached; it keeps raw files for 5 minutes. A picture-book source only downloads when its repo has a new commit, and every file URL contains the commit, so in real use the files are not cached. They then come in about the same time as the archive. Fetching files saves 535 MB of download per StoryWeaver ingest, but not time, so it did not earn its added code (a thread pool, retries, a fallback, a size rule).

## Other things the charts show

- **Task start-up.** Every task spends 5 to 7 s between Airflow starting it and its first line of work. Part of that is importing the DAG file, about 2 s, most of it pandas. A three-task source chain therefore carries about 17 s of start-up. Importing lazily would not help: every task loads pandas when it runs anyway.
- **Run-to-run noise.** The same tasks vary by several seconds between runs (TinyStories' download from 8 to 13 s) with the network. Compare runs taken close together, and read a few seconds' difference as noise.
