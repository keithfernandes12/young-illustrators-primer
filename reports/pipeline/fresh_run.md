### Fresh data folder: every source ingests

- **Wall time:** 1 min 38 s; every task's time added up: 4 min 27 s, so the parallel groups saved 2 min 49 s.
- **Slowest source group:** `storyweaver` (1 min 29 s), and the run ended 9.1 s after it; slowest single task `storyweaver.ingest` (1 min 15 s).

| Task | State | Duration |
|---|---|---|
| `storyweaver.ingest` | success | 1 min 15 s |
| `african_storybook.ingest` | success | 53.8 s |
| `quickdraw.ingest` | success | 22.6 s |
| `tinystories.ingest` | success | 13.8 s |
| `kuperman_aoa.validate` | success | 11.8 s |
| `kuperman_aoa.preprocess` | success | 10.8 s |
| `check_data` | success | 8.9 s |
| `african_storybook.preprocess` | success | 8.4 s |
| `kuperman_aoa.ingest` | success | 8.3 s |
| `african_storybook.validate` | success | 7.7 s |
| `storyweaver.preprocess` | success | 6.8 s |
| `storyweaver.validate` | success | 6.7 s |
| `clear_corpus.ingest` | success | 6.6 s |
| `sight_words.ingest` | success | 6.1 s |
| `clear_corpus.preprocess` | success | 5.1 s |
| `clear_corpus.validate` | success | 4.2 s |
| `quickdraw.preprocess` | success | 2.4 s |
| `tinystories.preprocess` | success | 1.7 s |
| `quickdraw.validate` | success | 1.7 s |
| `tinystories.validate` | success | 1.7 s |
| `sight_words.preprocess` | success | 1.5 s |
| `sight_words.validate` | success | 1.3 s |
| `summarize` | success | 0.8 s |
