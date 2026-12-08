### Experiment, attempt 1: images file by file, a new connection each

- **Wall time:** 2 min 00 s; every task's time added up: 5 min 32 s, so the parallel groups saved 3 min 32 s.
- **Slowest source group:** `storyweaver` (1 min 51 s), and the run ended 8.5 s after it; slowest single task `african_storybook.ingest` (1 min 36 s).

| Task | State | Duration |
|---|---|---|
| `african_storybook.ingest` | success | 1 min 36 s |
| `storyweaver.ingest` | success | 1 min 36 s |
| `quickdraw.ingest` | success | 26.5 s |
| `tinystories.ingest` | success | 16.5 s |
| `kuperman_aoa.validate` | success | 11.2 s |
| `kuperman_aoa.preprocess` | success | 9.9 s |
| `kuperman_aoa.ingest` | success | 8.9 s |
| `check_data` | success | 7.9 s |
| `storyweaver.preprocess` | success | 7.4 s |
| `storyweaver.validate` | success | 7.4 s |
| `african_storybook.preprocess` | success | 6.6 s |
| `clear_corpus.ingest` | success | 6.3 s |
| `african_storybook.validate` | success | 6.2 s |
| `sight_words.ingest` | success | 6.2 s |
| `clear_corpus.preprocess` | success | 4.8 s |
| `clear_corpus.validate` | success | 3.1 s |
| `tinystories.validate` | success | 2.2 s |
| `quickdraw.validate` | success | 2.0 s |
| `quickdraw.preprocess` | success | 1.9 s |
| `sight_words.preprocess` | success | 1.6 s |
| `tinystories.preprocess` | success | 1.6 s |
| `sight_words.validate` | success | 0.9 s |
| `summarize` | success | 0.8 s |
