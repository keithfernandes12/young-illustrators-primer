### Re-run: the snapshot repos are unchanged

- **Wall time:** 21.8 s; every task's time added up: 38.3 s, so the parallel groups saved 16.5 s.
- **Slowest source group:** `quickdraw` (16.1 s), and the run ended 5.7 s after it; slowest single task `quickdraw.ingest` (12.9 s).

| Task | State | Duration |
|---|---|---|
| `quickdraw.ingest` | success | 12.9 s |
| `tinystories.ingest` | success | 5.7 s |
| `check_data` | success | 5.7 s |
| `kuperman_aoa.ingest` | skipped | 3.3 s |
| `storyweaver.ingest` | skipped | 1.9 s |
| `african_storybook.ingest` | skipped | 1.6 s |
| `sight_words.ingest` | skipped | 1.3 s |
| `clear_corpus.ingest` | skipped | 1.3 s |
| `quickdraw.preprocess` | success | 1.2 s |
| `tinystories.preprocess` | success | 1.1 s |
| `quickdraw.validate` | success | 0.9 s |
| `summarize` | success | 0.7 s |
| `tinystories.validate` | success | 0.7 s |
| `african_storybook.validate` | skipped | 0.0 s |
| `clear_corpus.validate` | skipped | 0.0 s |
| `sight_words.validate` | skipped | 0.0 s |
| `african_storybook.preprocess` | skipped | 0.0 s |
| `clear_corpus.preprocess` | skipped | 0.0 s |
| `sight_words.preprocess` | skipped | 0.0 s |
| `storyweaver.validate` | skipped | 0.0 s |
| `kuperman_aoa.validate` | skipped | 0.0 s |
| `storyweaver.preprocess` | skipped | 0.0 s |
| `kuperman_aoa.preprocess` | skipped | 0.0 s |
