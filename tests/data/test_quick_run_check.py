"""The documented quick first runs must pass ``check_data`` against the committed schemas.

The committed schemas are inferred from the shared bucket's full datasets (about 1.8M stories, every
source). A first run on a local data root holds a few hundred rows from some of the sources, so the
row floor, and null limits that hold only when every source has filled its columns, can't be met
there. Those are warnings on a local data root; every check that each row must pass is still an
error. Each source here runs its real ingest, validate and preprocess, with its real license and
attribution from ``configs/sources.yaml``; only the downloads are fakes.
"""

import dataclasses
import io

import pandas as pd
import pytest

from primer.data import pipeline, profiling
from primer.data.config import load_sources
from primer.data.sources import word_lists
from primer.data.sources.clear_corpus import ClearCorpus
from primer.data.sources.tinystories import TinyStories
from primer.data.sources.word_lists import KupermanAoA, SightWords
from primer.data.storage import Store

ROW_FLOOR = "expect_table_row_count_to_be_between"
NOT_NULL = "expect_column_values_to_not_be_null"


def xlsx_bytes(df, sheet="Data"):
    buf = io.BytesIO()
    df.to_excel(buf, sheet_name=sheet, index=False)
    return buf.getvalue()


def _config(key, **ingest):
    """The real source config, with only the batch-size thresholds a few fake rows can't meet lowered."""
    cfg = load_sources()[key]
    return dataclasses.replace(cfg, ingest={**cfg.ingest, **ingest})


def _tinystories(store):
    stories = [{"text": f"Story {i}: once upon a time a small cat named Tom found a red ball "
                        f"in the garden and played with it all day long until the sun went down."}
               for i in range(60)]
    return TinyStories(_config("tinystories"), store, fetch=lambda offset, limit: stories[offset:offset + limit])


def _clear(store):
    n = 12
    frame = pd.DataFrame({
        "ID": range(100, 100 + n),
        "Title": [f"Story {i}" for i in range(n)],
        "Author": "Someone",
        "Excerpt": [f"Excerpt {i}. " + "The children walked to the river and watched the boats. " * 12
                    for i in range(n)],
        "BT_easiness": [-1.0 + i * 0.1 for i in range(n)],
        "s.e.": 0.45,
        "Flesch-Kincaid-Grade-Level": 5.5,
        "Lexile Band": ["900", "1100", "700", "500"] * (n // 4),
        "Categ": ["Lit", "Info"] * (n // 2),
        "Pub Year": [1900.0 + i for i in range(n)],
        "License": ["CC BY 4.0", None] * (n // 2),
    })
    payload = xlsx_bytes(frame)
    return ClearCorpus(_config("clear_corpus", min_records=3), store, download=lambda url: payload)


def _sight_words(store, monkeypatch):
    dolch = [f"d{i}" for i in range(220)]
    fry = ["hot"] + [f"f{i}" for i in range(998)] + ["hot"]   # the real list's one known duplicate
    files = {"dolch": dolch, "fry": fry}
    monkeypatch.setattr(word_lists, "read_rda_words", lambda data, name: files[data.decode()])
    cfg = _config("sight_words")
    urls = {cfg.ingest["dolch_url"]: b"dolch", cfg.ingest["fry_url"]: b"fry"}
    return SightWords(cfg, store, download=urls.__getitem__)


def _kuperman(store):
    n = 40
    frame = pd.DataFrame({
        "Word": [f"word{i}" for i in range(n)],
        "AoA_Kup": [2.0 + i * 0.25 for i in range(n)],
        "Perc_known": [1.0, 0.9, 0.8, 0.7] * (n // 4),
        "Freq_pm": [10.0 + i for i in range(n)],
        "Dom_PoS_SUBTLEX": ["Noun", "Verb"] * (n // 2),
        "Nsyll": [1, 2, 3, 2] * (n // 4),
    })
    payload = xlsx_bytes(frame, sheet="Sheet1")
    return KupermanAoA(_config("kuperman_aoa", min_rated=3), store, download=lambda url: payload)


# The quick runs README.md (step 3) and dags/README.md suggest, and the datasets they fill.
QUICK_RUNS = {
    "readme": (("clear_corpus", "sight_words", "kuperman_aoa", "tinystories"),
               ("readability", "word_lists", "stories_text")),
    "dags_readme": (("clear_corpus", "sight_words"), ("readability", "word_lists")),
}


def _run(store, monkeypatch, sources):
    makers = {"tinystories": _tinystories, "clear_corpus": _clear, "kuperman_aoa": _kuperman,
              "sight_words": lambda s: _sight_words(s, monkeypatch)}
    for key in sources:
        assert pipeline.run_all(makers[key](store)) is not None, key


@pytest.mark.parametrize("run", sorted(QUICK_RUNS))
def test_a_quick_first_run_on_a_local_data_root_passes_the_data_check(tmp_path, monkeypatch, run):
    sources, datasets = QUICK_RUNS[run]
    store = Store((tmp_path / "data").as_posix())
    _run(store, monkeypatch, sources)

    report = profiling.check_datasets(store, run_id="quick", save=False, datasets=datasets)

    assert set(report["datasets"]) == set(datasets)
    assert report["errors"] == 0, profiling.format_anomalies(report)
    # The shared dataset's row floor is still reported, as a warning, for every dataset.
    floors = {a["dataset"] for a in report["anomalies"] if a["check"] == ROW_FLOOR}
    assert floors == set(datasets)
    assert all(a["severity"] == "warning" for a in report["anomalies"] if a["check"] == ROW_FLOOR)


def test_the_same_run_checked_as_the_shared_dataset_still_fails(tmp_path, monkeypatch):
    store = Store((tmp_path / "data").as_posix())
    _run(store, monkeypatch, ("sight_words", "tinystories"))

    report = profiling.check_datasets(store, run_id="quick", save=False, shared=True,
                                      datasets=("word_lists", "stories_text"))

    errors = {(a["dataset"], a["check"], a["column"]) for a in report["anomalies"] if a["severity"] == "error"}
    assert ("stories_text", ROW_FLOOR, None) in errors
    assert ("word_lists", ROW_FLOOR, None) in errors
    assert ("stories_text", NOT_NULL, "title") in errors           # TinyStories has no titles
    assert ("word_lists", NOT_NULL, "age_of_acquisition") in errors   # only Kuperman fills it


def test_a_broken_row_is_still_an_error_on_a_local_data_root(tmp_path, monkeypatch):
    store = Store((tmp_path / "data").as_posix())
    _run(store, monkeypatch, ("tinystories",))
    path = store.glob("processed/stories_text/**/*.parquet")[0]
    df = store.read_parquet(path)
    df.loc[0, "language"] = "xx"                                  # not in the allowed set
    df.loc[1, "text_hash"] = None                                 # a column every row must have
    store.write_parquet(path, df)

    report = profiling.check_datasets(store, run_id="quick", save=False, datasets=("stories_text",))

    errors = {(a["check"], a["column"]) for a in report["anomalies"] if a["severity"] == "error"}
    assert ("expect_column_values_to_be_in_set", "language") in errors
    assert (NOT_NULL, "text_hash") in errors


def test_only_the_shared_bucket_is_checked_as_the_shared_dataset(tmp_path):
    assert profiling.is_shared_root("gs://young-illustrators-primer-data") is True
    assert profiling.is_shared_root("gs://young-illustrators-primer-data/") is True
    assert profiling.is_shared_root("gs://someone-elses-bucket") is False
    assert profiling.is_shared_root((tmp_path / "data").as_posix()) is False
