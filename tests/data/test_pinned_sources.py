"""Every upstream source is read at a fixed revision, so two runs ingest the same files.

A branch name (`main`, `master`) or a dataset with no revision lets an upstream push change what a
fresh run downloads, with nothing in this repo changing. Moving a pin is a reviewed change to
configs/sources.yaml. Quick, Draw! (a static Google bucket) and Amateur Drawings (keyed to the
files' ETags) have no revision to pin; they are listed here so a new source has to be classified.
"""

import re
import sys
import types

import pytest

from primer.data.config import DEFAULT_SOURCES_FILE, SourceConfig, load_sources
from primer.data.manifest import StageRun
from primer.data.sources.storybooks import StoryWeaver
from primer.data.sources.tinystories import TinyStories

SHA = re.compile(r"[0-9a-f]{40}")
CONFIGS = load_sources(DEFAULT_SOURCES_FILE)
NO_REVISION_UPSTREAM = {"quickdraw", "amateur_drawings"}


def _raw_github_urls():
    return [(key, url) for key, cfg in CONFIGS.items() for url in cfg.ingest.values()
            if isinstance(url, str) and "raw.githubusercontent.com/" in url]


def test_raw_github_urls_name_a_commit_not_a_branch():
    urls = _raw_github_urls()
    assert {key for key, _ in urls} == {"clear_corpus", "sight_words"}
    for key, url in urls:
        ref = url.split("raw.githubusercontent.com/", 1)[1].split("/")[2]   # owner/repo/<ref>/path
        assert SHA.fullmatch(ref), f"{key} reads {url} at {ref!r}; pin a full commit SHA"


@pytest.mark.parametrize("key", ["storyweaver", "african_storybook"])
def test_both_storybook_repos_are_pinned_to_a_commit(key):
    ingest = CONFIGS[key].ingest
    assert "branch" not in ingest, f"{key} follows a branch; pin text_ref and image_ref instead"
    for ref in ("text_ref", "image_ref"):
        assert SHA.fullmatch(ingest.get(ref, "")), f"{key}.{ref} must be a full commit SHA"


def test_tinystories_and_kuperman_name_a_revision():
    assert SHA.fullmatch(CONFIGS["tinystories"].ingest.get("hf_revision", ""))
    assert "version=" in CONFIGS["kuperman_aoa"].ingest["url"]                   # an OSF file version


def test_every_source_with_an_upstream_is_classified():
    pinned = {key for key, _ in _raw_github_urls()} | {"storyweaver", "african_storybook",
                                                        "tinystories", "kuperman_aoa"}
    with_ingest = {key for key, cfg in CONFIGS.items() if cfg.ingest}
    assert with_ingest == pinned | NO_REVISION_UPSTREAM, "a new source: pin it, or say why it can't be"


def test_a_pinned_commit_needs_no_github_call_and_a_branch_still_resolves():
    asked = []

    def latest_commit(repo, branch):
        asked.append((repo, branch))
        return "b" * 40

    cfg = SourceConfig(key="storyweaver", name="SW", license="L", attribution="A", ingest={})
    source = StoryWeaver(cfg, store=None, latest_commit=latest_commit, repo_files=lambda *a: iter(()))
    assert source.commit("o/text", "a" * 40) == "a" * 40
    assert asked == []                                                  # a pin costs no API call
    assert source.commit("o/text", "master") == "b" * 40
    assert asked == [("o/text", "master")]


def test_tinystories_streams_the_pinned_hub_revision(monkeypatch):
    calls = []

    class Stream:
        def skip(self, n):
            return self

        def take(self, n):
            return [{"text": "Once upon a time."}]

    def load_dataset(name, **kwargs):
        calls.append((name, kwargs))
        return Stream()

    monkeypatch.setitem(sys.modules, "datasets", types.SimpleNamespace(load_dataset=load_dataset))
    cfg = SourceConfig(key="tinystories", name="T", license="L", attribution="A",
                       ingest=dict(CONFIGS["tinystories"].ingest))
    list(TinyStories(cfg, store=None)._fetch_from_hub(0, 1))
    [(name, kwargs)] = calls
    assert name == "roneneldan/TinyStories"
    assert kwargs["revision"] == CONFIGS["tinystories"].ingest["hf_revision"]


def test_ingest_downloads_the_pinned_commits_and_skips_them_next_run(store):
    """The pins reach the download itself, not only the change check, and cost no API call."""
    text_pin, image_pin = "1" * 40, "2" * 40
    fetched = []

    def latest_commit(repo, branch):
        raise AssertionError(f"asked GitHub for {repo}@{branch}; the pins should be used as they are")

    def repo_files(repo, ref, wanted):
        fetched.append((repo, ref))
        story = b"# A story\n\n##\nOne page.\n\n##\n* License: [CC-BY]\n* Text: W\n* Illustration: I\n"
        files = {"o/text": {f"en/{i:04d}_a-story.md": story for i in range(1, 4)},
                 "o/images": {f"medium/{i:04d}/01.jpg": b"img" for i in range(1, 4)}}[repo]
        return ((p, d) for p, d in files.items() if wanted(p))

    cfg = SourceConfig(key="storyweaver", name="SW", license="L", attribution="A",
                       ingest={"text_repo": "o/text", "image_repo": "o/images", "branch": "master",
                               "text_ref": text_pin, "image_ref": image_pin, "min_stories": 3})
    source = StoryWeaver(cfg, store, latest_commit=latest_commit, repo_files=repo_files)

    assert source.ingest(StageRun(store, "storyweaver", "ingest", "20261207T000000Z")) is True
    assert fetched == [("o/text", text_pin), ("o/images", image_pin)]
    assert store.read_json(source.state_path)["text_sha"] == text_pin

    assert (
        source.ingest(StageRun(store, "storyweaver", "ingest", "20261207T000001Z")) is False
    )  # unchanged pins
    assert len(fetched) == 2
