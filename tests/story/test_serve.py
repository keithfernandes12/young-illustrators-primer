"""`yip-story`'s HTTP contract, with a scripted model: no weights, no network."""

from __future__ import annotations

import json

import pytest
from story_fakes import GOOD_PAGES, ScriptedBackend, story_json

from primer.story.serve import load_serve_config
from primer.story.writer import LLMStoryWriter

fastapi = pytest.importorskip("fastapi")
from fastapi.testclient import TestClient  # noqa: E402

from primer.story.serve import create_app  # noqa: E402


def client(*replies: str) -> tuple[TestClient, list[str]]:
    lines: list[str] = []
    ticks = iter(range(100))
    app = create_app(
        config=load_serve_config(env={}),
        writer_factory=lambda cfg: LLMStoryWriter(backend=ScriptedBackend(replies), max_attempts=3),
        log=lines.append,
        clock=lambda: float(next(ticks)),
    )
    return TestClient(app), lines


def test_health_reports_the_model_and_the_demo_label():
    c, _ = client(story_json(GOOD_PAGES))
    with c:
        for path in ("/health", "/healthz"):
            body = c.get(path).json()
            assert body["status"] == "ok" and body["gate_passing"] is False
            assert body["label"] == "best available, demo only, not gate-passing"
            assert body["model_revision"] == "989aa7980e4cf806f80c7fef2b1adb7bc71aa306"


def test_a_story_is_returned_and_logged_once():
    c, lines = client(story_json(GOOD_PAGES))
    with c:
        r = c.post("/story", json={"age": 4, "target_words": ["ball", "cat"], "character_name": "Zip"})
    assert r.status_code == 200 and r.json()["story"]["pages"] == list(GOOD_PAGES)
    assert len(lines) == 1
    rec = json.loads(lines[0])
    assert rec["status"] == "ok" and rec["latency_s"] == 1.0 and "Zip" not in lines[0]


def test_no_valid_story_is_a_422_with_outcomes_and_no_text():
    c, lines = client("not json")
    with c:
        r = c.post("/story", json={"age": 4, "target_words": ["ball"]})
    assert r.status_code == 422 and r.json()["status"] == "generation_failed"
    assert [a["outcome"] for a in r.json()["attempts"]] == ["invalid_json"] * 3
    assert json.loads(lines[0])["retries"] == 2


def test_ages_outside_learn_to_read_are_refused_by_validation():
    c, lines = client(story_json(GOOD_PAGES))
    with c:
        assert c.post("/story", json={"age": 7, "target_words": ["ball"]}).status_code == 422
    assert lines == []


def test_a_writer_crash_is_a_500_logged_without_its_message():
    class Boom:
        def generate(self, messages, settings):
            raise RuntimeError("the prompt was: Zip the dragon")

    lines: list[str] = []
    app = create_app(config=load_serve_config(env={}), log=lines.append,
                     writer_factory=lambda cfg: LLMStoryWriter(backend=Boom()))
    with TestClient(app) as c:
        r = c.post("/story", json={"age": 4, "target_words": ["ball"]})
    assert r.status_code == 500
    # The demo label is on failures too, like the 200 and 422 bodies; the message never is.
    assert r.json()["label"] == "best available, demo only, not gate-passing" and "Zip" not in r.text
    assert json.loads(lines[0])["error"] == "RuntimeError" and "Zip" not in lines[0]


@pytest.mark.parametrize("field", [
    {"prompt": "a story where they fight"},
    {"character_name": "Kill"},
    {"setting": "a battle field"},
    {"target_words": ["cat", "bomb"]},
])
def test_avoid_list_words_in_any_request_field_are_refused_before_the_model_runs(field):
    """Rutvij's #104-F6: /story bypasses build_book, so its own input check is the only one."""
    class Untouchable:
        def generate(self, messages, settings):
            raise AssertionError("the model must not see a refused request")

    lines: list[str] = []
    app = create_app(config=load_serve_config(env={}), log=lines.append,
                     writer_factory=lambda cfg: LLMStoryWriter(backend=Untouchable()))
    with TestClient(app) as c:
        r = c.post("/story", json={"age": 4, **field})
    assert r.status_code == 422 and r.json()["status"] == "refused_input"
    assert r.json()["category"] == "violence" and "demo only" in r.json()["label"]
    line = json.loads(lines[0])
    assert line["status"] == "refused_input" and line["refused_category"] == "violence"
    # Neither the body nor the log repeats what was asked.
    for word in ("fight", "Kill", "battle", "bomb"):
        assert word not in r.text and word not in lines[0]


def test_a_clean_request_still_reaches_the_model():
    c, _ = client(story_json(GOOD_PAGES))
    with c:
        assert (
            c.post("/story", json={"age": 4, "character_name": "Zip", "setting": "the garden"}).status_code
            == 200
        )
