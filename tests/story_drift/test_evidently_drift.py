"""The real Evidently drift check. Runs only in the `story-drift` environment.

Its own folder, not `tests/story/`: evidently needs pandas<3, so it is never installed beside the lock,
and `checks-by-type.yml`'s `[story]` job fails on any test that skips with that extra installed. Run it
where evidently is installed (DEPLOY.md, "Fresh machine"):

    .venv-drift/bin/pytest tests/story_drift
"""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

pytest.importorskip("evidently")

from primer.story.drift import evidently_drift

CFG = yaml.safe_load((Path(__file__).parents[2] / "src/primer/story/configs/story_monitor.yaml").read_text())


def record(age: int, wanted: int) -> dict:
    return {"age": age, "n_target_words": wanted, "mean_target_word_len": 3.0, "reading_level_target": 0.5,
            "has_character_name": False, "has_setting": False}


def test_evidently_flags_a_shift_in_target_word_count(tmp_path):
    reference = [record(age=3 + i % 3, wanted=2 + i % 2) for i in range(60)]
    current = [record(age=3 + i % 3, wanted=6 + i % 2) for i in range(60)]
    result = evidently_drift(reference, current, CFG["drift"], tmp_path / "report.html")
    assert result["columns"]["n_target_words"]["drifted"] is True
    assert result["columns"]["age"]["drifted"] is False
    assert (tmp_path / "report.html").exists()
