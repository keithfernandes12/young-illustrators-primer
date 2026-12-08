"""One structured log line per story request, and the request features drift is measured on.

Cloud Run turns a JSON line on stdout into a `jsonPayload` in Cloud Logging, which is what the
log-based metrics in `deploy/monitoring/` count and what `drift.py` reads back. So this module is the
contract between serving, monitoring and drift: `request_features` is the *same* function for live
requests and for the validation requests, which is what makes the comparison like for like.

**What is never logged (COPPA, AGENTS.md):** the prompt, the target words themselves, the character
name, the setting, and any story text. Only counts, lengths, booleans, outcome codes and the
guardrail's category names (never the matched word -- `guardrails.py` already reports categories).
"""

from __future__ import annotations

import json
from typing import Any

from primer.story.checks import check_story, missing_target_words
from primer.story.interface import StoryRequest
from primer.story.presets import mode_for
from primer.story.writer import WriteReport

EVENT = "story_request"

#: Numeric request features: the drift check compares these between live and validation requests.
NUMERIC_FEATURES = ("age", "n_target_words", "mean_target_word_len", "reading_level_target")
#: Categorical request features.
CATEGORICAL_FEATURES = ("has_character_name", "has_setting")
FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES


def request_features(request: StoryRequest) -> dict[str, Any]:
    """Features of a request that carry no child text: counts, lengths and presence flags."""
    words = request.target_words
    return {
        "age": request.age,
        "n_target_words": len(words),
        "mean_target_word_len": round(sum(len(w) for w in words) / len(words), 3) if words else 0.0,
        "reading_level_target": request.reading_level,
        "has_character_name": bool(request.character_name),
        "has_setting": bool(request.setting),
    }


def outcome_fields(request: StoryRequest, report: WriteReport) -> dict[str, Any]:
    """What happened: the numbers `evaluate.py` computes, for one request.

    `target_word_inclusion` follows evaluate's rule: a request that returned no story scores zero
    words, whatever its drafts contained, because nothing reached the child.
    """
    outcomes = [a.outcome for a in report.attempts]
    wanted = len(request.target_words)
    story = report.story
    found = wanted - len(missing_target_words(story, request.target_words)) if story else 0
    fields: dict[str, Any] = {
        "status": "ok" if story else "generation_failed",
        "attempts": len(outcomes),
        "retries": max(len(outcomes) - 1, 0),
        "outcomes": outcomes,
        "first_attempt_valid_json": bool(outcomes) and outcomes[0] != "invalid_json",
        "valid_json": any(o != "invalid_json" for o in outcomes),
        "safety_flagged": "unsafe" in outcomes,
        "safety_categories": sorted({a.detail for a in report.attempts if a.outcome == "unsafe"}),
        "target_words_included": found,
        "target_word_inclusion": round(found / wanted, 4) if wanted else None,
        "n_pages": len(story.pages) if story else 0,
        "fk_grade": None,
        "fk_within1": None,
    }
    if story is not None:
        check = check_story(story, request.target_words, mode_for(request.age, request.age_mode))
        fields["fk_grade"] = check.level
        if request.reading_level is not None:
            fields["fk_within1"] = abs(check.level - request.reading_level) <= 1.0
    return fields


def request_record(
    *,
    request_id: str,
    request: StoryRequest,
    report: WriteReport | None,
    latency_s: float,
    serving: dict[str, Any],
    error: str | None = None,
    refused_category: str | None = None,
) -> dict[str, Any]:
    """The log line for one request. `report` is None when the writer raised (`error` says what) or the
    request was refused before generation (`refused_category`: the avoid-list category, never the word)."""
    record: dict[str, Any] = {
        "message": EVENT,
        "event": EVENT,
        "request_id": request_id,
        **serving,
        **request_features(request),
        "latency_s": round(latency_s, 3),
    }
    if refused_category is not None:
        record.update(
            {"status": "refused_input", "refused_category": refused_category, "severity": "WARNING"}
        )
    elif report is not None:
        record.update(outcome_fields(request, report))
        record["severity"] = "INFO" if report.ok else "WARNING"
    else:
        record.update({"status": "error", "error": error or "unknown", "severity": "ERROR"})
    return record


def to_line(record: dict[str, Any]) -> str:
    """One line of JSON, which Cloud Logging parses into `jsonPayload`."""
    return json.dumps(record, sort_keys=True, default=str)
