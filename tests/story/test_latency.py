"""The latency tool's arithmetic and its --url path, with urlopen faked: no network, no gcloud."""

from __future__ import annotations

import io
import json
import urllib.error
import urllib.request

from test_grid import REQUESTS

from primer.story.latency import measure_url, summary


def test_summary_reports_mean_median_and_max():
    assert summary([3.0, 1.0, 2.0]) == {"n": 3, "mean_s": 2.0, "median_s": 2.0, "max_s": 3.0}


class Reply(io.BytesIO):
    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


def test_url_mode_times_200s_and_422s_and_sends_the_token(monkeypatch):
    seen = []

    def fake_urlopen(req, timeout):
        seen.append((req.full_url, req.get_header("Authorization")))
        if req.full_url.endswith("/health"):
            return Reply(json.dumps({"model": "m", "model_revision": "r", "label": "demo", "max_attempts": 3}).encode())
        if len(seen) == 1:
            return Reply(json.dumps({"status": "ok", "latency_s": 4.0}).encode())
        body = io.BytesIO(json.dumps({"status": "generation_failed", "latency_s": 9.0}).encode())
        raise urllib.error.HTTPError(req.full_url, 422, "no story", {}, body)

    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)
    result = measure_url("https://svc.example/", REQUESTS[:2], token="T")
    assert result["statuses"] == ["ok", "generation_failed"] and result["success"] == 1
    assert result["per_story_served"]["max_s"] == 9.0 and result["served"]["model"] == "m"
    assert seen[0] == ("https://svc.example/story", "Bearer T")
