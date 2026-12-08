"""Measure the story writer's CPU latency, to choose what fits Cloud Run CPU (DEPLOY.md, "Model choice").

    python -m primer.story.latency --threads 4 --requests 5 --out .local-data/story/latency.json
    python -m primer.story.latency --url https://<canary-url> --requests 5 --out
        .local-data/story/latency_cloudrun.json

Runs the first N validation requests through each pinned model on **CPU only**, with torch limited to
`--threads` (Cloud Run's vCPU count), at the serving settings in `story_serve.yaml`, and reports per
request (a whole story, retries included) and per attempt (one generation). Per-attempt time is the
number to compare across machines; per-story time is what a caller waits.

A laptop core is not a Cloud Run vCPU, so the local run ranks the models and bounds the cost. `--url`
measures the deployed service itself: the same requests POSTed to `/story` with the caller's identity
token, timed by the service (`latency_s`) and end to end. That is the number the model choice is made
on; DEPLOY.md records both.

`--log` logs a saved `--url` result to MLflow, the shared server by default (open the IAP tunnel first,
`docs/runbooks/mlflow-server.md`), so the comparison the model choice rests on is logged:

    python -m primer.story.latency --log src/primer/story/deploy/latency_cloudrun_2026-12-06.json \\
        --owner <github-user> --data-version v1.1
"""

from __future__ import annotations

import argparse
import json
import platform
import statistics
import sys
import time
from pathlib import Path
from typing import Any

import yaml

from primer.story.data import read_requests
from primer.story.model import HFChatBackend
from primer.story.serve import load_serve_config, pinned_models
from primer.story.writer import ChatBackend, GenerationSettings, LLMStoryWriter


class TimedBackend:
    """Wraps a backend and records how long each generation took."""

    def __init__(self, inner: ChatBackend) -> None:
        self.inner = inner
        self.times: list[float] = []

    def generate(self, messages: Any, settings: GenerationSettings) -> str:
        start = time.perf_counter()
        reply = self.inner.generate(messages, settings)
        self.times.append(time.perf_counter() - start)
        return reply


def summary(values: list[float]) -> dict[str, float]:
    ordered = sorted(values)
    return {
        "n": len(values),
        "mean_s": round(statistics.fmean(values), 2),
        "median_s": round(statistics.median(values), 2),
        "max_s": round(ordered[-1], 2),
    }


def identity_token() -> str:
    import subprocess

    command = ["gcloud", "auth", "print-identity-token"]
    return subprocess.run(command, capture_output=True, text=True, check=True).stdout.strip()


def measure_url(url: str, requests: list[Any], token: str) -> dict[str, Any]:
    """POST each request to a deployed `/story` and time it (the service's own time and end to end)."""
    import urllib.error
    import urllib.request

    served, wall, statuses = [], [], []
    headers = {"Content-Type": "application/json", "Authorization": f"Bearer {token}"}
    for item in requests:
        r = item.to_request()
        body = json.dumps(
            {
                "age": r.age,
                "target_words": list(r.target_words),
                "reading_level": r.reading_level,
                "character_name": r.character_name,
                "setting": r.setting,
            }
        ).encode()
        req = urllib.request.Request(f"{url.rstrip('/')}/story", data=body, method="POST", headers=headers)
        start = time.perf_counter()
        try:
            with urllib.request.urlopen(req, timeout=900) as resp:
                payload = json.loads(resp.read())
        except urllib.error.HTTPError as exc:  # 422 = no attempt passed the checks: still a timed story
            payload = json.loads(exc.read() or b"{}")
        wall.append(time.perf_counter() - start)
        served.append(float(payload.get("latency_s", 0.0)))
        statuses.append(str(payload.get("status")))
        print(
            f"request {len(wall)}/{len(requests)} {statuses[-1]} served {served[-1]:.1f}s wall "
            f"{wall[-1]:.1f}s",
            flush=True,
        )
    health = urllib.request.Request(f"{url.rstrip('/')}/health", headers=headers)
    with urllib.request.urlopen(health, timeout=60) as resp:
        info = json.loads(resp.read())
    return {
        "url": url,
        "served": {k: info.get(k) for k in ("model", "model_revision", "label", "max_attempts")},
        "per_story_served": summary(served),
        "per_story_wall": summary(wall),
        "success": statuses.count("ok"),
        "statuses": statuses,
    }


def url_run(result: dict[str, Any], owner: str, sha: str, data_version: str,
            request_tags: dict[str, str]) -> tuple[str, dict[str, str], dict[str, Any], dict[str, float]]:
    """A `--url` result as one MLflow run (name, tags, params, metrics), tagged as `model-development`
    section 2 asks, so the model choice made on it is logged rather than remembered."""
    served = result["served"]
    models = pinned_models(Path(__file__).parent / "configs" / "story_grid.yaml")
    spec = models[served["model"]]
    tags = {"stage": "story", "owner": owner, "data_version": data_version, "git_sha": sha,
            "base_model": f"{spec.repo}@{served['model_revision']}", "gate_group": "story",
            "where": "cloud-run", "kind": "latency", "label": str(served["label"]), **request_tags}
    n = int(result["per_story_served"]["n"])
    params = {"model": served["model"], "url": result["url"], "max_attempts": served["max_attempts"],
              "n_requests": n}
    metrics = {f"{part}_{stat}": float(result[part][stat])
               for part in ("per_story_served", "per_story_wall") for stat in ("mean_s", "median_s", "max_s")}
    metrics["success_rate"] = round(int(result["success"]) / n, 4)
    return f"latency-cloudrun-{served['model']}", tags, params, metrics


def log_url_result(path: Path, tracking_uri: str, owner: str, data_version: str, requests_file: Path,
                   logger_for: Any = None) -> str:
    """Log a saved `--url` result to MLflow (the shared server, through the IAP tunnel). Returns the run
    id."""
    from primer.story.grid import MlflowLogger, git_sha, requests_tags

    result = json.loads(path.read_text(encoding="utf-8"))
    raw = yaml.safe_load((Path(__file__).parent / "configs" / "story_grid.yaml").read_text(encoding="utf-8"))
    logger = (logger_for or MlflowLogger)(tracking_uri, str(raw["experiment"]))
    name, tags, params, metrics = url_run(result, owner, git_sha(), data_version,
                                          requests_tags(requests_file, int(result["per_story_served"]["n"])))
    return str(logger.log_run(name, tags, params, metrics, result))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--requests", type=int, default=5)
    parser.add_argument(
        "--requests-file", type=Path, default=Path(".local-data/story/validation_requests.jsonl")
    )
    parser.add_argument("--models", nargs="*", help="default: every pinned model")
    parser.add_argument("--out", type=Path, default=Path(".local-data/story/latency.json"))
    parser.add_argument("--url", help="measure a deployed yip-story (its canary or service URL) instead")
    parser.add_argument("--log", type=Path, help="log a saved --url result to MLflow instead of measuring")
    parser.add_argument(
        "--mlflow-uri",
        default="http://localhost:5000",
        help="with --log: the tracking server (default: the shared one, through the IAP tunnel)",
    )
    parser.add_argument("--owner", help="with --log: GitHub username, for the `owner` tag")
    parser.add_argument("--data-version", help="with --log: the data version the requests were built from")
    args = parser.parse_args(argv)

    if args.log:
        if not (args.owner and args.data_version):
            parser.error("--log needs --owner and --data-version")
        run_id = log_url_result(args.log, args.mlflow_uri, args.owner, args.data_version, args.requests_file)
        print(f"MLFLOW_RUN: {run_id}")
        return 0

    if args.url:
        result = measure_url(args.url, read_requests(args.requests_file)[: args.requests], identity_token())
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
        print(
            json.dumps(
                {k: result[k] for k in ("served", "per_story_served", "per_story_wall", "success")}, indent=2
            )
        )
        return 0

    import torch

    torch.set_num_threads(args.threads)
    cfg = load_serve_config(env={})
    models = pinned_models(Path(__file__).parent / "configs" / "story_grid.yaml")
    requests = read_requests(args.requests_file)[: args.requests]
    report: dict[str, Any] = {
        "threads": args.threads,
        "machine": platform.platform(),
        "processor": platform.processor(),
        "settings": cfg.describe(),
        "models": {},
    }
    for name in args.models or list(models):
        model = HFChatBackend(models[name], device="cpu")
        load_start = time.perf_counter()
        model._load()
        load_s = time.perf_counter() - load_start
        backend = TimedBackend(model)
        writer = LLMStoryWriter(backend=backend, settings=cfg.settings, max_attempts=cfg.max_attempts)
        stories, ok = [], 0
        for item in requests:
            start = time.perf_counter()
            ok += writer.write_with_report(item.to_request()).ok
            stories.append(time.perf_counter() - start)
            print(f"{name}: request {len(stories)}/{len(requests)} {stories[-1]:.1f}s", flush=True)
        report["models"][name] = {"load_s": round(load_s, 1), "per_story": summary(stories),
                                  "per_attempt": summary(backend.times), "success": ok}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report["models"], indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
