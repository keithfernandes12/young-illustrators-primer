"""Smoke-test an authenticated illustration canary: one synthetic page, read back from storage.

It creates no cloud resource. Deploying, promoting and rolling back use the team's deploy-cloud-run
scripts, which a person runs.
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any
from urllib.parse import urlparse
from urllib.request import Request

from primer.illustration.client import authenticated_transport
from primer.illustration.model import ModelVersion


def verify_page(ready: dict[str, Any], page: dict[str, Any], expected: str) -> dict[str, Any]:
    """A health response alone cannot prove that inference or artifact storage works."""
    if ready.get("model", {}).get("config_sha256") != expected:
        raise ValueError("readiness model does not match the selected config")
    if page.get("model", {}).get("config_sha256") != expected:
        raise ValueError("generated page model does not match the selected config")
    illustration = page.get("illustration", {})
    uri = urlparse(illustration.get("image_ref", ""))
    if uri.scheme != "gs" or not uri.netloc or not uri.path.strip("/"):
        raise ValueError("inference returned no durable page reference")
    if illustration.get("conditioned_on_sketch") is not True:
        raise ValueError("inference did not follow the input sketch")
    elapsed = page.get("generate_ms")
    if (
        isinstance(elapsed, bool)
        or not isinstance(elapsed, (float, int))
        or not math.isfinite(elapsed)
        or elapsed <= 0
    ):
        raise ValueError("inference returned no positive generation duration")
    return {"result": "PASS", "model_config": expected, "generate_ms": elapsed}


def smoke(
    url: str,
    token: str,
    drawing: str,
    expected: str,
    *,
    timeout: int = 300,
    page_index: int = 0,
    clock: Callable[[], float] = time.perf_counter,
) -> dict[str, Any]:
    """One synthetic page; caller obtains its identity token outside this process."""
    target = urlparse(url)
    if target.scheme != "https" or not target.netloc or target.query or target.fragment:
        raise ValueError("canary URL must be an HTTPS origin")
    if target.path not in ("", "/") or target.username or target.password:
        raise ValueError("canary URL must be an HTTPS origin")
    if not token.strip():
        raise ValueError("an identity token is required")
    if isinstance(timeout, bool) or not isinstance(timeout, int) or not 1 <= timeout <= 900:
        raise ValueError("worker timeout must be an integer from 1 to 900 seconds")
    if isinstance(page_index, bool) or not isinstance(page_index, int) or not 0 <= page_index <= 31:
        raise ValueError("page index must be an integer from 0 to 31")
    ref = urlparse(drawing)
    if ref.scheme != "gs" or not ref.netloc or not ref.path.strip("/"):
        raise ValueError("synthetic drawing must have a gs:// reference")
    headers = {"Authorization": f"Bearer {token.strip()}", "Content-Type": "application/json"}
    roundtrip_ms = 0.0

    def call(path: str, body: dict[str, Any] | None = None) -> dict[str, Any]:
        nonlocal roundtrip_ms
        request = Request(
            url.rstrip("/") + path,
            headers=headers,
            data=json.dumps(body).encode() if body is not None else None,
        )
        started = clock() if body is not None else 0.0
        with authenticated_transport(request, timeout=timeout) as response:
            payload = json.load(response)
        if body is not None:
            roundtrip_ms = (clock() - started) * 1000
        return payload

    call("/healthz")
    ready = call("/readyz")
    page = call(
        "/v1/pages:illustrate",
        {
            "page_index": page_index,
            "page_text": "A little house rests on a cloud.",
            "subject": "house",
            "style": "watercolor",
            "drawing_ref": drawing,
        },
    )
    if page.get("illustration", {}).get("page_index") != page_index:
        raise ValueError("inference returned a different page index")
    result = verify_page(ready, page, expected)
    # Verify the reference names an actual readable PNG, not just a plausible string.
    from primer.illustration.sketch import load_drawing

    if not load_drawing(page["illustration"]["image_ref"]).startswith(b"\x89PNG\r\n\x1a\n"):
        raise ValueError("generated artifact is not a PNG")
    result["roundtrip_ms"] = round(roundtrip_ms, 3)
    return result


def sample_report(results: list[dict[str, Any]]) -> dict[str, Any]:
    """Nearest-rank sample p95, not a production percentile or whole-book timing.

    With at most six pages, the nearest-rank p95 (``ceil(0.95 * n)``-th smallest) is always the
    slowest page, usually the first, cold one; read it as "slowest of n", not as a tail estimate.
    """
    if not 2 <= len(results) <= 6:
        raise ValueError("a bounded latency sample needs 2 to 6 pages")
    if len({row["model_config"] for row in results}) != 1 or any(row["result"] != "PASS" for row in results):
        raise ValueError("every sampled page must pass on the same selected model")
    durations = [float(row["roundtrip_ms"]) / 1000 for row in results]
    if any(not math.isfinite(value) or value < 0 for value in durations):
        raise ValueError("sample durations must be finite and nonnegative")
    durations.sort()
    return {
        "result": "PASS",
        "model_config": results[0]["model_config"],
        "sample_count": len(results),
        "sample_p50_s": statistics.median(durations),
        "sample_p95_nearest_rank_s": durations[math.ceil(0.95 * len(durations)) - 1],
        "scope": "synthetic page sample; not a production SLO, full-book pipeline or quality evaluation",
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", required=True, help="private tagged canary HTTPS origin")
    parser.add_argument("--token-file", required=True, type=Path)
    parser.add_argument("--drawing-ref", required=True, help="synthetic drawing only")
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--timeout", type=int, default=300, help="request seconds, up to 900 for CPU demo")
    parser.add_argument(
        "--pages", type=int, choices=range(1, 7), default=1, help="bounded synthetic sample, max 6"
    )
    args = parser.parse_args(argv)
    expected = ModelVersion.from_yaml(args.config).config_sha256
    token = args.token_file.read_text()
    results = [
        smoke(args.url, token, args.drawing_ref, expected, timeout=args.timeout, page_index=index)
        for index in range(args.pages)
    ]
    result = results[0] if args.pages == 1 else sample_report(results)
    print(json.dumps(result))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
