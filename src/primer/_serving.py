"""Helpers the standard-library HTTP workers and their monitors share: hashing, JSON log lines, the
background load, a JSON reply, and the p95 of a latency window.

The speech worker uses these. The illustration and drawing workers still carry their own copies
(``scripts/scan_duplicates.py`` names them), and can switch to these without changing behaviour.
Not every copy is in a worker: illustration's file hash is in ``illustration/artifact.py``, and
drawing has no file-hash helper, so it copies only the other three.
"""

from __future__ import annotations

import hashlib
import json
import math
import threading
from collections.abc import Callable, Sequence
from http.server import BaseHTTPRequestHandler
from pathlib import Path
from typing import Any


def sha256_file(path: Path) -> str:
    """The SHA-256 of a file, read in 1 MiB blocks so a gigabyte of weights is never held at once."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def stdout_log(record: dict[str, Any]) -> None:
    """One JSON line on stdout, which Cloud Run turns into a structured log entry."""
    print(json.dumps(record), flush=True)


def start_daemon(target: Callable[[], object], name: str) -> threading.Thread:
    """Run `target` on a daemon thread, so the server answers probes while weights load."""
    thread = threading.Thread(target=target, name=name, daemon=True)
    thread.start()
    return thread


def p95(values: Sequence[float]) -> float | None:
    """The 95th percentile by the nearest-rank method, or None for no values (a worker's latency)."""
    if not values:
        return None
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, math.ceil(0.95 * len(ordered)) - 1)]


def send_json(handler: BaseHTTPRequestHandler, status: int, body: Any) -> None:
    """Reply with `body` as JSON and an exact Content-Length."""
    payload = json.dumps(body).encode("utf-8")
    handler.send_response(status)
    handler.send_header("Content-Type", "application/json")
    handler.send_header("Content-Length", str(len(payload)))
    handler.end_headers()
    handler.wfile.write(payload)
