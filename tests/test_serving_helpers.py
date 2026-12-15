"""The helpers the HTTP workers share (primer._serving)."""

from __future__ import annotations

import hashlib
import io
import json
import threading

from primer._serving import send_json, sha256_file, start_daemon, stdout_log


def test_sha256_file_matches_hashlib_across_block_boundaries(tmp_path):
    data = b"x" * ((1 << 20) + 7)  # just over one read block
    path = tmp_path / "w.bin"
    path.write_bytes(data)
    assert sha256_file(path) == hashlib.sha256(data).hexdigest()


def test_stdout_log_writes_one_json_line(capsys):
    stdout_log({"severity": "INFO", "n": 1})
    assert capsys.readouterr().out == '{"severity": "INFO", "n": 1}\n'


def test_start_daemon_runs_the_target_on_a_daemon_thread():
    ran = threading.Event()
    thread = start_daemon(ran.set, "load-weights")
    thread.join(timeout=5)
    assert ran.is_set() and thread.daemon and thread.name == "load-weights"


class _Handler:
    """The four calls send_json makes on a BaseHTTPRequestHandler."""

    def __init__(self):
        self.status = None
        self.headers: dict[str, str] = {}
        self.wfile = io.BytesIO()

    def send_response(self, status):
        self.status = status

    def send_header(self, name, value):
        self.headers[name] = value

    def end_headers(self):
        pass


def test_send_json_sets_status_type_and_exact_length():
    handler = _Handler()
    send_json(handler, 503, {"status": "loading"})
    payload = handler.wfile.getvalue()
    assert handler.status == 503 and json.loads(payload) == {"status": "loading"}
    assert handler.headers == {"Content-Type": "application/json", "Content-Length": str(len(payload))}
