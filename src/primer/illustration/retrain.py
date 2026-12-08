"""Consume an illustration drift breach: local train → paired evaluate → immutable candidate.

This workflow never launches cloud training or moves aliases/traffic. Public-page diagnostics
always leave release on HOLD pending approved generated-book validation and person-run cloud proof.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import signal
import subprocess
import sys
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

from primer.illustration.adapter import adapter_for_config
from primer.illustration.artifact import _sha256, open_model
from primer.illustration.lora_data import LoraTrainConfig
from primer.illustration.monitor import SIGNALS
from primer.illustration.train import output_directory


def require_breach(request: dict[str, Any]) -> None:
    shifts = request.get("shifts")
    if request.get("status") != "BREACH" or request.get("retraining_requested") is not True:
        raise ValueError("retraining requires an explicit monitoring breach")
    if not isinstance(shifts, dict) or not shifts or not set(shifts) <= set(SIGNALS):
        raise ValueError("monitoring request has no recognized breached signal")
    if any(
        isinstance(v, bool) or not isinstance(v, int | float) or not math.isfinite(v) or v <= 0
        for v in shifts.values()
    ):
        raise ValueError("monitoring shifts must be positive finite measurements")


def bounded_command(command: list[str], *, check: bool, timeout: float) -> None:
    """Kill the owned process tree, including the optimizer child, on an outer deadline."""
    if os.name != "posix":
        raise RuntimeError(
            "run retraining in the Linux training container; process-tree deadlines require POSIX"
        )
    process = subprocess.Popen(command, start_new_session=True)
    try:
        code = process.wait(timeout=timeout)
    except subprocess.TimeoutExpired:
        # A training CLI itself owns a child. Killing only this parent leaves that optimizer alive.
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        process.wait()
        raise
    if check and code:
        raise subprocess.CalledProcessError(code, command)


def workflow(
    commands: list[list[str]],
    *,
    deadline: float,
    runner: Callable[..., Any] = bounded_command,
    clock: Callable[[], float] = time.monotonic,
) -> None:
    for command in commands:
        remaining = deadline - clock()
        if remaining <= 0:
            raise TimeoutError("local retraining workflow deadline exceeded")
        runner(command, check=True, timeout=remaining)


def cleanup_tracking(record: Path) -> None:
    """An outer process-tree kill prevents the trainer from closing its own run."""
    if not record.exists():
        return
    try:
        run_id = json.loads(record.read_text())["run_id"]
        subprocess.run(
            [
                sys.executable,
                "-c",
                (
                    "import sys; from mlflow.tracking import MlflowClient; "
                    "MlflowClient().set_terminated(sys.argv[1], 'FAILED')"
                ),
                run_id,
            ],
            timeout=10,
            check=True,
            capture_output=True,
        )
    except (OSError, ValueError, KeyError, subprocess.SubprocessError):
        print("tracking cleanup deferred; timed-out run must not be selected", file=sys.stderr)


def main(argv: list[str] | None = None) -> int:
    started = time.monotonic()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--request", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--data-version", required=True)
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--train-config", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--owner", required=True)
    parser.add_argument("--device", choices=("cpu", "cuda", "mps"), required=True)
    args = parser.parse_args(argv)
    request = json.loads(args.request.read_text())
    require_breach(request)
    LoraTrainConfig.from_yaml(args.train_config)
    if not os.environ.get("MLFLOW_TRACKING_URI", "").strip() or not args.owner.strip():
        parser.error("shared tracking URI and owner are required")
    out = output_directory(args.out)
    out.mkdir(parents=True, exist_ok=False)
    release = {
        "status": "HOLD",
        "selected": False,
        "deployed": False,
        "request_sha256": _sha256(args.request),
        "reason": "workflow has not completed",
    }
    record = out / "release.json"
    record.write_text(json.dumps(release, indent=2) + "\n")
    common = [
        "--manifest",
        str(args.manifest),
        "--data-version",
        args.data_version,
        "--owner",
        args.owner,
        "--device",
        args.device,
    ]
    commands = [
        [
            sys.executable,
            "-m",
            "primer.illustration.train",
            *common,
            "--weights-dir",
            str(args.base),
            "--train-config",
            str(args.train_config),
            "--out",
            str(out / "train"),
        ],
        [
            sys.executable,
            "-m",
            "primer.illustration.evaluate",
            *common,
            "--model",
            str(args.base),
            "--adapter",
            str(out / "train"),
            "--out",
            str(out / "evaluation"),
        ],
        [
            sys.executable,
            "-m",
            "primer.illustration.candidate",
            "--base",
            str(args.base),
            "--adapter",
            str(out / "train"),
            "--out",
            str(out / "packages"),
        ],
    ]
    try:
        workflow(commands, deadline=started + 30 * 60)
    except (TimeoutError, subprocess.TimeoutExpired):
        cleanup_tracking(out / "train/run.json")
        raise
    report = json.loads((out / "evaluation/metrics.json").read_text())
    if report.get("gate_eligible") is not False or report.get("selected") is not False:
        raise ValueError("unexpected evaluator release semantics; candidate remains on HOLD")
    packages = list((out / "packages").iterdir())
    if len(packages) != 1:
        raise ValueError("workflow must produce exactly one candidate package")
    config, version = open_model(packages[0], check_hashes=True)
    adapter = adapter_for_config(packages[0] / "adapter", config)
    if report.get("adapter_sha256") != config.lora_sha256:
        raise ValueError("evaluation and candidate name different adapters; remains on HOLD")
    release.update(
        candidate_id=packages[0].name,
        candidate_config_sha256=version.config_sha256,
        adapter_sha256=config.lora_sha256,
        training_run=adapter.get("mlflow_run_id"),
        reason="public-page diagnostics cannot approve book release; needs approved golden "
        "validation and person-run container/Vertex reproduction",
        evaluation_sha256=_sha256(out / "evaluation/metrics.json"),
        evaluation_run=report.get("mlflow_run_id"),
        workflow_completed=True,
    )
    record.write_text(json.dumps(release, indent=2) + "\n")
    print(json.dumps(release))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
