"""Train in a cloud job and keep the result in the artifact bucket; log it later from a laptop.

    # inside the job (Vertex AI custom job, a person's launch: training ADR, clause 1)
    python -m primer.drawing.cloud_train run --train-config src/primer/drawing/configs/drawing_train_tuned.yaml \\
        --data-version v1.1 --upload-to gs://yip-models/runs/drawing/<run name>

    # afterwards, on a machine with the MLflow tunnel open
    python -m primer.drawing.cloud_train log gs://yip-models/runs/drawing/<run name> --owner NAME

**Why two steps.** The MLflow server admits only IAP's range (`docs/runbooks/mlflow-server.md`),
so a Vertex job cannot reach it. The job writes its record to the bucket, and a person logs it: the
runbook's option B. Nothing is lost if logging waits.

**``run``** calls `train.main` in this process (so its 30-minute clock starts with the job) with a
local ``--out``, then records where it ran in ``train.json`` and copies the folder to
``--upload-to``. ``where`` is ``$YIP_WHERE`` (the job spec sets ``vertex``) and ``image_uri`` is
``$PRIMER_IMAGE_URI``: in the file, not only in the environment, because the run is logged later
from a machine whose environment says ``local``. The upload refuses the data bucket and a
destination that already holds weights, so a run is never overwritten. It exits 3 when training
stopped by anything but ``max_steps`` (the 30-minute clock, usually): the folder is still
uploaded, for diagnosis, but the job ends Failed, because only the full configuration is the
run S6k selected.

**``log``** reads ``train.json`` back from the bucket and logs it as kind ``train`` through
`tracking.py`, with the job's ``where``. It refuses without ``MLFLOW_TRACKING_URI``: unset, the
client logs to a local ``mlflow.db`` and prints a run id as if it reached the shared server.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
from collections.abc import Mapping
from pathlib import Path

from primer.data.storage import Store
from primer.drawing import train
from primer.drawing.register import artifact_uri

#: The only stop that means the configured number of steps ran. `train.main` also exits 0 for
#: ``wall_clock``, which is clean for a laptop experiment and a failed run here.
COMPLETE = "max_steps"
INCOMPLETE = 3
_HOLDS_WEIGHTS = "{uri} already holds {name}; name a new folder for this run"


def destination(uri: str, environ: Mapping[str, str]) -> Store:
    """The upload folder: a URI or absolute local path, never in the data bucket (`register.artifact_uri`).

    ``environ`` is passed through so a ``PRIMER_DATA_URI`` pointing at another bucket is refused too.
    """
    return Store(artifact_uri(uri, environ))


def stamp(record_path: Path, environ: Mapping[str, str]) -> dict:
    """Write where the run happened, and from which image, into its ``train.json``."""
    record = json.loads(record_path.read_text(encoding="utf-8"))
    record["where"] = environ.get("YIP_WHERE", "local")
    record["image_uri"] = environ.get("PRIMER_IMAGE_URI")
    record_path.write_text(json.dumps(record, indent=2), encoding="utf-8")
    return record


def upload(folder: Path, store: Store) -> list[str]:
    """Copy every file in ``folder`` to ``store``; refuse if it already holds a run's weights."""
    if store.exists(train.WEIGHTS):
        raise ValueError(_HOLDS_WEIGHTS.format(uri=store.uri, name=train.WEIGHTS))
    written = []
    for path in sorted(p for p in folder.iterdir() if p.is_file()):
        if store.is_local:
            store.fs.makedirs(store.root, exist_ok=True)
        # put_file streams: the weights are a third of a gigabyte.
        store.fs.put_file(str(path), store.path(path.name))
        written.append(path.name)
    return written


def run(args: argparse.Namespace, environ: Mapping[str, str]) -> int:
    store = destination(args.upload_to, environ)  # refused before an hour of training, not after
    if store.exists(train.WEIGHTS):
        # Before `train.main`, not only in `upload`: a same-day retry of the default run name would
        # otherwise pay for a full run on the shared account and then be refused.
        raise ValueError(_HOLDS_WEIGHTS.format(uri=store.uri, name=train.WEIGHTS))
    with tempfile.TemporaryDirectory(prefix="drawing-train-") as tmp:
        out = Path(tmp) / "out"
        argv = [
            "--train-config",
            str(args.train_config),
            "--data-version",
            args.data_version,
            "--out",
            str(out),
        ]
        if args.device:
            argv += ["--device", args.device]
        code = train.main(argv)
        if not (out / train.RECORD).is_file():
            print(f"training wrote no {train.RECORD} (exit {code}); nothing uploaded", file=sys.stderr)
            return code or 1
        record = stamp(out / train.RECORD, environ)
        written = upload(out, store)
    print(
        f"uploaded {', '.join(written)} to {store.uri} (stopped by {record['stopped_by']}, where={record['where']})"
    )
    if code == 0 and record["stopped_by"] != COMPLETE:
        print(
            f"incomplete: stopped by {record['stopped_by']}, not {COMPLETE}. This is not the configuration "
            "S6k selected; do not register it",
            file=sys.stderr,
        )
        return INCOMPLETE
    return code


def log(args: argparse.Namespace) -> int:
    from primer.drawing.evaluate import log_to_mlflow

    if not os.environ.get("MLFLOW_TRACKING_URI", "").strip():
        # The same trap `evaluate.check_mlflow_arguments` refuses for every other drawing CLI.
        raise ValueError(
            "log needs MLFLOW_TRACKING_URI (open the IAP tunnel, see docs/runbooks/mlflow-server.md)"
        )
    store = Store(args.uri)
    record = store.read_json(train.RECORD)
    if record is None:
        print(f"{store.url(train.RECORD)} does not exist", file=sys.stderr)
        return 1
    with tempfile.TemporaryDirectory(prefix="drawing-log-") as tmp:
        path = Path(tmp) / train.RECORD
        path.write_text(json.dumps(record, indent=2), encoding="utf-8")
        log_to_mlflow("train", record, path, args.owner, args.run_name)
    return 0


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="cloud_train", description=__doc__.split("\n\n")[0])
    commands = p.add_subparsers(dest="command", required=True)
    r = commands.add_parser("run", help="train, stamp where it ran, upload to the artifact bucket")
    r.add_argument("--train-config", type=Path, required=True)
    r.add_argument("--data-version", required=True)
    r.add_argument("--upload-to", required=True, help="gs://yip-models/runs/drawing/<run name>")
    r.add_argument("--device", choices=("cpu", "cuda"), default=None)
    lg = commands.add_parser("log", help="log an uploaded run's train.json to MLflow (tunnel open)")
    lg.add_argument("uri", help="the folder `run` uploaded to")
    lg.add_argument("--owner", required=True)
    lg.add_argument("--run-name", default="s6k-vertex-train")
    return p


def main(argv: list[str] | None = None, environ: Mapping[str, str] | None = None) -> int:
    args = parser().parse_args(argv)
    try:
        if args.command == "run":
            return run(args, os.environ if environ is None else environ)
        return log(args)
    except ValueError as error:
        print(f"refused: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
