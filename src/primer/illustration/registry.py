"""Resolve an immutable MLflow registry version to a verified local serving config.

Run before starting the worker. No alias is resolved at request time; rollback selects an earlier
numeric registry version and deploys a revision with that config's SHA256.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from primer.illustration.model import ModelVersion
from primer.illustration.register import MODEL_NAME


def verified_config(path: Path, expected: str) -> bytes:
    if ModelVersion.from_yaml(path).config_sha256 != expected:
        raise ValueError("registry configuration hash does not match release selection")
    return path.read_bytes()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--version", required=True, type=int)
    parser.add_argument("--sha256", required=True)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args(argv)
    if args.version < 1:
        parser.error("version must be a positive immutable registry version")
    from mlflow.tracking import MlflowClient

    client = MlflowClient()
    registered = client.get_model_version(MODEL_NAME, str(args.version))
    if not registered.run_id:
        parser.error("registry version has no originating evaluation run")
    source = Path(client.download_artifacts(registered.run_id, "illustration.yaml"))
    data = verified_config(source, args.sha256)
    # Exclusive creation prevents accidentally replacing a selected release config.
    with args.out.open("xb") as handle:
        handle.write(data)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
