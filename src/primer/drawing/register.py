"""Register a drawing candidate: MLflow Model Registry plus the Artifact Registry push.

Only a run that passed the gate may be registered, and only one that is reproducible from this
area's container on Vertex AI against the frozen data version
(docs/adrs/bounded-local-training-for-agents.md). Images go to the SHARED project's registry, and so
does the job that produced them: the owner put the drawing registered run there, not in a member's
compute project (docs/runbooks/drawing-candidate-ci-setup.md, step 1).

**Comparison aliases (S6h).** ``register comparison ...`` is a separate path: it puts a candidate's
weights where CI can reach them, ``gs://$YIP_ARTIFACT_BUCKET/models/drawing/<id>/``, and keeps three
*comparison* aliases in ``models/drawing/aliases.json`` in that bucket. They say which weights S6i
compares against: ``challenger`` (to be compared), ``baseline`` (the one to beat) and
``previous-baseline`` (the baseline before it). They share no name with the MLflow Model Registry's
``candidate`` / ``production`` / ``rollback`` aliases above, which stay under the training ADR's
clause 4 and ``GATE_RESULT: PASS``.
Every command except ``show`` writes to the bucket, so a person runs it; tests use a local folder.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from primer.data.storage import DEFAULT_DATA_URI, Store
from primer.drawing.model import CANDIDATE_MANIFEST, DrawingConfig, prompts_sha256, read_candidate

#: Where each model lives, and the alias file, relative to the artifact bucket.
MODELS = "models/drawing"
ALIASES = f"{MODELS}/aliases.json"
#: Written last in a model's folder: a folder without it is an upload that did not finish.
RECORD = "record.json"
#: The reports S6i needs for a baseline (``--baseline-metrics/-bias/-stability``), by their names in
#: the bucket, and the names S6i's ``--out-dir`` gives a candidate's own.
REPORTS = {
    "metrics": "candidate_test.json",
    "bias": "candidate_bias.json",
    "stability": "candidate_stability.json",
}
VERDICT = "verdict.json"
COMPARISON_ALIASES = ("challenger", "baseline", "previous-baseline")
FILE_KIND = "drawing-comparison-aliases"
NOT_THE_REGISTRY = (
    "Comparison aliases for S6i/S6j: which weights CI compares against. "
    "Not the MLflow Model Registry's candidate/production/rollback aliases."
)
#: How many hex digits of the weights' sha256 name a model's folder.
ID_DIGITS = 16


def artifact_uri(bucket: str | None, environ: Mapping[str, str]) -> str:
    """The artifact bucket, named explicitly: never ``Store()``'s default, the read-only data bucket.

    A bare name is a GCS bucket; a URI or an absolute local folder is taken as it is (tests).
    """
    name = bucket or environ.get("YIP_ARTIFACT_BUCKET")
    if not name:
        raise ValueError("name the artifact bucket with --bucket or YIP_ARTIFACT_BUCKET (it is yip-models)")
    uri = name if "://" in name or Path(name).is_absolute() else f"gs://{name}"
    # By bucket name, not by string: a path inside the data bucket, or whatever PRIMER_DATA_URI
    # points at, is the data bucket too.
    data_buckets = {bucket_name(DEFAULT_DATA_URI), bucket_name(environ.get("PRIMER_DATA_URI") or "")} - {None}
    if bucket_name(uri) in data_buckets:
        raise ValueError(f"{uri} is in the data bucket; candidates go to the artifact bucket")
    return uri


def bucket_name(uri: str) -> str | None:
    """The bucket of a ``gs://`` URI, or None for a local folder or nothing."""
    parsed = urlparse(uri)
    return parsed.netloc or None if parsed.scheme == "gs" else None


def artifact_store(bucket: str | None, environ: Mapping[str, str]) -> Store:
    return Store(artifact_uri(bucket, environ))


def model_id(weights_sha256: str) -> str:
    return weights_sha256[:ID_DIGITS]


def pretrained_id(config: DrawingConfig) -> str:
    return f"pretrained-{config.encoder_revision[:12]}"


def now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def empty_aliases() -> dict[str, Any]:
    return {
        "kind": FILE_KIND,
        "note": NOT_THE_REGISTRY,
        "aliases": dict.fromkeys(COMPARISON_ALIASES),
        "history": [],
    }


def read_aliases(store: Store) -> dict[str, Any]:
    data = store.read_json(ALIASES)
    if data is None:
        return empty_aliases()
    where = store.url(ALIASES)
    if not isinstance(data, dict) or data.get("kind") != FILE_KIND:
        raise ValueError(f"{where} is not a comparison-alias file")
    aliases = data.get("aliases")
    if not isinstance(aliases, dict) or set(aliases) != set(COMPARISON_ALIASES):
        raise ValueError(f"{where} must name exactly the aliases {', '.join(COMPARISON_ALIASES)}")
    if not all(value is None or (isinstance(value, str) and value) for value in aliases.values()):
        raise ValueError(f"{where} has an alias that is neither a model id nor null")
    if not isinstance(data.get("history"), list):
        raise ValueError(f"{where} has no history list")  # noqa: TRY004 -- the CLI refuses on ValueError
    return data


def moved(data: dict[str, Any], changes: Mapping[str, str | None], action: str, by: str) -> dict[str, Any]:
    """``data`` with ``changes`` applied and one history entry saying what moved, when and by whom."""
    before = dict(data["aliases"])
    after = before | dict(changes)
    entry = {"at": now(), "action": action, "by": by, "before": before, "after": after}
    return data | {"aliases": after, "history": [*data["history"], entry]}


def read_record(store: Store, model: str) -> dict[str, Any] | None:
    return store.read_json(f"{MODELS}/{model}/{RECORD}")


def report_candidate(report: Mapping[str, Any]) -> str | None:
    """The candidate weights hash a report records (S6i's convention: top level or provenance)."""
    holder = report.get("candidate") or (report.get("provenance") or {}).get("candidate") or {}
    return holder.get("weights_sha256")


def load_report(path: Path) -> dict[str, Any]:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        raise ValueError(f"{path} cannot be read as JSON ({error})") from error
    if not isinstance(data, dict):
        raise ValueError(f"{path} is not a JSON object")  # noqa: TRY004 -- callers catch ValueError
    return data


def put_reports(store: Store, model: str, files: Mapping[str, Path]) -> dict[str, str]:
    """Upload a model's reports to ``<model>/reports/`` and return their bucket paths by role."""
    written = {}
    for role, path in files.items():
        rel = f"{MODELS}/{model}/reports/{role}.json"
        store.write_bytes(rel, path.read_bytes())
        written[role] = rel
    return written


def put_file(store: Store, source: Path, rel: str) -> None:
    """Copy a local file to ``rel`` in ``store``, streamed: the weights are a third of a gigabyte.

    The one copy of this idiom: a candidate's upload here and `cloud_train`'s run upload both use it.
    """
    target = store.path(rel)
    if store.is_local:
        store.fs.makedirs(target.rsplit("/", 1)[0], exist_ok=True)
    store.fs.put_file(str(source), target)


def upload(store: Store, folder: Path, config: DrawingConfig, by: str) -> dict[str, Any]:
    """Upload an S6d candidate and point the ``challenger`` comparison alias at it.

    ``read_candidate`` checks the folder first, so weights trained for another encoder, revision or
    prompt set never reach the bucket. The folder is named by the weights' hash, so an upload never
    replaces other weights: the same weights again only move the alias.
    """
    identity = read_candidate(folder, config)
    model = model_id(identity["weights_sha256"])
    record = read_record(store, model)
    if record is not None and record.get("candidate", {}).get("weights_sha256") != identity["weights_sha256"]:
        raise ValueError(f"{store.url(f'{MODELS}/{model}')} holds other weights; nothing was uploaded")
    if record is None:
        base = f"{MODELS}/{model}"
        weights = f"{base}/{identity['weights']}"
        put_file(store, folder / identity["weights"], weights)
        store.write_bytes(f"{base}/{CANDIDATE_MANIFEST}", (folder / CANDIDATE_MANIFEST).read_bytes())
        record = {
            "model": model,
            "pretrained": False,
            "candidate": identity,
            "uploaded_at": now(),
            "uploaded_by": by,
            "weights_uri": store.url(weights),
            "reports": {},
        }
        store.write_json(f"{base}/{RECORD}", record)
    data = moved(read_aliases(store), {"challenger": model}, "upload", by)
    store.write_json(ALIASES, data)
    return {"model": model, "record": record, "aliases": data["aliases"]}


def seed_baseline(
    store: Store, config: DrawingConfig, reports: Mapping[str, Path], by: str
) -> dict[str, Any]:
    """Make the pretrained encoder the first ``baseline``, with its stored reports.

    Only into an empty alias file: after that, the baseline moves only by ``promote`` or
    ``rollback``. Each report must be the pretrained encoder's (no candidate in it) at the config's
    revision, and what S6i will accept as a baseline: the metrics on all of ``test`` with no
    ``limit``, and a bias report with the ``rows_sha256`` the bar is tied to. Checking here, not at
    the first comparison, keeps a bad seed from costing a GPU run.
    """
    data = read_aliases(store)
    if any(data["aliases"].values()):
        raise ValueError(
            f"{store.url(ALIASES)} already has aliases; the baseline moves by promote or rollback"
        )
    loaded = {role: load_report(path) for role, path in reports.items()}
    for role, report in loaded.items():
        if report_candidate(report) is not None:
            raise ValueError(f"the {role} report scores a fine-tuned candidate, not the pretrained encoder")
        revision = report.get("encoder_revision") or (report.get("provenance") or {}).get("encoder_revision")
        if revision != config.encoder_revision:
            raise ValueError(
                f"the {role} report is for revision {revision!r}, not {config.encoder_revision!r}"
            )
    metrics, bias = loaded.get("metrics", {}), loaded.get("bias", {})
    if metrics.get("split") != "test" or metrics.get("limit") is not None:
        raise ValueError(
            "the metrics report must score all of `test` (split test, no limit), as S6i requires"
        )
    if not bias.get("rows_sha256") or (bias.get("provenance") or {}).get("split") != "test":
        raise ValueError(
            "the bias report must be on `test` and record rows_sha256, which S6i ties the bar to"
        )
    model = pretrained_id(config)
    record = {
        "model": model,
        "pretrained": True,
        "encoder": config.encoder,
        "encoder_revision": config.encoder_revision,
        "prompts_sha256": prompts_sha256(config.prompts()),
        "uploaded_at": now(),
        "uploaded_by": by,
        "reports": put_reports(store, model, reports),
    }
    store.write_json(f"{MODELS}/{model}/{RECORD}", record)
    data = moved(data, {"baseline": model}, "seed-baseline", by)
    store.write_json(ALIASES, data)
    return {"model": model, "record": record, "aliases": data["aliases"]}


def promote(store: Store, verdict_dir: Path, by: str) -> dict[str, Any]:
    """Move ``baseline`` to the candidate S6i promoted, and the old baseline to ``previous-baseline``.

    Refused unless ``verdict.json`` says promote, names the weights the ``challenger`` alias points
    at, was compared against the *current* baseline (the hash of each of its stored reports, and its
    weights), and its candidate reports are that candidate's. The stored reports become what the
    next candidate is compared against, with ``--baseline-candidate`` set to this candidate's
    weights hash. Only verdict fields are read, so this does not import S6i.
    """
    data = read_aliases(store)
    model = data["aliases"]["challenger"]
    if not model:
        raise ValueError("no challenger alias: upload a candidate first")
    record = read_record(store, model)
    if record is None:
        raise ValueError(f"the challenger alias names {model}, which has no {RECORD}")
    sha = record["candidate"]["weights_sha256"]
    verdict = load_report(verdict_dir / VERDICT)
    if verdict.get("promote") is not True:
        raise ValueError(f"{verdict_dir / VERDICT} does not promote: {verdict.get('reason')!r}")
    if (verdict.get("candidate") or {}).get("weights_sha256") != sha:
        raise ValueError(f"{verdict_dir / VERDICT} is for other weights than the challenger alias's {model}")
    check_against_baseline(store, data["aliases"]["baseline"], verdict, verdict_dir / VERDICT)
    files = {role: verdict_dir / name for role, name in REPORTS.items()}
    for role, path in files.items():
        if report_candidate(load_report(path)) != sha:
            raise ValueError(f"{path} ({role}) does not score the candidate {model}")
    record = record | {
        "reports": put_reports(store, model, files | {"verdict": verdict_dir / VERDICT}),
        "promoted_at": now(),
        "promoted_by": by,
    }
    store.write_json(f"{MODELS}/{model}/{RECORD}", record)
    old = data["aliases"]["baseline"]
    data = moved(data, {"baseline": model, "previous-baseline": old, "challenger": None}, "promote", by)
    store.write_json(ALIASES, data)
    return {"model": model, "aliases": data["aliases"]}


def check_against_baseline(
    store: Store, baseline: str | None, verdict: Mapping[str, Any], where: Path
) -> None:
    """Refuse a verdict that was not compared against the baseline the alias names now.

    Otherwise a verdict for B scored against an older baseline would put B above the current one,
    which it never met. S6i records the sha256 of each baseline file it read (``baseline_files``)
    and the promoted baseline's weights hash it was told (``baseline_candidate``).
    """
    if not baseline:
        raise ValueError("there is no baseline alias: seed the baseline first")
    record = read_record(store, baseline)
    if record is None:
        raise ValueError(f"the baseline alias names {baseline}, which has no {RECORD}")
    stored = {
        role: hashlib.sha256(store.read_bytes(rel)).hexdigest()
        for role, rel in record.get("reports", {}).items()
        if role in REPORTS
    }
    compared = verdict.get("baseline_files") or {}
    if compared != stored:
        roles = sorted(role for role in set(stored) | set(compared) if stored.get(role) != compared.get(role))
        raise ValueError(
            f"{where} was not compared against the current baseline {baseline}: "
            f"its {', '.join(roles)} file(s) differ from the baseline's stored reports"
        )
    expected = None if record.get("pretrained") else record["candidate"]["weights_sha256"]
    if verdict.get("baseline_candidate") != expected:
        raise ValueError(
            f"{where} names baseline weights {verdict.get('baseline_candidate')!r}, "
            f"but the baseline {baseline} is {expected!r}"
        )


def rollback(store: Store, by: str) -> dict[str, Any]:
    """Put ``previous-baseline`` back as ``baseline``: one alias move.

    One level only, on purpose: ``previous-baseline`` is cleared, and the demoted baseline is
    reachable only through ``history`` and its folder, which is never deleted. Rolling back further
    is a person reading ``history``, not a command.
    """
    data = read_aliases(store)
    previous = data["aliases"]["previous-baseline"]
    if not previous:
        raise ValueError("no previous-baseline alias: there is nothing to roll back to")
    if read_record(store, previous) is None:
        raise ValueError(f"the previous-baseline alias names {previous}, which has no {RECORD}")
    data = moved(data, {"baseline": previous, "previous-baseline": None}, "rollback", by)
    store.write_json(ALIASES, data)
    return {"model": previous, "aliases": data["aliases"]}


def show(store: Store) -> dict[str, Any]:
    data = read_aliases(store)
    return {
        "aliases": data["aliases"],
        "records": {alias: read_record(store, model) for alias, model in data["aliases"].items() if model},
    }


def comparison_main(argv: Sequence[str], environ: Mapping[str, str]) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m primer.drawing.register comparison", description=NOT_THE_REGISTRY
    )
    parser.add_argument(
        "--bucket", help="the artifact bucket (default: $YIP_ARTIFACT_BUCKET), never the data bucket"
    )
    parser.add_argument(
        "--by",
        default=environ.get("USERNAME") or environ.get("USER") or "unknown",
        help="who made the change, for the alias history",
    )
    commands = parser.add_subparsers(dest="command", required=True)
    up = commands.add_parser("upload", help="upload an S6d candidate folder and set the challenger alias")
    up.add_argument("folder", type=Path)
    seed = commands.add_parser("seed-baseline", help="make the pretrained encoder the first baseline")
    for role in REPORTS:
        seed.add_argument(
            f"--{role}", type=Path, required=True, help=f"the pretrained encoder's {role} report"
        )
    pro = commands.add_parser("promote", help="promote the candidate on S6i's PROMOTE verdict")
    pro.add_argument("verdict_dir", type=Path, help="S6i's --out-dir")
    commands.add_parser("rollback", help="put the previous-baseline alias back as the baseline")
    commands.add_parser("show", help="print the aliases and their records (read-only)")
    args = parser.parse_args(argv)
    config = DrawingConfig.from_yaml()
    try:
        store = artifact_store(args.bucket, environ)
        if args.command == "upload":
            result = upload(store, args.folder, config, args.by)
        elif args.command == "seed-baseline":
            result = seed_baseline(store, config, {r: getattr(args, r) for r in REPORTS}, args.by)
        elif args.command == "promote":
            result = promote(store, args.verdict_dir, args.by)
        elif args.command == "rollback":
            result = rollback(store, args.by)
        else:
            result = show(store)
    except ValueError as error:
        print(f"refused: {error}", file=sys.stderr)
        return 2
    print(json.dumps(result, indent=2))
    return 0


def main(argv: list[str] | None = None, environ: Mapping[str, str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if argv[:1] == ["comparison"]:
        return comparison_main(argv[1:], os.environ if environ is None else environ)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--alias", default="candidate", choices=["candidate", "production", "rollback"])
    parser.parse_args(argv)
    raise NotImplementedError("drawing/register.py is a stub")


if __name__ == "__main__":
    sys.exit(main())
