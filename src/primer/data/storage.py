"""One interface for pipeline files, whether they live in GCS or a local folder.

Paths passed to ``Store`` are relative to the data root, for example
``raw/tinystories/20261014T030000Z/part-00000.jsonl.gz``. The root comes from
``PRIMER_DATA_URI`` and defaults to the project bucket.
"""

from __future__ import annotations

import gzip
import io
import json
import os
from typing import Any

import fsspec
import pandas as pd

DEFAULT_DATA_URI = "gs://young-illustrators-primer-data"


class Store:
    def __init__(self, uri: str | None = None):
        self.uri = (uri or os.environ.get("PRIMER_DATA_URI") or DEFAULT_DATA_URI).rstrip("/")
        # Don't pass project= to gcsfs: when the default credentials have no project
        # set, it silently falls back to anonymous access and every write fails.
        self.fs, self.root = fsspec.url_to_fs(self.uri)
        protocols = self.fs.protocol if isinstance(self.fs.protocol, tuple) else (self.fs.protocol,)
        self.is_local = "file" in protocols

    def __repr__(self) -> str:
        return f"Store({self.uri!r})"

    # -- paths

    def path(self, rel: str) -> str:
        return f"{self.root}/{rel.lstrip('/')}"

    def url(self, rel: str) -> str:
        """Full URI for a relative path, e.g. for manifests and logs."""
        return f"{self.uri}/{rel.lstrip('/')}"

    def _rel(self, full: str) -> str:
        full = full.replace("\\", "/")
        root = self.root.replace("\\", "/").rstrip("/")
        return full[len(root) + 1:] if full.startswith(root + "/") else full

    # -- listing

    def exists(self, rel: str) -> bool:
        self.fs.invalidate_cache()
        return self.fs.exists(self.path(rel))

    def glob(self, pattern: str) -> list[str]:
        self.fs.invalidate_cache()
        return sorted(self._rel(p) for p in self.fs.glob(self.path(pattern)))

    def list_dirs(self, rel: str) -> list[str]:
        """Names of the immediate subfolders of ``rel``."""
        self.fs.invalidate_cache()
        try:
            entries = self.fs.ls(self.path(rel), detail=True)
        except FileNotFoundError:
            return []
        return sorted(e["name"].rstrip("/").split("/")[-1] for e in entries if e["type"] == "directory")

    # -- bytes

    def write_bytes(self, rel: str, data: bytes) -> None:
        full = self.path(rel)
        if self.is_local:
            self.fs.makedirs(full.rsplit("/", 1)[0], exist_ok=True)
        self.fs.pipe_file(full, data)

    def read_bytes(self, rel: str, generation: str | None = None) -> bytes:
        """Read a file; ``generation`` reads that exact past version (GCS object versioning)."""
        if generation and not self.is_local:
            return self._versioned_fs().cat_file(f"{self.path(rel)}#{generation}")
        return self.fs.cat_file(self.path(rel))

    def _versioned_fs(self):
        if not hasattr(self, "_vfs"):
            import gcsfs

            self._vfs = gcsfs.GCSFileSystem(version_aware=True)
        return self._vfs

    def file_versions(self, prefix: str) -> list[dict]:
        """Every file under ``prefix`` with its size, MD5, and GCS generation (None locally)."""
        fs = self.fs if self.is_local else self._versioned_fs()
        fs.invalidate_cache()
        try:
            found = fs.find(self.path(prefix), detail=True)
        except FileNotFoundError:
            return []
        return [{"path": self._rel(path), "size": info.get("size"),
                 "md5": info.get("md5Hash"), "generation": info.get("generation")}
                for path, info in sorted(found.items()) if info.get("type") != "directory"]

    def write_many(self, files: dict[str, bytes]) -> None:
        """Write many files at once (uploads run concurrently on GCS)."""
        if not files:
            return
        full = {self.path(rel): data for rel, data in files.items()}
        if self.is_local:
            for path in {p.rsplit("/", 1)[0] for p in full}:
                self.fs.makedirs(path, exist_ok=True)
        self.fs.pipe(full)

    def read_many(self, rels: list[str]) -> dict[str, bytes]:
        """Read many files at once (downloads run concurrently on GCS), keyed by relative path."""
        if not rels:
            return {}
        data = self.fs.cat([self.path(r) for r in rels])
        return {self._rel(path): content for path, content in data.items()}

    def read_heads(self, rels: list[str], n: int) -> list[bytes | None]:
        """The first ``n`` bytes of each file, in order (concurrent on GCS); None where unreadable."""
        if not rels:
            return []
        out = self.fs.cat_ranges([self.path(r) for r in rels], [0] * len(rels), [n] * len(rels),
                                 on_error="return")
        return [None if isinstance(o, BaseException) else o for o in out]

    # -- json

    def write_json(self, rel: str, obj: Any) -> None:
        self.write_bytes(rel, json.dumps(obj, indent=2, ensure_ascii=False, default=str).encode("utf-8"))

    def read_json(self, rel: str, default: Any = None) -> Any:
        try:
            return json.loads(self.read_bytes(rel))
        except FileNotFoundError:
            return default

    # -- gzipped json lines (raw zone)

    def write_jsonl_gz(self, rel: str, records: list[dict]) -> None:
        lines = "\n".join(json.dumps(r, ensure_ascii=False) for r in records)
        self.write_bytes(rel, gzip.compress(lines.encode("utf-8")))

    def read_jsonl_gz(self, rel: str) -> list[dict]:
        text = gzip.decompress(self.read_bytes(rel)).decode("utf-8")
        return [json.loads(line) for line in text.splitlines() if line.strip()]

    # -- parquet (processed zone)

    def write_parquet(self, rel: str, df: pd.DataFrame) -> None:
        buf = io.BytesIO()
        df.to_parquet(buf, index=False)
        self.write_bytes(rel, buf.getvalue())

    def read_parquet(
        self, rel: str, columns: list[str] | None = None, generation: str | None = None
    ) -> pd.DataFrame:
        return pd.read_parquet(io.BytesIO(self.read_bytes(rel, generation)), columns=columns)

    def parquet_rows(self, rel: str) -> int:
        """Row count from the Parquet footer, without reading the data."""
        import pyarrow.parquet as pq

        with self.fs.open(self.path(rel), "rb") as fh:
            return pq.ParquetFile(fh).metadata.num_rows
