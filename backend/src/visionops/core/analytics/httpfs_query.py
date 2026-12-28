"""Isolated Read-Only DuckDB `httpfs` Remote Cloud / Parquet Query Engine (Apache-2.0).

Strictly separated from the local Dataset Catalog NL/SQL sandbox (which keeps
`enable_external_access = false`):
- Allows querying Parquet / CSV / JSONL dataset manifests either inside the
  project's approved roots OR via remote S3 / R2 / GCS / HTTPS URIs using
  DuckDB's `httpfs` extension.
- Enforces strict read-only SQL validation (blocks COPY, EXPORT, ATTACH, INSTALL,
  PRAGMA, CALL, CREATE, DROP, INSERT, UPDATE, DELETE, LOAD, SET, semicolon chaining).
- Credentials (if supplied for S3/R2/MinIO) are scoped exclusively to the ephemeral
  in-memory connection and never logged or persisted.
"""

from __future__ import annotations

import re
import time
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import duckdb


_FORBIDDEN_HTTPFS_SQL = re.compile(
    r"\b(COPY|EXPORT|IMPORT|ATTACH|DETACH|CREATE|DROP|ALTER|INSERT|UPDATE|DELETE|MERGE|"
    r"PRAGMA|INSTALL|LOAD|SET|RESET|CALL|EXECUTE|PREPARE|FORCE|CHECKPOINT|VACUUM|"
    r"READ_TEXT|READ_BLOB|GLOB|LS|SHELL|SYSTEM|HTTP_GET)\b",
    re.IGNORECASE,
)

_ALLOWED_REMOTE_SCHEMES = {"s3", "s3a", "r2", "gcs", "gs", "http", "https"}


def validate_httpfs_where_or_select(sql_filter: str) -> str:
    """Validate optional WHERE expression for remote Parquet/CSV queries."""
    cleaned = sql_filter.strip()
    if not cleaned:
        return "TRUE"
    if ";" in cleaned or "--" in cleaned or "/*" in cleaned or "*/" in cleaned:
        raise ValueError("Forbidden SQL comment or statement terminator in filter")
    if _FORBIDDEN_HTTPFS_SQL.search(cleaned):
        raise ValueError("Forbidden DuckDB keyword in read-only filter expression")
    if len(cleaned) > 1000:
        raise ValueError("Filter expression too long (max 1000 chars)")
    return cleaned


def _detect_reader_fn(uri: str) -> str:
    low = uri.lower().split("?", 1)[0]
    if low.endswith(".csv") or low.endswith(".tsv"):
        return "read_csv_auto"
    if low.endswith(".jsonl") or low.endswith(".ndjson") or low.endswith(".json"):
        return "read_json_auto"
    return "read_parquet"


def query_parquet_or_cloud_uri(
    *,
    uri: str,
    where_clause: str = "",
    columns: list[str] | None = None,
    limit: int = 100,
    s3_region: str = "",
    s3_endpoint: str = "",
    s3_access_key_id: str = "",
    s3_secret_access_key: str = "",
    s3_use_ssl: bool = True,
    s3_url_style: str = "path",
    allowed_local_roots: list[Path] | None = None,
) -> dict[str, Any]:
    """Execute a safe read-only DuckDB query against a local or remote S3/R2/GCS/HTTPS Parquet/CSV/JSONL URI."""
    t0 = time.perf_counter()
    uri_clean = uri.strip()
    if not uri_clean:
        raise ValueError("uri cannot be empty")
    if "'" in uri_clean or ";" in uri_clean:
        raise ValueError("Invalid characters in URI")

    parsed = urlparse(uri_clean)
    scheme = (parsed.scheme or "").lower()
    is_remote = scheme in _ALLOWED_REMOTE_SCHEMES

    if not is_remote:
        # Must resolve strictly inside an approved project root!
        p = Path(uri_clean).expanduser().resolve()
        if allowed_local_roots is not None:
            ok = False
            for r in allowed_local_roots:
                try:
                    p.relative_to(r.resolve())
                    ok = True
                    break
                except ValueError:
                    continue
            if not ok:
                raise ValueError("Local URI must reside inside an approved project root directory")
        if not p.exists():
            raise FileNotFoundError(f"Local dataset file not found: {p}")
        target_uri = str(p)
    else:
        target_uri = uri_clean

    where_sql = validate_httpfs_where_or_select(where_clause)
    limit = max(1, min(int(limit), 1000))

    col_sql = "*"
    if columns:
        safe_cols = []
        for c in columns:
            c_clean = c.strip()
            if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", c_clean):
                raise ValueError(f"Invalid column identifier: {c!r}")
            safe_cols.append(f'"{c_clean}"')
        if safe_cols:
            col_sql = ", ".join(safe_cols)

    reader_fn = _detect_reader_fn(target_uri)
    con = duckdb.connect(":memory:")
    httpfs_loaded = False
    try:
        if is_remote:
            try:
                con.execute("LOAD httpfs;")
                httpfs_loaded = True
            except Exception as exc:
                raise RuntimeError(
                    f"DuckDB httpfs extension is not available in this offline environment ({exc}). "
                    "Pre-install httpfs in your Docker image (`duckdb -c 'INSTALL httpfs;'`) for remote S3/R2/HTTPS queries."
                ) from exc
            if s3_region:
                con.execute("SET s3_region = ?;", [s3_region])
            if s3_endpoint:
                con.execute("SET s3_endpoint = ?;", [s3_endpoint])
            if s3_access_key_id:
                con.execute("SET s3_access_key_id = ?;", [s3_access_key_id])
            if s3_secret_access_key:
                con.execute("SET s3_secret_access_key = ?;", [s3_secret_access_key])
            con.execute(f"SET s3_use_ssl = {'true' if s3_use_ssl else 'false'};")
            if s3_url_style in {"path", "vhost"}:
                con.execute("SET s3_url_style = ?;", [s3_url_style])

        # Load schema + total matching rows + limited preview rows
        rel = con.execute(f"SELECT {col_sql} FROM {reader_fn}(?) WHERE {where_sql} LIMIT {limit}", [target_uri])
        col_names = [d[0] for d in (rel.description or [])]
        raw_rows = rel.fetchall()
        total_matching = int(
            con.execute(f"SELECT COUNT(*) FROM {reader_fn}(?) WHERE {where_sql}", [target_uri]).fetchone()[0]
        )

        # Convert rows to JSON-safe Python dicts (truncating large binary/vector blobs gracefully)
        items: list[dict[str, Any]] = []
        for r in raw_rows:
            rec: dict[str, Any] = {}
            for k, v in zip(col_names, r):
                if isinstance(v, (bytes, bytearray, memoryview)):
                    rec[k] = f"<{len(v)} bytes>"
                elif isinstance(v, list) and len(v) > 12:
                    rec[k] = f"<vector len={len(v)}>"
                else:
                    rec[k] = v
            items.append(rec)

        return {
            "uri": uri_clean,
            "is_remote": is_remote,
            "httpfs_loaded": httpfs_loaded,
            "reader": reader_fn,
            "where_sql": where_sql,
            "columns": col_names,
            "total_matching": total_matching,
            "returned_rows": len(items),
            "rows": items,
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }
    finally:
        con.close()
