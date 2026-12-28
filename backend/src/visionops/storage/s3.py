"""Optional S3 / S3-compatible (MinIO, R2, GCS-interop) storage connector (OUT-014 & V3 Virtual Cloud Catalog)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator


@dataclass(frozen=True)
class S3Config:
    bucket: str
    prefix: str = ""
    endpoint_url: str | None = None
    region_name: str | None = None
    access_key: str | None = None
    secret_key: str | None = None
    region: str | None = None  # backward-compatible alias for region_name

    @property
    def effective_region(self) -> str | None:
        return self.region_name or self.region or None


def is_boto3_available() -> bool:
    try:
        import boto3  # noqa: F401
        return True
    except ImportError:
        return False


class S3StorageConnector:
    """Thin wrapper over boto3 S3 client; raises a clear error if optional [s3] extra is not installed."""

    def __init__(self, config: S3Config, *, client: Any | None = None) -> None:
        self.config = config
        if client is not None:
            self._client = client
        else:
            try:
                import boto3
            except ImportError as exc:
                raise RuntimeError(
                    "S3 connector requires optional dependency 'boto3'. Install with: uv pip install boto3"
                ) from exc
            kwargs: dict[str, Any] = {
                "endpoint_url": config.endpoint_url or None,
                "region_name": config.effective_region,
            }
            if config.access_key and config.secret_key:
                kwargs["aws_access_key_id"] = config.access_key
                kwargs["aws_secret_access_key"] = config.secret_key
            self._client = boto3.client("s3", **kwargs)

    def _full_prefix(self, sub_prefix: str = "") -> str:
        return "/".join(p.strip("/") for p in (self.config.prefix, sub_prefix) if p.strip("/"))

    def list_objects(
        self,
        sub_prefix: str = "",
        *,
        prefix: str | None = None,
        max_keys: int = 200,
        limit: int | None = None,
    ) -> list[dict[str, Any]]:
        effective_sub = prefix if prefix is not None else sub_prefix
        full_prefix = self._full_prefix(effective_sub)
        cap = limit if limit is not None else max_keys
        resp = self._client.list_objects_v2(
            Bucket=self.config.bucket,
            Prefix=full_prefix,
            MaxKeys=cap,
        )
        return [
            {
                "key": obj["Key"],
                "size_bytes": int(obj.get("Size", 0)),
                "last_modified": str(obj.get("LastModified", "")),
                "etag": str(obj.get("ETag", "")).strip('"'),
            }
            for obj in resp.get("Contents", [])
        ]

    def iter_objects_paginated(self, sub_prefix: str = "", *, page_size: int = 1000) -> Iterator[dict[str, Any]]:
        """Stream all S3 object keys across millions of objects in constant memory via ListObjectsV2 pagination."""
        full_prefix = self._full_prefix(sub_prefix)
        token: str | None = None
        while True:
            req_kwargs: dict[str, Any] = {
                "Bucket": self.config.bucket,
                "Prefix": full_prefix,
                "MaxKeys": max(1, min(int(page_size), 1000)),
            }
            if token:
                req_kwargs["ContinuationToken"] = token
            resp = self._client.list_objects_v2(**req_kwargs)
            for obj in resp.get("Contents", []):
                last_mod = obj.get("LastModified")
                mtime_ns = 0
                if hasattr(last_mod, "timestamp"):
                    mtime_ns = int(last_mod.timestamp() * 1_000_000_000)
                yield {
                    "key": str(obj["Key"]),
                    "size_bytes": int(obj.get("Size", 0)),
                    "mtime_ns": mtime_ns,
                    "etag": str(obj.get("ETag", "")).strip('"'),
                }
            if not resp.get("IsTruncated"):
                break
            token = resp.get("NextContinuationToken")
            if not token:
                break

    def read_object_bytes(self, key: str, *, max_bytes: int = 50 * 1024 * 1024) -> bytes:
        """Read a single S3 object into memory (bounded) for zero-copy thumbnail/preview rendering."""
        resp = self._client.get_object(Bucket=self.config.bucket, Key=key)
        body = resp["Body"]
        try:
            data = body.read(max_bytes + 1)
        finally:
            if hasattr(body, "close"):
                body.close()
        if len(data) > max_bytes:
            raise ValueError(f"Object {key!r} exceeds lazy preview byte cap ({max_bytes} bytes)")
        return bytes(data)

    def download_file(self, key: str, destination: Path) -> Path:
        destination.parent.mkdir(parents=True, exist_ok=True)
        self._client.download_file(self.config.bucket, key, str(destination))
        return destination

    def upload_file(self, source: Path, key: str) -> str:
        self._client.upload_file(str(source), self.config.bucket, key)
        return f"s3://{self.config.bucket}/{key}"
