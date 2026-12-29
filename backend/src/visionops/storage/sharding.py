"""High-Speed Content-Addressed Blob Store, WebDataset (.tar) Sharding & Columnar Metadata Exports (F012/F050/F052/F053/F080/F092)."""

from __future__ import annotations

import csv
import hashlib
import io
import json
import os
import sqlite3
import tarfile
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal


def _utcnow_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def get_preferred_hash_algorithm(requested: str = "auto") -> str:
    req = requested.strip().lower()
    if req == "sha256":
        return "sha256"
    if req in {"blake3", "auto"}:
        try:
            import blake3  # type: ignore[import-not-found]  # noqa: F401
            return "blake3"
        except ImportError:
            return "blake2b"
    if req == "blake2b":
        return "blake2b"
    raise ValueError(f"Unsupported hash algorithm: {requested!r}. Allowed: auto, blake3, blake2b, sha256")


def fast_hash_bytes(data: bytes, algorithm: str = "auto") -> tuple[str, str]:
    algo = get_preferred_hash_algorithm(algorithm)
    if algo == "blake3":
        import blake3  # type: ignore[import-not-found]

        return algo, blake3.blake3(data).hexdigest()
    if algo == "blake2b":
        return algo, hashlib.blake2b(data, digest_size=32).hexdigest()
    return "sha256", hashlib.sha256(data).hexdigest()


def fast_hash_file(path: Path, algorithm: str = "auto", chunk_size: int = 1024 * 1024) -> tuple[str, str]:
    algo = get_preferred_hash_algorithm(algorithm)
    if algo == "blake3":
        import blake3  # type: ignore[import-not-found]

        h = blake3.blake3()
        with path.open("rb") as fh:
            while True:
                buf = fh.read(chunk_size)
                if not buf:
                    break
                h.update(buf)
        return algo, h.hexdigest()

    h_std = hashlib.blake2b(digest_size=32) if algo == "blake2b" else hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            buf = fh.read(chunk_size)
            if not buf:
                break
            h_std.update(buf)
    return algo, h_std.hexdigest()


def sanitize_csv_cell(val: Any) -> str:
    """RFC-4180 + spreadsheet formula-injection protection (=, +, -, @, tab, CR)."""
    s = "" if val is None else str(val)
    if s and s[0] in ("=", "+", "-", "@", "\t", "\r"):
        return "'" + s
    return s


class ContentAddressedBlobStore:
    """Immutable digest-sharded content-addressed object store with atomic fsync publish, fsck, and safe GC (F012/F092)."""

    def __init__(self, store_root: Path) -> None:
        self.root = store_root.resolve()
        self.objects_dir = self.root / "objects"
        self.tmp_dir = self.root / "tmp"
        self.refs_file = self.root / "blob_refs.json"
        self.objects_dir.mkdir(parents=True, exist_ok=True)
        self.tmp_dir.mkdir(parents=True, exist_ok=True)

    def _blob_path(self, algo: str, digest: str) -> Path:
        return self.objects_dir / algo / digest[:2] / digest

    def _load_refs(self) -> dict[str, dict[str, Any]]:
        if not self.refs_file.exists():
            return {}
        try:
            raw = json.loads(self.refs_file.read_text(encoding="utf-8"))
            return raw if isinstance(raw, dict) else {}
        except Exception:
            return {}

    def _save_refs(self, refs: dict[str, dict[str, Any]]) -> None:
        tmp = self.tmp_dir / f"refs_{uuid.uuid4().hex[:8]}.tmp"
        data = json.dumps(refs, indent=2, sort_keys=True).encode("utf-8")
        with tmp.open("wb") as fh:
            fh.write(data)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, self.refs_file)

    def put_file(self, source_path: Path, *, logical_key: str, algorithm: str = "auto") -> dict[str, Any]:
        algo, digest = fast_hash_file(source_path, algorithm=algorithm)
        dest = self._blob_path(algo, digest)
        dest.parent.mkdir(parents=True, exist_ok=True)
        size_bytes = source_path.stat().st_size

        deduplicated = dest.exists() and dest.is_file()
        if not deduplicated:
            tmp = self.tmp_dir / f"{digest}_{uuid.uuid4().hex[:8]}.tmp"
            try:
                with source_path.open("rb") as src_fh, tmp.open("wb") as dst_fh:
                    while True:
                        chunk = src_fh.read(1024 * 1024)
                        if not chunk:
                            break
                        dst_fh.write(chunk)
                    dst_fh.flush()
                    os.fsync(dst_fh.fileno())
                os.replace(tmp, dest)
            except Exception:
                tmp.unlink(missing_ok=True)
                raise

        return {
            "logical_key": logical_key,
            "algorithm": algo,
            "digest": digest,
            "size_bytes": size_bytes,
            "deduplicated": deduplicated,
            "blob_path": str(dest),
        }

    def ingest_files(
        self,
        items: list[tuple[Path, str]],
        *,
        algorithm: str = "auto",
    ) -> dict[str, Any]:
        t0 = time.perf_counter()
        refs = self._load_refs()
        total_raw_bytes = 0
        unique_written_bytes = 0
        dedup_hits = 0
        records: list[dict[str, Any]] = []
        used_algo = get_preferred_hash_algorithm(algorithm)

        for src_path, rel_key in items:
            if not src_path.exists() or not src_path.is_file():
                continue
            rec = self.put_file(src_path, logical_key=rel_key, algorithm=used_algo)
            total_raw_bytes += rec["size_bytes"]
            if rec["deduplicated"]:
                dedup_hits += 1
            else:
                unique_written_bytes += rec["size_bytes"]
            ref_id = f"{rec['algorithm']}:{rec['digest']}"
            entry = refs.setdefault(ref_id, {"algorithm": rec["algorithm"], "digest": rec["digest"], "size_bytes": rec["size_bytes"], "logical_keys": []})
            if rel_key not in entry["logical_keys"]:
                entry["logical_keys"].append(rel_key)
            records.append(rec)

        self._save_refs(refs)
        elapsed = max(round(time.perf_counter() - t0, 4), 0.0001)
        unique_total_bytes = sum(int(v.get("size_bytes", 0)) for v in refs.values())
        mb_per_sec = round((total_raw_bytes / (1024 * 1024)) / elapsed, 2)

        return {
            "algorithm": used_algo,
            "files_ingested": len(records),
            "deduplicated_hits": dedup_hits,
            "unique_blobs_total": len(refs),
            "raw_bytes_ingested": total_raw_bytes,
            "new_bytes_written": unique_written_bytes,
            "bytes_saved_this_run": max(0, total_raw_bytes - unique_written_bytes),
            "unique_store_bytes": unique_total_bytes,
            "elapsed_seconds": elapsed,
            "throughput_mb_per_sec": mb_per_sec,
        }

    def fsck(self) -> dict[str, Any]:
        """Verify integrity of every stored blob against its content digest (F092)."""
        t0 = time.perf_counter()
        refs = self._load_refs()
        checked = 0
        corrupt: list[dict[str, Any]] = []
        missing: list[dict[str, Any]] = []

        for ref_id, info in refs.items():
            algo = str(info["algorithm"])
            digest = str(info["digest"])
            p = self._blob_path(algo, digest)
            if not p.exists():
                missing.append({"ref": ref_id, "expected_path": str(p)})
                continue
            _, actual = fast_hash_file(p, algorithm=algo)
            checked += 1
            if actual != digest:
                corrupt.append({"ref": ref_id, "expected": digest, "actual": actual})

        # Also count orphan blobs on disk not referenced by refs
        ref_paths = {self._blob_path(str(v["algorithm"]), str(v["digest"])).resolve() for v in refs.values()}
        orphan_count = 0
        orphan_bytes = 0
        for p in self.objects_dir.rglob("*"):
            if p.is_file() and p.resolve() not in ref_paths:
                orphan_count += 1
                orphan_bytes += p.stat().st_size

        return {
            "healthy": len(corrupt) == 0 and len(missing) == 0,
            "blobs_verified": checked,
            "corrupt_count": len(corrupt),
            "missing_count": len(missing),
            "orphan_blobs_count": orphan_count,
            "orphan_bytes": orphan_bytes,
            "corrupt": corrupt[:50],
            "missing": missing[:50],
            "elapsed_seconds": round(time.perf_counter() - t0, 4),
        }

    def gc(self, *, dry_run: bool = True) -> dict[str, Any]:
        """Mark-and-sweep garbage collection of unreferenced blobs (dry-run by default)."""
        refs = self._load_refs()
        ref_paths = {self._blob_path(str(v["algorithm"]), str(v["digest"])).resolve() for v in refs.values()}
        orphans: list[tuple[Path, int]] = []
        for p in self.objects_dir.rglob("*"):
            if p.is_file() and p.resolve() not in ref_paths:
                orphans.append((p, p.stat().st_size))

        reclaimed_bytes = sum(sz for _, sz in orphans)
        removed_count = 0
        if not dry_run:
            for p, _ in orphans:
                p.unlink(missing_ok=True)
                removed_count += 1

        return {
            "dry_run": dry_run,
            "orphan_blobs_found": len(orphans),
            "blobs_removed": removed_count,
            "reclaimable_bytes": reclaimed_bytes,
            "reclaimed_bytes": reclaimed_bytes if not dry_run else 0,
        }


def _build_pytorch_dataloader_snippet(shards_dir: Path, split_name: str = "train") -> str:
    pattern = (shards_dir / f"{split_name}-{{000000..000099}}.tar").as_posix()
    return (
        "# VisionOps Studio × VisionVCS — Zero-Bottleneck WebDataset Streaming DataLoader (BF16/FSDP Ready)\n"
        "import webdataset as wds\n"
        "from torch.utils.data import DataLoader\n\n"
        f'SHARD_URL = "{pattern}"\n'
        "dataset = (\n"
        "    wds.WebDataset(SHARD_URL, shardshuffle=True, resampled=False)\n"
        '    .shuffle(1000)\n'
        '    .decode("pil")\n'
        '    .to_tuple("jpg;png;webp", "json")\n'
        ")\n"
        "loader = DataLoader(dataset, batch_size=64, num_workers=4, pin_memory=True, prefetch_factor=2)\n"
    )


def export_webdataset_shards(
    *,
    items: list[dict[str, Any]],
    output_dir: Path,
    shard_max_mb: float = 100.0,
    hash_algorithm: str = "auto",
    deduplicate_exact: bool = True,
    split_name: str = "train",
    export_parquet: bool = True,
    export_csv: bool = True,
    export_sqlite: bool = True,
) -> dict[str, Any]:
    """Pack image/media records into sequential WebDataset (.tar) shards + Parquet/CSV/SQLite + ROI report (F050/F052/F053)."""
    t0 = time.perf_counter()
    output_dir.mkdir(parents=True, exist_ok=True)
    shards_dir = output_dir / "shards"
    shards_dir.mkdir(parents=True, exist_ok=True)

    max_shard_bytes = max(128 * 1024, int(shard_max_mb * 1024 * 1024))
    used_algo = get_preferred_hash_algorithm(hash_algorithm)

    raw_count = len(items)
    raw_bytes_total = 0
    kept_bytes_total = 0
    seen_digests: set[str] = set()
    exact_dupes_removed = 0

    shard_idx = 0
    current_shard_bytes = 0
    tar_fh: tarfile.TarFile | None = None
    shard_files: list[dict[str, Any]] = []
    manifest_rows: list[dict[str, Any]] = []

    def _open_next_shard() -> tuple[tarfile.TarFile, Path, str]:
        name = f"{split_name}-{shard_idx:06d}.tar"
        path = shards_dir / name
        return tarfile.open(path, "w"), path, name

    cur_tar_path: Path | None = None
    cur_tar_name = ""
    cur_tar_samples = 0

    try:
        for idx, rec in enumerate(items):
            src_path = Path(str(rec["abs_path"]))
            if not src_path.exists() or not src_path.is_file():
                continue
            size_b = src_path.stat().st_size
            raw_bytes_total += size_b
            algo, digest = fast_hash_file(src_path, algorithm=used_algo)

            if deduplicate_exact and digest in seen_digests:
                exact_dupes_removed += 1
                continue
            seen_digests.add(digest)

            if tar_fh is None or (current_shard_bytes > 0 and current_shard_bytes + size_b > max_shard_bytes):
                if tar_fh is not None and cur_tar_path is not None:
                    tar_fh.close()
                    shard_files.append(
                        {
                            "shard_file": cur_tar_name,
                            "samples": cur_tar_samples,
                            "size_bytes": cur_tar_path.stat().st_size,
                        }
                    )
                    shard_idx += 1
                tar_fh, cur_tar_path, cur_tar_name = _open_next_shard()
                current_shard_bytes = 0
                cur_tar_samples = 0

            sample_key = f"{idx:08d}_{digest[:12]}"
            ext = src_path.suffix.lower().lstrip(".") or "jpg"

            # Add raw media entry sequentially into .tar
            tar_info = tar_fh.gettarinfo(str(src_path), arcname=f"{sample_key}.{ext}")
            with src_path.open("rb") as mf:
                tar_fh.addfile(tar_info, mf)

            # Add JSON metadata sidecar entry
            sidecar_meta = {
                "sample_key": sample_key,
                "relative_path": str(rec.get("relative_path", src_path.name)),
                "root_alias": str(rec.get("root_alias", "output")),
                "split": str(rec.get("split", split_name)),
                "hash_algorithm": algo,
                "content_digest": digest,
                "size_bytes": size_b,
                "width": rec.get("width"),
                "height": rec.get("height"),
                "labels": rec.get("labels") or [],
            }
            meta_bytes = json.dumps(sidecar_meta, sort_keys=True).encode("utf-8")
            j_info = tarfile.TarInfo(name=f"{sample_key}.json")
            j_info.size = len(meta_bytes)
            tar_fh.addfile(j_info, io.BytesIO(meta_bytes))

            current_shard_bytes += size_b + len(meta_bytes)
            kept_bytes_total += size_b
            cur_tar_samples += 1

            manifest_rows.append(
                {
                    "sample_key": sample_key,
                    "shard_file": cur_tar_name,
                    "relative_path": sidecar_meta["relative_path"],
                    "root_alias": sidecar_meta["root_alias"],
                    "split": sidecar_meta["split"],
                    "extension": ext,
                    "hash_algorithm": algo,
                    "content_digest": digest,
                    "size_bytes": size_b,
                    "width": rec.get("width") or 0,
                    "height": rec.get("height") or 0,
                }
            )

        if tar_fh is not None and cur_tar_path is not None:
            tar_fh.close()
            tar_fh = None
            shard_files.append(
                {
                    "shard_file": cur_tar_name,
                    "samples": cur_tar_samples,
                    "size_bytes": cur_tar_path.stat().st_size,
                }
            )
    finally:
        if tar_fh is not None:
            tar_fh.close()

    # Write JSONL manifest
    jsonl_path = output_dir / "metadata.jsonl"
    with jsonl_path.open("w", encoding="utf-8") as jfh:
        for row in manifest_rows:
            jfh.write(json.dumps(row, sort_keys=True) + "\n")

    # Write Apache Parquet manifest (Polars fast columnar Rust writer, with PyArrow fallback)
    parquet_path: Path | None = None
    if export_parquet and manifest_rows:
        pq = output_dir / "metadata.parquet"
        try:
            import polars as pl  # type: ignore[import-not-found]

            pl.DataFrame(manifest_rows).write_parquet(str(pq))
            parquet_path = pq
        except ImportError:
            try:
                import pyarrow as pa
                import pyarrow.parquet as pq_writer

                pq_writer.write_table(pa.Table.from_pylist(manifest_rows), str(pq))
                parquet_path = pq
            except ImportError:
                parquet_path = None

    # Write RFC-4180 formula-injection-safe CSV
    csv_path: Path | None = None
    if export_csv and manifest_rows:
        cp = output_dir / "metadata.csv"
        fieldnames = list(manifest_rows[0].keys())
        with cp.open("w", encoding="utf-8", newline="") as cfh:
            writer = csv.writer(cfh)
            writer.writerow(fieldnames)
            for row in manifest_rows:
                writer.writerow([sanitize_csv_cell(row[k]) for k in fieldnames])
        csv_path = cp

    # Write portable SQLite metadata catalog
    sqlite_path: Path | None = None
    if export_sqlite and manifest_rows:
        sp = output_dir / "metadata.sqlite"
        if sp.exists():
            sp.unlink()
        conn = sqlite3.connect(str(sp))
        try:
            conn.execute(
                """
                CREATE TABLE shard_samples (
                    sample_key TEXT PRIMARY KEY,
                    shard_file TEXT NOT NULL,
                    relative_path TEXT NOT NULL,
                    root_alias TEXT NOT NULL,
                    split TEXT NOT NULL,
                    extension TEXT NOT NULL,
                    hash_algorithm TEXT NOT NULL,
                    content_digest TEXT NOT NULL,
                    size_bytes INTEGER NOT NULL,
                    width INTEGER,
                    height INTEGER
                )
                """
            )
            conn.executemany(
                """
                INSERT INTO shard_samples
                (sample_key, shard_file, relative_path, root_alias, split, extension, hash_algorithm, content_digest, size_bytes, width, height)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                [
                    (
                        r["sample_key"],
                        r["shard_file"],
                        r["relative_path"],
                        r["root_alias"],
                        r["split"],
                        r["extension"],
                        r["hash_algorithm"],
                        r["content_digest"],
                        r["size_bytes"],
                        r["width"],
                        r["height"],
                    )
                    for r in manifest_rows
                ],
            )
            conn.execute("CREATE INDEX ix_shard_digest ON shard_samples(content_digest)")
            conn.commit()
        finally:
            conn.close()
        sqlite_path = sp

    # Write PyTorch WebDataset DataLoader snippet
    snippet_text = _build_pytorch_dataloader_snippet(shards_dir, split_name=split_name)
    snippet_path = output_dir / "dataloader_snippet.py"
    snippet_path.write_text(snippet_text, encoding="utf-8")

    # Compute Executive ROI Report (F053)
    elapsed = max(round(time.perf_counter() - t0, 4), 0.0001)
    curated_count = len(manifest_rows)
    redundancy_pct = round((exact_dupes_removed / raw_count) * 100.0, 2) if raw_count > 0 else 0.0
    storage_saved_bytes = max(0, raw_bytes_total - kept_bytes_total)
    # Conservative benchmark model: ~1200 img/sec/GPU across 30 epochs
    est_gpu_hours_saved = round((exact_dupes_removed * 30.0) / (1200.0 * 3600.0), 4)

    roi_report = {
        "generated_at_utc": _utcnow_iso(),
        "hash_algorithm": used_algo,
        "raw_samples": raw_count,
        "curated_samples": curated_count,
        "exact_duplicates_removed": exact_dupes_removed,
        "redundancy_removed_pct": redundancy_pct,
        "raw_bytes": raw_bytes_total,
        "curated_bytes": kept_bytes_total,
        "storage_saved_bytes": storage_saved_bytes,
        "estimated_gpu_hours_saved": est_gpu_hours_saved,
        "shard_count": len(shard_files),
        "elapsed_seconds": elapsed,
        "throughput_samples_per_sec": round(curated_count / elapsed, 1),
    }
    roi_path = output_dir / "roi_report.json"
    roi_path.write_text(json.dumps(roi_report, indent=2), encoding="utf-8")

    return {
        "output_dir": str(output_dir),
        "shards_dir": str(shards_dir),
        "shards": shard_files,
        "manifests": {
            "jsonl": str(jsonl_path),
            "parquet": str(parquet_path) if parquet_path else None,
            "csv": str(csv_path) if csv_path else None,
            "sqlite": str(sqlite_path) if sqlite_path else None,
            "roi_report": str(roi_path),
            "dataloader_snippet": str(snippet_path),
        },
        "roi": roi_report,
        "dataloader_snippet": snippet_text,
    }
