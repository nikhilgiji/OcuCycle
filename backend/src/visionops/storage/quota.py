"""Atomic cross-process project & model storage quota ledger (R03).

Provides SQLite WAL `BEGIN IMMEDIATE` serialized storage reservations shared across
all threads and OS worker processes using the same `state_dir`. Unifies a project's
storage ceiling across BOTH `input_root` and `output_root` (including generated job
and inference outputs), and separates global shared `models_dir` storage explicitly.
"""
from __future__ import annotations

import os
import sqlite3
import threading
import time
from collections.abc import Sequence
from pathlib import Path

INFLIGHT_UPLOAD_TEMP_PREFIXES: tuple[str, ...] = (
    ".upload_",
    ".cfg_",
    ".mdl_",
    ".upload_3d_",
)


class StorageQuotaExceededError(Exception):
    """Raised when an atomic storage reservation or pre-flight check exceeds its ceiling."""

    def __init__(
        self,
        message: str,
        *,
        scope_key: str,
        quota_limit: int,
        disk_bytes: int,
        reserved_bytes: int,
        requested_bytes: int,
    ) -> None:
        super().__init__(message)
        self.scope_key = scope_key
        self.quota_limit = quota_limit
        self.disk_bytes = disk_bytes
        self.reserved_bytes = reserved_bytes
        self.requested_bytes = requested_bytes


def compute_committed_directory_bytes(root: Path) -> int:
    """Walk `root` summing committed non-symlink file sizes while ignoring in-flight temp files.

    In-flight upload temp files (`.upload_*`, `.cfg_*`, `.mdl_*`, `.upload_3d_*`) are
    accounted for inside `storage_quota_reservations` so they are never double-counted.
    """
    if not root.exists():
        return 0
    total = 0
    for dirpath, _dirnames, filenames in os.walk(root, followlinks=False):
        for fname in filenames:
            if fname.startswith(INFLIGHT_UPLOAD_TEMP_PREFIXES):
                continue
            p = Path(dirpath) / fname
            try:
                if not p.is_symlink():
                    total += p.stat().st_size
            except OSError:
                continue
    return total


def _dedupe_roots(roots: Sequence[Path]) -> list[Path]:
    """Resolve and drop duplicate or nested roots so files are never double-counted."""
    resolved = sorted({p.resolve() for p in roots}, key=lambda x: len(x.parts))
    unique: list[Path] = []
    for cand in resolved:
        if any(cand == existing or cand.is_relative_to(existing) for existing in unique):
            continue
        unique.append(cand)
    return unique


class ProjectStorageQuotaLedger:
    """Cross-process atomic storage reservation ledger backed by SQLite WAL."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = db_path.resolve()
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(
            str(self.db_path),
            timeout=15.0,
            isolation_level=None,  # explicit BEGIN IMMEDIATE / COMMIT / ROLLBACK
        )
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA synchronous=NORMAL")
        conn.execute("PRAGMA busy_timeout=15000")
        return conn

    def _init_schema(self) -> None:
        with self._lock:
            conn = self._connect()
            try:
                conn.execute("BEGIN IMMEDIATE")
                conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS storage_quota_reservations (
                        reservation_id TEXT PRIMARY KEY,
                        scope_key TEXT NOT NULL,
                        reserved_bytes INTEGER NOT NULL DEFAULT 0,
                        expires_at REAL NOT NULL,
                        updated_at REAL NOT NULL
                    )
                    """
                )
                conn.execute(
                    "CREATE INDEX IF NOT EXISTS idx_quota_scope ON storage_quota_reservations(scope_key)"
                )
                conn.execute("COMMIT")
            except Exception:
                try:
                    conn.execute("ROLLBACK")
                except Exception:
                    pass
                raise
            finally:
                conn.close()

    def reserve(
        self,
        *,
        reservation_id: str,
        scope_key: str,
        roots: Sequence[Path],
        delta_bytes: int,
        quota_limit: int,
        ttl_seconds: float = 360.0,
    ) -> dict[str, int]:
        """Atomically reserve `delta_bytes` under `scope_key` across all processes & roots."""
        delta = max(0, int(delta_bytes))
        limit = max(1, int(quota_limit))
        unique_roots = _dedupe_roots(roots)
        now = time.time()
        expires_at = now + max(10.0, float(ttl_seconds))

        with self._lock:
            conn = self._connect()
            try:
                conn.execute("BEGIN IMMEDIATE")
                # Reap crashed/stale reservations before accounting
                conn.execute("DELETE FROM storage_quota_reservations WHERE expires_at < ?", (now,))

                disk_bytes = sum(compute_committed_directory_bytes(r) for r in unique_roots)
                row_other = conn.execute(
                    "SELECT COALESCE(SUM(reserved_bytes), 0) FROM storage_quota_reservations "
                    "WHERE scope_key = ? AND reservation_id != ?",
                    (scope_key, reservation_id),
                ).fetchone()
                other_reserved = int(row_other[0]) if row_other else 0

                row_self = conn.execute(
                    "SELECT COALESCE(reserved_bytes, 0) FROM storage_quota_reservations WHERE reservation_id = ?",
                    (reservation_id,),
                ).fetchone()
                self_reserved = int(row_self[0]) if row_self else 0

                projected_total = disk_bytes + other_reserved + self_reserved + delta
                if projected_total > limit:
                    conn.execute("ROLLBACK")
                    raise StorageQuotaExceededError(
                        f"Storage quota exceeded for {scope_key} ({limit} bytes limit; "
                        f"committed={disk_bytes}, active_reserved={other_reserved + self_reserved}, requested={delta})",
                        scope_key=scope_key,
                        quota_limit=limit,
                        disk_bytes=disk_bytes,
                        reserved_bytes=other_reserved + self_reserved,
                        requested_bytes=delta,
                    )

                new_self = self_reserved + delta
                conn.execute(
                    """
                    INSERT INTO storage_quota_reservations (reservation_id, scope_key, reserved_bytes, expires_at, updated_at)
                    VALUES (?, ?, ?, ?, ?)
                    ON CONFLICT(reservation_id) DO UPDATE SET
                        reserved_bytes = excluded.reserved_bytes,
                        expires_at = excluded.expires_at,
                        updated_at = excluded.updated_at
                    """,
                    (reservation_id, scope_key, new_self, expires_at, now),
                )
                conn.execute("COMMIT")
                return {
                    "disk_bytes": disk_bytes,
                    "other_reserved_bytes": other_reserved,
                    "self_reserved_bytes": new_self,
                    "quota_limit": limit,
                }
            except StorageQuotaExceededError:
                raise
            except Exception:
                try:
                    conn.execute("ROLLBACK")
                except Exception:
                    pass
                raise
            finally:
                conn.close()

    def release(self, reservation_id: str) -> None:
        """Atomically release a reservation after commit, cancellation, timeout, or error."""
        with self._lock:
            conn = self._connect()
            try:
                conn.execute("BEGIN IMMEDIATE")
                conn.execute(
                    "DELETE FROM storage_quota_reservations WHERE reservation_id = ?",
                    (reservation_id,),
                )
                conn.execute("COMMIT")
            except Exception:
                try:
                    conn.execute("ROLLBACK")
                except Exception:
                    pass
            finally:
                conn.close()

    def check_available(
        self,
        *,
        scope_key: str,
        roots: Sequence[Path],
        quota_limit: int,
        required_bytes: int = 1,
    ) -> dict[str, int]:
        """Pre-flight quota check for output-generating jobs and inference runs."""
        limit = max(1, int(quota_limit))
        req = max(0, int(required_bytes))
        unique_roots = _dedupe_roots(roots)
        now = time.time()

        with self._lock:
            conn = self._connect()
            try:
                conn.execute("BEGIN IMMEDIATE")
                conn.execute("DELETE FROM storage_quota_reservations WHERE expires_at < ?", (now,))
                disk_bytes = sum(compute_committed_directory_bytes(r) for r in unique_roots)
                row = conn.execute(
                    "SELECT COALESCE(SUM(reserved_bytes), 0) FROM storage_quota_reservations WHERE scope_key = ?",
                    (scope_key,),
                ).fetchone()
                active_reserved = int(row[0]) if row else 0
                conn.execute("COMMIT")
                if disk_bytes + active_reserved + req > limit:
                    raise StorageQuotaExceededError(
                        f"Project storage quota exceeded for {scope_key} ({limit} bytes limit)",
                        scope_key=scope_key,
                        quota_limit=limit,
                        disk_bytes=disk_bytes,
                        reserved_bytes=active_reserved,
                        requested_bytes=req,
                    )
                return {
                    "disk_bytes": disk_bytes,
                    "active_reserved_bytes": active_reserved,
                    "available_bytes": max(0, limit - disk_bytes - active_reserved),
                    "quota_limit": limit,
                }
            except StorageQuotaExceededError:
                raise
            except Exception:
                try:
                    conn.execute("ROLLBACK")
                except Exception:
                    pass
                raise
            finally:
                conn.close()

    def get_usage(self, *, scope_key: str, roots: Sequence[Path]) -> dict[str, int]:
        """Return current committed disk usage and active cross-process reservations."""
        unique_roots = _dedupe_roots(roots)
        now = time.time()
        with self._lock:
            conn = self._connect()
            try:
                conn.execute("BEGIN IMMEDIATE")
                conn.execute("DELETE FROM storage_quota_reservations WHERE expires_at < ?", (now,))
                disk_bytes = sum(compute_committed_directory_bytes(r) for r in unique_roots)
                row = conn.execute(
                    "SELECT COALESCE(SUM(reserved_bytes), 0) FROM storage_quota_reservations WHERE scope_key = ?",
                    (scope_key,),
                ).fetchone()
                active_reserved = int(row[0]) if row else 0
                conn.execute("COMMIT")
                return {
                    "disk_bytes": disk_bytes,
                    "active_reserved_bytes": active_reserved,
                    "total_accounted_bytes": disk_bytes + active_reserved,
                }
            finally:
                conn.close()
