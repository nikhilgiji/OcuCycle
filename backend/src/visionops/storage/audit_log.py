"""Append-only cryptographic (SHA-256 hash-chained) Security Audit Log for OcuCycle.

Records security-sensitive events across Team RBAC, API key lifecycle, PII redaction
receipts, VisionVCS merges/resets, dataset exports, and explicit legacy pickle opt-ins.
Each JSONL line chains its SHA-256 digest to the previous line so any post-hoc deletion,
reordering, or modification is cryptographically detectable via ``verify_chain()``.
"""

from __future__ import annotations

import hashlib
import json
import os
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

GENESIS_HASH = "GENESIS"

_SENSITIVE_KEY_FRAGMENTS = (
    "password",
    "secret",
    "token",
    "api_key",
    "authorization",
    "private_key",
    "credential",
)


def _sanitize_details(value: Any) -> Any:
    """Recursively strip secret values so credentials never enter the audit trail."""
    if isinstance(value, dict):
        out: dict[str, Any] = {}
        for k, v in value.items():
            kl = str(k).lower()
            if any(frag in kl for frag in _SENSITIVE_KEY_FRAGMENTS) and not kl.endswith(
                ("_id", "_prefix", "_name", "_count", "_sha256", "_hash", "_mode")
            ):
                out[str(k)] = "[REDACTED]"
            else:
                out[str(k)] = _sanitize_details(v)
        return out
    if isinstance(value, list):
        return [_sanitize_details(item) for item in value[:100]]
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return str(value)


def _compute_entry_hash(payload_without_hash: dict[str, Any]) -> str:
    canonical = json.dumps(payload_without_hash, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


class SecurityAuditLog:
    """Thread-safe, append-only hash-chained JSONL security audit trail."""

    def __init__(self, log_path: Path) -> None:
        self.log_path = Path(log_path).resolve()
        self._lock = threading.Lock()

    def _read_tail_state(self) -> tuple[int, str]:
        if not self.log_path.is_file():
            return 0, GENESIS_HASH
        last_seq = 0
        last_hash = GENESIS_HASH
        with self.log_path.open("r", encoding="utf-8") as fh:
            for raw_line in fh:
                line = raw_line.strip()
                if not line:
                    continue
                rec = json.loads(line)
                last_seq = int(rec.get("seq") or (last_seq + 1))
                last_hash = str(rec.get("entry_hash") or GENESIS_HASH)
        return last_seq, last_hash

    def append(
        self,
        event_type: str,
        *,
        actor: str = "local",
        project_id: str = "default",
        details: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Append a signed hash-chained entry with fsync durability."""
        with self._lock:
            self.log_path.parent.mkdir(parents=True, exist_ok=True)
            last_seq, prev_hash = self._read_tail_state()
            base_record: dict[str, Any] = {
                "seq": last_seq + 1,
                "ts_utc": datetime.now(timezone.utc).isoformat(),
                "event_type": str(event_type).strip() or "unknown",
                "actor": str(actor or "local").strip() or "local",
                "project_id": str(project_id or "default").strip() or "default",
                "details": _sanitize_details(details or {}),
                "prev_hash": prev_hash,
            }
            entry_hash = _compute_entry_hash(base_record)
            record = {**base_record, "entry_hash": entry_hash}
            line = json.dumps(record, sort_keys=True, separators=(",", ":"), ensure_ascii=True) + "\n"
            with self.log_path.open("a", encoding="utf-8") as fh:
                fh.write(line)
                fh.flush()
                os.fsync(fh.fileno())
            return record

    def list_entries(
        self,
        *,
        limit: int = 100,
        event_type: str | None = None,
        project_id: str | None = None,
    ) -> dict[str, Any]:
        """Return newest-first matching audit entries."""
        with self._lock:
            if not self.log_path.is_file():
                return {"log_path": str(self.log_path), "total": 0, "count": 0, "items": []}
            entries: list[dict[str, Any]] = []
            with self.log_path.open("r", encoding="utf-8") as fh:
                for raw_line in fh:
                    line = raw_line.strip()
                    if not line:
                        continue
                    try:
                        rec = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    if event_type and rec.get("event_type") != event_type:
                        continue
                    if project_id and rec.get("project_id") != project_id:
                        continue
                    entries.append(rec)
            entries.reverse()
            capped = entries[: max(1, min(int(limit), 2000))]
            return {
                "log_path": str(self.log_path),
                "total": len(entries),
                "count": len(capped),
                "items": capped,
            }

    def verify_chain(self) -> dict[str, Any]:
        """Cryptographically verify sequence continuity and SHA-256 hash links for every entry."""
        with self._lock:
            if not self.log_path.is_file():
                return {
                    "valid": True,
                    "total_entries": 0,
                    "head_hash": GENESIS_HASH,
                    "log_path": str(self.log_path),
                    "errors": [],
                }
            expected_seq = 1
            expected_prev = GENESIS_HASH
            head_hash = GENESIS_HASH
            total = 0
            errors: list[dict[str, Any]] = []

            with self.log_path.open("r", encoding="utf-8") as fh:
                for line_no, raw_line in enumerate(fh, start=1):
                    line = raw_line.strip()
                    if not line:
                        continue
                    total += 1
                    try:
                        rec = json.loads(line)
                    except json.JSONDecodeError as exc:
                        errors.append({"line": line_no, "error": f"malformed_json: {exc}"})
                        continue

                    stored_hash = rec.get("entry_hash")
                    base = {k: v for k, v in rec.items() if k != "entry_hash"}
                    recomputed = _compute_entry_hash(base)

                    if rec.get("seq") != expected_seq:
                        errors.append(
                            {
                                "line": line_no,
                                "error": "seq_mismatch",
                                "expected": expected_seq,
                                "actual": rec.get("seq"),
                            }
                        )
                    if rec.get("prev_hash") != expected_prev:
                        errors.append(
                            {
                                "line": line_no,
                                "error": "prev_hash_mismatch",
                                "expected": expected_prev,
                                "actual": rec.get("prev_hash"),
                            }
                        )
                    if stored_hash != recomputed:
                        errors.append(
                            {
                                "line": line_no,
                                "error": "entry_hash_mismatch",
                                "expected": recomputed,
                                "actual": stored_hash,
                            }
                        )

                    expected_seq += 1
                    expected_prev = str(stored_hash or "")
                    head_hash = expected_prev

            return {
                "valid": len(errors) == 0,
                "total_entries": total,
                "head_hash": head_hash,
                "log_path": str(self.log_path),
                "errors": errors,
            }
