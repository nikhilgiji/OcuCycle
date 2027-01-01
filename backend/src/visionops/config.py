"""Application configuration and approved root definitions."""

from __future__ import annotations

import os
import re
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

FORBIDDEN_BROWSE_SEGMENTS: frozenset[str] = frozenset(
    {
        ".ssh",
        ".aws",
        ".gnupg",
        ".kube",
        ".docker",
        ".config",
        ".env",
        "keychains",
        "appdata",
    }
)
_FORBIDDEN_SYSTEM_PREFIXES: tuple[Path, ...] = (
    Path("/etc"),
    Path("/private/etc"),
    Path("/proc"),
    Path("/sys"),
    Path("/dev"),
    Path("/var/run"),
    Path("/private/var/run"),
    Path("/root"),
    Path("/System"),
)

from pydantic import model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


@dataclass(frozen=True)
class RootConfig:
    alias: str
    path: Path
    read_only: bool
    description: str


class Settings(BaseSettings):
    """OcuCycle configuration supporting primary `OCUCYCLE_*` env vars (with legacy `VISIONOPS_*` fallback)."""

    model_config = SettingsConfigDict(
        env_prefix="OCUCYCLE_",
        env_file=".env",
        extra="ignore",
    )

    @model_validator(mode="before")
    @classmethod
    def _accept_legacy_visionops_env(cls, data: Any) -> Any:
        if not isinstance(data, dict):
            return data
        merged = dict(data)
        for field_name in cls.model_fields:
            if field_name in merged and merged[field_name] is not None:
                continue
            ocu_key = f"OCUCYCLE_{field_name.upper()}"
            leg_key = f"VISIONOPS_{field_name.upper()}"
            if ocu_key not in os.environ and leg_key in os.environ:
                merged[field_name] = os.environ[leg_key]
        return merged

    app_name: str = "OcuCycle"
    host: str = "127.0.0.1"
    port: int = 8080
    input_root: Path = Path("./data/input")
    output_root: Path = Path("./data/output")
    state_dir: Path = Path("./var/state")
    models_dir: Path = Path("./models")
    database_url: str | None = None
    worker_poll_seconds: float = 0.5
    lease_seconds: int = 30
    max_scan_entries: int = 2000
    max_upload_bytes: int = 500 * 1024 * 1024  # 500 MB default upload cap
    cache_max_gb: float = 10.0  # Global disk quota for thumbnails + posters + 720p proxies (VISIONOPS_CACHE_MAX_GB)
    thumbnail_cache_max_mb: int = 2048  # 2 GB sharded thumbnail LRU sub-budget
    proxy_cache_max_mb: int = 4096  # 4 GB video proxy LRU sub-budget
    cache_evict_interval_seconds: int = 300  # Periodic background LRU sweep interval
    catalog_scan_batch_size: int = 2500  # Rows per transaction during streaming indexing (V3.0)
    allow_local_absolute_paths: bool = False  # Opt-in for local desktop absolute output paths
    # Team Collaboration, RBAC & Deployment Mode (V3.5 / V4.1 Security Hardening)
    auth_mode: str = "off"  # "off" (single-user local) | "local" (built-in accounts + JWT/API keys) | "proxy" (SSO header)
    jwt_secret: str | None = None
    bootstrap_token: str | None = None  # Out-of-band single-use secret for first admin bootstrap (S02)
    session_ttl_hours: int = 72
    proxy_user_header: str = "X-Forwarded-User"
    proxy_email_header: str = "X-Forwarded-Email"
    trusted_proxy_cidrs: str = "127.0.0.1/32,::1/128"  # Peer CIDR allowlist for auth_mode=proxy & XFF (S03)
    proxy_shared_secret: str | None = None  # Optional X-OcuCycle-Proxy-Secret checked in proxy mode (S03)
    auth_max_failed_attempts: int = 5  # Failed login/bootstrap attempts before lockout (S04)
    auth_rate_window_seconds: int = 900  # 15-minute sliding window for auth throttle (S04)
    auth_lockout_base_seconds: int = 30  # Exponential backoff base lockout in seconds (S04)
    max_diagnostic_export_bytes: int = 256 * 1024  # 256 KiB default tail cap on diagnostic export (S05)
    max_project_storage_bytes: int = 20 * 1024 * 1024 * 1024  # 20 GiB unified per-project storage ceiling (input + output) (S08/R03)
    max_model_storage_bytes: int = 50 * 1024 * 1024 * 1024  # 50 GiB global shared models directory ceiling (R03)
    max_concurrent_uploads: int = 4  # Bounded concurrent upload streams (S08)
    upload_timeout_seconds: float = 300.0  # Interruptible wall-clock upload stream deadline (S08/R02)
    body_receive_timeout_seconds: float = 15.0  # Absolute ASGI receive deadline for JSON/auth bodies (R01)
    max_concurrent_inference: int = 2  # Concurrency cap for synchronous predict endpoints (S08)
    max_predict_batch_size: int = 64  # Max frames/images per synchronous predict request (S08)
    server_mode: str = "local"  # "local" | "docker" | "team"
    browse_roots: str = ""  # Optional comma-separated Label=/abs/path mounts (e.g. Downloads=/host/Downloads or NAS=/mnt/nas)
    sam2_checkpoint: Path = Path("./models/sam2.1_hiera_large.pt")
    sam2_config: str = "configs/sam2.1/sam2.1_hiera_l.yaml"

    def parsed_browse_roots(self) -> list[tuple[str, str, Path]]:
        """Parse and security-filter OCUCYCLE_BROWSE_ROOTS (Label=/abs/path pairs)."""
        raw = (self.browse_roots or "").strip()
        if not raw:
            return []
        reserved = {"output", "input", "project", "data", "models"}
        seen: set[str] = set()
        results: list[tuple[str, str, Path]] = []
        for item in re.split(r"[,;]+", raw):
            token = item.strip()
            if not token:
                continue
            if "=" in token:
                label_raw, path_raw = token.split("=", 1)
                label = label_raw.strip()
                path_str = path_raw.strip()
            else:
                path_str = token
                label = Path(path_str).name or "Local"
            if not path_str:
                continue
            slug = re.sub(r"[^a-z0-9_-]+", "_", label.lower()).strip("_") or "host"
            if slug in reserved or slug in seen:
                continue
            try:
                resolved = Path(path_str).expanduser().resolve()
            except OSError:
                continue
            # Never expose filesystem root or OS credential / system trees.
            # On Windows, OS temp dirs live under C:\Users\<user>\AppData\Local\Temp;
            # evaluate forbidden segments on the path relative to tempdir when inside it,
            # while still blocking AppData everywhere else (including AppData\Roaming).
            if resolved == resolved.parent:
                continue
            check_parts = resolved.parts
            try:
                tmp_root = Path(tempfile.gettempdir()).resolve()
                if resolved != tmp_root and tmp_root in resolved.parents:
                    check_parts = resolved.relative_to(tmp_root).parts
            except OSError:
                pass
            if any(part.lower() in FORBIDDEN_BROWSE_SEGMENTS for part in check_parts):
                continue
            if any(resolved == prefix or prefix in resolved.parents for prefix in _FORBIDDEN_SYSTEM_PREFIXES):
                continue
            if not resolved.exists() or not resolved.is_dir():
                continue
            seen.add(slug)
            results.append((slug, label or slug.title(), resolved))
        return results

    @property
    def db_path(self) -> Path:
        return self.state_dir.resolve() / "visionops.db"

    @property
    def effective_database_url(self) -> str:
        if self.database_url:
            return self.database_url
        return f"sqlite:///{self.db_path}"

    @property
    def effective_cache_max_bytes(self) -> int:
        """Total global disk cache budget in bytes driven by VISIONOPS_CACHE_MAX_GB."""
        gb = max(0.01, float(self.cache_max_gb))
        return int(gb * 1024 * 1024 * 1024)

    @property
    def effective_thumb_cache_max_bytes(self) -> int:
        return min(int(self.thumbnail_cache_max_mb * 1024 * 1024), self.effective_cache_max_bytes)

    @property
    def effective_proxy_cache_max_bytes(self) -> int:
        return min(int(self.proxy_cache_max_mb * 1024 * 1024), self.effective_cache_max_bytes)

    def get_roots(self) -> dict[str, RootConfig]:
        return {
            "input": RootConfig(
                alias="input",
                path=self.input_root.resolve(),
                read_only=True,
                description="Approved read-only input media root",
            ),
            "output": RootConfig(
                alias="output",
                path=self.output_root.resolve(),
                read_only=False,
                description="Approved writable dataset output root",
            ),
        }

    def ensure_local_dirs(self) -> None:
        self.state_dir.resolve().mkdir(parents=True, exist_ok=True)
        self.input_root.resolve().mkdir(parents=True, exist_ok=True)
        self.output_root.resolve().mkdir(parents=True, exist_ok=True)
        self.models_dir.resolve().mkdir(parents=True, exist_ok=True)
