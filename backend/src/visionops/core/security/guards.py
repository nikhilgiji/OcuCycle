"""Runtime security guards for OcuCycle (Stage 5 Hardening).

Enforces:
1. Pillow decompression-bomb guard (``PIL.Image.MAX_IMAGE_PIXELS``).
2. Strict Zip-Slip / Tar-Slip & archive-bomb validation for ``.zip`` and ``.tar*``.
3. Safe PyTorch weight loading (TorchScript -> ``weights_only=True``; blocks legacy pickle
   unless explicitly opted in via ``allow_unsafe_pickle=True`` or
   ``OCUCYCLE_ALLOW_UNSAFE_PICKLE=1``, logging a prominent warning and audit event).
4. SHA-256 streaming checksum verification for downloaded open-weight checkpoints.
"""

from __future__ import annotations

import hashlib
import hmac
import ipaddress
import logging
import os
import re
import socket
import tarfile
import warnings
import zipfile
from pathlib import Path, PurePosixPath
from typing import TYPE_CHECKING, Any
from urllib.parse import urlparse

if TYPE_CHECKING:
    from visionops.storage.audit_log import SecurityAuditLog

logger = logging.getLogger("ocucycle.security")

# ~89.5 megapixels (Pillow's standard safe threshold; 8K UHD is 33.2 MP).
DEFAULT_MAX_IMAGE_PIXELS = 89_478_485

_WINDOWS_DRIVE_RE = re.compile(r"^[a-zA-Z]:")


class ArchiveSafetyError(ValueError):
    """Raised when an archive member attempts Zip-Slip/Tar-Slip, symlink escape, or bomb expansion."""


class UnsafeWeightDeserializationError(RuntimeError):
    """Raised when loading a legacy pickle-based PyTorch checkpoint without explicit opt-in."""


class SSRFSecurityError(ValueError):
    """Raised when an outbound URL targets a blocked scheme, cloud metadata endpoint, or disallowed host."""


_ALWAYS_BLOCKED_METADATA_HOSTS = {
    "metadata.google.internal",
    "metadata.goog",
    "metadata",
    "instance-data",
    "instance-data.ec2.internal",
}


def _is_cloud_metadata_or_link_local(ip_obj: ipaddress.IPv4Address | ipaddress.IPv6Address) -> bool:
    return bool(
        ip_obj.is_link_local
        or ip_obj.is_multicast
        or ip_obj.is_unspecified
        or str(ip_obj) in {"169.254.169.254", "169.254.170.2", "fd00:ec2::254"}
    )


def validate_outbound_url(url: str, *, allow_private_lan: bool = False) -> str:
    """Validate an outbound HTTP(S) URL against SSRF, non-HTTP schemes, and cloud metadata endpoints.

    Always blocks:
      - Non-http/https schemes (``file://``, ``gopher://``, ``ftp://``, ``data://``, etc.)
      - Cloud metadata & link-local addresses (``169.254.0.0/16``, ``fe80::/10``, ``0.0.0.0``,
        ``metadata.google.internal``, ``fd00:ec2::254``)

    When ``allow_private_lan=False`` (default for remote media ingestion):
      - Also blocks loopback (``127.0.0.0/8``, ``::1``, ``localhost``) and RFC1918 private LAN IPs.
    When ``allow_private_lan=True`` (for explicit local Ollama/vLLM/MLflow/Label Studio endpoints):
      - Permits loopback/RFC1918 while still strictly blocking non-HTTP schemes & cloud metadata.
    """
    raw = (url or "").strip()
    if not raw:
        raise SSRFSecurityError("Outbound URL is empty.")
    if any(ch in raw for ch in ("\r", "\n", "\x00", "\t")):
        raise SSRFSecurityError("Outbound URL contains forbidden control characters.")
    parsed = urlparse(raw)
    scheme = (parsed.scheme or "").lower()
    if scheme not in {"http", "https"}:
        raise SSRFSecurityError(f"Blocked non-HTTP(S) URL scheme: {scheme!r}")
    if parsed.username is not None or parsed.password is not None:
        raise SSRFSecurityError("Outbound URL must not embed userinfo credentials.")

    host = (parsed.hostname or "").strip().lower().rstrip(".")
    if not host:
        raise SSRFSecurityError(f"Outbound URL missing hostname: {raw!r}")
    if host in _ALWAYS_BLOCKED_METADATA_HOSTS:
        raise SSRFSecurityError(f"Blocked cloud metadata hostname: {host!r}")
    if not allow_private_lan and host in {"localhost", "localhost.localdomain"}:
        raise SSRFSecurityError(f"Blocked loopback hostname for SSRF safety: {host!r}")

    # Literal IP check
    try:
        ip_obj = ipaddress.ip_address(host)
    except ValueError:
        ip_obj = None

    if ip_obj is not None:
        if _is_cloud_metadata_or_link_local(ip_obj):
            raise SSRFSecurityError(f"Blocked link-local/metadata IP address: {host!r}")
        if not allow_private_lan and (ip_obj.is_private or ip_obj.is_loopback or ip_obj.is_reserved):
            raise SSRFSecurityError(f"Blocked private/loopback IP address for SSRF safety: {host!r}")
        return raw

    # Best-effort DNS resolution check (catches DNS records pointing to 169.254.169.254 or loopback)
    try:
        infos = socket.getaddrinfo(host, parsed.port or (443 if scheme == "https" else 80), proto=socket.IPPROTO_TCP)
    except OSError:
        infos = []

    for info in infos:
        addr = info[4][0]
        try:
            resolved_ip = ipaddress.ip_address(addr)
        except ValueError:
            continue
        if _is_cloud_metadata_or_link_local(resolved_ip):
            raise SSRFSecurityError(f"Blocked hostname {host!r} resolving to metadata/link-local IP {addr}")
        if not allow_private_lan and (resolved_ip.is_private or resolved_ip.is_loopback or resolved_ip.is_reserved):
            raise SSRFSecurityError(f"Blocked hostname {host!r} resolving to private/loopback IP {addr}")

    return raw


def configure_pil_decompression_guard(max_pixels: int | None = None) -> int:
    """Configure Pillow's global decompression-bomb cap across API and background workers."""
    from PIL import Image

    if max_pixels is None:
        raw_env = (
            os.environ.get("OCUCYCLE_MAX_IMAGE_PIXELS")
            or os.environ.get("VISIONOPS_MAX_IMAGE_PIXELS")
            or ""
        ).strip()
        if raw_env:
            try:
                max_pixels = max(1_000_000, int(raw_env))
            except ValueError:
                max_pixels = DEFAULT_MAX_IMAGE_PIXELS
        else:
            max_pixels = DEFAULT_MAX_IMAGE_PIXELS
    else:
        max_pixels = max(1_000_000, int(max_pixels))

    Image.MAX_IMAGE_PIXELS = max_pixels
    warnings.filterwarnings("error", category=Image.DecompressionBombWarning)
    return max_pixels


def validate_archive_member_path(member_name: str, target_dir: Path | None = None) -> Path:
    """Validate an archive entry path against Zip-Slip / Tar-Slip traversal attacks.

    Rejects NUL bytes, leading slashes, Windows drive letters, UNC paths, and any ``..``
    path segments. When ``target_dir`` is supplied, verifies the canonical resolved path
    remains strictly inside ``target_dir``.
    """
    if not member_name or not isinstance(member_name, str):
        raise ArchiveSafetyError("Archive member path is empty.")
    if "\x00" in member_name:
        raise ArchiveSafetyError(f"Archive member contains NUL byte: {member_name!r}")

    normalized = member_name.replace("\\", "/")
    if normalized.startswith("/") or normalized.startswith("//") or _WINDOWS_DRIVE_RE.match(normalized):
        raise ArchiveSafetyError(f"Absolute or drive-prefixed archive path blocked: {member_name!r}")

    posix = PurePosixPath(normalized)
    safe_parts: list[str] = []
    for part in posix.parts:
        if part in ("", "."):
            continue
        if part == ".." or part.startswith("/") or _WINDOWS_DRIVE_RE.match(part):
            raise ArchiveSafetyError(f"Path traversal blocked in archive member: {member_name!r}")
        safe_parts.append(part)

    if not safe_parts:
        raise ArchiveSafetyError(f"Archive member resolves to empty path: {member_name!r}")

    rel = Path(*safe_parts)
    if target_dir is None:
        return rel

    root = target_dir.resolve()
    dest = (root / rel).resolve()
    try:
        dest.relative_to(root)
    except ValueError as exc:
        raise ArchiveSafetyError(
            f"Archive member {member_name!r} escapes target directory {root}"
        ) from exc
    return dest


def safe_extract_archive(
    archive_path: Path,
    target_dir: Path,
    *,
    max_files: int = 50_000,
    max_total_bytes: int = 2 * 1024 * 1024 * 1024,
) -> dict[str, Any]:
    """Safely extract a ``.zip`` or ``.tar*`` archive with Zip-Slip, symlink, and bomb guards."""
    src = Path(archive_path).resolve()
    dest_root = Path(target_dir).resolve()
    dest_root.mkdir(parents=True, exist_ok=True)

    lower_name = src.name.lower()
    extracted_files = 0
    total_bytes = 0
    chunk_size = 64 * 1024

    if lower_name.endswith(".zip"):
        with zipfile.ZipFile(src, "r") as zf:
            for info in zf.infolist():
                # Block Unix symlinks inside ZIP archives (S_IFLNK = 0o120000)
                unix_mode = (info.external_attr >> 16) & 0o170000
                if unix_mode == 0o120000:
                    raise ArchiveSafetyError(f"Symlink entry blocked in ZIP archive: {info.filename!r}")
                if info.is_dir():
                    validate_archive_member_path(info.filename, dest_root).mkdir(parents=True, exist_ok=True)
                    continue
                extracted_files += 1
                if extracted_files > max_files:
                    raise ArchiveSafetyError(f"Archive exceeds maximum allowed file count ({max_files}).")
                out_path = validate_archive_member_path(info.filename, dest_root)
                out_path.parent.mkdir(parents=True, exist_ok=True)
                with zf.open(info, "r") as src_fh, out_path.open("wb") as dst_fh:
                    while True:
                        buf = src_fh.read(chunk_size)
                        if not buf:
                            break
                        total_bytes += len(buf)
                        if total_bytes > max_total_bytes:
                            dst_fh.close()
                            out_path.unlink(missing_ok=True)
                            raise ArchiveSafetyError(
                                f"Archive exceeds maximum uncompressed size ({max_total_bytes} bytes)."
                            )
                        dst_fh.write(buf)
        return {
            "archive_format": "zip",
            "extracted_files": extracted_files,
            "total_bytes": total_bytes,
            "target_dir": str(dest_root),
        }

    if lower_name.endswith((".tar", ".tar.gz", ".tgz", ".tar.bz2", ".tar.xz")):
        with tarfile.open(src, "r:*") as tf:
            for member in tf.getmembers():
                if member.issym() or member.islnk() or member.isdev() or member.isfifo():
                    raise ArchiveSafetyError(
                        f"Special/link entry blocked in TAR archive: {member.name!r}"
                    )
                if member.isdir():
                    if member.name.strip("./"):
                        validate_archive_member_path(member.name, dest_root).mkdir(parents=True, exist_ok=True)
                    continue
                if not member.isfile():
                    raise ArchiveSafetyError(f"Unsupported TAR entry type blocked: {member.name!r}")
                extracted_files += 1
                if extracted_files > max_files:
                    raise ArchiveSafetyError(f"Archive exceeds maximum allowed file count ({max_files}).")
                out_path = validate_archive_member_path(member.name, dest_root)
                out_path.parent.mkdir(parents=True, exist_ok=True)
                src_fh = tf.extractfile(member)
                if src_fh is None:
                    continue
                with src_fh, out_path.open("wb") as dst_fh:
                    while True:
                        buf = src_fh.read(chunk_size)
                        if not buf:
                            break
                        total_bytes += len(buf)
                        if total_bytes > max_total_bytes:
                            dst_fh.close()
                            out_path.unlink(missing_ok=True)
                            raise ArchiveSafetyError(
                                f"Archive exceeds maximum uncompressed size ({max_total_bytes} bytes)."
                            )
                        dst_fh.write(buf)
        return {
            "archive_format": "tar",
            "extracted_files": extracted_files,
            "total_bytes": total_bytes,
            "target_dir": str(dest_root),
        }

    raise ArchiveSafetyError(f"Unsupported archive format: {src.name!r}")


def _is_unsafe_pickle_opt_in(allow_unsafe_pickle: bool | None) -> bool:
    if allow_unsafe_pickle is not None:
        return bool(allow_unsafe_pickle)
    raw = (
        os.environ.get("OCUCYCLE_ALLOW_UNSAFE_PICKLE")
        or os.environ.get("VISIONOPS_ALLOW_UNSAFE_PICKLE")
        or ""
    ).strip().lower()
    return raw in {"1", "true", "yes"}


def safe_torch_load(
    model_path: Path,
    *,
    map_location: str = "cpu",
    allow_unsafe_pickle: bool | None = None,
    audit_log: SecurityAuditLog | None = None,
    actor: str = "local",
    project_id: str = "default",
) -> tuple[Any, str]:
    """Safely load a PyTorch checkpoint without arbitrary pickle execution by default.

    Loading order:
      1. ``torch.jit.load`` (TorchScript archive — no arbitrary Python pickle)
      2. ``torch.load(..., weights_only=True)`` (safe tensor-only unpickler)
      3. Only when explicitly opted in (``allow_unsafe_pickle=True`` or
         ``OCUCYCLE_ALLOW_UNSAFE_PICKLE=1``): emits a prominent security warning +
         audit log record and loads with ``weights_only=False``.

    Returns ``(loaded_object, loader_kind)`` where ``loader_kind`` is one of
    ``"torchscript"``, ``"weights_only"``, or ``"legacy_pickle_opt_in"``.
    """
    import torch

    path_str = str(Path(model_path).resolve())

    try:
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message=r".*torch\.jit\.load.*", category=FutureWarning)
            scripted = torch.jit.load(path_str, map_location=map_location)
        return scripted, "torchscript"
    except Exception:
        pass

    try:
        safe_obj = torch.load(path_str, map_location=map_location, weights_only=True)
        return safe_obj, "weights_only"
    except Exception as safe_exc:
        if not _is_unsafe_pickle_opt_in(allow_unsafe_pickle):
            raise UnsafeWeightDeserializationError(
                f"Blocked legacy pickle deserialization for '{Path(model_path).name}' because "
                f"torch.load(..., weights_only=True) rejected it ({safe_exc}). "
                "Prefer .safetensors, .onnx, or TorchScript (.torchscript) checkpoints. "
                "If you explicitly trust this checkpoint source, opt in via OCUCYCLE_ALLOW_UNSAFE_PICKLE=1."
            ) from safe_exc

        logger.warning(
            "SECURITY WARNING: Loading legacy pickle checkpoint '%s' with weights_only=False "
            "due to explicit opt-in (OCUCYCLE_ALLOW_UNSAFE_PICKLE=1). Only load trusted weights!",
            Path(model_path).name,
        )
        if audit_log is not None:
            audit_log.append(
                "security.unsafe_pickle_opt_in",
                actor=actor,
                project_id=project_id,
                details={"model_name": Path(model_path).name, "map_location": str(map_location)},
            )
        legacy_obj = torch.load(path_str, map_location=map_location, weights_only=False)
        return legacy_obj, "legacy_pickle_opt_in"


def compute_file_sha256(path: Path, *, chunk_size: int = 1024 * 1024) -> str:
    """Compute a streaming SHA-256 hex digest of ``path`` in O(1) RAM."""
    h = hashlib.sha256()
    with Path(path).open("rb") as fh:
        while True:
            buf = fh.read(chunk_size)
            if not buf:
                break
            h.update(buf)
    return h.hexdigest()


def verify_file_sha256(path: Path, expected_sha256: str) -> dict[str, Any]:
    """Verify ``path`` matches ``expected_sha256`` using constant-time digest comparison."""
    expected = expected_sha256.strip().lower()
    if expected.startswith("sha256:"):
        expected = expected[7:]
    if len(expected) != 64 or any(c not in "0123456789abcdef" for c in expected):
        raise ValueError(f"Invalid SHA-256 hex digest format: {expected_sha256!r}")
    actual = compute_file_sha256(path)
    if not hmac.compare_digest(actual, expected):
        raise ValueError(
            f"SHA-256 checksum mismatch for {Path(path).name}: expected {expected[:16]}..., got {actual[:16]}..."
        )
    return {"path": str(Path(path).resolve()), "sha256": actual, "verified": True}


# ---------------------------------------------------------------------------
# S03 / S05 / S08 Hardening Helpers: Proxy Peer Validation, Log Redaction & Quotas
# ---------------------------------------------------------------------------
_REDACT_PATTERNS: list[tuple[re.Pattern[str], str]] = [
    # Authorization / Bearer / JWT tokens
    (re.compile(r"(?i)(authorization\s*[:=]\s*bearer\s+)[^\s\"',;]+"), r"\1[REDACTED]"),
    (re.compile(r"\beyJ[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}\b"), "[REDACTED_JWT]"),
    # OcuCycle API keys, bootstrap tokens, HF tokens, OpenAI/Anthropic/AWS keys
    (re.compile(r"\b(?:ocu_live_|ocu_boot_|hf_|sk-ant-|sk-proj-|sk-)[A-Za-z0-9_\-]{8,}\b"), "[REDACTED_TOKEN]"),
    (re.compile(r"\bAKIA[0-9A-Z]{16}\b"), "[REDACTED_AWS_KEY]"),
    # URLs with embedded user:password@host credentials
    (re.compile(r"([a-zA-Z][a-zA-Z0-9+.-]*://[^/\s:@]+:)([^/\s@]+)(@)"), r"\1[REDACTED]\3"),
    # Key=value / JSON / Cookie secret fields
    (
        re.compile(
            r'(?i)(["\']?(?:password|passwd|secret|api[_-]?key|access[_-]?key|secret[_-]?key|bootstrap[_-]?token|jwt[_-]?secret|ocucycle_session|token|cookie)["\']?\s*[:=]\s*["\']?)([^"\'\s,;}\]]+)'
        ),
        r"\1[REDACTED]",
    ),
]


def redact_sensitive_text(text: str) -> str:
    """Redact credentials, tokens, cookies, and embedded URL passwords from diagnostic logs (S05)."""
    if not text:
        return ""
    out = str(text)
    for pat, repl in _REDACT_PATTERNS:
        out = pat.sub(repl, out)
    return out


def is_trusted_proxy_peer(client_host: str | None, trusted_cidrs_csv: str) -> bool:
    """Return True strictly when ``client_host`` is a valid IP inside ``trusted_cidrs_csv`` (S03)."""
    host = (client_host or "").strip()
    if not host:
        return False
    # Strip IPv6 zone index or brackets if present
    if host.startswith("[") and host.endswith("]"):
        host = host[1:-1]
    if "%" in host:
        host = host.split("%", 1)[0]
    try:
        peer_ip = ipaddress.ip_address(host)
    except ValueError:
        return False

    for raw_cidr in (trusted_cidrs_csv or "").split(","):
        token = raw_cidr.strip()
        if not token:
            continue
        try:
            net = ipaddress.ip_network(token, strict=False)
        except ValueError:
            continue
        if peer_ip.version == net.version and peer_ip in net:
            return True
    return False


def compute_directory_bytes(root: Path, *, max_entries: int = 200_000) -> int:
    """Compute bounded non-symlink disk usage under ``root`` for per-project storage quotas (S08)."""
    root_p = Path(root)
    if not root_p.exists() or not root_p.is_dir():
        return 0
    total = 0
    seen = 0
    stack = [root_p]
    while stack and seen < max_entries:
        cur = stack.pop()
        try:
            with os.scandir(cur) as it:
                for entry in it:
                    seen += 1
                    if seen > max_entries:
                        break
                    try:
                        if entry.is_symlink():
                            continue
                        if entry.is_dir(follow_symlinks=False):
                            stack.append(Path(entry.path))
                        elif entry.is_file(follow_symlinks=False):
                            total += int(entry.stat(follow_symlinks=False).st_size)
                    except OSError:
                        continue
        except OSError:
            continue
    return total
