# Threat Model (`THREAT_MODEL.md`)

**Scope:** OcuCycle `v4.1` (React UI, FastAPI REST API, `ocucycle` Python SDK & CLI, Durable SQLite WAL / PostgreSQL 16 Store, Background Worker, Embedded DuckDB Analytics, VisionVCS CAS, Sandboxed `@ocucycle_operator` Plugins, Experimental 3D Spatial Streamer, and Local/NAS/S3 Storage).

## 1. Trust Boundaries
1. **Browser / SDK / MCP Client ↔ FastAPI API (`127.0.0.1:8080`):** Untrusted user input (paths, filenames, NL/SQL slice expressions, uploaded media/3D files, webhook URLs).
2. **FastAPI API ↔ Durable Store (SQLite WAL / PostgreSQL 16 + Alembic):** Validated, typed Pydantic payloads persisted with parameterized SQLAlchemy queries and optional Team RBAC (`owner`, `editor`, `reviewer`, `viewer`).
3. **FastAPI API ↔ Embedded DuckDB:** Local Catalog NL/SQL runs with `SET enable_external_access = false`; isolated `httpfs` queries validate read-only SQL and approved local roots.
4. **FastAPI / Worker ↔ Sandboxed Plugins (`plugins/*.py`):** Executed strictly in isolated child subprocesses with sanitized env vars (zero inherited secrets) and wall-clock timeouts.
5. **Background Worker ↔ Storage Roots (`input` RO, `output` RW) & Media Subprocesses:** Confined via `SafeRootManager` canonical path checks; `ffmpeg`/`ffprobe` run with `shell=False`.

## 2. STRIDE Threats & Mitigations

| Threat | Vector | Mitigation in OcuCycle `v4.1` | Residual Risk |
|---|---|---|---|
| **Spoofing / Access Control** | Unauthenticated remote access | Binds to `127.0.0.1` by default; built-in `OCUCYCLE_AUTH_MODE=local` (JWT + scoped API keys + RBAC) and `proxy` (SSO headers). | Always terminate TLS at reverse proxy for LAN/WAN deployments. |
| **Tampering (Path Traversal)** | `../`, absolute paths, symlinks in API params or filenames | `SafeRootManager.resolve()` canonicalizes paths, rejects `..`/drive/UNC/control chars, and blocks root escapes across all file, browse, reveal, and `httpfs` APIs. | OS-level file permissions must still be enforced by host. |
| **Tampering (SQL / Command Injection)** | Malicious NL/SQL filters or filenames passed to DuckDB / `ffmpeg` | DuckDB local analytics enforces `enable_external_access = false` + keyword blocklist + parameterized values; `ffmpeg`/`ffprobe` use `shell=False` argument lists. | Remote `httpfs` credentials should be scoped read-only. |
| **SSRF** | Malicious external training webhook URLs | Outbound training webhooks validate `http`/`https` scheme and block cloud metadata (`169.254.169.254`, `metadata.google.internal`) and link-local IPs. | Use egress firewall rules in multi-tenant clusters. |
| **Information Disclosure** | Secret env vars leaked to user plugins or git commits | Plugin subprocesses inherit only sanitized `PATH`/`PYTHONPATH`; `.gitignore` & `.dockerignore` block `.env`, `var/`, `data/`, `models/`. | Avoid embedding credentials in dataset metadata or URLs. |
| **Denial of Service (DoS)** | Oversized uploads, runaway 3D streams, or unbounded cache | Streaming uploads cap `OCUCYCLE_MAX_UPLOAD_BYTES`; 3D streaming enforces `SensorRingBuffer` frame & RAM bounds; `OCUCYCLE_CACHE_MAX_GB` runs LRU eviction. | Shared servers should add reverse-proxy rate limits. |
| **Elevation of Privilege (RCE)** | Untrusted PyTorch pickle checkpoints or unreviewed plugins | Prefer `safetensors`/`ONNX`; plugins run out-of-process with stripped secrets and timeout; non-root `USER` in Docker images. | Only install trusted plugins and verified model checkpoints. |
