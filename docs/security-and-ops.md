# Security, RBAC & Production Operations (`v4.1.0`)

OcuCycle is engineered for **zero-trust corporate and regulated-data environments** (medical, manufacturing, autonomous robotics) under a strict **pure Apache-2.0** dependency boundary.

---

## 1. Authentication, Project RBAC & SSO Modes

Configure `OCUCYCLE_AUTH_MODE` in `.env` or Docker Compose:

| Mode | Use Case | Mechanism |
| :--- | :--- | :--- |
| `off` *(default)* | Solo local workstation (`127.0.0.1`) | No login prompt; single-user local operator |
| `local` | Self-hosted multi-engineer Team Server | Out-of-band single-use bootstrap token (`OCUCYCLE_BOOTSTRAP_TOKEN` / `var/state/.bootstrap_token` or `ocucycle auth bootstrap` CLI) with atomic single-initializer DB gate, >=12-char strong passwords, persistent DB-backed login rate limiting & lockout (`429`), PBKDF2-SHA256 hashes, **HS256 JWT** sessions (rejecting `alg: none`), `HttpOnly` + HTTPS `Secure` cookies, and Personal API Keys (`ocu_live_...`, SHA-256 hashed at rest) |
| `proxy` | Corporate SSO behind reverse proxy | Strictly enforces `OCUCYCLE_TRUSTED_PROXY_CIDRS` peer IP allowlist (`127.0.0.1/32,::1/128` default — direct external ingress rejected with `403`) + optional `OCUCYCLE_PROXY_SHARED_SECRET` (`X-OcuCycle-Proxy-Secret`), trusting identity from `OCUCYCLE_PROXY_USER_HEADER` only behind hardened reverse-proxy templates in `docker/deploy/` that strip client-spoofed identity headers |

**Object-Level Authorization Guarantee:** Every object-ID endpoint (`jobs/{job_id}*`, `projects/{project_id}*`, `datasets/{dataset_id}*`, `splits/{split_version_id}*`, `snapshots/{snapshot_id}*`, `pipelines/{pipeline_id}*`, `review/items/{item_id}*`, `training/dispatches/{dispatch_id}*`, `spatial3d/stream/{stream_id}*`, `cloud/mounts/{mount_id}*`, `catalog/scans/{scan_id}`) resolves the object first, verifies RBAC strictly against its **stored owning `project_id`** (returning `404` for inaccessible foreign objects), scopes job mutations atomically in SQL, and rejects conflicting `project_id` values across headers, query parameters, and JSON bodies. Global diagnostic log exports (`GET /api/v1/diagnostics/logs/export`) require **Global Admin** privilege, automatically redact tokens/passwords, and cap response size.

**Per-Project RBAC Hierarchy & 1-Click Project Visibility:**
- `viewer` — Read-only Catalog, DuckDB analytics, plots, evaluation dashboards, and exports
- `editor` — Media upload, video/image pipelines, auto-labeling, VisionVCS branch/commit/merge, review comments, RLHF Arena voting, live inference
- `admin` — Project creation/deletion/root relocation, member RBAC management, API key revocation, destructive resets, and approval-gated MCP/plugin execution
- **Project Creation Visibility:** Choose `private` (creator & invited members only — default), `team_editor` (instant Editor access for all active members), or `team_viewer` (instant read-only access for all active members) directly inside `+ New Project` or `POST /api/v1/v3/projects`.

---

## 2. Cryptographic Tamper-Evident Security Audit Log

Every security-sensitive operation writes an append-only row into `security_audit_log` chained via SHA-256 (`event_hash = sha256(prev_hash || canonical_json(event))`):

- RBAC membership changes, user creation, API key creation/revocation
- PII face/license-plate redaction jobs (including per-run SHA-256 compliance receipts)
- VisionVCS merges, audited resets, and release tags
- Dataset exports, external training dispatches, and plugin executions

```bash
# Inspect last 50 audit events
ocucycle security audit-log --limit 50

# Cryptographically verify full hash chain (CI-ready: exits 0 if intact, 2 if tampered)
ocucycle security verify-audit
```

REST inspection: `GET /api/v1/security/status` and `GET /api/v1/security/audit-log?verify=true`.

---

## 3. Runtime Application Security Guards

Implemented centrally in `backend/src/visionops/core/security/guards.py`:

1. **Safe Model Deserialization (`safe_torch_load`)**: Enforces `torch.load(..., weights_only=True)` across every checkpoint loader by default, neutralizing arbitrary code execution via malicious Python pickles. Legacy checkpoints require explicit `OCUCYCLE_ALLOW_UNSAFE_PICKLE=true`. Open-weight models default to `safetensors` and `ONNX`.
2. **SSRF & Cloud-Metadata Blocking (`validate_outbound_url`)**: Validates all external URLs (S3/MinIO, Label Studio, MLflow, LLM providers, training webhooks, `httpfs`) against non-HTTP(S) schemes, loopback/private/link-local RFC1918 & IPv6 ranges (unless explicitly allowlisted), AWS/GCP/Azure metadata IP (`169.254.169.254`), and disables blind HTTP redirects (`follow_redirects=False`).
3. **Archive & Decompression-Bomb Protection**:
   - `safe_extract_archive()` blocks Zip-Slip / Tar-Slip (`../` path traversal), symlinks/hardlinks, device nodes, and archive expansion bombs during dataset migrations and uploads.
   - `configure_pil_decompression_guard()` enforces `PIL.Image.MAX_IMAGE_PIXELS` (`178,956,970` default) before decoding any untrusted image.
4. **Read-Only DuckDB SQL AST Guard**: Every UI filter, NL-to-SQL expression, and `OcuCycleView.match()` predicate runs inside a read-only DuckDB connection after strict regex/AST validation blocking DDL/DML (`ATTACH`, `COPY`, `INSTALL`, `LOAD`, `PRAGMA`, `CREATE`, `DROP`, `INSERT`, `UPDATE`, `DELETE`, `CALL`, semicolons, and shell/file functions).
5. **Sandboxed Plugin Subprocess Isolation**: `@ocucycle_operator` discovery and execution run in an isolated child Python process with stripped environment variables (only `PATH`, `PYTHONPATH`, `PYTHONNOUSERSITE=1`, `HOME=<tempdir>`), strict wall-clock timeout (`5–300 s`), and root-scoped `OperatorContext`.
6. **Canonical Root-Scoped Filesystem Boundary (`SafeRootManager`)**: Every path resolves via `Path.resolve()` and verifies containment inside approved `input/`, `output/`, `models/`, or project roots before any read or write.
7. **ASGI Streaming Limits, Interruptible Upload Deadlines, Atomic Cross-Process Quotas & XXE Guard**: Pure-ASGI `StreamingBodyLimitMiddleware` aborts oversized chunked/forged `Content-Length` bodies early (`16 KiB` auth / `5 MiB` API JSON) under an absolute receive deadline (`408`). All 5 upload routes enforce per-chunk `asyncio.wait_for` deadlines, atomic `overwrite=False` (`os.link`), and a SQLite WAL `BEGIN IMMEDIATE` cross-process `ProjectStorageQuotaLedger` unifying `input/` + `output/` (plus pre-flight job/predict checks). Pascal VOC and CVAT XML parsers reject `<!DOCTYPE` / `<!ENTITY` declarations (XXE/Billion-Laughs guard).

---

## 4. Database Migrations (Alembic) & Sharded Cache LRU Quota

### Lossless Schema Migrations (SQLite WAL & PostgreSQL 16)
```bash
# Inspect current vs. head Alembic revision
ocucycle db status

# Apply pending migrations losslessly (auto-run safely on container startup)
ocucycle db upgrade

# Roll back one revision if needed
ocucycle db downgrade -1
```

### Bounded Sharded Disk Cache (`OCUCYCLE_CACHE_MAX_GB`)
WebP thumbnails (`320px`), video posters, and 720p H.264 stream proxies live in 256-bucket content-hashed subdirectories under `var/state/cache/` with an automatic LRU sweeper enforcing `OCUCYCLE_CACHE_MAX_GB` (default `5.0 GB`):

```bash
ocucycle cache status
ocucycle cache evict --max-gb 2.0      # Compact immediately to 2 GB
ocucycle cache evict --clear           # Flush all cached proxies/thumbs
```

---

## 5. Supply-Chain & Dual-Registry Container Hardening

- **Hardened Chainguard Wolfi Multi-Stage Containers (`0` HIGH/CRITICAL CVEs) & Build-Once Digest Promotion (`.github/workflows/docker-release.yml`):** Builds `cpu` (`linux/amd64,linux/arm64`) and `cuda12.4` once as 3-stage isolated-venv images on digest-pinned **Chainguard Wolfi** (`cgr.dev/chainguard/wolfi-base@sha256:...`, `0` HIGH/CRITICAL OS & Python CVEs verified locally with Trivy `--ignore-unfixed=false`; residual MEDIUM Pillow `CVE-2026-137940` in unused `PIL.ImageMath` tracked with owner & expiry in `.trivyignore.yaml`) with frozen `docker/constraints.txt` lock exports, scans **every individual platform digest** using immutable commit-SHA-pinned `aquasecurity/setup-trivy` + `aquasecurity/trivy-action@v0.35.0` (`HIGH,CRITICAL`, `ignore-unfixed: false`, documented expiring `.trivyignore.yaml`), uploads 90-day per-digest JSON reports, and promotes the **identical immutable tested digest** to both **GHCR** and **Docker Hub** via `docker buildx imagetools create` with zero second build.
- **Keyless Signing & Attestations:** Signs every pushed digest via **Sigstore Cosign (OIDC)** and attaches CycloneDX/SPDX SBOM + SLSA build provenance.
- **Container Runtime Isolation (`docker/docker-compose.yml`):** Fixed non-root user `UID/GID 10001`, SUID/SGID binaries stripped, `read_only: true` rootfs with bounded `tmpfs: [/tmp]`, `cap_drop: [ALL]`, `security_opt: ["no-new-privileges:true"]`, CPU/RAM/PID limits, localhost default port binding (`127.0.0.1:8080:8080`), and an isolated `ocucycle_backend` (`internal: true`) network for PostgreSQL 16.
- **Continuous CI Gates:** All GitHub Actions are pinned to 40-char commit SHAs; CI enforces **CodeQL**, **Bandit**, **Gitleaks**, **Trivy** (CRITICAL blocker + weekly CVE re-scan), **`npm audit --omit=dev`**, and `scripts/check_licenses.py` (enforcing permissive Apache-2.0-compatible dependency compliance).
