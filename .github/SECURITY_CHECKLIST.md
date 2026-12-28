# Open Source Security, Compliance & Release Checklist

**Project:** `OcuCycle`  
**License:** Apache License 2.0  
**Distribution Channels:** Source Code (GitHub), Container Images (`ghcr.io`, `docker.io`), PyPI (`ocucycle`)  
**Release Version / Commit:** `v4.1.0`  
**Reviewer:** Automated Codebase Audit + Maintainer Review  
**Date:** `2026-12-28`

---

## 1. Source Code & Application Security

### 1.1 Secrets & Credentials Hygiene
- [x] **No hardcoded secrets** (API keys, private keys, tokens, passwords, internal URLs, cloud credentials) exist anywhere in the current codebase. *(Verified via pattern audit across `backend/src`, `frontend/src`, `website`, `scripts`, `plugins`.)*
- [x] **Git history scanned** for previously committed secrets (`git log --all` regex + key file audit clean; `gitleaks/gitleaks-action` gated in `.github/workflows/ci.yml`).
- [x] **Sensitive files excluded** via `.gitignore` and `.dockerignore` (`.env`, `.env.*`, `*.pem`, `*.key`, `*.p12`, `*.pfx`, `id_rsa*`, `id_ed25519*`, `.ssh/`, `credentials.json`).
- [x] **Safe defaults:** No default passwords (`docker/docker-compose.yml` requires explicit `POSTGRES_PASSWORD`), auto-generated 256-bit `secrets.token_hex(32)` JWT secret (`chmod 0600`), 260k-iteration PBKDF2-HMAC-SHA256 password hashing with 16-byte CSPRNG salt.
- [x] **CI/CD secrets:** GitHub Actions workflows reference secrets strictly via `${{ secrets.* }}` passed through `env:` / action inputs and never interpolated into `run:` shell commands or printed to logs.

### 1.2 Input Validation & Injection Prevention
- [x] **Command injection:** Zero `shell=True`, `os.system`, `os.popen`, or `child_process.exec`. All FFmpeg/FFprobe/plugin invocations use parameterized argument lists (`shell=False`).
- [x] **SQL / NoSQL injection:** All SQLAlchemy queries use parameterized ORM bindings; DuckDB live analytics runs in read-only sandbox (`SET enable_external_access = false`) with strict `SELECT`/`WHERE` AST guardrails and parameterized inputs.
- [x] **Path traversal:** `SafeRootManager` canonicalizes and verifies every user path via `resolve().relative_to(root)`; `safe_extract_archive` + `validate_archive_member_path` block Zip-Slip, Tar-Slip, symlinks, and archive bombs across uploads, migrators, and WebDataset `.tar` shards.
- [x] **Deserialization:** Zero `pickle.load` or unsafe `yaml.load` (uses `json`, `yaml.safe_load`, `safetensors`, `ONNX`). PyTorch checkpoints enforce `safe_torch_load(..., weights_only=True)` by default; legacy pickle requires explicit `OCUCYCLE_ALLOW_UNSAFE_PICKLE=1` opt-in + audit log entry.
- [x] **SSRF (Server-Side Request Forgery):** Shared `validate_outbound_url()` blocks non-HTTP(S) schemes (`file://`, `gopher://`, `ftp://`) and cloud metadata / link-local IPs (`169.254.0.0/16`, `fe80::/10`, `metadata.google.internal`, `0.0.0.0`) across all outbound HTTP clients (`scale_ingest.py`, `scale_accelerators.py`, `oneshot_pipeline.py`, `integrations/hub.py`, `training/dispatcher.py`, and `/api/v1/agent/test-connection`); blind redirects disabled (`follow_redirects=False` / `allow_redirects=False`).
- [x] **XSS / Template Injection:** Zero `dangerouslySetInnerHTML` or `innerHTML` in React app (`frontend/src`); Jupyter HTML widgets escape all user/label fields via `html.escape()`.
- [x] **ReDoS:** Regexes on untrusted input reviewed (bounded, linear-time character classes with input length caps such as 1,200-char DuckDB filter cap).

### 1.3 Cryptography & Network Security
- [x] **Modern algorithms only:** Zero `MD5`, `SHA-1`, `DES`, `RC4`, or `ECB`. Uses `SHA-256`, `BLAKE3`/`BLAKE2b`, `PBKDF2-HMAC-SHA256` (260k iterations), constant-time `hmac.compare_digest`, explicit JWT `alg == "HS256"` header verification, and automatic `Secure` cookie flag over HTTPS / `X-Forwarded-Proto: https`.
- [x] **TLS verification enabled:** Zero `verify=False`, `InsecureSkipVerify: true`, or `NODE_TLS_REJECT_UNAUTHORIZED=0` anywhere in codebase.
- [x] **CSPRNG:** `secrets.token_bytes` / `secrets.token_hex` / `secrets.token_urlsafe` used for all JWT secrets, password salts, and `ocu_live_*` API keys.

### 1.4 Static Analysis (SAST) & Linting
- [x] **Automated SAST configured:** `.github/workflows/codeql.yml` (CodeQL `security-extended` for Python + JS/TS) and `.github/workflows/ci.yml` (`bandit -r backend/src plugins scripts -ll -ii` + Gitleaks) configured to gate merges.
- [x] **No obfuscated or unexplained code:** Pure readable Python/TypeScript/JS source, zero obfuscated blobs, zero Python `eval()`/`exec()`, zero dead duplicate routes in `api/app.py`.
- [x] **Debug features disabled:** Zero `debug=True` flags; FastAPI masks unhandled 500 stack traces from HTTP responses while logging safely to local diagnostics.

---

## 2. Supply Chain & Dependency Security

### 2.1 Dependency Hygiene
- [x] **Lockfiles committed:** Both `uv.lock` (153 packages with SHA-256 hashes) and `frontend/package-lock.json` are committed and synced.
- [x] **Vulnerability scan configured (SCA):** `.github/workflows/ci.yml` runs Trivy filesystem SCA scan across `uv.lock` + `package-lock.json` plus `npm --prefix frontend audit --omit=dev --audit-level=high`; `.github/workflows/security-weekly.yml` re-scans weekly.
- [x] **Typosquatting / Malicious packages check:** Direct dependencies in `pyproject.toml` and `frontend/package.json` verified against official upstream maintainers (FastAPI, Uvicorn, Pydantic, SQLAlchemy, Alembic, DuckDB, PyArrow, Pillow, HTTPX, React, Vite, Lucide).
- [x] **Minimal dependencies:** Heavy ML/GPU/scale stacks isolated to optional extras (`[ai]`, `[gpu]`, `[scale]`, `[desktop]`), `pytest` strictly in `[dev]`, and compilers excluded from production Docker stages.

### 2.2 SBOM & Provenance
- [x] **SBOM generated:** `.github/workflows/docker-release.yml` attaches CycloneDX/SPDX SBOMs (`sbom: true`) and SLSA build provenance (`provenance: mode=max`) to every published container image.
- [x] **Automated updates enabled:** `.github/dependabot.yml` configured for weekly security updates across `pip`, `npm` (`/frontend`), `docker` (`/docker`), and `github-actions`.

---

## 3. Apache 2.0 License & Legal Compliance

### 3.1 Required Repository Files
- [x] **`LICENSE` file:** Contains the unmodified, complete text of the Apache License 2.0.
- [x] **`NOTICE` file:** Documents OcuCycle Apache-2.0 ownership, permissive runtime attributions, and external optional model weight licenses.
- [x] **Source file headers / policy:** `LICENSE` + `NOTICE` preserved in repo root, Docker `/licenses/`, and PyPI wheel `visionops/_bundled/`.

### 3.2 Third-Party License Compatibility
- [x] **Dependency license audit passed:** `scripts/check_licenses.py` verified **0 violations** across 106 installed Python packages and 6 production npm packages (zero AGPL/GPL/SSPL; wired into `ci.yml`, `docker-release.yml`, `pypi-release.yml`, and `security-weekly.yml`).
- [x] **Container OS package licenses:** Runtime `apt-get` installs documented (`ffmpeg` invoked strictly as an external subprocess, never linked; LGPL-only guidance noted in `scripts/check_licenses.py` and `NOTICE`).
- [x] **Attribution maintained:** Citations and upstream licenses maintained in `README.md` and `NOTICE`.

---

## 4. Docker & Container Image Security

### 4.1 Base Image & Dockerfile Hardening
- [x] **Minimal base image:** Uses Debian slim runtime (`python:3.12-slim`) and `node:22-slim` builder stage, plus `postgres:16-alpine` for Team DB.
- [x] **Pinned base image:** All base images pinned by immutable multi-arch SHA-256 digests (`node:22-slim@sha256:...`, `python:3.12-slim@sha256:...`, `postgres:16-alpine@sha256:...`).
- [x] **Multi-stage builds:** Node/npm build tools stay isolated inside `ui-builder`; only built `frontend/dist` enters the final stage. Zero compilers (`gcc`, `g++`, `build-essential`, `git`) installed in runtime image.
- [x] **Package caches cleaned:** `rm -rf /var/lib/apt/lists/*` and `pip install --no-cache-dir` executed in the same `RUN` layer.
- [x] **No `curl | sh` without verification:** Zero unverified `curl | sh` downloads anywhere in Dockerfiles or scripts; `download_models.py` enforces SHA-256 verification.

### 4.2 Runtime Privileges & Configuration
- [x] **Non-root user:** Dedicated `ocucycle` group & user with fixed UID/GID `10001:10001` activated via `USER ocucycle`.
- [x] **No setuid/setgid binaries:** Residual SUID/SGID bits stripped via `find / -xdev -perm /6000 -type f -exec chmod a-s {} +` in both Dockerfiles.
- [x] **No secrets baked into layers:** Zero `ARG`/`ENV` secrets in Dockerfiles (enforced by automated test suite).
- [x] **Read-only filesystem compatibility:** Configured in `docker/docker-compose.yml` (`read_only: true`, `cap_drop: [ALL]`, `no-new-privileges:true`, `tmpfs: /tmp:rw,noexec,nosuid`) and smoke-tested in `.github/workflows/release.yml`.
- [x] **`.dockerignore` configured:** Excludes `.git/`, `.github/`, `.env*`, keys, tests/caches, `data/`, `models/`, `var/`, `*.db*`, weights, and media.
- [x] **OCI Labels included:** `org.opencontainers.image.title`, `.version`, `.description`, `.source`, and `.licenses="Apache-2.0"` set on both Dockerfiles.

### 4.3 Container Image Scanning & Publishing
- [x] **Image vulnerability scan configured:** `.github/workflows/docker-release.yml` blocks release on `CRITICAL` CVEs via Trivy; `.github/workflows/security-weekly.yml` rescans published tags weekly.
- [x] **Multi-architecture support configured:** `docker-release.yml` builds `linux/amd64,linux/arm64` for `cpu` (via QEMU + Buildx) and `linux/amd64` for NVIDIA `cuda12.4`.
- [x] **Consistent registries:** Single build pushes the identical immutable digest simultaneously to `ghcr.io/nikhilgiji/ocucycle` and `docker.io/<user>/ocucycle`.
- [x] **Immutable release tags:** Emits full SemVer tags (`vX.Y.Z`, `X.Y`, `X`) alongside `latest-<variant>`.

---

## 5. GitHub Repository & CI/CD Security

### 5.1 Repository Protection *(Enable in GitHub Repo Settings Before Public Launch)*
- [ ] **Branch protection / Rulesets enabled** on `main` (require PRs, require CI/CodeQL status checks, block force pushes and branch deletions).
- [ ] **2FA enforced** for all maintainers/collaborators on GitHub.
- [ ] **GitHub Security features enabled** in *Repo Settings → Code security* (Secret scanning + Push protection, Dependabot alerts & security updates, CodeQL alerts).
- [x] **Public `SECURITY.md` present:** Documents private vulnerability disclosure via GitHub Security Advisories and deployment security guidance.

### 5.2 GitHub Actions Hardening
- [x] **Pinned Actions:** Every third-party GitHub Action across all 7 workflows (`ci.yml`, `codeql.yml`, `docker-release.yml`, `release.yml`, `security-weekly.yml`, `pypi-release.yml`, `pages.yml`) is pinned to a verified 40-character commit SHA.
- [x] **Least-privilege `permissions:`:** All workflows declare top-level `permissions: { contents: read }` and grant write/OIDC permissions strictly at the specific job that needs them.
- [x] **No `pull_request_target` vulnerabilities:** Zero workflows use `pull_request_target`.
- [x] **Script injection prevention:** Untrusted event inputs and secrets are passed strictly via `env:`, never interpolated directly inside `run:` shell commands.

---

## 6. Image Signing, Integrity & Verification

- [x] **Image signing enabled:** Published GHCR and Docker Hub digests are signed with Sigstore Cosign keyless OIDC in `.github/workflows/docker-release.yml`.
- [x] **Build provenance attestation:** SLSA build provenance (`provenance: mode=max`) and SBOM (`sbom: true`) attached via Docker Buildx.
- [ ] **Signed Git tags / commits:** Sign the release tag locally with GPG or SSH (`git tag -s v4.1.0 -m "OcuCycle v4.1.0"`) when cutting the public release.
- [x] **Verification instructions in `README.md`:** Added exact `cosign verify`, `docker buildx imagetools inspect`, `ocucycle-download-models --checksums`, and `ocucycle security verify-audit` commands.

---

## 7. Operational & Documentation Checks

- [x] **Least-privilege usage examples:** Zero `/var/run/docker.sock` or `--privileged` recommendations anywhere in `README.md`, `docker/deploy/`, or `docker/docker-compose.yml`.
- [x] **No hidden telemetry:** Zero background analytics, tracking beacons, or phone-home calls.
- [x] **Safe logging:** `SecurityAuditLog` automatically redacts passwords/tokens/secrets; diagnostic logs record only method, path, status, and latency.
- [ ] **Smoke test executed on published registries:** After pushing your first release tag (`v4.1.0`), pull and smoke-test the live published container from both `ghcr.io` and `docker.io` under non-root UID `10001`.
