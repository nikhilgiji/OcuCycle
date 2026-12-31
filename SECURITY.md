# Security Policy — OcuCycle

## Supported Versions

| Version | Security Support |
|---|---|
| `4.1.x` (Current) | Active security & bug fixes |
| `3.5.x` | Security fixes only |
| `< 3.5` | End of life — upgrade to `4.1.x` |

---

## Supported Deployment Modes & Mandatory Trust Boundaries

Choose the deployment mode that matches your network boundary. **Never expose an unauthenticated (`off`) instance or an unprotected `proxy` backend directly to untrusted networks.**

| Mode (`OCUCYCLE_AUTH_MODE`) | Intended Environment | Required Controls & Trust Boundary |
|---|---|---|
| `off` *(default)* | Single-user local workstation | Bind strictly to `127.0.0.1:8080`. No multi-user isolation; all requests act as the local workspace owner. |
| `local` | Shared GPU server / Docker Team deployment | Enable HTTPS via reverse proxy (Caddy/Nginx), set a strong `OCUCYCLE_JWT_SECRET`, and initialize the first global admin with host possession proof (`ocucycle auth bootstrap` CLI or the single-use `0600` `var/state/.bootstrap_token` / `OCUCYCLE_BOOTSTRAP_TOKEN`). Enforces 12+ char multi-class passwords, per-account/IP rate limiting, and object-level project RBAC (`viewer` / `editor` / `admin`). |
| `proxy` | Enterprise SSO (Cloudflare Access, Authentik, OAuth2-Proxy, Authelia) | **Mandatory network isolation:** Backend MUST only be reachable from the authenticating reverse proxy. Configure `OCUCYCLE_TRUSTED_PROXY_CIDRS` to your proxy IP/CIDR and set `OCUCYCLE_PROXY_SHARED_SECRET` (`X-OcuCycle-Proxy-Secret`). The proxy MUST strip all client-supplied identity headers (`X-Auth-Request-*`, `Remote-*`, `Cf-Access-*`, `X-OcuCycle-Proxy-Secret`) before setting verified identity headers. See `docker/deploy/Caddyfile`, `docker/deploy/nginx.conf`, and `docker/deploy/cloudflare-authentik-proxy.env.example`. |

---

## Core Application & Container Security Controls

1. **Object-Level Project Authorization (BOLA Protection):** Every project-scoped object route (jobs, artifacts, files, catalog scans, cloud mounts, versioning splits/snapshots/pipelines, review queues, training dispatches, plugins, and 3D sensor streams) verifies caller authorization against the **stored owner `project_id`** and rejects conflicting request project headers/params/bodies.
2. **Root-Scoped File Access:** All media reads and writes are constrained to configured `OCUCYCLE_INPUT_ROOT` and `OCUCYCLE_OUTPUT_ROOT` directories (`SafeRootManager`). Parent traversal (`..`), symlink escapes, and Zip-Slip / Tar-Slip archive paths are blocked.
3. **ASGI Streaming Body Caps, Interruptible Deadlines & Atomic Cross-Process Quotas:** Outermost pure-ASGI middleware (`StreamingBodyLimitMiddleware`) enforces running chunked byte caps (`16 KiB` auth, `5 MiB` API JSON) and receive deadlines before request buffering. All 5 upload endpoints enforce per-chunk interruptible deadlines (`asyncio.wait_for`), atomic `overwrite=False` (`os.link`), UUID temp files with guaranteed cleanup, Pillow decompression-bomb guards (`PIL.Image.MAX_IMAGE_PIXELS`), and a SQLite WAL `BEGIN IMMEDIATE` cross-process storage quota ledger unifying `input/` + `output/` (with separate global model storage bounds and pre-flight job/inference quota checks).
4. **Admin-Only Redacted Diagnostics:** Global diagnostic log export (`/api/v1/diagnostics/logs/export`) requires Global Administrator access, redacts sensitive tokens/credentials before logging and on export, caps export size, and rotates log files.
5. **Read-Only DuckDB Sandbox, XXE Protection & Subprocess Plugins:** Dataset Catalog Natural-Language-to-SQL executes on an ephemeral read-only DuckDB connection with `enable_external_access = false` and `SELECT`-only validation. Pascal VOC and CVAT XML importers reject `<!DOCTYPE` / `<!ENTITY` declarations (XXE & Billion-Laughs protection). User `@ocucycle_operator` plugins execute in isolated child subprocesses with stripped environment variables and strict timeouts.
6. **Safe Media, Webhooks & Model Weights:** `ffmpeg`/`ffprobe` run strictly as argument-array subprocesses (`shell=False`); outbound webhooks and model downloads enforce `validate_outbound_url` blocking non-HTTP(S) schemes and loopback/link-local/cloud metadata ranges (`169.254.169.254`); PyTorch weight loading defaults to `weights_only=True` and prefers `safetensors`/`ONNX` over legacy pickle checkpoints.
7. **Hardened Chainguard Wolfi Containers (`0` HIGH/CRITICAL CVEs):** 3-stage multi-stage Dockerfiles run on digest-pinned **Chainguard Wolfi** (`cgr.dev/chainguard/wolfi-base@sha256:...`, native `glibc`, `0` HIGH/CRITICAL OS & Python CVEs verified with Trivy `--ignore-unfixed=false`) with an isolated runtime venv (no `pip`, `curl`, `libgl1`, or compilers in final layers), non-root `UID 10001`, stripped SUID bits, preserved Apache-2.0 `/licenses/LICENSE` and `/licenses/NOTICE`, and `docker/docker-compose.yml` defaults of `127.0.0.1:8080`, `read_only: true`, `cap_drop: [ALL]`, `no-new-privileges:true`, and an isolated internal database network.

---

## Verifying Published Docker Images (Cosign, SBOM & SLSA Provenance)

Official `cpu` (`linux/amd64`, `linux/arm64`) and `cuda12.4` (`linux/amd64`) container images are built **once** in GitHub Actions, Trivy-scanned per platform digest (`HIGH,CRITICAL`, including unfixed CVEs), promoted by **exact immutable digest** to GHCR and Docker Hub, and signed keyless via Sigstore Cosign OIDC with attached SPDX/CycloneDX SBOM and SLSA build provenance.

### 1. Verify the Cosign Signature (Keyless OIDC)
```bash
# Verify GHCR CPU image (replace v4.1.0-cpu with your release tag or @sha256:<digest>)
cosign verify \
  --certificate-identity-regexp="^https://github.com/nikhilgiji/OcuCycle/\.github/workflows/docker-release\.yml@" \
  --certificate-oidc-issuer="https://token.actions.githubusercontent.com" \
  ghcr.io/nikhilgiji/ocucycle:v4.1.0-cpu

# Verify GHCR CUDA 12.4 GPU image
cosign verify \
  --certificate-identity-regexp="^https://github.com/nikhilgiji/OcuCycle/\.github/workflows/docker-release\.yml@" \
  --certificate-oidc-issuer="https://token.actions.githubusercontent.com" \
  ghcr.io/nikhilgiji/ocucycle:v4.1.0-cuda12.4
```

### 2. Inspect Attached SBOM & SLSA Build Provenance
```bash
# Inspect multi-arch manifest and attached attestation manifests
docker buildx imagetools inspect ghcr.io/nikhilgiji/ocucycle:v4.1.0-cpu

# Inspect SPDX SBOM and SLSA provenance JSON directly
docker buildx imagetools inspect ghcr.io/nikhilgiji/ocucycle:v4.1.0-cpu \
  --format '{{ json .SBOM }}'
docker buildx imagetools inspect ghcr.io/nikhilgiji/ocucycle:v4.1.0-cpu \
  --format '{{ json .Provenance }}'
```

### 3. Inspect Per-Digest Trivy Vulnerability Reports & Tracked Exceptions
Every release workflow run on GitHub Actions retains per-platform JSON scan reports (`trivy-image-reports-cpu` and `trivy-image-reports-cuda12.4`) named by exact `sha256` digest as downloadable run artifacts for 90 days.

- **Tracked Upstream Advisories (`.trivyignore.yaml`):** Blanket `--ignore-unfixed` is disabled in all CI and release gates. Any temporary risk acceptance requires a documented reachability statement, explicit owner, and expiration date:
  - **`CVE-2026-137940` (`MEDIUM`, Pillow `13.0.0`, no upstream fix at release time):** `PIL.ImageMath` signed 32-bit integer divide/modulo overflow. OcuCycle has **zero imports or calls** to `PIL.ImageMath` across `backend/src`, `plugins`, and `scripts`. Tracked in `.trivyignore.yaml` (Owner: `@nikhilgiji`, expires `2027-03-31`) and will be upgraded immediately once an upstream Pillow patch releases. This exception represents explicit risk acceptance rather than a claim of zero advisories of any severity.

---

## Reporting a Vulnerability

Please report security vulnerabilities **privately** via GitHub Security Advisories:

- Navigate to **Security → Advisories → Report a vulnerability** on `https://github.com/nikhilgiji/OcuCycle`.
- Do **not** open public GitHub issues for undisclosed security vulnerabilities.
- Include affected version/commit, deployment mode (`off` / `local` / `proxy`), reproduction steps or proof-of-concept, and any suggested mitigation.

We acknowledge private reports promptly, coordinate remediation and regression tests, and credit reporters in release advisories (unless anonymity is requested).
