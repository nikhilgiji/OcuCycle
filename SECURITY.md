# Security Policy — OcuCycle

## Supported Versions

| Version | Supported |
|---|---|
| `4.x` (Current) | Yes |
| `3.5.x` | Security fixes |

## Security Design & Deployment Guidance

OcuCycle is engineered for **local workstation**, **shared GPU server**, or **Docker Team deployment**:

1. **Localhost Binding by Default:** The API and UI bind to `127.0.0.1:8080`. Do **not** expose OcuCycle directly to the public internet without enabling `OCUCYCLE_AUTH_MODE=local` (or `proxy`) and placing it behind an authenticated HTTPS reverse proxy (Caddy, Nginx, or Traefik).
2. **Root-Scoped File Access:** All media reads and writes are strictly constrained to configured `OCUCYCLE_INPUT_ROOT` and `OCUCYCLE_OUTPUT_ROOT` directories (legacy `VISIONOPS_*` aliases remain supported). Parent traversal (`..`), unauthorized host paths, and symlink escapes are rejected by `SafeRootManager`.
3. **Read-Only DuckDB Analytics Sandbox:** Dataset Catalog Natural-Language-to-SQL and live cross-filtering execute on an ephemeral read-only DuckDB connection with `SET enable_external_access = false` and strict `SELECT`-only AST validation.
4. **Sandboxed Plugin Subprocesses:** User-contributed `@ocucycle_operator` Python plugins execute strictly in isolated child subprocesses with stripped environment variables (no JWT secrets, cloud keys, or HF tokens inherited) and strict wall-clock timeouts.
5. **Safe Media & Webhook Execution:** `ffmpeg` and `ffprobe` execute via argument arrays (`shell=False`); outbound training dispatch webhooks block cloud metadata and link-local IP ranges (`169.254.169.254`, etc.).
6. **Upload Limits & Model Weight Safety:** Browser uploads enforce `OCUCYCLE_MAX_UPLOAD_BYTES` (default 500 MB) and prefer `safetensors` / `ONNX` formats over legacy pickle checkpoints.

## Reporting a Vulnerability

Please report security vulnerabilities privately via GitHub Security Advisories (**Security → Advisories → Report a vulnerability** on `github.com/nikhilgiji/OcuCycle`) rather than opening a public issue. Include reproduction steps and affected versions.
