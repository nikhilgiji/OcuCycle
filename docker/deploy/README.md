# OcuCycle Production Reverse Proxy & Hardened Deployment Templates

OcuCycle's default `docker/docker-compose.yml` binds strictly to `127.0.0.1:8080`, drops all Linux capabilities (`cap_drop: [ALL]`), enables `no-new-privileges`, runs a read-only root filesystem (`read_only: true`), and isolates PostgreSQL on an `internal: true` Docker network.

For shared team deployments behind HTTPS:
- **Caddy (Recommended — Automatic HTTPS):** `docker/deploy/Caddyfile`
- **Nginx (TLS 1.3 + Auth/API Rate Limiting):** `docker/deploy/nginx.conf`
- **SSO Proxy Auth (Cloudflare Access / Authentik / Authelia):** `docker/deploy/cloudflare-authentik-proxy.env.example`
