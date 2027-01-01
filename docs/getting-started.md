# Getting Started & Configuration (`v4.1.0`)

**OcuCycle** is a pure **Apache-2.0**, self-hosted, inference-only computer vision data engineering, dataset versioning, evaluation, and multimodal post-training workspace.

!!! note "Hard Scope & License Boundary"
    OcuCycle **never runs in-process neural network training** and ships with **zero AGPL-3.0 / GPL / SSPL dependencies**. Curate, version, auto-label, review, evaluate, and export deterministic snapshots in OcuCycle — then dispatch or hand off cleanly to external trainers (PyTorch, RF-DETR, Hugging Face, TRL, Qwen-VL, LLaMA-Factory) and ingest resulting predictions back for evaluated run-vs-run comparison.

## Which Installation Option Should I Pick?

| Scenario | Recommended Option | Folder Access & GPU |
| :--- | :--- | :--- |
| **Solo Laptop / Apple Silicon Mac / Full Local Folder Browsing** | **Option 1 (Build from Source — Native Python)** | Opens native **macOS Finder / Windows Explorer** on any local folder + unlocks **Apple Silicon Metal/MPS** or local CUDA GPU |
| **Solo Zero-Setup Docker Workstation** *(no login, no Postgres)* | **Option 2A (`docker/compose.solo.yml`)** | Strictly `127.0.0.1:8080`, zero `.env` needed — auto-mounts **Downloads, Documents & Desktop** zero-copy into the Browse picker across macOS, Windows & Linux (never `~/.ssh`/`~/.aws`/`Keychains`), plus `OCUCYCLE_EXTRA_HOST` / `OCUCYCLE_NFS_HOST` & browser **Upload Folder** |
| **Company / Lab Multi-Engineer Team Server** | **Option 2B (`docker/docker-compose.yml` `team-cpu` / `team-gpu`)** | Shared PostgreSQL 16 + RBAC/SSO + 1-click Private/Shared projects; teammates connect via browser over shared **NAS / NFS / S3** mounts (and upload laptop files via browser/CLI) |

---

## Option 1: Native Source Install + 60-Second Instant Demo

```bash
git clone https://github.com/nikhilgiji/OcuCycle.git && cd OcuCycle
python3 -m venv .venv && source .venv/bin/activate

# Lightweight core (FastAPI, SQLite WAL, DuckDB, PyArrow, Alembic)
pip install -e .

# Full local workstation with PyTorch, Transformers, ONNX Runtime, Polars, FAISS & Ray Data
pip install -e ".[ai,scale]"

# Linux workstation with NVIDIA CUDA ONNX Runtime GPU acceleration
pip install -e ".[gpu,scale]"

# Build the React frontend UI
npm --prefix frontend ci && npm --prefix frontend run build
```

### Launch the 60-Second Instant Demo
Populate an isolated project with 24 synthetic labeled street scenes, 1 sample MP4 clip, 2 diverged **VisionVCS** branches (`main` and `fix/night-pedestrians`), pre-computed DuckDB quality scores, and 2 evaluated model runs (**Model A** vs. **Model B**):

```bash
ocucycle demo
# Optional flags:
#   ocucycle demo --slug my-sandbox --num-images 48 --overwrite

# Start the Studio UI + API + Durable Worker
OCUCYCLE_OPEN_IN_BROWSER=1 python -m visionops.desktop
```

### 1-Command Dataset Migrators (`ocucycle import-from`)
Migrate an existing project directly into an isolated OcuCycle workspace (streaming catalog scan + initial atomic VisionVCS commit + Zip-Slip/Tar-Slip archive protection):

```bash
# Supported formats: fiftyone | roboflow | label_studio | cvat
ocucycle import-from roboflow ./exports/ppe_dataset.zip --project-name "PPE Detection"
ocucycle import-from fiftyone ./exports/bdd100k_fo/ --project-name "BDD100K"
ocucycle import-from label_studio ./exports/ls_tasks.json --project-name "QA Labels"
ocucycle import-from cvat ./exports/cvat_annotations.xml --project-name "CVAT Migration"
```

---

## Option 2: Docker & Docker Compose (Solo Workstation & Team Server)

OcuCycle publishes identical multi-arch (`linux/amd64`, `linux/arm64`) CPU and NVIDIA CUDA GPU container digests to both **GHCR** (`ghcr.io/nikhilgiji/ocucycle`) and **Docker Hub**, built as 3-stage isolated-venv images on digest-pinned **Chainguard Wolfi** (`0` HIGH/CRITICAL OS & Python CVEs under Trivy `--ignore-unfixed=false`), non-root `UID 10001`, `read_only: true`, `cap_drop: [ALL]`, `no-new-privileges:true`, and isolated internal database networks.

!!! tip "Cross-OS Docker Folder Browsing (Solo vs. Team)"
    - **Solo Docker (`docker/compose.solo.yml`):** Automatically exposes your local **Downloads**, **Documents**, and **Desktop** folders (via `${HOME:-${USERPROFILE}}` on macOS, Linux, and Windows PowerShell/CMD/WSL2) under **My Computer** inside the Browse modal with zero copying — while **never** exposing `~/.ssh`, `~/.aws`, `~/.gnupg`, `~/.kube`, or `~/Library/Keychains`. Pass `OCUCYCLE_EXTRA_HOST` for external SSDs/drives (e.g., `/Volumes/NVMe` or `D:\Datasets`), or use **Upload Folder** for bare `docker run`.
    - **Team Docker (`docker/docker-compose.yml`):** Never mounts host laptops — admins optionally expose shared NAS/NFS tabs via `OCUCYCLE_BROWSE_ROOTS="NAS_LineA=/mnt/nas/line_a"`.
    - **Apple Silicon MPS GPU:** Run natively via **Option 1 (PyPI)** or **Option 3 (Build from Source)**.

### A. Solo Workstation (`docker/compose.solo.yml` — Zero `.env`, No Postgres, No Login)
```bash
git clone https://github.com/nikhilgiji/OcuCycle.git && cd OcuCycle

# CPU Solo Workstation (127.0.0.1:8080, zero .env — auto-mounts Downloads, Documents & Desktop)
docker compose -f docker/compose.solo.yml up --build

# Optional: mount an external SSD ("Local" tab) and/or an NFS/SMB drive ("Network" tab)
OCUCYCLE_EXTRA_HOST=/Volumes/MySSD OCUCYCLE_NFS_HOST=/Volumes/LabNAS \
docker compose -f docker/compose.solo.yml up --build

# Or mount unlimited local / NFS / SMB drives via drop-in override (preserves cap_drop: [ALL])
cp docker/compose.drives.example.yml docker/compose.drives.yml
docker compose -f docker/compose.solo.yml -f docker/compose.drives.yml up -d

# NVIDIA CUDA GPU Solo Workstation (Linux / WSL2 with NVIDIA Container Toolkit)
docker compose -f docker/compose.solo.yml --profile gpu up --build
docker exec ocucycle-solo-gpu ocucycle doctor --verify-gpu
```

### B. Multi-Engineer Team Server (`docker/docker-compose.yml` — PostgreSQL 16 + RBAC + NAS/NFS)
Deploy once on a shared GPU server or lab VM; teammates open the URL in Chrome/Safari without installing Docker or Python:
```bash
cp .env.example .env
# REQUIRED in Team mode: set strong POSTGRES_PASSWORD, OCUCYCLE_JWT_SECRET, and OCUCYCLE_BOOTSTRAP_TOKEN in .env
# Mount shared company NAS / NFS drives via OCUCYCLE_INPUT_HOST and OCUCYCLE_OUTPUT_HOST

# Team Server with NVIDIA CUDA GPU + PostgreSQL 16 + Built-In Accounts & RBAC
docker compose -f docker/docker-compose.yml --profile team-gpu up --build

# Or CPU-only Team Server
docker compose -f docker/docker-compose.yml --profile team-cpu up --build
```

When creating a project in Team Server mode, OcuCycle auto-suggests `/app/data/output/projects/<slug>` inside the server's mounted storage and lets you pick **Private** (creator & invited members), **Shared (Editor)**, or **Shared (Viewer)** in one click. Production reverse-proxy templates (auto-HTTPS **Caddy**, **Nginx**, and **Cloudflare Access / Authentik** SSO header pass-through) are included under `docker/deploy/`.

---

## Option 3: Build & Run from Source (macOS Apple Silicon, Linux, WSL2)

**Prerequisites:** Python `3.12+`, Node.js `20+`, and `ffmpeg`/`ffprobe` (`brew install ffmpeg` or `apt install ffmpeg`).

```bash
git clone https://github.com/nikhilgiji/OcuCycle.git && cd OcuCycle
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[ai,scale]"              # Use ".[gpu,scale]" for Linux CUDA
npm --prefix frontend ci && npm --prefix frontend run build

# All-in-one local launch (API + Durable Worker + React UI + Built-In Docs Portal)
OCUCYCLE_OPEN_IN_BROWSER=1 python -m visionops.desktop
```

Or run the API server and worker separately (recommended during development):
```bash
# Terminal 1: FastAPI + Built React UI + /docs-portal
uvicorn visionops.api.app:create_app --factory --host 127.0.0.1 --port 8080

# Terminal 2: Durable Lease-Based Worker
ocucycle-server worker
```

---

## Foundation Weights & Supply-Chain Verification

No model weights are bundled in git or container images. Download public checkpoints into `./models/` with optional SHA-256 verification:

```bash
# Public Apache-2.0 / permissive defaults (SAM 2, Depth Anything V2, Grounding DINO, RT-DETR)
ocucycle-download-models --only all
ocucycle-download-models --only sam2 --checksums ./SHA256SUMS

# Gated Meta checkpoints (requires HF access approval & token)
export HF_TOKEN=hf_your_token_here
ocucycle-download-models --only sam3
ocucycle-download-models --only dinov3
```

### Verify Signed Container Digests & SBOM / Provenance
```bash
# 1. Verify Sigstore Cosign keyless OIDC signature on GHCR
cosign verify ghcr.io/nikhilgiji/ocucycle:v4.1.0-cpu \
  --certificate-identity-regexp="^https://github.com/nikhilgiji/OcuCycle/.github/workflows/docker-release.yml@" \
  --certificate-oidc-issuer="https://token.actions.githubusercontent.com"

# 2. Inspect SLSA Build Provenance & CycloneDX/SPDX SBOM
docker buildx imagetools inspect ghcr.io/nikhilgiji/ocucycle:v4.1.0-cpu --format "{{json .Provenance}}"

# 3. Verify local cryptographic Security Audit Log chain
ocucycle security verify-audit
```

---

## Environment Variables Reference (`.env`)

| Variable | Default | Description |
| :--- | :--- | :--- |
| `OCUCYCLE_HOST` / `OCUCYCLE_PORT` | `127.0.0.1` / `8080` | Bind interface and HTTP port (`0.0.0.0` inside containers; compose binds `127.0.0.1:8080:8080` by default) |
| `OCUCYCLE_SERVER_MODE` | `local` | `local`, `docker`, or `team` (enables server-scoped in-browser directory picker instead of native OS dialogs) |
| `OCUCYCLE_AUTH_MODE` | `off` | `off` (single-user), `local` (accounts, HS256 JWT cookies, `ocu_live_...` API keys, Project RBAC), or `proxy` (SSO headers) |
| `OCUCYCLE_JWT_SECRET` | *(ephemeral random)* | Explicit HS256 signing secret — **required** for persistent sessions in `local` Team deployments |
| `OCUCYCLE_SESSION_TTL_HOURS` | `72` | Browser session JWT lifetime in hours |
| `OCUCYCLE_COOKIE_SECURE` | `auto` | Sets `Secure` attribute on session cookies when behind HTTPS or explicitly `true` |
| `OCUCYCLE_PROXY_USER_HEADER` | `X-Forwarded-User` | Trusted reverse-proxy identity header when `OCUCYCLE_AUTH_MODE=proxy` |
| `OCUCYCLE_DATABASE_URL` | *(SQLite WAL)* | Optional PostgreSQL 16 DSN (`postgresql+psycopg://user:pass@postgres:5432/ocucycle`) |
| `OCUCYCLE_INPUT_ROOT` | `./data/input` | Approved read/upload root for source videos and raw assets |
| `OCUCYCLE_OUTPUT_ROOT` | `./data/output` | Approved writable root for extracted frames, datasets, and exports |
| `OCUCYCLE_STATE_DIR` | `./var/state` | Durable SQLite databases, Alembic metadata, security audit log, and thumbnail/proxy caches |
| `OCUCYCLE_MODELS_DIR` | `./models` | Directory for downloaded foundation weights and uploaded checkpoints |
| `OCUCYCLE_CACHE_MAX_GB` | `5.0` | Disk quota in GB for sharded WebP thumbnails & 720p video proxies with automatic LRU eviction (`VISIONOPS_CACHE_MAX_GB` alias supported) |
| `OCUCYCLE_ALLOW_UNSAFE_PICKLE` | `false` | Keeps `torch.load(..., weights_only=True)` enforced by default; set `true` only for explicitly trusted legacy checkpoints |
| `OCUCYCLE_MAX_IMAGE_PIXELS` | `178956970` | Pillow decompression-bomb guard ceiling (`PIL.Image.MAX_IMAGE_PIXELS`) |
| `HF_TOKEN` | *(unset)* | Optional Hugging Face token for gated models (`SAM 3`, `DINOv3`) and Hub push/pull |
