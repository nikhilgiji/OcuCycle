# Getting Started & Configuration (`OcuCycle V3.5`)

**OcuCycle** is a pure **Apache-2.0**, self-hosted, inference-only computer vision engineering workspace for data engineering, million-scale cataloging, Git-style VisionVCS, automatic labeling, live video evaluation, edge conversion, and multimodal SFT / RLHF / GRPO post-training.

!!! note "Hard Scope Boundary"
    OcuCycle **never trains or fine-tunes models** and ships with **zero AGPL-3.0 dependencies**. Train externally (PyTorch, RF-DETR, Hugging Face, TRL) and bring your saved weights (`.onnx`, `.torchscript`, `.pt`, or Hugging Face Transformers directories) into OcuCycle for data prep, auto-labeling, live video inference, multi-task evaluation, and conversion.

---

## Option 1: Docker & Docker Compose (Recommended for Teams & NVIDIA GPUs)

OcuCycle V3.5 ships four official Docker Compose profiles in `docker/docker-compose.yml` — **no desktop `.exe` or `.dmg` installers required**.

### Solo Workstation (CPU or NVIDIA CUDA 12.4 GPU)
```bash
git clone https://github.com/nikhilgiji/VisionOps-Studio.git
cd VisionOps-Studio

# CPU Profile (any Linux, macOS, or Windows Docker Desktop host)
docker compose -f docker/docker-compose.yml --profile cpu up --build

# NVIDIA CUDA 12.4 GPU Profile (requires NVIDIA Container Toolkit on host)
docker compose -f docker/docker-compose.yml --profile gpu up --build
```

### Multi-Engineer Team Server (PostgreSQL 16 + Built-In Accounts & RBAC)
Run a single shared OcuCycle server so multiple CV engineers collaborate from their browsers on shared projects, NAS storage, VisionVCS branches, and RLHF arenas:

```bash
cp .env.example .env
# Edit .env to set a strong POSTGRES_PASSWORD and VISIONOPS_JWT_SECRET

# Shared Team Server with NVIDIA GPU + PostgreSQL 16 + Built-In Accounts & Project RBAC
docker compose -f docker/docker-compose.yml --profile team-gpu up --build

# Or CPU-only Shared Team Server
docker compose -f docker/docker-compose.yml --profile team-cpu up --build
```

Open `http://<server-host>:8080` to bootstrap the first Global Admin account, invite teammates in the **Team** modal, and assign per-project `Admin` / `Editor` / `Viewer` roles.

---

## Option 2: Build & Run from Source (macOS Apple Silicon, Linux, WSL2)

### Prerequisites
- **Python 3.12+**
- **Node.js 20+** (for building the React/TypeScript frontend)
- **FFmpeg & FFprobe** (`brew install ffmpeg` on macOS, `apt install ffmpeg` on Ubuntu)

### Install & Launch
```bash
git clone https://github.com/nikhilgiji/VisionOps-Studio.git
cd VisionOps-Studio

# 1. Create virtualenv & install dependencies
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[ai,scale]"    # Use ".[gpu,scale]" on Linux with NVIDIA CUDA

# 2. Build the React frontend
npm --prefix frontend ci
npm --prefix frontend run build

# 3. Download open-source foundation weights into ./models/ (optional)
visionops-download-models --only all

# 4. Launch OcuCycle Studio (opens in browser on http://127.0.0.1:8080)
VISIONOPS_OPEN_IN_BROWSER=1 python -m visionops.desktop
```

Or run the FastAPI server and worker as separate processes:
```bash
# Terminal 1: FastAPI + Built React UI + Built-In Docs Portal
uvicorn visionops.api.app:create_app --factory --host 127.0.0.1 --port 8080

# Terminal 2: Durable Background Worker
visionops worker
```

Open **http://127.0.0.1:8080** in your browser (or the built-in Docs Portal at **http://127.0.0.1:8080/docs-portal/docs.html**).

---

## Downloading Open-Source Foundation Weights

Model weights are never packaged into git or Docker images. Download all public defaults or specific models into `./models/`:

```bash
# Download all public default models (SAM 2, Depth Anything V2, Grounding DINO, RT-DETR)
visionops-download-models --only all

# Or download individual models
visionops-download-models --only sam2
visionops-download-models --only depth
visionops-download-models --only depth-metric
visionops-download-models --only grounding-dino
visionops-download-models --only rtdetr
```

### Gated Meta Models (`SAM 3` & `DINOv3`)
After accepting Meta's license on Hugging Face, export `HF_TOKEN`:

```bash
export HF_TOKEN=hf_your_token_here
visionops-download-models --only sam3
visionops-download-models --only dinov3
```

---

## Environment Variables Reference (`.env`)

| Variable | Default | Description |
|---|---|---|
| `VISIONOPS_HOST` | `127.0.0.1` | Bind host (`0.0.0.0` in Docker / LAN Team servers) |
| `VISIONOPS_PORT` | `8080` | Bind port for FastAPI, React UI, and Built-In Docs Portal |
| `VISIONOPS_SERVER_MODE` | `local` | `local`, `docker`, or `team` (switches Browse buttons to server-scoped in-browser picker) |
| `VISIONOPS_AUTH_MODE` | `off` | `off` (single-user), `local` (built-in accounts + JWT/API keys + RBAC), or `proxy` (SSO headers) |
| `VISIONOPS_JWT_SECRET` | *(auto-generated)* | HS256 secret for team session tokens |
| `VISIONOPS_SESSION_TTL_HOURS` | `72` | Session cookie/JWT lifetime in hours |
| `VISIONOPS_PROXY_USER_HEADER` | `X-Forwarded-User` | Reverse-proxy identity header used when `VISIONOPS_AUTH_MODE=proxy` |
| `VISIONOPS_DATABASE_URL` | *(SQLite WAL)* | PostgreSQL URL (`postgresql+psycopg://...`) for concurrent multi-engineer teams |
| `VISIONOPS_INPUT_ROOT` | `./data/input` | Approved input media directory (or mounted NAS volume) |
| `VISIONOPS_OUTPUT_ROOT` | `./data/output` | Approved writable output directory |
| `VISIONOPS_STATE_DIR` | `./var/state` | Durable SQLite DB, logs, caches, and run metadata |
| `VISIONOPS_MODELS_DIR` | `./models` | Local foundation & custom model weights directory |
| `HF_TOKEN` | *(unset)* | Hugging Face token for gated checkpoints (`SAM 3`, `DINOv3`) |
