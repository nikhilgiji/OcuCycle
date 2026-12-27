# OcuCycle — End-to-End VisionOps Studio (`V3.5`)

**OcuCycle** is a pure **Apache-2.0**, self-hosted, inference-only computer vision engineering workspace built for solo workstations and multi-engineer AI teams.

## Two Official Ways to Run

### 1. Docker & Docker Compose (CPU, NVIDIA CUDA 12.4 GPU, or Team Server)
```bash
# Solo NVIDIA CUDA 12.4 GPU
docker compose -f docker/docker-compose.yml --profile gpu up --build

# Multi-Engineer Team Server (PostgreSQL 16 + Built-In Accounts & Project RBAC)
docker compose -f docker/docker-compose.yml --profile team-gpu up --build
```

### 2. Build & Run from Source (macOS Apple Silicon, Linux, WSL2)
```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[ai,scale]"
npm --prefix frontend ci && npm --prefix frontend run build

# Launch Studio UI + API + Durable Worker + Built-In Docs Portal
VISIONOPS_OPEN_IN_BROWSER=1 python -m visionops.desktop
```

Open **http://127.0.0.1:8080** in your browser, browse the built-in unified Docs Portal at **http://127.0.0.1:8080/docs-portal/docs.html**, or inspect the live OpenAPI schema at **http://127.0.0.1:8080/docs**.
