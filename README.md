# OcuCycle — End-to-End VisionOps Studio

[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![Documentation](https://img.shields.io/badge/Docs-Built--In_%2B_ReadTheDocs-indigo.svg)](https://visionops-studio.readthedocs.io/en/latest/)
[![Python 3.12+](https://img.shields.io/badge/python-3.12%2B-3776AB.svg)](https://www.python.org/)
[![Docker](https://img.shields.io/badge/Deploy-Docker_%2B_Source-2496ED.svg)](docker/docker-compose.yml)
[![Release](https://img.shields.io/badge/version-v3.5-emerald.svg)](CHANGELOG.md)
[![Medium](https://img.shields.io/badge/Medium-Architecture_Deep_Dive-000000?logo=medium&logoColor=white)](https://medium.com/@nikhilfrancisgiji/inside-visionops-studio-building-a-self-hosted-mcp-native-computer-vision-workspace-with-safe-c1abae9925bb)

**OcuCycle** is a pure **Apache-2.0**, self-hosted, inference-only **End-to-End VisionOps Studio** for solo vision engineers and multi-engineer AI teams. It closes the complete computer vision data loop — from raw video ingestion, million-scale dataset cataloging, Git-style dataset versioning (**VisionVCS**), and foundation auto-labeling to live video telemetry, multi-task evaluation, Safe Deterministic RSI, edge conversion, and multimodal **SFT / RLHF / GRPO** post-training.

> **Scope Boundary:** OcuCycle is strictly **data-centric and inference-only** with **zero AGPL-3.0 dependencies**. It prepares, versions, curates, auto-labels, evaluates, and exports pristine training datasets — then hands off cleanly to your external training framework (PyTorch, RF-DETR, Hugging Face, TRL, Qwen-VL, LLaMA-Factory).

---

## Official Deployment Options (V3.5)

OcuCycle V3.5 is distributed exclusively through **two clean, reliable paths** — no monolithic `.exe` or `.dmg` binaries:

1. **Docker & Docker Compose** *(Recommended for Teams & NVIDIA CUDA GPUs)* — Solo CPU, Solo NVIDIA CUDA 12.4 GPU, or **Self-Hosted Team Server** (PostgreSQL 16 + Built-In Accounts + Project RBAC).
2. **Build & Run from Source** *(Recommended for macOS Apple Silicon MPS & Developers)* — Native Python 3.12 + React/Vite local workstation.

---

## Option 1: Run with Docker & Docker Compose

### A. Solo Local Workstation (CPU or NVIDIA CUDA 12.4 GPU)

#### CPU Profile (macOS, Linux, Windows Docker Desktop)
```bash
git clone https://github.com/nikhilgiji/VisionOps-Studio.git
cd VisionOps-Studio

# Build & launch OcuCycle Studio + Built-In Docs Portal on http://127.0.0.1:8080
docker compose -f docker/docker-compose.yml --profile cpu up --build
```

#### NVIDIA CUDA 12.4 GPU Profile (Linux / WSL2 with NVIDIA Container Toolkit)
**Prerequisites on the host:**
1. NVIDIA GPU with working host drivers (`nvidia-smi`).
2. [Docker Engine](https://docs.docker.com/engine/install/) + [Docker Compose v2](https://docs.docker.com/compose/install/).
3. [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html) configured (`sudo nvidia-ctk runtime configure --runtime=docker && sudo systemctl restart docker`).

```bash
# Verify Docker GPU access
docker run --rm --gpus all nvidia/cuda:12.4.1-base-ubuntu22.04 nvidia-smi

# Launch OcuCycle with CUDA 12.4 PyTorch, ONNX Runtime GPU, FFmpeg, Polars & FAISS
docker compose -f docker/docker-compose.yml --profile gpu up --build

# (Optional) Pre-download open-source foundation weights into host ./models/
docker compose -f docker/docker-compose.yml exec ocucycle-gpu \
  visionops-download-models --models-dir /app/models --only all
```

**Mount custom host/NAS storage paths:**
```bash
VISIONOPS_INPUT_HOST=/mnt/nas/videos \
VISIONOPS_OUTPUT_HOST=/mnt/nas/ocucycle_out \
VISIONOPS_MODELS_HOST=/mnt/fast_ssd/models \
docker compose -f docker/docker-compose.yml --profile gpu up --build
```

---

### B. Multi-Engineer Team Server (PostgreSQL + Accounts + Project RBAC)

When multiple computer vision engineers need to collaborate on the same projects, datasets, labeling branches, and RLHF evaluations, launch the **Team Profile** on a shared GPU server or VPC:

```bash
cp .env.example .env
# Set strong POSTGRES_PASSWORD and VISIONOPS_JWT_SECRET in .env

# Team Server with NVIDIA CUDA 12.4 GPU + PostgreSQL 16 + Built-In Accounts & RBAC
docker compose -f docker/docker-compose.yml --profile team-gpu up --build

# Or CPU-only Team Server
docker compose -f docker/docker-compose.yml --profile team-cpu up --build
```

#### How Team Collaboration Works in OcuCycle
1. **First-Run Admin Bootstrap:** Open `http://<your-server>:8080` in any teammate's browser. Create the first **Global Admin** account directly in the UI (zero external cloud auth required).
2. **Project-Level RBAC (`Admin` / `Editor` / `Viewer`):** Click **Team** in the top bar to add engineer accounts and assign per-project roles:
   - **`Admin`:** Create/delete projects, manage members, approve mutating workflows, tag production dataset releases.
   - **`Editor`:** Upload videos/images, run pipelines and auto-labeling, commit VisionVCS branches, run Live Inference, vote in the RLHF Arena.
   - **`Viewer`:** Read-only access to Dataset Catalog, Plotly telemetry dashboards, evaluation reports, and exports.
3. **Git-Style Async Dataset Collaboration (VisionVCS):** Engineers work concurrently on isolated branches (`data/night-batch`, `labels/sam3-v2`) without overwriting each other's files, inspect **Semantic IoU Diffs**, resolve 3-way annotation conflicts in the UI, and merge cleanly to `main`.
4. **Automatic Author & Annotator Attribution:** Every VisionVCS commit and RLHF-V Preference Arena vote automatically stamps the signed-in engineer's email — unlocking true multi-annotator **Cohen's κ** inter-annotator agreement out of the box.
5. **Personal API Keys & Enterprise SSO:** Generate `ocu_live_...` API keys in the **Team** modal for headless `vision` CLI / Python SDK automation, or set `VISIONOPS_AUTH_MODE=proxy` behind Cloudflare Access, Authelia, Authentik, or corporate OIDC proxies.
6. **Docker-Safe Server Folder Browser:** Every **Browse** button inside Docker automatically opens a secure, server-scoped in-browser directory picker so remote teammates can browse mounted NAS/project folders without needing local OS dialogs.

---

## Option 2: Build & Run from Source (macOS Apple Silicon, Linux, WSL2)

**Prerequisites:** Python 3.12+, Node.js 20+, and `ffmpeg`/`ffprobe` (`brew install ffmpeg` or `apt install ffmpeg`).

```bash
git clone https://github.com/nikhilgiji/VisionOps-Studio.git
cd VisionOps-Studio

# 1. Create virtualenv & install core + AI + scale extras
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[ai,scale]"          # Use ".[gpu,scale]" on Linux with NVIDIA CUDA

# 2. Build the React frontend (served directly by FastAPI alongside /docs-portal)
npm --prefix frontend ci
npm --prefix frontend run build

# 3. (Optional) Download open-source foundation model weights into ./models/
visionops-download-models --only all

# 4. Launch OcuCycle Studio (API + Durable Worker + React UI + Docs Portal)
VISIONOPS_OPEN_IN_BROWSER=1 python -m visionops.desktop
```

Or run the API server and worker separately in two terminals (ideal for development or Team mode from source):
```bash
# Terminal 1: FastAPI Server + React UI + Built-In Docs Portal
uvicorn visionops.api.app:create_app --factory --host 127.0.0.1 --port 8080

# Terminal 2: Durable Background Worker
visionops worker
```

Open **http://127.0.0.1:8080** (built-in unified Documentation Portal at **http://127.0.0.1:8080/docs-portal/docs.html**; OpenAPI Swagger at **http://127.0.0.1:8080/docs**).

---

## Key Capabilities (`V3.5`)

| Module | What It Does |
|---|---|
| **Isolated Projects & Team RBAC** | Dedicated root folder per project, strict media/job/run isolation, opt-in local Accounts/JWT/API-Keys or Proxy SSO, and `Admin` / `Editor` / `Viewer` project permissions. |
| **Dataset Catalog (1M+)** | SQLite WAL / PostgreSQL streaming media indexer with O(1) keyset pagination (`0.34 ms` @ 1M rows), lazy thumbnails, 720p video proxies, Zero-Copy S3/MinIO Virtual Mounts, and chunked batch transforms. |
| **Dataset & Pipeline Versioning (VCS)** | Independent Train/Val/Test split versioning, composite snapshots, immutable Pipeline DAG versioning with 1-click rollback, **Git-Style VisionVCS** (CAS commits, branches, tags, COCO round-trip, Semantic IoU Diff, 3-way conflict resolution), and **Multi-Camera Synchronized Episodes**. |
| **Embeddings & One-Shot Labeling (VLM)** | 2D PCA semantic cluster map, cosine similarity search, cross-split leakage matrix, and 3-stage **SAM Visual Exemplar Proposer → BYOM VLM Judge → RF-DETR/YOLO Student** pipeline. |
| **Curation, Shards & Post-Training** | Content-addressed blob store (`ingest`/`fsck`/`gc`), sequential **WebDataset `.tar`** + Parquet/SQLite sharding (`1,745 MB/s`), motion-gated keyframes, SemDeDup coresets, deterministic **PII face/plate redaction** with SHA-256 receipts, weighted mixtures, **Multimodal SFT Packager & Hygiene Gate** (Qwen-VL/ShareGPT/LLaVA), **Blind Elo RLHF-V Arena** (TRL DPO/KTO/RM), **Verifiable RLVR / GRPO** builder, and Polars/FAISS/Ray scale accelerators. |
| **Video & Image Studios** | Multi-video batch extraction (Every Nth or Target FPS, single-folder merge, fast JPG/PNG/WebP), synchronized **Side-by-Side Video Compare & Hard-Frame Extractor** with customizable failure classes, unbounded scrollable Image Grid with Prev/Next preview, and inverse-coordinate provenance transforms. |
| **Dataset & QC** | Anti-leakage source-grouped splits, Laplacian Blur QC, **Dataset Doctor** (CSV/JSON/XML export), Visual Similarity Search (CSV/JSON/Folder export), and SQL Metadata Export. |
| **Auto Segment, Depth & Detect** | **SAM 2 / SAM 3 / DINOv3+SAM 2** polygon segmentation, **Depth Anything V2 (Relative & Metric)** 16-bit depth + 5 colormaps, and **Grounding DINO / RT-DETR-Large** bounding-box detection across Images or Videos with Save-Frames toggle and COCO/YOLO/Label Studio exports. |
| **Live Inference & Metrics** | Run custom checkpoints (`.pt`, `.onnx`, `.torchscript`, `.tflite`, `.mlpackage`, HF Depth) + YAML class maps across 7 vision tasks with visual overlays, run history, interactive **Plotly** latency/FPS/confidence dashboards, and zero silent fallback. |
| **Model Evaluation & Safe RSI** | Multi-task evaluation across **Object Detection (TIDE + Safe Deterministic RSI)**, **Segmentation (mIoU/Dice)**, **Depth (AbsRel/RMSE/SILog/δ1–3)**, **Classification (Top-1/5, Macro-F1, Confusion Matrix)**, and **Post-Training Audits** (Label Noise, Slice Regression Matrix, Temporal Video Flicker, FP32 vs. INT8 Quantization Parity). |
| **Conversion Studio** | Upfront conversion compatibility matrix for PyTorch / ONNX → ONNX / TorchScript / CoreML / TFLite / TensorRT plans with FP32/FP16/INT8 precision and automatic **ONNX Runtime** parity verification. |
| **Agent, MCP & Integrations** | Native MCP tool server (`/api/v1/mcp/manifest`), 5 LLM providers (Ollama, vLLM, OpenAI, Gemini, Anthropic) with mandatory human dry-run approval gate, plus S3/MinIO, Label Studio push, MLflow sync, and SQL exports. |

---

## Unified `vision` CLI, Python SDK & CI Quality Gates

```bash
# Workspace health, accelerators & real-hardware benchmarks
vision status
vision accelerators
vision benchmark --profile standard --markdown var/state/benchmarks/latest.md

# Git-style VisionVCS workflow
vision add ./data/output/coco128 --split train
vision commit -m "Baseline curated train split"
vision diff main exp/relabel

# Multimodal SFT / RLVR & headless CI exit-code gates (exit 0 = PASS, exit 2 = FAIL)
vision sft export --from-vcs HEAD -o ./sft_out --format qwen_vl
vision sft validate ./sft_out/train.jsonl --strict
vision eval parity --fp32 fp32.json --quant int8.json --gt gt.json --max-f1-drop 0.02
```

```python
from visionops.sdk import VisionOps

# Works locally or against a Team Server using a Personal API Key (ocu_live_...)
with VisionOps("http://127.0.0.1:8080", api_key="ocu_live_...") as client:
    videos = client.video.list_sources()
    job = client.video.extract_frames([videos[0]["relative_path"]], "frames_01", mode="fps", target_fps=2.0)
    print(job.wait())
```

---

## Configuration (`.env`)

Copy `.env.example` to `.env` to configure storage, database, or Team mode:

| Variable | Default | Description |
|---|---|---|
| `VISIONOPS_HOST` / `VISIONOPS_PORT` | `127.0.0.1` / `8080` | Server bind interface and port (`0.0.0.0` inside Docker) |
| `VISIONOPS_SERVER_MODE` | `local` | `local`, `docker`, or `team` (auto-switches Browse to Docker-safe in-browser picker) |
| `VISIONOPS_AUTH_MODE` | `off` | `off` (single-user), `local` (built-in accounts + JWT + API keys + RBAC), or `proxy` (SSO headers) |
| `VISIONOPS_JWT_SECRET` | *(auto-generated)* | Secret for HS256 session tokens (set explicitly in production Team Docker deployments) |
| `VISIONOPS_DATABASE_URL` | *(SQLite WAL)* | Optional PostgreSQL URL (`postgresql+psycopg://...`) — enabled automatically in `team-*` Docker profiles |
| `VISIONOPS_INPUT_ROOT` / `OUTPUT_ROOT` | `./data/input` / `./data/output` | Approved media storage roots (or mounted NAS/NFS host volumes) |
| `VISIONOPS_MODELS_DIR` | `./models` | Directory for downloaded foundation weights and uploaded checkpoints |
| `HF_TOKEN` | *(unset)* | Optional Hugging Face token for gated models (`SAM 3`, `DINOv3`) |

---

## Documentation & Deep Dives

- **Built-In Unified Docs Portal:** Open [website/docs.html](website/docs.html) locally or visit `/docs-portal/docs.html` on any running OcuCycle server (22 complete product + API/SDK/CLI guides with `⌘K` search).
- **Medium Architecture Deep Dive:** [Inside VisionOps Studio: Building a Self-Hosted, MCP-Native Computer Vision Workspace with Safe Recursive Self-Improvement](https://medium.com/@nikhilfrancisgiji/inside-visionops-studio-building-a-self-hosted-mcp-native-computer-vision-workspace-with-safe-c1abae9925bb)
- **Markdown Guides:** [Getting Started](docs/getting-started.md) · [Workflows Guide](docs/workflows.md) · [Python SDK](docs/sdk.md) · [REST API & CLI](docs/api-and-cli.md) · [Architecture Deep Dive](docs/ARCHITECTURE_AND_DEEP_DIVE.md)
- **Governance & Specs:** [SECURITY.md](SECURITY.md) · [THREAT_MODEL.md](THREAT_MODEL.md) · [CONTRIBUTING.md](CONTRIBUTING.md) · [CHANGELOG.md](CHANGELOG.md)

---

## Auto-Labeling Models & Citations

OcuCycle integrates open-source foundation models for inference-only auto-labeling and diagnostics. **No model weights are packaged in this repository or its Docker images**; weights are downloaded directly from their official upstream repositories subject to each model's respective license:

| Studio | Model / Method | Upstream Checkpoint / Repo | Citation | License |
|---|---|---|---|---|
| **Auto Segment** | **SAM 2** (Hiera Large) | [`facebook/sam2-hiera-large`](https://huggingface.co/facebook/sam2-hiera-large) | Ravi et al., *"SAM 2: Segment Anything in Images and Videos"*, Meta AI (2024) | Apache-2.0 |
| **Auto Segment** *(Optional · Gated)* | **SAM 3** | [`facebook/sam3`](https://huggingface.co/facebook/sam3) | Meta AI *(requires Hugging Face access approval & `HF_TOKEN`)* | Upstream Meta License |
| **Auto Segment** *(Optional · Gated)* | **DINOv3** (ViT-L/16) | [`facebook/dinov3-vitl16-pretrain-lvd1689m`](https://huggingface.co/facebook/dinov3-vitl16-pretrain-lvd1689m) | Meta AI *(requires Hugging Face access approval & `HF_TOKEN`)* | Upstream Meta License |
| **Auto Depth & Live Depth** | **Depth Anything V2** (Small Relative & Metric Large) | [`depth-anything/Depth-Anything-V2-Small-hf`](https://huggingface.co/depth-anything/Depth-Anything-V2-Small-hf) · [`Depth-Anything-V2-Metric-Outdoor-Large-hf`](https://huggingface.co/depth-anything/Depth-Anything-V2-Metric-Outdoor-Large-hf) | Yang et al., *"Depth Anything V2"*, NeurIPS 2024 | Apache-2.0 *(Small)* / CC-BY-NC-4.0 *(Large/Metric — check upstream card)* |
| **Auto Detect** | **Grounding DINO** (Tiny) | [`IDEA-Research/grounding-dino-tiny`](https://huggingface.co/IDEA-Research/grounding-dino-tiny) | Liu et al., *"Grounding DINO: Marrying DINO with Grounded Pre-Training for Open-Set Object Detection"*, ECCV 2024 | Apache-2.0 |
| **Auto Detect** | **RT-DETR** (R50VD) | [`PekingU/rtdetr_r50vd`](https://huggingface.co/PekingU/rtdetr_r50vd) | Zhao et al., *"DETRs Beat YOLOs on Real-time Object Detection"*, CVPR 2024 | Apache-2.0 |
| **Model Evaluation & Safe RSI** | **TIDE** Error Diagnostics | [TIDE Methodology](https://arxiv.org/abs/2008.08115) | Bolya et al., *"TIDE: A General Toolbox for Identifying Object Detection Errors"*, ECCV 2020 | MIT |

## License

Licensed under the [Apache License 2.0](LICENSE).
