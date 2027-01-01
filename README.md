# OcuCycle
### Pure Apache-2.0 End-to-End Computer Vision Data, Post-Training & Spatial Studio

[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![Live Website](https://img.shields.io/badge/Website-OcuCycle_Live-0f172a.svg)](https://nikhilgiji.github.io/OcuCycle/)
[![Product Docs](https://img.shields.io/badge/Product_Docs-Interactive_Portal_(34_Guides)-6366f1.svg)](https://nikhilgiji.github.io/OcuCycle/docs.html)
[![API & SDK Ref](https://img.shields.io/badge/SDK_%26_API_Ref-Technical_Docs-indigo.svg)](https://nikhilgiji.github.io/OcuCycle/reference/)
[![Examples](https://img.shields.io/badge/Examples-7_UI_Guides_%2B_10_Scripts_%2B_6_Notebooks-8b5cf6.svg)](https://nikhilgiji.github.io/OcuCycle/resources.html#ui-walkthroughs)
[![Python 3.12+](https://img.shields.io/badge/python-3.12%2B-3776AB.svg)](https://www.python.org/)
[![Docker](https://img.shields.io/badge/Deploy-GHCR_Docker_%7C_Source-2496ED.svg)](docker/docker-compose.yml)
[![Release](https://img.shields.io/badge/version-v4.1.0-emerald.svg)](CHANGELOG.md)
[![Tests](https://img.shields.io/badge/tests-134%2F134_passing-10b981.svg)](backend/tests)
[![Container](https://img.shields.io/badge/Wolfi_Docker-0_HIGH%2FCRITICAL_CVEs-0ea5e9.svg)](docker/Dockerfile.cpu)
[![Medium](https://img.shields.io/badge/Medium-Architecture_Deep_Dive-000000?logo=medium&logoColor=white)](https://medium.com/@nikhilfrancisgiji/inside-ocucycle-building-a-self-hosted-mcp-native-computer-vision-workspace-with-safe-c1abae9925bb)

**OcuCycle** is a pure **Apache-2.0**, self-hosted, inference-only **End-to-End Computer Vision Studio** for solo vision engineers and multi-engineer AI teams. It closes the complete computer vision data loop — from raw video ingestion, 1M+ SQLite WAL + embedded DuckDB cataloging, Git-style dataset versioning (**VisionVCS**), 8-format interop & multimodal Lance, WebGL 1M embeddings, and foundation auto-labeling to Maker-Checker team review queues, WebGL2 3D LiDAR inspection, live video telemetry, multi-task evaluation, Safe Deterministic RSI, edge conversion, and multimodal **SFT / RLHF / GRPO** post-training.

> **Scope Boundary:** OcuCycle is strictly **data-centric and inference-only**, licensed under **Apache-2.0**. It prepares, versions, curates, auto-labels, evaluates, and exports pristine training datasets — then hands off cleanly to your external training framework (PyTorch, RF-DETR, Hugging Face, TRL, Qwen-VL, LLaMA-Factory).

### Start Here — Studio UI Walkthroughs, Docs & Code Examples

| What Are You Looking For? | Where to Go |
|---|---|
| **New to the Studio GUI? Click-by-Click Walkthroughs (7 Guides)** | [**Start with End-to-End Object Detection UI Guide**](examples/gui_walkthroughs/01_end_to_end_object_detection_ui.md) · [**All 7 Studio UI Walkthroughs**](examples/README.md#part-1--step-by-step-studio-ui-walkthroughs-start-here) (Video, Image, QC, Scale/VCS, AI Studios, Eval/Conversion, Team/Agent, 3D/Ray) |
| **"Which OcuCycle tool should I use for my CV task?"** | [**Resources & Modality Selector ↗**](https://nikhilgiji.github.io/OcuCycle/resources.html) — Interactive workflow picker, 7 UI walkthroughs, 16 engineering deep-dives, **10 Python examples**, and **6 Jupyter notebooks** |
| **Visual Feature Guides & Architecture Walkthroughs (34 Guides)** | [**Interactive Product Docs Portal ↗**](https://nikhilgiji.github.io/OcuCycle/docs.html) — Every section links directly to its UI walkthrough & runnable example (`⌘K` search) |
| **Python SDK, 271 REST Endpoints, CLI & Ops Specs** | [**Technical Developer Reference ↗**](https://nikhilgiji.github.io/OcuCycle/reference/) — Material-for-MkDocs spec (`docs/`), plus live Swagger at `http://127.0.0.1:8080/docs` |
| **Runnable Python Scripts (`from ocucycle...`) & Notebooks** | [**`examples/01..10`**](examples/README.md#part-2--runnable-python-sdk--rest-api-examples-from-ocucycle) (every Studio feature & all 9 integrations) · [**`notebooks/01..06`**](notebooks/) (6 verified modality cookbooks) |

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/ocucycle-overview-dark.png">
  <source media="(prefers-color-scheme: light)" srcset="docs/assets/dashboard-ui.png">
  <img alt="OcuCycle V4.1 — Isolated Projects Workspace Overview" src="docs/assets/dashboard-ui.png">
</picture>

<details>
<summary><strong>Preview V4.1 Studios (Dataset Catalog, Git VisionVCS Diff, One-Shot Canvas & Team RBAC)</strong></summary>

| Dataset Catalog (1M+ · Light / Dark) | Git-Style VisionVCS Semantic Diff |
|---|---|
| ![Dataset Catalog](docs/assets/ocucycle-catalog-dark.png) | ![Git VisionVCS Semantic Diff](docs/assets/ocucycle-visionvcs-diff.png) |
| **Interactive One-Shot Exemplar Canvas** | **Self-Hosted Team Collaboration & RBAC** |
| ![One-Shot Exemplar Canvas](docs/assets/ocucycle-oneshot-canvas.png) | ![Team RBAC Modal](docs/assets/ocucycle-team-rbac.png) |

</details>

---

## Official Deployment Options (`V4.1.0`)

OcuCycle V4.1 ships via **two immediately runnable deployment paths** (Docker + Build from Source) — zero monolithic `.exe` or `.dmg` installers *(PyPI wheel packaging is CI-verified and ready for future PyPI launch)*:

| Your Use Case | Recommended Option | Folder Browsing & GPU Behavior |
|---|---|---|
| **Solo Laptop / Mac (Apple Silicon MPS) / Full Local Folder Access** | **Option 2: Build from Source (`pip install -e ".[ai,scale]"`)** | Opens real native **macOS Finder / Windows Explorer** on any local folder + unlocks **Apple Silicon Metal/MPS** or local CUDA GPU |
| **Solo Zero-Setup Docker Workstation (No Login, No Postgres)** | **Option 1A: `docker/compose.solo.yml`** (`0 HIGH/CRITICAL CVE` Chainguard Wolfi) | Strictly `127.0.0.1:8080`, zero `.env` needed — automatically mounts **Downloads, Documents & Desktop** zero-copy into the Browse picker (macOS, Windows & Linux; never `~/.ssh`/`~/.aws`/`Keychains`) + optional `OCUCYCLE_EXTRA_HOST` / `OCUCYCLE_NFS_HOST` drives + browser **Upload Folder** fallback |
| **Company / Lab Multi-Engineer Team Server** | **Option 1B: `docker/docker-compose.yml` (`--profile team-cpu` / `team-gpu`)** | Shared PostgreSQL 16 + Built-In Accounts/RBAC or Enterprise SSO + 1-click Private/Shared projects; teammates open the server URL in their browser and work over mounted **NAS / NFS / S3** storage |

1. **Docker & Docker Compose** *(Fastest Zero-Setup Start for Solo CPU/GPU, Teams, NAS/NFS & NVIDIA CUDA GPUs)* — **0 HIGH/CRITICAL CVE Chainguard Wolfi** multi-arch CPU (`amd64`/`arm64`), NVIDIA CUDA GPU, or **Self-Hosted Team Server** (PostgreSQL 16 + Built-In Accounts + 1-Click Private/Shared Project Visibility + RBAC + Cosign signatures on GHCR).
2. **Build & Run from Source + 60-Second Instant Demo** *(Recommended for macOS Apple Silicon MPS, Native Finder Browsing & Contributors)* — Native Python 3.12 + React/Vite local workstation including `ocucycle demo`, `ocucycle doctor --verify-gpu`, 4 dataset migrators, and `OcuCycleDataset`.

### Instant 60-Second Quickstart (Source + Built-In Demo)
```bash
git clone https://github.com/nikhilgiji/OcuCycle.git && cd OcuCycle
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[ai,scale]"            # Or `pip install -e .` for lightweight core (zero PyTorch)
npm --prefix frontend ci && npm --prefix frontend run build

# Generate a self-contained demo (Catalog, 2 VisionVCS branches, Model A vs. B evals)
ocucycle demo

# Or migrate an existing FiftyOne / Roboflow / Label Studio / CVAT export in 1 command:
ocucycle import-from roboflow ./exports/dataset.zip --project-name "My Vision Project"

# Launch OcuCycle Studio UI + Built-In Docs Portal on http://127.0.0.1:8080
OCUCYCLE_OPEN_IN_BROWSER=1 python -m ocucycle.desktop
```

---

## Option 1: Run with Docker & Docker Compose

### A. Solo Local Workstation (`docker/compose.solo.yml` — Zero `.env` / Zero Postgres Required)

> **Cross-OS Local Folder Browsing (macOS, Windows & Linux):** `docker/compose.solo.yml` automatically mounts your **Downloads**, **Documents**, and **Desktop** folders (via `${HOME:-${USERPROFILE}}` — working out of the box on macOS, Linux, and Windows PowerShell/CMD/WSL2) into the **My Computer** tabs of OcuCycle's Browse modal with zero file copying — while **never** mounting `~/.ssh`, `~/.aws`, `~/.gnupg`, `~/.kube`, or `~/Library/Keychains`. Need another drive (e.g. `/Volumes/MySSD` or `D:\Datasets`) or a mounted NAS/NFS share? Pass `OCUCYCLE_EXTRA_HOST` or `OCUCYCLE_NFS_HOST`. Even with bare `docker run` (no mounts), click **Upload Folder** inside the Browse modal to stream any folder via your OS picker. For Apple Silicon Metal/MPS GPU acceleration, use **Option 2 (Build from Source)**.

#### CPU Solo Workstation (macOS, Linux, Windows PowerShell / CMD / WSL2)
```bash
git clone https://github.com/nikhilgiji/OcuCycle.git
cd OcuCycle

# Zero-config local solo launch (127.0.0.1:8080, no login, no Postgres; auto-mounts Downloads/Documents/Desktop)
docker compose -f docker/compose.solo.yml up --build

# Optional: also expose an external SSD or custom dataset drive as the "Local" tab
# macOS / Linux:
OCUCYCLE_EXTRA_HOST=/Volumes/MySSD docker compose -f docker/compose.solo.yml up
# Windows PowerShell:
# $env:OCUCYCLE_EXTRA_HOST="D:\Datasets"; docker compose -f docker/compose.solo.yml up
# Native Linux (if host ~/Downloads is chmod 700):
# OCUCYCLE_UID=$(id -u) OCUCYCLE_GID=$(id -g) docker compose -f docker/compose.solo.yml up
```

#### NVIDIA CUDA GPU Solo Workstation (Linux / WSL2 with NVIDIA Container Toolkit)
**Prerequisites on the host:**
1. NVIDIA GPU with working host drivers (`nvidia-smi`).
2. [Docker Engine](https://docs.docker.com/engine/install/) + [Docker Compose v2](https://docs.docker.com/compose/install/).
3. [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html) configured (`sudo nvidia-ctk runtime configure --runtime=docker && sudo systemctl restart docker`).

```bash
# Verify Docker GPU access
docker run --rm --gpus all nvidia/cuda:12.4.1-base-ubuntu22.04 nvidia-smi

# Launch OcuCycle Solo GPU with locked PyTorch 2.16 CUDA, ONNX Runtime GPU, FFmpeg, Polars & FAISS
docker compose -f docker/compose.solo.yml --profile gpu up --build

# (Optional) Pre-download open-source foundation weights into host ./models/
docker compose -f docker/compose.solo.yml exec ocucycle-solo-gpu \
  ocucycle-download-models --models-dir /app/models --only all
```

**Mount custom local or NAS storage paths:**
```bash
OCUCYCLE_INPUT_HOST=/mnt/nas/videos \
OCUCYCLE_OUTPUT_HOST=/mnt/nas/ocucycle_out \
OCUCYCLE_MODELS_HOST=/mnt/fast_ssd/models \
docker compose -f docker/compose.solo.yml --profile gpu up --build
```

---

### B. Multi-Engineer Team Server (PostgreSQL + Accounts + Project RBAC)

When multiple computer vision engineers need to collaborate on the same projects, datasets, labeling branches, and RLHF evaluations, launch the **Team Profile** on a shared GPU server or VPC:

```bash
cp .env.example .env
# Set strong POSTGRES_PASSWORD and OCUCYCLE_JWT_SECRET in .env

# Team Server with NVIDIA CUDA 12.4 GPU + PostgreSQL 16 + Built-In Accounts & RBAC
docker compose -f docker/docker-compose.yml --profile team-gpu up --build

# Or CPU-only Team Server
docker compose -f docker/docker-compose.yml --profile team-cpu up --build

# Mount unlimited company NFS / SMB / NAS / RAID drives (keeps cap_drop: [ALL], zero container privileges)
cp docker/compose.drives.example.yml docker/compose.drives.yml
docker compose -f docker/docker-compose.yml -f docker/compose.drives.yml --profile team-gpu up -d

# Verify NVIDIA CUDA / Apple MPS GPU, ONNX Runtime & mounted drives in 1 command
docker exec ocucycle-team-gpu ocucycle doctor --verify-gpu
```

> **Full GPU & Drive Mounting Guide:** See [docs/gpu-and-storage.md](docs/gpu-and-storage.md) for Solo Docker (`OCUCYCLE_EXTRA_HOST` + `OCUCYCLE_NFS_HOST`), Team GPU servers, Windows/Linux/macOS Native GPU setup, and zero-restart Browser Cloud/NAS Mounts.
>
> **Runnable Examples for Every Feature & Integration:** Browse [examples/](examples/) (`01`–`10` covering every Studio module + S3/MinIO, Label Studio, MLflow, Hugging Face, SQL, DuckDB `httpfs`, external trainers & Ollama/OpenAI/Gemini MCP) and [notebooks/](notebooks/) (`01`–`06` covering all 12 Production CV Blueprint engines).

#### How Team Collaboration Works in OcuCycle
1. **First-Run Admin Bootstrap:** Open `http://<your-server>:8080` in any teammate's browser. Create the first **Global Admin** account directly in the UI (zero external cloud auth required).
2. **Project-Level RBAC (`Admin` / `Editor` / `Viewer`):** Click **Team** in the top bar to add engineer accounts and assign per-project roles:
   - **`Admin`:** Create/delete projects, manage members, approve mutating workflows, tag production dataset releases.
   - **`Editor`:** Upload videos/images, run pipelines and auto-labeling, commit VisionVCS branches, run Live Inference, vote in the RLHF Arena.
   - **`Viewer`:** Read-only access to Dataset Catalog, Plotly telemetry dashboards, evaluation reports, and exports.
3. **Git-Style Async Dataset Collaboration (VisionVCS):** Engineers work concurrently on isolated branches (`data/night-batch`, `labels/sam3-v2`) without overwriting each other's files, inspect **Semantic IoU Diffs**, resolve 3-way annotation conflicts in the UI, and merge cleanly to `main`.
4. **Automatic Author & Annotator Attribution:** Every VisionVCS commit and RLHF-V Preference Arena vote automatically stamps the signed-in engineer's email — unlocking true multi-annotator **Cohen's κ** inter-annotator agreement out of the box.
5. **Personal API Keys & Enterprise SSO:** Generate `ocu_live_...` API keys in the **Team** modal for headless `vision` CLI / Python SDK automation, or set `OCUCYCLE_AUTH_MODE=proxy` behind Cloudflare Access, Authelia, Authentik, or corporate OIDC proxies.
6. **Docker-Safe Server Folder Browser:** Every **Browse** button inside Docker automatically opens a secure, server-scoped in-browser directory picker so remote teammates can browse mounted NAS/project folders without needing local OS dialogs.

---

## Option 2: Build & Run from Source (macOS Apple Silicon, Linux, WSL2)

**Prerequisites:** Python 3.12+, Node.js 20+, and `ffmpeg`/`ffprobe` (`brew install ffmpeg` or `apt install ffmpeg`).

```bash
git clone https://github.com/nikhilgiji/OcuCycle.git
cd OcuCycle

# 1. Create virtualenv & install core + AI + scale extras
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[ai,scale]"          # Use ".[gpu,scale]" on Linux with NVIDIA CUDA

# 2. Build the React frontend (served directly by FastAPI alongside /docs-portal)
npm --prefix frontend ci
npm --prefix frontend run build

# 3. (Optional) Download open-source foundation model weights into ./models/
ocucycle-download-models --only all

# 4. Launch OcuCycle Studio (API + Durable Worker + React UI + Docs Portal)
OCUCYCLE_OPEN_IN_BROWSER=1 python -m visionops.desktop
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

## Key Capabilities (`V4.1.0`)

| Module | What It Does |
| :--- | :--- |
| **Isolated Projects, Team RBAC & Audit Log** | Dedicated root folder per project (with move/copy/switch relocation), opt-in local Accounts/HS256 JWT/API-Keys or Proxy SSO (`Admin` / `Editor` / `Viewer`), and cryptographic SHA-256 hash-chained `SecurityAuditLog`. |
| **Dataset Catalog (1M+) & Embedded DuckDB** | SQLite WAL / PostgreSQL streaming media indexer (`77,641 rows/s` 1M ingest, `0.45 ms` keyset paging @ 1M rows, `187.3 MB` peak RSS), live `< 10 ms` DuckDB cross-filtering histograms, Natural-Language-to-SQL slice bar, GT vs. Model A/B box overlays + clickable TP/FP/FN drill-down, automated Brain quality scoring (Uniqueness, Hardness, Mistakenness), bounded LRU thumbnail/720p proxy cache, and Zero-Copy S3/MinIO/NAS Virtual Mounts. |
| **Dataset & Pipeline Versioning (VisionVCS)** | Independent Train/Val/Test split versioning, composite snapshots, immutable Pipeline DAG versioning with 1-click rollback, **Git-Style VisionVCS** (`3.62 ms` CAS commit, `0.94 ms` Hungarian IoU Semantic Diff, 3-way conflict resolution), and **Multi-Camera Synchronized Episodes** with interactive synchronized multi-cam scrubber. |
| **8-Format Interop, Lance & Cloud `httpfs`** | Round-trip tested importers/exporters for **Pascal VOC, CVAT XML, Cityscapes, TFRecords, OBB (Rotated Boxes), 2D Keypoints/Pose, Semantic Masks, & HF Parquet**, unified multimodal **Lance** export, zero-copy **DuckDB `httpfs`** querying over remote S3/R2/GCS/HTTPS Parquet, and Hugging Face Hub push/pull. |
| **WebGL 1M Embeddings, Text/Patch Search & One-Shot** | GPU-accelerated Canvas/WebGL UMAP/t-SNE/PCA explorer (zero 100-class cap) with freehand lasso → tag/branch/export, zero-shot CLIP/SigLIP text-to-image & object-crop similarity, cross-split leakage matrix, and 3-stage **SAM Exemplar Proposer → BYOM VLM Judge → RF-DETR/YOLO** pipeline. |
| **Team Review Queues, External Training & Plugins** | Native Maker-Checker QA (`needs_review → approved / changes_requested`), threaded box comments, undo/redo, multi-reviewer **Cohen's κ** consensus, 8 external training dispatchers (CLI, Docker, Slurm, Modal, RunPod, SkyPilot, K8s, GH Actions) with auto prediction ingestion, and sandboxed `@ocucycle_operator` Python-only plugins (zero React required). |
| **Curation, Shards & Post-Training (SFT/RLHF/GRPO)** | Content-addressed blob store (`415.5 MB/s` SHA-256), sequential **WebDataset `.tar`** sharding (`1,659 MB/s` crash-resumable stream), motion-gated keyframes, SemDeDup coresets, deterministic **PII face/plate redaction** + SHA-256 receipts, weighted mixtures, **Multimodal SFT Packager & Hygiene Gate** (Qwen-VL/ShareGPT/LLaVA), **Blind Elo RLHF-V Arena** (TRL DPO/KTO/RM), **Verifiable RLVR / GRPO**, and Polars/FAISS/Ray scale accelerators. |
| **Experimental 3D Spatial & Ray Compute** | Instanced **WebGL2 3D Viewer** for LiDAR point clouds (`.pcd`, `.ply`, `.las`), 3D oriented cuboids, camera frustums, and BEV projections; bounded-RAM **MCAP / ROS2 / nuScenes** ring-buffer streaming; and multi-node **Ray Cluster** distributed job pools. |
| **AI Studios, Live Telemetry, Eval & Conversion** | **SAM 2 / SAM 3 / DINOv3+SAM 2**, **Depth Anything V2 (Relative & Metric)**, **Grounding DINO / RT-DETR**, 7-task Live Inference with Plotly telemetry, Multi-Task Evaluation (**TIDE + Safe RSI**, mIoU/Dice, Depth AbsRel/RMSE/δ1–3, Classification F1, Label Noise, Slice Regression, Flicker, Quantization Parity), ONNX/TorchScript/CoreML/TFLite conversion + ORT parity, and approval-gated **MCP Agent** + S3/Label Studio/MLflow/SQL integrations. |
| **Production CV Blueprint Lab (12 SOTA Engines)** | **Smart Splitting v2** (`673k samples/s`, fixed `98/1/1`, entity/geo-fence/template grouping, iterative multi-label, `0%` leakage), **Long-Tail Sampling Weights**, **Named Golden Slices CI Gate**, **Temperature Scaling (ECE)**, **Exact Multi-Label SLA Thresholds**, **Per-Class Detection NMS Tuner**, **SAHI + WBF**, **Box/OBB Augmentations**, **Seamless Feather Tile Stitcher**, **Morphological Mask Cleanup**, **Panoptic PQ**, **Static INT8 Mixed-Precision ONNX PTQ**, **OCR Deskew + VIN/IBAN/Luhn/CER/WER**, **VLM JSON-Schema/Count Auditor + 64–128 PTQ Pack**, **3D Calibration Gate + 6-DOF Kalman/Hungarian Tracker**, and **Shadow Mode → Maker-Checker Review Queue**. See [docs/production-blueprint.md](docs/production-blueprint.md) & [notebooks/](notebooks/). |

---

## Verified Real-Hardware Benchmarks (Apple M5 Pro · `2026-12-28`)

Measured directly on **Apple M5 Pro** (`Darwin 25.5.0 arm64` · 15 CPU cores · Python `3.12.13`) via `ocucycle benchmark --profile standard` and `scripts/soak_1m_benchmark.py`:

| Suite | Workload | Scale | Measured Result | Gate |
| :--- | :--- | :--- | :--- | :--- |
| **1M Soak** | Catalog Bulk Ingest (`SQLite WAL`, 25k chunks) | 1,000,000 rows | **77,641.1 rows/s** (`12.88 s`) | PASS |
| **1M Soak** | O(1) Keyset Cursor Pagination @ 1M Rows | 25 deep pages | **p50 `0.449 ms`** · **p95 `0.833 ms`** | PASS |
| **1M Soak** | Concurrent Multi-Thread Writers & `SIGKILL` Recovery | 4 threads / child kill | `0.023 s` (`0` lock errs) · reclaimed & completed (`1.441 s`) | PASS |
| **1M Soak** | Peak Process Memory (RSS) @ 1M Rows | Full 1M-row soak | **`187.3 MB`** (`< 1,024 MB`) | PASS |
| **Standard** | Crash-Resumable WebDataset `.tar` Stream (`F051`) | 250 samples / 28 shards | **`1,658.67 MB/s`** (`15,545.7 samples/s`) | PASS |
| **Standard** | CAS Blob Ingestion (`sha256` / `blake2b`) | 250 imgs (`26.67 MB`) | **`415.48 MB/s`** / **`352.37 MB/s`** | PASS |
| **Standard** | Git VisionVCS Atomic Commit & Semantic IoU Diff | 250 samples | Commit **`3.62 ms`** · Diff **`0.94 ms`** | PASS |
| **Standard** | Polars Metadata Pre-Filter (`F010`) | 100,000 rows (`71,083` kept) | **`28,047.3 rows/s`** (`35.7 MB` py peak) | PASS |
| **Standard** | ANN Cosine Deduplication (`numpy_chunked_blas`) | 2,000 × 128-d vectors | **`204,081.6 vecs/s`** (`9.8 ms`, 200 clusters) | PASS |
| **Standard** | Peak Process Memory (Full 8-Engine Standard Suite) | All stages (`8.375 s`) | **`393.45 MB`** (`< 1,024 MB`) | PASS |
| **Blueprint** | Smart Split v2 (Iterative Multi-Label, 5k Groups, 0% Leakage) | 100,000 samples | **`673,854 samples/s`** (`148.4 ms`, TVD `0.00525`) | PASS |
| **Blueprint** | Temperature Scaling + 15-Bin ECE / Exact SLA Thresholds | 100k×10 logits / 50k×20 | **`220.6 ms`** (ECE `-96.6%`) · **`133.3 ms`** | PASS |
| **Blueprint** | 1080p Mask Cleanup / 3D Calib Gate / 3D Kalman+Hungarian | 1080p / 50k pts / 100×15 | **`5.37 ms`** · **`1.69 ms`** · **`50.0 ms`** (`-68.9%` jitter) | PASS |
| **Blueprint** | Shadow Mode Disagreement & PSI Drift Collector | 1,000 live frames | **`6.96 ms`** (`~143k frames/s`, `PSI=0.037`) | PASS |

---

## End-to-End Jupyter Cookbooks (`notebooks/`)

Unsure *where* each tool fits in a real CV workflow? Run any of our **6 self-contained Jupyter cookbooks** ([notebooks/README.md](notebooks/README.md)) covering the full **Studio Data Prep → External Training → OcuCycle Post-Training Calibration/PTQ → Shadow Rollout** cycle:

| Cookbook | Modality & Closed-Loop Workflow |
| :--- | :--- |
| **[01_classification_long_tail_calibration_sla.ipynb](notebooks/01_classification_long_tail_calibration_sla.ipynb)** | Smart Split v2 (`camera_id`) → Long-Tail Effective-Number Weights → External Training → Temperature Scaling (ECE) → Exact Multi-Label SLA Thresholds → Shadow Mode |
| **[02_object_detection_sahi_obb_static_ptq.ipynb](notebooks/02_object_detection_sahi_obb_static_ptq.ipynb)** | Mosaic-4 / MixUp / Copy-Paste / Angle-Safe OBB Rotate → SAHI + WBF → Per-Class NMS Tuner → Static INT8 Mixed-Precision ONNX PTQ → Golden Slice CI Gate |
| **[03_segmentation_feather_stitch_morphology_panoptic.ipynb](notebooks/03_segmentation_feather_stitch_morphology_panoptic.ipynb)** | Seamless Raised-Cosine Feather Tile Stitching vs. Hard Paste → Morphological Mask Cleanup + Polygons → Kirillov Panoptic Quality (`PQ = SQ × RQ`) |
| **[04_ocr_detect_deskew_validate_cer_wer.ipynb](notebooks/04_ocr_detect_deskew_validate_cer_wer.ipynb)** | Synthetic OCR Crops → `vendor_template` Split → Auto-Deskew + CLAHE → ISO 3779 VIN / IBAN / Luhn / Regex / Lexicon Auto-Repair → CER/WER |
| **[05_vlm_sft_schema_audit_ptq_calibration.ipynb](notebooks/05_vlm_sft_schema_audit_ptq_calibration.ipynb)** | Strict JSON-Schema & Deterministic GT-Box Count-Offload Hallucination Audit → Farthest-Point 64-Sample PTQ Calibration Pack (`AWQ`/`AutoRound`/`imatrix`) |
| **[06_3d_lidar_calibration_kalman_shadow_rollout.ipynb](notebooks/06_3d_lidar_calibration_kalman_shadow_rollout.ipynb)** | Geo-Fence Split (`2 km` grid) → Camera-to-LiDAR Calibration Gate (`det(R)=+1`) → 6-DOF Kalman + Hungarian Tracker (`-68%` jitter) → Shadow Mode Canary Gate |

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
from ocucycle import OcuCycle

# Works locally or against a Team Server using a Personal API Key (ocu_live_...)
with OcuCycle("http://127.0.0.1:8080", api_key="ocu_live_...") as client:
    videos = client.video.list_sources()
    job = client.video.extract_frames([videos[0]["relative_path"]], "frames_01", mode="fps", target_fps=2.0)
    print(job.wait())
```

---

## Configuration (`.env`)

Copy `.env.example` to `.env` to configure storage, database, or Team mode:

| Variable | Default | Description |
|---|---|---|
| `OCUCYCLE_HOST` / `OCUCYCLE_PORT` | `127.0.0.1` / `8080` | Server bind interface and port (`0.0.0.0` inside Docker) |
| `OCUCYCLE_SERVER_MODE` | `local` | `local`, `docker`, or `team` (auto-switches Browse to Docker-safe in-browser picker) |
| `OCUCYCLE_AUTH_MODE` | `off` | `off` (single-user), `local` (built-in accounts + JWT + API keys + RBAC), or `proxy` (SSO headers) |
| `OCUCYCLE_JWT_SECRET` | *(auto-generated)* | Secret for HS256 session tokens (set explicitly in production Team Docker deployments) |
| `OCUCYCLE_DATABASE_URL` | *(SQLite WAL)* | Optional PostgreSQL URL (`postgresql+psycopg://...`) — enabled automatically in `team-*` Docker profiles |
| `OCUCYCLE_INPUT_ROOT` / `OUTPUT_ROOT` | `./data/input` / `./data/output` | Approved media storage roots (or mounted NAS/NFS host volumes) |
| `OCUCYCLE_MODELS_DIR` | `./models` | Directory for downloaded foundation weights and uploaded checkpoints |
| `HF_TOKEN` | *(unset)* | Optional Hugging Face token for gated models (`SAM 3`, `DINOv3`) |

---

## Verify Container Signatures, Provenance & Checksums

Published OcuCycle container images on **GHCR** (`ghcr.io/nikhilgiji/ocucycle`) and **Docker Hub** (`docker.io/<user>/ocucycle`) are built once as 3-stage isolated-venv images on digest-pinned **Chainguard Wolfi** (`0` HIGH/CRITICAL OS & Python CVEs verified with Trivy `--ignore-unfixed=false`), attach CycloneDX/SPDX SBOM + SLSA build provenance attestations, and are signed keyless via **Sigstore Cosign (OIDC)**:

```bash
# 1. Verify immutable Cosign OIDC signature (GHCR)
cosign verify ghcr.io/nikhilgiji/ocucycle:v4.1.0-cpu \
  --certificate-identity-regexp="^https://github.com/nikhilgiji/OcuCycle/.github/workflows/docker-release.yml@" \
  --certificate-oidc-issuer="https://token.actions.githubusercontent.com"

# 2. Verify SLSA provenance / SBOM attestations via Docker Buildx
docker buildx imagetools inspect ghcr.io/nikhilgiji/ocucycle:v4.1.0-cpu --format "{{json .Provenance}}"

# 3. Verify downloaded foundation model SHA-256 checksums & tamper-evident security audit log
ocucycle-download-models --models-dir ./models --checksums ./SHA256SUMS
ocucycle security verify-audit
```

---

## Two Complementary Documentation Portals

OcuCycle ships **two purpose-built documentation portals** so both hands-on visual learners and API/SDK integrators get exactly what they need:

1. **Interactive Product, Architecture & Examples Guide ([Live Product Docs Portal](https://nikhilgiji.github.io/OcuCycle/docs.html) · `/docs-portal/docs.html`) & Engineering Resources ([Live Resources & Workflow Selector](https://nikhilgiji.github.io/OcuCycle/resources.html)):**
   - **34 deeply explained guides** with `⌘K` instant search + interactive modality workflow selector, 16 speed-engineering deep-dives, **10 runnable Python examples** ([`examples/`](examples/README.md)), **6 runnable Jupyter Cookbooks** ([`notebooks/`](notebooks/)), and verified Apple M5 Pro benchmarks.
2. **Technical Developer Reference ([Live MkDocs Reference](https://nikhilgiji.github.io/OcuCycle/reference/) · `docs/`):**
   - Rigorous developer specifications for the **Python SDK** ([`docs/sdk.md`](docs/sdk.md): `OcuCycle`, `AsyncOcuCycle`, `OcuCycleDataset`, `OcuCycleView`, `@ocucycle_operator`), all **271 REST API operations & 45+ CLI commands** ([`docs/api-and-cli.md`](docs/api-and-cli.md)), the **12 Production CV Blueprint Engines** ([`docs/production-blueprint.md`](docs/production-blueprint.md)), **Security, RBAC & Operations** ([`docs/security-and-ops.md`](docs/security-and-ops.md)), and live **OpenAPI / Swagger** at `/docs`.

- **Medium Architecture Deep Dive:** [Inside OcuCycle: Building a Self-Hosted, MCP-Native Computer Vision Workspace with Safe Recursive Self-Improvement](https://medium.com/@nikhilfrancisgiji/inside-ocucycle-building-a-self-hosted-mcp-native-computer-vision-workspace-with-safe-c1abae9925bb)
- **Governance & Specs:** [SECURITY.md](SECURITY.md) · [THREAT_MODEL.md](THREAT_MODEL.md) · [CONTRIBUTING.md](CONTRIBUTING.md) · [CHANGELOG.md](CHANGELOG.md) · [NOTICE](NOTICE)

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
| **Zero-Shot Catalog Search** | **OpenCLIP / SigLIP** | [`open-clip-torch`](https://github.com/mlfoundations/open_clip) | Radford et al., ICML 2021; Zhai et al., *"Sigmoid Loss for Language Image Pre-Training"*, ICCV 2023 | MIT / Apache-2.0 |
| **Blueprint Calibration & Splitting** | **Temperature Scaling, Iterative Stratification & Class-Balanced Sampling** | Implemented natively in OcuCycle (pure NumPy/Python) | Guo et al., ICML 2017; Sechidis et al., ECML-PKDD 2011; Cui et al., CVPR 2019 | Apache-2.0 |
| **Blueprint Detection & Segmentation** | **SAHI, Weighted Boxes Fusion (WBF) & Panoptic Quality (PQ)** | Implemented natively in OcuCycle (pure NumPy/OpenCV) | Akyon et al., ICIP 2022; Solovyev et al., IVC 2021; Kirillov et al., CVPR 2019 | Apache-2.0 |
| **Linear-Time OCR Validation** | **Thompson Lockstep NFA** | Implemented natively in `core/ocr/safe_regex.py` | Thompson, *"Programming Techniques: Regular Expression Search Algorithm"*, CACM 1968 | Apache-2.0 |

## Citing OcuCycle

If you use OcuCycle in research, benchmarks, or production vision pipelines, please cite it using [`CITATION.cff`](CITATION.cff) or the BibTeX entry below:

```bibtex
@software{giji2026ocucycle,
  author       = {Nikhil Giji},
  title        = {{OcuCycle}: Pure Apache-2.0 End-to-End Computer Vision Data, Post-Training \& Spatial Studio},
  version      = {4.1.0},
  year         = {2026},
  license      = {Apache-2.0},
  url          = {https://github.com/nikhilgiji/OcuCycle}
}
```

## License

Licensed under the [Apache License 2.0](LICENSE). See [NOTICE](NOTICE) for third-party permissive runtime attributions, academic references, and upstream optional model weight licenses.
