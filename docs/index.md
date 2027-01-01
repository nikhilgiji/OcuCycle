# OcuCycle — Technical Reference (`v4.1.0`)

**OcuCycle** is a pure **Apache-2.0**, self-hosted, inference-only computer vision data engineering, dataset versioning, post-training, and spatial studio built on FastAPI, SQLite WAL / PostgreSQL 16, embedded DuckDB, PyArrow, and React/TypeScript.

!!! info "Two Complementary Documentation Portals + Examples Hub"
    - **This Portal (Technical Developer Reference — MkDocs):** Authoritative specification for the **Python SDK** (`OcuCycle`, `AsyncOcuCycle`, `OcuCycleDataset`, `OcuCycleView`, `@ocucycle_operator`), **271 REST API operations**, **45+ `ocucycle` / `vision` CLI commands**, the **12 Production CV Blueprint Inference-Only Engines**, **GPU & Drive Mounting**, **Security & RBAC architecture**, **Alembic migrations**, and **verified hardware benchmarks**.
    - **Interactive Product & Architecture Guide ([Product Docs Portal](https://nikhilgiji.github.io/OcuCycle/docs.html) · `/docs-portal/docs.html`):** Deep visual walkthroughs of every Studio feature explaining *what it is*, *how the backend works under the hood*, *step-by-step UI/CLI instructions*, and *complete worked real-world examples* across 34 interactive guides with `⌘K` search.
    - **Examples, Studio UI Walkthroughs & Workflow Selector ([Resources Hub](https://nikhilgiji.github.io/OcuCycle/resources.html)):** **7 click-by-click Studio UI walkthroughs** ([`examples/gui_walkthroughs/`](https://github.com/nikhilgiji/OcuCycle/tree/main/examples/gui_walkthroughs)), interactive *"Which OcuCycle tool should I use?"* modality picker, 16 engineering deep-dives, **10 runnable Python examples (`examples/01..10`)**, and **6 verified Jupyter Cookbooks (`notebooks/01..06`)**.

---

## Quick Install (`v4.1.0`)

### 1. Zero-Setup Docker & Docker Compose (Hardened Multi-Arch CPU, NVIDIA CUDA 12.4 GPU, or Team Server)
```bash
# Zero-config Solo Workstation (auto-mounts Downloads/Documents/Desktop across macOS, Windows & Linux)
git clone https://github.com/nikhilgiji/OcuCycle.git && cd OcuCycle
docker compose -f docker/compose.solo.yml up --build

# Or pull signed multi-arch CPU image from GHCR (once v4.1.0 release is published)
docker pull ghcr.io/nikhilgiji/ocucycle:v4.1.0-cpu

# Or Multi-Engineer Team Server (PostgreSQL 16 + Built-In Accounts + Project RBAC)
docker compose -f docker/docker-compose.yml --profile team-gpu up --build
```

### 2. Build & Run from Source + 60-Second Instant Demo (macOS Apple Silicon MPS, Linux, WSL2)
```bash
git clone https://github.com/nikhilgiji/OcuCycle.git && cd OcuCycle
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[ai,scale]"             # Or `pip install -e .` for core; `.[gpu,scale]` for Linux CUDA
npm --prefix frontend ci && npm --prefix frontend run build

# Generate a self-contained 60-second sandbox (Catalog, 2 VisionVCS branches, Model A vs. B evals)
ocucycle demo

# Verify GPU acceleration & launch OcuCycle Studio UI + Built-In Docs Portal on http://127.0.0.1:8080
ocucycle doctor --verify-gpu
OCUCYCLE_OPEN_IN_BROWSER=1 python -m ocucycle.desktop
```

Open **http://127.0.0.1:8080** for the Studio UI, **http://127.0.0.1:8080/docs-portal/docs.html** for the Interactive Product & Architecture Guide, or **http://127.0.0.1:8080/docs** for live OpenAPI / Swagger schemas.

---

## Verified Real-Hardware Benchmarks (Apple M5 Pro)

Measured directly on **Apple M5 Pro** (`Darwin 25.5.0 arm64` · 15 CPU cores · Python `3.12.13` · `2026-12-28 UTC`) using `ocucycle benchmark --profile standard` and `scripts/soak_1m_benchmark.py`.

### A. 1,000,000-Row Production Soak & Crash-Recovery Gate (`SQLite WAL`)

| Workload | Scale | Measured Result | Gate |
| :--- | :--- | :--- | :--- |
| **Catalog Bulk Ingest** (25k-row chunks) | 1,000,000 rows | **77,641.1 rows/s** (`12.88 s`) | PASS |
| **O(1) Keyset Cursor Pagination** | 25 deep pages @ 1M rows | **p50 `0.449 ms`** · **p95 `0.833 ms`** | PASS |
| **Concurrent Multi-Thread Job Writers** | 4 threads · 60 jobs | **`0.023 s`** (`0` SQLite lock errors) | PASS |
| **Mid-Job `SIGKILL` Lease Reclamation** | Orphaned child worker | Reclaimed → `interrupted` → retried & completed (`1.441 s`) | PASS |
| **Peak Process Memory (RSS) @ 1M Rows** | Full 1M-row soak run | **`187.3 MB`** (gate `< 1,024 MB`) | PASS |

### B. Standard Engine Throughput Suite (`ocucycle benchmark --profile standard`)

| Engine / Operation | Scale | Measured Throughput | Latency |
| :--- | :--- | :--- | :--- |
| **CAS Blob Ingestion (`sha256`)** | 250 imgs (`26.674 MB`) | **415.48 MB/s** (`3,894.1 img/s`) | `64.2 ms` |
| **CAS Blob Ingestion (`blake2b`)** | 250 imgs (`26.674 MB`) | **352.37 MB/s** (`3,302.5 img/s`) | `75.7 ms` |
| **Polars Metadata-First Pre-Filter (`F010`)** | 100,000 rows (`71,083` kept · `28.92%` saved) | **28,047.3 rows/s** (`35.7 MB` Python peak) | `3,565.4 ms` |
| **ANN Cosine Deduplication (`numpy_chunked_blas`)** | 2,000 × 128-d vectors (`200` clusters) | **204,081.6 vecs/s** | `9.8 ms` |
| **WebDataset `.tar` Sharding (`F050`)** | 250 imgs → 28 shards | **4,273.5 samples/s** | `58.5 ms` |
| **Crash-Resumable Shard Streamer (`F051`)** | 250 samples | **1,658.67 MB/s** (`15,545.7 samples/s`) | `16.08 ms` |
| **Git VisionVCS Commit + Semantic IoU Diff** | 250 samples | Commit **`3.62 ms`** · Diff **`0.94 ms`** | `0.94 ms` |
| **Post-Training Regression + Quantization Parity** | 1,000 boxes | Regression `3,035.3 ms` (`PASS`) · Parity `1,120.8 ms` (`WARN`) | `1,120.8 ms` |
| **Peak RSS (Full Standard Suite)** | All 8 engines sequential | **`393.45 MB`** (`total 8.375 s`) | PASS `< 1 GB` |

---

## Reference Navigation

| Section | What You Will Find |
| :--- | :--- |
| **[Studio UI Walkthroughs (7 Guides)](https://github.com/nikhilgiji/OcuCycle/blob/main/examples/README.md#part-1--step-by-step-studio-ui-walkthroughs-start-here)** | Click-by-click GUI tutorials for every Studio sidebar section, starting with **End-to-End Object Detection** (`01..07`) |
| **[Getting Started & Config](getting-started.md)** | Docker Compose profiles, Source builds, `ocucycle demo`, `ocucycle import-from`, `.env` variables, foundation model downloads & Cosign verification |
| **[GPU & Drive Mounting](gpu-and-storage.md)** | NVIDIA CUDA & Apple Silicon MPS configuration across all 4 modes, `ocucycle doctor --verify-gpu`, and mounting local SSDs & unlimited NFS / SMB / NAS drives without weakening container isolation |
| **[Integrations & Examples](integrations.md)** | Complete copy-paste guides for S3/MinIO, Label Studio, MLflow, Hugging Face Hub, SQL, DuckDB `httpfs`, external trainers, MCP/BYOM Agents & all **10 runnable `examples/`** |
| **[Python SDK Reference](sdk.md)** | `OcuCycle`, `AsyncOcuCycle`, `OcuCycleDataset` (PyTorch / HF / WebDataset / Jupyter), `OcuCycleView` (DuckDB/Arrow lazy views), `@ocucycle_operator` plugin SDK |
| **[REST API & CLI Reference](api-and-cli.md)** | Complete specification of all **271 REST operations**, auth headers, pagination cursors, **45+ `ocucycle` / `vision` CLI commands**, and CI exit codes |
| **[Production CV Blueprint (12 Engines)](production-blueprint.md)** | End-to-end lifecycle map, modality decision table, math specs, `/api/v1/v3/blueprint/*` API, M5 Pro benchmarks & **6 runnable Jupyter Cookbooks** (`notebooks/`) |
| **[Security, RBAC & Operations](security-and-ops.md)** | RBAC & Proxy SSO, SHA-256 hash-chained `SecurityAuditLog`, runtime guards (Pickle/SSRF/Zip-Slip/SQL AST), Alembic migrations, cache LRU eviction & container hardening |
| **[Architecture & Deep Dive](ARCHITECTURE_AND_DEEP_DIVE.md)** | Control-plane / data-plane separation, SQLite WAL vs. PostgreSQL, VisionVCS CAS internals, TIDE safe optimization loop & MCP bridge |
