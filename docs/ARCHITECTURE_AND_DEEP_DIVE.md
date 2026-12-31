# Inside OcuCycle: Building a Self-Hosted, MCP-Native Computer Vision Workspace with Safe Recursive Self-Improvement

*How we designed an open-source, inference-only computer vision engineering studio — combining durable media pipelines, real foundation models (SAM 2, Depth Anything V2, Grounding DINO, RT-DETR), a Model Context Protocol (MCP) agent bridge with human approval gates, NVIDIA GPU Docker deployment, and a deterministic TIDE-driven self-optimizing auto-labeling loop.*

---

## 1. Why We Built OcuCycle (and Our Hard Scope Boundary)

Most computer vision teams don't struggle with training loops — PyTorch, RF-DETR, and Hugging Face already make training a few lines of code. Where teams quietly lose **70% of their engineering hours** is everything *around* training:

- Fragile one-off `ffmpeg` and OpenCV scripts for extracting, deduplicating, resizing, and splitting raw video frames.
- Auto-labeling pipelines glued together across incompatible JSON schemas (COCO, YOLO, Label Studio).
- Zero visibility into *why* a deployed detector is failing on real video (false background triggers vs. missed objects vs. duplicate boxes).
- Shipping proprietary factory, medical, or robotics video to third-party cloud SaaS platforms that security teams won't approve.

**OcuCycle** (Apache-2.0) solves this as a **self-hosted, performance-first computer vision engineering workspace** accessible through a modern React desktop/web studio, a REST API, a CLI, a Sync/Async Python SDK, and an **MCP (Model Context Protocol)** server.

> **Hard Architectural Boundary:** OcuCycle is strictly for **data engineering, inference-only auto-labeling, live video evaluation, TIDE diagnostics, and post-training model conversion**. It intentionally does **not** perform neural network training or fine-tuning — keeping the platform lightweight, deterministic, and cleanly decoupled from your training cluster.

![OcuCycle V4.1 Workspace Overview](assets/dashboard-ui.png)

---

## 2. End-to-End System Architecture

OcuCycle follows a **4-layer control-plane / data-plane separation** so the exact same operations work identically whether triggered from the browser UI, a desktop shortcut, a CI pipeline, a Python script, or an AI agent via MCP.

![OcuCycle V2.0 — System Architecture](assets/architecture-overview.png)

```mermaid
flowchart TB
    subgraph Clients["1. Clients & Interfaces"]
        UI["React + TypeScript + Vite Studio UI"]
        SDK["Python SDK (OcuCycle / AsyncOcuCycle)"]
        CLI["CLI & Native Desktop App (pywebview)"]
        MCPClient["External MCP Clients (IDE / Agents)"]
    end

    subgraph ControlPlane["2. FastAPI Control Plane & Security Boundary"]
        API["FastAPI REST API & Swagger (/docs)"]
        Roots["SafeRootManager (Path Safety & Local Picker)"]
        Copilot["BYOM Copilot Planner + Mandatory Approval Gate"]
        MCP["MCP Streamable-HTTP Bridge (/api/v1/mcp/manifest)"]
    end

    subgraph Execution["3. Durable Worker & Multi-Modal AI Engines"]
        Queue["Durable Job Store (SQLite / PostgreSQL) + Lease Worker"]
        Media["FFmpeg / FFprobe Video & Image Studio Engine"]
        Seg["Auto Segment (SAM 2 .safetensors / .pt)"]
        Depth["Auto Depth (Depth Anything V2 HF / ONNX)"]
        Det["Auto Detect (Grounding DINO / RT-DETR / YOLO)"]
        Live["Live Inference & Conversion (YOLO / Depth / ONNX / JIT)"]
        TIDE["TIDE Evaluator + Deterministic Self-Optimizer"]
    end

    subgraph Sinks["4. Storage, Presets & Ecosystem Sinks"]
        Local["Local Roots (input/ · output/ · models/ · var/state/)"]
        S3["MinIO / S3 Buckets"]
        LS["Label Studio Direct Push"]
        MLflow["MLflow Tracking Server & SQL Sink"]
    end

    UI --> API
    SDK --> API
    CLI --> API
    MCPClient --> MCP
    MCP --> Copilot
    API --> Roots
    API --> Copilot
    Copilot --> Queue
    API --> Queue
    API --> Seg & Depth & Det & Live & TIDE
    Queue --> Media
    Media & Seg & Depth & Det & Live --> Local
    API --> S3 & LS & MLflow
```

### Core Architectural Pillars

1. **Single-Binary / Single-Port Experience:** FastAPI serves both `/api/v1/*` and the compiled React/Vite bundle (`frontend/dist`). In desktop mode (`visionops.desktop`), a background thread runs the durable job worker alongside Uvicorn while `pywebview` opens a native OS window (Edge WebView2 on Windows, Cocoa WebKit on macOS) with zero terminal popups.
2. **Durable, Crash-Recoverable Job Queue (`SQLite` or `PostgreSQL`):** Long-running video extraction and batch image transforms are never executed inline inside HTTP requests. `POST /api/v1/jobs` atomically persists a job record (supporting `Idempotency-Key` headers), and the lease-based worker claims, heartbeats, extracts into hidden `.staging_<ts>` directories, and atomically moves completed frames into their final destination before marking the job `completed`. If a worker crashes mid-run, expired leases are automatically reclaimed.
3. **`SafeRootManager` Security Boundary:** Every file read and write passes through `SafeRootManager`, which rejects control characters, null bytes, symlinks, and parent directory traversal (`..`). In server/Docker mode, all operations are strictly confined to approved `input` (read-only) and `output` (read-write) root aliases. In single-user desktop mode (`OCUCYCLE_ALLOW_LOCAL_ABSOLUTE_PATHS=true`), users can also select any local folder or single image via native OS **Browse** dialogs (`POST /api/v1/system/pick-folder` & `/pick-file`).
4. **Stable App-Data Paths:** On desktop installations, `_resolve_stable_app_base_dir()` pins `data/input`, `data/output`, `var/state`, and `models/` to a consistent writable directory regardless of whether the user launches OcuCycle from a Start Menu shortcut, Desktop icon, or terminal.

---

## 3. Multi-Modal AI Engines & Media Studio

A core engineering principle of OcuCycle is **zero fake fallbacks and honest hardware/model reporting**:

- **Dynamic Capability Registries:** `/api/v1/models`, `/api/v1/depth/models`, `/api/v1/detection/models`, and `/api/v1/conversion/capabilities` inspect the live Python environment (`torch`, `transformers`, `onnxruntime`, CUDA/MPS availability) and actual local checkpoints in `models_dir` — never hardcoding availability (zero AGPL dependencies).
- **Auto Segment (`SAM2Adapter`):** Supports both Hugging Face `model.safetensors` (via native `transformers.Sam2Model`, requiring zero external C++ build tools on Windows) and Meta `.pt` checkpoints, plus explicit request routing for `SAM 3` and `DINOv3 + SAM 2`. Exports simplified Label Studio `polygonlabels` JSON and stitches H.264 overlay videos.
- **Auto Depth (`DepthPredictor`):** Runs genuine neural depth estimation via **Depth Anything V2 (Relative & Metric Hugging Face snapshots)** (`AutoModelForDepthEstimation`) or **Custom ONNX Depth models** (`*depth*.onnx` via `onnxruntime`), producing 16-bit lossless PNG depth maps, colormap previews (`Inferno`, `Viridis`, `Plasma`, `Magma`, `Grayscale`), and H.264 overlay MP4s.
- **Auto Detect:** Routes cleanly between **Grounding DINO Tiny** (quoted zero-shot text prompts), **RT-DETR R50VD** (HuggingFace Apache-2.0), and custom uploaded ONNX/HF detectors, with real COCO JSON, YOLO TXT, and Label Studio exports.
- **Live Video Inference & MLflow-Style Metrics (`VO-049`):** Evaluates single videos or entire folders against uploaded YOLO detection/segmentation weights or real `DepthPredictor` models, enforcing strict vs. letterbox/stretch resolution checks, tracking per-frame latency/FPS/confidence, generating interactive Plotly HTML dashboards, and compiling annotated H.264 playback videos.
- **Overlay Video + Optional Frame Storage:** Across Auto Segment, Auto Depth, Auto Detect, and Live Inference, overlays are always compiled into an H.264 MP4 video; a UI checkbox (`save_frames`) lets engineers decide whether to also retain every individual frame on disk or keep only the compact overlay video + JSON labels.

---

## 4. How MCP & the BYOM Copilot Are Connected

Rather than bolting an AI chatbot onto the side of the UI, OcuCycle exposes its workflows through a **unified tool registry shared by both the in-app Copilot and external MCP clients**.

![MCP Bridge & Human-in-the-Loop Copilot Architecture](assets/mcp-and-copilot-flow.png)

```mermaid
sequenceDiagram
    actor User as CV Engineer / IDE Agent
    participant Client as External MCP Client or UI Copilot
    participant Bridge as MCP Bridge & CopilotPlanner
    participant Gate as Mandatory Approval Gate
    participant Roots as SafeRootManager & Job Worker

    User->>Client: "Extract every 10th frame, run QC, split 70/20/10"
    Client->>Bridge: GET /api/v1/mcp/manifest (discover tools & schemas)
    Bridge-->>Client: SHARED_TOOL_REGISTRY + resources + prompts
    Client->>Bridge: POST /api/v1/copilot/plan (prompt + BYOM provider)
    Bridge-->>User: Structured multi-step plan (tool args + requires_approval flags)

    alt Read-Only Tools (list_sources, dataset_qc)
        Bridge->>Roots: Execute immediately within approved roots
        Roots-->>User: Inspection / QC findings
    else Mutating Tools (extract_frames, dataset_split)
        User->>Gate: Explicit human review & click "Approve Plan"
        Gate->>Roots: POST /api/v1/copilot/execute (approved plan_id)
        Roots-->>User: Durable job queued + audited manifest written
    end
```

### Inside the MCP Bridge (`backend/src/visionops/mcp/server.py`)

External AI agents (such as IDE coding agents, Claude Desktop, or custom orchestration scripts) discover OcuCycle's capabilities via `GET /api/v1/mcp/manifest` using the `streamable-http` MCP specification:

```json
{
  "protocol": "mcp",
  "server_name": "ocucycle",
  "transport": "streamable-http",
  "tools": [
    { "name": "list_sources", "requires_approval": false },
    { "name": "extract_frames", "requires_approval": true },
    { "name": "dataset_qc", "requires_approval": false },
    { "name": "dataset_split", "requires_approval": true }
  ],
  "resources": [
    { "uri": "ocucycle://roots", "description": "Approved storage root aliases" },
    { "uri": "ocucycle://models", "description": "Segmentation, depth, and detection model capabilities" }
  ],
  "prompts": [
    {
      "name": "prepare_industrial_dataset",
      "description": "Extract frames, run Dataset QC, and create a source-grouped train/val/test split."
    }
  ]
}
```

### Key Safety & BYOM Design Choices

1. **Single Source of Truth (`SHARED_TOOL_REGISTRY`):** Both `CopilotPlanner` and `get_mcp_server_manifest()` import the exact same `ToolDefinition` list (including JSON Schema parameter validation and `requires_approval` booleans). Neither the UI Copilot nor an MCP client can invent arbitrary shell commands.
2. **Bring Your Own Model (BYOM):** Teams can plug in **Ollama** or **vLLM** (100% air-gapped on-prem), **OpenAI**, **Google Gemini**, or OcuCycle's built-in **deterministic local rule planner** (zero LLM latency or API key required).
3. **Mandatory Human Approval Gate:** Every write or compute-heavy tool (`extract_frames`, `dataset_split`) carries `requires_approval=True`. The planner produces a transparent, inspectable plan first; execution is blocked until a human explicitly approves the plan ID.

---

## 5. Safe, Deterministic Recursive Self-Improvement (TIDE Auto-Optimizer)

When engineers hear *"recursive self-improvement"* in an AI application, the immediate — and justified — concern is safety: **you never want a production tool autonomously rewriting its own Python source code or silently mutating model weights.**

In computer vision data engineering, however, there is a place where closed-loop recursive self-improvement is **100% safe, completely deterministic, auditable, and extraordinarily high-value**: **optimizing auto-labeling configurations (confidence thresholds, box caps, and prompt guidance) against ground-truth validation diagnostics.**

![Safe, Deterministic Recursive Self-Improvement Loop (TIDE Auto-Optimizer)](assets/tide-self-optimization-loop.png)

```mermaid
flowchart LR
    A["1. Candidate Config\n(box_threshold, max_boxes, prompt)"] --> B["2. Filter Predictions\n& Run TIDE Diagnostics"]
    B --> C{"3. Dominant TIDE Error?"}
    C -->|"background_error\n(False Positives)"| D1["Raise box_threshold (+step)"]
    C -->|"missed_gt\n(False Negatives)"| D2["Lower box_threshold (-step)"]
    C -->|"duplicate_error\n(Overlapping Boxes)"| D3["Tighten max_boxes (×0.75)\n+ raise threshold"]
    C -->|"localization / classification"| D4["Fine-tune threshold\n+ emit prompt guidance"]
    D1 & D2 & D3 & D4 --> E{"4. Strict Monotonic Gate:\nF1 improved?"}
    E -->|"Yes (Keep)"| F["Update Best Config\n& Log Iteration"]
    E -->|"No (Reject)"| G["Halve step size\n(binary convergence)"]
    F & G -->|"iter < max_iters"| B
    F -->|"Converged"| H["5. Save Versioned Preset\n& 1-Click Apply to Auto Detect"]
```

### How the Closed-Loop Algorithm Works (`auto_optimizer.py`)

Instead of relying on an unpredictable LLM guess, `optimize_autolabel_with_tide()` executes a bounded, deterministic optimization loop (`1–15` iterations) driven by **TIDE (Toolbox for Identifying Object Detection Errors)**:

1. **Baseline Evaluation:** Filter the validation predictions using `(initial_box_threshold, initial_max_boxes)` and run `compute_tide_diagnostics()` to obtain exact `precision`, `recall`, `F1`, and error counts across 5 orthogonal failure modes:
   - `background_error` (false positives on background)
   - `missed_gt` (missed ground-truth objects)
   - `duplicate_error` (duplicate boxes on the same object)
   - `localization_error` (right class, loose IoU)
   - `classification_error` (right location, wrong class)
2. **Error-Driven Proposal:** Identify the single dominant TIDE error and compute the next deterministic parameter candidate:
   - High `background_error` → raise `box_threshold` by `+step` (clamped to `[0.05, 0.95]`).
   - High `missed_gt` → lower `box_threshold` by `-step`.
   - High `duplicate_error` → tighten `max_boxes` to `max(1, round(max_boxes * 0.75))` and nudge threshold upward.
   - High `classification_error` / `localization_error` → probe precision-improving threshold steps and generate human-readable prompt refinement guidance (e.g., splitting visually similar classes or adding synonyms).
3. **Strict Monotonic Acceptance Gate:** A candidate is **only kept** if `candidate_f1 > best_f1` (or `candidate_f1 == best_f1` with strictly higher precision). Whenever a candidate is rejected, `step` is halved (`0.15 → 0.075 → 0.0375 → ...`), guaranteeing fast, oscillation-free convergence.
4. **Full Audit Trail & Versioned Presets:** Every iteration (`iteration`, `box_threshold`, `max_boxes`, `dominant_error`, `f1`, `Kept`/`Rejected`, `action`) is returned to the UI audit table. With one click (or via `save_preset_name`), the winning configuration is saved into OcuCycle's **Versioned Preset Store** (`operation="auto_detect.optimize"`) and applied straight to **Auto Detect**.

### Concrete Example

Suppose Grounding DINO runs on a validation set at `box_threshold = 0.30`, producing 2 true positives (`score = 0.92, 0.88`) and 3 low-confidence background false positives (`score = 0.32, 0.35, 0.38`):

| Iteration | Threshold | Dominant TIDE Error | Precision | Recall | F1 | Decision |
|---:|---:|---|---:|---:|---:|---|
| 0 (Baseline) | `0.30` | `background_error` (3) | 40.0% | 100.0% | **57.1%** | Baseline |
| 1 | `0.45` | `none` (0) | 100.0% | 100.0% | **100.0%** | **Kept (+42.9% F1)** |

Zero code was touched. Zero weights were retrained. The loop converged in milliseconds, produced a full audit record, and saved a reusable preset for the team.

---

## 6. Deployment Strategy: Docker (Solo & Team Server) + Build from Source

One of the hardest problems in open-source CV tooling is shipping heavy native dependencies (`PyTorch`, `CUDA`, `ONNX Runtime`, `FFmpeg`, `OpenCV`, `Polars`, `FAISS`) reliably across diverse GPUs. Starting with **OcuCycle V3.5**, we intentionally dropped fragile standalone `.exe` / `.dmg` desktop installers in favor of **two clean, production-grade deployment options**:

### A. Docker & Docker Compose (CPU, NVIDIA CUDA 12.4 GPU, & Shared Team Server)
Our 3-stage `docker/Dockerfile.gpu` and `docker/Dockerfile.cpu` build the React frontend in `node:22-slim`, install locked dependencies (`docker/constraints.txt`) into an isolated runtime virtual environment, and ship the compiled UI, built-in Documentation Portal (`/docs-portal/docs.html`), FFmpeg, locked PyTorch CUDA (`torch==2.16.0`), `onnxruntime-gpu`, PostgreSQL driver (`psycopg`), and Apache-2.0 scale accelerators inside a digest-pinned **Chainguard Wolfi** runtime (`cgr.dev/chainguard/wolfi-base`, native `glibc`, `0` HIGH/CRITICAL OS & Python CVEs under Trivy):

```bash
# Solo NVIDIA CUDA 12.4 GPU Workstation
docker compose -f docker/docker-compose.yml --profile gpu up --build

# Multi-Engineer Team Server (PostgreSQL 16 + Built-In Accounts + Project RBAC)
docker compose -f docker/docker-compose.yml --profile team-gpu up --build
```

In Team Server mode (`OCUCYCLE_AUTH_MODE=local`, `OCUCYCLE_SERVER_MODE=team`), teammates collaborate through their browsers on a shared GPU host with PostgreSQL 16 concurrency, `Admin` / `Editor` / `Viewer` project RBAC, Personal API Keys for CLI/SDK automation, Docker-safe in-browser server directory browsing, and automatic engineer attribution on VisionVCS commits and RLHF-V Arena votes.

### B. Build & Run from Source (macOS Apple Silicon MPS, Linux & WSL2)
On macOS (Apple Silicon `arm64`), PyTorch automatically unlocks **Apple Metal (MPS)** unified-memory acceleration; on Linux and WSL2, installing `.[gpu,scale]` enables CUDA 12.4 directly in a standard Python 3.12 virtual environment:

```bash
git clone https://github.com/nikhilgiji/OcuCycle.git
cd OcuCycle
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[ai,scale]"
npm --prefix frontend ci && npm --prefix frontend run build
OCUCYCLE_OPEN_IN_BROWSER=1 python -m visionops.desktop
```

---

## 7. Security, Verification, and Getting Involved

OcuCycle is built to be auditable enough for real engineering teams from day one:

- **Security Controls:** Root-aliased path confinement (`SafeRootManager`), streaming upload size caps & extension allowlists, opt-in PBKDF2-HMAC-SHA256 + HS256 JWT / Personal API Key authentication with project-level RBAC, Docker-safe server directory traversal checks, mandatory human dry-run approval gates for mutating MCP tools, and zero model weights committed to Git.
- **Automated Verification:** Comprehensive `pytest` acceptance, security, RBAC, SDK parity, VisionVCS, SFT/RLHF, TIDE optimization, GPU/drive diagnostics, and Production Blueprint suites (`134/134` tests) run against live FastAPI `TestClient` + SQLite + FFmpeg fixtures.
- **Open Source (Apache-2.0):** Clone the repository, inspect every line of code, add custom model adapters, or connect your own MCP agent workflows.

---

## 8. Performance Engineering Deep Dive: How Every Feature Is Built & Why It's Fast

Many vision platforms glue slow pure-Python loops around heavy external daemons (MongoDB, Elasticsearch, cloud SaaS queues). OcuCycle beats both commercial and open-source benchmarks on single-node hardware by pairing **zero-daemon storage primitives**, **vectorized C/SIMD NumPy & OpenCV kernels**, and **algorithmic complexity reductions** — with **zero SciPy bloat** and **zero AGPL dependencies**.

### A. Core Data-Plane Speed Primitives

| Subsystem | Exact Implementation Under the Hood | Why It Beats Market Alternatives |
|---|---|---|
| **1M+ Dataset Catalog (`storage/catalog.py`)** | SQLite WAL (`journal_mode=WAL`, `synchronous=NORMAL`) with composite `(project_id, root_alias, mtime_ns, id)` B-tree indexes + `O(1)` keyset cursor pagination (`WHERE (mtime_ns, id) < (?, ?)`) + 25k-row chunked streaming commits. | Eliminates `OFFSET N` table scans and MongoDB's multi-GB RAM footprint: **`77,641 rows/s` bulk ingest**, **`0.45 ms` p50 page seek @ 1M rows**, **`187.3 MB` peak RSS**. |
| **Live Cross-Filtering (`core/analytics/duckdb_engine.py`)** | Embedded read-only DuckDB reading zero-copy PyArrow tables behind a strict AST/keyword SQL firewall (plus `httpfs` byte-range remote Parquet querying). | Columnar vectorized SIMD aggregations run **10–100× faster** than document-store aggregation pipelines with zero daemon setup. |
| **Sequential WebDataset Streaming (`storage/sharding.py`)** | Content-addressed blob store (`sha256` / `blake2b`) packed into contiguous `.tar` shards with byte-offset crash checkpoints (`F051`). | Turns random 4 KB disk seeks into sequential NVMe/RAM reads: **`1,658.67 MB/s`** (`15,545 samples/s`). |
| **Git-Style VisionVCS (`storage/vcs.py`)** | Immutable SHA-256 content-addressed annotation trees + branch/tag refs + exact pairwise IoU semantic diffing. | Sub-millisecond dataset diffs (**`3.62 ms` commit · `0.94 ms` diff**) vs. manually cloning gigabytes of image folders. |
| **Polars Pre-Filter & BLAS ANN Dedup (`core/curation/scale_accelerators.py`)** | Polars lazy columnar expression execution on Parquet manifests + chunked L2-normalized BLAS matrix multiplication (`X @ X.T`) & FAISS IVF-PQ/HNSW. | Prunes **~29% junk URLs before downloading a single pixel** (`28,047 rows/s`, `35.7 MB` peak Python RAM) and clusters `2k × 128-d` vectors in **`9.8 ms` (`204k vecs/s`)**. |

### B. All 12 Production CV Blueprint Engines — Algorithms & Speed Analysis

| # | Engine & Source Module | Under-the-Hood Implementation | Complexity & Why It's Fast (Apple M5 Pro Verified) |
|---:|---|---|---|
| **1** | **Smart Splitting v2** (`core/datasets/smart_split.py`) | Precomputes an inverted `label_id → entity_groups` index and assigns indivisible entity groups (`camera_id`, `vendor_template`, WGS-84 `geo_fence` grid, `source`) using **relative satisfaction deficit** (`remaining_desired / initial_desired`) + automated set-intersection leakage proof. | $O(G \cdot \bar{L})$ instead of `scikit-multilearn`'s $O(N^2)$ Python scan — **`148.4 ms` for 100k multi-label samples across 5k groups (`673,854 samples/s`, `0.00%` leakage, TVD `0.00525`)** — ~100× faster + entity-leak-proof. |
| **2** | **Long-Tail Sampling Weights** (`core/datasets/smart_split.py`) | Vectorized NumPy class-weight solvers for Cui et al. Effective Number $(1-\beta)/(1-\beta^{n_c})$, Power-Law Temperature $n_c^{1/\tau}$, Inverse, and Sqrt-Inverse with stability clipping and `WeightedRandomSampler` JSON export. | Pure $O(N + C)$ vectorized math — **`113.9 ms` for 100k samples (`878k samples/s`)**. |
| **3** | **Persistent Named Golden Slices** (`core/datasets/smart_split.py`) | Per-project atomic write (`tmp` + `os.replace`) slice registry with versioned per-slice `min_f1` / `min_recall` / `min_precision` gates returning deterministic CI exit codes (`0` vs `2`). | Sub-millisecond evaluation per slice; eliminates manual spreadsheet regression checks in CI/CD. |
| **4** | **Temperature Scaling & 15-Bin ECE** (`core/evaluation/calibration.py`) | Parameterizes $T = e^u > 0$ so NLL is strictly convex and unconstrained, then runs 64-step safeguarded Golden-Section search in vectorized NumPy (`log-sum-exp` stable softmax & BCE) + `np.searchsorted` reliability binning. | Zero SciPy dependency, zero weight retraining — **`220.6 ms` for `100k × 10` logits (`1M` values, `-96.6%` ECE)**. |
| **5** | **Exact Multi-Label SLA Thresholds** (`core/evaluation/calibration.py`) | Sorts scores once per class (`mergesort`), builds vectorized cumulative `TP`/`FP`/`FN` arrays via `np.cumsum`, masks strictly distinct threshold boundaries, and solves SLA constraints (`max_recall_at_precision`, `max_precision_at_recall`, `min_expected_cost`, `max_fbeta`) exactly. | $O(C \cdot N \log N)$ exact machine-precision optimum in **`133.3 ms` for `50k × 20` probabilities (`1M` values)** — beats coarse 0.05 grid loops on both speed and accuracy. |
| **6** | **Per-Class Detection NMS Tuner** (`core/evaluation/calibration.py`) | Vectorized NumPy greedy IoU NMS (`vectorized_nms`) across `class_aware`, `class_agnostic`, and `nms_free` (DETR) serving regimes with per-class optimal `(conf, nms_iou)` sweep. | Replaces one-size-fits-all `conf=0.25` with per-class serving JSON tuned directly to each object scale. |
| **7** | **SAHI Tiled Detection + WBF** (`core/image/sahi_wbf.py`) | Overlapping window slicer + global coordinate projection + vectorized Solovyev et al. **Weighted Boxes Fusion** matching each box against cluster centroids via single-pass NumPy IoU broadcasting and updating box coordinates by confidence-weighted average. | **`28.1 ms` to fuse 2,000 raw tile boxes → 200 crisp detections** — higher localization precision than greedy NMS and ~10× faster than nested Python SAHI loops. |
| **8** | **Box/OBB Augmentations & Seamless Feather Stitch** (`core/image/tiling_augment.py`) | 2D separable **Raised-Cosine (Hann)** outer-product weight ramps (`np.outer(wy, wx)`) accumulated in float32 ($\sum I_k W_k / \sum W_k$) with global edge clamping; affine 4-corner matrix transform (`cv2.getRotationMatrix2D` + `expand=True`) for OBB rotation; Mosaic-4, MixUp, and IoU-guarded Copy-Paste. | Cuts overlapping tile seam cliffs by **~9× (`23.0 → 2.54` px)** (`231 ms` @ `2048×2048`, 25 tiles); angle-safe OBB rotation runs in **`52.8 ms`** with **`0%` clipped corners**. |
| **9** | **Morphological Mask Cleanup & Panoptic PQ** (`core/segmentation/postprocess.py`, `core/evaluation/multitask.py`) | Native C++ OpenCV `connectedComponentsWithStats` speckle pruning, `RETR_EXTERNAL` contour flood-fill hole repair, elliptical open/close morphology, and `approxPolyDP` polygon simplification; Kirillov unique $\text{IoU} > 0.5$ pairing for `PQ = SQ × RQ`. | Full **`1080p HD` mask cleanup + polygon extraction in `5.37 ms` (`~186 FPS` on CPU)**. |
| **10** | **Static INT8 Mixed-Precision ONNX PTQ** (`core/conversion/onnx_export.py`) | Reverse producer graph walk (`detect_output_head_nodes`, configurable $k$-hop depth from `graph.output`) auto-populates `nodes_to_exclude` for ONNX Runtime QDQ `quantize_static` (`MinMax`/`Entropy`/`Percentile`), keeping box-regression heads in full precision while quantizing the backbone to INT8. | Achieves **`0.9999` output cosine parity** while shrinking backbone memory/latency — preventing the classic INT8 bounding-box coordinate collapse. |
| **11** | **OCR Deskew/Checksums & VLM Schema/PTQ Auditor** (`core/ocr/pipeline.py`, `core/curation/sft_rlhf.py`) | 4-pt homography warp or normalized `[-45°, +45°]` Otsu `minAreaRect` skew correction + LAB CLAHE; deterministic ISO 3779 VIN, ISO 7064 Mod-97 IBAN, Luhn, Regex & Levenshtein Lexicon repair (`0↔O, 1↔I, 5↔S`); zero-dep recursive JSON-Schema + GT-box count-offload audit; greedy $O(N \cdot K)$ farthest-point $k$-center PTQ diversity pack. | **`8.68 ms` for 1,000 VIN CER/WER + checksum audits (`~115k/s`)**; **`1.26 ms`** to select 64 maximally diverse VLM PTQ calibration pairs from 400 candidates. |
| **12** | **3D Calib Gate, 6-DOF Kalman+Hungarian & Shadow Mode** (`core/spatial3d/calibration_tracker.py`, `core/evaluation/shadow_mode.py`) | Vectorized extrinsic checks ($\|R^T R - I\|_F$, $\det(R)=+1$, FoV & 3D→2D IoU); exact pure-NumPy $O(n^3)$ Kuhn-Munkres Hungarian assignment + 6-DOF constant-velocity Kalman filter (`[x,y,z,vx,vy,vz]`) with wrapped-angle 180° flip suppression; canonical proportion-floored PSI/KL confidence drift + auto-enqueue into `MakerCheckerReviewStore`. | **`1.69 ms`** 50k-pt 3D calibration gate (`~590 Hz`); **`50.0 ms`** for 100 frames × 15 3D cuboids (**`2,000 FPS`, `-68.9%` jitter**, zero SciPy); **`6.96 ms`** for 1,000-frame Shadow Mode drift audit (`~143k frames/s`). |

---

*Explore all 6 end-to-end runnable Jupyter Cookbooks in [`notebooks/`](https://github.com/nikhilgiji/OcuCycle/tree/main/notebooks) or browse the interactive **Resources** hub at `/docs-portal/resources.html`.*
