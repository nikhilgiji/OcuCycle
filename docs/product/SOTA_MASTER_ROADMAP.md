# OcuCycle — SOTA Open-Source Master Roadmap, Security & 3D Blueprint

> **Single Source of Truth:** This is the sole master roadmap and execution checklist for **OcuCycle** — combining remaining V3.5 release-gate QA, FiftyOne-beating SOTA engine upgrades, your upcoming Data Similarity research paper integration, the full **Security / Supply-Chain / Container / AI-Media / Apache-2.0 Compliance** hardening checklist, and the **Experimental 3D / Embodied AI** roadmap.

**North Star:** Build the fastest, safest, most capable **100% pure Apache-2.0 open-source OcuCycle & Visual Data Engine** in the world — **zero AGPL-3.0**, **zero commercial paywalls**, **zero MongoDB/cloud lock-in**, distributed cleanly via **Docker Hub + GHCR** and **Build from Source**.

**Current Verified Baseline (`V3.5`):** `90/90` automated backend tests passing · Pure Apache-2.0 (zero `ultralytics`/AGPL) · Isolated local projects + root relocation · Full-width 1M+ Dataset Catalog + right-click Reveal + Zero-Copy S3/MinIO/NAS Mounts · Git-Style VisionVCS (CAS, branches, tags, Semantic IoU Diff, 3-way merge) · Multi-Cam Episodes · Embeddings & One-Shot Canvas + VLM Judge · WebDataset `.tar` Shards · PII Redaction · Multimodal SFT Hygiene Gate + Blind Elo RLHF-V Arena + RLVR/GRPO · Self-Hosted Team Auth & RBAC (PostgreSQL 16) · Unified 26-guide Docs Portal.

---

## Core Non-Negotiable Principles

1. **100% Pure Open Source (Apache-2.0 / Permissive Only):** Never introduce AGPL-3.0 or commercial-gated features. Versioning, RBAC, zero-copy cloud mounts, multi-run regression diffs, and review queues ship free and open-source.
2. **Zero-Compromise Speed & Low RAM:** Embedded, zero-daemon engines (**SQLite WAL / PostgreSQL**, **DuckDB**, **Polars**, **Apache Arrow**, **FAISS**, **Lance**, **WebDataset `.tar`**, **WebGL**) targeting `< 5 ms` interactive queries at 1M+ samples and `< 1 GB` RSS during streaming scans/exports.
3. **Strict Data-Centric & Inference-Only Core:** OcuCycle prepares, versions, curates, auto-labels, evaluates, audits, and exports pristine datasets — connecting cleanly to external training pipelines via webhooks/runners without coupling to one training stack.
4. **Two Distribution Paths Only:** **Docker (Docker Hub + GHCR)** for Solo CPU, NVIDIA CUDA 12.4 GPU, and Team Postgres+RBAC, plus **Build from Source** for macOS Apple Silicon MPS, Linux, and WSL2.

---

## Competitive Parity Snapshot (FiftyOne / Voxel51 vs. OcuCycle)

| Capability | FiftyOne OSS | OcuCycle V3.5 Today | Planned SOTA Target |
|---|---|---|---|
| **Storage Engine** | MongoDB daemon (heavy RAM, packaging friction) | SQLite WAL / Postgres 16 + Polars (zero extra daemon) | + Embedded DuckDB OLAP + Lance columnar export |
| **Dataset Versioning & Diff** | Commercial-only (Voxel51) | **Open-Source Git VisionVCS** (CAS, branches, tags, IoU diff, 3-way merge) | + Columnar Lance snapshots + auto-score on commit |
| **Zero-Copy Cloud Mounts** | Commercial-only ("Data Lens") | **Open-Source S3 / MinIO / R2 / Local NAS Mounts** | + DuckDB `httpfs` lazy byte-range cloud querying |
| **Multi-User Auth & RBAC** | Commercial-only | **Open-Source Accounts, JWT, API Keys, Proxy SSO & Project RBAC** | + Maker-Checker review queues & sample comments |
| **Post-Training & Eval** | Manual scripts; no RLHF/SFT | **TIDE + Safe RSI, Multi-Task Eval, Slice Regression, INT8 Parity, SFT Hygiene, RLHF-V Arena, RLVR/GRPO** | + Click-to-inspect TP/FP/FN drill-down + External Training Webhooks |
| **Visual Grid & Embeddings** | Heavy DOM + 100-class scatter cap | Virtualized 2–8 col WebP grid + 2D PCA scatter | + GT/Pred Overlays in Catalog + WebGL 1M-point Lasso + CLIP Text/Patch Search |

---

## Phase 0 — V3.5 Release Gate (Finish Current QA & Ship V3.5.0)

### 0.1 Minor Dataset Catalog Micro-Polishes (Spotted in Category 1 QA)
- [x] **Fix `All (output/)` sidebar counter:** In `ScaleExplorerV3.tsx`, show the full active-root asset count (`12,954`) on the `All (output/)` row instead of `totalMatching` (which shifts to the active subfolder count like `224`).
- [x] **Add Browse button to `Local / NAS Bucket Directory Path`:** Wire native picker + `ServerBrowseModal` into the Cloud S3/MinIO drawer so external/NAS mirror folders can be selected in 1 click.
- [x] **Inline Batch Transform Progress & 1-Click Open Folder:** Poll queued `catalog.batch_transform` / `catalog.batch_extract` jobs inline inside the drawer (matching `Bg Scan (1M+)`) and surface an **"Open Output Folder in Catalog →"** shortcut on completion.

### 0.2 Remaining End-to-End QA Categories (`docs/E2E_TESTING_CHECKLIST.html`)
- [x] **Category 1 — Dataset Catalog (1M+):** Verified 13k+ WAL scan, 1-click background prune, full-width 8-col grid, right-click Reveal in Root Directory, Change Project Root Folder (3 modes), zero-copy NAS mount, and streaming batch WebP transform.
- [ ] **Category 2 — Dataset Versioning & Git VisionVCS:** Independent `train`/`val`/`test` split versioning, SQL diff, composite snapshots, Pipeline DAG versioning & 1-click rollback, Git VisionVCS (stage, atomic CAS commit, branches, tags, COCO round-trip, Semantic IoU Diff, 3-way merge conflicts, materializing checkout), and Multi-Camera Synchronized Episodes.
- [ ] **Category 3 — Embeddings & One-Shot Labeling:** Embedding indexing, 2D PCA map, top-K cosine visual search, near-duplicate clustering, cross-split `train ↔ val ↔ test` leakage matrix, and Interactive Box Picker Canvas → Proposer → BYOM VLM Judge → Visual Label Reviewer → RF-DETR COCO / YOLO export.
- [ ] **Category 4 — Data Curation, Shards, Post-Training & Scale:** CAS Blob Store (`ingest`/`fsck`/`gc`), WebDataset `.tar` + Parquet sharding, Motion-Gated Keyframe Sampler, SemDeDup coreset, deterministic PII Face & Plate Redaction (3 styles + SHA-256 receipt), Weighted Mixtures & Slice Histograms, Multimodal SFT Packager & Hygiene Gate, Blind Elo RLHF-V Arena + Cohen's κ + TRL DPO/KTO/RM exports, Verifiable RLVR/GRPO builder, and Scale Accelerators.

### 0.3 CLI, Benchmarks & Docker Smoke Gate
- [ ] **Headless CI Exit Gates:** Verify `vision sft validate --strict` and `vision eval parity / regression / flicker` exit `0` on pass and `2` on fail.
- [ ] **Apple Silicon + GPU Benchmark Baseline:** Run `.venv/bin/vision benchmark --profile standard --markdown var/state/benchmarks/latest.md` and verify `< 1 GB` peak RSS.
- [ ] **Docker Compose Smoke:** Verify `--profile cpu` and `--profile team-cpu` end-to-end (admin bootstrap, RBAC enforcement, `ServerBrowseModal`, `/docs-portal/docs.html`).

---

## Phase 1 — SOTA Core Engine Upgrades (FiftyOne / Voxel51 Killers)

### 1.1 Ground-Truth & Model Prediction Overlays Inside Dataset Catalog + Clickable TP/FP/FN Drill-Down
- [x] **Catalog & Lightbox Overlay Renderer:** Linked VisionVCS HEAD annotations + saved Live Inference / Evaluation runs to Catalog items (`CatalogOverlaySvg.tsx`, `CatalogAnalyticsEngine`). Toggleable GT boxes/polygons, Model A vs. Model B predictions, confidence threshold slider, and TP/FP/FN color coding render directly on Catalog cards and Lightbox.
- [x] **Versioned Per-Sample Prediction Tables & Run-vs-Run SQL Diff:** Stored per-sample predictions in `v3_model_eval_runs` & `v3_sample_predictions` (Alembic `0003_v40_stage2_analytics`) with instant SQL run-vs-run diffs (`fixed_fn`, `regressed_fn`, `fixed_fp`, `regressed_fp`) and clickable TP/FP/FN / TIDE / Slice Regression Matrix drill-down straight into Dataset Catalog.

### 1.2 Embedded DuckDB Live Cross-Filtering Sidebar + Natural-Language-to-SQL Slice Bar
- [x] **Zero-Daemon DuckDB + Apache Arrow Analytics Engine:** Embedded read-only DuckDB (`SET enable_external_access = false`) + zero-copy PyArrow (`backend/src/visionops/core/analytics/duckdb_engine.py`) powers `< 10 ms` live cross-filtering across catalog metadata, annotations, quality scores, and run predictions.
- [x] **Interactive Cross-Filtering Sidebar Histograms:** Live collapsible `DuckDB Facets` sidebar inside Dataset Catalog for **Classes**, **Split**, **Label State**, **Resolution**, **Blur Sharpness**, **Brightness**, **Box Count**, and **Eval Error Types** — clicking any bucket cross-filters the grid and all sibling histograms live.
- [x] **Composable Lazy Views & Natural-Language-to-SQL Bar:** Natural-Language-to-SQL & read-only SQL WHERE slice bar (`"dark rain images with >3 pedestrians and blur < 25"`) compiled to parameterized read-only DuckDB SQL + chainable Python SDK lazy views (`OcuCycleView`: `match`, `filter_labels`, `sort_by`, `to_patches`, `to_frames`, `to_sql`, `to_arrow`) + `vision query` CLI.

### 1.3 WebGL / Canvas Embeddings Explorer (100k–1M Points) + Lasso-to-Action
- [x] **Hardware-Accelerated Scatter Renderer:** Upgraded SVG scatter to high-DPI HTML5 Canvas (`CanvasEmbeddingMap.tsx`) with wheel zoom, drag pan, point size slider, and procedural golden-angle HSL palette with **zero 100-class cap**.
- [x] **PCA + UMAP + t-SNE Caching:** Vectorized PCA, UMAP (`umap-learn` or pure-NumPy spectral landmark manifold), and t-SNE (`sklearn` or pure-NumPy landmark Student-t SNE) persisted to disk cache per `(project_id, embedder_id, method, signature)`.
- [x] **Hover Previews & Freehand Lasso Actions:** Hover any point for instant WebP thumbnail + metadata preview; freehand polygon Lasso selection drives 1-click **Filter Catalog →**, **Tag Selection**, **Cut VisionVCS Branch**, and **Export JSON**.

### 1.4 Zero-Shot Text-to-Image & Object/Patch-Level Similarity Search
- [x] **CLIP / SigLIP / OpenCLIP Text Search:** `POST /api/v1/v3/similarity/text-search` + `vision text-search` + inline Dataset Catalog & Embeddings **CLIP Text Search** bar (uses local HF CLIP/SigLIP text encoder when present in `./models/`, with offline hybrid visual-cue + metadata semantic ranking fallback).
- [x] **Object / Patch Similarity Search:** Click any bounding box in the Dataset Catalog Lightbox (`CatalogOverlaySvg` `onBoxClick` → `POST /api/v1/v3/similarity/patch-search`) to crop & embed the object patch and retrieve visually similar object crops & images across the project.
- [x] **Persistent Disk-Backed Vector Indexes:** `PersistentVectorIndexManager` (`core/similarity/vector_index.py`) persists per-project FAISS (`IndexIVFPQ` / `IndexHNSWFlat` / `IndexFlatIP`) or memory-mapped IVF-BLAS (`vectors.npy` + `ivf_centroids.npy`) indexes on disk with warm-start caching for `< 15 ms` queries.

### 1.5 Automatic Background Quality & Embedding Scoring on Ingest / Commit
- [x] **Auto-Score Worker Hooks:** `catalog.auto_score` durable worker operation + optional `auto_score` hook on `catalog.scan` + `vision score-quality` CLI + 1-click `Auto-Score Quality` & `Auto on Scan` toggle in Dataset Catalog.
- [x] **Sortable Brain Quality Metrics in Catalog:** Computed and stored per-sample **Uniqueness**, **Representativeness**, **Hardness**, **Mistakenness**, **Blur Variance**, **Brightness**, and **Duplicate Cluster ID** in `v3_sample_quality`, directly sortable in Dataset Catalog (`Most Unique`, `Hardest`, `Likely Mislabeled`, `Blurriest`, `Darkest`).

### 1.6 Columnar Multimodal Storage (Lance) & Broad Format Interoperability
- [x] **Lance Columnar Export & DuckDB `httpfs` Cloud Querying:** `storage/lance_export.py` exports unified multimodal `(media, float32 embeddings, quality metrics, annotations, optional image_bytes)` into native `.lance` (when `lance` is installed) + lossless Arrow Parquet & IPC bundle; `core/analytics/httpfs_query.py` provides isolated read-only DuckDB `httpfs` querying for local or remote `s3://`/`r2://`/`gcs://`/`https://` Parquet/CSV/JSONL URIs (`vision lance-export`, `vision httpfs-query`).
- [x] **Full Format Matrix (Round-Trip Verified):** Built lossless round-trip importers & exporters in `core/datasets/formats.py` + `api/v3_interop_routes.py` + `FormatInteropPanel.tsx` + `vision export-format|import-format` for **Pascal VOC XML**, **CVAT XML 1.1**, **Cityscapes JSON + PNG**, **Pure-Python CRC32C TFRecords**, **OBB Rotated Boxes**, **2D Keypoints / Pose**, **Semantic Segmentation PNG Masks**, and **Hugging Face Datasets Arrow Parquet + Hub Push/Pull**.

---

## Phase 2 — Standout Open-Source Differentiators

### 2.1 Signature Research Feature: Pluggable Data Similarity & Coreset Engine *(Ready for Your Paper)*
- [ ] **Pluggable Similarity & Coreset Registry (`similarity_registry.py`):** Unified interface (`SimilarityAlgorithm`, `DeduplicationStrategy`, `CoresetSelector`) registering built-in baselines (**Exact SHA-256**, **Cosine**, **FAISS IVF-PQ**, **SemDeDup**) alongside **your upcoming Data Similarity research paper algorithm** as a first-class selectable backend.
- [ ] **Reproducible Paper Ablation Harness (`vision similarity-bench`):** Automated head-to-head benchmarking across throughput (`img/sec`), latency, peak RSS, exact/near-duplicate F1, cross-split leakage recall, and coreset retention — exporting publication-ready **Markdown / CSV / LaTeX tables** and Plotly plots.
- [ ] **Native UI, CLI, SDK & Citation Integration:** Expose your method across **Embeddings & 1-Shot**, **Data Curation & SFT**, CLI, SDK, and cite the paper cleanly in the UI, Docs Portal, and README.

### 2.2 Synchronized Multi-Camera Video Scrubber
- [x] **Multi-View Sync Player:** Interactive 2×2 / 3×2 synchronized video player (`MultiCamScrubber.tsx` mounted in Multi-Cam Episodes + `core/video/sync_extract.py` + `POST /api/v1/v3/multicam/extract-sync-hard-frame`) scrubbing time-aligned robotics / AV camera feeds together with per-camera `±ms` calibration, live `±ms` skew badges + auto-resync, and 1-click synchronized hard-frame extraction across all cameras.

### 2.3 Native Maker-Checker Team Review Queues & Sample Comments
- [x] **Review Workflow State Machine:** Per-sample statuses (`unlabeled` → `auto_labeled` → `needs_review` → `approved` / `changes_requested`) backed by SQLite WAL / PostgreSQL RBAC (`v3_review_items`, `v3_review_comments`, `v3_review_judgments` via Alembic `0004_v41_stage3_collab`), reviewer assignment queues, sample/box-anchored comment threads with resolve toggle, multi-reviewer **Cohen's κ** consensus matrix, and full annotation/status **Undo / Redo** history (`core/collaboration/review_engine.py`, `TeamReviewAndTrainingHub.tsx`).

### 2.4 Closed-Loop External Training Webhook & Job Runner *(Strict Inference-Only Preserved)*
- [x] **External Training Dispatch & Auto-Eval:** Pin an immutable VisionVCS ref/tag, generate reproducible manifests for all 8 external compute targets (`local_cli`, `docker`, `slurm`, `modal`, `runpod`, `skypilot`, `k8s`, `github_actions`, plus SSRF-checked `webhook`), and close the active-learning loop via `POST /api/v1/v3/training/dispatches/{id}/ingest-predictions` to auto-create a versioned eval run and diff it against the baseline (`core/training/dispatcher.py`).

### 2.5 Declarative Python-Only Plugin & Custom Operator Framework
- [x] **Zero-React `@ocucycle_operator` Plugins (`plugins/*.py`):** Drop a Python file with a Pydantic parameter schema into `plugins/` (includes `aspect_ratio_auditor.py` and `class_balance_report.py`) to auto-generate a native React UI form, durable background worker job (`plugin.run`), `vision plugin list|run` CLI command, and dynamic MCP agent tool (`plugin.<name>`) — executed strictly inside an isolated sandboxed child subprocess with stripped secret env vars (`core/plugins/registry.py`).

---

## Phase 3 — Open-Source Adoption, Reliability & Distribution Multipliers

### 3.1 Instant Onboarding & Migrations
- [x] **60-Second Instant Demo (`ocucycle demo` / `POST /api/v1/v3/onboarding/demo`):** Deterministic pure Apache-2.0 synthetic starter pack (`core/onboarding/demo.py`) pre-populated with 24 diverse day/dusk/night/blurred street frames + short video clip + COCO GT + 2 VisionVCS branches (`main` & `fix/night-pedestrians`) + `v1.0-demo` tag + embeddings + Brain quality scores + Model A vs. B eval runs + Maker-Checker review queue items.
- [x] **1-Command Migrators (`ocucycle import-from` / `POST /api/v1/v3/onboarding/import-from`):** Zip-Slip-guarded migrators (`core/onboarding/migrators.py`) importing directly from **FiftyOne exports**, **Roboflow COCO/YOLO zips**, **Label Studio JSON**, and **CVAT XML backups** into an isolated OcuCycle project + initial atomic VisionVCS commit.
- [x] **Python SDK Ergonomics & Jupyter Widgets:** High-level `OcuCycleDataset` & `OcuCycleSample` (`backend/src/visionops/sdk/dataset.py`, re-exported from `ocucycle`) with 1-line conversion to `torch.utils.data.DataLoader`, Hugging Face `datasets.Dataset` / PyArrow, and WebDataset `.tar` shards (`DeterministicShardStreamer`), plus zero-CDN interactive HTML/SVG Jupyter & Colab grid previews (`_repr_html_`, `.show_grid()`).

### 3.2 Storage Reliability & Continuous Scale Testing
- [x] **Alembic Database Migrations:** Versioned schema migrations for SQLite WAL (`render_as_batch=True`) and PostgreSQL 16 (`alembic.ini`, `backend/src/visionops/migrations/`, `vision db status|upgrade|downgrade`, `GET /api/v1/system/migrations`) enabling zero-data-loss upgrades across `V3.5 → V4.0 → V5.0`.
- [x] **Disk Cache Quota & LRU Eviction:** Configurable `OCUCYCLE_CACHE_MAX_GB` with automatic periodic background daemon janitor + global LRU eviction across WebP thumbnails, video posters, and 720p proxies (`POST /api/v1/v3/catalog/cache/evict`, `vision cache status|evict`, live Catalog KPI card).
- [x] **1,000,000-Row Stress & Crash-Recovery Soak Suite:** Built `scripts/soak_1m_benchmark.py` verifying O(1) RAM bulk streaming ingest up to 1M rows, deep keyset pagination p50/p95 latency, multi-thread concurrent writes, real child-process `SIGKILL` mid-job lease expiration & recovery, and `< 1 GB` peak RSS gating.

### 3.3 Public Distribution & Launch Assets
- [x] **PyPI Package Ready (`pip install ocucycle`):** Configured `pyproject.toml` wheel bundling (`frontend/dist`, `website/`, `LICENSE`, `NOTICE`) + bundled asset discovery in `api/app.py` + dormant tag-triggered `.github/workflows/pypi-release.yml` using PyPI OIDC Trusted Publishing (ready when you register `ocucycle` on `pypi.org`).
- [x] **GitHub Pages Live Site & Unified Docs Workflow:** Added `.github/workflows/pages.yml` deploying `website/` (`index.html`, `research.html`, `self-improving-vision.html`, `docs.html`) to `https://nikhilgiji.github.io/OcuCycle/`.
- [x] **Open-Source Community & Governance Templates:** Committed `.github/ISSUE_TEMPLATE/` (`bug_report.yml`, `feature_request.yml`, `config.yml`), `.github/PULL_REQUEST_TEMPLATE.md`, and `CODE_OF_CONDUCT.md` (Contributor Covenant v2.1).
- [ ] **Final Release & Launch Polish:** Run final End-to-End QA (Phase 0.2/0.3), record 60–90s product launch video (Google Flow + live UI recordings), publish fresh Light/Dark screenshots + M5 Pro / GPU benchmarks, tag release, and publish LinkedIn / HN / Reddit launch posts.

---

## Phase 4 — Comprehensive Security, Supply-Chain & Apache-2.0 Compliance Checklist

Tailored specifically for a pure **Apache-2.0**, open-source multimodal AI platform distributed via **Docker Hub + GHCR** and **Build from Source**.

### 4.1 Supply Chain & Dual-Registry Security (Docker Hub + GHCR)
- [x] **Build Once, Push Identical Digest to Both Registries:** Created `.github/workflows/docker-release.yml` using `docker/build-push-action` building each variant (`cpu`, `cuda12.4`) **once** and pushing the identical immutable digest to both `docker.io/<user>/ocucycle` and `ghcr.io/nikhilgiji/ocucycle` (zero layer or package drift).
- [x] **Least-Privilege Tokens & Scoped PATs:**
  - Uses GitHub's ephemeral `GITHUB_TOKEN` with `permissions: { packages: write, id-token: write, contents: read }` scoped strictly to the release job for GHCR.
  - Uses a narrowly scoped Docker Hub **Personal Access Token (PAT)** or **Organization Access Token (OAT)** (`DOCKERHUB_TOKEN`, never an account password), with rotation guidance for org namespace transfers *(mitigating CVE-2026-105445)*.
- [x] **Digest-Pinned Base Images, Hash-Locked Dependencies & Model Checksums:**
  - Digest-pinned all Dockerfile and Compose base images by real multi-arch SHA-256 digests (`node:22-slim@sha256:...`, `python:3.12-slim@sha256:...`, `postgres:16-alpine@sha256:...`).
  - Committed hash-verified lockfiles (`uv.lock` for Python + `frontend/package-lock.json` for Node).
  - Added SHA-256 checksum verification (`verify_file_sha256`, `--checksums`, `checksums_manifest.json`) in `download_models.py`.
- [x] **Image Signing, SBOM & SLSA Provenance:**
  - Signs pushed image digests on **both** Docker Hub and GHCR with **Cosign (Sigstore keyless OIDC)** in `.github/workflows/docker-release.yml`.
  - Attaches **CycloneDX / SPDX SBOMs** and **SLSA build provenance attestations** (`provenance: mode=max`, `sbom: true`).
- [x] **Continuous Vulnerability & EOL Scanning:**
  - Gates every release with **Trivy** failing CI on unfixed `CRITICAL` CVEs.
  - Added `.github/workflows/security-weekly.yml` scheduled weekly CVE/EOL re-scan of published images plus full-stack license audit.

### 4.2 Dockerfile & Build-Time Hardening
- [x] **Multi-Stage UI Build Isolation:** `docker/Dockerfile.cpu` and `docker/Dockerfile.gpu` isolate `node:22-slim` / `npm ci` inside the `ui-builder` stage and copy only `frontend/dist` into the final Python runtime stage.
- [x] **Slim Runtime & Zero Build Compilers:** Verified zero build compilers (`gcc`, `g++`, `build-essential`, `git`) remain in the final runtime stage of `Dockerfile.cpu` and `Dockerfile.gpu`, with `PYTHONDONTWRITEBYTECODE=1` and `/tmp` cache paths ready for read-only rootfs.
- [x] **Zero Secrets in Layers (`ENV` / `ARG`):** Audited Dockerfiles (enforced by automated test gate) to guarantee zero secrets/tokens (`HF_TOKEN`, `JWT_SECRET`, API keys) are ever passed via `ARG` or baked into `ENV` layers.
- [x] **Strict `.dockerignore` Hardening:** Hardened `.dockerignore` to block `.env*`, `.git`, `.github`, `*.pem`, `*.key`, `id_rsa*`, `.ssh`, `data/`, `models/`, `var/`, `*.db*`, `node_modules/`, `.venv/`, `__pycache__/`, and `docs/assets/` large media.

### 4.3 Container Runtime & Host Isolation
- [x] **Non-Root Container User:** Both `Dockerfile.cpu` and `Dockerfile.gpu` create and switch to unprivileged `USER ocucycle`.
- [x] **No Docker Socket Mounting:** Never mount `/var/run/docker.sock` into application, worker, or plugin containers (guarded by test).
- [x] **Drop Linux Capabilities & Block Privilege Escalation:** Added `cap_drop: [ALL]` and `security_opt: ["no-new-privileges:true"]` to every service in `docker/docker-compose.yml`.
- [x] **Read-Only Root Filesystem & Resource Limits:** Added `read_only: true` with explicit writable `tmpfs: [/tmp:rw,noexec,nosuid,...]` and volume mounts (`/app/data`, `/app/var/state`, `/app/models`), plus `mem_limit` and `pids_limit` on all Compose services.
- [x] **Immutable Security Audit Log:** Implemented SHA-256 hash-chained append-only `SecurityAuditLog` (`storage/audit_log.py`, `GET /api/v1/security/audit-log`, `GET /api/v1/security/status`, `ocucycle security audit-log|verify-audit`) recording RBAC changes, API key lifecycle, PII redaction SHA-256 receipts, VisionVCS merges/resets, exports, and legacy pickle opt-ins.

### 4.4 Network & API Exposure Hardening
- [x] **Bind Published Ports to Localhost by Default:** `docker/docker-compose.yml` binds `"${OCUCYCLE_BIND_IP:-127.0.0.1}:${OCUCYCLE_PORT:-8080}:8080"` strictly to localhost by default.
- [x] **Dedicated Isolated Docker Networks:** Configured `ocucycle_backend` (`internal: true`, zero external route) for PostgreSQL 16 and `ocucycle_edge` for the web UI / reverse proxy in `docker/docker-compose.yml`.
- [x] **Production Reverse-Proxy, TLS & Rate-Limiting Templates:** Shipped drop-in `docker/deploy/` configs (`Caddyfile`, `nginx.conf`, `cloudflare-authentik-proxy.env.example`, `README.md`) for Caddy auto-HTTPS, Nginx TLS 1.3 + rate-limiting, and Cloudflare Access / Authentik SSO (`OCUCYCLE_AUTH_MODE=proxy`).

### 4.5 AI, Media Parsing & Plugin Security (FiftyOne-Class Attack Surface)
- [x] **Root-Scoped Canonical Path Safety:** `SafeRootManager` enforces canonical `resolve().relative_to(root)` across all local file APIs, `ServerBrowseModal`, and `reveal-path`, blocking `..` traversal and symlink escapes.
- [x] **Safe Weight Loading (Block Untrusted Pickle by Default):**
  - Default foundation & custom loaders to **`safetensors`** and **`ONNX`** formats wherever supported (SAM 2, Grounding DINO, RT-DETR, Depth Anything V2).
  - Implemented `safe_torch_load()` (`core/security/guards.py`) wired into Live Inference and Conversion Studio enforcing TorchScript / `torch.load(..., weights_only=True)` by default and blocking legacy pickle unless explicitly opted in (`OCUCYCLE_ALLOW_UNSAFE_PICKLE=1`) with security warning + audit log event.
- [x] **Untrusted Media & Archive Hardening ("Zip Slip" & Decompression Bombs):**
  - Enforced global `PIL.Image.MAX_IMAGE_PIXELS` decompression-bomb guard (`configure_pil_decompression_guard`) at API & worker startup.
  - Enforced strict **Zip-Slip / Tar-Slip**, symlink, and decompression-bomb guards (`validate_archive_member_path`, `safe_extract_archive`) and wired Tar-Slip/symlink validation directly into WebDataset `.tar` shard streaming (`storage/streaming_and_ray.py`).
- [x] **Sandboxed Third-Party Plugins (Phase 2.5):**
  - User-contributed `@ocucycle_operator` plugins execute exclusively inside isolated child subprocesses (`core/plugins/registry.py`) with stripped environment variables (blocking JWT/HF/AWS/DB secret leakage) and strict wall-clock timeouts.
- [x] **Hardened SQL / DuckDB Query Execution (Phase 1.2):**
  - Local Catalog NL/SQL executes strictly on read-only DuckDB with `SET enable_external_access = false`, parameterized inputs, and `SELECT`-only AST validation; remote `httpfs` queries are isolated to `/api/v1/v3/interop/httpfs/query` with read-only SQL & approved-root validation.

### 4.6 Apache-2.0 Open-Source Compliance
- [x] **Root `LICENSE` & `NOTICE` + Zero-AGPL Test Guard:** Pure Apache-2.0 [LICENSE](../../LICENSE) and [NOTICE](../../NOTICE) committed; `test_pure_apache_zero_agpl_or_ultralytics_dependency_guard` blocks `ultralytics`/AGPL regressions in Python dependencies.
- [x] **Preserve `LICENSE` & `NOTICE` Inside Final Docker Images:** `COPY LICENSE NOTICE /licenses/` preserved in the final runtime stage of both `docker/Dockerfile.cpu` and `docker/Dockerfile.gpu`.
- [x] **Automated Full-Stack Transitive License Gate in CI:** Added `scripts/check_licenses.py` auditing the full Python installed dependency tree, `frontend/package-lock.json` production tree, and FFmpeg external-subprocess license posture — wired into `.github/workflows/ci.yml`, `docker-release.yml`, and `security-weekly.yml` (exit `0` on pure permissive, exit `2` on copyleft violation).
- [x] **Prominent Modification Notices & Trademark Hygiene:** Full **OcuCycle** branding established cleanly across SDK, CLI, UI, Docs Portal, and legal files (`LICENSE`, `NOTICE`, `SECURITY.md`, `THREAT_MODEL.md`), with open-weight downloads kept strictly external.

---

## Phase 5 — Experimental Frontier Scope: 3D Spatial & Embodied AI (Deferred to V5)

Kept intentionally outside the core 2D/video/VLM critical path so V3.5–V4.5 stay ultra-fast and focused, while giving a clear blueprint when ready to expand into 3D robotics and autonomous driving:

- [x] **3D Multimodal Primitives:** Pure-Python/NumPy parsers & writers for `.pcd` (ASCII/binary), `.ply` (ASCII/binary), and `.las` (LAS 1.2–1.4), oriented 3D bounding cuboids (`center_xyz`, `size_lwh`, `yaw_deg`), calibrated camera-to-LiDAR frustum projections, and Bird's-Eye-View (BEV) PNG rasterizer (`core/spatial3d/primitives.py`).
- [x] **MCAP / ROS2 Bag / nuScenes / Waymo Native Ingestion:** Pure-Python MCAP v0 binary reader/writer + ROS2/nuScenes/Waymo adapters streaming zero-copy Apache Arrow IPC (`application/vnd.apache.arrow.stream`) and WebGL binary chunks through a memory-bounded `SensorRingBuffer` (`core/spatial3d/streaming.py`).
- [x] **WebGPU / WebGL2 Instanced Streaming 3D Viewer:** Custom zero-dependency WebGL2 3D Spatial Viewer (`WebGLPointCloudCanvas.tsx` + `Spatial3DLab.tsx`) synchronizing 60 FPS GPU LiDAR point clouds, 3D cuboid wireframes, camera calibration frustums, BEV projections, and stream telemetry logs.
- [x] **Multi-Node Distributed Scale Execution:** Ray Cluster distributed worker controller (`core/distributed/cluster.py`, `/api/v1/v3/distributed/*`, `vision cluster status|dispatch`) with automatic local multi-worker partition fallback for 10M–100M+ pre-training jobs.

---

## Master Execution Order (Milestones at a Glance)

| Milestone | Key Deliverables | Release Outcome |
|---|---|---|
| **M1 — V3.5.0 Production Release** | Phase 0 (Cat 2–4 QA + 3 Catalog micro-polishes) + Phase 4.2/4.3/4.4/4.6 quick Docker hardening (`127.0.0.1` bind, `cap_drop`, `read_only`, `.dockerignore`, `/licenses/`, digest-pinning) + Dual-registry **Docker Hub + GHCR** CI with Trivy + Cosign + SBOM + GitHub Pages | Audited, hardened, pure Apache-2.0 V3.5.0 public launch |
| **M2 — V4.0 "FiftyOne Killer"** | Phase 1.1 (Catalog Overlays + TP/FP/FN Drill-Down) + Phase 1.2 (Read-Only DuckDB Live Facets + NL-to-SQL) + Phase 1.3 (WebGL 1M Embeddings + Lasso) + Phase 1.4 (CLIP Text & Patch Search) + Phase 3.1 (`ocucycle demo` + FiftyOne migrator) | Fastest pure-OSS visual data engine at 1M+ scale |
| **M3 — V4.5 "Research & Ecosystem"** | Phase 2.1 (**Your Data Similarity Research Paper Engine + Ablation Harness**) + Phase 1.5 (Auto Quality Scoring) + Phase 1.6 (Lance + VOC/CVAT/OBB/HF Hub) + Phase 2.3 (Maker-Checker Queues) + Phase 2.5 (Sandboxed Python Plugins) + Phase 3.3 (PyPI) | Signature academic + industry differentiation & plugin ecosystem |
| **M4 — V5.0 "Embodied & Frontier"** | Phase 2.2 (Multi-Cam Video Scrubber) + Phase 2.4 (External Training Webhooks) + Phase 3.2 (Alembic + Cache LRU + 1M Soak) + Phase 5 (Experimental 3D / LiDAR / MCAP / WebGPU / Ray) | Complete 2D + Video + VLM + 3D robotics OcuCycle standard |
