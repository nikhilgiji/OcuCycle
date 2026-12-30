# Changelog

All notable changes to **OcuCycle** are documented in this file.

## [4.1.0] - 2026-12-30

### Added
- **Full OcuCycle Rebrand (Pure Apache-2.0):** First-class `ocucycle` Python package & SDK (`OcuCycle`, `AsyncOcuCycle`, `OcuCycleView`, `@ocucycle_operator`), `ocucycle` CLI entry point, `OCUCYCLE_*` environment variables (with backward-compatible `VISIONOPS_*` aliases), and unified OcuCycle docs, UI, and Docker branding.
- **Production CV Blueprint Lab — 12 Inference-Only SOTA Engines & 6 Runnable Jupyter Cookbooks (`132/132` Tests):**
  - **Smart Splitting v2, Long-Tail Weights & Persistent Golden Slices:** Fixed val/test budgets (`98/1/1`, `10k/10k`), strict entity / `camera_id` / `vendor_template` / WGS-84 `geo_fence` grouping with automated `0.00%` leakage proof, inverted-index Group-Aware Iterative Multi-Label Stratification (`673,854 samples/s` on M5 Pro), Cui Effective-Number / Temperature `WeightedRandomSampler` weights, and persistent CI Golden Slices (`exit 0` vs `2`).
  - **Probability Calibration & Exact SLA Tuning:** Zero-SciPy Golden-Section **Temperature Scaling** (`-96.6%` ECE, 15-bin reliability diagrams), exact $O(N \log N)$ **Per-Class Multi-Label SLA Thresholds** (`max_recall_at_precision`, `min_expected_cost`, `max_fbeta`), and **Per-Class Detection Confidence & NMS IoU Tuner** (`class_aware`, `class_agnostic`, `nms_free`).
  - **SAHI + WBF, Box/OBB Augmentations, Seamless Feather Stitching, Mask Cleanup, Panoptic PQ & Mixed-Precision Static INT8 PTQ:** Vectorized **Weighted Boxes Fusion**, 4-Image Mosaic, MixUp, IoU-guarded Copy-Paste, angle-safe OBB rotation (`0%` clipped corners), 2D raised-cosine Hann tile blending (~9× smoother seams), 1080p morphological mask cleanup (`5.37 ms`), Kirillov **Panoptic Quality (`PQ = SQ × RQ`)**, and **Static INT8 Mixed-Precision ONNX PTQ** auto-protecting terminal detection heads in FP32/FP16 (`0.9999` cosine parity).
  - **OCR Engine, VLM Schema/PTQ Auditor, 3D Calibration/Kalman & Shadow Mode Loop:** 4-pt perspective / auto-skew deskew + CLAHE, ISO 3779 VIN / ISO 7064 IBAN / Luhn / Regex / Lexicon confusable repair (`0↔O, 1↔I, 5↔S`) + CER/WER, VLM strict JSON-Schema + GT-box count-offload hallucination audit + farthest-point 64–128 PTQ calibration pack, Camera-to-LiDAR calibration gate (`det(R)=+1`, FoV & 3D→2D IoU), pure-NumPy 6-DOF Kalman + Hungarian 3D tracker (`2,000 FPS`, `-68.9%` jitter), and **Shadow Mode PSI Drift Collector → Maker-Checker Review Queue** feedback loop.
  - **6 Executed End-to-End Jupyter Cookbooks (`notebooks/01..06`) & Website `Resources` Hub (`website/resources.html`):** Self-contained, locally verified notebooks covering every modality + interactive modality workflow selector, 16 speed-engineering deep-dives, and full M5 Pro telemetry.
- **Cross-OS Solo Docker Local Folder Browsing (`docker/compose.solo.yml`) & Native OS Upload Folder:** Zero-config Solo Docker automatically mounts `Downloads`, `Documents`, `Desktop` & optional `OCUCYCLE_EXTRA_HOST` zero-copy across macOS, Windows (PowerShell/CMD/WSL2 via `${HOME:-${USERPROFILE}}`), and Linux (`OCUCYCLE_UID`/`OCUCYCLE_GID`), strictly blocking `~/.ssh`, `~/.aws`, `~/.gnupg`, `~/.kube`, and `Keychains`, plus an in-modal browser **Upload Folder** (`webkitdirectory`) fallback.
- **Pre-Publication Security & Zero-CVE Container Hardening:**
  - **Object-Level RBAC & Team Visibility:** Enforced stored-owner `project_id` authorization across all object-ID routes (`404` on foreign access), added 1-click **Private / Shared (Editor) / Shared (Viewer)** project visibility and Docker/Team-aware server folder auto-paths in `+ New Project`.
  - **Auth & Proxy Hardening:** Atomic single-initializer first-admin bootstrap requiring host possession proof (`OCUCYCLE_BOOTSTRAP_TOKEN` / `0600` token file or `ocucycle auth bootstrap` CLI), 12+ character multi-class password policy, persistent DB-backed login rate limiting (`429`), reverse-proxy peer CIDR allowlist + `X-OcuCycle-Proxy-Secret`, and Global-Admin-only redacted diagnostic log export.
  - **Streaming Body Limits, Interruptible Uploads, Cross-Process Quotas, Linear-Time OCR Regex & Pre-Allocation Budgets:** Outermost pure-ASGI `StreamingBodyLimitMiddleware` enforcing running byte caps (`16 KiB` auth / `5 MiB` JSON) & receive deadlines, interruptible per-chunk upload deadlines (`408`), atomic cross-process SQLite WAL `ProjectStorageQuotaLedger` unifying `input/` + `output/` (with pre-flight & post-write byte enforcement across jobs, predict, and blueprint media endpoints), guaranteed linear-time Thompson NFA regex validation (`O(|S|·|T|)` ReDoS-immune, `N01`), pre-allocation dimension/pixel/batch/kernel/Hungarian caps before entering Pillow/OpenCV/NumPy/ONNX (`N02`), and `DOCTYPE`/`ENTITY` XXE blocking on Pascal VOC & CVAT XML imports.
  - **0-CVE Chainguard Wolfi Containers & Supply Chain:** Rebuilt `docker/Dockerfile.cpu` and `docker/Dockerfile.gpu` as 3-stage isolated-venv builds on digest-pinned `cgr.dev/chainguard/wolfi-base` (`0` HIGH/CRITICAL OS & Python CVEs verified with Trivy `--ignore-unfixed=false`), upgraded Trivy CI actions to post-CVE-2026-33634 immutable commit SHAs (`setup-trivy@v0.2.6`, `trivy-action@v0.35.0`), and implemented build-once per-digest Trivy scanning + exact digest promotion to GHCR & Docker Hub + Cosign OIDC signing.
- **Stage 1 — Storage & Scale Foundations:** Versioned Alembic schema migrations (`SQLite WAL` + `PostgreSQL 16`, `ocucycle db status|upgrade|downgrade`) and configurable global LRU disk cache eviction (`OCUCYCLE_CACHE_MAX_GB`, `ocucycle cache status|evict`).
- **Stage 2 — Core SOTA Visual & Query Engine:**
  - Toggleable GT, Model A, and Model B bounding-box/polygon overlays + TP/FP/FN coloring inside Dataset Catalog & Lightbox, backed by versioned per-sample prediction tables and clickable TIDE / Confusion Matrix / Slice Regression drill-down.
  - Zero-daemon embedded read-only **DuckDB + PyArrow** live cross-filtering sidebar histograms, Natural-Language-to-SQL slice bar (`ocucycle query`), and composable Python SDK lazy views (`OcuCycleView`).
  - Hardware-accelerated HTML5 Canvas 1M-point **Embeddings Explorer** (PCA / UMAP / t-SNE with disk caching, unlimited classes, instant hover WebP previews, and freehand Lasso → Filter Catalog / Tag / Cut VisionVCS Branch / Export JSON).
  - Persistent disk-backed vector indexes (FAISS IVF-PQ / HNSW or mmap IVF-BLAS), Zero-Shot CLIP / SigLIP **Text-to-Image** search, and click-box **Object / Patch Similarity Search**.
  - Automatic background Brain Quality Scoring (Uniqueness, Representativeness, Hardness, Mistakenness, Blur, Brightness, Duplicate Clusters).
  - Unified multimodal **Lance / Arrow Parquet** export, isolated read-only **DuckDB `httpfs`** cloud/Parquet SQL querying, and lossless round-trip importers/exporters for **Pascal VOC XML, CVAT XML 1.1, Cityscapes, pure-Python CRC32C TFRecords, OBB Rotated Boxes, 2D Keypoints / Pose, Semantic PNG Masks, and Hugging Face Datasets Parquet + Hub Push/Pull**.
- **Stage 3 — Collaboration, Active Learning & Sandboxed Plugins:**
  - Interactive `2×2` / `3×2` **Multi-Camera Synchronized Video Scrubber** with live `±ms` skew telemetry and 1-click synchronized hard-frame extraction.
  - Native **Maker-Checker Team Review Queues** (`unlabeled → auto_labeled → needs_review → approved / changes_requested`), threaded sample/box comments, full Undo/Redo history, and multi-reviewer **Cohen's κ** consensus metrics.
  - **Closed-Loop External Training Dispatcher** (`local_cli`, `docker`, `slurm`, `modal`, `runpod`, `skypilot`, `k8s`, `github_actions`, SSRF-safe `webhook`) pinned to VisionVCS refs with auto-eval baseline diffing.
  - Sandboxed Python-only **`@ocucycle_operator`** plugin framework auto-generating native UI forms, durable worker jobs, `ocucycle plugin` CLI commands, and dynamic MCP agent tools (`plugin.<name>`).
- **Stage 4 — Experimental 3D Spatial, Robotics & Distributed Scale:**
  - Pure-Python/NumPy `.pcd` / `.ply` / `.las` point cloud parsers & writers, 3D oriented bounding cuboids, camera-to-LiDAR frustum calibration, and Bird's-Eye-View (BEV) rasterization.
  - Pure-Python **MCAP v0**, ROS2, nuScenes, and Waymo ingestion streaming Apache Arrow IPC binary chunks through a memory-bounded `SensorRingBuffer`.
  - Custom zero-dependency **WebGL2 3D Spatial Viewer** + **Multi-Node Ray Cluster Distributed Compute** controller (`ocucycle cluster status|dispatch`).

## [3.5.0] - 2026-12-21

### Added
- **Pure Apache-2.0 Foundation Runtimes:** Replaced all copyleft dependencies with pure Apache-2.0 / MIT runtimes (`SAM 2`, `Grounding DINO`, `RT-DETR`, `Depth Anything V2`, `ONNX Runtime`).
- **Million-Scale Catalog & Git-Style VisionVCS:** Keyset-paginated SQLite WAL / PostgreSQL catalog, virtual S3/MinIO mounts, CAS blob store, atomic commits, branching, semantic diff, 3-way merge, multi-cam episodes, WebDataset `.tar` sharding, PII redaction, weighted mixtures, DPO/RLHF-V Elo arena, and multimodal SFT / RLVR / GRPO packaging.
- **Team Auth & Project RBAC:** Opt-in local JWT/API-key accounts + SSO reverse-proxy mode with role-scoped project permissions (`owner`, `editor`, `reviewer`, `viewer`).

## [1.0.0] - 2026-11-29

### Added
- Initial release of the browser-controlled computer vision engineering studio: Video Studio, Image Studio, Dataset Builder & QC, Safe File Manager, Sequential Pipelines, Presets, Auto Segment/Depth/Detect, Conversion Studio, Live Inference, TIDE Evaluation, Durable Job Store, Python SDK, and Docker packaging.
