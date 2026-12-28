# Changelog

All notable changes to **OcuCycle** are documented in this file.

## [4.1.0] - 2026-12-28

### Added
- **Full OcuCycle Rebrand (Pure Apache-2.0):** First-class `ocucycle` Python package & SDK (`OcuCycle`, `AsyncOcuCycle`, `OcuCycleView`, `@ocucycle_operator`), `ocucycle` CLI entry point, `OCUCYCLE_*` environment variables (with backward-compatible `VISIONOPS_*` aliases), and unified OcuCycle docs, UI, and Docker branding.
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
