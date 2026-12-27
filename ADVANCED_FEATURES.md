# VisionOps Studio × VisionVCS: High-Speed, Pure Open-Source Vision Data Engine & Dataset Version Control

**Revision:** 2.5 (Unified Frontier Lab Edition — Pre-Training, Training-Prep & Post-Training) | **License:** Apache-2.0 | **Target Vertical:** Frontier Computer Vision, Robotics & Physical AI Labs | **Scope Boundary:** Strictly Inference-Only & Data-Centric (Zero Internal Model Training)

---

## 1. Executive Summary & Core Philosophy

**VisionOps Studio × VisionVCS** is a local-first, self-hostable, **100% pure open-source** platform that unifies **immutable dataset version control**, **high-speed pre-training curation & sharding**, **few-shot VLM auto-labeling**, and **post-training evaluation & quantization parity audits** into one coherent data engine.

### Design Principles
1. **Maximum Speed (Low Latency & High Throughput):** Every stage prioritizes throughput—using SIMD hashing (`BLAKE3` with `BLAKE2b`/`SHA-256` fallback), columnar analytics (`Polars`/`DuckDB`), zero-copy cloud & distributed compute (`Ray Data`), GPU-accelerated decoding (`NVIDIA DALI` optional extra), ANN deduplication (`FAISS IVF-PQ` / chunked BLAS), and sequential sharded storage (`WebDataset .tar` + `Apache Parquet`).
2. **Zero Paid or Open-Core Traps:** Strictly zero proprietary SaaS requirements, license keys, or open-core "community vs. enterprise" lock-in. Core dependencies are 100% OSI-approved (Apache-2.0, MIT, BSD, Public Domain); vendor GPU accelerators (CUDA / `NVIDIA DALI` / TensorRT) are isolated strictly as opt-in runtime extras so CPU & Apple Silicon installs remain 100% pure open-source.
3. **Zero Lock-In & Byte-Exact Reproducibility:** Outputs standard `WebDataset` (`.tar`), `Apache Parquet`, `SQLite`, `COCO`, `YOLO`, `CSV` (RFC 4180 formula-safe), and `JSONL` formats with immutable commit/snapshot hashes so any training run can be reproduced byte-for-byte.
4. **Full Frontier Lab Lifecycle (Pre-Training → Training-Prep → Post-Training):** Covers raw video/cloud ingestion, motion-gated sampling, SemDeDup coreset selection, label-noise auditing, weighted dataset mixtures, TIDE slice regression matrices, temporal flicker hard-example mining, and FP32→INT8 quantization parity verification.
5. **Robotics & Physical AI Ready:** Handles static images, image-text pairs, bounding boxes, polygons, depth maps, and multi-camera synchronized episodes (`episode_id + timestamp_ns + sensor_id + calibration`) with group-aware splits preventing cross-split leakage.

### Full-Lifecycle Scope Expansion (Closing the Training-Prep & Post-Training Loop)
While Revision 2.0 established a high-speed Pre-Training ingestion, Git-style Dataset VCS, and WebDataset sharding core, frontier computer vision labs require a closed feedback loop across **Pre-Training → Training-Prep → Post-Training**. Revision 2.5 explicitly closes those gaps by adding:
* **Pre-Training Curation Gaps Closed:** Motion-gated & sharpness video keyframe sampling (`F114`), cluster-balanced SemDeDup coreset selection (`F115`), deterministic PII/face/plate redaction & watermark filtering (`F116`), and zero-copy virtual object-store catalogs + synchronized multi-camera episodes (`F117`).
* **Training-Prep & SFT Gaps Closed:** One-/Few-Shot visual exemplar prompting + BYOM VLM Judge + interactive visual reviewer (`F120`), Cleanlab-style label-noise & teacher-vs-GT disagreement auditing (`F121`), and reproducible multi-dataset weighted mixture recipes + slice distribution diagnostics (`F122`).
* **Post-Training & Deployment Gaps Closed:** Slice-by-slice Model A vs. Model B regression matrices with TIDE diagnostics (`F130`), temporal video flicker hard-example mining (`F131`), pairwise Model-A vs. Model-B preference capture for DPO / RLHF-V (`F132`), FP32 vs. FP16/INT8 quantization parity audits (`F133`), and MCP-native agent orchestration (`F134`).

---

## 2. Strict Open-Source Policy & Dependency Allowlist

Core platform dependencies must be public domain or OSI-approved. Open-core products with gated enterprise tiers (e.g., DVC Studio, lakeFS Enterprise, Roboflow, FiftyOne Teams, LightlyStudio, ClearML Enterprise, CVAT Enterprise, Label Studio Enterprise) are strictly excluded as core foundations (optional outbound export adapters remain strictly user-triggered).

### Licensing Policy: Pure Apache-2.0
* **Frictionless Frontier Lab Adoption:** Licensed strictly under **Apache-2.0** — 100% OSI-approved pure open source with zero open-core paywalls or restrictive network-copyleft clauses that trigger corporate Open Source Program Office (OSPO) blocks.
* **Explicit Patent Protection & Custom Plugins:** Includes an explicit patent grant and retaliation clause while allowing computer vision and robotics labs to connect internal sensor decoders, custom scoring adapters, and private evaluation pipelines over their internal network without legal friction.

| Pipeline Layer | Approved Open-Source Primitive | Expected License | Speed / Engineering Role |
| :--- | :--- | :--- | :--- |
| **Runtime** | CPython 3.12+ | PSF | Core orchestration, API & SDK |
| **Content Hashing** | `blake3` (default when installed) / `hashlib.blake2b` / `sha256` (compliance flag) | Apache-2.0 / CC0 / PSF | 5–10+ GB/s SIMD-parallel content addressing |
| **Transactional Catalog** | `SQLite` (WAL + 256 MB mmap) / `PostgreSQL` upstream | Public Domain / PostgreSQL | Atomic commits, refs, keyset pagination, CAS updates |
| **Analytical / Query Engine** | `Polars` / `DuckDB` | MIT | Columnar metadata scans, filtering & bulk Parquet/CSV exports |
| **Columnar Format** | `Apache Arrow` / `PyArrow` / `Polars` Parquet | Apache-2.0 / MIT | Zero-copy interchange & columnar manifests |
| **Compute Orchestration** | `Ray Data` or `Dask` (optional distributed extra) | Apache-2.0 | Distributed CPU/GPU scheduling & zero-copy memory |
| **Image Decoding & Ops** | `OpenCV` / `Pillow` / `Pillow-SIMD` / `NVIDIA DALI` (optional GPU extra) | Apache-2.0 / HPND | Fast CPU filtering & optional `nvJPEG` GPU decode |
| **Vision-Language Encoders** | `OpenCLIP` / `SigLIP 2` / `DINOv2` (`transformers`) | MIT / Apache-2.0 | Fast dual-tower alignment & embedding generation |
| **Vector Deduplication** | `FAISS` (`IVF-PQ`) / chunked NumPy BLAS fallback | MIT / BSD | Compressed ANN near-duplicate search & SemDeDup clustering |
| **Local Captioning / Judge / OCR** | `vLLM`, `SGLang`, or `Ollama` + `Florence-2` / `Qwen-VL` | Apache-2.0 / MIT | Continuous-batched local VLM inference, VLM Judge & OCR |
| **Sequential Sharding** | `WebDataset` (`.tar`) / `MDS` | BSD-3 / Apache-2.0 | Eliminates small-file IOPS bottlenecks for clusters |
| **API & Local Web UI** | `FastAPI`, `Uvicorn`, `React` + `Vite` + `Tailwind` (bundled locally, zero CDN) | MIT / BSD-3 | Zero-CDN, locally bundled Studio UI, Canvas reviewers & REST API |
| **Agentic Interface** | Model Context Protocol (`MCP` Streamable HTTP) | MIT | Typed, approval-gated agentic data-engine orchestration |
| **Experiment Tracking** | `MLflow` or `TensorBoard` (optional local sink) | Apache-2.0 | Self-hosted run metrics & throughput telemetry |
| **Spreadsheets (Optional)** | `openpyxl` (write-only mode) | MIT | Optional human-readable `.xlsx` convenience export |
| **Testing** | `pytest`, `Hypothesis` | MIT / MPL-2.0 | Unit, property, integration, security & benchmark tests |

---

## 3. Speed-First Architecture Upgrades

| Bottleneck | Naive Implementation | Speed-First VisionOps × VisionVCS Design |
| :--- | :--- | :--- |
| **Hashing** | Single-threaded Python `SHA-256` (~0.5–1 GB/s) | **`BLAKE3`** SIMD-parallel hashing (5–10+ GB/s) with automatic `BLAKE2b` / `SHA-256` compliance flag. |
| **Metadata Queries** | Row-oriented `SQLite` `OFFSET` full scans | **Dual-engine:** `SQLite WAL` composite B-Tree $O(\log N)$ keyset pagination + **`Polars`/`DuckDB`** columnar analytics & exports. |
| **Manifest Scaling** | Rewriting a full JSON manifest per commit ($O(N)$) | **Chunked sorted manifests / Parquet shards / Merkle trees** so unchanged chunks are reused in $O(\log N)$ time. |
| **Cloud Media Browsing** | Copying 1M+ S3/MinIO objects to local disk first | **Zero-Copy Virtual Cloud Catalog (`s3:<alias>`)** + 2-level hex-sharded lazy WebP thumbnails (`ETag` / `304 Not Modified`). |
| **Video Redundancy** | Uniform every-Nth extraction keeping 80% static frames | **Motion-Gated & Sharpness Keyframe Sampler** skipping low-delta / blurry frames before GPU inference. |
| **Training I/O** | Reading 1M+ loose `.jpg` files from disk | **Zero-Copy Shard Packager** emitting sequential **100 MB–1 GB WebDataset `.tar` shards** + Parquet manifests. |
| **Exports** | Row-by-row Python `CSV`/`openpyxl` loops | **`Polars` / `Apache Parquet`** default; Rust/C++-speed formula-safe CSV & SQLite exports; `openpyxl` strictly optional. |

---

## 4. End-to-End Frontier Lab Pipeline & Feature Specification

### Stage 1: Data Ingestion, Cloud Virtualization & Content-Addressed Storage
* **F010 — Metadata-First Filtering *(Implemented in Wave 3)*:** Stream `Parquet`/CSV/JSONL metadata archives via `Polars` LazyFrame (or streaming fallback) to drop bad domains, dead/duplicate URLs, invalid extensions, short/spam captions, and watermark/NSFW scores *before* issuing network requests or copying bytes.
* **F011 — High-Concurrency Async Downloader & In-Memory Resizer *(Implemented in Wave 3)*:** Asynchronous I/O (`aiohttp` when installed, else `httpx.AsyncClient`) with connection pooling and SSRF guards. Images are decoded, resized in RAM, validated (pixel/size bounds, EXIF orientation preserved), hashed on the fly (`BLAKE3`/`BLAKE2b`/`SHA-256`), and written directly to `ContentAddressedBlobStore` with zero intermediate small-file sprawl.
* **F012 — Content-Addressed Blob Store *(Implemented in V3.5)*:** Immutable digest-sharded storage (`objects/<algo>/ab/<digest>`). Atomic temp-file write + `fsync` + `os.replace`. Identical bytes store exactly one blob; logical samples remain distinct.
* **F013 — Distributed Compute Orchestrator *(Implemented in Wave 3)*:** Opt-in `Ray Data` orchestrator (`[scale]` extra) with automatic multi-core `ThreadPoolExecutor` fallback for parallel hashing and batch curation.
* **F117 — Zero-Copy Virtual Object-Store Catalog & Multi-Camera Episode Schema *(Implemented in V3.0 / Wave 2)*:** Mount AWS S3, Cloudflare R2, S3-compatible object stores, or NAS directories virtually (`s3:<alias>`) without downloading raw datasets locally; group synchronized robotics/AV streams by `(episode_id, timestamp_ms, camera_id, intrinsics)` with temporal alignment & leakage-free episode splits.

### Stage 2: Immutable Dataset Version Control (VisionVCS Core)
* **F020 — Workspaces, Staging & Atomic Commits *(Implemented in Wave 2)*:** Initialize project/dataset and `main` branch; stage `add`/`update`/`remove`/`rename` operations backed by CAS blobs with crash-safe atomic branch head updates.
* **F021 — History, Tags & Checkout *(Implemented in Wave 2)*:** Unambiguous commit resolution (`HEAD`, `HEAD~N`, branches, tags, unique short-hex), immutable release tags (e.g., `v1.0.0`), parent ancestry comparison, full/detached/split/metadata-only checkouts, and explicit `revert` vs. audited `reset`.
* **F030 — Canonical Annotations & Versioned Ontologies *(Implemented in Wave 2)*:** Stable UUIDs for annotations and classes. Axis-aligned boxes, classification (P0); polygons, RLE, raster masks (P1); keypoints, rotated boxes, video tracks, depth, point clouds (P2), plus lossless COCO/YOLO round-trip converters. Explicitly distinguishes `unlabeled`, `reviewed_negative`, and `annotated` samples.
* **F040 — Versioned Metadata Catalog & Deterministic Splits *(Implemented in V3.0)*:** Typed schemas distinguishing missing vs. null. Seeded, group-aware `train@vN / val@vM / test@vK` splits (by video, batch, scene, or episode) preventing cross-split leakage.
* **F060 — Semantic Diff *(Implemented in Wave 2)*:** Compare sorted sample IDs and entry hashes (`added`, `removed`, `renamed` via blob digest, `asset_replaced`, `metadata_changed` distinguishing missing vs. null, `annotation_changed` via stable UUID + IoU fallback, `split_changed`, `ontology_changed`).
* **F070 — Branching, 3-Way Merge & Conflict Resolution *(Implemented in Wave 2)*:** Fast-forward and three-way merge using LCA common ancestor. Independent metadata & disjoint annotation edits merge automatically; conflicting boxes/edits persist conflict records requiring explicit resolution.
* **F092 — Integrity (`fsck`), Backup & Safe GC *(Blob Store `fsck` & Dry-Run GC Implemented in V3.5)*:** Online catalog snapshots, digest checksum verification, and mark-and-sweep garbage collection from all retained refs/pins (dry-run default).

### Stage 3: High-Speed Pre-Training Curation, Filtering & Deduplication
* **F110 — Cascading CPU Quality Filters *(Implemented in V2/V3)*:** Cheapest checks execute first on CPU (`OpenCV` resolution, aspect ratio, file integrity, Laplacian blur variance, exposure) to drop low-quality data before hitting a GPU.
* **F111 — Fast Vision-Language Encoders (`OpenCLIP` / `SigLIP 2` / `DINOv2`) *(Implemented in Wave 3)*:** Dual-pass funnel using large-batch BF16/FP16 inference. Pass 1 runs a cheap CPU filter to drop the worst ~70%; Pass 2 runs local SigLIP 2 / CLIP / multiscale scoring only on survivors. *(Enforces lowercase + `max_length=64` padding for SigLIP 2 pooling correctness).*
* **F112 — Accelerated ANN Deduplication (`FAISS IVF-PQ` / Chunked BLAS) *(Implemented in Wave 3)*:** Compresses embeddings via `FAISS IVF-PQ` (when installed) or constant-memory tiled BLAS cosine search to flag duplicate clusters and cross-split leakage (`train ↔ val ↔ test`).
* **F113 — Local Synthetic Dense Recaptioning & OCR *(Implemented in Wave 3)*:** Local-only OpenAI-compatible `vLLM`/`SGLang`/`Ollama` VLM recaptioning (`Qwen-VL`, `Florence-2`) plus deterministic offline visual descriptor & margin/corner text-watermark detector with zero external API calls.
* **F114 — Motion-Gated & Scene-Cut Video Keyframe Sampler *(Implemented in V3.5)*:** Scans robotics/dashcam videos via lightweight frame-difference + Laplacian sharpness gating to skip 70–90% static/redundant frames and emit only sharp, high-information keyframes with exact compute-savings telemetry.
* **F115 — Cluster-Balanced SemDeDup Coreset Sampler *(Implemented in V3.5)*:** Removes near-duplicates above threshold, partitions surviving embeddings into visual clusters (K-Means), and samples uniformly across clusters so rare long-tail scenarios receive equal representation per GPU-hour.
* **F116 — PII, Safety & Compliance Pre-Filter *(Implemented in Wave 1)*:** Deterministic local face & license-plate blurring/pixelation/masking, low-res/aspect/watermark filtering, and immutable SHA-256 redaction audit receipts prior to pre-training storage.

### Stage 4: Training-Prep, Few-Shot Distillation & Zero-Bottleneck Sharded Export
* **F120 — One-/Few-Shot Visual Exemplar Proposer + BYOM VLM Judge + Interactive Visual Reviewer *(Implemented in V3.0)*:** Click-and-drag 1–5 positive exemplars + negative lookalikes on project images, filter loose proposals with a local/BYOM VLM Judge, toggle Approve/Reject visually on canvas, and export RF-DETR native COCO + YOLO + Label Studio.
* **F121 — Cleanlab-Style Label Noise & Disagreement Auditor *(Implemented in V3.5)*:** Compares existing ground-truth annotations against a teacher/reference model to automatically flag **`missing_gt`** (unlabeled real objects), **`spurious_gt`** (ghost GT boxes), **`class_conflict`** (same box, different label), and **`loose_box`** (boundary shift) ranked by severity for rapid human correction.
* **F122 — Reproducible Multi-Dataset Weighted Mixture Recipes & Slice Distribution Diagnostics *(Implemented in Wave 1)*:** Combines multiple versioned snapshots or folders with explicit sampling weights (e.g. 70% real + 30% synthetic) into one immutable SHA-256 recipe hash, paired with brightness/lighting, aspect-ratio, resolution, and COCO object-size (`small < 32²px`, `medium`, `large`) histograms.
* **F123 — Multimodal SFT Packager & Pre-SFT Hygiene Gate *(Implemented in V3.5 SFT/RLHF Pack)*:** Converts verified annotations, captions, and `reviewed_negative` abstention frames directly from VisionVCS or sample lists into **OpenAI/Qwen-VL Messages**, **ShareGPT**, and **LLaVA** JSONL with `[0..1000]` normalized or pixel coordinates, gated by automated `<image>` token parity, duplicate, token-budget, and train-vs-eval contamination checks.
* **F050 — Sequential Sharded Storage (`WebDataset .tar` / `MDS`) *(Implemented in V3.5)*:** Packs project folders or versioned snapshots into sequential **100 MB–1 GB `.tar` shards** with JSON metadata sidecars and a **Parquet manifest**.
* **F051 — Deterministic Streaming Dataloader *(Implemented in Wave 3)*:** Streams WebDataset `.tar` shards via background ring-buffer prefetching with deterministic seeded shard shuffling and crash-resumable atomic checkpoints (exact next-sample resume with zero duplicates/skips).
* **F052 — High-Speed Metadata & Format Exports *(Implemented in V3.5)*:** Pinned to a snapshot/version ID. Supports `WebDataset .tar`, `Parquet` (`Polars`), `COCO`, `YOLO`, `JSONL`, `CSV` (RFC 4180 formula-injection safe), `SQLite`, and optional `XLSX`.
* **F053 — Curation & Executive ROI Report *(Implemented in V3.5)*:** Auto-generates raw vs. curated counts, % redundancy removed, storage saved (MB/GB), and estimated GPU training hours saved.
* **F080 — Distributed Training & Telemetry Hooks *(Implemented in V3.5)*:** Copy-paste PyTorch WebDataset / FSDP / DeepSpeed DataLoader snippets compatible with BF16/FP8 and FlashAttention, plus `MLflow` / `TensorBoard` logging.

### Stage 5: Post-Training Evaluation, Red-Teaming, Hard-Example Flywheel & Deployment Qualification
* **F130 — Slice-by-Slice Model A vs. Model B Regression Matrix + TIDE Taxonomy *(Implemented in V3.5)*:** Evaluates candidate Model B vs. baseline Model A across automatic and custom metadata slices (`all`, `small_objects`, `medium_objects`, `large_objects`, per-class, and custom tags like `night`/`rain`) reporting ΔPrecision, ΔRecall, ΔF1, and TIDE error breakdown (`Cls`, `Loc`, `Dupe`, `Bkg`, `Miss`) with deterministic `PASS` / `REGRESSION` CI gates.
* **F131 — Temporal Flicker Hard-Example Miner *(Implemented in V3.5)*:** Automatically scans sequential video inference detections to catch "blink-out" frames—where an object is consistently tracked at $t-1$ and $t+1$ (high IoU) but missed or class-flipped at frame $t$—routing those exact high-value failure frames straight into active learning.
* **F132 — Pairwise VLM / Detector Preference Capture (RLHF-V / DPO / KTO / Reward Model) *(Implemented in Wave 1 · Upgraded with Blind A/B, Elo & Bias Audit)*:** Blind randomized Model-A vs. Model-B arena with iterative **Elo ratings**, position-bias / verbosity-bias / Cohen's $\kappa$ inter-annotator agreement auditing, transitivity cycle checks, and direct exporters for **TRL Chat-DPO**, **TRL KTO** (recovering `both_bad` negatives), **Reward-Model**, and VisionOps DPO JSONL.
* **F135 — Verifiable RLVR / GRPO & Best-of-N (`BoN`) Rejection-Sampling Builder *(Implemented in V3.5 SFT/RLHF Pack)*:** Scores $N$ candidate rollouts per image using deterministic verifiable visual rewards (JSON format + greedy IoU F1 + count accuracy − negative-frame hallucination penalty) to emit **Best-of-N SFT**, **GRPO advantage groups**, and **Auto-Mined DPO** pairs in one pass.
* **F133 — FP32 vs. FP16 vs. INT8 Quantization Parity Audit *(Implemented in V3.5)*:** Compares baseline FP32 predictions against quantized ONNX/INT8/TensorRT predictions on a golden calibration set, reporting `mean_iou_drift`, `score_mae`, `recall_delta`, `f1_delta`, worst-diverging frames, and a deterministic `PASS` / `WARN` / `FAIL` deployment gate.
* **F134 — MCP-Native Autonomous Curation & Eval Loop *(Implemented in V3.0 / V3.5)*:** Typed, approval-gated MCP tools (`POST /api/v1/mcp/call`) allowing coding and research agents to run scans, dedup, leakage audits, shard exports, label-noise audits, and regression checks natively in CI or interactive sessions.

---

## 5. VisionOps Studio Implementation Mapping

| Capability Area | Current VisionOps Studio Status | Primary Modules |
| :--- | :--- | :--- |
| Multi-Project Isolation + SQLite WAL 1M+ Catalog + Keyset Pagination | **Implemented (V3.0)** | `storage/catalog.py`, `api/v3_routes.py`, `ScaleExplorerV3.tsx` |
| Virtual S3/MinIO/R2 Zero-Copy Cloud Catalog + Sharded WebP Cache | **Implemented (V3.0)** | `storage/s3.py`, `storage/catalog.py`, `core/media/thumbnails.py` |
| Dataset Split Versioning (`train/val/test`), Snapshots & Pipeline Rollback | **Implemented (V3.0)** | `storage/versioning.py`, `api/v3_versioning_routes.py`, `VersioningHubV3.tsx` |
| Embedding Similarity, Near-Dupe Clusters & Cross-Split Leakage Matrix | **Implemented (V3.0)** | `core/similarity/engine.py`, `SimilarityAndOneShotV3.tsx` |
| One-/Few-Shot Proposer + BYOM VLM Judge + Canvas Box Picker & Reviewer | **Implemented (V3.0)** | `core/autolabel/oneshot_pipeline.py`, `InteractiveBoxStudio.tsx` |
| Content-Addressed Blob Store (`fsck`/GC) + WebDataset `.tar` + Parquet/CSV/SQLite Shards + ROI | **Implemented (V3.5)** | `storage/sharding.py`, `api/v3_frontier_routes.py`, `FrontierLabV3.tsx` |
| Motion-Gated Video Sampler + SemDeDup Cluster-Balanced Coreset Sampler | **Implemented (V3.5)** | `core/curation/frontier.py`, `api/v3_frontier_routes.py` |
| Label-Noise Auditor + Slice Regression Matrix + Temporal Flicker Miner + INT8 Parity Audit | **Implemented (V3.5)** | `core/evaluation/frontier_eval.py`, `FrontierLabV3.tsx` |
| PII Face/Plate Redaction + Weighted Mixtures & Slice Histograms + Blind Elo RLHF Arena (DPO/TRL/KTO/RM) + `vision` CLI | **Implemented (Wave 1 + SFT/RLHF Pack)** | `core/curation/pii_redaction.py`, `core/curation/mixtures.py`, `core/evaluation/preference_arena.py`, `vision_cli.py` |
| Multimodal SFT Packager & Hygiene Gate (`F123`) + Verifiable RLVR / GRPO & Best-of-N Builder (`F135`) | **Implemented (V3.5 SFT/RLHF Pack)** | `core/curation/sft_rlhf.py`, `api/v3_frontier_routes.py`, `SftAndRlvrPanelV3.tsx` |
| Git-Style Dataset VCS (Staging, CAS Commits, Tags, Checkout, Semantic Diff, 3-Way Merge) + Canonical Annotations + Multi-Cam Episodes | **Implemented (Wave 2)** | `storage/vcs.py`, `storage/annotations.py`, `storage/episodes.py`, `api/v3_vcs_routes.py`, `VisionVcsAndEpisodesV3.tsx` |
| Metadata-First Filter (`Polars`) + Async In-RAM Resizer (`aiohttp`/`httpx`) + `FAISS IVF-PQ` + Dual-Pass VL Funnel + Local VLM Recaption/OCR + Crash-Resumable Shard Streamer + `Ray Data` | **Implemented (Wave 3)** | `core/curation/scale_ingest.py`, `core/curation/scale_accelerators.py`, `storage/streaming_and_ray.py`, `api/v3_scale_routes.py`, `ScaleAcceleratorsV3.tsx` |
| V3 MCP Tools & Approval-Gated Copilot Execution | **Implemented (V3.0 / V3.5)** | `mcp/server.py`, `core/agent/copilot.py` |
| Server Authentication, RBAC & Project ACLs (`Phase 3D`) | **Experimental (`experiment` branch)** | Deferred to preserve zero-login local UX |

---

## 6. Proposed CLI Contract

```bash
# Repository & Versioning
vision init ./repo
vision import ./data --format coco --hash blake3
vision status
vision add .
vision commit -m "Initial curated dataset"
vision tag v1.0.0
vision diff v1.0.0 HEAD --json
vision checkout v1.0.0 --output ./training-data

# High-Speed Pre-Training Curation & Deduplication
vision sample-video ./dashcam.mp4 --motion-threshold 0.04 --blur-threshold 25
vision filter ./data --blur-threshold 100 --min-res 256
vision embed --model siglip2-base --batch-size 256 --fp16
vision dedup --index ivf-pq --threshold 0.92 --coreset-clusters 64 --report dedup_report.html

# Deterministic Splits, Mixtures & Fast Sharded Exports
vision split create --seed 42 --ratios 80,10,10 --group episode_id
vision export shards --version v1.0.0 --format webdataset --shard-size 500MB --output ./shards
vision export metadata --version v1.0.0 --format parquet --output ./metadata.parquet
vision export metadata --version v1.0.0 --format csv --output ./metadata.csv
vision export metadata --version v1.0.0 --format sqlite --output ./metadata.db

# Post-Training Audits & Parity Gates
vision audit label-noise --gt gt.json --preds teacher_preds.json
vision eval regression --gt gt.json --baseline model_a.json --candidate model_b.json --slices size,class
vision eval flicker --video-preds tracks.json --out hard_frames.json
vision eval parity --fp32 fp32_preds.json --quantized int8_preds.json --max-iou-drift 0.05

# Integrity, Collaboration & Maintenance
vision branch create experiment
vision switch experiment
vision merge main
vision fsck
vision gc --dry-run
```

---

## 7. Security, Durability & Offline Requirements

* **Local-first safety:** Binds loopback (`127.0.0.1`) by default; optional experimental server mode (`VISIONOPS_AUTH_ENABLED=true`) enforces RBAC (`viewer`, `editor`, `maintainer`, `admin`), TLS guidance, CSRF protection, and project-scoped authorization.
* **Input hardening:** Strict defenses against path traversal, ZIP/image decompression bombs, SQL injection, CSV/XLSX formula injection (`=`, `+`, `-`, `@` prefix escaping), XSS, and unsafe XML/YAML parsing.
* **Zero telemetry / Air-gapped operation:** Installs from a verified local wheelhouse and operates with network completely disabled.

---

## 8. Implementation Phases & Release Gates

| Gate | Scope | Required Verification |
| :--- | :--- | :--- |
| **G0** | Foundation, `BLAKE3`/`BLAKE2b` + `SQLite WAL` + `Polars`/`DuckDB` setup, dependency audit | Offline install from local wheels; zero disallowed dependencies. |
| **G1** | Content-addressed blob store, atomic commits, tags, `fsck`, safe dry-run GC | Crash-injection safety; identical files store 1 blob; byte-exact verification. |
| **G2** | Canonical annotations, metadata schemas, group-aware splits, COCO/YOLO, label-noise audit | Round-trip geometry tests; zero cross-split leakage under grouping. |
| **G3** | Motion-gated video sampling, CPU filters, `SigLIP 2`/`OpenCLIP`, SemDeDup coreset & ANN dedup | Measured throughput (images/sec); duplicate & static-frame reduction report verified. |
| **G4** | `WebDataset .tar` shard packer, streaming dataloader snippet, Parquet/CSV/SQLite exports + ROI | Peak RSS < 1 GB on 100k metadata rows; export row counts match across formats. |
| **G5** | Branching, 3-way merge, FastAPI server, local web UI, virtual S3/cloud mounts, MCP tools | Independent edits merge; conflicting boxes block commit; zero-copy cloud thumbs pass. |
| **G6** | P2 geometry (multi-camera episodes, depth, point clouds), `vLLM`/`Florence-2` re-captioning, PII redaction | Reproducible benchmarks on 10k / 100k / 1M sample targets. |
| **G7** | Post-training slice regression matrix, temporal flicker miner, DPO preference capture, INT8 parity audit | Deterministic CI pass/fail gates verified on synthetic & real golden eval sets. |

---

## 9. Nonfunctional Benchmark Targets

Host baseline: 8 CPU cores, 16 GB RAM, SSD (plus optional single GPU for Stage 3). Always record actual hardware and timings—never invent benchmarks.
* **Ingestion:** Measure MB/s and images/sec using `BLAKE3` vs. `BLAKE2b` vs. `SHA-256`.
* **Analytical Query & Export:** Peak RSS < 1 GB for 100k metadata rows; measure Parquet/CSV export latency via `Polars`/`DuckDB`.
* **Curation & Dedup:** Measure % static video frames skipped, % redundant images removed, embedding throughput (images/sec in BF16), and cluster coreset balance.
* **Storage & Post-Training:** Compare raw unsharded size vs. deduplicated blob store + sequential WebDataset shard throughput, plus FP32 vs. INT8 quantization parity drift on golden sets.
