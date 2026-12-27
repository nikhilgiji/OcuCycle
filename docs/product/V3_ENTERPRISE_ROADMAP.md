# VisionOps Studio V3.0 — Enterprise Scalability & Governance Roadmap

This roadmap captures the team-scale architectural requirements for evolving VisionOps Studio from a rock-solid single-team V2.0 workspace into a multi-project, large-dataset, authenticated enterprise platform — while strictly preserving the **inference-only (no model training)** core boundary.

---

## Colleague Review Mapping & Gap Analysis

| # | Area | Requirement | Current V2.0 Baseline | Planned V3.0 Architecture |
|---|---|---|---|---|
| **1** | **Project Scalability & Abstraction** | Modular, project-independent architecture isolating configs, resources, datasets, and pipelines while sharing core engines. | Single global workspace (`input/`, `output/`, `var/state/`). | First-class `Project` entity (`projects` table + isolated root namespaces `projects/<slug>/{input,output,artifacts}`), project-scoped configs/presets/jobs, and a Project Switcher in the Studio header. |
| **2** | **Video Studio Scalability** | Large video collections via async processing, background workers, lazy loading, pagination, caching, and on-demand previews. | Durable background worker & streaming upload exist; `/api/v1/sources` returns flat up to 200 entries; full video loaded directly. | Cursor/offset pagination (`?page=&page_size=&q=`) on `/api/v1/sources`, cached `ffprobe` metadata index in SQLite/Postgres, lazy-loaded poster thumbnails (`/api/v1/media/poster`), and on-demand proxy transcode cache for huge 4K/raw clips. |
| **3** | **Image Scalability** | Large image datasets via thumbnails, batch processing, object storage, caching, and lazy loading. | Batch transform jobs & S3 connector exist; Visual Asset Grid renders full-res previews up to 200 items. | Dedicated disk/LRU **thumbnail generator & cache** (`GET /api/v1/media/thumbnail?w=256` with `ETag`/`Cache-Control`), paginated virtualized React grid (`?offset=&limit=`), and direct S3/MinIO virtual dataset browsing without full local copy. |
| **4** | **Dataset Versioning** | Independent versioning for `train` / `val` / `test` splits; track dataset modifications, annotations, and reproducible snapshots. | Deterministic source-grouped split manifests (`dataset_split`) without version lineage. | Content-addressed immutable **Dataset Snapshots** (`dataset_versions` + `split_versions` tables with independent `train@vN`, `val@vM`, `test@vK` pointers, SHA-256 item hashes, annotation diffs, and 1-click snapshot checkout/export). |
| **5** | **Dataset Similarity (FiftyOne-Grade)** | Embedding-based search, exact duplicate detection, near-duplicate detection, and cross-split overlap/leakage analysis. | Basic histogram/color visual search + SHA-256 exact duplicate check + Dataset Doctor leakage warning. | Plug-in **CLIP / DINOv2 / SigLIP embedding indexer** (cached vectors in SQLite/pgvector/FAISS), cosine near-duplicate clustering with adjustable threshold, **cross-split overlap matrix** (`train ↔ val ↔ test` near-dupe leakage audit), and interactive similarity scatter/cluster browser. |
| **6** | **Pipeline Versioning** | Version pipeline definitions, configs, steps, dependencies, and generated artifacts; enable reproducibility, execution tracking, and rollback. | Sequential pipeline runner + versioned presets exist; runs aren't linked to immutable pipeline DAG versions. | Immutable **Pipeline Definition Versions** (`pipeline_definitions` + `pipeline_runs` tables capturing YAML/JSON DAG spec, resolved dependency versions, input dataset snapshot hash, output artifact lineage, run diffing, and 1-click rollback to prior version). |
| **7** | **Server Authentication & RBAC *(Experimental / Deferred)*** | User auth, Role-Based Access Control (RBAC), project-level permissions, API authentication, and secure session management. | Localhost-bound single-user trust model (`127.0.0.1`) with no login or RBAC. | **Moved to Experimental Roadmap (Phase 3D)** — opt-in server auth mode (`VISIONOPS_AUTH_ENABLED=true`, off by default) deferred to a future `experiment` branch milestone so core V3.0 stays zero-friction locally. |
| **8** | **One-/Few-Shot Auto-Labeling (Proposer + VLM Judge)** | High-precision auto-labeling for niche/proprietary objects where text prompts fail, using visual exemplars + VLM verification + clean RF-DETR/YOLO dataset export. | Zero-shot text prompts (Grounding DINO) & automatic SAM 2 polygons without visual-exemplar conditioning or VLM quality filtering. | 3-stage inference-only pipeline: **(1) Visual Exemplar Proposer** (SAM 3 / SAM 3.1 visual exemplar prompting + Object Multiplex video propagation, with SAM 2 + visual embedding fallback), **(2) BYOM Multimodal VLM Judge** (Ollama / vLLM / Qwen-VL / Gemini / OpenAI strict JSON filtering with negative lookalike examples), and **(3) Clean Student Dataset Export** (RF-DETR-ready COCO JSON + YOLO + Label Studio splits for external fine-tuning). |

---

## Feature Deep Dive: One-/Few-Shot Auto-Labeling Pipeline (Area 8)

Designed specifically for niche, proprietary, or visually unusual targets (industrial defects, custom SKUs, specialized hardware) where text-only zero-shot prompts struggle — while strictly preserving VisionOps Studio's **inference-only (no training)** scope:

### Stage 1 — The Proposer (Visual Exemplar Prompting)
- **Model Support:** **SAM 3 / SAM 3.1** visual exemplar prompting (accepting 1–3 cropped reference images or bounding-box exemplars), plus **SAM 2 + Visual Feature Matching** fallback for zero-gated local usage.
- **Recall-First Strategy:** Intentionally runs with a **loose detection/mask confidence threshold** so valid instances are not missed, leaving precision filtering to Stage 2.
- **Video Propagation Bonus:** For video datasets, supports **SAM 3.1 Object Multiplex** tracking to propagate a single one-shot exemplar mask automatically across sequential video frames.

### Stage 2 — The Judge (In-Context Multimodal VLM Verification — BYOM)
- **Model-Agnostic BYOM:** Connects to any multimodal VLM via **Ollama**, **vLLM** (OpenAI-compatible, e.g., Qwen-VL 27B/32B+), **Gemini**, or **OpenAI**.
- **Visual Verification Contract:** Overlays numbered candidate IDs (`#1`, `#2`, `#3`...) onto each frame and sends `[Positive Reference Exemplar(s) + Optional Negative Lookalike(s) + Numbered Candidate Frame]` to the VLM Judge.
- **Strict Structured Filtering:** Prompts the VLM to return strict JSON (`{"valid_ids": [...], "rejected": [{"id": ..., "reason": "..."}]}`), rejecting false positives (e.g., lookalike background objects) and poorly cropped boxes, with full audit logs.

### Stage 3 — Student Handoff (RF-DETR / Edge Detector Export)
- **Inference-Only Scope Preserved:** Rather than training inside VisionOps Studio, exports the VLM-verified clean dataset directly into **RF-DETR's native COCO JSON format** (plus YOLO TXT and Label Studio JSON) with deterministic source-grouped `train/val/test` splits.
- Teams fine-tune lightweight real-time detectors like **RF-DETR** externally on their GPU cluster and bring the resulting `.onnx`/`.pt` weights straight back into **Live Inference & Metrics** and **Conversion Studio**.

### Built-In UX Guardrails & Best Practices
- **Canonical 1–3 Shot Picker:** UI guidance encouraging clear, minimally occluded reference exemplars — allowing 2–3 exemplars when an object looks different across angles (front vs. side).
- **Loose Proposer + Strict Judge Presets:** Default preset pairs a low proposer threshold with strict VLM Judge verification.
- **Negative Lookalike Bank:** Dedicated optional slot for uploading negative examples (*"do not label this"*) injected directly into the VLM Judge prompt to suppress recurring environment false positives.

---

## Recommended Phased Implementation Order (Post-V2.0 Windows Stabilization)

1. **Phase 3A — Million-Scale Foundation & Multi-Project Isolation (Areas 1, 2 & 3) — IMPLEMENTED:**
   - SQLite WAL + mmap high-throughput catalog (`backend/src/visionops/storage/catalog.py`) with PostgreSQL compatibility and composite B-Tree O(log N) keyset cursor pagination (`/api/v1/v3/catalog/assets`).
   - Constant-memory iterative `os.scandir()` streaming directory indexer (`POST /api/v1/v3/catalog/scan`, sync or background worker `catalog.scan`).
   - Content-addressed 2-level sharded WebP thumbnail (`/api/v1/media/thumbnail`), video poster (`/api/v1/media/poster`), and 720p web proxy (`/api/v1/media/proxy`) cache with `ETag`/`304 Not Modified` and bounded LRU disk eviction (`backend/src/visionops/core/media/thumbnails.py`).
   - Cached `ffprobe` video metadata (`/api/v1/v3/videos/probe-cached` and transparent caching inside `/api/v1/videos/probe`).
   - Multi-project workspace isolation (`projects/<slug>/{input,output,artifacts}`) + Project Switcher in the Studio header.
   - Catalog-backed streaming batch worker operations (`catalog.batch_transform`, `catalog.batch_extract`) eliminating HTTP path-array limits for 1M+ item jobs.
   - Windowed virtualized React grid (`frontend/src/components/ScaleExplorerV3.tsx`) keeping `< 40` DOM nodes mounted at 60 FPS.
2. **Phase 3B — Dataset & Pipeline Versioning (Areas 4 & 6) — IMPLEMENTED:**
   - Independent immutable `train@vN`, `val@vM`, and `test@vK` split versioning with streaming catalog ingestion, SQL-native set diffs (`/api/v1/v3/splits/diff`), composite reproducible snapshots, and 1-click JSONL manifest export (`backend/src/visionops/storage/versioning.py`, `backend/src/visionops/api/v3_versioning_routes.py`).
   - Immutable versioned pipeline DAG definitions capturing resolved runtime dependencies (`visionops`, `python`, `torch`, `onnxruntime`, `ffmpeg`), run lineage linked to dataset snapshot hashes, stage/config diffing, and 1-click rollback (`/api/v1/v3/pipelines/{id}/rollback`).
   - React **Versioning Hub (V3)** (`frontend/src/components/VersioningHubV3.tsx`).
3. **Phase 3C — FiftyOne-Grade Embedding Similarity & One-Shot Proposer + VLM Judge (Areas 5 & 8) — IMPLEMENTED:**
   - Chunked float32 vector store (`v3_asset_embeddings`) supporting local DINOv2/CLIP/SigLIP HF models plus built-in 128-dim spatial-chromatic pyramid embedder, background streaming `similarity.index` worker, BLAS cosine nearest-neighbor search, exact SHA-256 + near-duplicate Union-Find clustering, **Cross-Split Data Leakage Matrix (`train ↔ val ↔ test`)**, and 2D PCA scatter projection (`backend/src/visionops/core/similarity/engine.py`).
   - 3-stage inference-only **One-/Few-Shot Visual Exemplar Proposer + BYOM Multimodal VLM Judge** (Ollama / vLLM Qwen-VL / OpenAI / Gemini / Local Visual Margin Judge with negative lookalike rejection) + **RF-DETR Native COCO (`train/`, `valid/`, `test/_annotations.coco.json`) + YOLO + Label Studio Export** (`backend/src/visionops/core/autolabel/oneshot_pipeline.py`, `backend/src/visionops/api/v3_intel_routes.py`).
   - React **Similarity & One-Shot (V3)** UI (`frontend/src/components/SimilarityAndOneShotV3.tsx`).
4. **High-Impact V3 Enhancements — IMPLEMENTED:**
   - **Interactive Canvas Box Picker & Visual Label Reviewer:** Click-and-drag bounding-box picker directly on project images to collect 1–3 positive exemplars and negative lookalikes, plus an interactive per-detection approve/reject review canvas with 1-click re-export to RF-DETR COCO, YOLO, and Label Studio (`POST /api/v1/v3/autolabel/oneshot/export-reviewed`).
   - **Virtual S3 / MinIO Cloud Catalog (Zero-Copy):** Per-project virtual S3/MinIO bucket mounts (`v3_cloud_mounts`), paginated zero-copy object indexing into `v3_media_assets` under `s3:<mount>`, lazy sharded WebP thumbnails without bulk local downloads, and cloud mount controls right inside Scale Explorer (`ScaleExplorerV3.tsx`).
   - **V3 MCP Tools & Copilot Execution:** Full MCP tool registry & direct execution (`POST /api/v1/mcp/call` + Copilot `/api/v1/agent/plan` & `/api/v1/agent/execute`) exposing V3 projects, catalog scanning, keyset querying, duplicate detection, cross-split leakage audits, dataset snapshots, and one-shot auto-labeling to external agents and the in-app Copilot.

---

## Experimental / Deferred Features (`experiment` Branch)

Features intentionally deferred out of core V3.0 so local desktop workflows stay lightweight, zero-login, and rock-solid — ready to be built and pushed later on the `experiment` branch:

- **Phase 3D — Enterprise Server Authentication & RBAC (Area 7 · Experimental):**
  - Opt-in server auth mode (`VISIONOPS_AUTH_ENABLED=true`, disabled by default).
  - Argon2/PBKDF2 local accounts + OIDC/SSO, signed `HttpOnly` sessions, scoped revocable API keys (`vos_...`), RBAC roles (`Admin`, `Maintainer`, `Annotator`, `Viewer`), and per-project membership ACLs.
