# REST API & Unified CLI Technical Reference (`v4.1.0`)

OcuCycle exposes **271 FastAPI REST operations** (live Swagger UI at `http://127.0.0.1:8080/docs`, OpenAPI JSON at `/openapi.json`) and a **45+ command unified CLI** installed as both `ocucycle` and `vision`.

---

## 1. HTTP Conventions, Auth Headers & Status Codes

| Header / Query | Purpose |
| :--- | :--- |
| `Authorization: Bearer <jwt_or_ocu_live_key>` | Required when `OCUCYCLE_AUTH_MODE=local` (browser sessions also use `HttpOnly` cookie) |
| `X-OcuCycle-Project: <project_id_or_slug>` | Scopes request to an isolated project (defaults to `default`; also accepted via `?project_id=...`) |
| `Idempotency-Key: <uuid>` | Deduplicates retried `POST /api/v1/jobs` submissions safely |
| `X-Forwarded-User` *(configurable)* | Trusted identity header when `OCUCYCLE_AUTH_MODE=proxy` |

**Standard Error & Gate Codes:**
- `400 Bad Request` — Path traversal blocked, read-only SQL AST rejected, unsupported format, or invalid payload
- `401 Unauthorized` / `403 Forbidden` — Missing token, insufficient Project RBAC role (`viewer < editor < admin`), or SSRF/private-IP URL blocked
- `409 Conflict` — VisionVCS 3-way merge conflict pending resolution or duplicate slug
- **CLI CI Exit Codes:** `0` = PASS, `2` = Deterministic Quality / Security Gate FAIL (SFT hygiene, quantization parity, slice regression, temporal flicker, or tampered audit log chain), `1` = Runtime/CLI argument error.

---

## 2. Complete REST API Specification (271 Operations)

### A. Health, System, Filesystem Picker & Alembic Migrations
| Method | Endpoint | Description |
| :--- | :--- | :--- |
| `GET` | `/api/v1/health/live` · `/api/v1/health/ready` | Liveness probe and readiness probe (FFmpeg, roots, DB) |
| `GET` | `/api/v1/devices` | Compute devices (NVIDIA CUDA, Apple Silicon MPS, CPU cores) |
| `GET` | `/api/v1/system/migrations` | Current Alembic revision, head revision, and pending migrations |
| `GET` | `/api/v1/system/browse-fs` | Docker-safe root-scoped directory browser |
| `POST` | `/api/v1/system/mkdir` · `/api/v1/system/reveal-path` | Create approved subfolder or reveal path in host OS file manager |
| `POST` | `/api/v1/system/pick-folder` · `/api/v1/system/pick-file` | Local workstation native folder/file picker (disabled in Docker mode) |
| `GET` | `/api/v1/diagnostics/logs/export` | Download structured diagnostic log bundle |
| `GET` | `/docs-portal` | Redirect to built-in interactive Documentation Portal (`/docs-portal/docs.html`) |

### B. Security Posture & Cryptographic Audit Log
| Method | Endpoint | Description |
| :--- | :--- | :--- |
| `GET` | `/api/v1/security/status` | Live guard posture (`weights_only`, PIL pixel cap, SSRF guard, auth mode, audit chain health) |
| `GET` | `/api/v1/security/audit-log` | Query SHA-256 hash-chained append-only audit trail (`?limit=&event_type=&verify=true`) |

### C. Team Accounts, Sessions, API Keys & Project RBAC
| Method | Endpoint | Description |
| :--- | :--- | :--- |
| `GET` | `/api/v1/auth/status` | Auth mode (`off`/`local`/`proxy`), bootstrap state, active user |
| `POST` | `/api/v1/auth/bootstrap` | First-run Global Admin creation |
| `POST` | `/api/v1/auth/login` · `/api/v1/auth/logout` · `GET /api/v1/auth/me` | HS256 JWT cookie/token session lifecycle |
| `GET/POST/PATCH` | `/api/v1/auth/users` · `/api/v1/auth/users/{user_id}` | Admin user provisioning, activation & role management |
| `GET/POST/DELETE` | `/api/v1/auth/api-keys` · `/api/v1/auth/api-keys/{key_id}` | Personal `ocu_live_...` API keys (SHA-256 hashed at rest) |
| `GET/POST/DELETE` | `/api/v1/v3/projects/{project_id}/members[/{user_id}]` | Per-project `admin` / `editor` / `viewer` RBAC membership |

### D. Isolated Projects, Million-Scale Catalog, Cloud Mounts & Cache
| Method | Endpoint | Description |
| :--- | :--- | :--- |
| `GET/POST` | `/api/v1/v3/projects` · `GET/DELETE /api/v1/v3/projects/{project_id}` | Create, inspect, or delete isolated local/NAS projects |
| `PATCH` | `/api/v1/v3/projects/{project_id}/root` | Relocate project root (`move`, `copy_and_switch`, or `switch_empty`) |
| `POST` | `/api/v1/v3/catalog/scan` · `GET /api/v1/v3/catalog/scans[/{scan_id}]` | Streaming WAL media scan with incremental mtime pruning |
| `GET` | `/api/v1/v3/catalog/assets` · `/folders` · `/stats` | O(1) keyset-paginated catalog query (`0.45 ms` @ 1M rows), folder tree & cache stats |
| `POST` | `/api/v1/v3/catalog/cache/evict` | Immediate LRU eviction of sharded WebP thumbnails & 720p proxies |
| `POST` | `/api/v1/v3/catalog/jobs/batch-transform` · `/batch-extract` | O(1) RAM chunked streaming transforms/extraction over filtered slices |
| `POST` | `/api/v1/v3/videos/probe-cached` | Cached FFprobe video metadata lookup |
| `GET/POST/DELETE` | `/api/v1/v3/cloud/mounts[/{mount_id}]` · `POST .../scan` | Zero-copy virtual S3 / MinIO / NAS bucket mounts |
| `GET` | `/api/v1/media/thumbnail` · `/poster` · `/proxy` · `/preview` | ETag-cached sharded WebP thumbnails, video posters & 720p H.264 proxies |

### E. Embedded DuckDB Analytics, NL-to-SQL, Overlays & Brain Quality Scoring
| Method | Endpoint | Description |
| :--- | :--- | :--- |
| `POST` | `/api/v1/v3/analytics/facets` | Live cross-filtering histograms (classes, split, label state, resolution, blur, brightness, box count) |
| `POST` | `/api/v1/v3/analytics/nl-query` | Translate natural language (`"dark rain images with >3 pedestrians and blur < 25"`) to read-only DuckDB SQL |
| `POST` | `/api/v1/v3/analytics/overlays/batch` | Fetch Ground Truth + Model A + Model B boxes/polygons/masks + TP/FP/FN tags for grid/lightbox |
| `GET/POST/DELETE` | `/api/v1/v3/analytics/eval-runs[/{run_id}]` | Versioned per-sample model prediction tables linked by sample ID |
| `POST` | `/api/v1/v3/analytics/eval-runs/diff` · `/seed-demo` | Instant SQL Model A vs. Model B regression diff ("Model B fixed Model A's FNs") |
| `POST` | `/api/v1/v3/analytics/quality/score` | Compute sortable Uniqueness, Representativeness, Hardness, Mistakenness, Blur & Exposure |

### F. Dataset Split Versioning & Pipeline DAG Versioning
| Method | Endpoint | Description |
| :--- | :--- | :--- |
| `GET/POST` | `/api/v1/v3/datasets` · `GET /api/v1/v3/datasets/{dataset_id}` | Versioned dataset registry |
| `GET/POST` | `/api/v1/v3/datasets/{dataset_id}/splits` · `POST .../partition` | Independent Train / Val / Test split versions & anti-leakage partitioning |
| `GET` | `/api/v1/v3/splits/{split_version_id}/items` · `/api/v1/v3/splits/diff` | Inspect split membership & exact SQL set diff between split versions |
| `GET/POST` | `/api/v1/v3/datasets/{dataset_id}/snapshots` · `POST /api/v1/v3/snapshots/{id}/export` | Immutable composite Train+Val+Test release snapshots & materialized exports |
| `GET/POST` | `/api/v1/v3/pipelines` · `GET .../versions` · `/versions/diff` · `POST .../rollback` · `GET .../runs` · `POST .../execute` | Immutable Pipeline DAG versioning, config diff, 1-click rollback & tracked execution |

### G. Git-Style VisionVCS & Multi-Camera Synchronized Episodes
| Method | Endpoint | Description |
| :--- | :--- | :--- |
| `GET` | `/api/v1/v3/vcs/status` · `/log` | Active branch/HEAD, staged deltas & commit DAG history |
| `POST` | `/api/v1/v3/vcs/stage-dir` · `/stage-samples` · `/unstage` · `/ontology` | Content-addressed staging & canonical ontology registration |
| `POST/GET` | `/api/v1/v3/vcs/annotations/import-coco` · `/export-coco` | Lossless COCO JSON round-trip import/export into canonical annotations |
| `POST` | `/api/v1/v3/vcs/commit` · `/checkout` · `/revert` · `/reset` | Atomic CAS commit, workspace checkout, safe inverse revert & audited reset |
| `GET/POST/DELETE` | `/api/v1/v3/vcs/branches` · `/branches/switch` · `/branches/{branch_name:path}` | Dataset branching & switching |
| `GET/POST` | `/api/v1/v3/vcs/tags` | Immutable release tags (`v1.0.0`, `prod-2026-q4`) |
| `POST` | `/api/v1/v3/vcs/diff` · `/merge` · `GET/POST /conflicts[/resolve]` | Hungarian IoU semantic diff (distinguishes unlabeled vs. explicit empty) & 3-way conflict resolution |
| `GET/POST/DELETE` | `/api/v1/v3/episodes[/{episode_id}]` · `POST /episodes/split` · `POST .../stage-vcs` | Multi-camera synchronized episodes, ±ms skew alignment & zero-leakage episode splits |

### H. 8-Format Lossless Interop, Multimodal Lance, DuckDB `httpfs` & HF Hub
| Method | Endpoint | Description |
| :--- | :--- | :--- |
| `GET` | `/api/v1/v3/interop/formats` | Supported canonical formats (`pascal_voc`, `cvat`, `cityscapes`, `tfrecord`, `obb`, `keypoints`, `semantic_masks`, `hf_parquet`) |
| `POST` | `/api/v1/v3/interop/export` · `/import` | Round-trip tested canonical annotation export/import across all 8 formats |
| `POST` | `/api/v1/v3/interop/lance/export` | Unified multimodal Lance / Arrow Parquet bundle (media + vectors + annotations + quality) |
| `POST` | `/api/v1/v3/interop/httpfs/query` | Read-only DuckDB `httpfs` query over remote `s3://`, `r2://`, `gcs://`, `https://` Parquet/CSV/JSONL URIs |
| `POST` | `/api/v1/v3/interop/hf/push` · `/hf/pull` | Push/pull datasets directly to/from Hugging Face Datasets Hub |

### I. Visual Embeddings, 1M Scatter, Text/Patch Search, Lasso & One-Shot VLM
| Method | Endpoint | Description |
| :--- | :--- | :--- |
| `GET` | `/api/v1/v3/similarity/backends` · `/index-status` | Available embedders (CLIP/SigLIP/DINOv2/Spatial) & FAISS/HNSW disk index status |
| `POST` | `/api/v1/v3/similarity/index` · `/search` · `/duplicates` · `/leakage` | Index embeddings, kNN image search, near-duplicate clusters & cross-split leakage matrix |
| `GET` | `/api/v1/v3/similarity/scatter` | 2D PCA / UMAP / t-SNE projection coordinates for GPU Canvas/WebGL 1M-point explorer |
| `POST` | `/api/v1/v3/similarity/text-search` · `/patch-search` · `/lasso-action` | Zero-shot CLIP/SigLIP text search, object-crop similarity & freehand lasso → tag/branch/export |
| `GET/POST` | `/api/v1/v3/autolabel/oneshot/capabilities` · `/run` · `/export-reviewed` | 3-stage SAM Visual Exemplar Proposer → BYOM VLM Judge → RF-DETR/YOLO COCO export |

### J. Curation, WebDataset Shards, PII Redaction, SFT, RLHF/GRPO & Scale Accelerators
| Method | Endpoint | Description |
| :--- | :--- | :--- |
| `POST/GET` | `/api/v1/v3/frontier/blobs/ingest` · `/fsck` · `/gc` | Content-addressed blob store ingestion, checksum verification & mark-and-sweep GC |
| `POST` | `/api/v1/v3/frontier/shards/export` | Pack sequential WebDataset `.tar` shards + Parquet/SQLite/CSV manifests |
| `POST` | `/api/v1/v3/frontier/curation/motion-keyframes` · `/semdedup-coreset` · `/pii-redact` | Motion-gated keyframes (`F114`), SemDeDup coresets (`F115`), PII face/plate redaction + SHA-256 receipt (`F116`) |
| `GET/POST` | `/api/v1/v3/frontier/mixtures` · `/mixtures/compose` · `/curation/slice-histograms` | Weighted multi-dataset mixtures & lighting/aspect/resolution/box-size histograms (`F122`) |
| `POST` | `/api/v1/v3/frontier/eval/label-noise` · `/slice-regression` · `/temporal-flicker` · `/quantization-parity` | 4 post-training CI audit gates (`F121`, `F130`, `F131`, `F133`) |
| `GET/POST/DELETE` | `/api/v1/v3/frontier/arena/preferences[/{id}]` · `/audit` · `/export-dpo` | Blind Elo RLHF-V Arena, rater bias / Cohen's κ audit & TRL DPO/KTO/RM JSONL export (`F132`) |
| `POST` | `/api/v1/v3/frontier/sft/export` · `/sft/validate` · `/rlvr/grpo-build` | Multimodal SFT packager + tag-hygiene gate (`F123`) & verifiable RLVR / GRPO + Best-of-N builder (`F135`) |
| `GET/POST` | `/api/v1/v3/scale/accelerators` · `/metadata-filter` · `/async-ingest` · `/ann-dedup` · `/vl-funnel` · `/recaption-ocr` · `/stream-probe` · `/distributed-hash` · `/benchmark` | Polars pre-filter, async resizer, FAISS IVF-PQ, VL funnel, local VLM recaption/OCR, streamer probe & hardware benchmark |

### K. Team Review Queues, External Training Loop & Sandboxed Plugins
| Method | Endpoint | Description |
| :--- | :--- | :--- |
| `POST` | `/api/v1/v3/multicam/extract-sync-hard-frame` | Synchronized multi-camera hard-frame extraction with ±ms skew report |
| `GET/POST/PATCH` | `/api/v1/v3/review/queue` · `/enqueue` · `/items/{id}` · `/undo` · `/redo` | Maker-Checker state machine (`unlabeled → auto_labeled → needs_review → approved / changes_requested`) + undo/redo |
| `GET/POST/PATCH` | `/api/v1/v3/review/items/{id}/comments` · `/comments/{cid}/resolve` | Threaded sample/box review comments |
| `POST/GET` | `/api/v1/v3/review/items/{id}/judgments` · `/review/consensus` | Multi-reviewer judgments & Cohen's κ inter-annotator consensus |
| `GET/POST` | `/api/v1/v3/training/providers` · `/dispatches` · `.../ingest-predictions` | Dispatch external training (CLI, Docker, Slurm, Modal, RunPod, SkyPilot, K8s, GH Actions) & ingest evaluated predictions |
| `GET/POST` | `/api/v1/v3/plugins` · `/plugins/{operator_name}/run` | Discover `@ocucycle_operator` JSON schemas & execute in sandboxed subprocess |

### L. Experimental 3D Spatial, MCAP Ring Buffer, Ray Compute & Onboarding
| Method | Endpoint | Description |
| :--- | :--- | :--- |
| `POST` | `/api/v1/v3/spatial3d/upload-pointcloud` · `/parse` · `/demo-scene` | Parse `.pcd`, `.ply`, `.las` LiDAR clouds, 3D oriented cuboids, camera frustums & BEV projection |
| `POST/GET` | `/api/v1/v3/spatial3d/mcap/ingest` · `/stream/{id}/status` · `/frame/{idx}` | MCAP / ROS2 / nuScenes / Waymo binary sensor chunk ring-buffer streaming |
| `GET/POST` | `/api/v1/v3/distributed/status` · `/distributed/dispatch` | Ray Cluster or local multi-core partitioned distributed pre-training jobs |
| `GET/POST` | `/api/v1/v3/onboarding/migrators` · `/demo` · `/import-from` | 60-second demo bootstrapper & Zip-Slip-guarded FiftyOne/Roboflow/Label Studio/CVAT migrators |

### M. Core Media Studios, AI Foundation Studios, Evaluation, Conversion, Agent & Integrations
| Method | Endpoint | Description |
| :--- | :--- | :--- |
| `GET/POST` | `/api/v1/roots` · `/sources` · `/images` · `/videos/uploads` · `/images/uploads` · `/videos/probe` · `/preview/names` | Root listing, streaming media uploads, FFprobe & naming preview |
| `POST` | `/api/v1/jobs` · `GET /jobs[/{id}]` · `POST .../cancel\|retry` · `GET .../artifacts` · `.../files/{path}` | Durable background job lifecycle (`video.extract`, `image.transform`, batch jobs) |
| `POST` | `/api/v1/videos/extract-hard-frame` · `/images/tile` · `/images/augment` · `/datasets/split` · `/datasets/qc` · `/datasets/doctor` · `/datasets/query` · `/search/similar[/export]` · `/pipelines/run` · `/files/rename/preview\|execute` | Video compare hard frames, tiling/aug, source-grouped splits, Blur QC, Dataset Doctor, similarity export, 4-stage pipelines & atomic rename |
| `GET/POST` | `/api/v1/models` · `/segmentation/predict` · `/exports/label-studio` · `/depth/models` · `/depth/predict` · `/detection/models` · `/detection/predict` · `/exports/boxes` | SAM 2 / SAM 3 / DINOv3+SAM 2, Depth Anything V2 (Relative & Metric), Grounding DINO / RT-DETR + COCO/YOLO/LS export |
| `GET/POST` | `/api/v1/inference/models` · `/models/upload` · `/configs/upload` · `/run` · `/runs` · `/runs/{id}/export` | Live video inference across 7 vision tasks + Plotly telemetry HTML/CSV/JSON export |
| `POST` | `/api/v1/evaluation/tide` · `/auto-optimize` · `/segmentation` · `/depth` · `/classification` | TIDE + Safe Deterministic RSI, Segmentation mIoU/Dice, Depth AbsRel/RMSE/SILog/δ1–3, Classification Top-1/5 & Confusion Matrix |
| `GET/POST` | `/api/v1/conversion/capabilities` · `/conversion/convert` | Model export compatibility matrix + ONNX / TorchScript / CoreML / TFLite / TensorRT plan + ORT parity check |
| `GET/POST/DELETE` | `/api/v1/presets[/{id}]` · `/api/v1/mcp/manifest` · `/mcp/call` · `/agent/test-connection` · `/agent/plan` · `/agent/execute` · `/advisors/eval-arena` · `/model-recommend` · `/active-learning/prioritize` | Presets, MCP tool server, 5-provider BYOM Agent with mandatory human approval gate, Eval Arena & Active Learning |
| `POST` | `/api/v1/integrations/s3/list\|download\|upload` · `/label-studio/push` · `/mlflow/push` · `/sql/export-manifest` | S3/MinIO, Label Studio push, MLflow sync & SQL database manifest export |

### N. Production CV Blueprint Lab (12 Inference-Only SOTA Engines)
| Method | Endpoint | Description |
| :--- | :--- | :--- |
| `POST` | `/api/v1/v3/blueprint/smart-split` · `/long-tail-weights` | Smart Splitting v2 (fixed counts, entity/geo/template grouping, iterative multi-label, `0%` leakage) & Cui/Temperature `WeightedRandomSampler` weights |
| `GET/POST/DELETE` | `/api/v1/v3/blueprint/golden-slices[/{name}]` · `/golden-slices/evaluate` | Persistent named Golden Evaluation Slices & deterministic CI regression gate (`exit_code` `0` vs `2`) |
| `POST` | `/api/v1/v3/blueprint/calibration/temperature-scale` · `/multilabel-thresholds` · `/detection/per-class-nms` | Temperature Scaling (ECE/Brier/15-bin reliability), exact $O(N \log N)$ multi-label SLA thresholds & per-class detection NMS/conf tuning |
| `POST` | `/api/v1/v3/blueprint/detection/sahi-merge` · `/image/stitch-weighted` · `/image/box-augment` | SAHI+WBF cross-tile box fusion, 2D Hann raised-cosine feather stitching & Mosaic-4/MixUp/Copy-Paste/angle-safe OBB rotation |
| `POST` | `/api/v1/v3/blueprint/segmentation/postprocess-mask` · `/evaluation/panoptic` · `/conversion/static-mixed-ptq` | Morphological mask cleanup + polygons, Kirillov Panoptic Quality (`PQ = SQ × RQ`) & Static INT8 mixed-precision ONNX PTQ (FP32 head protection) |
| `POST` | `/api/v1/v3/blueprint/ocr/validate` · `/evaluate` · `/deskew` · `/synthetic-crops` | Perspective/auto-skew deskew + CLAHE, ISO 3779 VIN / IBAN / Luhn / Regex / Lexicon confusable repair & CER/WER |
| `POST` | `/api/v1/v3/blueprint/vlm/audit-json-counts` · `/vlm/export-ptq-calibration` | Strict JSON-Schema + GT-box count-offload hallucination audit & farthest-point 64–128 VLM PTQ calibration pack |
| `POST` | `/api/v1/v3/blueprint/spatial3d/verify-calibration` · `/track-audit` · `/shadow/evaluate` | Camera-LiDAR calibration gate (`det(R)=+1`), 6-DOF 3D Kalman+Hungarian tracker & Shadow Mode PSI drift → Maker-Checker Review Queue |

---

## 3. Unified CLI Technical Reference (`ocucycle` / `vision`)

Both `ocucycle` and `vision` invoke the exact same CLI entry point (`visionops.vision_cli:main`). Global options precede any subcommand:

```bash
ocucycle [--project SLUG] [--input-root DIR] [--output-root DIR] [--state-dir DIR] <subcommand> [options]
```

| Domain | Commands & Key Flags |
| :--- | :--- |
| **Onboarding** | `demo [--slug --num-images --no-video --overwrite]` · `import-from {fiftyone\|roboflow\|label_studio\|cvat} PATH [--project-name --subdir]` |
| **Workspace & Catalog** | `status` · `projects list\|create NAME` · `scan [--root output\|input --media-type all\|image\|video --dir]` |
| **DuckDB Analytics** | `query "EXPR" [--root --sort --limit]` · `score-quality [--root --max-samples]` · `text-search "PROMPT" [--embedder --top-k]` |
| **Git VisionVCS** | `add [PATH] [--split --prefix --algo]` · `commit -m MSG [--author]` · `log [--ref --limit]` · `tag [NAME --ref -m]` · `diff [FROM] [TO] [--iou 0.50]` · `checkout REF [-o DIR --mode full\|metadata_only\|split --split]` · `branch list\|create\|delete` · `switch NAME` · `merge REF` · `revert REF` · `reset REF --mode soft\|mixed\|hard` |
| **Multi-Cam Episodes** | `episodes list` · `episodes create SPEC.json` · `episodes split [--seed 42 --train 0.7 --val 0.2 --test 0.1]` |
| **Format Interop & Lance** | `export-format --format FMT --out DIR [--split]` · `import-format --format FMT --source PATH` · `lance-export --out DIR [--include-bytes]` · `httpfs-query URI [--where SQL --limit 50]` |
| **Blobs, Shards & Curation** | `blobs ingest [--algo auto\|blake3\|blake2b\|sha256]` · `fsck` · `gc [--apply]` · `export shards -o DIR [--shard-size-mb 100]` · `sample-video VIDEO -o DIR` · `redact IN_DIR -o OUT_DIR [--style gaussian_blur\|pixelate\|solid_black]` · `dedup [--threshold 0.96 --target-size 100]` · `histograms [--annotations FILE]` |
| **Post-Training (SFT/RLHF/RLVR)** | `sft export [--from-vcs HEAD \| --samples JSON] -o OUT --format openai_messages\|sharegpt\|llava` · `sft validate JSONL [--eval-jsonl --max-tokens 4096]` *(CI gate)* · `rlvr build ROLLOUTS.json -o OUT` · `arena export -o OUT --format visionops_dpo\|trl_dpo\|kto\|reward_model` · `arena audit` |
| **CI Evaluation Gates** | `audit label-noise ...` · `eval regression ...` · `eval flicker ...` · `eval parity --fp32 A --quantized B [--gt GT --max-iou-drift 0.08 --min-match-rate 0.90]` *(exits `0` or `2`)* |
| **Scale & Distributed** | `accelerators` · `filter-meta ARCHIVE [-o DIR]` · `vl-funnel [--prompt --drop-ratio 0.7]` · `recaption [--vlm-url]` · `stream-probe SHARDS_DIR` · `dist-hash DIR [--workers 4]` · `cluster status\|dispatch [--op hash_dedup\|quality_score\|shard_plan --ray-address]` · `benchmark [--profile quick\|standard -o JSON -m MD]` |
| **Plugins, DB, Cache & Security** | `plugin list` · `plugin run NAME [--params '{}']` · `db status\|upgrade\|downgrade REV` · `cache status` · `cache evict [--max-gb N \| --clear]` · `security audit-log [--limit --event-type]` · `security verify-audit` *(exits `0` or `2`)* |

### Auxiliary Entry Points
- `ocucycle-server api` / `ocucycle-server worker` — Direct FastAPI server or durable worker runner
- `ocucycle-download-models --only all|sam2|sam3|dinov3|depth|depth-metric|grounding-dino|rtdetr [--checksums SHA256SUMS]` — Foundation model weight downloader with SHA-256 checksum enforcement
