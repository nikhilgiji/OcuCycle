# OcuCycle Complete Feature & Integrations Examples (`examples/`)

Every script in this folder is **100% self-contained, pure Apache-2.0, zero external API keys**, and runs locally in seconds against a real in-process OcuCycle workspace (`FastAPI` + `SQLite WAL` + `DuckDB` + `VisionVCS`).

Each example also includes the exact **Studio UI**, **CLI (`ocucycle`)**, and **Live Server (`OcuCycle("http://127.0.0.1:8080")`)** equivalents so you can drop the pattern directly into your Solo Workstation or Team GPU Server.

---

## Find Your Example by Feature or Integration

| # | Example Script | Features & Integrations Covered | Run Command |
|---:|---|---|---|
| **01** | [01_workspaces_video_image_pipelines.py](01_workspaces_video_image_pipelines.py) | Isolated Projects · GPU & Drive Doctor (`GET /api/v1/devices?verify=true`) · Image Studio EXIF/Resize/WebP Transforms · Dataset QC · Source-Grouped Split · Safe Two-Phase Atomic Rename | `python examples/01_workspaces_video_image_pipelines.py` |
| **02** | [02_catalog_duckdb_clip_embeddings.py](02_catalog_duckdb_clip_embeddings.py) | Million-Scale SQLite WAL Catalog Scan · Embedded DuckDB Facets & Natural-Language-to-SQL Queries · Auto Brain Quality Scoring (Uniqueness/Hardness/Blur/Brightness) · Text-to-Image Search · PCA/UMAP Embeddings | `python examples/02_catalog_duckdb_clip_embeddings.py` |
| **03** | [03_visionvcs_branching_diff_merge.py](03_visionvcs_branching_diff_merge.py) | Git-for-Datasets (`VisionVCS`): Content-Addressed Blob Store (`fsck`/`gc`), `stage`, `commit`, `branch`, `switch`, Semantic Box `diff`, 3-Way `merge`, Immutable `tag`, `checkout`, and `revert` | `python examples/03_visionvcs_branching_diff_merge.py` |
| **04** | [04_auto_labeling_formats_and_pytorch.py](04_auto_labeling_formats_and_pytorch.py) | Model Registry & Auto-Labeling (`SAM 2`, `Depth Anything V2`, `Grounding DINO`, `RT-DETR`, One-Shot) · Lossless 8-Format Interop (COCO, YOLO, Pascal VOC, CVAT, Cityscapes, TFRecord, OBB, Keypoints, Masks) · `OcuCycleDataset` PyTorch / WebDataset / Lance | `python examples/04_auto_labeling_formats_and_pytorch.py` |
| **05** | [05_model_evaluation_tide_parity_flicker.py](05_model_evaluation_tide_parity_flicker.py) | Model A vs. Model B Evaluation: TIDE Error Diagnostics · Slice Regression Matrix · Label Noise Audit · Temporal Video Flicker Mining · FP32 vs. FP16/INT8 Quantization Parity CI Gate | `python examples/05_model_evaluation_tide_parity_flicker.py` |
| **06** | [06_sft_rlvr_grpo_dpo_pii_redaction.py](06_sft_rlvr_grpo_dpo_pii_redaction.py) | Deterministic PII Face/Plate Redaction + SHA-256 Receipt · Multimodal SFT Packager (Qwen-VL / ShareGPT / LLaVA + Hygiene Gate) · RLVR / GRPO & Best-of-N Rejection Sampling · Blind RLHF / DPO / KTO Arena + Bias Audit | `python examples/06_sft_rlvr_grpo_dpo_pii_redaction.py` |
| **07** | [07_team_review_multicam_training_plugins.py](07_team_review_multicam_training_plugins.py) | Multi-Camera Synchronized Episodes (`±ms` skew + group split) · Maker-Checker Review Queues + Threaded Comments + Cohen's κ · Closed-Loop External Training Dispatch (CLI/Docker/Slurm/Modal/RunPod/K8s/GH Actions) · Sandboxed `@ocucycle_operator` Plugins | `python examples/07_team_review_multicam_training_plugins.py` |
| **08** | [08_spatial3d_lidar_mcap_and_ray_scale.py](08_spatial3d_lidar_mcap_and_ray_scale.py) | 3D Spatial Lab: `.pcd`/`.ply`/`.las` Point Clouds · 3D Cuboids · BEV Projection · MCAP / nuScenes / Waymo Bounded Arrow Ring-Buffer Streaming · Ray Cluster / Multi-Worker Distributed Compute | `python examples/08_spatial3d_lidar_mcap_and_ray_scale.py` |
| **09** | [09_integrations_s3_labelstudio_mlflow_hf_sql_httpfs.py](09_integrations_s3_labelstudio_mlflow_hf_sql_httpfs.py) | **All External Integrations:** Zero-Copy S3/MinIO/R2/Local NAS Mounts · Label Studio Direct Push · MLflow Tracking Push · Hugging Face Datasets Parquet & Hub Push/Pull · SQLite/Postgres SQL Sink · DuckDB `httpfs` Remote Queries · `import-from` Migrators | `python examples/09_integrations_s3_labelstudio_mlflow_hf_sql_httpfs.py` |
| **10** | [10_agent_mcp_byom_and_sdk_parity.py](10_agent_mcp_byom_and_sdk_parity.py) | **OcuCycle Agent, MCP & Python SDK:** Connecting Ollama / vLLM / OpenAI / Gemini (BYOM) · MCP Tool Manifest Discovery · Copilot Natural-Language Plan + Mandatory Human Approval Gate · `OcuCycle`, `AsyncOcuCycle` & Lazy `OcuCycleView` | `python examples/10_agent_mcp_byom_and_sdk_parity.py` |

---

## Production CV Blueprint Notebooks (`notebooks/`)
Looking for full end-to-end **Data Prep → External Training → Post-Training Calibration, SAHI+WBF, Static INT8 PTQ, OCR Deskew/Checksum, VLM Schema Audit, 3D Kalman Tracking & Shadow Mode** cookbooks? See **[notebooks/README.md](../notebooks/README.md)** (`01` through `06`).

## Run All 10 Examples at Once
```bash
for f in examples/[0-9][0-9]_*.py; do python "$f" || exit 1; done
```
