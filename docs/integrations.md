# Integrations Hub, Agent/MCP & Runnable Examples (`v4.1.0`)

Open **Integrations Hub** in the sidebar under **Operations** (or automate via REST API, Python SDK, and CLI) to connect OcuCycle to your entire MLOps, storage, labeling, tracking, and external training stack.

!!! tip "Click-by-Click Studio UI Walkthroughs + Runnable Examples"
    Prefer the Web Studio GUI? Start with [**UI Guide 06 — Team Review, Plugins, Agent & Integrations**](https://github.com/nikhilgiji/OcuCycle/blob/main/examples/gui_walkthroughs/06_team_review_plugins_agent_integrations_ui.md) (or browse all **7 Studio UI Walkthroughs** in [`examples/gui_walkthroughs/`](https://github.com/nikhilgiji/OcuCycle/tree/main/examples/gui_walkthroughs)). Every integration below also has a **100% self-contained runnable Python example** (`from ocucycle...`) in [`examples/`](https://github.com/nikhilgiji/OcuCycle/tree/main/examples) (no external API keys required) plus **6 end-to-end Production CV Blueprint notebooks** in [`notebooks/`](https://github.com/nikhilgiji/OcuCycle/tree/main/notebooks).

---

## 1. Zero-Copy Cloud & NAS Storage Mounts (AWS S3 / MinIO / Cloudflare R2 / GCS / NFS)

Index millions of remote objects without duplicating files onto local disk (`POST /api/v1/v3/cloud/mounts`, `POST /api/v1/v3/cloud/mounts/{id}/scan`):

```python
import httpx

base = "http://127.0.0.1:8080"
# 1. Mount a MinIO / AWS S3 / R2 bucket (or provider="local_bucket" for mounted NFS/NAS)
mount = httpx.post(f"{base}/api/v1/v3/cloud/mounts", json={
    "project_id": "default",
    "alias": "minio_raw",
    "provider": "minio",                # aws_s3 | minio | r2 | gcs | local_bucket
    "bucket": "factory-cameras",
    "prefix": "line_a/2026/",
    "endpoint_url": "http://127.0.0.1:9000",
    "region_name": "us-east-1",
}).json()["mount"]

# 2. Zero-copy streaming scan into OcuCycle's SQLite WAL catalog
scan = httpx.post(f"{base}/api/v1/v3/cloud/mounts/{mount['id']}/scan", json={
    "media_type": "all",
    "prune_deleted": True,
}).json()
```

Or use **Integrations Hub → MinIO / S3** (`POST /api/v1/integrations/s3/list`, `/download`, `/upload`) to download source videos into `input/` or upload curated shards from `output/`. See **[`examples/09_integrations_s3_labelstudio_mlflow_hf_sql_httpfs.py`](https://github.com/nikhilgiji/OcuCycle/blob/main/examples/09_integrations_s3_labelstudio_mlflow_hf_sql_httpfs.py)**.

---

## 2. Label Studio Direct Push & Import

Push SAM 2 polygons or Grounding DINO / RT-DETR bounding-box predictions directly to `/api/projects/{id}/import`, or migrate an existing Label Studio export back into OcuCycle:

```python
from ocucycle.core.integrations.hub import push_to_label_studio

push_to_label_studio(
    base_url="http://localhost:8081",
    project_id=12,
    api_token="YOUR_LABEL_STUDIO_TOKEN",
    tasks=[{"data": {"image": "/data/local-files/?d=frame_001.jpg"}, "predictions": []}],
)
```

```bash
# Migrate an existing Label Studio project back into OcuCycle + VisionVCS
ocucycle import-from label_studio ./exports/ls_tasks.json --project-name "QA Labels"
```

---

## 3. MLflow Tracking Server (REST API 2.0)

Sync any **Live Inference & Metrics** run (parameters, P50/P95 latency, FPS, confidence, total detections) to your MLflow server:

```python
from ocucycle.core.integrations.hub import push_run_to_mlflow

push_run_to_mlflow(
    tracking_uri="http://localhost:5000",
    experiment_name="OcuCycle-Production-Evals",
    run={
        "run_id": "live_001", "model_name": "rt-detr-r50", "every_nth": 5,
        "conf_threshold": 0.35, "mean_latency_ms": 14.2, "p95_latency_ms": 19.8,
        "mean_fps": 70.4, "mean_confidence": 0.89, "total_detections": 412,
    },
)
```

---

## 4. Hugging Face Datasets Hub & Zero-Download DuckDB `httpfs`

Export datasets to Hugging Face Parquet (`POST /api/v1/v3/interop/hf/push`, `/pull`) or query remote `s3://`, `https://`, or local Parquet/CSV/JSONL tables directly using isolated read-only DuckDB `httpfs`:

```bash
# Export VisionVCS HEAD to Hugging Face Parquet
ocucycle export-format --format hf_parquet --out ./exports/hf_dataset

# Query remote or local Parquet without downloading the whole dataset
ocucycle httpfs-query "s3://my-bucket/datasets/train.parquet" --where "blur_score > 25" --limit 50
```

---

## 5. SQL Database Sink (SQLite / PostgreSQL / MySQL)

Export frame manifests, QC findings, and inference predictions to a portable `.sqlite` database or any SQLAlchemy database (`POST /api/v1/sql/export-manifest`):

```python
import httpx

httpx.post("http://127.0.0.1:8080/api/v1/sql/export-manifest", json={
    "run_name": "line_a_qc_v1",
    "connection_url": "",  # Leave blank for portable output/sql_export/metadata.sqlite, or pass postgresql+psycopg://...
    "frame_records": [{"filename": "cam_000.jpg", "width": 1920, "height": 1080, "blur_score": 48.2}],
})
```

---

## 6. Closed-Loop External Training Dispatch (Slurm, Modal, RunPod, SkyPilot, K8s, Docker, GitHub Actions, Webhook)

OcuCycle stays strictly **inference-only**: freeze an immutable VisionVCS tag, dispatch an external training job to your GPU cluster, and auto-ingest resulting predictions back for Model A vs. Model B TIDE & slice evaluation (`POST /api/v1/v3/training/dispatches`):

```python
import httpx

httpx.post("http://127.0.0.1:8080/api/v1/v3/training/dispatches", json={
    "project_id": "default",
    "name": "rfdetr-night-fix-v2",
    "provider": "slurm",       # local_cli | docker | slurm | modal | runpod | skypilot | k8s | github_actions | webhook
    "model_arch": "rf_detr",
    "vcs_ref": "train-release-v1.0",
    "hyperparams": {"epochs": 30, "batch_size": 16, "lr": 1e-4},
})
```

---

## 7. OcuCycle Agent & MCP Server (BYOM: Ollama / vLLM / OpenAI / Gemini)

Connect any local or cloud LLM to OcuCycle's MCP tool catalog (`GET /api/v1/mcp/manifest`), with a **mandatory human approval gate** on all mutating operations:

```python
import httpx

# Plan a multi-step workflow via local Ollama (or provider="local"|"openai"|"gemini")
plan = httpx.post("http://127.0.0.1:8080/api/v1/agent/plan", json={
    "prompt": "Run dataset QC on campus images and check for blurry frames",
    "provider": "ollama",
    "endpoint": "http://127.0.0.1:11434",
    "model": "qwen2.5:14b",
}).json()
```

---

## 8. Complete Runnable Examples Catalog (`examples/` & `notebooks/`)

| Script / Notebook | What It Demonstrates |
|---|---|
| `examples/01_workspaces_video_image_pipelines.py` | Isolated projects, GPU/Drive Doctor (`GET /api/v1/devices?verify=true`), Image Studio EXIF transforms, QC, Split & Safe Batch Rename |
| `examples/02_catalog_duckdb_clip_embeddings.py` | Streaming Catalog scan, Brain Quality Scoring, DuckDB live facets, NL-to-SQL (`"dark images"`), Model A vs. B eval runs |
| `examples/03_visionvcs_branching_diff_merge.py` | Git-for-Datasets: `stage`, `commit`, `branch`, `switch`, semantic box `diff`, `merge`, `tag`, `checkout`, blob `fsck` |
| `examples/04_auto_labeling_formats_and_pytorch.py` | Foundation model registry, Pascal VOC / CVAT / TFRecord / OBB round-trips, Lance export & PyTorch `OcuCycleDataset` |
| `examples/05_model_evaluation_tide_parity_flicker.py` | TIDE error diagnostics, Slice Regression Matrix, Label Noise audit, Temporal Flicker mining, FP32 vs. INT8 parity gate |
| `examples/06_sft_rlvr_grpo_dpo_pii_redaction.py` | Deterministic PII redaction + receipt, OpenAI/Qwen-VL SFT export, RLVR/GRPO rollouts, Blind RLHF Arena & TRL DPO export |
| `examples/07_team_review_multicam_training_plugins.py` | Multi-Cam episodes, Maker-Checker review queues + Cohen's κ, Slurm/external training dispatch & sandboxed `@ocucycle_operator` plugins |
| `examples/08_spatial3d_lidar_mcap_and_ray_scale.py` | Binary `.pcd` parsing, BEV rasterization, MCAP Arrow ring-buffer streaming & Ray / multi-worker distributed compute |
| `examples/09_integrations_s3_labelstudio_mlflow_hf_sql_httpfs.py` | All external integrations: Zero-Copy NAS/S3 mounts, Label Studio, MLflow, SQL sink, HF Parquet, DuckDB `httpfs` & migrators |
| `examples/10_agent_mcp_byom_and_sdk_parity.py` | MCP manifest discovery, BYOM Agent planning + approval gate, Eval Arena, `AsyncOcuCycle` SDK & lazy `OcuCycleView` SQL |
| `notebooks/01` – `notebooks/06` | All 12 Production CV Blueprint engines (Smart Split v2, Calibration, SLA Thresholds, SAHI+WBF, Static INT8 PTQ, OCR, VLM Audit, 3D Kalman, Shadow Mode) |
