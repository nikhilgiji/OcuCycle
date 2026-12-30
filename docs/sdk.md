# Python SDK Reference (`v4.1.0`)

The `ocucycle` top-level Python package exports four developer surfaces designed for headless automation, notebook exploration, training-loop handoff, and sandboxed custom plugins:

```python
from ocucycle import (
    __version__,          # "4.1.0"
    OcuCycle,             # Synchronous REST HTTP client (alias: OcuCycleClient)
    AsyncOcuCycle,        # Asynchronous REST HTTP client (alias: AsyncOcuCycleClient)
    JobHandle,            # Durable job poll/wait/cancel handle
    AsyncJobHandle,       # Async durable job handle
    OcuCycleDataset,      # Local/VCS dataset wrapper -> PyTorch / HF / WebDataset / Jupyter
    OcuCycleSample,       # Single multimodal sample with PIL loader & SVG notebook preview
    JupyterPreviewHTML,   # Self-contained _repr_html_() preview object
    OcuCycleView,         # Immutable lazy DuckDB/Arrow query view
    ocucycle_operator,    # Decorator for sandboxed Python-only UI/CLI/MCP plugins
    OperatorContext,      # Root-scoped workspace context passed into plugin subprocesses
    PluginRegistry,       # Subprocess plugin discovery & execution engine
    Settings,             # Pydantic-settings workspace configuration
    create_app,           # FastAPI ASGI application factory
)
```

---

## 1. Synchronous & Asynchronous REST Clients (`OcuCycle` / `AsyncOcuCycle`)

Requires only `httpx` — zero PyTorch, OpenCV, or heavy ML imports needed on client machines or CI runners.

### Initialization & Authentication

```python
from ocucycle import OcuCycle

# Explicit connection (local workstation or remote Team Server with Personal API Key)
client = OcuCycle(
    base_url="http://127.0.0.1:8080",
    api_key="ocu_live_...",         # Sends Authorization: Bearer ocu_live_...
    project_id="default",           # Sends X-OcuCycle-Project: default
    timeout=30.0,
)

# Or read OCUCYCLE_BASE_URL, OCUCYCLE_API_KEY, OCUCYCLE_PROJECT_ID from environment
client = OcuCycle.from_env()
```

### Client Namespaces & Exact Method Signatures

| Namespace | Method | Signature & Return Type |
| :--- | :--- | :--- |
| **Root** | `health()` | `() -> dict` (`GET /api/v1/health/ready`) |
| **Root** | `_request(method, path, **kwargs)` | Direct authenticated JSON request to any of the 271 REST operations |
| **`.video`** | `list_sources(root_alias="input", relative_dir="")` | `-> list[dict]` |
| **`.video`** | `probe(relative_path, root_alias="input")` | `-> dict` (FPS, resolution, codec, duration) |
| **`.video`** | `extract_frames(source_paths, output_relative_dir, *, mode="every_nth", every_nth=10, target_fps=2.0, prefix="", image_format="jpg", input_root_alias="input", output_root_alias="output", idempotency_key=None)` | `-> JobHandle` |
| **`.images`** | `transform(source_paths, output_relative_dir, *, resize_mode="none", width=None, height=None, rotate_deg=0, color_mode="keep", output_format="jpg", input_root_alias="output", output_root_alias="output")` | `-> JobHandle` |
| **`.datasets`** | `split(relative_paths, output_relative_dir, *, input_root_alias="output", train_ratio=0.7, val_ratio=0.2, test_ratio=0.1, seed=42, group_by_source=True)` | `-> dict` |
| **`.datasets`** | `qc(relative_paths, *, input_root_alias="output", blur_threshold=15.0, save_report_dir=None)` | `-> dict` |
| **`.jobs`** | `list(limit=50)` / `get(job_id)` / `cancel(job_id)` / `retry(job_id)` | `-> list[dict] \| dict` |
| **`.integrations`** | `s3_list(...)` / `s3_download(...)` / `s3_upload(...)` | MinIO / AWS S3 / Cloudflare R2 transfers |
| **`.integrations`** | `push_label_studio(*, base_url, api_token, project_id, predictions_relative_path=None, tasks=None)` | Push polygon/box pre-labels |
| **`.integrations`** | `push_mlflow(*, tracking_uri, run_id, experiment_name="OcuCycle")` | Sync Live Inference metrics to MLflow |
| **`.integrations`** | `export_sql(*, run_name, output_relative_dir="sql_export", connection_url=None, frame_records=None)` | Export manifest tables to SQLite/Postgres/MySQL |

### End-to-End Durable Job & REST Automation Example

```python
from ocucycle import OcuCycle

with OcuCycle("http://127.0.0.1:8080", api_key="ocu_live_...", project_id="street-v4") as client:
    sources = client.video.list_sources()
    job = client.video.extract_frames(
        source_paths=[sources[0]["relative_path"]],
        output_relative_dir="extracted_2fps",
        mode="fps",
        target_fps=2.0,
        image_format="webp",
    )
    # Blocks cleanly until worker finishes; raises RuntimeError on failed job
    result = job.wait(poll_interval=0.5, timeout=600.0)
    print("Completed:", result["id"], result["status"])

    # Call any V3/V4 endpoint directly with automatic auth & project scoping
    facets = client._request(
        "POST",
        "/api/v1/v3/analytics/facets",
        json={"nl_or_sql": "dark images with blur < 25", "sort_by": "hardness_desc", "limit": 50},
    )
    print("Matched hard dark frames:", facets["total_matched"])
```

### Async Client (`AsyncOcuCycle`)

```python
import asyncio
from ocucycle import AsyncOcuCycle

async def main() -> None:
    async with AsyncOcuCycle("http://127.0.0.1:8080", api_key="ocu_live_...") as client:
        print(await client.health())
        videos = await client.video.list_sources()
        handle = await client.video.extract_frames([videos[0]["relative_path"]], "async_frames", every_nth=15)
        done = await handle.wait(poll_interval=0.5)
        print("Async job done:", done["status"])

asyncio.run(main())
```

---

## 2. Training & Notebook Dataset Wrapper (`OcuCycleDataset`)

`OcuCycleDataset` reads directly from a local project's **VisionVCS commit/branch/tag** (with automatic fallback to indexed `MediaCatalog` rows) — **zero running server or daemon required**. It bridges curated OcuCycle snapshots into PyTorch, Hugging Face `datasets`, PyArrow, deterministic WebDataset `.tar` shards, and interactive Jupyter/Colab widgets.

### Loading & Filtering

```python
from ocucycle import OcuCycleDataset

ds = OcuCycleDataset.from_local(
    state_dir="./var/state",
    output_root="./data/output",
    input_root="./data/input",
    project_id="ocucycle-demo",
    vcs_ref="fix/night-pedestrians",   # Any branch, tag (v1.0.0), commit hash, or HEAD
    split=None,                        # Optional: "train", "val", or "test"
)

print(ds.summary())
# {'name': 'OcuCycle 60s Starter Demo', 'project_id': '...', 'vcs_ref': 'fix/night-pedestrians',
#  'num_samples': 24, 'splits': {'train': 16, 'val': 5, 'test': 3}, 'total_annotations': 54, ...}

train_ds = ds.select_split("train")
ped_only = train_ds.filter(lambda s: any((a.get("class_name") or a.get("label")) == "pedestrian" for a in s.annotations))
```

### Framework Conversions

#### PyTorch `Dataset` & `DataLoader`
Yields `(image_tensor_CHW_float32, target_dict)` tuples where `target_dict` contains `sample_id`, `split`, `boxes` (`FloatTensor[N, 4]` in `xyxy`), `labels` (`Int64Tensor[N]`), and `label_names`:

```python
loader = train_ds.to_pytorch_dataloader(
    batch_size=8,
    shuffle=True,
    num_workers=4,
    transform=None,        # Optional torchvision/albumentations callable receiving PIL.Image
    return_tensor=True,
)
for images, targets in loader:
    print(len(images), targets[0]["boxes"].shape, targets[0]["label_names"])
    break
```

#### Hugging Face `datasets.Dataset` & PyArrow `Table`
```python
arrow_table = train_ds.to_arrow_table(include_images=False)
hf_dataset = train_ds.to_huggingface_dataset(include_images=True)   # Falls back cleanly to pa.Table if datasets not installed
```

#### Deterministic WebDataset `.tar` Shards + Crash-Resumable Streamer
```python
bundle = train_ds.to_webdataset(
    output_dir="./data/output/wds_train_v4",
    shard_max_mb=100.0,
    deduplicate_exact=True,
    split_name="train",
)
streamer = bundle["streamer"]   # DeterministicShardStreamer ready for streaming epochs
for rec in streamer.iter_samples(epoch=0, max_samples=100):
    print(rec["key"], len(rec["image_bytes"]))
```

#### Interactive Jupyter & Google Colab Widgets
Both `OcuCycleDataset` and `OcuCycleSample` implement `_repr_html_()` using embedded JPEG thumbnails + crisp vector SVG bounding boxes — zero external JS bundles or Jupyter server extensions required:

```python
# In a notebook cell: renders interactive split filter pills + Toggle Boxes button
ds.show_grid(limit=16, split=None, show_boxes=True)

# Inspect a single sample with SVG box overlays & class pills
ds[0]
```

---

## 3. Composable Lazy DuckDB Views (`OcuCycleView`)

`OcuCycleView` provides FiftyOne-style immutable view chaining compiled directly into **read-only parameterized DuckDB SQL** with zero-copy PyArrow materialization:

```python
from ocucycle import OcuCycleView, Settings
from visionops.core.analytics.duckdb_engine import CatalogAnalyticsEngine

cfg = Settings()
analytics = CatalogAnalyticsEngine(cfg)

view = (
    OcuCycleView.from_catalog(analytics, project_id="ocucycle-demo", root_alias="output")
    .match("dark images with blur < 25")                # Natural language OR raw read-only SQL WHERE
    .filter_labels(class_name="pedestrian", min_boxes=1, error_type="FN")
    .sort_by("hardness", desc=True)
    .limit(50)
)

# Inspect the compiled, AST-validated read-only WHERE clause
print(view.to_sql())

# Materialize as dict (with live facet histograms) or zero-copy PyArrow Table
slice_result = view.execute()
arrow_tbl = view.to_arrow()

# Switch view mode to crop-level bounding-box patches or video frames
patch_table = view.to_patches().to_arrow()
frame_slice = view.to_frames().execute()
```

**Supported `.sort_by(...)` keys:** `mtime`, `id`, `size`, `name`, `uniqueness`, `representativeness`, `hardness`, `mistakenness`, `blur`, `brightness`, `fp`, `fn`, `box_count`.

---

## 4. Declarative Python-Only Plugin SDK (`@ocucycle_operator`)

Drop any `.py` file into `plugins/` decorated with `@ocucycle_operator` and a Pydantic `BaseModel` parameter schema. OcuCycle automatically generates:
1. A native React UI parameter form in **Operations → Plugins & Operators** (zero React/Node bundling required)
2. A CLI invocation (`ocucycle plugin run <name> --params '{...}'`)
3. A dynamic MCP Agent tool (`plugin.<name>`)
4. Execution inside an **isolated child Python subprocess** with stripped environment secrets (no `HF_TOKEN`, `JWT_SECRET`, AWS keys, or DB passwords inherited), wall-clock timeout (`5–300 s`), and root-scoped `OperatorContext`.

```python
# plugins/aspect_ratio_auditor.py
from pydantic import BaseModel, Field
from ocucycle import OperatorContext, ocucycle_operator

class AspectParams(BaseModel):
    max_ratio: float = Field(default=3.0, ge=1.0, le=20.0, description="Flag images wider/taller than this ratio")
    limit: int = Field(default=500, ge=1, le=50000)

@ocucycle_operator(
    name="aspect_ratio_auditor",
    title="Extreme Aspect-Ratio Auditor",
    description="Flags panoramic or malformed crop images exceeding max_ratio.",
    category="quality",
    params_model=AspectParams,
    requires_approval=False,
    version="1.0.0",
)
def audit_aspect_ratios(ctx: OperatorContext, params: AspectParams) -> dict:
    from PIL import Image

    flagged = []
    for img_path in sorted(ctx.output_root.rglob("*.jpg"))[: params.limit]:
        with Image.open(img_path) as im:
            ratio = max(im.width / max(1, im.height), im.height / max(1, im.width))
            if ratio > params.max_ratio:
                flagged.append({"path": str(img_path.relative_to(ctx.output_root)), "ratio": round(ratio, 2)})
    return {"project_id": ctx.project_id, "flagged_count": len(flagged), "flagged": flagged[:50]}
```

Programmatic discovery & sandboxed execution:
```python
from pathlib import Path
from ocucycle import PluginRegistry

registry = PluginRegistry(timeout_seconds=30)
print([op["name"] for op in registry.discover()])
out = registry.run_operator(
    operator_name="aspect_ratio_auditor",
    params={"max_ratio": 2.5},
    project_id="default",
    input_root=Path("./data/input"),
    output_root=Path("./data/output"),
    artifacts_root=Path("./var/state"),
)
```
