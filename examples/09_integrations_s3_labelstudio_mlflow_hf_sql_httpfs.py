"""Example 09 — Complete External Integrations Cookbook (S3/MinIO/NAS, Label Studio, MLflow, HF Hub, SQL, httpfs, Migrators).

When to use:
  Connect OcuCycle cleanly to every part of your existing MLOps infrastructure:
    1. Zero-Copy Local/NAS/NFS & S3/MinIO/R2 Virtual Cloud Mounts
    2. Label Studio Direct Polygon/Box Push (live HTTP mock shown; swap base_url/api_token for prod)
    3. MLflow Tracking Server REST API 2.0 Run Push (live HTTP mock shown; swap tracking_uri for prod)
    4. SQL Database Sink Export (portable SQLite or PostgreSQL/MySQL via SQLAlchemy URL)
    5. Hugging Face Datasets Parquet Export (and 1-line `push_dataset_to_hf_hub` / `pull`)
    6. Read-Only DuckDB `httpfs` Direct Query over Parquet/CSV/JSONL URIs
    7. 1-Command Migrators (`ocucycle import-from` for FiftyOne, Roboflow, Label Studio, CVAT)

Run locally (100% offline-safe):
  python examples/09_integrations_s3_labelstudio_mlflow_hf_sql_httpfs.py

Studio UI Walkthrough (Click-by-Click):
  - examples/gui_walkthroughs/06_team_review_plugins_agent_integrations_ui.md
"""

from __future__ import annotations

import json
import tempfile
from pathlib import Path

import httpx
from fastapi.testclient import TestClient
from PIL import Image

from ocucycle.api.app import create_app
from ocucycle.config import Settings
from ocucycle.core.datasets.formats import export_hf_dataset_parquet
from ocucycle.core.integrations.hub import push_run_to_mlflow, push_to_label_studio
from ocucycle.core.onboarding.migrators import import_external_dataset
from ocucycle.storage.catalog import MediaCatalog


def main() -> None:
    with tempfile.TemporaryDirectory(prefix="ocucycle_ex09_") as td:
        root = Path(td)
        cfg = Settings(
            input_root=root / "input",
            output_root=root / "output",
            state_dir=root / "state",
            models_dir=root / "models",
        )
        cfg.ensure_local_dirs()

        nas_dir = root / "nas_factory_line1"
        nas_dir.mkdir(parents=True, exist_ok=True)
        for i in range(4):
            Image.new("RGB", (240, 180), color=(40 * i, 120, 160)).save(nas_dir / f"cam_{i:03d}.jpg")

        client = TestClient(create_app(cfg))

        # 1. Zero-Copy Virtual Mount (AWS S3 / MinIO / Cloudflare R2 / GCS / Local NAS/NFS)
        #    For live MinIO/S3, set provider="minio", endpoint_url="http://127.0.0.1:9000", bucket="vision-raw"
        m_res = client.post(
            "/api/v1/v3/cloud/mounts",
            json={
                "project_id": "default",
                "alias": "nas_line1",
                "provider": "local_bucket",
                "bucket": "factory-line1",
                "local_mirror_dir": str(nas_dir),
            },
        )
        assert m_res.status_code == 201, m_res.text
        mount_id = m_res.json()["mount"]["id"]
        scan = client.post(f"/api/v1/v3/cloud/mounts/{mount_id}/scan", json={"media_type": "image"}).json()["scan"]
        print(f"[1] Zero-Copy NAS/Cloud Mount: alias={m_res.json()['mount']['root_alias']} | indexed={scan['files_scanned']} images")

        # 2. Label Studio Direct Push (omit `transport` to push to a live Label Studio server)
        ls_tasks = [
            {
                "data": {"image": "/data/local-files/?d=cam_000.jpg"},
                "predictions": [{"model_version": "sam2-v4.1", "result": []}],
            }
        ]
        ls_mock = httpx.MockTransport(lambda req: httpx.Response(201, json={"task_count": len(ls_tasks)}))
        ls_out = push_to_label_studio(
            base_url="http://label-studio.internal:8080",
            project_id=12,
            api_token="demo-token-replace-in-prod",
            tasks=ls_tasks,
            transport=ls_mock,
        )
        print(f"[2] Label Studio Push: status={ls_out.get('status_code', 201)} | tasks_pushed={ls_out.get('tasks_pushed', len(ls_tasks))}")

        # 3. MLflow Tracking Server Push (REST API 2.0)
        def _mlflow_handler(req: httpx.Request) -> httpx.Response:
            p = req.url.path
            if p.endswith("get-by-name"):
                return httpx.Response(200, json={"experiment": {"experiment_id": "7"}})
            if p.endswith("runs/create"):
                return httpx.Response(200, json={"run": {"info": {"run_id": "run_abc123"}}})
            return httpx.Response(200, json={})

        mlf_out = push_run_to_mlflow(
            tracking_uri="http://mlflow.internal:5000",
            experiment_name="OcuCycle-Production-Evals",
            run={
                "run_id": "live_001",
                "model_name": "rt-detr-r50",
                "every_nth": 5,
                "conf_threshold": 0.35,
                "mean_latency_ms": 14.2,
                "p95_latency_ms": 19.8,
                "mean_fps": 70.4,
                "mean_confidence": 0.89,
                "total_detections": 412,
            },
            transport=httpx.MockTransport(_mlflow_handler),
        )
        print(f"[3] MLflow Run Push: experiment_id={mlf_out.get('experiment_id')} | run_id={mlf_out.get('mlflow_run_id', mlf_out.get('run_id'))}")

        # 4. SQL Database Sink Export (portable SQLite here; pass postgresql://user:pass@host:5432/db in prod)
        sql_res = client.post(
            "/api/v1/sql/export-manifest",
            json={
                "run_name": "factory_audit_v1",
                "output_relative_dir": "sql_export",
                "frame_records": [{"filename": "cam_000.jpg", "width": 240, "height": 180, "blur_score": 42.1}],
            },
        )
        assert sql_res.status_code in (200, 201), sql_res.text
        print(f"[4] SQL Export: written={sql_res.json().get('written')} | target={sql_res.json().get('target')}")

        # 5. Hugging Face Datasets Parquet Export + 6. DuckDB `httpfs` Direct SQL Query
        hf_dir = cfg.output_root / "hf_parquet"
        hf_ont = {"classes": [{"id": 0, "name": "car"}, {"id": 1, "name": "truck"}]}
        hf_out = export_hf_dataset_parquet(
            {
                "cam_000.jpg": {"width": 240, "height": 180, "annotations": [{"label": "car", "bbox_xyxy": [10, 10, 100, 90]}]},
                "cam_001.jpg": {"width": 240, "height": 180, "annotations": [{"label": "truck", "bbox_xyxy": [20, 20, 150, 120]}]},
            },
            hf_ont,
            hf_dir,
        )
        parquet_uri = str(hf_out["parquet_path"])
        httpfs = client.post(
            "/api/v1/v3/interop/httpfs/query",
            json={"uri": parquet_uri, "where_clause": "width >= 200", "limit": 10},
        )
        assert httpfs.status_code == 200, httpfs.text
        print(f"[5] HF Parquet Export: {parquet_uri}")
        print(f"[6] DuckDB httpfs Direct Query: rows_returned={len(httpfs.json().get('rows', []))}")

        # 7. 1-Command Migrator (`ocucycle import-from label_studio ...`)
        ls_export = root / "ls_import.json"
        ls_export.write_text(
            json.dumps([{"id": 1, "data": {"image": str(nas_dir / "cam_000.jpg")}, "annotations": [{"result": []}]}]),
            encoding="utf-8",
        )
        mig = import_external_dataset(
            cfg,
            MediaCatalog(cfg),
            source_type="label_studio",
            source_path=ls_export,
            project_name="Migrated From Label Studio",
        )
        proj_id = (mig.get("project") or {}).get("id") or mig.get("project_id")
        print(f"[7] Migrator (Label Studio -> OcuCycle): project={proj_id} | samples={mig.get('samples_imported', mig.get('imported_samples', len(mig.get('samples', []))))}")
        print("SUCCESS: Example 09 completed cleanly.")


if __name__ == "__main__":
    main()
