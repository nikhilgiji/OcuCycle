"""End-to-end tests for V3 High-Impact Enhancements:
1. Interactive Box Picker + Visual Label Reviewer (`POST /api/v1/v3/autolabel/oneshot/export-reviewed`)
2. Virtual S3 / MinIO Zero-Copy Cloud Catalog & Lazy Sharded WebP Thumbnails
3. V3 MCP Tools (`POST /api/v1/mcp/call`) & Copilot Execution (`/api/v1/agent/plan` & `/execute`)
"""

from __future__ import annotations

import io
import json
from datetime import datetime, timezone
from pathlib import Path

from fastapi.testclient import TestClient
from PIL import Image, ImageDraw

from visionops.api.app import create_app
from visionops.config import Settings
from visionops.storage.catalog import MediaCatalog


def _make_sample_image(path: Path, bg: tuple[int, int, int], box_color: tuple[int, int, int]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    im = Image.new("RGB", (240, 180), bg)
    draw = ImageDraw.Draw(im)
    draw.rectangle([40, 40, 120, 120], fill=box_color)
    im.save(path, format="JPEG", quality=92)


def test_oneshot_box_picker_and_visual_label_reviewer_export(tmp_path: Path) -> None:
    """Verify drawn box_xyxy exemplars + human-reviewed subset export to RF-DETR COCO & YOLO."""
    settings = Settings(
        input_root=tmp_path / "data" / "input",
        output_root=tmp_path / "data" / "output",
        state_dir=tmp_path / "var" / "state",
    )
    settings.ensure_local_dirs()

    for i in range(4):
        _make_sample_image(settings.output_root / "frames" / f"scene_{i}.jpg", (30, 35, 45), (220, 60, 40))

    client = TestClient(create_app(settings))

    # Human reviews 3 frames: approves 2 boxes on scene_0, 1 box on scene_1, 0 boxes on scene_2
    r_exp = client.post(
        "/api/v1/v3/autolabel/oneshot/export-reviewed",
        json={
            "project_id": "default",
            "output_relative_dir": "reviewed_rfdetr",
            "items": [
                {
                    "root_alias": "output",
                    "relative_path": "frames/scene_0.jpg",
                    "width": 240,
                    "height": 180,
                    "detections": [
                        {"label": "defect_plate", "box_xyxy": [40, 40, 120, 120], "score": 0.94},
                        {"label": "defect_plate", "box_xyxy": [140, 50, 210, 130], "score": 0.88},
                    ],
                },
                {
                    "root_alias": "output",
                    "relative_path": "frames/scene_1.jpg",
                    "width": 240,
                    "height": 180,
                    "detections": [
                        {"label": "defect_plate", "box_xyxy": [42, 42, 118, 118], "score": 0.91},
                    ],
                },
                {
                    "root_alias": "output",
                    "relative_path": "frames/scene_2.jpg",
                    "width": 240,
                    "height": 180,
                    "detections": [],
                },
            ],
        },
    )
    assert r_exp.status_code == 201
    body = r_exp.json()
    assert body["reviewed_images"] == 3
    assert body["total_approved_boxes"] == 3

    rf_dir = Path(body["rfdetr_export"]["output_dir"])
    assert (rf_dir / "train" / "_annotations.coco.json").exists()
    assert (rf_dir / "valid" / "_annotations.coco.json").exists()
    assert (rf_dir / "yolo" / "data.yaml").exists()
    assert (rf_dir / "label_studio_tasks.json").exists()

    total_coco_anns = 0
    for split in ("train", "valid", "test"):
        coco = json.loads((rf_dir / split / "_annotations.coco.json").read_text(encoding="utf-8"))
        total_coco_anns += len(coco["annotations"])
    assert total_coco_anns == 3


def test_virtual_cloud_catalog_zero_copy_and_lazy_sharded_thumbnails(tmp_path: Path) -> None:
    """Verify zero-copy cloud bucket mounting, paginated indexing, cached WebP thumbs, and mock S3 pagination."""
    settings = Settings(
        input_root=tmp_path / "data" / "input",
        output_root=tmp_path / "data" / "output",
        state_dir=tmp_path / "var" / "state",
    )
    settings.ensure_local_dirs()

    # Create a separate external "cloud bucket" folder (completely outside data/input & data/output)
    bucket_dir = tmp_path / "remote_cloud_bucket"
    _make_sample_image(bucket_dir / "cameras" / "cam_a_001.jpg", (20, 80, 140), (240, 200, 40))
    _make_sample_image(bucket_dir / "cameras" / "cam_a_002.jpg", (40, 120, 90), (200, 40, 180))
    _make_sample_image(bucket_dir / "cameras" / "cam_b_003.jpg", (90, 40, 120), (40, 220, 200))

    client = TestClient(create_app(settings))

    # 1. Mount virtual bucket
    r_m = client.post(
        "/api/v1/v3/cloud/mounts",
        json={
            "project_id": "default",
            "alias": "lake-alpha",
            "provider": "local_bucket",
            "bucket": "vision-lake",
            "prefix": "cameras",
            "local_mirror_dir": str(bucket_dir),
        },
    )
    assert r_m.status_code == 201
    mount = r_m.json()["mount"]
    assert mount["root_alias"] == "s3:lake-alpha"

    # 2. Zero-copy scan
    r_scan = client.post(f"/api/v1/v3/cloud/mounts/{mount['id']}/scan", json={"media_type": "all"})
    assert r_scan.status_code == 200
    scan = r_scan.json()["scan"]
    assert scan["zero_copy"] is True
    assert scan["files_scanned"] == 3

    # Verify ZERO raw files were copied into local data/input or data/output!
    assert list(settings.input_root.rglob("*")) == []
    assert list(settings.output_root.rglob("*")) == []

    # 3. Query virtual assets via standard O(log N) keyset endpoint
    r_assets = client.get("/api/v1/v3/catalog/assets?project_id=default&root_alias=s3:lake-alpha&media_type=image")
    assert r_assets.status_code == 200
    assets = r_assets.json()["items"]
    assert len(assets) == 3

    rel = assets[0]["relative_path"]
    # 4. Lazy sharded WebP thumbnail (MISS -> HIT -> 304 Not Modified)
    r_th1 = client.get(f"/api/v1/media/thumbnail?project_id=default&root_alias=s3:lake-alpha&relative_path={rel}&w=160")
    assert r_th1.status_code == 200
    assert r_th1.headers["content-type"] == "image/webp"
    assert r_th1.headers["x-visionops-cache"] == "MISS"
    assert r_th1.headers["x-visionops-zero-copy"] == "1"
    etag = r_th1.headers["etag"]

    r_th2 = client.get(f"/api/v1/media/thumbnail?project_id=default&root_alias=s3:lake-alpha&relative_path={rel}&w=160")
    assert r_th2.status_code == 200
    assert r_th2.headers["x-visionops-cache"] == "HIT"

    r_304 = client.get(
        f"/api/v1/media/thumbnail?project_id=default&root_alias=s3:lake-alpha&relative_path={rel}&w=160",
        headers={"If-None-Match": etag},
    )
    assert r_304.status_code == 304

    # 5. Full preview streams directly without local copy
    r_prev = client.get(f"/api/v1/media/preview?project_id=default&root_alias=s3:lake-alpha&relative_path={rel}")
    assert r_prev.status_code == 200
    assert len(r_prev.content) > 200

    # 6. Also verify real boto3-style multi-page S3 pagination via mock S3 client
    buf = io.BytesIO()
    Image.new("RGB", (96, 96), (255, 100, 0)).save(buf, format="JPEG")
    jpg_bytes = buf.getvalue()

    class _FakeS3Client:
        def list_objects_v2(self, Bucket, Prefix, MaxKeys, ContinuationToken=None):
            if not ContinuationToken:
                return {
                    "Contents": [{"Key": "ds/img_01.jpg", "Size": len(jpg_bytes), "LastModified": datetime.now(timezone.utc), "ETag": '"a1"'}],
                    "IsTruncated": True,
                    "NextContinuationToken": "page2",
                }
            return {
                "Contents": [{"Key": "ds/img_02.jpg", "Size": len(jpg_bytes), "LastModified": datetime.now(timezone.utc), "ETag": '"a2"'}],
                "IsTruncated": False,
            }

        def get_object(self, Bucket, Key):
            return {"Body": io.BytesIO(jpg_bytes)}

    catalog = MediaCatalog(settings)
    s3_mount = catalog.create_cloud_mount("default", alias="minio-mock", bucket="mock-bkt", provider="minio", prefix="ds")
    s3_scan = catalog.scan_cloud_mount_streaming(s3_mount["id"], client=_FakeS3Client())
    assert s3_scan["files_scanned"] == 2
    raw_obj, sz, _ = catalog.resolve_cloud_asset_bytes("default", "s3:minio-mock", "img_01.jpg", client=_FakeS3Client())
    assert sz == len(jpg_bytes) and raw_obj == jpg_bytes

    # 7. Unmount removes mount + virtual catalog rows
    assert client.delete(f"/api/v1/v3/cloud/mounts/{mount['id']}").status_code == 200
    assert client.get("/api/v1/v3/catalog/assets?project_id=default&root_alias=s3:lake-alpha&media_type=image").json()["count"] == 0


def test_v3_mcp_tools_and_copilot_end_to_end(tmp_path: Path) -> None:
    """Verify V3 MCP tool manifest, approval-gated /api/v1/mcp/call, and Copilot V3 plan/execute."""
    settings = Settings(
        input_root=tmp_path / "data" / "input",
        output_root=tmp_path / "data" / "output",
        state_dir=tmp_path / "var" / "state",
    )
    settings.ensure_local_dirs()

    # Seed 2 identical images + 1 distinct image for duplicate & snapshot tests
    _make_sample_image(settings.output_root / "batch" / "a.jpg", (50, 50, 50), (200, 30, 30))
    _make_sample_image(settings.output_root / "batch" / "a_copy.jpg", (50, 50, 50), (200, 30, 30))
    _make_sample_image(settings.output_root / "batch" / "b.jpg", (220, 220, 220), (30, 30, 200))

    client = TestClient(create_app(settings))

    # 1. Manifest exposes V3 MCP tools & call endpoint
    manifest = client.get("/api/v1/mcp/manifest").json()
    assert manifest["call_endpoint"] == "/api/v1/mcp/call"
    tool_names = {t["name"] for t in manifest["tools"]}
    expected_v3 = {
        "v3_list_projects",
        "v3_create_project",
        "v3_scan_catalog",
        "v3_query_catalog_assets",
        "v3_list_cloud_mounts",
        "v3_create_dataset_snapshot",
        "v3_find_duplicates",
        "v3_audit_cross_split_leakage",
        "v3_run_oneshot_autolabel",
    }
    assert expected_v3.issubset(tool_names)

    # 2. Mutating MCP tool rejected without approve=True (403), succeeds with approve=True
    r_deny = client.post("/api/v1/mcp/call", json={"tool": "v3_create_project", "arguments": {"name": "Lab Project"}, "approve": False})
    assert r_deny.status_code == 403

    r_create = client.post("/api/v1/mcp/call", json={"tool": "v3_create_project", "arguments": {"name": "Lab Project"}, "approve": True})
    assert r_create.status_code == 200
    assert r_create.json()["result"]["project"]["slug"] == "lab-project"

    # 3. Read-only MCP tools run with approve=False
    r_list = client.post("/api/v1/mcp/call", json={"tool": "v3_list_projects", "approve": False})
    assert r_list.status_code == 200
    assert r_list.json()["result"]["count"] == 2

    # 4. Snapshot + cross-split leakage audit via MCP
    r_snap = client.post(
        "/api/v1/mcp/call",
        json={"tool": "v3_create_dataset_snapshot", "arguments": {"dataset_name": "mcp_ds", "tag": "v1"}, "approve": True},
    )
    assert r_snap.status_code == 200
    snap_id = r_snap.json()["result"]["snapshot"]["id"]

    r_leak = client.post(
        "/api/v1/mcp/call",
        json={"tool": "v3_audit_cross_split_leakage", "arguments": {"snapshot_id": snap_id}, "approve": False},
    )
    assert r_leak.status_code == 200
    assert "matrix" in r_leak.json()["result"]

    # 5. Natural-language Copilot plans & executes V3 tools end-to-end
    r_plan = client.post("/api/v1/agent/plan", json={"prompt": "Scan catalog and find duplicate images"})
    assert r_plan.status_code == 200
    plan = r_plan.json()
    step_tools = [s["tool"] for s in plan["steps"]]
    assert "v3_scan_catalog" in step_tools
    assert "v3_find_duplicates" in step_tools

    r_exec = client.post("/api/v1/agent/execute", json={"plan_id": plan["id"], "approve": True})
    assert r_exec.status_code == 200
    dispatched = {d["tool"]: d for d in r_exec.json()["dispatched"]}
    assert dispatched["v3_scan_catalog"]["status"] == "completed"
    assert dispatched["v3_find_duplicates"]["status"] == "completed"
    assert dispatched["v3_find_duplicates"]["result"]["exact_duplicate_groups_count"] >= 1
