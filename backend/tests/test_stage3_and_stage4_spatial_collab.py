"""Comprehensive Automated Tests for Stage 3 (Multi-Cam Sync Scrubber, Maker-Checker Review & Cohen's κ,
Closed-Loop External Training Dispatcher, Sandboxed @ocucycle_operator Plugins) &
Stage 4 (Experimental 3D PCD/PLY/LAS/Cuboids/BEV, MCAP/nuScenes/Waymo Arrow Ring Buffer & Ray Distributed Compute)."""

from __future__ import annotations

import json
import os
from pathlib import Path

import pyarrow as pa
import pyarrow.ipc as pa_ipc
from fastapi.testclient import TestClient
from PIL import Image

from visionops.api.app import create_app
from visionops.config import Settings
from visionops.jobs.store import JobStore
from visionops.jobs.worker import process_one_job
from visionops.vision_cli import run_cli


def _make_settings(tmp_path: Path) -> Settings:
    in_dir = tmp_path / "input"
    out_dir = tmp_path / "output"
    st_dir = tmp_path / "state"
    in_dir.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)
    st_dir.mkdir(parents=True, exist_ok=True)
    return Settings(input_root=in_dir, output_root=out_dir, state_dir=st_dir)


def _create_img(path: Path, rgb: tuple[int, int, int], size: tuple[int, int] = (320, 240)) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", size, rgb).save(path, format="JPEG", quality=92)


def test_stage3_multicam_review_kappa_training_loop_and_sandboxed_plugins(tmp_path: Path, monkeypatch, capsys) -> None:
    cfg = _make_settings(tmp_path)
    _create_img(cfg.input_root / "cam_front.jpg", (210, 40, 40), size=(320, 320))
    _create_img(cfg.input_root / "cam_left.jpg", (40, 190, 60), size=(320, 320))
    _create_img(cfg.output_root / "cars" / "frame_01.jpg", (200, 50, 50), size=(640, 480))
    _create_img(cfg.output_root / "cars" / "frame_02.jpg", (180, 60, 60), size=(120, 120))  # tiny -> flagged by plugin!
    _create_img(cfg.output_root / "peds" / "frame_03.jpg", (40, 80, 200), size=(640, 120))  # extreme aspect ratio -> flagged!
    _create_img(cfg.output_root / "peds" / "frame_04.jpg", (45, 90, 210), size=(400, 400))

    app = create_app(cfg)
    client = TestClient(app)

    # 1. Multi-Camera Synchronized Hard-Frame Extraction
    mc = client.post(
        "/api/v1/v3/multicam/extract-sync-hard-frame",
        json={
            "project_id": "default",
            "cameras": [
                {"camera_id": "cam_front", "root_alias": "input", "relative_path": "cam_front.jpg", "offset_ms": 0.0, "measured_skew_ms": 0.0},
                {"camera_id": "cam_left", "root_alias": "input", "relative_path": "cam_left.jpg", "offset_ms": 12.5, "measured_skew_ms": -3.2},
            ],
            "master_timestamp_seconds": 1.25,
            "output_relative_dir": "multicam_hard",
            "failure_reason": "occlusion_test",
        },
    )
    assert mc.status_code == 201
    mc_body = mc.json()
    assert mc_body["camera_count"] == 2
    assert mc_body["max_abs_skew_ms"] == 3.2
    assert Path(mc_body["manifest_path"]).is_file()

    # 2. Maker-Checker Review Queue + Undo/Redo + Threaded Box Comments + Multi-Reviewer Cohen's κ
    enq = client.post(
        "/api/v1/v3/review/enqueue",
        json={
            "project_id": "default",
            "relative_paths": ["cars/frame_01.jpg", "cars/frame_02.jpg", "peds/frame_03.jpg", "peds/frame_04.jpg"],
            "initial_status": "needs_review",
            "assignee": "alice",
        },
    )
    assert enq.status_code == 201
    items = enq.json()["items"]
    assert len(items) == 4
    first_id = items[0]["id"]

    # Status transition + Undo + Redo
    u1 = client.patch(f"/api/v1/v3/review/items/{first_id}", json={"status": "approved"})
    assert u1.status_code == 200 and u1.json()["item"]["status"] == "approved"
    u2 = client.patch(f"/api/v1/v3/review/items/{first_id}", json={"status": "changes_requested"})
    assert u2.status_code == 200 and u2.json()["item"]["status"] == "changes_requested"
    undo_r = client.post(f"/api/v1/v3/review/items/{first_id}/undo")
    assert undo_r.status_code == 200 and undo_r.json()["item"]["status"] == "approved"
    redo_r = client.post(f"/api/v1/v3/review/items/{first_id}/redo")
    assert redo_r.status_code == 200 and redo_r.json()["item"]["status"] == "changes_requested"

    # Box-anchored comment + resolve
    cmt = client.post(
        f"/api/v1/v3/review/items/{first_id}/comments",
        json={"project_id": "default", "author": "alice", "body": "Tighten rear bumper box", "anchor_box_xyxy": [10, 20, 100, 120]},
    )
    assert cmt.status_code == 201
    cid = cmt.json()["comment"]["id"]
    assert client.patch(f"/api/v1/v3/review/comments/{cid}/resolve", json={"resolved": True}).json()["comment"]["resolved"] is True

    # Multi-reviewer judgments for exact Cohen's κ (3 agreements + 1 disagreement across 2 categories)
    votes = [
        (items[0]["id"], "approved", "approved"),
        (items[1]["id"], "approved", "approved"),
        (items[2]["id"], "changes_requested", "changes_requested"),
        (items[3]["id"], "approved", "changes_requested"),
    ]
    for iid, va, vb in votes:
        assert client.post(f"/api/v1/v3/review/items/{iid}/judgments", json={"project_id": "default", "reviewer": "alice", "decision": va}).status_code == 201
        assert client.post(f"/api/v1/v3/review/items/{iid}/judgments", json={"project_id": "default", "reviewer": "bob", "decision": vb}).status_code == 201

    cons = client.get("/api/v1/v3/review/consensus?project_id=default").json()
    assert cons["multi_reviewed_items"] == 4
    assert cons["unanimous_items"] == 3
    assert len(cons["disagreements"]) == 1
    assert cons["mean_cohens_kappa"] is not None and cons["mean_cohens_kappa"] > 0.3

    # 3. Closed-Loop External Training Webhook & Job Runner (Inference-Only Preserved + Auto-Diff)
    assert client.post("/api/v1/v3/catalog/scan", json={"project_id": "default", "root_alias": "output"}).status_code == 200
    # Register baseline Model A run first
    base_run = client.post(
        "/api/v1/v3/analytics/eval-runs",
        json={
            "project_id": "default",
            "run_name": "baseline_v1",
            "model_name": "rtdetr_l",
            "gt_by_sample": {
                "cars/frame_01.jpg": [{"label": "car", "box_xyxy": [10, 10, 120, 120]}],
                "cars/frame_02.jpg": [{"label": "car", "box_xyxy": [10, 10, 90, 90]}],
            },
            "preds_by_sample": {
                "cars/frame_01.jpg": [{"label": "car", "box_xyxy": [10, 10, 120, 120], "score": 0.9}],
                "cars/frame_02.jpg": [],  # FN in baseline
            },
        },
    )
    assert base_run.status_code == 201
    base_run_id = base_run.json()["run"]["id"]

    # Reject SSRF metadata URL
    bad_wh = client.post(
        "/api/v1/v3/training/dispatches",
        json={"project_id": "default", "name": "ssrf_bad", "provider": "webhook", "webhook_url": "http://169.254.169.254/latest/meta-data/"},
    )
    assert bad_wh.status_code == 400

    # Create Slurm training dispatch & close the loop by ingesting improved predictions
    disp = client.post(
        "/api/v1/v3/training/dispatches",
        json={
            "project_id": "default",
            "name": "rtdetr_v2_slurm",
            "provider": "slurm",
            "vcs_ref": "HEAD",
            "model_arch": "rtdetr_l",
            "baseline_run_id": base_run_id,
        },
    )
    assert disp.status_code == 201
    d_obj = disp.json()["dispatch"]
    assert "#SBATCH" in d_obj["generated_spec"]

    ing = client.post(
        f"/api/v1/v3/training/dispatches/{d_obj['id']}/ingest-predictions",
        json={
            "gt_by_sample": {
                "cars/frame_01.jpg": [{"label": "car", "box_xyxy": [10, 10, 120, 120]}],
                "cars/frame_02.jpg": [{"label": "car", "box_xyxy": [10, 10, 90, 90]}],
            },
            "preds_by_sample": {
                "cars/frame_01.jpg": [{"label": "car", "box_xyxy": [10, 10, 120, 120], "score": 0.95}],
                "cars/frame_02.jpg": [{"label": "car", "box_xyxy": [10, 10, 90, 90], "score": 0.88}],  # Fixed FN!
            },
        },
    )
    assert ing.status_code == 200
    ing_body = ing.json()
    assert ing_body["dispatch"]["status"] == "completed"
    assert ing_body["baseline_diff"]["drilldowns"]["b_fixed_a_fn"]["count"] == 1
    assert ing_body["baseline_diff"]["deltas"]["delta_f1"] > 0

    # 4. Sandboxed Python-Only `@ocucycle_operator` Plugins (REST, Worker Job, MCP & CLI)
    monkeypatch.setenv("OCUCYCLE_SECRET_LEAK_GUARD", "top_secret_value")
    pl_list = client.get("/api/v1/v3/plugins")
    assert pl_list.status_code == 200
    names = [op["name"] for op in pl_list.json()["operators"]]
    assert "aspect_ratio_auditor" in names
    assert "class_balance_report" in names

    pl_run = client.post(
        "/api/v1/v3/plugins/aspect_ratio_auditor/run",
        json={"project_id": "default", "params": {"min_edge_px": 256, "max_aspect_ratio": 3.0}, "background": False},
    )
    assert pl_run.status_code == 200
    pl_body = pl_run.json()
    assert pl_body["sandboxed_subprocess"] is True
    assert pl_body["result"]["scanned"] == 6  # 4 dataset images + 2 extracted multicam hard frames
    assert pl_body["result"]["flagged_count"] == 2  # tiny 120x120 + extreme 640x120

    # Background durable worker job for plugin.run
    pl_bg = client.post(
        "/api/v1/v3/plugins/class_balance_report/run",
        json={"project_id": "default", "params": {"root": "output"}, "background": True},
    )
    assert pl_bg.status_code == 200
    job_id = pl_bg.json()["job"]["id"]
    store = JobStore(database_url=cfg.effective_database_url)
    assert process_one_job(cfg, store, "test-worker") is True
    done_job = store.get_job(job_id)
    assert done_job is not None and done_job["status"] == "completed"
    assert done_job["result"]["result"]["total_images"] == 6

    # Dynamic MCP tool registration & execution
    mcp_m = client.get("/api/v1/mcp/manifest").json()
    mcp_names = [t["name"] for t in mcp_m["tools"]]
    assert "plugin.aspect_ratio_auditor" in mcp_names
    mcp_call = client.post(
        "/api/v1/mcp/call",
        json={"tool": "plugin.class_balance_report", "arguments": {"root": "output"}, "approve": False},
    )
    assert mcp_call.status_code == 200
    assert mcp_call.json()["result"]["result"]["total_images"] == 6

    # CLI smoke for `vision plugin list` & `vision plugin run`
    base_cli = ["--input-root", str(cfg.input_root), "--output-root", str(cfg.output_root), "--state-dir", str(cfg.state_dir)]
    assert run_cli([*base_cli, "plugin", "list"]) == 0
    assert "aspect_ratio_auditor" in capsys.readouterr().out
    assert run_cli([*base_cli, "plugin", "run", "aspect_ratio_auditor", "--params", '{"min_edge_px": 256}']) == 0
    cli_pl = json.loads(capsys.readouterr().out)
    assert cli_pl["result"]["flagged_count"] == 2


def test_stage4_experimental_3d_spatial_mcap_arrow_ring_and_distributed_cluster(tmp_path: Path, capsys) -> None:
    cfg = _make_settings(tmp_path)
    _create_img(cfg.output_root / "shard_src" / "a.jpg", (180, 40, 40))
    _create_img(cfg.output_root / "shard_src" / "b.jpg", (40, 180, 40))
    _create_img(cfg.output_root / "shard_src" / "c.jpg", (40, 40, 180))

    app = create_app(cfg)
    client = TestClient(app)

    # 1. Generate Autonomous 3D Demo Scene (writes .pcd, .ply, .las, .mcap, BEV PNG & populates SensorRingBuffer)
    demo = client.post(
        "/api/v1/v3/spatial3d/demo-scene",
        json={"project_id": "default", "num_frames": 4, "points_per_frame": 3000, "output_relative_dir": "demo3d"},
    )
    assert demo.status_code == 201
    db = demo.json()
    stream_id = db["stream"]["stream_id"]
    assert db["stream"]["ring_buffered_frames"] == 4
    assert db["camera_projection_count"] > 100
    assert db["bev_png_base64"]

    # 2. Verify lossless parsing of all 3 point cloud formats (.pcd, .ply, .las) via API!
    for fname, expected_fmt in [("demo3d/frame_0000.pcd", "pcd"), ("demo3d/frame_0000.ply", "ply"), ("demo3d/frame_0000.las", "las")]:
        pr = client.post(
            "/api/v1/v3/spatial3d/parse",
            json={"project_id": "default", "relative_path": fname, "render_bev": True},
        )
        assert pr.status_code == 200
        pb = pr.json()
        assert pb["format"] == expected_fmt
        assert pb["total_points"] > 4000
        assert pb["bev"]["points_in_bev"] > 1000

    # 3. Stream WebGL base64 AND Zero-Copy Apache Arrow IPC frame from bounded SensorRingBuffer!
    f_gl = client.get(f"/api/v1/v3/spatial3d/stream/{stream_id}/frame/2?encoding=webgl_b64")
    assert f_gl.status_code == 200
    assert f_gl.json()["frame_index"] == 2
    assert len(f_gl.json()["cuboids"]) == 5

    f_arrow = client.get(f"/api/v1/v3/spatial3d/stream/{stream_id}/frame/1?encoding=arrow_ipc")
    assert f_arrow.status_code == 200
    assert f_arrow.headers["content-type"].startswith("application/vnd.apache.arrow.stream")
    with pa_ipc.open_stream(pa.py_buffer(f_arrow.content)) as reader:
        tbl = reader.read_all()
    assert tbl.column_names == ["x", "y", "z", "intensity"]
    assert tbl.num_rows > 4000

    # 4. Ingest MCAP binary round-trip + nuScenes manifest into bounded SensorRingBuffer
    mcap_ing = client.post(
        "/api/v1/v3/spatial3d/mcap/ingest",
        json={"project_id": "default", "source_format": "mcap", "relative_path": "demo3d/autonomous_demo.mcap", "stream_name": "mcap_rt"},
    )
    assert mcap_ing.status_code == 201
    assert mcap_ing.json()["stream"]["frame_count"] == 4

    nus_ing = client.post(
        "/api/v1/v3/spatial3d/mcap/ingest",
        json={
            "project_id": "default",
            "source_format": "nuscenes",
            "stream_name": "nuscenes_mini",
            "manifest_json": {
                "samples": [
                    {
                        "timestamp": 1700000001,
                        "points_xyz": [[1.0, 2.0, -1.0], [5.0, -1.0, 0.2], [10.0, 0.5, 0.0]],
                        "annotations": [{"category_name": "vehicle.car", "translation": [8.0, 0.0, -0.5], "size": [4.4, 1.9, 1.5], "yaw_deg": 5.0}],
                    }
                ]
            },
        },
    )
    assert nus_ing.status_code == 201
    assert nus_ing.json()["stream"]["frame_count"] == 1

    # 5. Multi-Node Distributed Compute (Ray Cluster / Local Multi-Worker Partition Pool) + CLI
    st = client.get("/api/v1/v3/distributed/status")
    assert st.status_code == 200
    assert st.json()["backend"] in {"ray_cluster", "local_multiprocess"}

    for op in ("hash_dedup", "quality_score", "shard_plan"):
        disp = client.post(
            "/api/v1/v3/distributed/dispatch",
            json={"project_id": "default", "operation": op, "parent_dir": "shard_src", "num_partitions": 2, "prefer_ray": False},
        )
        assert disp.status_code == 200
        assert disp.json()["files_processed"] == 3

    base_cli = ["--input-root", str(cfg.input_root), "--output-root", str(cfg.output_root), "--state-dir", str(cfg.state_dir)]
    assert run_cli([*base_cli, "cluster", "status"]) == 0
    assert "backend" in capsys.readouterr().out
    assert run_cli([*base_cli, "cluster", "dispatch", "--op", "hash_dedup", "--dir", "shard_src", "--partitions", "2"]) == 0
    cl_out = json.loads(capsys.readouterr().out)
    assert cl_out["files_processed"] == 3
