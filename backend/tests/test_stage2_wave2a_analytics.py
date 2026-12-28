"""Stage 2 Wave 2A verification: DuckDB live facets, NL-to-SQL security gate, overlays, TP/FP/FN drill-down, quality auto-scoring & SDK lazy views."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from fastapi.testclient import TestClient
from PIL import Image, ImageDraw

from visionops.api.app import create_app
from visionops.config import Settings
from visionops.core.analytics.duckdb_engine import CatalogAnalyticsEngine
from visionops.core.similarity.engine import SimilarityEngine
from visionops.jobs.store import JobStore
from visionops.jobs.worker import process_one_job
from visionops.sdk.views import OcuCycleView
from visionops.storage.catalog import MediaCatalog
from visionops.storage.versioning import VersioningStore
from visionops.vision_cli import run_cli


def _make_test_images(out_dir: Path) -> list[str]:
    out_dir.mkdir(parents=True, exist_ok=True)
    # 1. Dark blurry night image
    dark = Image.new("RGB", (640, 480), (18, 20, 26))
    dark.save(out_dir / "night_dark_blur.jpg", format="JPEG", quality=85)

    # 2. Bright sharp high-contrast checkerboard image
    arr = np.zeros((480, 640, 3), dtype=np.uint8)
    arr[:, :] = 225
    arr[::8, ::8] = 20
    arr[1::8, 1::8] = 20
    Image.fromarray(arr).save(out_dir / "day_bright_sharp.jpg", format="JPEG", quality=92)

    # 3. Balanced sharp image with shapes (plus an exact duplicate)
    mid = Image.new("RGB", (640, 480), (135, 145, 155))
    draw = ImageDraw.Draw(mid)
    for k in range(0, 640, 24):
        draw.line([(k, 0), (k, 480)], fill=(30, 30, 30), width=2)
    draw.rectangle([80, 120, 280, 380], outline=(240, 60, 60), width=4)
    mid.save(out_dir / "street_mid_01.jpg", format="JPEG", quality=92)
    mid.save(out_dir / "street_mid_01_dup.jpg", format="JPEG", quality=92)

    return [
        "night_dark_blur.jpg",
        "day_bright_sharp.jpg",
        "street_mid_01.jpg",
        "street_mid_01_dup.jpg",
    ]


def test_duckdb_live_facets_nl_to_sql_security_and_quality_scoring(tmp_path: Path, capsys) -> None:
    settings = Settings(
        input_root=tmp_path / "in",
        output_root=tmp_path / "out",
        state_dir=tmp_path / "state",
        models_dir=tmp_path / "models",
    )
    settings.ensure_local_dirs()
    _make_test_images(settings.output_root)

    app = create_app(settings)
    client = TestClient(app)

    # Scan catalog
    sc = client.post("/api/v1/v3/catalog/scan", json={"project_id": "default", "root_alias": "output"})
    assert sc.status_code == 200
    assert sc.json()["scan"]["files_scanned"] == 4

    # Run Brain Quality Auto-Scoring (sync)
    qres = client.post(
        "/api/v1/v3/analytics/quality/score",
        json={"project_id": "default", "root_alias": "output", "background": False},
    )
    assert qres.status_code == 200
    qdata = qres.json()["quality"]
    assert qdata["scored_count"] == 4
    assert qdata["duplicate_clusters"] >= 1

    # Query DuckDB live facets
    f_all = client.post("/api/v1/v3/analytics/facets", json={"project_id": "default", "root_alias": "output"})
    assert f_all.status_code == 200
    body = f_all.json()
    assert body["engine"] == "duckdb"
    assert body["readonly_sandbox"] is True
    assert body["total_matching"] == 4
    bright_labels = {b["label"] for b in body["facets"]["brightness_buckets"]}
    assert "dark" in bright_labels
    assert "bright" in bright_labels

    # Natural-Language-to-SQL slice query ("dark images with blur < 25")
    nl = client.post(
        "/api/v1/v3/analytics/nl-query",
        json={"project_id": "default", "root_alias": "output", "nl_or_sql": "dark images with blur < 25"},
    )
    assert nl.status_code == 200
    nl_body = nl.json()
    assert nl_body["input_mode"] == "nl"
    assert "brightness < 65" in nl_body["compiled_sql"]
    assert "blur_score < 25" in nl_body["compiled_sql"]
    assert [it["relative_path"] for it in nl_body["items"]] == ["night_dark_blur.jpg"]

    # Security Gate: block SQL injection & external filesystem/httpfs attempts
    for evil in (
        "sql: 1=1; DROP TABLE samples",
        "sql: relative_path IN (SELECT * FROM read_csv('/etc/passwd'))",
        "sql: PRAGMA version",
        "sql: ATTACH '/tmp/evil.db' AS x",
    ):
        bad = client.post(
            "/api/v1/v3/analytics/nl-query",
            json={"project_id": "default", "root_alias": "output", "nl_or_sql": evil},
        )
        assert bad.status_code == 400

    # Background durable worker job `catalog.auto_score`
    bg = client.post(
        "/api/v1/v3/analytics/quality/score",
        json={"project_id": "default", "root_alias": "output", "background": True},
    )
    assert bg.status_code == 200
    job_id = bg.json()["job"]["id"]
    store = JobStore(settings.db_path)
    assert process_one_job(settings, store, worker_id="test-auto-score") is True
    j = client.get(f"/api/v1/jobs/{job_id}").json()["job"]
    assert j["status"] == "completed"
    assert j["result"]["scored_count"] == 4

    # CLI `vision score-quality` & `vision query`
    assert run_cli(["--state-dir", str(settings.state_dir), "--input-root", str(settings.input_root), "--output-root", str(settings.output_root), "query", "dark"]) == 0
    assert "night_dark_blur.jpg" in capsys.readouterr().out


def test_versioned_eval_runs_overlays_drilldown_and_sdk_lazy_views(tmp_path: Path) -> None:
    settings = Settings(
        input_root=tmp_path / "in",
        output_root=tmp_path / "out",
        state_dir=tmp_path / "state",
        models_dir=tmp_path / "models",
    )
    settings.ensure_local_dirs()
    _make_test_images(settings.output_root)

    app = create_app(settings)
    client = TestClient(app)
    client.post("/api/v1/v3/catalog/scan", json={"project_id": "default", "root_alias": "output"})

    # Register Model A (baseline with 1 FN + 1 FP) and Model B (fixes A's FN & FP)
    gt = {
        "night_dark_blur.jpg": [
            {"label": "pedestrian", "box_xyxy": [100, 100, 220, 320]},
            {"label": "car", "box_xyxy": [300, 150, 520, 310]},
        ],
        "day_bright_sharp.jpg": [
            {"label": "car", "box_xyxy": [80, 120, 300, 320]},
        ],
    }
    preds_a = {
        "night_dark_blur.jpg": [
            {"label": "pedestrian", "box_xyxy": [102, 102, 218, 318], "score": 0.88},
            # misses car (FN) and hallucinates cone (FP)
            {"label": "cone", "box_xyxy": [10, 10, 50, 70], "score": 0.45},
        ],
        "day_bright_sharp.jpg": [
            {"label": "car", "box_xyxy": [82, 122, 298, 318], "score": 0.92},
        ],
    }
    preds_b = {
        "night_dark_blur.jpg": [
            {"label": "pedestrian", "box_xyxy": [101, 101, 219, 319], "score": 0.95},
            {"label": "car", "box_xyxy": [302, 152, 518, 308], "score": 0.91},
        ],
        "day_bright_sharp.jpg": [
            {"label": "car", "box_xyxy": [80, 120, 300, 320], "score": 0.96},
        ],
    }

    ra = client.post(
        "/api/v1/v3/analytics/eval-runs",
        json={
            "project_id": "default",
            "run_name": "Model A",
            "model_name": "rtdetr-v1",
            "gt_by_sample": gt,
            "preds_by_sample": preds_a,
            "slices_by_sample": {"night_dark_blur.jpg": ["night"], "day_bright_sharp.jpg": ["day"]},
        },
    ).json()["run"]
    rb = client.post(
        "/api/v1/v3/analytics/eval-runs",
        json={
            "project_id": "default",
            "run_name": "Model B",
            "model_name": "rtdetr-v2",
            "gt_by_sample": gt,
            "preds_by_sample": preds_b,
            "slices_by_sample": {"night_dark_blur.jpg": ["night"], "day_bright_sharp.jpg": ["day"]},
        },
    ).json()["run"]

    # Run-vs-run SQL diff catches exact sample where Model B fixed Model A's FN & FP!
    diff = client.post(
        "/api/v1/v3/analytics/eval-runs/diff",
        json={"project_id": "default", "run_a_id": ra["id"], "run_b_id": rb["id"]},
    )
    assert diff.status_code == 200
    d = diff.json()
    assert d["deltas"]["delta_f1"] > 0
    assert "night_dark_blur.jpg" in d["drilldowns"]["b_fixed_a_fn"]["samples"]
    assert "night_dark_blur.jpg" in d["drilldowns"]["b_fixed_a_fp"]["samples"]
    assert d["tide_drilldowns"]["run_a"]["miss"]["samples"] == ["night_dark_blur.jpg"]

    # Batch overlays endpoint respects min_confidence and returns GT + Model A + Model B
    ov_all = client.post(
        "/api/v1/v3/analytics/overlays/batch",
        json={
            "project_id": "default",
            "relative_paths": ["night_dark_blur.jpg"],
            "run_a_id": ra["id"],
            "run_b_id": rb["id"],
            "include_gt": True,
            "min_confidence": 0.2,
        },
    ).json()["overlays"]["night_dark_blur.jpg"]
    assert len(ov_all["gt"]) == 2
    assert len(ov_all["model_a"]) == 2
    assert len(ov_all["model_b"]) == 2

    ov_high = client.post(
        "/api/v1/v3/analytics/overlays/batch",
        json={
            "project_id": "default",
            "relative_paths": ["night_dark_blur.jpg"],
            "run_a_id": ra["id"],
            "min_confidence": 0.6,
        },
    ).json()["overlays"]["night_dark_blur.jpg"]
    # Low-conf 0.45 cone FP filtered out at confidence >= 0.6
    assert len(ov_high["model_a"]) == 1

    # Composable Python SDK Lazy View (match -> filter_labels -> sort_by -> to_patches -> to_arrow)
    client.post(
        "/api/v1/v3/analytics/quality/score",
        json={"project_id": "default", "root_alias": "output", "run_id": ra["id"]},
    )
    catalog = MediaCatalog(settings)
    sim = SimilarityEngine(settings, catalog, VersioningStore(settings, catalog))
    analytics = CatalogAnalyticsEngine(settings, catalog, sim)

    view = (
        OcuCycleView.from_catalog(analytics, project_id="default", run_id=ra["id"])
        .match("dark")
        .filter_labels(class_name="pedestrian", min_boxes=1)
        .sort_by("hardness", desc=True)
        .limit(10)
    )
    assert "brightness < 65" in view.to_sql()
    res = view.execute()
    assert res["total_matching"] == 1
    assert res["items"][0]["relative_path"] == "night_dark_blur.jpg"

    patch_res = view.to_patches().execute()
    assert patch_res["view_mode"] == "patches"
    assert patch_res["patch_count"] >= 2

    arrow_tbl = view.to_arrow()
    assert arrow_tbl.num_rows == 1
