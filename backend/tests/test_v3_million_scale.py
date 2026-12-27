"""V3.0 Million-Scale Architecture Tests — WAL Catalog, Keyset Pagination, Sharded Cache & Projects."""

from __future__ import annotations

import subprocess
import time
from pathlib import Path

from fastapi.testclient import TestClient
from PIL import Image
from sqlalchemy import text
from sqlalchemy.orm import Session

from visionops.api.app import create_app
from visionops.config import Settings
from visionops.core.media.thumbnails import ShardedMediaCache
from visionops.jobs.store import JobStore
from visionops.jobs.worker import process_one_job
from visionops.storage.catalog import (
    DEFAULT_PROJECT_ID,
    AssetQueryFilter,
    MediaAssetRow,
    MediaCatalog,
    encode_cursor,
)


def _make_image(path: Path, size: tuple[int, int] = (320, 240), color: tuple[int, int, int] = (64, 120, 220)) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", size, color).save(path, format="JPEG", quality=88)


def _make_clip(path: Path, duration: int = 2, fps: int = 10) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            f"testsrc=duration={duration}:size=320x240:rate={fps}",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            str(path),
        ],
        check=True,
    )


def test_v3_100k_rows_keyset_pagination_stays_fast_at_deep_cursor(tmp_path: Path) -> None:
    """Prove SQLite WAL + composite B-Tree keyset pagination stays O(log N) even at 100k rows."""
    settings = Settings(
        input_root=tmp_path / "input",
        output_root=tmp_path / "output",
        state_dir=tmp_path / "state",
    )
    settings.ensure_local_dirs()
    catalog = MediaCatalog(settings)

    # Confirm WAL mode is active
    with catalog.engine.connect() as conn:
        mode = conn.execute(text("PRAGMA journal_mode;")).scalar()
        assert str(mode).lower() == "wal"

    # Bulk-insert 100,000 synthetic media records in 10k-row chunks (constant memory)
    t_ins = time.perf_counter()
    total_rows = 100_000
    chunk = 10_000
    base_mtime = 1_760_000_000_000_000_000
    with Session(catalog.engine) as session:
        for start in range(0, total_rows, chunk):
            batch = [
                {
                    "project_id": DEFAULT_PROJECT_ID,
                    "root_alias": "output",
                    "media_type": "image",
                    "relative_path": f"shard_{i // 1000:03d}/frame_{i:07d}.jpg",
                    "parent_dir": f"shard_{i // 1000:03d}",
                    "filename": f"frame_{i:07d}.jpg",
                    "filename_lower": f"frame_{i:07d}.jpg",
                    "extension": ".jpg",
                    "size_bytes": 40_000 + (i % 5000),
                    "mtime_ns": base_mtime + i * 1000,
                    "scan_generation": 1,
                }
                for i in range(start, start + chunk)
            ]
            session.bulk_insert_mappings(MediaAssetRow, batch)
        session.commit()
    insert_elapsed = time.perf_counter() - t_ins
    assert insert_elapsed < 15.0

    # Page 1 at start
    flt = AssetQueryFilter(project_id=DEFAULT_PROJECT_ID, root_alias="output", media_type="image", sort_by="id_asc")
    p1 = catalog.query_assets_keyset(flt, limit=60, include_total=False)
    assert p1["count"] == 60
    assert p1["has_more"] is True
    assert p1["next_cursor"] is not None
    assert p1["query_ms"] < 100.0

    # Deep cursor jump right to row 99,900 — O(log N) keyset lookup!
    deep_cursor = encode_cursor({"sort": "id_asc", "id": 99_900})
    p_deep = catalog.query_assets_keyset(flt, cursor=deep_cursor, limit=60, include_total=False)
    assert p_deep["count"] == 60
    assert p_deep["items"][0]["id"] == 99_901
    assert p_deep["has_more"] is True
    assert p_deep["query_ms"] < 100.0

    # Final page at tail (99,961..100,000)
    p_tail = catalog.query_assets_keyset(flt, cursor=p_deep["next_cursor"], limit=60, include_total=False)
    assert p_tail["count"] == 40
    assert p_tail["has_more"] is False
    assert p_tail["next_cursor"] is None

    # Verify mtime_desc keyset pagination produces zero overlap across consecutive pages
    flt_mtime = AssetQueryFilter(project_id=DEFAULT_PROJECT_ID, root_alias="output", media_type="image", sort_by="mtime_desc")
    m1 = catalog.query_assets_keyset(flt_mtime, limit=50, include_total=False)
    m2 = catalog.query_assets_keyset(flt_mtime, cursor=m1["next_cursor"], limit=50, include_total=False)
    ids1 = {x["id"] for x in m1["items"]}
    ids2 = {x["id"] for x in m2["items"]}
    assert ids1.isdisjoint(ids2)
    assert m1["items"][0]["mtime_ns"] > m2["items"][0]["mtime_ns"]

    # Verify folder facet aggregation returns top shards quickly
    folders = catalog.list_folders(project_id=DEFAULT_PROJECT_ID, root_alias="output", media_type="image", limit=20)
    assert len(folders) == 20
    assert folders[0]["count"] == 1000


def test_v3_streaming_directory_scan_incremental_and_prune(tmp_path: Path) -> None:
    settings = Settings(
        input_root=tmp_path / "input",
        output_root=tmp_path / "output",
        state_dir=tmp_path / "state",
    )
    settings.ensure_local_dirs()
    app = create_app(settings)
    client = TestClient(app)

    # Create 12 images across 2 subfolders
    for i in range(7):
        _make_image(settings.output_root / "cam_a" / f"img_{i:03d}.jpg")
    for i in range(5):
        _make_image(settings.output_root / "cam_b" / f"img_{i:03d}.jpg")

    r_scan1 = client.post("/api/v1/v3/catalog/scan", json={"root_alias": "output", "media_type": "image"})
    assert r_scan1.status_code == 200
    assert r_scan1.json()["scan"]["files_scanned"] == 12
    assert r_scan1.json()["scan"]["files_added"] == 12

    # Query folder facets & search
    r_folders = client.get("/api/v1/v3/catalog/folders?root_alias=output&media_type=image")
    assert r_folders.status_code == 200
    folder_map = {f["relative_dir"]: f["count"] for f in r_folders.json()["items"]}
    assert folder_map == {"cam_a": 7, "cam_b": 5}

    # Delete 2 files & add 1 new file -> incremental scan prunes deleted cleanly
    (settings.output_root / "cam_b" / "img_000.jpg").unlink()
    (settings.output_root / "cam_b" / "img_001.jpg").unlink()
    _make_image(settings.output_root / "cam_a" / "img_new.jpg")

    r_scan2 = client.post("/api/v1/v3/catalog/scan", json={"root_alias": "output", "media_type": "image"})
    assert r_scan2.status_code == 200
    assert r_scan2.json()["scan"]["files_scanned"] == 11
    assert r_scan2.json()["scan"]["files_removed"] == 2

    r_assets = client.get("/api/v1/v3/catalog/assets?root_alias=output&media_type=image&q=img_new")
    assert r_assets.status_code == 200
    assert r_assets.json()["count"] == 1
    assert r_assets.json()["items"][0]["name"] == "img_new.jpg"


def test_v3_multi_project_isolation_and_root_safety(tmp_path: Path) -> None:
    settings = Settings(
        input_root=tmp_path / "input",
        output_root=tmp_path / "output",
        state_dir=tmp_path / "state",
    )
    settings.ensure_local_dirs()
    app = create_app(settings)
    client = TestClient(app)

    # Create an isolated project
    r_create = client.post(
        "/api/v1/v3/projects",
        json={"name": "Factory Line B", "description": "Isolated industrial camera dataset"},
    )
    assert r_create.status_code == 201
    proj = r_create.json()["project"]
    assert proj["slug"] == "factory-line-b"

    # Put different files into default workspace vs factory-line-b
    _make_image(settings.output_root / "default_only.jpg")
    _make_image(Path(proj["output_root_path"]) / "line_b_frame_01.jpg")
    _make_image(Path(proj["output_root_path"]) / "line_b_frame_02.jpg")

    assert client.post("/api/v1/v3/catalog/scan", json={"project_id": "default", "root_alias": "output"}).status_code == 200
    assert client.post("/api/v1/v3/catalog/scan", json={"project_id": "factory-line-b", "root_alias": "output"}).status_code == 200

    r_def = client.get("/api/v1/v3/catalog/assets?project_id=default&root_alias=output&media_type=image")
    r_proj = client.get("/api/v1/v3/catalog/assets?project_id=factory-line-b&root_alias=output&media_type=image")
    assert [i["name"] for i in r_def.json()["items"]] == ["default_only.jpg"]
    assert sorted(i["name"] for i in r_proj.json()["items"]) == ["line_b_frame_01.jpg", "line_b_frame_02.jpg"]

    # Path traversal blocked inside project thumbnail endpoint
    r_escape = client.get("/api/v1/media/thumbnail?project_id=factory-line-b&root_alias=output&relative_path=../../evil.jpg")
    assert r_escape.status_code == 400

    # Cannot delete default project, can delete custom project
    assert client.delete("/api/v1/v3/projects/default").status_code == 400
    assert client.delete("/api/v1/v3/projects/factory-line-b").status_code == 200


def test_v3_sharded_webp_thumbnail_etag_304_and_lru_eviction(tmp_path: Path) -> None:
    settings = Settings(
        input_root=tmp_path / "input",
        output_root=tmp_path / "output",
        state_dir=tmp_path / "state",
    )
    settings.ensure_local_dirs()
    app = create_app(settings)
    client = TestClient(app)

    _make_image(settings.output_root / "hi_res.jpg", size=(1600, 1200))

    # First fetch: cache MISS -> generates sharded WebP thumbnail with ETag
    r1 = client.get("/api/v1/media/thumbnail?root_alias=output&relative_path=hi_res.jpg&w=256&fmt=webp")
    assert r1.status_code == 200
    assert r1.headers["content-type"] == "image/webp"
    assert r1.headers["x-visionops-cache"] == "MISS"
    etag = r1.headers["etag"]
    assert "immutable" in r1.headers["cache-control"]

    # Verify 2-level hex sharding on disk (thumbs/<ab>/<cd>/<hash>.webp)
    thumbs = list((settings.state_dir / "cache" / "thumbs").rglob("*.webp"))
    assert len(thumbs) == 1
    assert len(thumbs[0].relative_to(settings.state_dir / "cache" / "thumbs").parts) == 3

    # Second fetch with If-None-Match -> 304 Not Modified!
    r2 = client.get(
        "/api/v1/media/thumbnail?root_alias=output&relative_path=hi_res.jpg&w=256&fmt=webp",
        headers={"If-None-Match": etag},
    )
    assert r2.status_code == 304

    # Third fetch without If-None-Match -> disk cache HIT!
    r3 = client.get("/api/v1/media/thumbnail?root_alias=output&relative_path=hi_res.jpg&w=256&fmt=webp")
    assert r3.status_code == 200
    assert r3.headers["x-visionops-cache"] == "HIT"

    # Test LRU eviction cap directly
    cache = ShardedMediaCache(tmp_path / "lru_cache")
    for i in range(10):
        p = tmp_path / f"src_{i}.jpg"
        _make_image(p, size=(800, 600), color=(i * 20, 80, 150))
        cache.get_or_create_image_thumbnail(p, width=320, fmt="webp")
    before_bytes = cache.get_cache_stats()["thumbnail_bytes"]
    assert before_bytes > 0
    ev = cache.evict_directory_lru(cache.thumb_dir, max_bytes=before_bytes // 2)
    assert ev["evicted_files"] >= 1
    assert ev["remaining_bytes"] <= before_bytes // 2


def test_v3_video_poster_proxy_and_cached_ffprobe(tmp_path: Path) -> None:
    settings = Settings(
        input_root=tmp_path / "input",
        output_root=tmp_path / "output",
        state_dir=tmp_path / "state",
    )
    settings.ensure_local_dirs()
    _make_clip(settings.input_root / "clip_01.mp4", duration=2, fps=10)

    app = create_app(settings)
    client = TestClient(app)

    # First cached probe -> MISS, runs ffprobe & stores in SQLite catalog
    p1 = client.post("/api/v1/v3/videos/probe-cached", json={"root_alias": "input", "relative_path": "clip_01.mp4"})
    assert p1.status_code == 200
    assert p1.json()["cache_hit"] is False
    assert p1.json()["metadata"]["width"] == 320
    assert p1.json()["metadata"]["height"] == 240

    # Second probe -> HIT straight from SQLite WAL without running ffprobe!
    p2 = client.post("/api/v1/v3/videos/probe-cached", json={"root_alias": "input", "relative_path": "clip_01.mp4"})
    assert p2.status_code == 200
    assert p2.json()["cache_hit"] is True
    assert p2.json()["metadata"]["width"] == 320

    # Video Poster thumbnail (WebP + ETag 304)
    vp1 = client.get("/api/v1/media/poster?root_alias=input&relative_path=clip_01.mp4&w=240")
    assert vp1.status_code == 200
    assert vp1.headers["content-type"] == "image/webp"
    vp2 = client.get(
        "/api/v1/media/poster?root_alias=input&relative_path=clip_01.mp4&w=240",
        headers={"If-None-Match": vp1.headers["etag"]},
    )
    assert vp2.status_code == 304

    # On-demand 720p web proxy MP4
    px = client.get("/api/v1/media/proxy?root_alias=input&relative_path=clip_01.mp4&max_height=240")
    assert px.status_code == 200
    assert px.headers["content-type"] == "video/mp4"
    assert len(px.content) > 1000


def test_v3_catalog_backed_streaming_batch_transform_no_path_limit(tmp_path: Path) -> None:
    """Verify catalog.batch_transform streams through indexed chunks with O(chunk_size) RAM."""
    settings = Settings(
        input_root=tmp_path / "input",
        output_root=tmp_path / "output",
        state_dir=tmp_path / "state",
    )
    settings.ensure_local_dirs()
    for i in range(60):
        _make_image(settings.output_root / "raw_dataset" / f"sub_{i % 3}" / f"f_{i:04d}.jpg", size=(200, 150))

    app = create_app(settings)
    client = TestClient(app)

    # Scan into catalog first
    sc = client.post("/api/v1/v3/catalog/scan", json={"root_alias": "output", "media_type": "image"})
    assert sc.status_code == 200
    assert sc.json()["scan"]["files_scanned"] == 60

    # Submit streaming batch transform using ONLY a catalog filter (zero source_paths list!)
    r_job = client.post(
        "/api/v1/v3/catalog/jobs/batch-transform",
        json={
            "input_root_alias": "output",
            "output_root_alias": "output",
            "output_relative_dir": "v3_resized_webp",
            "parent_dir": "raw_dataset",
            "chunk_size": 15,
            "resize_mode": "letterbox",
            "width": 128,
            "height": 128,
            "output_format": "webp",
        },
    )
    assert r_job.status_code == 202
    assert r_job.json()["matched_total"] == 60
    job_id = r_job.json()["job"]["id"]

    # Execute via durable worker
    store = JobStore(database_url=settings.effective_database_url)
    assert process_one_job(settings, store, worker_id="v3-scale-worker") is True

    final_job = store.get_job(job_id)
    assert final_job is not None
    assert final_job["status"] == "completed"
    assert final_job["result"]["total_images_processed"] == 60
    assert final_job["result"]["chunks_processed"] == 4
    outputs = list((settings.output_root / "v3_resized_webp").glob("*.webp"))
    assert len(outputs) == 60
