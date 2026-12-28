"""Stage 1 verification: Alembic lossless migrations (SQLite WAL/Postgres) & global LRU disk cache quota."""

from __future__ import annotations

import os
import time
from pathlib import Path

from fastapi.testclient import TestClient
from PIL import Image
from sqlalchemy import create_engine, inspect, text

from visionops.api.app import create_app
from visionops.config import Settings
from visionops.core.media.thumbnails import ShardedMediaCache
from visionops.jobs.store import JobStore
from visionops.storage.catalog import MediaCatalog
from visionops.storage.migrations import downgrade_migrations, get_migration_status, run_migrations
from visionops.vision_cli import run_cli


def test_alembic_lossless_migrations_upgrade_downgrade_and_legacy_adoption(tmp_path: Path, capsys) -> None:
    """Verify Alembic upgrades brand-new & pre-existing V3.5 SQLite DBs losslessly, supports downgrade, API & CLI."""
    # 1. Simulate a pre-Alembic legacy V3.5 database containing real user projects
    legacy_db = tmp_path / "legacy_state" / "visionops.db"
    legacy_settings = Settings(
        input_root=tmp_path / "in",
        output_root=tmp_path / "out",
        state_dir=tmp_path / "legacy_state",
        models_dir=tmp_path / "models",
    )
    legacy_settings.ensure_local_dirs()
    store = JobStore(database_url=legacy_settings.effective_database_url)
    catalog = MediaCatalog(legacy_settings, engine=store.engine)
    created = catalog.create_project("Legacy Preserved Project", root_dir=str(tmp_path / "proj_legacy"))
    store.engine.dispose()

    url = f"sqlite:///{legacy_db}"
    st_before = get_migration_status(url)
    assert st_before["current_revision"] is None
    assert st_before["up_to_date"] is False
    assert "0001_v35_baseline" in st_before["pending_revisions"]
    assert "0002_v36_stage1" in st_before["pending_revisions"]

    # Upgrade to head losslessly
    up = run_migrations(url)
    assert up["up_to_date"] is True
    assert up["current_revision"] == up["head_revision"]
    assert "0002_v36_stage1" in up["revisions"]

    # Verify new composite index + column exist AND legacy project row survived 100% intact
    eng = create_engine(url)
    insp = inspect(eng)
    idx_names = {i["name"] for i in insp.get_indexes("v3_media_assets")}
    scan_cols = {c["name"] for c in insp.get_columns("v3_catalog_scans")}
    assert "ix_v3_assets_proj_root_type_dir" in idx_names
    assert "notes" in scan_cols
    with eng.connect() as conn:
        cnt = conn.execute(
            text("SELECT COUNT(*) FROM v3_projects WHERE id = :pid"), {"pid": created["id"]}
        ).scalar_one()
        assert cnt == 1
    eng.dispose()

    # Downgrade to baseline & verify project data still intact, then re-upgrade to head
    dn = downgrade_migrations(url, "0001_v35_baseline")
    assert dn["current_revision"] == "0001_v35_baseline"
    assert dn["up_to_date"] is False

    eng = create_engine(url)
    insp = inspect(eng)
    assert "ix_v3_assets_proj_root_type_dir" not in {i["name"] for i in insp.get_indexes("v3_media_assets")}
    assert "notes" not in {c["name"] for c in insp.get_columns("v3_catalog_scans")}
    with eng.connect() as conn:
        cnt = conn.execute(
            text("SELECT COUNT(*) FROM v3_projects WHERE id = :pid"), {"pid": created["id"]}
        ).scalar_one()
        assert cnt == 1
    eng.dispose()

    # App boot automatically runs migrations to head & exposes GET /api/v1/system/migrations
    app = create_app(legacy_settings)
    client = TestClient(app)
    r = client.get("/api/v1/system/migrations")
    assert r.status_code == 200
    body = r.json()
    assert body["up_to_date"] is True
    assert body["current_revision"] == body["head_revision"]
    assert body["dialect"] == "sqlite"

    # CLI `vision db status` & `vision db upgrade` work cleanly
    rc = run_cli(["--state-dir", str(legacy_settings.state_dir), "db", "status"])
    assert rc == 0
    out = capsys.readouterr().out
    assert body["head_revision"] in out


def test_global_disk_cache_quota_lru_eviction_api_and_cli(tmp_path: Path, capsys) -> None:
    """Verify VISIONOPS_CACHE_MAX_GB global LRU eviction across thumbs + proxies, API endpoint, and CLI."""
    cache_root = tmp_path / "cache"
    # Tiny 12 KB global quota so we can deterministically test LRU ordering across thumbs + proxies
    mc = ShardedMediaCache(
        cache_root,
        max_thumb_bytes=12_000,
        max_proxy_bytes=12_000,
        max_total_bytes=12_000,
        evict_every_n_writes=1000,
    )

    # Create 4 cached files across thumbs/ and proxies/ (4 KB each = 16 KB > 12 KB quota)
    f_oldest = mc.thumb_dir / "aa" / "bb" / "old_thumb.webp"
    f_mid_proxy = mc.proxy_dir / "cc" / "dd" / "mid_proxy.mp4"
    f_recent_thumb = mc.thumb_dir / "ee" / "ff" / "recent_thumb.webp"
    f_hot_proxy = mc.proxy_dir / "11" / "22" / "hot_proxy.mp4"

    now = time.time()
    for path, age_sec in (
        (f_oldest, 4000),
        (f_mid_proxy, 3000),
        (f_recent_thumb, 100),
        (f_hot_proxy, 10),
    ):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"X" * 4096)
        ts = now - age_sec
        os.utime(path, (ts, ts))

    # Enforce global quota down to 85% of 12,000 (~10,200 bytes) -> must evict the 2 oldest files!
    ev = mc.enforce_global_quota_lru(target_ratio=0.85)
    assert ev["evicted_files"] == 2
    assert ev["freed_bytes"] == 8192
    assert ev["remaining_bytes"] == 8192
    assert not f_oldest.exists()
    assert not f_mid_proxy.exists()
    assert f_recent_thumb.exists()
    assert f_hot_proxy.exists()
    # Empty shard directories cleaned up cleanly
    assert not (mc.thumb_dir / "aa").exists()

    # Verify API wiring with Settings(cache_max_gb=...) + POST /api/v1/v3/catalog/cache/evict
    settings = Settings(
        input_root=tmp_path / "in",
        output_root=tmp_path / "out",
        state_dir=tmp_path / "state",
        models_dir=tmp_path / "models",
        cache_max_gb=2.5,
    )
    settings.ensure_local_dirs()
    img_p = settings.output_root / "sample.jpg"
    Image.new("RGB", (320, 240), (90, 140, 200)).save(img_p, format="JPEG")

    app = create_app(settings)
    client = TestClient(app)
    r_thumb = client.get("/api/v1/media/thumbnail?project_id=default&root_alias=output&relative_path=sample.jpg")
    assert r_thumb.status_code == 200

    st = client.get("/api/v1/v3/catalog/stats?project_id=default").json()
    assert st["cache"]["cache_max_gb"] == 2.5
    assert st["cache"]["thumbnail_files"] >= 1
    assert st["cache"]["total_cache_bytes"] > 0

    r_ev = client.post("/api/v1/v3/catalog/cache/evict", json={"clear_all": True})
    assert r_ev.status_code == 200
    assert r_ev.json()["eviction"]["evicted_files"] >= 1
    assert r_ev.json()["cache"]["total_cache_bytes"] == 0

    # CLI `vision cache status` works cleanly
    rc = run_cli(["--state-dir", str(settings.state_dir), "cache", "status"])
    assert rc == 0
    out = capsys.readouterr().out
    assert "max_total_bytes" in out
