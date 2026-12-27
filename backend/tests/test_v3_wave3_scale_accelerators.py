"""End-to-End Tests for V3.5 Wave 3: Scale Ingestion, FAISS/BLAS ANN, Dual-Pass VL Funnel, Local OCR, Shard Streamer & Ray Data."""

from __future__ import annotations

import io
import json
from contextlib import redirect_stdout
from pathlib import Path

import numpy as np
from fastapi.testclient import TestClient
from PIL import Image, ImageDraw

from visionops.api.app import create_app
from visionops.config import Settings
from visionops.storage.sharding import export_webdataset_shards
from visionops.storage.streaming_and_ray import DeterministicShardStreamer
from visionops.vision_cli import run_cli


def _make_rich_img(path: Path, seed: int, size: tuple[int, int] = (320, 240), add_corner_text: bool = False) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    arr = rng.integers(30, 220, size=(size[1], size[0], 3), dtype=np.uint8)
    img = Image.fromarray(arr, mode="RGB")
    draw = ImageDraw.Draw(img)
    draw.rectangle([30, 30, 140, 150], fill=(20, 180, 240), outline=(255, 255, 255), width=3)
    if add_corner_text:
        # High-contrast alternating strokes in top-left watermark region
        for x in range(4, 78, 3):
            draw.line([(x, 4), (x, 34)], fill=(255, 255, 255) if (x // 3) % 2 == 0 else (0, 0, 0), width=1)
    img.save(path, format="PNG")
    return path


def _make_flat_img(path: Path, color: tuple[int, int, int] = (120, 120, 120), size: tuple[int, int] = (320, 240)) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", size, color).save(path, format="PNG")
    return path


def _test_client(tmp_path: Path) -> tuple[TestClient, Settings]:
    cfg = Settings(
        input_root=tmp_path / "data" / "input",
        output_root=tmp_path / "data" / "output",
        state_dir=tmp_path / "var" / "state",
        models_dir=tmp_path / "models",
    )
    cfg.ensure_local_dirs()
    app = create_app(cfg)
    return TestClient(app), cfg


def test_wave3_metadata_first_filter_and_async_in_ram_ingest(tmp_path: Path) -> None:
    client, cfg = _test_client(tmp_path)

    # 1. Metadata-First Filter (F010)
    rows = [
        {"url": "https://cdn.example.org/a.jpg", "caption": "Clear forklift driving in warehouse aisle", "width": 1280, "height": 720, "pwatermark": 0.05},
        {"url": "https://www.shutterstock.com/bad.jpg", "caption": "Valid length caption here", "width": 1280, "height": 720, "pwatermark": 0.1},
        {"url": "https://cdn.example.org/a.jpg", "caption": "Duplicate URL", "width": 1280, "height": 720},
        {"url": "https://cdn.example.org/tiny.png", "caption": "Too small resolution image", "width": 64, "height": 64},
        {"url": "https://cdn.example.org/short.jpg", "caption": "hi", "width": 640, "height": 480},
        {"url": "https://cdn.example.org/wm.webp", "caption": "Indoor hallway photograph", "width": 640, "height": 480, "pwatermark": 0.85},
        {"url": "https://cdn.example.org/good2.webp", "caption": "Autonomous vehicle camera frame at intersection", "width": 1920, "height": 1080, "pwatermark": 0.02},
    ]
    r_mf = client.post(
        "/api/v1/v3/scale/metadata-filter",
        json={"project_id": "default", "records": rows, "output_relative_dir": "meta_filtered"},
    )
    assert r_mf.status_code == 200, r_mf.text
    mf = r_mf.json()
    assert mf["total_rows"] == 7
    assert mf["kept_rows"] == 2
    assert mf["dropped_by_reason"]["blocked_domain"] == 1
    assert mf["dropped_by_reason"]["duplicate_url"] == 1
    assert mf["dropped_by_reason"]["below_min_resolution"] == 1
    assert mf["dropped_by_reason"]["caption_too_short_or_long"] == 1
    assert mf["dropped_by_reason"]["watermark_or_nsfw_score"] == 1
    assert Path(mf["jsonl_path"]).exists()

    # 2. High-Concurrency Async Fetcher + In-RAM Resizer + SSRF Guard (F011)
    src_a = _make_rich_img(cfg.output_root / "src_ingest" / "img_a.png", seed=1, size=(512, 384))
    src_dup = _make_rich_img(cfg.output_root / "src_ingest" / "img_dup.png", seed=1, size=(512, 384))
    assert src_a.exists() and src_dup.exists()

    r_ing = client.post(
        "/api/v1/v3/scale/async-ingest",
        json={
            "project_id": "default",
            "sources": [
                {"sample_id": "item_a", "relative_path": "src_ingest/img_a.png", "root_alias": "output"},
                {"sample_id": "item_dup", "relative_path": "src_ingest/img_dup.png", "root_alias": "output"},
                {"sample_id": "ssrf_blocked", "url": "http://127.0.0.1:9999/internal.jpg"},
            ],
            "max_edge": 128,
            "output_format": "webp",
            "output_relative_dir": "ingested_webp",
            "concurrency": 8,
        },
    )
    assert r_ing.status_code == 200, r_ing.text
    ing = r_ing.json()
    assert ing["ingested"] == 2
    assert ing["failed"] == 1  # SSRF loopback blocked!
    assert "SSRF" in ing["errors"][0]["error"]
    assert ing["deduplicated_hits"] == 1
    assert all(max(it["width"], it["height"]) <= 128 for it in ing["items"])


def test_wave3_ann_dedup_dual_pass_vl_funnel_and_recaption_ocr(tmp_path: Path) -> None:
    client, cfg = _test_client(tmp_path)
    out = cfg.output_root / "curate_set"
    # 4 flat low-detail images + 4 rich high-detail images (2 identical for ANN dedup + 1 watermarked)
    for i in range(4):
        _make_flat_img(out / f"flat_{i}.png", color=(80 + i * 10, 80 + i * 10, 80 + i * 10))
    _make_rich_img(out / "rich_1.png", seed=101)
    _make_rich_img(out / "rich_1_dup.png", seed=101)
    _make_rich_img(out / "rich_2.png", seed=202)
    _make_rich_img(out / "rich_wm.png", seed=303, add_corner_text=True)

    # F112: Accelerated ANN Dedup
    r_ann = client.post(
        "/api/v1/v3/scale/ann-dedup",
        json={"project_id": "default", "similarity_threshold": 0.96, "auto_index": True},
    )
    assert r_ann.status_code == 200, r_ann.text
    ann = r_ann.json()
    assert ann["total_vectors"] == 8
    assert ann["duplicate_clusters_count"] >= 1
    assert ann["backend"] in {"faiss_ivf_pq", "faiss_flat_ip", "numpy_chunked_blas"}

    # F111: Dual-Pass VL Curation Funnel (Pass 1 drops ~50% flat images; Pass 2 runs only on survivors)
    r_vl = client.post(
        "/api/v1/v3/scale/vl-funnel",
        json={
            "project_id": "default",
            "parent_dir": "curate_set",
            "target_prompt": "High Quality Sharp Industrial Scene",
            "pass1_drop_ratio": 0.50,
            "pass2_min_score": 0.20,
        },
    )
    assert r_vl.status_code == 200, r_vl.text
    vl = r_vl.json()
    assert vl["total_images"] == 8
    assert vl["pass1_survivors"] == 4
    assert vl["gpu_compute_saved_pct"] == 50.0
    assert vl["siglip2_text_spec"]["lowercased"] is True
    assert vl["siglip2_text_spec"]["max_length"] == 64
    assert vl["siglip2_text_spec"]["padding"] == "max_length"

    # F113: Local VLM Recaption + Watermark/Text Overlay Detector
    r_rc = client.post(
        "/api/v1/v3/scale/recaption-ocr",
        json={"project_id": "default", "parent_dir": "curate_set", "output_relative_dir": "recap_out"},
    )
    assert r_rc.status_code == 200, r_rc.text
    rc = r_rc.json()
    assert rc["processed_count"] == 8
    assert rc["watermarks_flagged"] >= 1
    assert Path(rc["jsonl_path"]).exists()


def test_wave3_crash_resumable_shard_streamer_and_distributed_hash(tmp_path: Path) -> None:
    client, cfg = _test_client(tmp_path)
    img_dir = cfg.output_root / "shard_src"
    items = []
    for i in range(10):
        p = _make_rich_img(img_dir / f"frame_{i:03d}.png", seed=500 + i, size=(240, 180))
        items.append({"abs_path": str(p), "relative_path": f"shard_src/frame_{i:03d}.png", "root_alias": "output"})

    shards_out = cfg.output_root / "my_shards"
    exp = export_webdataset_shards(items=items, output_dir=shards_out, shard_max_mb=0.18, deduplicate_exact=False)
    assert exp["roi"]["shard_count"] >= 2

    # Reference full deterministic epoch order
    full_keys = [s["key"] for s in DeterministicShardStreamer(shards_out, seed=99, epoch=0)]
    assert len(full_keys) == 10

    # Simulate crash after 4 samples -> save atomic checkpoint -> resume with zero duplicates & zero skips
    cp_path = tmp_path / "resume_cp.json"
    part1: list[str] = []
    s1 = DeterministicShardStreamer(shards_out, seed=99, epoch=0)
    for sample in s1:
        part1.append(sample["key"])
        if len(part1) == 4:
            s1.save_checkpoint(cp_path)
            break

    s2 = DeterministicShardStreamer.from_checkpoint(cp_path)
    part2 = [sample["key"] for sample in s2]
    assert part1 + part2 == full_keys
    assert len(set(part1) & set(part2)) == 0

    # REST API stream-probe + distributed-hash + accelerators inventory
    r_pr = client.post(
        "/api/v1/v3/scale/stream-probe",
        json={"project_id": "default", "shards_relative_dir": "my_shards", "seed": 99},
    )
    assert r_pr.status_code == 200, r_pr.text
    assert r_pr.json()["samples_streamed"] == 10

    r_dh = client.post(
        "/api/v1/v3/scale/distributed-hash",
        json={"project_id": "default", "parent_dir": "shard_src", "workers": 4},
    )
    assert r_dh.status_code == 200, r_dh.text
    assert r_dh.json()["files_processed"] == 10
    assert r_dh.json()["unique_digests"] == 10

    r_acc = client.get("/api/v1/v3/scale/accelerators")
    assert r_acc.status_code == 200
    assert r_acc.json()["license"] == "Apache-2.0"
    assert r_acc.json()["total_accelerators"] == 10


def test_wave3_unified_vision_cli_scale_commands(tmp_path: Path) -> None:
    in_dir = tmp_path / "in"
    out_dir = tmp_path / "out"
    state_dir = tmp_path / "state"
    for i in range(4):
        _make_rich_img(out_dir / "imgs" / f"i_{i}.png", seed=10 + i)
    base = ["--input-root", str(in_dir), "--output-root", str(out_dir), "--state-dir", str(state_dir)]

    def _run(extra: list[str]) -> tuple[int, dict]:
        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = run_cli(base + extra)
        return rc, json.loads(buf.getvalue())

    rc, acc = _run(["accelerators"])
    assert rc == 0 and acc["license"] == "Apache-2.0"

    meta_file = tmp_path / "meta.jsonl"
    meta_file.write_text(
        json.dumps({"url": "https://cdn.example.org/ok.jpg", "caption": "Valid caption here", "width": 512, "height": 512})
        + "\n"
        + json.dumps({"url": "https://shutterstock.com/no.jpg", "caption": "Blocked stock", "width": 512, "height": 512})
        + "\n",
        encoding="utf-8",
    )
    rc, mf = _run(["filter-meta", str(meta_file)])
    assert rc == 0 and mf["kept_rows"] == 1 and mf["dropped_rows"] == 1

    rc, vl = _run(["vl-funnel", "--dir", "imgs", "--drop-ratio", "0.5"])
    assert rc == 0 and vl["total_images"] == 4 and vl["pass1_survivors"] == 2

    rc, rec = _run(["recaption", "--dir", "imgs"])
    assert rc == 0 and rec["processed_count"] == 4

    rc, dh = _run(["dist-hash", str(out_dir / "imgs"), "--workers", "2"])
    assert rc == 0 and dh["files_processed"] == 4
