"""Real-Hardware Speed, Latency & Peak-RSS Benchmark Suite (ADVANCED_FEATURES.md Section 9 · Apache-2.0).

Always measures actual wall-clock timings, throughput, and process memory on the local host.
Never fabricates or hardcodes benchmark numbers.
"""

from __future__ import annotations

import importlib.util
import json
import os
import platform
import sys
import tempfile
import time
import tracemalloc
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal

import numpy as np
from PIL import Image

from visionops.core.curation.scale_accelerators import accelerated_ann_dedup
from visionops.core.curation.scale_ingest import filter_metadata_archive
from visionops.core.evaluation.frontier_eval import audit_quantization_parity, evaluate_slice_regression
from visionops.storage.sharding import ContentAddressedBlobStore, export_webdataset_shards
from visionops.storage.streaming_and_ray import DeterministicShardStreamer, get_scale_accelerators_status
from visionops.storage.vcs import VisionVCSRepo

PROFILE_PRESETS: dict[str, dict[str, int]] = {
    "quick": {"num_images": 80, "image_edge": 256, "meta_rows": 5_000, "ann_vectors": 400, "eval_boxes": 200},
    "standard": {"num_images": 250, "image_edge": 384, "meta_rows": 100_000, "ann_vectors": 2_000, "eval_boxes": 1_000},
}


def _collect_hardware_profile() -> dict[str, Any]:
    cuda_available = False
    mps_available = False
    gpu_name: str | None = None
    torch_ver: str | None = None
    if importlib.util.find_spec("torch") is not None:
        try:
            import torch  # type: ignore[import-not-found]

            torch_ver = str(getattr(torch, "__version__", "unknown"))
            cuda_available = bool(torch.cuda.is_available())
            if cuda_available:
                gpu_name = str(torch.cuda.get_device_name(0))
            mps_available = bool(getattr(torch.backends, "mps", None) and torch.backends.mps.is_available())
        except Exception:
            pass

    rss_mb = _current_rss_mb()
    return {
        "measured_at_utc": datetime.now(timezone.utc).isoformat(),
        "os": platform.system(),
        "os_release": platform.release(),
        "arch": platform.machine(),
        "cpu_cores": os.cpu_count() or 1,
        "python_version": platform.python_version(),
        "torch_version": torch_ver,
        "cuda_available": cuda_available,
        "mps_available": mps_available,
        "gpu_name": gpu_name,
        "process_rss_mb": rss_mb,
        "accelerators": {
            i["package"]: i["version"] if i["installed"] else None
            for i in get_scale_accelerators_status()["items"]
        },
    }


def _current_rss_mb() -> float:
    try:
        import resource

        usage = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        # macOS returns bytes; Linux returns kilobytes
        divisor = (1024 * 1024) if sys.platform == "darwin" else 1024
        return round(usage / divisor, 2)
    except Exception:
        return 0.0


def run_frontier_benchmarks(
    *,
    profile: Literal["quick", "standard"] = "quick",
    output_json_path: Path | None = None,
    output_md_path: Path | None = None,
) -> dict[str, Any]:
    """Execute end-to-end real hardware benchmarks across Stages 1–5 inside an isolated temp workspace."""
    if profile not in PROFILE_PRESETS:
        raise ValueError(f"Unknown benchmark profile {profile!r}. Allowed: {tuple(PROFILE_PRESETS.keys())}")
    params = PROFILE_PRESETS[profile]
    hw = _collect_hardware_profile()
    t_all = time.perf_counter()

    with tempfile.TemporaryDirectory(prefix="visionops_bench_") as td:
        root = Path(td)
        img_dir = root / "images"
        img_dir.mkdir(parents=True, exist_ok=True)

        # Generate deterministic synthetic images for I/O benchmarks
        edge = params["image_edge"]
        num_imgs = params["num_images"]
        rng = np.random.default_rng(42)
        img_pairs: list[tuple[Path, str]] = []
        shard_items: list[dict[str, Any]] = []
        for i in range(num_imgs):
            arr = rng.integers(0, 255, size=(edge, edge, 3), dtype=np.uint8)
            p = img_dir / f"img_{i:05d}.jpg"
            Image.fromarray(arr, mode="RGB").save(p, format="JPEG", quality=85)
            rel = f"images/img_{i:05d}.jpg"
            img_pairs.append((p, rel))
            shard_items.append({"abs_path": str(p), "relative_path": rel, "root_alias": "output"})

        # 1. CAS Blob Ingestion: BLAKE2b vs SHA-256 (and BLAKE3 if installed)
        hashing_results: dict[str, Any] = {}
        algos = ["blake2b", "sha256"]
        if importlib.util.find_spec("blake3") is not None:
            algos.insert(0, "blake3")
        for algo in algos:
            bs = ContentAddressedBlobStore(root / f"blobs_{algo}")
            res = bs.ingest_files(img_pairs, algorithm=algo)
            hashing_results[algo] = {
                "files": res["files_ingested"],
                "raw_mb": round(res["raw_bytes_ingested"] / (1024 * 1024), 3),
                "elapsed_ms": round(res["elapsed_seconds"] * 1000.0, 2),
                "throughput_mb_per_sec": res["throughput_mb_per_sec"],
                "images_per_sec": round(res["files_ingested"] / max(res["elapsed_seconds"], 1e-4), 1),
            }

        # 2. Metadata-First Filter + Polars Parquet Export + Peak Traced RAM
        meta_n = params["meta_rows"]
        meta_rows = [
            {
                "url": f"https://{'shutterstock.com' if i % 10 == 0 else 'cdn.example.org'}/sample_{i}.jpg",
                "caption": "ok" if i % 11 == 0 else f"High-resolution industrial warehouse scene frame #{i}",
                "width": 64 if i % 13 == 0 else 1280,
                "height": 64 if i % 13 == 0 else 720,
                "pwatermark": 0.9 if i % 17 == 0 else 0.04,
            }
            for i in range(meta_n)
        ]
        tracemalloc.start()
        mf = filter_metadata_archive(records=meta_rows, output_dir=root / "meta_out")
        _, peak_py_bytes = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        metadata_bench = {
            "engine": mf["engine"],
            "total_rows": mf["total_rows"],
            "kept_rows": mf["kept_rows"],
            "bandwidth_saved_pct": mf["bandwidth_saved_pct"],
            "elapsed_ms": round(mf["elapsed_seconds"] * 1000.0, 2),
            "rows_per_sec": mf["rows_per_second"],
            "peak_traced_py_mb": round(peak_py_bytes / (1024 * 1024), 2),
            "parquet_written": mf["parquet_path"] is not None,
        }

        # 3. ANN Deduplication (FAISS IVF-PQ / Chunked BLAS)
        ann_n = params["ann_vectors"]
        vecs = rng.standard_normal((ann_n, 128)).astype(np.float32)
        # Inject 10% near-duplicates
        dup_k = max(1, ann_n // 10)
        vecs[-dup_k:] = vecs[:dup_k] + rng.normal(0.0, 0.01, size=(dup_k, 128)).astype(np.float32)
        ann_assets = [{"asset_id": i, "relative_path": f"vec_{i:05d}.jpg"} for i in range(ann_n)]
        ann = accelerated_ann_dedup(assets=ann_assets, vectors=vecs, similarity_threshold=0.95)
        ann_bench = {
            "backend": ann["backend"],
            "vectors": ann["total_vectors"],
            "dim": ann["dim"],
            "duplicate_clusters": ann["duplicate_clusters_count"],
            "elapsed_ms": ann["elapsed_ms"],
            "vectors_per_sec": ann["vectors_per_second"],
        }

        # 4. WebDataset .tar Sharding & Crash-Resumable Streaming (F050 / F051)
        shards_dir = root / "shards_out"
        sh = export_webdataset_shards(
            items=shard_items,
            output_dir=shards_dir,
            shard_max_mb=1.0,
            deduplicate_exact=False,
        )
        t_st = time.perf_counter()
        streamed = 0
        stream_bytes = 0
        for sample in DeterministicShardStreamer(shards_dir, seed=42, epoch=0, prefetch_size=64):
            streamed += 1
            stream_bytes += len(sample.get("media_bytes") or b"")
        st_elapsed = max(time.perf_counter() - t_st, 1e-4)
        sharding_bench = {
            "samples_packed": sh["roi"]["curated_samples"],
            "shard_count": sh["roi"]["shard_count"],
            "pack_elapsed_ms": round(sh["roi"]["elapsed_seconds"] * 1000.0, 2),
            "pack_samples_per_sec": sh["roi"]["throughput_samples_per_sec"],
            "stream_samples": streamed,
            "stream_elapsed_ms": round(st_elapsed * 1000.0, 2),
            "stream_samples_per_sec": round(streamed / st_elapsed, 1),
            "stream_mb_per_sec": round((stream_bytes / (1024 * 1024)) / st_elapsed, 2),
        }

        # 5. VisionVCS Atomic Commit & Semantic Diff (F020 / F060)
        vcs = VisionVCSRepo(root / "vcs_repo", blob_store=ContentAddressedBlobStore(root / "vcs_blobs"))
        vcs.stage_directory(img_dir, split="train")
        t_c = time.perf_counter()
        c1 = vcs.commit(message="Benchmark initial commit")
        commit_ms = round((time.perf_counter() - t_c) * 1000.0, 2)
        vcs.stage_samples(
            [
                {
                    "sample_id": "img_00000.jpg",
                    "merge_metadata": True,
                    "metadata": {"audited": True},
                    "annotations": [{"ann_id": "b1", "kind": "bbox", "class_name": "car", "bbox_xyxy": [10, 10, 90, 90]}],
                }
            ]
        )
        c2 = vcs.commit(message="Benchmark annotation update")
        t_d = time.perf_counter()
        diff_res = vcs.diff(c1["commit_id"], c2["commit_id"])
        diff_ms = round((time.perf_counter() - t_d) * 1000.0, 2)
        vcs_bench = {
            "samples_committed": c1["stats"]["sample_count"],
            "commit_elapsed_ms": commit_ms,
            "semantic_diff_elapsed_ms": diff_ms,
            "diff_changes_detected": diff_res["summary"]["annotation_changed"] + diff_res["summary"]["metadata_changed"],
        }

        # 6. Post-Training Audits: Slice Regression Matrix + Quantization Parity (F130 / F133)
        n_boxes = params["eval_boxes"]
        gt = [
            {
                "label": "car" if i % 2 == 0 else "person",
                "box_xyxy": [float((i % 20) * 10), float((i // 20) * 10), float((i % 20) * 10 + 40), float((i // 20) * 10 + 40)],
                "tags": ["night" if i % 3 == 0 else "day"],
            }
            for i in range(n_boxes)
        ]
        preds_a = [{**g, "score": 0.91} for g in gt]
        preds_b = [{**g, "box_xyxy": [g["box_xyxy"][0] + 1.0, g["box_xyxy"][1] + 1.0, g["box_xyxy"][2] + 1.0, g["box_xyxy"][3] + 1.0], "score": 0.89} for g in gt]

        t_reg = time.perf_counter()
        reg = evaluate_slice_regression(ground_truth=gt, model_a_predictions=preds_a, model_b_predictions=preds_b)
        reg_ms = round((time.perf_counter() - t_reg) * 1000.0, 2)

        t_par = time.perf_counter()
        par = audit_quantization_parity(fp32_predictions=preds_a, quantized_predictions=preds_b, ground_truth=gt)
        par_ms = round((time.perf_counter() - t_par) * 1000.0, 2)
        eval_bench = {
            "boxes_evaluated": n_boxes,
            "slice_regression_ms": reg_ms,
            "slice_regression_gate": reg["overall_gate"],
            "quantization_parity_ms": par_ms,
            "quantization_parity_gate": par["gate_status"],
        }

    total_elapsed = round(time.perf_counter() - t_all, 3)
    hw["peak_rss_mb_after_run"] = _current_rss_mb()

    report = {
        "profile": profile,
        "total_elapsed_seconds": total_elapsed,
        "hardware": hw,
        "benchmarks": {
            "cas_hashing": hashing_results,
            "metadata_filter": metadata_bench,
            "ann_dedup": ann_bench,
            "webdataset_sharding_and_stream": sharding_bench,
            "visionvcs_commit_and_diff": vcs_bench,
            "post_training_audits": eval_bench,
        },
    }
    md_text = render_markdown_report(report)
    report["markdown_summary"] = md_text

    if output_json_path is not None:
        output_json_path.resolve().parent.mkdir(parents=True, exist_ok=True)
        output_json_path.resolve().write_text(json.dumps(report, indent=2), encoding="utf-8")
    if output_md_path is not None:
        output_md_path.resolve().parent.mkdir(parents=True, exist_ok=True)
        output_md_path.resolve().write_text(md_text, encoding="utf-8")

    return report


def render_markdown_report(report: dict[str, Any]) -> str:
    hw = report["hardware"]
    b = report["benchmarks"]
    h_rows = []
    for algo, m in b["cas_hashing"].items():
        h_rows.append(
            f"| CAS Ingestion (`{algo}`) | {m['files']} imgs ({m['raw_mb']} MB) | **{m['throughput_mb_per_sec']} MB/s** ({m['images_per_sec']} img/s) | {m['elapsed_ms']} ms |"
        )
    mf = b["metadata_filter"]
    ann = b["ann_dedup"]
    sh = b["webdataset_sharding_and_stream"]
    vcs = b["visionvcs_commit_and_diff"]
    ev = b["post_training_audits"]

    lines = [
        f"### VisionOps Studio V3.5 — Measured Hardware Benchmark (`{report['profile']}` profile)",
        "",
        f"- **Host:** `{hw['os']} {hw['os_release']}` ({hw['arch']}) · **{hw['cpu_cores']} CPU cores** · Python `{hw['python_version']}` · CUDA=`{hw['cuda_available']}` · MPS=`{hw['mps_available']}` · Peak RSS=`{hw.get('peak_rss_mb_after_run', hw['process_rss_mb'])} MB`",
        f"- **Measured At (UTC):** `{hw['measured_at_utc']}`",
        "",
        "| Stage / Operation | Scale | Measured Throughput | Latency |",
        "| :--- | :--- | :--- | :--- |",
        *h_rows,
        f"| Metadata-First Filter (`{mf['engine']}`) | {mf['total_rows']:,} rows (kept {mf['kept_rows']:,}) | **{mf['rows_per_sec']:,.1f} rows/s** (py peak {mf['peak_traced_py_mb']} MB) | {mf['elapsed_ms']} ms |",
        f"| ANN Deduplication (`{ann['backend']}`) | {ann['vectors']:,} × {ann['dim']}-d vecs | **{ann['vectors_per_sec']:,.1f} vecs/s** ({ann['duplicate_clusters']} clusters) | {ann['elapsed_ms']} ms |",
        f"| WebDataset `.tar` Pack (`F050`) | {sh['samples_packed']} imgs → {sh['shard_count']} shards | **{sh['pack_samples_per_sec']} samples/s** | {sh['pack_elapsed_ms']} ms |",
        f"| Crash-Resumable Streamer (`F051`) | {sh['stream_samples']} samples | **{sh['stream_samples_per_sec']} samples/s** ({sh['stream_mb_per_sec']} MB/s) | {sh['stream_elapsed_ms']} ms |",
        f"| VisionVCS Atomic Commit + Diff | {vcs['samples_committed']} samples | commit `{vcs['commit_elapsed_ms']} ms` · diff `{vcs['semantic_diff_elapsed_ms']} ms` | {vcs['commit_elapsed_ms']} ms |",
        f"| Post-Training Regression + Parity | {ev['boxes_evaluated']:,} boxes | reg `{ev['slice_regression_ms']} ms` (`{ev['slice_regression_gate']}`) · parity `{ev['quantization_parity_ms']} ms` (`{ev['quantization_parity_gate']}`) | {ev['slice_regression_ms']} ms |",
    ]
    return "\n".join(lines) + "\n"
