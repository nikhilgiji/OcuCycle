"""Frontier Pre-Training Curation: Motion-Gated Video Keyframe Sampler (F114) & SemDeDup Cluster-Balanced Coreset (F115)."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import numpy as np


def extract_motion_gated_keyframes(
    *,
    video_path: Path,
    output_dir: Path,
    motion_threshold: float = 0.04,
    blur_threshold: float = 15.0,
    min_frame_gap: int = 3,
    max_keyframes: int = 300,
    image_format: str = "jpg",
    prefix: str = "kf",
) -> dict[str, Any]:
    """Scan a video clip sequentially and emit ONLY sharp, high-motion keyframes (F114).

    Skips 70-90% static/redundant robotics or dashcam frames via fast downsampled grayscale
    frame-delta + Laplacian sharpness variance gating.
    """
    import cv2

    if not video_path.exists() or not video_path.is_file():
        raise FileNotFoundError(f"Video file not found: {video_path}")

    t0 = time.perf_counter()
    output_dir.mkdir(parents=True, exist_ok=True)
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video stream: {video_path.name}")

    ext = image_format.lower().strip(".")
    if ext not in {"jpg", "png", "webp"}:
        ext = "jpg"

    total_frames = 0
    static_skipped = 0
    blurry_skipped = 0
    saved_items: list[dict[str, Any]] = []
    prev_small: np.ndarray | None = None
    last_saved_idx = -10_000

    try:
        while True:
            ok, frame = cap.read()
            if not ok or frame is None:
                break
            idx = total_frames
            total_frames += 1

            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            small = cv2.resize(gray, (160, 90), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0

            if prev_small is None:
                motion_score = 1.0
            else:
                motion_score = float(np.mean(np.abs(small - prev_small)))

            if prev_small is not None and (idx - last_saved_idx < min_frame_gap or motion_score < motion_threshold):
                static_skipped += 1
                continue

            sharpness = float(cv2.Laplacian(gray, cv2.CV_64F).var())
            if sharpness < blur_threshold and prev_small is not None:
                blurry_skipped += 1
                continue

            fname = f"{prefix}_{video_path.stem}_{idx:06d}.{ext}"
            out_file = output_dir / fname
            if ext == "jpg":
                cv2.imwrite(str(out_file), frame, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
            elif ext == "webp":
                cv2.imwrite(str(out_file), frame, [int(cv2.IMWRITE_WEBP_QUALITY), 90])
            else:
                cv2.imwrite(str(out_file), frame)

            saved_items.append(
                {
                    "frame_index": idx,
                    "filename": fname,
                    "motion_score": round(motion_score, 4),
                    "sharpness": round(sharpness, 2),
                }
            )
            prev_small = small
            last_saved_idx = idx
            if len(saved_items) >= max_keyframes:
                break
    finally:
        cap.release()

    elapsed = max(round(time.perf_counter() - t0, 4), 0.0001)
    skipped_total = max(0, total_frames - len(saved_items))
    reduction_pct = round((skipped_total / total_frames) * 100.0, 2) if total_frames > 0 else 0.0
    # Conservative estimate: 30 epochs @ 1200 img/s/GPU
    est_gpu_hours_saved = round((skipped_total * 30.0) / (1200.0 * 3600.0), 4)

    manifest = {
        "source_video": video_path.name,
        "motion_threshold": motion_threshold,
        "blur_threshold": blur_threshold,
        "min_frame_gap": min_frame_gap,
        "total_frames_scanned": total_frames,
        "keyframes_saved": len(saved_items),
        "static_frames_skipped": static_skipped,
        "blurry_frames_skipped": blurry_skipped,
        "redundancy_reduction_pct": reduction_pct,
        "estimated_gpu_hours_saved": est_gpu_hours_saved,
        "elapsed_seconds": elapsed,
        "items": saved_items,
    }
    manifest_path = output_dir / "motion_keyframes_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    manifest["manifest_file"] = str(manifest_path)
    manifest["output_dir"] = str(output_dir)
    return manifest


def _numpy_kmeans(vectors: np.ndarray, k: int, *, seed: int = 42, iters: int = 12) -> tuple[np.ndarray, np.ndarray]:
    """Deterministic cosine K-Means in pure NumPy (unit-normalized L2 vectors)."""
    n, d = vectors.shape
    k = max(1, min(k, n))
    rng = np.random.default_rng(seed)

    # K-Means++ style seeded initialization
    first = int(rng.integers(0, n))
    centroids = np.empty((k, d), dtype=np.float32)
    centroids[0] = vectors[first]
    for ci in range(1, k):
        sims = vectors @ centroids[:ci].T
        max_sim = sims.max(axis=1)
        dists = np.clip(1.0 - max_sim, 0.0, 2.0)
        total = float(dists.sum())
        if total <= 1e-12:
            pick = int(rng.integers(0, n))
        else:
            probs = dists / total
            pick = int(rng.choice(n, p=probs))
        centroids[ci] = vectors[pick]

    labels = np.zeros(n, dtype=np.int32)
    for _ in range(iters):
        sims = vectors @ centroids.T
        new_labels = np.argmax(sims, axis=1).astype(np.int32)
        if np.array_equal(new_labels, labels):
            break
        labels = new_labels
        for ci in range(k):
            mask = labels == ci
            if np.any(mask):
                mean_vec = vectors[mask].mean(axis=0)
                norm = float(np.linalg.norm(mean_vec))
                centroids[ci] = mean_vec / max(norm, 1e-8)

    return labels, centroids


def sample_semdedup_coreset(
    *,
    assets: list[dict[str, Any]],
    vectors: np.ndarray,
    dedup_threshold: float = 0.96,
    num_clusters: int = 8,
    target_size: int = 100,
    seed: int = 42,
    output_manifest_path: Path | None = None,
) -> dict[str, Any]:
    """SemDeDup + Cluster-Balanced Stratified Coreset Sampler (F115).

    1. Drops exact SHA-256 duplicates + cosine near-duplicates >= dedup_threshold.
    2. Clusters surviving embeddings into k visual clusters.
    3. Samples round-robin across clusters so rare tail scenes get equal representation.
    """
    t0 = time.perf_counter()
    n_raw = len(assets)
    if n_raw == 0:
        return {
            "raw_count": 0,
            "after_dedup_count": 0,
            "coreset_count": 0,
            "duplicates_removed": 0,
            "redundancy_removed_pct": 0.0,
            "clusters": [],
            "selected_assets": [],
            "elapsed_ms": 0.0,
        }

    # Unit-normalize vectors
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    vecs = (vectors / np.maximum(norms, 1e-8)).astype(np.float32)

    # Step 1: Greedy cosine SemDeDup + exact SHA-256 dedup
    kept_indices: list[int] = []
    seen_sha: set[str] = set()
    kept_matrix: list[np.ndarray] = []

    for idx in range(n_raw):
        sha = str(assets[idx].get("sha256") or "")
        if sha and sha in seen_sha:
            continue
        v = vecs[idx]
        is_dup = False
        if kept_matrix:
            mat = np.stack(kept_matrix, axis=0)
            if float((mat @ v).max()) >= dedup_threshold:
                is_dup = True
        if is_dup:
            continue
        if sha:
            seen_sha.add(sha)
        kept_indices.append(idx)
        kept_matrix.append(v)

    dedup_vecs = vecs[kept_indices]
    dedup_assets = [assets[i] for i in kept_indices]
    dupes_removed = n_raw - len(dedup_assets)

    # Step 2: Cluster surviving unique assets
    eff_k = max(1, min(int(num_clusters), len(dedup_assets)))
    labels, centroids = _numpy_kmeans(dedup_vecs, eff_k, seed=seed)

    # Step 3: Cluster-balanced round-robin stratified sampling (prefer diverse items per cluster)
    buckets: dict[int, list[tuple[float, int]]] = {ci: [] for ci in range(eff_k)}
    for local_i, ci in enumerate(labels.tolist()):
        # Sort within cluster from centroid-representative outward for balanced coverage
        sim_to_centroid = float(dedup_vecs[local_i] @ centroids[ci])
        buckets[ci].append((sim_to_centroid, local_i))

    for ci in buckets:
        buckets[ci].sort(key=lambda pair: pair[0], reverse=True)

    eff_target = max(1, min(int(target_size), len(dedup_assets)))
    selected_local: list[int] = []
    selected_cluster_counts: dict[int, int] = {ci: 0 for ci in range(eff_k)}
    cursors: dict[int, int] = {ci: 0 for ci in range(eff_k)}

    while len(selected_local) < eff_target:
        progressed = False
        for ci in range(eff_k):
            if len(selected_local) >= eff_target:
                break
            pos = cursors[ci]
            if pos < len(buckets[ci]):
                _, local_i = buckets[ci][pos]
                cursors[ci] = pos + 1
                selected_local.append(local_i)
                selected_cluster_counts[ci] += 1
                progressed = True
        if not progressed:
            break

    selected_assets = [
        {
            "asset_id": dedup_assets[li].get("asset_id"),
            "root_alias": dedup_assets[li].get("root_alias", "output"),
            "relative_path": dedup_assets[li].get("relative_path", ""),
            "cluster_id": int(labels[li]),
        }
        for li in selected_local
    ]
    cluster_summary = [
        {
            "cluster_id": ci,
            "unique_members": len(buckets[ci]),
            "selected_in_coreset": selected_cluster_counts[ci],
            "sample_path": dedup_assets[buckets[ci][0][1]].get("relative_path", "") if buckets[ci] else "",
        }
        for ci in range(eff_k)
    ]

    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    report = {
        "raw_count": n_raw,
        "after_dedup_count": len(dedup_assets),
        "coreset_count": len(selected_assets),
        "duplicates_removed": dupes_removed,
        "redundancy_removed_pct": round((dupes_removed / n_raw) * 100.0, 2) if n_raw > 0 else 0.0,
        "num_clusters": eff_k,
        "clusters": cluster_summary,
        "selected_assets": selected_assets,
        "elapsed_ms": elapsed_ms,
    }
    if output_manifest_path is not None:
        output_manifest_path.parent.mkdir(parents=True, exist_ok=True)
        output_manifest_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
        report["manifest_file"] = str(output_manifest_path)
    return report
