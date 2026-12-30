"""SAHI-Style Tiled Small-Object Detection + Vectorized Weighted Boxes Fusion (WBF) & Cross-Tile NMS.

Beats vanilla SAHI Python loops by combining:
  - Overlapping high-res tile slicing + optional global full-frame pass
  - Coordinate projection back to native 4K/100MP coordinates
  - Solovyev et al. Weighted Boxes Fusion (WBF) averaging overlapping border boxes by confidence
    (higher localization accuracy & recall on tiny objects than greedy cross-tile NMS)
  - Fast vectorized NumPy NMS option (class-aware or class-agnostic)
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Callable

import numpy as np
from PIL import Image, ImageOps

from visionops.core.evaluation.calibration import vectorized_nms


def generate_tile_windows(
    width: int,
    height: int,
    *,
    tile_size: int = 640,
    overlap_ratio: float = 0.2,
) -> list[tuple[int, int, int, int]]:
    """Generate (x1, y1, x2, y2) overlapping tile windows covering the entire image."""
    ts = max(32, int(tile_size))
    ov = min(0.75, max(0.0, float(overlap_ratio)))
    step = max(16, int(round(ts * (1.0 - ov))))
    windows: list[tuple[int, int, int, int]] = []
    y = 0
    while True:
        y2 = min(height, y + ts)
        y1 = max(0, y2 - ts)
        x = 0
        while True:
            x2 = min(width, x + ts)
            x1 = max(0, x2 - ts)
            windows.append((x1, y1, x2, y2))
            if x2 >= width:
                break
            x += step
        if y2 >= height:
            break
        y += step
    # Deduplicate while keeping order
    return list(dict.fromkeys(windows))


def weighted_boxes_fusion(
    detections: list[dict[str, Any]],
    *,
    iou_thr: float = 0.55,
    skip_box_thr: float = 0.05,
    conf_type: str = "max",
    class_agnostic: bool = False,
) -> list[dict[str, Any]]:
    """Fuse overlapping bounding boxes across tiles using Weighted Boxes Fusion (Solovyev et al.).

    Each detection dict: {"bbox": [x1, y1, x2, y2], "score": float, "label": str, "weight": float (opt)}.
    `conf_type`:
      - "max": preserves peak tile confidence (ideal for SAHI where most tiles don't overlap a tiny object)
      - "avg": confidence-weighted mean across merged overlapping tiles
    """
    if len(detections) > 20_000:
        raise ValueError(f"detections count ({len(detections)}) exceeds maximum (20,000).")
    filtered = [d for d in detections if float(d.get("score", 0.0)) >= float(skip_box_thr)]
    if not filtered:
        return []

    # Group by class unless class_agnostic
    by_class: dict[str, list[dict[str, Any]]] = {}
    for d in filtered:
        key = "__all__" if class_agnostic else str(d.get("label", "object"))
        by_class.setdefault(key, []).append(d)

    fused_results: list[dict[str, Any]] = []
    for _, items in by_class.items():
        items.sort(key=lambda d: float(d.get("score", 0.0)), reverse=True)
        clusters: list[list[dict[str, Any]]] = []
        weighted_boxes: list[np.ndarray] = []  # shape (4,) per cluster
        cluster_weights: list[float] = []
        cluster_scores: list[list[float]] = []

        for det in items:
            box = np.asarray(det["bbox"], dtype=np.float64)
            sc = float(det.get("score", 0.0))
            w = float(det.get("weight", 1.0)) * max(sc, 1e-6)

            if not weighted_boxes:
                clusters.append([det])
                weighted_boxes.append(box.copy())
                cluster_weights.append(w)
                cluster_scores.append([sc])
                continue

            wb_arr = np.vstack(weighted_boxes)
            xx1 = np.maximum(box[0], wb_arr[:, 0])
            yy1 = np.maximum(box[1], wb_arr[:, 1])
            xx2 = np.minimum(box[2], wb_arr[:, 2])
            yy2 = np.minimum(box[3], wb_arr[:, 3])
            inter = np.maximum(0.0, xx2 - xx1) * np.maximum(0.0, yy2 - yy1)
            area_b = max(0.0, float(box[2] - box[0])) * max(0.0, float(box[3] - box[1]))
            area_w = np.maximum(0.0, wb_arr[:, 2] - wb_arr[:, 0]) * np.maximum(0.0, wb_arr[:, 3] - wb_arr[:, 1])
            ious = inter / np.maximum(area_b + area_w - inter, 1e-12)
            best_c = int(np.argmax(ious))

            if float(ious[best_c]) >= float(iou_thr):
                clusters[best_c].append(det)
                prev_w = cluster_weights[best_c]
                new_w = prev_w + w
                weighted_boxes[best_c] = (weighted_boxes[best_c] * prev_w + box * w) / max(new_w, 1e-12)
                cluster_weights[best_c] = new_w
                cluster_scores[best_c].append(sc)
            else:
                clusters.append([det])
                weighted_boxes.append(box.copy())
                cluster_weights.append(w)
                cluster_scores.append([sc])

        for ci, members in enumerate(clusters):
            wb = weighted_boxes[ci]
            scores_c = cluster_scores[ci]
            final_score = float(sum(scores_c) / len(scores_c)) if conf_type == "avg" else float(max(scores_c))
            # Pick highest-scoring member's label (relevant when class_agnostic=True)
            best_member = max(members, key=lambda m: float(m.get("score", 0.0)))
            fused_results.append(
                {
                    "bbox": [round(float(wb[0]), 2), round(float(wb[1]), 2), round(float(wb[2]), 2), round(float(wb[3]), 2)],
                    "score": round(final_score, 5),
                    "label": str(best_member.get("label", "object")),
                    "fused_from_tiles": len(members),
                }
            )

    fused_results.sort(key=lambda d: float(d["score"]), reverse=True)
    return fused_results


def merge_tiled_detections(
    detections: list[dict[str, Any]],
    *,
    merge_mode: str = "wbf",
    iou_thr: float = 0.55,
    skip_box_thr: float = 0.05,
    class_agnostic: bool = False,
) -> list[dict[str, Any]]:
    """Merge overlapping cross-tile detections via WBF or vectorized NMS."""
    if len(detections) > 20_000:
        raise ValueError(f"detections count ({len(detections)}) exceeds maximum (20,000).")
    mode = merge_mode.strip().lower()
    if mode == "wbf":
        return weighted_boxes_fusion(
            detections,
            iou_thr=iou_thr,
            skip_box_thr=skip_box_thr,
            class_agnostic=class_agnostic,
        )
    if mode == "nms":
        filtered = [d for d in detections if float(d.get("score", 0.0)) >= float(skip_box_thr)]
        if not filtered:
            return []
        by_cls: dict[str, list[dict[str, Any]]] = {}
        for d in filtered:
            key = "__all__" if class_agnostic else str(d.get("label", "object"))
            by_cls.setdefault(key, []).append(d)
        out: list[dict[str, Any]] = []
        for items in by_cls.values():
            b_arr = np.array([d["bbox"] for d in items], dtype=np.float64)
            s_arr = np.array([float(d.get("score", 0.0)) for d in items], dtype=np.float64)
            keep = vectorized_nms(b_arr, s_arr, float(iou_thr))
            for k in keep:
                item = dict(items[int(k)])
                item["fused_from_tiles"] = 1
                out.append(item)
        out.sort(key=lambda d: float(d.get("score", 0.0)), reverse=True)
        return out
    raise ValueError(f"Unsupported merge_mode: {merge_mode!r}. Expected 'wbf' or 'nms'.")


def run_sahi_tiled_detection(
    image_path: Path,
    detector_fn: Callable[[Image.Image], list[dict[str, Any]]],
    *,
    tile_size: int = 640,
    overlap_ratio: float = 0.2,
    include_full_image: bool = True,
    merge_mode: str = "wbf",
    iou_thr: float = 0.55,
    skip_box_thr: float = 0.05,
    class_agnostic: bool = False,
) -> dict[str, Any]:
    """Run SAHI-style tiled inference on a high-res image and fuse boxes back into global coordinates."""
    t0 = time.perf_counter()
    with Image.open(image_path) as raw_im:
        im = ImageOps.exif_transpose(raw_im).convert("RGB")
        w, h = im.size

        windows = generate_tile_windows(w, h, tile_size=tile_size, overlap_ratio=overlap_ratio)
        raw_dets: list[dict[str, Any]] = []
        full_count = 0

        if include_full_image:
            full_preds = detector_fn(im) or []
            full_count = len(full_preds)
            for p in full_preds:
                bx = p["bbox"]
                raw_dets.append(
                    {
                        "bbox": [max(0.0, float(bx[0])), max(0.0, float(bx[1])), min(float(w), float(bx[2])), min(float(h), float(bx[3]))],
                        "score": float(p.get("score", 1.0)),
                        "label": str(p.get("label", "object")),
                        "source": "full_image",
                    }
                )

        tile_det_count = 0
        for idx, (x1, y1, x2, y2) in enumerate(windows):
            crop = im.crop((x1, y1, x2, y2))
            preds = detector_fn(crop) or []
            tile_det_count += len(preds)
            for p in preds:
                bx = p["bbox"]
                gx1 = max(0.0, min(float(w), float(bx[0]) + x1))
                gy1 = max(0.0, min(float(h), float(bx[1]) + y1))
                gx2 = max(0.0, min(float(w), float(bx[2]) + x1))
                gy2 = max(0.0, min(float(h), float(bx[3]) + y1))
                if gx2 > gx1 and gy2 > gy1:
                    raw_dets.append(
                        {
                            "bbox": [gx1, gy1, gx2, gy2],
                            "score": float(p.get("score", 1.0)),
                            "label": str(p.get("label", "object")),
                            "source": f"tile_{idx}",
                        }
                    )

    merged = merge_tiled_detections(
        raw_dets,
        merge_mode=merge_mode,
        iou_thr=iou_thr,
        skip_box_thr=skip_box_thr,
        class_agnostic=class_agnostic,
    )
    return {
        "operation": "detection.sahi_tiled_wbf",
        "image_width": w,
        "image_height": h,
        "tile_size": tile_size,
        "overlap_ratio": overlap_ratio,
        "tiles_evaluated": len(windows),
        "include_full_image": include_full_image,
        "merge_mode": merge_mode,
        "raw_full_image_detections": full_count,
        "raw_tile_detections": tile_det_count,
        "raw_total_detections": len(raw_dets),
        "fused_detections_count": len(merged),
        "duplicates_merged": max(0, len(raw_dets) - len(merged)),
        "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        "detections": merged,
    }
