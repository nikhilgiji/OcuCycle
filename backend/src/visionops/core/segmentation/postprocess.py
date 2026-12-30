"""Deterministic Morphological Segmentation Mask Post-Processing Pipeline.

Eliminates stray pixel noise, pinholes, and jagged mask borders in predicted
semantic/instance segmentation masks via fast OpenCV + NumPy kernels:
  - Connected-component minimum-area pruning
  - Flood-fill internal hole filling
  - Morphological opening (speckle removal) & closing (gap bridging)
  - Optional Gaussian / bilateral edge probability smoothing
  - Douglas-Peucker contour simplification returning clean polygon coordinates
"""

from __future__ import annotations

import time
from typing import Any

import cv2
import numpy as np


def _fill_binary_holes(binary_u8: np.ndarray) -> np.ndarray:
    """Fill internal enclosed holes in a 0/255 binary mask using external contour fill."""
    contours, _ = cv2.findContours(binary_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    filled = np.zeros_like(binary_u8)
    if contours:
        cv2.drawContours(filled, contours, -1, 255, thickness=cv2.FILLED)
    return filled


def postprocess_segmentation_mask(
    mask: np.ndarray,
    *,
    threshold: float = 0.5,
    min_area_px: int = 64,
    fill_holes: bool = True,
    open_kernel: int = 3,
    close_kernel: int = 5,
    smooth_sigma: float = 0.0,
    simplify_epsilon: float = 1.5,
) -> dict[str, Any]:
    """Run morphological cleanup on a binary/probability mask and extract clean polygons."""
    t0 = time.perf_counter()
    arr = np.asarray(mask)
    if arr.ndim == 3:
        arr = arr[:, :, 0]
    if arr.ndim != 2 or arr.size == 0:
        raise ValueError("mask must be a non-empty 2D array.")

    # Convert probability or 0..255 mask into clean float32 probability map
    if np.issubdtype(arr.dtype, np.floating):
        prob = arr.astype(np.float32)
        if float(np.max(prob)) > 1.0:
            prob = prob / 255.0
    else:
        prob = (arr.astype(np.float32) / 255.0) if float(np.max(arr)) > 1.0 else arr.astype(np.float32)

    raw_bin = ((prob >= float(threshold)).astype(np.uint8)) * 255
    raw_fg_px = int(np.count_nonzero(raw_bin))
    raw_num_labels, _ = cv2.connectedComponents(raw_bin)
    raw_components = max(0, int(raw_num_labels) - 1)

    work = prob.copy()
    if smooth_sigma > 0.0:
        k = max(3, int(round(smooth_sigma * 4.0)) | 1)
        work = cv2.GaussianBlur(work, (k, k), float(smooth_sigma))

    cur = ((work >= float(threshold)).astype(np.uint8)) * 255

    if open_kernel >= 3:
        ok = int(open_kernel) | 1
        k_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ok, ok))
        cur = cv2.morphologyEx(cur, cv2.MORPH_OPEN, k_open)

    if close_kernel >= 3:
        ck = int(close_kernel) | 1
        k_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ck, ck))
        cur = cv2.morphologyEx(cur, cv2.MORPH_CLOSE, k_close)

    if fill_holes:
        cur = _fill_binary_holes(cur)

    # Connected-component minimum-area filtering
    num_labels, labels_map, stats, _ = cv2.connectedComponentsWithStats(cur, connectivity=8)
    cleaned = np.zeros_like(cur)
    kept_components = 0
    removed_components = 0
    for cid in range(1, int(num_labels)):
        area = int(stats[cid, cv2.CC_STAT_AREA])
        if area >= int(min_area_px):
            cleaned[labels_map == cid] = 255
            kept_components += 1
        else:
            removed_components += 1

    # Extract simplified polygons
    contours, _ = cv2.findContours(cleaned, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    polygons: list[list[list[float]]] = []
    for cnt in contours:
        if cv2.contourArea(cnt) < float(min_area_px):
            continue
        approx = cv2.approxPolyDP(cnt, float(simplify_epsilon), True) if simplify_epsilon > 0 else cnt
        pts = [[round(float(pt[0][0]), 2), round(float(pt[0][1]), 2)] for pt in approx]
        if len(pts) >= 3:
            polygons.append(pts)

    clean_fg_px = int(np.count_nonzero(cleaned))
    pixels_changed = int(np.count_nonzero(cleaned != raw_bin))

    return {
        "operation": "segmentation.morphological_postprocess",
        "height": int(cleaned.shape[0]),
        "width": int(cleaned.shape[1]),
        "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 3),
        "raw_foreground_pixels": raw_fg_px,
        "cleaned_foreground_pixels": clean_fg_px,
        "pixels_modified": pixels_changed,
        "raw_components": raw_components,
        "kept_components": kept_components,
        "speckles_removed": removed_components,
        "polygon_count": len(polygons),
        "polygons": polygons,
        "cleaned_mask": (cleaned > 0).astype(np.uint8),
    }
