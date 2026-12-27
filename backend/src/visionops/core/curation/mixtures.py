"""F122 — Reproducible Multi-Dataset Weighted Mixture Recipes & Slice Distribution Histograms."""

from __future__ import annotations

import hashlib
import json
import random
import uuid
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import cv2
import numpy as np


def _utcnow_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def compose_weighted_mixture(
    *,
    recipe_name: str,
    sources: list[dict[str, Any]],
    target_total_samples: int,
    output_dir: Path,
    registry_file: Path,
    seed: int = 42,
    allow_oversample: bool = False,
) -> dict[str, Any]:
    """Deterministically blend multiple dataset pools/snapshots by weight into an immutable SHA-256 recipe (F122).

    Each source dict must contain:
      - label: str
      - weight: float (> 0)
      - items: list[dict] (each with root_alias, relative_path, optional source_tag/snapshot_id)
    """
    valid_sources = [s for s in sources if float(s.get("weight", 0.0)) > 0 and len(s.get("items") or []) > 0]
    if not valid_sources:
        raise ValueError("Provide at least one non-empty mixture source with weight > 0")

    total_w = sum(float(s["weight"]) for s in valid_sources)
    rng = random.Random(seed)
    target = max(1, int(target_total_samples))

    selected_items: list[dict[str, Any]] = []
    source_breakdown: list[dict[str, Any]] = []

    for src in valid_sources:
        label = str(src["label"]).strip()
        norm_w = float(src["weight"]) / total_w
        quota = max(1, int(round(target * norm_w)))
        pool = list(src["items"])
        rng.shuffle(pool)

        if quota <= len(pool):
            chosen = pool[:quota]
            oversampled = 0
        elif allow_oversample:
            chosen = list(pool)
            extra = [rng.choice(pool) for _ in range(quota - len(pool))]
            chosen.extend(extra)
            oversampled = len(extra)
        else:
            chosen = pool
            oversampled = 0

        for it in chosen:
            selected_items.append(
                {
                    "source_label": label,
                    "source_weight": round(norm_w, 4),
                    "snapshot_id": src.get("snapshot_id"),
                    "root_alias": str(it.get("root_alias") or "output"),
                    "relative_path": str(it["relative_path"]).replace("\\", "/"),
                }
            )

        source_breakdown.append(
            {
                "label": label,
                "snapshot_id": src.get("snapshot_id"),
                "requested_weight": float(src["weight"]),
                "normalized_weight": round(norm_w, 4),
                "available_pool": len(pool),
                "target_quota": quota,
                "sampled_count": len(chosen),
                "oversampled_count": oversampled,
            }
        )

    # Deterministic final shuffle across blended sources
    rng.shuffle(selected_items)
    if len(selected_items) > target:
        selected_items = selected_items[:target]

    # Compute actual realized ratios
    actual_counts = Counter(it["source_label"] for it in selected_items)
    total_selected = len(selected_items)
    for sb in source_breakdown:
        cnt = actual_counts.get(sb["label"], 0)
        sb["final_count"] = cnt
        sb["realized_ratio"] = round(cnt / max(total_selected, 1), 4)

    hash_payload = {
        "recipe_name": recipe_name.strip(),
        "seed": seed,
        "allow_oversample": allow_oversample,
        "sources": [(s["label"], s["normalized_weight"], s["snapshot_id"]) for s in source_breakdown],
        "items": [(it["source_label"], it["root_alias"], it["relative_path"]) for it in selected_items],
    }
    recipe_hash = hashlib.sha256(json.dumps(hash_payload, sort_keys=True).encode("utf-8")).hexdigest()

    output_dir.mkdir(parents=True, exist_ok=True)
    jsonl_path = output_dir / "mixture_items.jsonl"
    with jsonl_path.open("w", encoding="utf-8") as fh:
        for row in selected_items:
            fh.write(json.dumps(row, sort_keys=True) + "\n")

    recipe = {
        "id": f"mix_{uuid.uuid4().hex[:10]}",
        "recipe_name": recipe_name.strip(),
        "recipe_hash": recipe_hash,
        "created_at_utc": _utcnow_iso(),
        "seed": seed,
        "allow_oversample": allow_oversample,
        "target_total_samples": target,
        "total_samples": total_selected,
        "sources": source_breakdown,
        "output_dir": str(output_dir),
        "items_jsonl": str(jsonl_path),
    }
    recipe_path = output_dir / "mixture_recipe.json"
    recipe_path.write_text(json.dumps(recipe, indent=2), encoding="utf-8")
    recipe["recipe_file"] = str(recipe_path)

    # Append to project-scoped mixture registry
    registry_file.parent.mkdir(parents=True, exist_ok=True)
    existing: list[dict[str, Any]] = []
    if registry_file.exists():
        try:
            raw = json.loads(registry_file.read_text(encoding="utf-8"))
            if isinstance(raw, list):
                existing = raw
        except Exception:
            existing = []
    existing.insert(0, recipe)
    registry_file.write_text(json.dumps(existing[:200], indent=2), encoding="utf-8")
    return recipe


def list_mixture_recipes(registry_file: Path) -> list[dict[str, Any]]:
    if not registry_file.exists():
        return []
    try:
        raw = json.loads(registry_file.read_text(encoding="utf-8"))
        return raw if isinstance(raw, list) else []
    except Exception:
        return []


def compute_slice_histograms(
    *,
    image_paths: list[tuple[Path, str]] | None = None,
    annotations: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Compute brightness/lighting, image aspect-ratio, resolution, and COCO object-size slice histograms (F122)."""
    lighting_counts: Counter[str] = Counter()
    aspect_counts: Counter[str] = Counter()
    res_counts: Counter[str] = Counter()
    brightness_vals: list[float] = []
    images_analyzed = 0

    for img_path, _rel in image_paths or []:
        if not img_path.exists() or not img_path.is_file():
            continue
        img = cv2.imread(str(img_path))
        if img is None:
            continue
        images_analyzed += 1
        h, w = img.shape[:2]
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        mean_luma = float(np.mean(gray))
        brightness_vals.append(mean_luma)

        if mean_luma < 55.0:
            lighting_counts["dark_night"] += 1
        elif mean_luma < 105.0:
            lighting_counts["dim_dusk"] += 1
        elif mean_luma < 185.0:
            lighting_counts["normal_day"] += 1
        else:
            lighting_counts["bright_overexposed"] += 1

        ar = w / max(float(h), 1.0)
        if ar < 0.85:
            aspect_counts["portrait"] += 1
        elif ar <= 1.15:
            aspect_counts["square"] += 1
        elif ar <= 1.50:
            aspect_counts["landscape_4_3"] += 1
        elif ar <= 2.00:
            aspect_counts["widescreen_16_9"] += 1
        else:
            aspect_counts["ultrawide"] += 1

        min_side = min(w, h)
        if min_side < 360:
            res_counts["low_res_<360p"] += 1
        elif min_side < 720:
            res_counts["sd_360p_720p"] += 1
        elif min_side < 1080:
            res_counts["hd_720p_1080p"] += 1
        else:
            res_counts["fhd_4k_>=1080p"] += 1

    # Object-size (COCO small/medium/large) & per-class annotation histogram
    obj_size_counts: Counter[str] = Counter()
    class_counts: Counter[str] = Counter()
    box_ar_counts: Counter[str] = Counter()
    boxes_analyzed = 0

    for ann in annotations or []:
        box = ann.get("box_xyxy")
        if not isinstance(box, (list, tuple)) or len(box) != 4:
            continue
        x1, y1, x2, y2 = [float(v) for v in box]
        bw = max(0.0, x2 - x1)
        bh = max(0.0, y2 - y1)
        area = bw * bh
        boxes_analyzed += 1
        if area < 32.0 * 32.0:
            obj_size_counts["small_<32px2"] += 1
        elif area < 96.0 * 96.0:
            obj_size_counts["medium_32_96px2"] += 1
        else:
            obj_size_counts["large_>=96px2"] += 1

        class_counts[str(ann.get("label") or "unknown")] += 1
        bar = bw / max(bh, 1e-6)
        if bar < 0.5:
            box_ar_counts["tall_narrow"] += 1
        elif bar <= 2.0:
            box_ar_counts["balanced"] += 1
        else:
            box_ar_counts["wide_flat"] += 1

    # Surface long-tail imbalance warnings
    warnings: list[str] = []
    if images_analyzed >= 10:
        if lighting_counts.get("dark_night", 0) / images_analyzed < 0.05:
            warnings.append("Low dark/night scene representation (<5%) — consider oversampling low-light slices.")
    if boxes_analyzed >= 5:
        if obj_size_counts.get("small_<32px2", 0) / boxes_analyzed < 0.05:
            warnings.append("Sparse small-object slice (<5% boxes < 32x32 px) — small-object recall may drift.")
        if len(class_counts) >= 2:
            mx = max(class_counts.values())
            mn = min(class_counts.values())
            if mx > mn * 5:
                warnings.append(f"Severe class imbalance detected ({mx}:{mn} max-to-min ratio).")

    return {
        "images_analyzed": images_analyzed,
        "mean_brightness": round(sum(brightness_vals) / len(brightness_vals), 2) if brightness_vals else None,
        "lighting_histogram": dict(lighting_counts),
        "aspect_ratio_histogram": dict(aspect_counts),
        "resolution_histogram": dict(res_counts),
        "boxes_analyzed": boxes_analyzed,
        "object_size_histogram": dict(obj_size_counts),
        "box_aspect_histogram": dict(box_ar_counts),
        "class_histogram": dict(class_counts.most_common(50)),
        "imbalance_warnings": warnings,
    }
