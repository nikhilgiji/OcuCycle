"""Multi-Task Computer Vision Evaluation Suite (Segmentation, Depth, Classification).

Extends OcuCycle's evaluation stack beyond Object Detection (TIDE) so teams can evaluate
every core vision modality deterministically with zero external service lock-in:
- Segmentation: mIoU, Mean Dice/F1, Pixel Accuracy, Frequency-Weighted IoU, per-class metrics
- Depth Estimation: AbsRel, SqRel, RMSE, RMSE_log, SILog, delta1/delta2/delta3 (metric & median-scaled relative)
- Classification: Top-1 / Top-5 Accuracy, Macro & Weighted Precision/Recall/F1, Confusion Matrix
"""

from __future__ import annotations

import math
from collections import Counter
from typing import Any


def _flatten_grid(grid: Any) -> list[Any]:
    if not isinstance(grid, list):
        return [grid]
    out: list[Any] = []
    for item in grid:
        if isinstance(item, list):
            out.extend(_flatten_grid(item))
        else:
            out.append(item)
    return out


def _rasterize_polygons(
    polygons: list[dict[str, Any]],
    width: int,
    height: int,
    label_to_id: dict[str, int],
) -> list[int]:
    from PIL import Image, ImageDraw

    canvas = Image.new("L", (max(1, width), max(1, height)), 0)
    draw = ImageDraw.Draw(canvas)
    for poly in polygons:
        lbl = str(poly.get("label") or "object").strip() or "object"
        if lbl not in label_to_id:
            label_to_id[lbl] = len(label_to_id) + 1
        pts_raw = poly.get("points") or poly.get("points_xy") or []
        pts = [(float(p[0]), float(p[1])) for p in pts_raw if isinstance(p, (list, tuple)) and len(p) >= 2]
        if len(pts) >= 3:
            draw.polygon(pts, fill=label_to_id[lbl])
    return list(canvas.getdata())


def evaluate_segmentation(
    samples: list[dict[str, Any]],
    *,
    class_names: dict[str, str] | list[str] | None = None,
    ignore_background: bool = False,
) -> dict[str, Any]:
    """Evaluate semantic/instance segmentation masks or polygons across samples."""
    if not samples:
        raise ValueError("samples must contain at least one ground-truth / prediction pair")

    name_map: dict[int, str] = {}
    if isinstance(class_names, list):
        name_map = {idx: str(n) for idx, n in enumerate(class_names)}
    elif isinstance(class_names, dict):
        for k, v in class_names.items():
            try:
                name_map[int(k)] = str(v)
            except (TypeError, ValueError):
                pass

    tp: Counter[int] = Counter()
    fp: Counter[int] = Counter()
    fn: Counter[int] = Counter()
    support: Counter[int] = Counter()
    total_pixels = 0
    correct_pixels = 0
    label_to_id: dict[str, int] = {}

    for s_idx, sample in enumerate(samples):
        if "gt_mask" in sample and "pred_mask" in sample:
            gt_flat = [int(v) for v in _flatten_grid(sample["gt_mask"])]
            pr_flat = [int(v) for v in _flatten_grid(sample["pred_mask"])]
            if len(gt_flat) != len(pr_flat):
                raise ValueError(f"Sample {s_idx}: gt_mask length ({len(gt_flat)}) != pred_mask length ({len(pr_flat)})")
        elif "gt_polygons" in sample and "pred_polygons" in sample:
            w = max(8, min(1024, int(sample.get("width", 128))))
            h = max(8, min(1024, int(sample.get("height", 128))))
            gt_flat = _rasterize_polygons(sample.get("gt_polygons") or [], w, h, label_to_id)
            pr_flat = _rasterize_polygons(sample.get("pred_polygons") or [], w, h, label_to_id)
            for lbl, cid in label_to_id.items():
                name_map.setdefault(cid, lbl)
            name_map.setdefault(0, "background")
        else:
            raise ValueError(
                f"Sample {s_idx} must contain either ('gt_mask', 'pred_mask') or ('gt_polygons', 'pred_polygons')."
            )

        for g, p in zip(gt_flat, pr_flat):
            total_pixels += 1
            support[g] += 1
            if g == p:
                correct_pixels += 1
                tp[g] += 1
            else:
                fn[g] += 1
                fp[p] += 1

    all_classes = sorted(set(tp.keys()) | set(fp.keys()) | set(fn.keys()) | set(support.keys()))
    if ignore_background and 0 in all_classes and len(all_classes) > 1:
        eval_classes = [c for c in all_classes if c != 0]
    else:
        eval_classes = all_classes

    per_class: list[dict[str, Any]] = []
    ious: list[float] = []
    dices: list[float] = []
    fw_num = 0.0
    fw_den = 0

    for cid in eval_classes:
        c_tp = tp[cid]
        c_fp = fp[cid]
        c_fn = fn[cid]
        union = c_tp + c_fp + c_fn
        iou = (c_tp / union) if union > 0 else 0.0
        dice = (2 * c_tp / (2 * c_tp + c_fp + c_fn)) if (2 * c_tp + c_fp + c_fn) > 0 else 0.0
        prec = (c_tp / (c_tp + c_fp)) if (c_tp + c_fp) > 0 else 0.0
        rec = (c_tp / (c_tp + c_fn)) if (c_tp + c_fn) > 0 else 0.0
        sup = support[cid]
        ious.append(iou)
        dices.append(dice)
        fw_num += sup * iou
        fw_den += sup
        per_class.append(
            {
                "class_id": cid,
                "class_name": name_map.get(cid, f"class_{cid}"),
                "iou": round(iou, 4),
                "dice": round(dice, 4),
                "precision": round(prec, 4),
                "recall": round(rec, 4),
                "support_pixels": sup,
            }
        )

    miou = round(sum(ious) / len(ious), 4) if ious else 0.0
    mean_dice = round(sum(dices) / len(dices), 4) if dices else 0.0
    pixel_acc = round(correct_pixels / total_pixels, 4) if total_pixels > 0 else 0.0
    fw_iou = round(fw_num / fw_den, 4) if fw_den > 0 else 0.0

    recs: list[str] = []
    worst = sorted(per_class, key=lambda r: r["iou"])[:2]
    for w_cls in worst:
        if w_cls["iou"] < 0.70:
            if w_cls["recall"] < w_cls["precision"]:
                recs.append(
                    f"Class '{w_cls['class_name']}' has low recall ({w_cls['recall']:.2f}) & IoU ({w_cls['iou']:.2f}): "
                    "add more under-segmented edge cases or lower mask confidence threshold."
                )
            else:
                recs.append(
                    f"Class '{w_cls['class_name']}' has high false-positive spill (precision {w_cls['precision']:.2f}, IoU {w_cls['iou']:.2f}): "
                    "tighten polygon boundaries or include negative background crops."
                )
    if not recs:
        recs.append("Segmentation mask quality is strong across evaluated classes (mIoU >= 0.70).")

    return {
        "task": "segmentation",
        "samples_evaluated": len(samples),
        "total_pixels": total_pixels,
        "summary": {
            "mIoU": miou,
            "mean_dice": mean_dice,
            "pixel_accuracy": pixel_acc,
            "frequency_weighted_iou": fw_iou,
        },
        "per_class": per_class,
        "recommendations": recs,
    }


def evaluate_depth(
    samples: list[dict[str, Any]],
    *,
    align_scale: bool = False,
    min_depth: float = 1e-3,
    max_depth: float = 100.0,
) -> dict[str, Any]:
    """Evaluate monocular/metric depth estimation predictions using standard KITTI/NYU metrics."""
    if not samples:
        raise ValueError("samples must contain at least one ('gt_depth', 'pred_depth') pair")

    per_sample: list[dict[str, Any]] = []
    all_abs_rel: list[float] = []
    all_sq_rel: list[float] = []
    all_rmse: list[float] = []
    all_rmse_log: list[float] = []
    all_silog: list[float] = []
    all_d1: list[float] = []
    all_d2: list[float] = []
    all_d3: list[float] = []

    for idx, sample in enumerate(samples):
        if "gt_depth" not in sample or "pred_depth" not in sample:
            raise ValueError(f"Sample {idx} must include 'gt_depth' and 'pred_depth' numeric arrays.")
        gt_raw = [float(v) for v in _flatten_grid(sample["gt_depth"])]
        pr_raw = [float(v) for v in _flatten_grid(sample["pred_depth"])]
        if len(gt_raw) != len(pr_raw):
            raise ValueError(f"Sample {idx}: gt_depth length ({len(gt_raw)}) != pred_depth length ({len(pr_raw)})")

        pairs = [(g, max(min_depth, min(max_depth, p))) for g, p in zip(gt_raw, pr_raw) if min_depth <= g <= max_depth and p > 0]
        if not pairs:
            raise ValueError(f"Sample {idx} has no valid depth pixels inside [{min_depth}, {max_depth}].")

        scale = 1.0
        if align_scale:
            gt_sorted = sorted(g for g, _ in pairs)
            pr_sorted = sorted(p for _, p in pairs)
            med_gt = gt_sorted[len(gt_sorted) // 2]
            med_pr = pr_sorted[len(pr_sorted) // 2]
            if med_pr > 1e-9:
                scale = med_gt / med_pr

        scaled_pairs = [(g, max(min_depth, min(max_depth, p * scale))) for g, p in pairs]
        n = len(scaled_pairs)
        abs_rel = sum(abs(g - p) / g for g, p in scaled_pairs) / n
        sq_rel = sum(((g - p) ** 2) / g for g, p in scaled_pairs) / n
        rmse = math.sqrt(sum((g - p) ** 2 for g, p in scaled_pairs) / n)
        log_diffs = [math.log(p) - math.log(g) for g, p in scaled_pairs]
        rmse_log = math.sqrt(sum(d * d for d in log_diffs) / n)
        mean_log = sum(log_diffs) / n
        silog = math.sqrt(max(0.0, (sum(d * d for d in log_diffs) / n) - (mean_log * mean_log))) * 100.0

        ratios = [max(g / p, p / g) for g, p in scaled_pairs]
        d1 = sum(1 for r in ratios if r < 1.25) / n
        d2 = sum(1 for r in ratios if r < (1.25 ** 2)) / n
        d3 = sum(1 for r in ratios if r < (1.25 ** 3)) / n

        all_abs_rel.append(abs_rel)
        all_sq_rel.append(sq_rel)
        all_rmse.append(rmse)
        all_rmse_log.append(rmse_log)
        all_silog.append(silog)
        all_d1.append(d1)
        all_d2.append(d2)
        all_d3.append(d3)
        per_sample.append(
            {
                "sample_id": str(sample.get("sample_id") or f"frame_{idx:03d}"),
                "valid_pixels": n,
                "median_scale_applied": round(scale, 4),
                "abs_rel": round(abs_rel, 4),
                "rmse": round(rmse, 4),
                "delta1": round(d1, 4),
            }
        )

    m_abs_rel = round(sum(all_abs_rel) / len(all_abs_rel), 4)
    m_sq_rel = round(sum(all_sq_rel) / len(all_sq_rel), 4)
    m_rmse = round(sum(all_rmse) / len(all_rmse), 4)
    m_rmse_log = round(sum(all_rmse_log) / len(all_rmse_log), 4)
    m_silog = round(sum(all_silog) / len(all_silog), 3)
    m_d1 = round(sum(all_d1) / len(all_d1), 4)
    m_d2 = round(sum(all_d2) / len(all_d2), 4)
    m_d3 = round(sum(all_d3) / len(all_d3), 4)

    recs: list[str] = []
    if not align_scale and m_abs_rel > 0.20 and m_silog < 15.0:
        recs.append("Scale drift detected: SILog is low but AbsRel is elevated. Enable median scale alignment for Relative Depth models or recalibrate metric focal length.")
    if m_d1 < 0.85:
        recs.append(f"δ1 accuracy is {m_d1:.1%} (<85%). Inspect far-field / reflective surfaces and add hard frames to fine-tuning.")
    if not recs:
        recs.append(f"Depth predictions show strong accuracy (AbsRel={m_abs_rel:.4f}, δ1={m_d1:.1%}).")

    return {
        "task": "depth",
        "samples_evaluated": len(samples),
        "align_scale": align_scale,
        "summary": {
            "abs_rel": m_abs_rel,
            "sq_rel": m_sq_rel,
            "rmse": m_rmse,
            "rmse_log": m_rmse_log,
            "silog": m_silog,
            "delta1": m_d1,
            "delta2": m_d2,
            "delta3": m_d3,
        },
        "per_sample": per_sample,
        "recommendations": recs,
    }


def evaluate_classification(samples: list[dict[str, Any]]) -> dict[str, Any]:
    """Evaluate single-label image classification with Top-1/Top-5, Macro/Weighted F1 & confusion matrix."""
    if not samples:
        raise ValueError("samples must contain at least one ('gt_label', 'pred_label') record")

    labels_set: set[str] = set()
    tp: Counter[str] = Counter()
    fp: Counter[str] = Counter()
    fn: Counter[str] = Counter()
    support: Counter[str] = Counter()
    cm_counts: Counter[tuple[str, str]] = Counter()
    misclassified: list[dict[str, Any]] = []

    top1_hits = 0
    top5_hits = 0

    for idx, sample in enumerate(samples):
        if "gt_label" not in sample:
            raise ValueError(f"Sample {idx} is missing 'gt_label'")
        gt = str(sample["gt_label"]).strip()
        if "pred_label" in sample and sample["pred_label"] is not None:
            pred = str(sample["pred_label"]).strip()
        elif isinstance(sample.get("probs"), dict) and sample["probs"]:
            pred = str(max(sample["probs"].items(), key=lambda kv: float(kv[1]))[0])
        elif isinstance(sample.get("top_k_preds"), list) and sample["top_k_preds"]:
            pred = str(sample["top_k_preds"][0])
        else:
            raise ValueError(f"Sample {idx} must include 'pred_label', 'top_k_preds', or 'probs'")

        top_k: list[str] = []
        if isinstance(sample.get("top_k_preds"), list) and sample["top_k_preds"]:
            top_k = [str(x).strip() for x in sample["top_k_preds"][:5]]
        elif isinstance(sample.get("probs"), dict) and sample["probs"]:
            top_k = [str(k) for k, _ in sorted(sample["probs"].items(), key=lambda kv: float(kv[1]), reverse=True)[:5]]
        else:
            top_k = [pred]

        labels_set.add(gt)
        labels_set.add(pred)
        support[gt] += 1
        cm_counts[(gt, pred)] += 1

        if pred == gt:
            top1_hits += 1
            tp[gt] += 1
        else:
            fn[gt] += 1
            fp[pred] += 1
            if len(misclassified) < 25:
                misclassified.append(
                    {
                        "sample_id": str(sample.get("sample_id") or f"img_{idx:04d}"),
                        "gt_label": gt,
                        "pred_label": pred,
                        "confidence": round(float(sample.get("confidence", 0.0)), 4) if sample.get("confidence") is not None else None,
                    }
                )
        if gt in top_k:
            top5_hits += 1

    sorted_labels = sorted(labels_set)
    per_class: list[dict[str, Any]] = []
    precs: list[float] = []
    recs: list[float] = []
    f1s: list[float] = []
    weighted_f1_num = 0.0
    total_support = sum(support.values())

    for lbl in sorted_labels:
        c_tp, c_fp, c_fn = tp[lbl], fp[lbl], fn[lbl]
        prec = (c_tp / (c_tp + c_fp)) if (c_tp + c_fp) > 0 else 0.0
        rec = (c_tp / (c_tp + c_fn)) if (c_tp + c_fn) > 0 else 0.0
        f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        sup = support[lbl]
        precs.append(prec)
        recs.append(rec)
        f1s.append(f1)
        weighted_f1_num += sup * f1
        per_class.append(
            {
                "label": lbl,
                "tp": c_tp,
                "fp": c_fp,
                "fn": c_fn,
                "precision": round(prec, 4),
                "recall": round(rec, 4),
                "f1": round(f1, 4),
                "support": sup,
            }
        )

    matrix = [[cm_counts[(gt_l, pr_l)] for pr_l in sorted_labels] for gt_l in sorted_labels]
    n = len(samples)
    top1 = round(top1_hits / n, 4)
    top5 = round(top5_hits / n, 4)
    macro_f1 = round(sum(f1s) / len(f1s), 4) if f1s else 0.0
    weighted_f1 = round(weighted_f1_num / total_support, 4) if total_support > 0 else 0.0

    advice: list[str] = []
    weak = [c for c in per_class if c["support"] > 0 and c["f1"] < 0.75]
    if weak:
        weak_names = ", ".join(f"{c['label']} (F1={c['f1']:.2f})" for c in sorted(weak, key=lambda x: x["f1"])[:3])
        advice.append(f"Underperforming classes detected: {weak_names}. Re-balance training samples or review class confusion pairs.")
    else:
        advice.append(f"Classification performance is well-balanced across classes (Top-1={top1:.1%}, Macro-F1={macro_f1:.3f}).")

    return {
        "task": "classification",
        "samples_evaluated": n,
        "summary": {
            "top1_accuracy": top1,
            "top5_accuracy": top5,
            "macro_precision": round(sum(precs) / len(precs), 4) if precs else 0.0,
            "macro_recall": round(sum(recs) / len(recs), 4) if recs else 0.0,
            "macro_f1": macro_f1,
            "weighted_f1": weighted_f1,
        },
        "per_class": per_class,
        "confusion_matrix": {
            "labels": sorted_labels,
            "matrix": matrix,
        },
        "misclassified_samples": misclassified,
        "recommendations": advice,
    }


def evaluate_panoptic(
    samples: list[dict[str, Any]],
    *,
    thing_classes: list[str] | None = None,
    stuff_classes: list[str] | None = None,
) -> dict[str, Any]:
    """Compute Kirillov et al. (CVPR 2019) Panoptic Quality (PQ = SQ * RQ) across 'things' and 'stuff'.

    Each sample provides:
      - gt_segments:   [{"id": int, "category": str, "is_thing": bool, "mask": 2D array}]
      - pred_segments: [{"id": int, "category": str, "is_thing": bool, "mask": 2D array}]
    Or compact 2D panoptic maps where segment masks are binary 0/1 arrays.
    """
    if not samples:
        raise ValueError("samples must contain at least one panoptic evaluation record.")
    if len(samples) > 500:
        raise ValueError(f"Panoptic evaluation batch ({len(samples)}) exceeds maximum (500 samples).")

    import numpy as np

    total_mask_pixels = 0
    max_total_mask_pixels = 16_777_216
    for s_idx, sample in enumerate(samples):
        gt_segs_chk = sample.get("gt_segments") or []
        pr_segs_chk = sample.get("pred_segments") or []
        if len(gt_segs_chk) > 200 or len(pr_segs_chk) > 200:
            raise ValueError(f"Sample {s_idx} exceeds maximum segment count (200 per side).")
        for seg in (*gt_segs_chk, *pr_segs_chk):
            arr_chk = np.asarray(seg.get("mask"))
            if arr_chk.ndim != 2 or arr_chk.size == 0:
                raise ValueError(f"Sample {s_idx} contains invalid non-2D segment mask.")
            total_mask_pixels += int(arr_chk.size)
            if total_mask_pixels > max_total_mask_pixels:
                raise ValueError(
                    f"Aggregate panoptic mask pixel count exceeds maximum ({max_total_mask_pixels:,})."
                )

    thing_set = {str(c).strip() for c in (thing_classes or []) if str(c).strip()}
    stuff_set = {str(c).strip() for c in (stuff_classes or []) if str(c).strip()}

    iou_sum: dict[str, float] = {}
    tp_c: Counter[str] = Counter()
    fp_c: Counter[str] = Counter()
    fn_c: Counter[str] = Counter()
    cat_is_thing: dict[str, bool] = {}

    for sample in samples:
        gt_segs = list(sample.get("gt_segments") or [])
        pr_segs = list(sample.get("pred_segments") or [])

        # Group by category for exact unique-match IoU > 0.5 pairing (Theorem 1 in Kirillov et al.)
        cats = set()
        for seg in gt_segs:
            c = str(seg.get("category", "unknown"))
            cats.add(c)
            if c not in cat_is_thing:
                cat_is_thing[c] = bool(seg.get("is_thing", c in thing_set or c not in stuff_set))
        for seg in pr_segs:
            c = str(seg.get("category", "unknown"))
            cats.add(c)
            if c not in cat_is_thing:
                cat_is_thing[c] = bool(seg.get("is_thing", c in thing_set or c not in stuff_set))

        for cat in cats:
            g_list = [s for s in gt_segs if str(s.get("category", "unknown")) == cat]
            p_list = [s for s in pr_segs if str(s.get("category", "unknown")) == cat]
            matched_p: set[int] = set()
            matched_g: set[int] = set()
            for gi, gs in enumerate(g_list):
                gm = np.asarray(gs["mask"]) > 0
                for pi, ps in enumerate(p_list):
                    if pi in matched_p:
                        continue
                    pm = np.asarray(ps["mask"]) > 0
                    inter = int(np.count_nonzero(gm & pm))
                    if inter == 0:
                        continue
                    union = int(np.count_nonzero(gm | pm))
                    iou = inter / max(1, union)
                    if iou > 0.5:
                        matched_g.add(gi)
                        matched_p.add(pi)
                        tp_c[cat] += 1
                        iou_sum[cat] = iou_sum.get(cat, 0.0) + iou
                        break
            fn_c[cat] += len(g_list) - len(matched_g)
            fp_c[cat] += len(p_list) - len(matched_p)

    per_class: list[dict[str, Any]] = []
    all_pq: list[float] = []
    all_sq: list[float] = []
    all_rq: list[float] = []
    thing_pq: list[float] = []
    stuff_pq: list[float] = []

    for cat in sorted(cat_is_thing.keys()):
        tp, fp, fn = tp_c[cat], fp_c[cat], fn_c[cat]
        if tp + fp + fn == 0:
            continue
        sq = (iou_sum.get(cat, 0.0) / tp) if tp > 0 else 0.0
        rq = tp / (tp + 0.5 * fp + 0.5 * fn)
        pq = sq * rq
        is_thing = cat_is_thing[cat]
        all_pq.append(pq)
        all_sq.append(sq)
        all_rq.append(rq)
        if is_thing:
            thing_pq.append(pq)
        else:
            stuff_pq.append(pq)
        per_class.append(
            {
                "category": cat,
                "kind": "thing" if is_thing else "stuff",
                "pq": round(pq, 5),
                "sq": round(sq, 5),
                "rq": round(rq, 5),
                "tp": tp,
                "fp": fp,
                "fn": fn,
            }
        )

    return {
        "task": "panoptic_segmentation",
        "samples_evaluated": len(samples),
        "summary": {
            "pq": round(float(np.mean(all_pq)), 5) if all_pq else 0.0,
            "sq": round(float(np.mean(all_sq)), 5) if all_sq else 0.0,
            "rq": round(float(np.mean(all_rq)), 5) if all_rq else 0.0,
            "pq_things": round(float(np.mean(thing_pq)), 5) if thing_pq else 0.0,
            "pq_stuff": round(float(np.mean(stuff_pq)), 5) if stuff_pq else 0.0,
            "num_thing_classes": len(thing_pq),
            "num_stuff_classes": len(stuff_pq),
        },
        "per_class": per_class,
    }
