"""Frontier Post-Training Evaluation Suite:
- F121: Cleanlab-Style Label Noise & Disagreement Auditor
- F130: Slice-by-Slice Model A vs. Model B Regression Matrix (+ TIDE)
- F131: Temporal Flicker Hard-Example Miner (Video Data Flywheel)
- F133: FP32 vs. FP16/INT8 Quantization Parity Audit
"""

from __future__ import annotations

from collections import defaultdict
from typing import Any

from visionops.core.evaluation.tide import compute_tide_diagnostics


def _box_iou(a: list[float], b: list[float]) -> float:
    ax1, ay1, ax2, ay2 = [float(v) for v in a]
    bx1, by1, bx2, by2 = [float(v) for v in b]
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0.0:
        return 0.0
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    return inter / max(area_a + area_b - inter, 1e-9)


def _box_area(box: list[float]) -> float:
    x1, y1, x2, y2 = [float(v) for v in box]
    return max(0.0, x2 - x1) * max(0.0, y2 - y1)


def _size_bucket(box: list[float]) -> str:
    area = _box_area(box)
    if area < 32.0 * 32.0:
        return "small"
    if area < 96.0 * 96.0:
        return "medium"
    return "large"


# ======================================================================
# F121: Cleanlab-Style Label Noise & Disagreement Auditor
# ======================================================================
def audit_label_noise(
    *,
    ground_truth: list[dict[str, Any]],
    reference_predictions: list[dict[str, Any]],
    iou_match: float = 0.50,
    iou_loose: float = 0.25,
    high_conf_threshold: float = 0.65,
) -> dict[str, Any]:
    """Compare existing GT annotations vs. a reference/teacher model to surface label noise."""
    gt_by_img: dict[str, list[dict[str, Any]]] = defaultdict(list)
    pred_by_img: dict[str, list[dict[str, Any]]] = defaultdict(list)

    for g in ground_truth:
        gt_by_img[str(g.get("image") or "default")].append(g)
    for p in reference_predictions:
        pred_by_img[str(p.get("image") or "default")].append(p)

    all_images = sorted(set(gt_by_img.keys()) | set(pred_by_img.keys()))
    findings: list[dict[str, Any]] = []
    counts = {"missing_gt": 0, "spurious_gt": 0, "class_conflict": 0, "loose_box": 0}
    clean_matches = 0

    for img in all_images:
        gts = gt_by_img.get(img, [])
        preds = sorted(pred_by_img.get(img, []), key=lambda x: float(x.get("score", 1.0)), reverse=True)
        matched_gt: set[int] = set()

        for p in preds:
            p_box = p["box_xyxy"]
            p_lbl = str(p["label"])
            p_score = float(p.get("score", 1.0))

            best_gi = -1
            best_iou = 0.0
            for gi, g in enumerate(gts):
                if gi in matched_gt:
                    continue
                iou = _box_iou(p_box, g["box_xyxy"])
                if iou > best_iou:
                    best_iou = iou
                    best_gi = gi

            if best_gi >= 0 and best_iou >= iou_match:
                matched_gt.add(best_gi)
                g_lbl = str(gts[best_gi]["label"])
                if g_lbl == p_lbl:
                    clean_matches += 1
                else:
                    counts["class_conflict"] += 1
                    findings.append(
                        {
                            "issue_type": "class_conflict",
                            "image": img,
                            "severity": round(min(1.0, p_score * best_iou), 3),
                            "gt_label": g_lbl,
                            "suggested_label": p_lbl,
                            "iou": round(best_iou, 3),
                            "gt_box": gts[best_gi]["box_xyxy"],
                            "pred_box": p_box,
                            "reason": f"High overlap (IoU {best_iou:.2f}) but GT='{g_lbl}' vs teacher='{p_lbl}' ({p_score:.2f})",
                        }
                    )
            elif best_gi >= 0 and best_iou >= iou_loose and str(gts[best_gi]["label"]) == p_lbl:
                matched_gt.add(best_gi)
                counts["loose_box"] += 1
                findings.append(
                    {
                        "issue_type": "loose_box",
                        "image": img,
                        "severity": round(min(1.0, p_score * (1.0 - best_iou)), 3),
                        "gt_label": p_lbl,
                        "suggested_label": p_lbl,
                        "iou": round(best_iou, 3),
                        "gt_box": gts[best_gi]["box_xyxy"],
                        "pred_box": p_box,
                        "reason": f"Same class '{p_lbl}' but shifted/loose box boundary (IoU {best_iou:.2f})",
                    }
                )
            elif p_score >= high_conf_threshold:
                counts["missing_gt"] += 1
                findings.append(
                    {
                        "issue_type": "missing_gt",
                        "image": img,
                        "severity": round(p_score, 3),
                        "gt_label": None,
                        "suggested_label": p_lbl,
                        "iou": round(best_iou, 3),
                        "gt_box": None,
                        "pred_box": p_box,
                        "reason": f"Teacher strongly predicts '{p_lbl}' ({p_score:.2f}) with no matching GT annotation",
                    }
                )

        # Any unmatched GT boxes may be spurious/hallucinated human labels
        for gi, g in enumerate(gts):
            if gi not in matched_gt:
                counts["spurious_gt"] += 1
                findings.append(
                    {
                        "issue_type": "spurious_gt",
                        "image": img,
                        "severity": 0.60,
                        "gt_label": str(g["label"]),
                        "suggested_label": None,
                        "iou": 0.0,
                        "gt_box": g["box_xyxy"],
                        "pred_box": None,
                        "reason": f"GT box '{g['label']}' has no supporting teacher detection (possible false/stale GT)",
                    }
                )

    findings.sort(key=lambda x: x["severity"], reverse=True)
    total_events = clean_matches + sum(counts.values())
    health_score = round((clean_matches / total_events) * 100.0, 1) if total_events > 0 else 100.0

    return {
        "images_audited": len(all_images),
        "total_gt": len(ground_truth),
        "total_reference_predictions": len(reference_predictions),
        "clean_matches": clean_matches,
        "dataset_health_score": health_score,
        "issue_counts": counts,
        "total_issues": sum(counts.values()),
        "findings": findings[:200],
    }


# ======================================================================
# F130: Slice-by-Slice Model A vs. Model B Regression Matrix (+ TIDE)
# ======================================================================
def _f1(precision: float, recall: float) -> float:
    return round((2.0 * precision * recall) / max(precision + recall, 1e-9), 4)


def evaluate_slice_regression(
    *,
    ground_truth: list[dict[str, Any]],
    model_a_predictions: list[dict[str, Any]],
    model_b_predictions: list[dict[str, Any]],
    model_a_name: str = "baseline_model_a",
    model_b_name: str = "candidate_model_b",
    iou_pos: float = 0.50,
    max_f1_regression: float = 0.02,
) -> dict[str, Any]:
    """Compare Model B vs. Model A across object-size, per-class, and custom metadata slices with CI gates."""
    slices_gt: dict[str, list[dict[str, Any]]] = defaultdict(list)
    slices_a: dict[str, list[dict[str, Any]]] = defaultdict(list)
    slices_b: dict[str, list[dict[str, Any]]] = defaultdict(list)

    def _assign_slices(records: list[dict[str, Any]], target: dict[str, list[dict[str, Any]]]) -> None:
        for r in records:
            target["all"].append(r)
            sb = _size_bucket(r["box_xyxy"])
            target[f"size:{sb}"].append(r)
            target[f"class:{r['label']}"].append(r)
            for tag in r.get("tags") or []:
                target[f"tag:{tag}"].append(r)

    _assign_slices(ground_truth, slices_gt)
    _assign_slices(model_a_predictions, slices_a)
    _assign_slices(model_b_predictions, slices_b)

    all_slice_names = ["all"] + sorted(k for k in (set(slices_gt.keys()) | set(slices_a.keys()) | set(slices_b.keys())) if k != "all")
    rows: list[dict[str, Any]] = []
    regressions = 0

    for sname in all_slice_names:
        gt_s = slices_gt.get(sname, [])
        pa_s = slices_a.get(sname, [])
        pb_s = slices_b.get(sname, [])
        if not gt_s and not pa_s and not pb_s:
            continue
        ta = compute_tide_diagnostics(gt_s, pa_s, iou_pos=iou_pos)
        tb = compute_tide_diagnostics(gt_s, pb_s, iou_pos=iou_pos)
        f1_a = _f1(ta["precision"], ta["recall"])
        f1_b = _f1(tb["precision"], tb["recall"])
        delta_f1 = round(f1_b - f1_a, 4)
        status = "REGRESSION" if (len(gt_s) > 0 and delta_f1 < -abs(max_f1_regression)) else ("IMPROVED" if delta_f1 > 0.005 else "PASS")
        if status == "REGRESSION":
            regressions += 1
        rows.append(
            {
                "slice": sname,
                "gt_count": len(gt_s),
                "model_a": {"precision": ta["precision"], "recall": ta["recall"], "f1": f1_a, "tide_counts": ta["counts"]},
                "model_b": {"precision": tb["precision"], "recall": tb["recall"], "f1": f1_b, "tide_counts": tb["counts"]},
                "delta_precision": round(tb["precision"] - ta["precision"], 4),
                "delta_recall": round(tb["recall"] - ta["recall"], 4),
                "delta_f1": delta_f1,
                "gate_status": status,
            }
        )

    return {
        "model_a_name": model_a_name,
        "model_b_name": model_b_name,
        "max_f1_regression": max_f1_regression,
        "overall_gate": "FAIL" if regressions > 0 else "PASS",
        "regression_slices_count": regressions,
        "slices_evaluated": len(rows),
        "slices": rows,
    }


# ======================================================================
# F131: Temporal Flicker Hard-Example Miner (Video Data Flywheel)
# ======================================================================
def mine_temporal_flicker(
    *,
    frames: list[dict[str, Any]],
    iou_track: float = 0.45,
) -> dict[str, Any]:
    """Detect blink-out misses and class-flip instability across consecutive video frames (t-1, t, t+1)."""
    ordered = sorted(frames, key=lambda f: int(f.get("frame_index", 0)))
    flicker_events: list[dict[str, Any]] = []

    for i in range(1, len(ordered) - 1):
        prev_f = ordered[i - 1]
        cur_f = ordered[i]
        next_f = ordered[i + 1]

        prev_dets = prev_f.get("detections") or []
        cur_dets = cur_f.get("detections") or []
        next_dets = next_f.get("detections") or []

        for pd in prev_dets:
            p_lbl = str(pd["label"])
            p_box = pd["box_xyxy"]
            # Check if the same object is stably present in t+1
            stable_next = None
            best_n_iou = 0.0
            for nd in next_dets:
                if str(nd["label"]) != p_lbl:
                    continue
                iou = _box_iou(p_box, nd["box_xyxy"])
                if iou >= iou_track and iou > best_n_iou:
                    best_n_iou = iou
                    stable_next = nd
            if stable_next is None:
                continue

            # Expected interpolated box at frame t
            interp_box = [(float(p_box[k]) + float(stable_next["box_xyxy"][k])) * 0.5 for k in range(4)]

            same_cls_found = False
            flipped_cls: str | None = None
            for cd in cur_dets:
                iou_cur = _box_iou(interp_box, cd["box_xyxy"])
                if iou_cur >= iou_track:
                    if str(cd["label"]) == p_lbl:
                        same_cls_found = True
                        break
                    flipped_cls = str(cd["label"])

            if not same_cls_found:
                event_type = "class_flip" if flipped_cls else "blink_out_miss"
                flicker_events.append(
                    {
                        "frame_index": int(cur_f.get("frame_index", i)),
                        "filename": str(cur_f.get("filename") or f"frame_{i:05d}.jpg"),
                        "event_type": event_type,
                        "expected_label": p_lbl,
                        "observed_label": flipped_cls,
                        "neighbor_track_iou": round(best_n_iou, 3),
                        "expected_box_xyxy": [round(v, 1) for v in interp_box],
                        "priority_score": round(0.85 if event_type == "blink_out_miss" else 0.92, 2),
                    }
                )

    unique_hard_frames = sorted({e["frame_index"] for e in flicker_events})
    return {
        "frames_analyzed": len(ordered),
        "flicker_events_count": len(flicker_events),
        "hard_frame_indices": unique_hard_frames,
        "blink_out_count": sum(1 for e in flicker_events if e["event_type"] == "blink_out_miss"),
        "class_flip_count": sum(1 for e in flicker_events if e["event_type"] == "class_flip"),
        "events": flicker_events[:200],
    }


# ======================================================================
# F133: FP32 vs. FP16/INT8 Quantization Parity Audit
# ======================================================================
def audit_quantization_parity(
    *,
    fp32_predictions: list[dict[str, Any]],
    quantized_predictions: list[dict[str, Any]],
    ground_truth: list[dict[str, Any]] | None = None,
    iou_match: float = 0.50,
    max_iou_drift: float = 0.08,
    max_score_mae: float = 0.10,
    min_match_rate: float = 0.90,
) -> dict[str, Any]:
    """Audit deployment parity between baseline FP32 and quantized FP16/INT8/ONNX predictions."""
    fp32_by_img: dict[str, list[dict[str, Any]]] = defaultdict(list)
    quant_by_img: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for p in fp32_predictions:
        fp32_by_img[str(p.get("image") or "default")].append(p)
    for q in quantized_predictions:
        quant_by_img[str(q.get("image") or "default")].append(q)

    all_images = sorted(set(fp32_by_img.keys()) | set(quant_by_img.keys()))
    iou_drifts: list[float] = []
    score_diffs: list[float] = []
    matched = 0
    fp32_dropped = 0
    quant_spurious = 0
    per_image_drift: list[dict[str, Any]] = []

    for img in all_images:
        f_list = sorted(fp32_by_img.get(img, []), key=lambda x: float(x.get("score", 1.0)), reverse=True)
        q_list = sorted(quant_by_img.get(img, []), key=lambda x: float(x.get("score", 1.0)), reverse=True)
        used_q: set[int] = set()
        img_drifts: list[float] = []
        img_drops = 0

        for fp in f_list:
            best_qi = -1
            best_iou = 0.0
            for qi, qp in enumerate(q_list):
                if qi in used_q or str(qp["label"]) != str(fp["label"]):
                    continue
                iou = _box_iou(fp["box_xyxy"], qp["box_xyxy"])
                if iou >= iou_match and iou > best_iou:
                    best_iou = iou
                    best_qi = qi
            if best_qi >= 0:
                used_q.add(best_qi)
                matched += 1
                drift = 1.0 - best_iou
                s_diff = abs(float(fp.get("score", 1.0)) - float(q_list[best_qi].get("score", 1.0)))
                iou_drifts.append(drift)
                score_diffs.append(s_diff)
                img_drifts.append(drift)
            else:
                fp32_dropped += 1
                img_drops += 1

        img_spurious = len(q_list) - len(used_q)
        quant_spurious += img_spurious
        per_image_drift.append(
            {
                "image": img,
                "fp32_count": len(f_list),
                "quantized_count": len(q_list),
                "dropped_boxes": img_drops,
                "spurious_boxes": img_spurious,
                "mean_iou_drift": round(sum(img_drifts) / len(img_drifts), 4) if img_drifts else (1.0 if img_drops > 0 else 0.0),
            }
        )

    total_fp32 = len(fp32_predictions)
    match_rate = round(matched / total_fp32, 4) if total_fp32 > 0 else 1.0
    mean_iou_drift = round(sum(iou_drifts) / len(iou_drifts), 4) if iou_drifts else 0.0
    score_mae = round(sum(score_diffs) / len(score_diffs), 4) if score_diffs else 0.0

    gt_delta: dict[str, Any] | None = None
    if ground_truth:
        t_fp32 = compute_tide_diagnostics(ground_truth, fp32_predictions, iou_pos=iou_match)
        t_quant = compute_tide_diagnostics(ground_truth, quantized_predictions, iou_pos=iou_match)
        f1_fp32 = _f1(t_fp32["precision"], t_fp32["recall"])
        f1_quant = _f1(t_quant["precision"], t_quant["recall"])
        gt_delta = {
            "fp32_f1": f1_fp32,
            "quantized_f1": f1_quant,
            "f1_delta": round(f1_quant - f1_fp32, 4),
            "recall_delta": round(t_quant["recall"] - t_fp32["recall"], 4),
        }

    gate = "PASS"
    if match_rate < min_match_rate or mean_iou_drift > max_iou_drift * 1.5 or score_mae > max_score_mae * 1.5:
        gate = "FAIL"
    elif mean_iou_drift > max_iou_drift or score_mae > max_score_mae:
        gate = "WARN"

    per_image_drift.sort(key=lambda x: (x["dropped_boxes"], x["mean_iou_drift"]), reverse=True)
    return {
        "gate_status": gate,
        "images_audited": len(all_images),
        "fp32_boxes": total_fp32,
        "quantized_boxes": len(quantized_predictions),
        "matched_boxes": matched,
        "match_rate": match_rate,
        "fp32_dropped_boxes": fp32_dropped,
        "quantized_spurious_boxes": quant_spurious,
        "mean_iou_drift": mean_iou_drift,
        "score_mae": score_mae,
        "ground_truth_delta": gt_delta,
        "worst_diverging_images": per_image_drift[:25],
    }
