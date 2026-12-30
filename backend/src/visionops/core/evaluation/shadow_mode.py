"""Shadow Mode & Canary Disagreement Collector with Automated Maker-Checker Feedback Loop.

Runs Production Model A and Candidate Model B silently side-by-side without impacting live users:
  - Per-frame Disagreement Score across detection (1 - box F1), classification (label mismatch +
    probability TVD), and OCR (normalized Levenshtein edit distance)
  - Confidence Drift via Population Stability Index (PSI) and KL Divergence
  - Latency p50/p95 overhead tracking
  - Deterministic Canary Promotion Verdict (READY_FOR_CANARY vs. HOLD_*)
  - Closed-loop routing of high-disagreement frames straight into OcuCycle's Maker-Checker Review Queue
"""

from __future__ import annotations

import math
import time
from datetime import datetime, timezone
from typing import Any

import numpy as np


def _utcnow_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _iou_2d(a: list[float], b: list[float]) -> float:
    x1, y1 = max(float(a[0]), float(b[0])), max(float(a[1]), float(b[1]))
    x2, y2 = min(float(a[2]), float(b[2])), min(float(a[3]), float(b[3]))
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    aa = max(0.0, float(a[2]) - float(a[0])) * max(0.0, float(a[3]) - float(a[1]))
    ab = max(0.0, float(b[2]) - float(b[0])) * max(0.0, float(b[3]) - float(b[1]))
    return inter / max(aa + ab - inter, 1e-12)


def _levenshtein(a: str, b: str) -> int:
    if a == b:
        return 0
    if not a:
        return len(b)
    if not b:
        return len(a)
    if len(a) < len(b):
        a, b = b, a
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, start=1):
        cur = [i]
        for j, cb in enumerate(b, start=1):
            cur.append(min(cur[-1] + 1, prev[j] + 1, prev[j - 1] + (0 if ca == cb else 1)))
        prev = cur
    return prev[-1]


def _compute_psi_and_kl(confs_a: list[float], confs_b: list[float], n_bins: int = 10) -> tuple[float, float]:
    """Compute Population Stability Index (PSI) & KL Divergence between Model A and B confidence distributions."""
    if not confs_a or not confs_b:
        return 0.0, 0.0
    a = np.clip(np.asarray(confs_a, dtype=np.float64), 0.0, 1.0)
    b = np.clip(np.asarray(confs_b, dtype=np.float64), 0.0, 1.0)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ha, _ = np.histogram(a, bins=edges)
    hb, _ = np.histogram(b, bins=edges)
    # Canonical proportion floor (1e-3) matches standard ML observability PSI without log(0) spikes
    pa = np.maximum(ha / max(1.0, float(np.sum(ha))), 1e-3)
    pb = np.maximum(hb / max(1.0, float(np.sum(hb))), 1e-3)
    pa = pa / float(np.sum(pa))
    pb = pb / float(np.sum(pb))
    psi = float(np.sum((pb - pa) * np.log(pb / pa)))
    kl = float(np.sum(pa * np.log(pa / pb)))
    return max(0.0, psi), max(0.0, kl)


def _detection_disagreement(boxes_a: list[dict[str, Any]], boxes_b: list[dict[str, Any]], iou_thr: float = 0.5) -> tuple[float, dict[str, Any]]:
    if not boxes_a and not boxes_b:
        return 0.0, {"matched": 0, "only_a": 0, "only_b": 0}
    matched_b: set[int] = set()
    matched = 0
    for ba in boxes_a:
        best_j, best_iou = -1, 0.0
        for jb, bb in enumerate(boxes_b):
            if jb in matched_b:
                continue
            if str(ba.get("label", "")) != str(bb.get("label", "")):
                continue
            iou = _iou_2d(ba["bbox"], bb["bbox"])
            if iou >= iou_thr and iou > best_iou:
                best_iou, best_j = iou, jb
        if best_j >= 0:
            matched_b.add(best_j)
            matched += 1
    only_a = len(boxes_a) - matched
    only_b = len(boxes_b) - matched
    f1 = (2.0 * matched) / max(1, len(boxes_a) + len(boxes_b))
    return round(1.0 - f1, 5), {"matched": matched, "only_prod_a": only_a, "only_shadow_b": only_b}


def evaluate_shadow_rollout(
    observations: list[dict[str, Any]],
    *,
    task: str = "detection",
    prod_model_name: str = "prod_model_a",
    shadow_model_name: str = "shadow_model_b",
    disagreement_threshold: float = 0.35,
    max_disagreement_rate: float = 0.25,
    confidence_drift_psi_limit: float = 0.20,
    latency_overhead_limit_ms: float = 50.0,
    iou_threshold: float = 0.5,
    auto_enqueue_review: bool = False,
    review_engine: Any | None = None,
    project_id: str = "default",
    actor: str = "shadow_mode",
) -> dict[str, Any]:
    """Compare Production Model A vs. Shadow Candidate Model B across live/replay frames,
    quantify drift & latency overhead, and auto-route high-disagreement frames to Review Queue.
    """
    t0 = time.perf_counter()
    if not observations:
        raise ValueError("observations must contain at least one frame comparing Model A and Model B.")
    if len(observations) > 50_000:
        raise ValueError(f"observations count ({len(observations)}) exceeds maximum (50,000).")

    t_mode = task.strip().lower()
    if t_mode not in {"detection", "classification", "ocr"}:
        raise ValueError(f"Unsupported shadow task: {task!r}. Expected 'detection', 'classification', or 'ocr'.")

    confs_a: list[float] = []
    confs_b: list[float] = []
    lat_a: list[float] = []
    lat_b: list[float] = []
    frame_reports: list[dict[str, Any]] = []
    hard_examples: list[dict[str, Any]] = []

    for idx, obs in enumerate(observations):
        sid = str(obs.get("sample_id") or obs.get("relative_path") or f"frame_{idx:05d}")
        rel = str(obs.get("relative_path") or sid)
        prod = obs.get("prod_a") or {}
        shad = obs.get("shadow_b") or {}

        if prod.get("latency_ms") is not None:
            lat_a.append(float(prod["latency_ms"]))
        if shad.get("latency_ms") is not None:
            lat_b.append(float(shad["latency_ms"]))

        detail: dict[str, Any] = {}
        if t_mode == "detection":
            ba = list(prod.get("boxes") or [])
            bb = list(shad.get("boxes") or [])
            if len(ba) > 500 or len(bb) > 500:
                raise ValueError(f"Observation {idx} box count exceeds maximum (500 per model).")
            for b in ba:
                if b.get("score") is not None:
                    confs_a.append(float(b["score"]))
            for b in bb:
                if b.get("score") is not None:
                    confs_b.append(float(b["score"]))
            disagreement, detail = _detection_disagreement(ba, bb, iou_thr=iou_threshold)
        elif t_mode == "classification":
            la = str(prod.get("label") or "")
            lb = str(shad.get("label") or "")
            ca = float(prod.get("confidence", 0.0))
            cb = float(shad.get("confidence", 0.0))
            confs_a.append(ca)
            confs_b.append(cb)
            disagreement = 0.0 if la == lb else 1.0
            if la == lb:
                disagreement = round(abs(ca - cb) * 0.5, 5)
            detail = {"prod_label": la, "shadow_label": lb, "conf_delta": round(cb - ca, 4)}
        else:  # ocr
            ta = str(prod.get("text") or "").strip()
            tb = str(shad.get("text") or "").strip()
            if len(ta) > 2048 or len(tb) > 2048:
                raise ValueError(f"Observation {idx} OCR text length exceeds maximum (2048).")
            if prod.get("confidence") is not None:
                confs_a.append(float(prod["confidence"]))
            if shad.get("confidence") is not None:
                confs_b.append(float(shad["confidence"]))
            dist = _levenshtein(ta, tb)
            disagreement = round(dist / max(1, len(ta), len(tb)), 5)
            detail = {"prod_text": ta, "shadow_text": tb, "edit_distance": dist}

        is_hard = disagreement >= float(disagreement_threshold)
        rec = {
            "sample_id": sid,
            "relative_path": rel,
            "disagreement_score": round(float(disagreement), 5),
            "flagged_hard_example": is_hard,
            "detail": detail,
        }
        frame_reports.append(rec)
        if is_hard:
            hard_examples.append(rec)

    n = len(observations)
    mean_dis = float(np.mean([r["disagreement_score"] for r in frame_reports]))
    dis_rate = len(hard_examples) / n
    psi, kl = _compute_psi_and_kl(confs_a, confs_b)

    p50_a = float(np.percentile(lat_a, 50)) if lat_a else 0.0
    p95_a = float(np.percentile(lat_a, 95)) if lat_a else 0.0
    p50_b = float(np.percentile(lat_b, 50)) if lat_b else 0.0
    p95_b = float(np.percentile(lat_b, 95)) if lat_b else 0.0
    p95_delta = p95_b - p95_a

    # Auto-route high-disagreement frames back into Maker-Checker Review Queue
    enqueued_review: dict[str, Any] | None = None
    if auto_enqueue_review and review_engine is not None and hard_examples:
        paths = [h["relative_path"] for h in hard_examples]
        labels_by_path: dict[str, list[dict[str, Any]]] = {}
        obs_by_rel = {str(o.get("relative_path") or o.get("sample_id") or f"frame_{i:05d}"): o for i, o in enumerate(observations)}
        for h in hard_examples:
            raw_obs = obs_by_rel.get(h["relative_path"], {})
            boxes_b = list((raw_obs.get("shadow_b") or {}).get("boxes") or [])
            labels_by_path[h["relative_path"]] = [
                {**b, "source": f"shadow:{shadow_model_name}", "disagreement_score": h["disagreement_score"]}
                for b in boxes_b
            ]
        enqueued_review = review_engine.enqueue_samples(
            project_id=project_id,
            relative_paths=paths,
            initial_status="needs_review",
            priority=2,
            labels_by_path=labels_by_path,
            actor=actor,
        )

    # Canary Promotion Decision
    hold_reasons: list[str] = []
    verdict = "READY_FOR_CANARY"
    if dis_rate > float(max_disagreement_rate):
        verdict = "HOLD_DISAGREEMENT_HIGH"
        hold_reasons.append(f"High disagreement rate {dis_rate:.1%} exceeds limit {max_disagreement_rate:.1%}")
    if psi > float(confidence_drift_psi_limit):
        verdict = "HOLD_CONFIDENCE_DRIFT" if verdict == "READY_FOR_CANARY" else verdict
        hold_reasons.append(f"Confidence PSI drift {psi:.4f} exceeds limit {confidence_drift_psi_limit:.4f}")
    if lat_a and lat_b and p95_delta > float(latency_overhead_limit_ms):
        verdict = "HOLD_LATENCY_REGRESSION" if verdict == "READY_FOR_CANARY" else verdict
        hold_reasons.append(f"Shadow p95 latency +{p95_delta:.2f}ms exceeds +{latency_overhead_limit_ms:.1f}ms budget")

    return {
        "operation": "evaluation.shadow_mode_rollout",
        "evaluated_at_utc": _utcnow_iso(),
        "task": t_mode,
        "prod_model": prod_model_name,
        "shadow_model": shadow_model_name,
        "frames_compared": n,
        "summary": {
            "mean_disagreement_score": round(mean_dis, 5),
            "hard_examples_count": len(hard_examples),
            "hard_example_rate": round(dis_rate, 5),
            "confidence_drift_psi": round(psi, 5),
            "confidence_drift_kl": round(kl, 5),
            "prod_p50_ms": round(p50_a, 3),
            "prod_p95_ms": round(p95_a, 3),
            "shadow_p50_ms": round(p50_b, 3),
            "shadow_p95_ms": round(p95_b, 3),
            "p95_latency_delta_ms": round(p95_delta, 3),
        },
        "canary_verdict": verdict,
        "hold_reasons": hold_reasons,
        "exit_code": 0 if verdict == "READY_FOR_CANARY" else 2,
        "enqueued_to_review_queue": enqueued_review,
        "top_disagreements": sorted(hard_examples, key=lambda r: r["disagreement_score"], reverse=True)[:25],
        "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 3),
    }
