"""Embedded DuckDB + PyArrow live analytics, GT/Model overlays, TP/FP/FN run diffs & Brain quality scoring.

Security guarantees:
- Every DuckDB session executes `SET enable_external_access = false` immediately upon creation
  (blocks read_csv, read_parquet, httpfs, filesystem reads, and shell escapes).
- Every NL-to-SQL and user WHERE expression is validated against a strict read-only SQL guardrail
  before execution.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import math
import re
import time
import uuid
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image
from sqlalchemy import delete, select
from sqlalchemy.orm import Session

from visionops.config import Settings
from visionops.core.similarity.engine import SimilarityEngine
from visionops.storage.analytics_models import (
    ModelEvalRunRow,
    SamplePredictionRow,
    SampleQualityRow,
)
from visionops.storage.catalog import DEFAULT_PROJECT_ID, MediaAssetRow, MediaCatalog
from visionops.storage.sharding import ContentAddressedBlobStore
from visionops.storage.vcs import VisionVCSRepo

HAS_DUCKDB = importlib.util.find_spec("duckdb") is not None
HAS_PYARROW = importlib.util.find_spec("pyarrow") is not None
HAS_CV2 = importlib.util.find_spec("cv2") is not None

_FORBIDDEN_SQL_PATTERNS = re.compile(
    r"(;|--|/\*|\*/|\b(drop|delete|insert|update|alter|create|attach|detach|copy|export|import|pragma|install|load|call|set|grant|revoke|truncate|merge|replace|execute|prepare|read_csv|read_parquet|read_json|read_blob|read_text|glob|httpfs|system|shell|getenv)\b)",
    re.IGNORECASE,
)


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


def _box_iou(a: list[float], b: list[float]) -> float:
    ax1, ay1, ax2, ay2 = float(a[0]), float(a[1]), float(a[2]), float(a[3])
    bx1, by1, bx2, by2 = float(b[0]), float(b[1]), float(b[2]), float(b[3])
    ix1 = max(ax1, bx1)
    iy1 = max(ay1, by1)
    ix2 = min(ax2, bx2)
    iy2 = min(ay2, by2)
    iw = max(0.0, ix2 - ix1)
    ih = max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0.0:
        return 0.0
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    denom = area_a + area_b - inter
    return float(inter / denom) if denom > 0.0 else 0.0


def _normalize_box_entry(raw: dict[str, Any]) -> dict[str, Any]:
    box = raw.get("box_xyxy") or raw.get("bbox_xyxy") or raw.get("bbox")
    if box is not None and len(box) == 4:
        b = [float(box[0]), float(box[1]), float(box[2]), float(box[3])]
        # Handle COCO xywh if explicitly flagged
        if raw.get("bbox_format") == "xywh":
            b = [b[0], b[1], b[0] + b[2], b[1] + b[3]]
    else:
        b = [0.0, 0.0, 0.0, 0.0]
    out: dict[str, Any] = {
        "label": str(raw.get("label") or raw.get("class") or raw.get("category") or "object"),
        "box_xyxy": [round(v, 2) for v in b],
    }
    if "score" in raw or "confidence" in raw:
        out["score"] = round(float(raw.get("score", raw.get("confidence", 1.0))), 4)
    if raw.get("polygon"):
        out["polygon"] = raw["polygon"]
    if raw.get("mask_rle"):
        out["mask_rle"] = raw["mask_rle"]
    if raw.get("tags"):
        out["tags"] = list(raw["tags"])
    return out


def match_sample_predictions(
    gt_boxes: list[dict[str, Any]],
    pred_boxes: list[dict[str, Any]],
    *,
    iou_threshold: float = 0.50,
    bg_threshold: float = 0.10,
) -> dict[str, Any]:
    """Greedy IoU matching assigning exact TP / FP (cls/loc/both/dupe/bkg) / FN (miss) tags per box."""
    gts = [_normalize_box_entry(g) for g in gt_boxes]
    preds = sorted(
        [_normalize_box_entry(p) for p in pred_boxes],
        key=lambda d: float(d.get("score", 1.0)),
        reverse=True,
    )
    matched_gt: set[int] = set()
    error_counts: Counter[str] = Counter()
    tp = 0
    fp = 0
    tagged_preds: list[dict[str, Any]] = []

    for p in preds:
        p_lbl = p["label"].strip().lower()
        best_same_iou = -1.0
        best_same_idx = -1
        best_any_iou = -1.0
        best_any_idx = -1
        best_same_dup_iou = -1.0

        for idx, g in enumerate(gts):
            iou = _box_iou(p["box_xyxy"], g["box_xyxy"])
            g_lbl = g["label"].strip().lower()
            if iou > best_any_iou:
                best_any_iou = iou
                best_any_idx = idx
            if g_lbl == p_lbl:
                if idx not in matched_gt and iou > best_same_iou:
                    best_same_iou = iou
                    best_same_idx = idx
                elif idx in matched_gt and iou > best_same_dup_iou:
                    best_same_dup_iou = iou

        if best_same_idx >= 0 and best_same_iou >= iou_threshold:
            matched_gt.add(best_same_idx)
            tp += 1
            p["match_status"] = "tp"
            p["matched_iou"] = round(best_same_iou, 4)
        else:
            fp += 1
            if best_same_dup_iou >= iou_threshold:
                p["match_status"] = "fp_dupe"
                p["matched_iou"] = round(best_same_dup_iou, 4)
                error_counts["dupe"] += 1
            elif best_same_idx >= 0 and best_same_iou >= bg_threshold:
                p["match_status"] = "fp_loc"
                p["matched_iou"] = round(best_same_iou, 4)
                error_counts["loc"] += 1
            elif best_any_idx >= 0 and best_any_iou >= iou_threshold:
                p["match_status"] = "fp_cls"
                p["matched_iou"] = round(best_any_iou, 4)
                error_counts["cls"] += 1
            elif best_any_idx >= 0 and best_any_iou >= bg_threshold:
                p["match_status"] = "fp_both"
                p["matched_iou"] = round(best_any_iou, 4)
                error_counts["both"] += 1
            else:
                p["match_status"] = "fp_bkg"
                p["matched_iou"] = round(max(0.0, best_any_iou), 4)
                error_counts["bkg"] += 1
        tagged_preds.append(p)

    tagged_gts: list[dict[str, Any]] = []
    fn = 0
    for idx, g in enumerate(gts):
        if idx in matched_gt:
            g["match_status"] = "matched"
        else:
            g["match_status"] = "fn_miss"
            fn += 1
            error_counts["miss"] += 1
        tagged_gts.append(g)

    confs = [float(p.get("score", 1.0)) for p in tagged_preds]
    avg_conf = round(sum(confs) / len(confs), 4) if confs else 0.0
    return {
        "tp_count": tp,
        "fp_count": fp,
        "fn_count": fn,
        "avg_confidence": avg_conf,
        "error_types": sorted(error_counts.keys()),
        "error_counts": dict(error_counts),
        "gt": tagged_gts,
        "predictions": tagged_preds,
    }


def validate_readonly_sql_where(where_sql: str) -> str:
    """Strictly validate a user or compiled SQL WHERE fragment against injection / external access."""
    cleaned = (where_sql or "").strip()
    if not cleaned:
        return "1 = 1"
    if len(cleaned) > 1200:
        raise ValueError("SQL filter expression exceeds maximum length (1200 characters)")
    if cleaned.upper().startswith("WHERE "):
        cleaned = cleaned[6:].strip()
    if _FORBIDDEN_SQL_PATTERNS.search(cleaned):
        raise ValueError(
            "Query rejected by read-only DuckDB security gate: only safe SELECT/WHERE filter predicates are allowed"
        )
    if cleaned.count("(") != cleaned.count(")"):
        raise ValueError("Unbalanced parentheses in SQL filter expression")
    return cleaned


def compile_nl_to_sql_where(query_text: str) -> tuple[str, str]:
    """Compile either a direct SQL WHERE clause or natural-language English slice query to safe DuckDB SQL.

    Returns ``(input_mode, where_sql)`` where ``input_mode`` is ``"sql"`` or ``"nl"``.
    """
    raw = (query_text or "").strip()
    if not raw:
        return "nl", "1 = 1"

    # Direct SQL mode when explicitly prefixed with `sql:` or `WHERE ` or containing known column operators
    if raw.lower().startswith("sql:"):
        return "sql", validate_readonly_sql_where(raw[4:].strip())
    if re.match(r"^\s*where\s+", raw, re.IGNORECASE):
        return "sql", validate_readonly_sql_where(raw)
    if re.search(
        r"\b(blur_score|brightness|uniqueness|representativeness|hardness|mistakenness|box_count|label_state|tp_count|fp_count|fn_count|avg_confidence|classes_str|relative_path|error_types_str)\s*(=|!=|<|>|<=|>=|like|ilike|is\s+not|is\s+null|in\b)",
        raw,
        re.IGNORECASE,
    ):
        return "sql", validate_readonly_sql_where(raw)

    # Natural Language -> Safe Read-Only DuckDB WHERE compiler
    low = raw.lower()
    clauses: list[str] = []

    # 1. Explicit numeric comparisons in natural language (e.g. "blur < 25", "brightness > 150", "confidence < 0.6")
    for alias, col in (
        (r"blur(?:_score)?", "blur_score"),
        (r"sharpness", "blur_score"),
        (r"brightness|luma", "brightness"),
        (r"uniqueness", "uniqueness"),
        (r"representativeness", "representativeness"),
        (r"hardness", "hardness"),
        (r"mistakenness|label[\s_-]?noise", "mistakenness"),
        (r"width", "width"),
        (r"height", "height"),
        (r"confidence|conf", "avg_confidence"),
        (r"(?:box(?:es)?|objects?|annotations?|detections?)", "box_count"),
        (r"(?:false\s+negatives?|fn)", "fn_count"),
        (r"(?:false\s+positives?|fp)", "fp_count"),
        (r"(?:true\s+positives?|tp)", "tp_count"),
    ):
        m = re.search(rf"\b{alias}\s*(<=|>=|!=|=|<|>)\s*(\d+(?:\.\d+)?)", low)
        if m:
            clauses.append(f"{col} {m.group(1)} {float(m.group(2))}")

    # Natural phrasing: "more than 3 pedestrians" / "> 3 cars" / "at least 2 boxes"
    m_gt = re.search(r"(?:more\s+than|over|greater\s+than|>\s*)\s*(\d+)\s+([a-z][a-z0-9_-]{1,32})", low)
    if m_gt:
        cnt = int(m_gt.group(1))
        noun = m_gt.group(2).rstrip("s")
        clauses.append(f"box_count > {cnt}")
        if noun not in {"box", "boxe", "object", "detection", "annotation", "label", "item", "image", "frame"}:
            safe_cls = re.sub(r"[^a-z0-9_-]", "", noun)
            if safe_cls:
                clauses.append(f"LOWER(classes_str) LIKE '%{safe_cls}%'")

    m_gte = re.search(r"(?:at\s+least|>=\s*)\s*(\d+)\s+([a-z][a-z0-9_-]{1,32})", low)
    if m_gte:
        cnt = int(m_gte.group(1))
        noun = m_gte.group(2).rstrip("s")
        clauses.append(f"box_count >= {cnt}")
        if noun not in {"box", "boxe", "object", "detection", "annotation", "label", "item", "image", "frame"}:
            safe_cls = re.sub(r"[^a-z0-9_-]", "", noun)
            if safe_cls:
                clauses.append(f"LOWER(classes_str) LIKE '%{safe_cls}%'")

    # 2. Visual lighting / weather / blur adjectives
    if re.search(r"\bdark\b", low) and "brightness" not in " ".join(clauses):
        clauses.append("brightness < 65")
    elif re.search(r"\bdim\b", low) and "brightness" not in " ".join(clauses):
        clauses.append("(brightness >= 65 AND brightness < 115)")
    elif re.search(r"\bbright\b", low) and "brightness" not in " ".join(clauses):
        clauses.append("brightness >= 185")

    if re.search(r"\bnight\b", low):
        clauses.append("(brightness < 80 OR LOWER(relative_path) LIKE '%night%')")
    if re.search(r"\brain(?:y|ing)?\b", low):
        clauses.append("LOWER(relative_path) LIKE '%rain%'")
    if re.search(r"\bblurr?y\b", low) and "blur_score" not in " ".join(clauses):
        clauses.append("blur_score < 20")
    elif re.search(r"\bsharp\b", low) and "blur_score" not in " ".join(clauses):
        clauses.append("blur_score >= 80")

    # 3. Splits
    for sp in ("train", "val", "test"):
        if re.search(rf"\b(?:in\s+)?{sp}(?:\s+split)?\b", low):
            clauses.append(f"split = '{sp}'")
            break

    # 4. Label states
    if re.search(r"\b(missing\s+labels?|unlabeled|no\s+labels?)\b", low):
        clauses.append("label_state = 'unlabeled'")
    elif re.search(r"\b(null\s+labels?|background\s+only|empty\s+labels?)\b", low):
        clauses.append("label_state = 'null'")
    elif re.search(r"\b(annotated|labeled)\b", low):
        clauses.append("label_state = 'annotated'")

    # 5. Brain quality keywords
    if re.search(r"\b(mislabeled|mistaken|label\s+noise|noisy\s+labels?)\b", low):
        clauses.append("mistakenness >= 0.35")
    if re.search(r"\b(hard|hardest|uncertain)\b", low):
        clauses.append("hardness >= 0.5")
    if re.search(r"\b(unique|rare|outlier|outliers)\b", low):
        clauses.append("uniqueness >= 0.4")
    if re.search(r"\b(duplicate|duplicates|near[\s-]?dup)\b", low):
        clauses.append("duplicate_cluster_id IS NOT NULL")

    # 6. Prediction / TIDE error keywords
    if re.search(r"\b(false\s+negatives?|missed\s+objects?|fn\s+errors?)\b", low) and "fn_count" not in " ".join(clauses):
        clauses.append("fn_count > 0")
    if re.search(r"\b(false\s+positives?|fp\s+errors?)\b", low) and "fp_count" not in " ".join(clauses):
        clauses.append("fp_count > 0")
    if re.search(r"\bclass\s+(?:error|swap|confusion)\b", low):
        clauses.append("LOWER(error_types_str) LIKE '%cls%'")
    if re.search(r"\blocalization\s+error|\bloc\s+error\b", low):
        clauses.append("LOWER(error_types_str) LIKE '%loc%'")

    # 7. Explicit class mention: `class pedestrian` / `with pedestrian` / `containing car`
    for m_cls in re.finditer(r"\b(?:class|label|with|containing)\s+['\"]?([a-z][a-z0-9_-]{1,32})['\"]?", low):
        tok = m_cls.group(1).rstrip("s")
        if tok not in {
            "blur", "brightness", "dark", "dim", "bright", "more", "less", "at", "high", "low",
            "missing", "no", "false", "true", "unique", "hard", "sharp", "blurry", "night", "rain",
            "train", "val", "test", "label", "box", "boxes",
        }:
            safe_cls = re.sub(r"[^a-z0-9_-]", "", tok)
            if safe_cls and f"LIKE '%{safe_cls}%'" not in " ".join(clauses):
                clauses.append(f"LOWER(classes_str) LIKE '%{safe_cls}%'")

    # Fallback: safe filename/path substring match if no structured predicate matched
    if not clauses:
        safe_tok = re.sub(r"[^a-z0-9_./-]", "", low)
        if safe_tok:
            clauses.append(
                f"(LOWER(relative_path) LIKE '%{safe_tok}%' OR LOWER(classes_str) LIKE '%{safe_tok}%')"
            )
        else:
            clauses.append("1 = 1")

    where_sql = validate_readonly_sql_where(" AND ".join(clauses))
    return "nl", where_sql


def _compute_image_visual_metrics(path: Path) -> dict[str, Any]:
    """Compute width, height, aspect ratio, Laplacian blur variance & mean brightness safely."""
    try:
        if HAS_CV2:
            import cv2  # type: ignore[import-not-found]

            arr = cv2.imread(str(path), cv2.IMREAD_COLOR)
            if arr is not None and arr.size > 0:
                h, w = arr.shape[:2]
                gray = cv2.cvtColor(arr, cv2.COLOR_BGR2GRAY)
                # Downscale very large images for fast consistent sharpness scoring
                if max(w, h) > 640:
                    scale = 640.0 / float(max(w, h))
                    gray_s = cv2.resize(gray, (max(16, int(w * scale)), max(16, int(h * scale))))
                else:
                    gray_s = gray
                blur = float(cv2.Laplacian(gray_s, cv2.CV_64F).var())
                brightness = float(gray_s.mean())
                return {
                    "width": int(w),
                    "height": int(h),
                    "aspect_ratio": round(w / max(1, h), 4),
                    "blur_score": round(blur, 2),
                    "brightness": round(brightness, 2),
                }
        with Image.open(path) as im:
            w, h = im.size
            gray_im = im.convert("L")
            if max(w, h) > 640:
                gray_im.thumbnail((640, 640))
            g = np.asarray(gray_im, dtype=np.float32)
            # 4-neighbor discrete Laplacian variance
            if g.shape[0] >= 3 and g.shape[1] >= 3:
                lap = (
                    -4.0 * g[1:-1, 1:-1]
                    + g[:-2, 1:-1]
                    + g[2:, 1:-1]
                    + g[1:-1, :-2]
                    + g[1:-1, 2:]
                )
                blur = float(np.var(lap))
            else:
                blur = 0.0
            brightness = float(np.mean(g)) if g.size > 0 else 0.0
            return {
                "width": int(w),
                "height": int(h),
                "aspect_ratio": round(w / max(1, h), 4),
                "blur_score": round(blur, 2),
                "brightness": round(brightness, 2),
            }
    except Exception:
        return {
            "width": None,
            "height": None,
            "aspect_ratio": None,
            "blur_score": None,
            "brightness": None,
        }


class CatalogAnalyticsEngine:
    """Embedded DuckDB + PyArrow analytics, GT/Model overlays, TP/FP/FN diffs & Brain quality scoring."""

    def __init__(
        self,
        settings: Settings,
        catalog: MediaCatalog,
        similarity: SimilarityEngine | None = None,
    ) -> None:
        self.settings = settings
        self.catalog = catalog
        self.similarity = similarity
        self.engine = catalog.engine
        for model in (ModelEvalRunRow, SamplePredictionRow, SampleQualityRow):
            model.__table__.create(bind=self.engine, checkfirst=True)

    def _project_vcs(self, project_id: str) -> VisionVCSRepo | None:
        try:
            proj = self.catalog.get_project(project_id)
            if not proj:
                return None
            art_dir = (
                self.settings.state_dir.resolve()
                if project_id == DEFAULT_PROJECT_ID
                else Path(proj["artifacts_root_path"]).resolve()
            )
            vcs_dir = art_dir / "visionvcs"
            if not vcs_dir.exists():
                return None
            bstore = ContentAddressedBlobStore(art_dir / "blob_store")
            return VisionVCSRepo(vcs_dir, blob_store=bstore)
        except Exception:
            return None

    def _load_vcs_head_map(self, project_id: str) -> dict[str, dict[str, Any]]:
        """Return relative_path -> {split, label_state, annotations} from VisionVCS HEAD (or staging index)."""
        vcs = self._project_vcs(project_id)
        if not vcs:
            return {}
        try:
            st = vcs.status()
            samples: dict[str, Any] = {}
            if st.get("head_commit"):
                samples, _ont = vcs.get_commit_tree(st["head_commit"])
            else:
                idx = vcs._load_index()
                samples = dict(idx.get("samples") or {})
            out: dict[str, dict[str, Any]] = {}
            for sid, info in samples.items():
                rel = str(info.get("relative_path") or sid)
                anns = list(info.get("annotations") or [])
                out[rel] = {
                    "split": str(info.get("split") or "unassigned"),
                    "label_state": str(info.get("label_state") or ("annotated" if anns else "unlabeled")),
                    "annotations": [_normalize_box_entry(a) for a in anns],
                    "width": (info.get("metadata") or {}).get("width"),
                    "height": (info.get("metadata") or {}).get("height"),
                }
            return out
        except Exception:
            return {}

    # ------------------------------------------------------------------
    # Versioned Model Runs & Per-Sample TP / FP / FN Storage
    # ------------------------------------------------------------------
    def register_eval_run(
        self,
        *,
        project_id: str = DEFAULT_PROJECT_ID,
        run_name: str,
        model_name: str = "custom-model",
        task_type: str = "detection",
        root_alias: str = "output",
        gt_by_sample: dict[str, list[dict[str, Any]]] | None = None,
        preds_by_sample: dict[str, list[dict[str, Any]]] | None = None,
        slices_by_sample: dict[str, list[str]] | None = None,
        dimensions_by_sample: dict[str, tuple[int, int]] | None = None,
        iou_threshold: float = 0.50,
        source_commit_id: str | None = None,
    ) -> dict[str, Any]:
        """Persist a versioned model evaluation run with per-sample TP/FP/FN + TIDE error tags."""
        run_id = f"run_{uuid.uuid4().hex[:10]}"
        gt_map = dict(gt_by_sample or {})
        pred_map = dict(preds_by_sample or {})
        slices_map = dict(slices_by_sample or {})
        dims_map = dict(dimensions_by_sample or {})

        all_paths = sorted(set(gt_map.keys()) | set(pred_map.keys()))
        total_tp = 0
        total_fp = 0
        total_fn = 0
        tide_totals: Counter[str] = Counter()
        now = _utcnow()

        sample_rows: list[SamplePredictionRow] = []
        for rel in all_paths:
            matched = match_sample_predictions(
                gt_map.get(rel, []),
                pred_map.get(rel, []),
                iou_threshold=iou_threshold,
            )
            total_tp += matched["tp_count"]
            total_fp += matched["fp_count"]
            total_fn += matched["fn_count"]
            for k, v in matched["error_counts"].items():
                tide_totals[k] += v
            w, h = dims_map.get(rel, (None, None))
            sample_rows.append(
                SamplePredictionRow(
                    project_id=project_id,
                    run_id=run_id,
                    root_alias=root_alias,
                    relative_path=rel,
                    width=w,
                    height=h,
                    tp_count=matched["tp_count"],
                    fp_count=matched["fp_count"],
                    fn_count=matched["fn_count"],
                    avg_confidence=matched["avg_confidence"],
                    error_types_json=json.dumps(matched["error_types"]),
                    gt_json=json.dumps(matched["gt"]),
                    predictions_json=json.dumps(matched["predictions"]),
                    slices_json=json.dumps(slices_map.get(rel, [])),
                    updated_at=now,
                )
            )

        precision = round(total_tp / (total_tp + total_fp), 4) if (total_tp + total_fp) > 0 else 0.0
        recall = round(total_tp / (total_tp + total_fn), 4) if (total_tp + total_fn) > 0 else 0.0
        f1 = round(2 * precision * recall / (precision + recall), 4) if (precision + recall) > 0 else 0.0
        summary = {
            "samples_evaluated": len(all_paths),
            "tp": total_tp,
            "fp": total_fp,
            "fn": total_fn,
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "tide_errors": {k: int(tide_totals.get(k, 0)) for k in ("cls", "loc", "both", "dupe", "bkg", "miss")},
        }

        with Session(self.engine) as session:
            run_row = ModelEvalRunRow(
                id=run_id,
                project_id=project_id,
                run_name=run_name.strip() or run_id,
                model_name=model_name.strip() or "custom-model",
                task_type=task_type,
                source_commit_id=source_commit_id,
                iou_threshold=float(iou_threshold),
                summary_json=json.dumps(summary),
                created_at=now,
            )
            session.add(run_row)
            session.add_all(sample_rows)
            session.commit()
            session.refresh(run_row)
            return run_row.to_dict()

    def list_eval_runs(self, project_id: str = DEFAULT_PROJECT_ID) -> list[dict[str, Any]]:
        with Session(self.engine) as session:
            rows = session.scalars(
                select(ModelEvalRunRow)
                .where(ModelEvalRunRow.project_id == project_id)
                .order_by(ModelEvalRunRow.created_at.desc())
            ).all()
            return [r.to_dict() for r in rows]

    def delete_eval_run(self, project_id: str, run_id: str) -> bool:
        with Session(self.engine) as session:
            row = session.get(ModelEvalRunRow, run_id)
            if not row or row.project_id != project_id:
                return False
            session.execute(
                delete(SamplePredictionRow).where(
                    SamplePredictionRow.project_id == project_id,
                    SamplePredictionRow.run_id == run_id,
                )
            )
            session.delete(row)
            session.commit()
            return True

    def diff_eval_runs(
        self,
        *,
        project_id: str = DEFAULT_PROJECT_ID,
        run_a_id: str,
        run_b_id: str,
    ) -> dict[str, Any]:
        """Fast run-vs-run TP/FP/FN & TIDE regression diff returning exact clickable drill-down sample lists."""
        t0 = time.perf_counter()
        with Session(self.engine) as session:
            run_a = session.get(ModelEvalRunRow, run_a_id)
            run_b = session.get(ModelEvalRunRow, run_b_id)
            if not run_a or run_a.project_id != project_id:
                raise ValueError(f"Model Run A {run_a_id!r} not found in project {project_id!r}")
            if not run_b or run_b.project_id != project_id:
                raise ValueError(f"Model Run B {run_b_id!r} not found in project {project_id!r}")

            rows_a = {
                r.relative_path: r
                for r in session.scalars(
                    select(SamplePredictionRow).where(
                        SamplePredictionRow.project_id == project_id,
                        SamplePredictionRow.run_id == run_a_id,
                    )
                ).all()
            }
            rows_b = {
                r.relative_path: r
                for r in session.scalars(
                    select(SamplePredictionRow).where(
                        SamplePredictionRow.project_id == project_id,
                        SamplePredictionRow.run_id == run_b_id,
                    )
                ).all()
            }
            run_a_dict = run_a.to_dict()
            run_b_dict = run_b.to_dict()

        all_paths = sorted(set(rows_a.keys()) | set(rows_b.keys()))
        b_fixed_a_fn: list[str] = []
        b_fixed_a_fp: list[str] = []
        b_regressed_fn: list[str] = []
        b_regressed_fp: list[str] = []
        tide_a_paths: dict[str, list[str]] = {k: [] for k in ("cls", "loc", "both", "dupe", "bkg", "miss")}
        tide_b_paths: dict[str, list[str]] = {k: [] for k in ("cls", "loc", "both", "dupe", "bkg", "miss")}
        per_slice: dict[str, dict[str, Any]] = {}

        for rel in all_paths:
            ra = rows_a.get(rel)
            rb = rows_b.get(rel)
            a_tp, a_fp, a_fn = (ra.tp_count, ra.fp_count, ra.fn_count) if ra else (0, 0, 0)
            b_tp, b_fp, b_fn = (rb.tp_count, rb.fp_count, rb.fn_count) if rb else (0, 0, 0)

            if b_fn < a_fn:
                b_fixed_a_fn.append(rel)
            elif b_fn > a_fn:
                b_regressed_fn.append(rel)
            if b_fp < a_fp:
                b_fixed_a_fp.append(rel)
            elif b_fp > a_fp:
                b_regressed_fp.append(rel)

            for err_t in json.loads(ra.error_types_json or "[]") if ra else []:
                if err_t in tide_a_paths:
                    tide_a_paths[err_t].append(rel)
            for err_t in json.loads(rb.error_types_json or "[]") if rb else []:
                if err_t in tide_b_paths:
                    tide_b_paths[err_t].append(rel)

            slices = set(json.loads(ra.slices_json or "[]") if ra else []) | set(
                json.loads(rb.slices_json or "[]") if rb else []
            )
            if not slices:
                slices = {"all"}
            for sl in slices:
                entry = per_slice.setdefault(
                    sl,
                    {"slice": sl, "a_tp": 0, "a_fp": 0, "a_fn": 0, "b_tp": 0, "b_fp": 0, "b_fn": 0, "samples": []},
                )
                entry["a_tp"] += a_tp
                entry["a_fp"] += a_fp
                entry["a_fn"] += a_fn
                entry["b_tp"] += b_tp
                entry["b_fp"] += b_fp
                entry["b_fn"] += b_fn
                entry["samples"].append(rel)

        slice_matrix: list[dict[str, Any]] = []
        for sl, e in sorted(per_slice.items()):
            a_f1 = (2 * e["a_tp"]) / max(1, 2 * e["a_tp"] + e["a_fp"] + e["a_fn"])
            b_f1 = (2 * e["b_tp"]) / max(1, 2 * e["b_tp"] + e["b_fp"] + e["b_fn"])
            slice_matrix.append(
                {
                    "slice": sl,
                    "sample_count": len(e["samples"]),
                    "f1_a": round(a_f1, 4),
                    "f1_b": round(b_f1, 4),
                    "delta_f1": round(b_f1 - a_f1, 4),
                    "samples": e["samples"],
                }
            )

        sum_a = run_a_dict["summary"]
        sum_b = run_b_dict["summary"]
        return {
            "project_id": project_id,
            "run_a": run_a_dict,
            "run_b": run_b_dict,
            "query_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            "deltas": {
                "delta_f1": round(float(sum_b.get("f1", 0.0)) - float(sum_a.get("f1", 0.0)), 4),
                "delta_tp": int(sum_b.get("tp", 0)) - int(sum_a.get("tp", 0)),
                "delta_fp": int(sum_b.get("fp", 0)) - int(sum_a.get("fp", 0)),
                "delta_fn": int(sum_b.get("fn", 0)) - int(sum_a.get("fn", 0)),
            },
            "drilldowns": {
                "b_fixed_a_fn": {"label": "Model B Fixed Model A False Negatives", "count": len(b_fixed_a_fn), "samples": b_fixed_a_fn},
                "b_fixed_a_fp": {"label": "Model B Eliminated Model A False Positives", "count": len(b_fixed_a_fp), "samples": b_fixed_a_fp},
                "b_regressed_fn": {"label": "Model B Regressed (New False Negatives)", "count": len(b_regressed_fn), "samples": b_regressed_fn},
                "b_regressed_fp": {"label": "Model B Regressed (New False Positives)", "count": len(b_regressed_fp), "samples": b_regressed_fp},
            },
            "tide_drilldowns": {
                "run_a": {k: {"count": len(v), "samples": v} for k, v in tide_a_paths.items()},
                "run_b": {k: {"count": len(v), "samples": v} for k, v in tide_b_paths.items()},
            },
            "slice_matrix": slice_matrix,
        }

    def get_batch_overlays(
        self,
        *,
        project_id: str = DEFAULT_PROJECT_ID,
        relative_paths: list[str],
        run_a_id: str | None = None,
        run_b_id: str | None = None,
        include_gt: bool = True,
        min_confidence: float = 0.0,
    ) -> dict[str, Any]:
        """Fetch GT + Model A + Model B boxes/polygons and TP/FP/FN badges for visible Catalog assets."""
        t0 = time.perf_counter()
        uniq_paths = list(dict.fromkeys([p for p in relative_paths if p]))[:250]
        if not uniq_paths:
            return {"query_ms": 0.0, "overlays": {}}

        vcs_map = self._load_vcs_head_map(project_id) if include_gt else {}
        run_ids = [rid for rid in (run_a_id, run_b_id) if rid]

        preds_by_run: dict[str, dict[str, SamplePredictionRow]] = {}
        if run_ids:
            with Session(self.engine) as session:
                rows = session.scalars(
                    select(SamplePredictionRow).where(
                        SamplePredictionRow.project_id == project_id,
                        SamplePredictionRow.run_id.in_(run_ids),
                        SamplePredictionRow.relative_path.in_(uniq_paths),
                    )
                ).all()
                for r in rows:
                    preds_by_run.setdefault(r.run_id, {})[r.relative_path] = r

        quality_map: dict[str, SampleQualityRow] = {}
        with Session(self.engine) as session:
            qrows = session.scalars(
                select(SampleQualityRow).where(
                    SampleQualityRow.project_id == project_id,
                    SampleQualityRow.relative_path.in_(uniq_paths),
                )
            ).all()
            for qr in qrows:
                quality_map[qr.relative_path] = qr

        overlays: dict[str, dict[str, Any]] = {}
        for rel in uniq_paths:
            ra = preds_by_run.get(run_a_id or "", {}).get(rel)
            rb = preds_by_run.get(run_b_id or "", {}).get(rel)
            qr = quality_map.get(rel)
            vcs_info = vcs_map.get(rel)

            gt_list: list[dict[str, Any]] = []
            if include_gt:
                if ra and ra.gt_json and ra.gt_json != "[]":
                    gt_list = json.loads(ra.gt_json)
                elif rb and rb.gt_json and rb.gt_json != "[]":
                    gt_list = json.loads(rb.gt_json)
                elif vcs_info:
                    gt_list = vcs_info.get("annotations", [])

            def _filter_preds(row: SamplePredictionRow | None) -> list[dict[str, Any]]:
                if not row:
                    return []
                items = json.loads(row.predictions_json or "[]")
                return [p for p in items if float(p.get("score", 1.0)) >= min_confidence]

            model_a_preds = _filter_preds(ra)
            model_b_preds = _filter_preds(rb)

            w = (ra.width if ra and ra.width else None) or (rb.width if rb and rb.width else None) or (qr.width if qr and qr.width else None) or (vcs_info.get("width") if vcs_info else None)
            h = (ra.height if ra and ra.height else None) or (rb.height if rb and rb.height else None) or (qr.height if qr and qr.height else None) or (vcs_info.get("height") if vcs_info else None)

            if gt_list or model_a_preds or model_b_preds or qr:
                overlays[rel] = {
                    "width": w,
                    "height": h,
                    "gt": gt_list,
                    "model_a": model_a_preds,
                    "model_b": model_b_preds,
                    "run_a_stats": (
                        {
                            "tp": ra.tp_count,
                            "fp": ra.fp_count,
                            "fn": ra.fn_count,
                            "error_types": json.loads(ra.error_types_json or "[]"),
                        }
                        if ra
                        else None
                    ),
                    "run_b_stats": (
                        {
                            "tp": rb.tp_count,
                            "fp": rb.fp_count,
                            "fn": rb.fn_count,
                            "error_types": json.loads(rb.error_types_json or "[]"),
                        }
                        if rb
                        else None
                    ),
                    "quality": (
                        {
                            "blur_score": qr.blur_score,
                            "brightness": qr.brightness,
                            "uniqueness": qr.uniqueness,
                            "hardness": qr.hardness,
                            "mistakenness": qr.mistakenness,
                            "split": qr.split,
                            "label_state": qr.label_state,
                        }
                        if qr
                        else None
                    ),
                }

        return {
            "query_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            "overlays": overlays,
        }

    # ------------------------------------------------------------------
    # Automatic Brain Quality Scoring (Uniqueness, Hardness, Mistakenness, Blur, Brightness, Dupes)
    # ------------------------------------------------------------------
    def score_project_quality(
        self,
        *,
        project_id: str = DEFAULT_PROJECT_ID,
        root_alias: str = "output",
        max_samples: int = 50_000,
        run_id: str | None = None,
    ) -> dict[str, Any]:
        """Compute and persist per-sample Brain Quality metrics for live DuckDB cross-filtering & sorting."""
        t0 = time.perf_counter()
        rm = self.catalog.get_root_manager(project_id)
        vcs_map = self._load_vcs_head_map(project_id)

        with Session(self.engine) as session:
            assets = session.scalars(
                select(MediaAssetRow)
                .where(
                    MediaAssetRow.project_id == project_id,
                    MediaAssetRow.root_alias == root_alias,
                    MediaAssetRow.media_type == "image",
                )
                .order_by(MediaAssetRow.id.asc())
                .limit(max_samples)
            ).all()

            # Load latest (or specified) eval run predictions for hardness & mistakenness
            target_run_id = run_id
            if not target_run_id:
                latest_run = session.scalar(
                    select(ModelEvalRunRow)
                    .where(ModelEvalRunRow.project_id == project_id)
                    .order_by(ModelEvalRunRow.created_at.desc())
                    .limit(1)
                )
                if latest_run:
                    target_run_id = latest_run.id

            pred_map: dict[str, SamplePredictionRow] = {}
            if target_run_id:
                for pr in session.scalars(
                    select(SamplePredictionRow).where(
                        SamplePredictionRow.project_id == project_id,
                        SamplePredictionRow.run_id == target_run_id,
                    )
                ).all():
                    pred_map[pr.relative_path] = pr

        if not assets:
            return {
                "project_id": project_id,
                "root_alias": root_alias,
                "scored_count": 0,
                "elapsed_seconds": round(time.perf_counter() - t0, 4),
                "duplicate_clusters": 0,
            }

        # Compute Uniqueness, Representativeness & Duplicate Clusters from embeddings when available
        uniq_map: dict[str, float] = {}
        repr_map: dict[str, float] = {}
        dupe_map: dict[str, str] = {}
        dupe_cluster_count = 0

        if self.similarity is not None:
            try:
                vec_rows = self.similarity.load_project_vectors(project_id)
                if len(vec_rows) >= 2:
                    # Cap dense pairwise matrix safely at 4000 vectors; above that sample 512 prototypes for O(N) speed
                    mat = np.stack([r["vector"] for r in vec_rows], axis=0).astype(np.float32)
                    norms = np.linalg.norm(mat, axis=1, keepdims=True)
                    norms = np.where(norms == 0, 1.0, norms)
                    mat = mat / norms
                    paths = [str(r["relative_path"]) for r in vec_rows]
                    n_vecs = len(paths)
                    if n_vecs <= 2500:
                        sim_mat = mat @ mat.T
                        np.fill_diagonal(sim_mat, -1.0)
                        max_sims = np.max(sim_mat, axis=1)
                        k = min(8, n_vecs - 1)
                        topk = np.partition(sim_mat, -k, axis=1)[:, -k:]
                        mean_topk = np.mean(topk, axis=1)
                        for idx, rel in enumerate(paths):
                            uniq_map[rel] = round(float(max(0.0, min(1.0, 1.0 - max_sims[idx]))), 4)
                            repr_map[rel] = round(float(max(0.0, min(1.0, mean_topk[idx]))), 4)
                        # Connected duplicate components at cosine >= 0.96
                        visited: set[int] = set()
                        for i in range(n_vecs):
                            if i in visited:
                                continue
                            nbrs = np.where(sim_mat[i] >= 0.96)[0]
                            if len(nbrs) > 0:
                                dupe_cluster_count += 1
                                cid = f"dup_{dupe_cluster_count:04d}"
                                dupe_map[paths[i]] = cid
                                visited.add(i)
                                for j in nbrs:
                                    dupe_map[paths[int(j)]] = cid
                                    visited.add(int(j))
                    else:
                        # Fast O(N * 512) prototype approximation for 10k-1M embeddings
                        step = max(1, n_vecs // 512)
                        anchors = mat[::step]
                        sim_a = mat @ anchors.T
                        max_sims = np.max(sim_a, axis=1)
                        mean_sims = np.mean(np.sort(sim_a, axis=1)[:, -min(8, anchors.shape[0]) :], axis=1)
                        for idx, rel in enumerate(paths):
                            uniq_map[rel] = round(float(max(0.0, min(1.0, 1.0 - max_sims[idx]))), 4)
                            repr_map[rel] = round(float(max(0.0, min(1.0, mean_sims[idx]))), 4)
            except Exception:
                pass

        # Fallback exact duplicate grouping by file size + SHA-256 prefix when no embeddings indexed yet
        if not dupe_map:
            by_size: dict[int, list[MediaAssetRow]] = {}
            for a in assets:
                by_size.setdefault(a.size_bytes, []).append(a)
            for sz, grp in by_size.items():
                if len(grp) < 2 or sz == 0:
                    continue
                by_hash: dict[str, list[str]] = {}
                for a in grp:
                    try:
                        p = rm.resolve(root_alias, a.relative_path, require_writable=False)
                        h = hashlib.sha256(p.read_bytes()[:65536]).hexdigest()[:16]
                        by_hash.setdefault(h, []).append(a.relative_path)
                    except Exception:
                        continue
                for h_key, rels in by_hash.items():
                    if len(rels) >= 2:
                        dupe_cluster_count += 1
                        cid = f"dup_{dupe_cluster_count:04d}"
                        for r in rels:
                            dupe_map[r] = cid

        now = _utcnow()
        scored = 0
        with Session(self.engine) as session:
            existing_map = {
                r.relative_path: r
                for r in session.scalars(
                    select(SampleQualityRow).where(
                        SampleQualityRow.project_id == project_id,
                        SampleQualityRow.root_alias == root_alias,
                    )
                ).all()
            }

            for asset in assets:
                rel = asset.relative_path
                try:
                    full_p = rm.resolve(root_alias, rel, require_writable=False)
                except Exception:
                    continue
                vis = _compute_image_visual_metrics(full_p)
                if vis["width"] and vis["height"]:
                    asset.width = vis["width"]
                    asset.height = vis["height"]

                vcs_info = vcs_map.get(rel)
                pr = pred_map.get(rel)

                classes: set[str] = set()
                box_count = 0
                split = "unassigned"
                label_state = "unlabeled"

                if vcs_info:
                    split = vcs_info.get("split") or "unassigned"
                    label_state = vcs_info.get("label_state") or "unlabeled"
                    anns = vcs_info.get("annotations") or []
                    box_count = len(anns)
                    for a in anns:
                        classes.add(str(a.get("label") or "object"))

                if pr:
                    gt_items = json.loads(pr.gt_json or "[]")
                    pred_items = json.loads(pr.predictions_json or "[]")
                    if gt_items:
                        label_state = "annotated"
                        box_count = max(box_count, len(gt_items))
                        for g in gt_items:
                            classes.add(str(g.get("label") or "object"))
                    for p_it in pred_items:
                        classes.add(str(p_it.get("label") or "object"))

                # Hardness: prediction entropy / low-margin confidence from eval run, else visual difficulty proxy
                if pr:
                    pred_items = json.loads(pr.predictions_json or "[]")
                    if pred_items:
                        entropies = []
                        for p_it in pred_items:
                            c = max(0.01, min(0.99, float(p_it.get("score", 0.5))))
                            ent = -(c * math.log2(c) + (1.0 - c) * math.log2(1.0 - c))
                            entropies.append(ent)
                        hardness = round(float(sum(entropies) / len(entropies)), 4)
                    else:
                        hardness = 0.85 if pr.fn_count > 0 else 0.10
                    # Mistakenness: high-confidence disagreements (FP + FN + cls swaps)
                    err_denom = max(1, pr.tp_count + pr.fp_count + pr.fn_count)
                    high_conf_fp = sum(
                        1
                        for p_it in pred_items
                        if str(p_it.get("match_status", "")).startswith("fp_") and float(p_it.get("score", 0.0)) >= 0.65
                    )
                    mistakenness = round(
                        min(1.0, (pr.fp_count + pr.fn_count + 0.5 * high_conf_fp) / float(err_denom)),
                        4,
                    )
                else:
                    # Visual difficulty heuristic when no model run exists yet (dark or blurry = harder)
                    b_pen = max(0.0, min(1.0, (45.0 - float(vis["blur_score"] or 45.0)) / 45.0))
                    l_pen = max(0.0, min(1.0, abs(float(vis["brightness"] or 128.0) - 128.0) / 128.0))
                    hardness = round(min(1.0, 0.6 * b_pen + 0.4 * l_pen), 4)
                    mistakenness = 0.0

                # Fallback uniqueness/representativeness from visual signature if no embeddings yet
                uniq = uniq_map.get(rel)
                rep = repr_map.get(rel)
                if uniq is None:
                    blur_n = min(1.0, float(vis["blur_score"] or 50.0) / 250.0)
                    luma_n = float(vis["brightness"] or 128.0) / 255.0
                    uniq = round(min(1.0, abs(luma_n - 0.5) * 1.1 + (1.0 - blur_n) * 0.35), 4)
                    rep = round(max(0.0, 1.0 - uniq), 4)

                row = existing_map.get(rel)
                if row is None:
                    row = SampleQualityRow(
                        project_id=project_id,
                        root_alias=root_alias,
                        relative_path=rel,
                    )
                    session.add(row)
                row.width = vis["width"]
                row.height = vis["height"]
                row.aspect_ratio = vis["aspect_ratio"]
                row.blur_score = vis["blur_score"]
                row.brightness = vis["brightness"]
                row.uniqueness = uniq
                row.representativeness = rep
                row.hardness = hardness
                row.mistakenness = mistakenness
                row.box_count = box_count
                row.label_state = label_state
                row.split = split
                row.classes_json = json.dumps(sorted(classes))
                row.duplicate_cluster_id = dupe_map.get(rel)
                row.updated_at = now
                scored += 1

            session.commit()

        return {
            "project_id": project_id,
            "root_alias": root_alias,
            "scored_count": scored,
            "run_id_used": target_run_id,
            "duplicate_clusters": dupe_cluster_count,
            "elapsed_seconds": round(time.perf_counter() - t0, 4),
        }

    # ------------------------------------------------------------------
    # Embedded Read-Only DuckDB + PyArrow Table Builder
    # ------------------------------------------------------------------
    def _build_project_rows(
        self,
        *,
        project_id: str,
        root_alias: str,
        media_type: str = "image",
        run_id: str | None = None,
    ) -> list[dict[str, Any]]:
        with Session(self.engine) as session:
            conds = [
                MediaAssetRow.project_id == project_id,
                MediaAssetRow.root_alias == root_alias,
            ]
            if media_type != "all":
                conds.append(MediaAssetRow.media_type == media_type)
            assets = session.scalars(select(MediaAssetRow).where(*conds).order_by(MediaAssetRow.id.asc())).all()

            qmap = {
                r.relative_path: r
                for r in session.scalars(
                    select(SampleQualityRow).where(
                        SampleQualityRow.project_id == project_id,
                        SampleQualityRow.root_alias == root_alias,
                    )
                ).all()
            }

            pmap: dict[str, SamplePredictionRow] = {}
            if run_id:
                for pr in session.scalars(
                    select(SamplePredictionRow).where(
                        SamplePredictionRow.project_id == project_id,
                        SamplePredictionRow.run_id == run_id,
                    )
                ).all():
                    pmap[pr.relative_path] = pr

        rows: list[dict[str, Any]] = []
        for a in assets:
            q = qmap.get(a.relative_path)
            p = pmap.get(a.relative_path)
            w = (q.width if q and q.width else None) or a.width or 0
            h = (q.height if q and q.height else None) or a.height or 0
            max_dim = max(w, h)
            res_bucket = (
                "unknown"
                if max_dim <= 0
                else ("small" if max_dim < 512 else ("hd" if max_dim < 1280 else ("fhd" if max_dim < 2560 else "4k+")))
            )
            blur = q.blur_score if q and q.blur_score is not None else None
            blur_bucket = (
                "unscored"
                if blur is None
                else ("blurry" if blur < 20.0 else ("soft" if blur < 80.0 else "sharp"))
            )
            bright = q.brightness if q and q.brightness is not None else None
            bright_bucket = (
                "unscored"
                if bright is None
                else ("dark" if bright < 65.0 else ("dim" if bright < 115.0 else ("balanced" if bright < 185.0 else "bright")))
            )
            boxes = q.box_count if q else 0
            box_bucket = "0" if boxes == 0 else ("1-3" if boxes <= 3 else ("4-10" if boxes <= 10 else "10+"))
            classes_list = json.loads(q.classes_json or "[]") if q else []
            err_list = json.loads(p.error_types_json or "[]") if p else []

            rows.append(
                {
                    "id": int(a.id),
                    "project_id": a.project_id,
                    "root_alias": a.root_alias,
                    "media_type": a.media_type,
                    "relative_path": a.relative_path,
                    "parent_dir": a.parent_dir,
                    "name": a.filename,
                    "extension": a.extension,
                    "size_bytes": int(a.size_bytes),
                    "mtime_ns": int(a.mtime_ns),
                    "width": int(w),
                    "height": int(h),
                    "aspect_ratio": float(q.aspect_ratio) if q and q.aspect_ratio is not None else 0.0,
                    "blur_score": float(blur) if blur is not None else -1.0,
                    "brightness": float(bright) if bright is not None else -1.0,
                    "uniqueness": float(q.uniqueness) if q and q.uniqueness is not None else 0.0,
                    "representativeness": float(q.representativeness) if q and q.representativeness is not None else 0.0,
                    "hardness": float(q.hardness) if q and q.hardness is not None else 0.0,
                    "mistakenness": float(q.mistakenness) if q and q.mistakenness is not None else 0.0,
                    "box_count": int(boxes),
                    "label_state": q.label_state if q else "unlabeled",
                    "split": q.split if q else "unassigned",
                    "classes_str": ",".join(classes_list),
                    "duplicate_cluster_id": q.duplicate_cluster_id if q else None,
                    "resolution_bucket": res_bucket,
                    "blur_bucket": blur_bucket,
                    "brightness_bucket": bright_bucket,
                    "box_bucket": box_bucket,
                    "tp_count": int(p.tp_count) if p else 0,
                    "fp_count": int(p.fp_count) if p else 0,
                    "fn_count": int(p.fn_count) if p else 0,
                    "avg_confidence": float(p.avg_confidence) if p else 0.0,
                    "error_types_str": ",".join(err_list),
                }
            )
        return rows

    def _open_readonly_duckdb(self, rows: list[dict[str, Any]]):
        import duckdb  # type: ignore[import-not-found]
        import pyarrow as pa  # type: ignore[import-not-found]

        con = duckdb.connect(":memory:")
        # Critical security boundary: lock down DuckDB so no query can touch local disk or remote HTTP
        con.execute("SET enable_external_access = false;")
        if rows:
            cols = {k: [r[k] for r in rows] for k in rows[0].keys()}
            tbl = pa.Table.from_pydict(cols)
        else:
            tbl = pa.table(
                {
                    "id": pa.array([], type=pa.int64()),
                    "project_id": pa.array([], type=pa.string()),
                    "root_alias": pa.array([], type=pa.string()),
                    "media_type": pa.array([], type=pa.string()),
                    "relative_path": pa.array([], type=pa.string()),
                    "parent_dir": pa.array([], type=pa.string()),
                    "name": pa.array([], type=pa.string()),
                    "extension": pa.array([], type=pa.string()),
                    "size_bytes": pa.array([], type=pa.int64()),
                    "mtime_ns": pa.array([], type=pa.int64()),
                    "width": pa.array([], type=pa.int64()),
                    "height": pa.array([], type=pa.int64()),
                    "aspect_ratio": pa.array([], type=pa.float64()),
                    "blur_score": pa.array([], type=pa.float64()),
                    "brightness": pa.array([], type=pa.float64()),
                    "uniqueness": pa.array([], type=pa.float64()),
                    "representativeness": pa.array([], type=pa.float64()),
                    "hardness": pa.array([], type=pa.float64()),
                    "mistakenness": pa.array([], type=pa.float64()),
                    "box_count": pa.array([], type=pa.int64()),
                    "label_state": pa.array([], type=pa.string()),
                    "split": pa.array([], type=pa.string()),
                    "classes_str": pa.array([], type=pa.string()),
                    "duplicate_cluster_id": pa.array([], type=pa.string()),
                    "resolution_bucket": pa.array([], type=pa.string()),
                    "blur_bucket": pa.array([], type=pa.string()),
                    "brightness_bucket": pa.array([], type=pa.string()),
                    "box_bucket": pa.array([], type=pa.string()),
                    "tp_count": pa.array([], type=pa.int64()),
                    "fp_count": pa.array([], type=pa.int64()),
                    "fn_count": pa.array([], type=pa.int64()),
                    "avg_confidence": pa.array([], type=pa.float64()),
                    "error_types_str": pa.array([], type=pa.string()),
                }
            )
        con.register("samples", tbl)
        return con

    # ------------------------------------------------------------------
    # Live Cross-Filtering Facets & NL-to-SQL Queries (<10ms DuckDB)
    # ------------------------------------------------------------------
    def query_facets_and_slice(
        self,
        *,
        project_id: str = DEFAULT_PROJECT_ID,
        root_alias: str = "output",
        media_type: str = "image",
        parent_dir: str = "",
        q: str = "",
        nl_or_sql: str = "",
        split: str = "",
        label_state: str = "",
        class_name: str = "",
        blur_bucket: str = "",
        brightness_bucket: str = "",
        resolution_bucket: str = "",
        box_bucket: str = "",
        run_id: str | None = None,
        error_type: str = "",
        relative_paths: list[str] | None = None,
        sort_by: str = "mtime_desc",
        limit: int = 120,
        offset: int = 0,
    ) -> dict[str, Any]:
        """Run zero-copy Arrow + DuckDB cross-filtered histograms & matching slice query."""
        t0 = time.perf_counter()
        rows = self._build_project_rows(
            project_id=project_id,
            root_alias=root_alias,
            media_type=media_type,
            run_id=run_id,
        )

        where_parts: list[str] = ["1 = 1"]
        params: list[Any] = []
        input_mode: str | None = None
        compiled_sql: str | None = None

        if parent_dir:
            where_parts.append("(parent_dir = ? OR parent_dir LIKE ?)")
            params.extend([parent_dir, f"{parent_dir}/%"])
        if q.strip():
            like_q = f"%{q.strip().lower()}%"
            where_parts.append("(LOWER(name) LIKE ? OR LOWER(relative_path) LIKE ? OR LOWER(classes_str) LIKE ?)")
            params.extend([like_q, like_q, like_q])
        if split:
            where_parts.append("split = ?")
            params.append(split)
        if label_state:
            where_parts.append("label_state = ?")
            params.append(label_state)
        if class_name:
            where_parts.append("LOWER(classes_str) LIKE ?")
            params.append(f"%{class_name.strip().lower()}%")
        if blur_bucket:
            where_parts.append("blur_bucket = ?")
            params.append(blur_bucket)
        if brightness_bucket:
            where_parts.append("brightness_bucket = ?")
            params.append(brightness_bucket)
        if resolution_bucket:
            where_parts.append("resolution_bucket = ?")
            params.append(resolution_bucket)
        if box_bucket:
            where_parts.append("box_bucket = ?")
            params.append(box_bucket)
        if error_type:
            et = error_type.strip().lower()
            if et == "fp":
                where_parts.append("fp_count > 0")
            elif et == "fn":
                where_parts.append("fn_count > 0")
            elif et == "tp":
                where_parts.append("tp_count > 0")
            else:
                where_parts.append("LOWER(error_types_str) LIKE ?")
                params.append(f"%{et}%")
        if relative_paths is not None:
            if len(relative_paths) == 0:
                where_parts.append("1 = 0")
            else:
                placeholders = ", ".join(["?"] * len(relative_paths))
                where_parts.append(f"relative_path IN ({placeholders})")
                params.extend(relative_paths)

        if nl_or_sql.strip():
            input_mode, compiled_sql = compile_nl_to_sql_where(nl_or_sql)
            where_parts.append(f"({compiled_sql})")

        where_sql = " AND ".join(where_parts)

        order_map = {
            "mtime_desc": "mtime_ns DESC, id DESC",
            "id_asc": "id ASC",
            "size_desc": "size_bytes DESC, id DESC",
            "name_asc": "LOWER(name) ASC, id ASC",
            "uniqueness_desc": "uniqueness DESC, id DESC",
            "representativeness_desc": "representativeness DESC, id DESC",
            "hardness_desc": "hardness DESC, id DESC",
            "mistakenness_desc": "mistakenness DESC, id DESC",
            "blur_asc": "CASE WHEN blur_score < 0 THEN 1 ELSE 0 END ASC, blur_score ASC, id ASC",
            "blur_desc": "blur_score DESC, id DESC",
            "brightness_asc": "CASE WHEN brightness < 0 THEN 1 ELSE 0 END ASC, brightness ASC, id ASC",
            "brightness_desc": "brightness DESC, id DESC",
            "fp_desc": "fp_count DESC, id DESC",
            "fn_desc": "fn_count DESC, id DESC",
            "box_count_desc": "box_count DESC, id DESC",
        }
        order_sql = order_map.get(sort_by, "mtime_ns DESC, id DESC")

        if not (HAS_DUCKDB and HAS_PYARROW):
            raise RuntimeError("DuckDB and PyArrow are required for live OLAP facet queries")

        con = self._open_readonly_duckdb(rows)
        try:
            # Parameterized SELECT -> zero-copy Arrow Table registered once for all 8 facet histograms!
            if hasattr(con, "sql"):
                try:
                    filtered_arrow = con.sql(f"SELECT * FROM samples WHERE {where_sql}", params=params).to_arrow_table()
                except TypeError:
                    cur = con.execute(f"SELECT * FROM samples WHERE {where_sql}", params)
                    filtered_arrow = cur.to_arrow_table() if hasattr(cur, "to_arrow_table") else cur.fetch_arrow_table()
            else:
                cur = con.execute(f"SELECT * FROM samples WHERE {where_sql}", params)
                filtered_arrow = cur.to_arrow_table() if hasattr(cur, "to_arrow_table") else cur.fetch_arrow_table()
            con.register("filtered", filtered_arrow)

            matched_count = int(filtered_arrow.num_rows)

            def _hist(col: str) -> list[dict[str, Any]]:
                res = con.execute(
                    f"SELECT {col} AS k, COUNT(*) AS c FROM filtered GROUP BY {col} ORDER BY c DESC, k ASC"
                ).fetchall()
                return [{"label": str(k), "count": int(c)} for k, c in res if k is not None and str(k) != ""]

            # Class & error histograms (split comma lists inside DuckDB)
            class_counts: Counter[str] = Counter()
            for (cstr,) in con.execute("SELECT classes_str FROM filtered WHERE classes_str != ''").fetchall():
                for tok in str(cstr).split(","):
                    t = tok.strip()
                    if t:
                        class_counts[t] += 1

            error_counts: Counter[str] = Counter()
            if run_id:
                for (estr, tp_c, fp_c, fn_c) in con.execute(
                    "SELECT error_types_str, tp_count, fp_count, fn_count FROM filtered"
                ).fetchall():
                    if tp_c > 0:
                        error_counts["tp"] += 1
                    if fp_c > 0:
                        error_counts["fp"] += 1
                    if fn_c > 0:
                        error_counts["fn"] += 1
                    for tok in str(estr or "").split(","):
                        t = tok.strip()
                        if t:
                            error_counts[t] += 1

            col_names = [
                "id", "project_id", "root_alias", "media_type", "relative_path", "parent_dir", "name",
                "extension", "size_bytes", "mtime_ns", "width", "height", "blur_score", "brightness",
                "uniqueness", "representativeness", "hardness", "mistakenness", "box_count",
                "label_state", "split", "classes_str", "duplicate_cluster_id", "tp_count", "fp_count", "fn_count",
                "avg_confidence", "error_types_str",
            ]
            page_rows = con.execute(
                f"SELECT {', '.join(col_names)} FROM filtered ORDER BY {order_sql} LIMIT ? OFFSET ?",
                [int(limit), int(offset)],
            ).fetchall()

            items: list[dict[str, Any]] = []
            for tup in page_rows:
                rec = dict(zip(col_names, tup))
                rec["mtime"] = rec["mtime_ns"] / 1e9
                rec["metadata_cached"] = bool(rec["width"] > 0)
                rec["classes"] = [t for t in str(rec.pop("classes_str") or "").split(",") if t]
                rec["error_types"] = [t for t in str(rec.pop("error_types_str") or "").split(",") if t]
                if rec["blur_score"] < 0:
                    rec["blur_score"] = None
                if rec["brightness"] < 0:
                    rec["brightness"] = None
                items.append(rec)

            facets = {
                "splits": _hist("split"),
                "label_states": _hist("label_state"),
                "blur_buckets": _hist("blur_bucket"),
                "brightness_buckets": _hist("brightness_bucket"),
                "resolution_buckets": _hist("resolution_bucket"),
                "box_buckets": _hist("box_bucket"),
                "classes": [{"label": k, "count": int(v)} for k, v in class_counts.most_common(30)],
                "error_types": [{"label": k, "count": int(v)} for k, v in error_counts.most_common(12)],
            }
        finally:
            con.close()

        return {
            "engine": "duckdb",
            "readonly_sandbox": True,
            "query_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            "input_mode": input_mode,
            "compiled_sql": compiled_sql,
            "total_samples": len(rows),
            "total_matching": matched_count,
            "count": len(items),
            "has_more": (offset + len(items)) < matched_count,
            "items": items,
            "facets": facets,
        }

    # ------------------------------------------------------------------
    # Quick Demo Run Seeder (1-click Model A vs B on active project's real images)
    # ------------------------------------------------------------------
    def seed_demo_runs_on_project(
        self,
        *,
        project_id: str = DEFAULT_PROJECT_ID,
        root_alias: str = "output",
        max_images: int = 24,
    ) -> dict[str, Any]:
        """Generate deterministic Model A (baseline) & Model B (improved) runs over real project images for instant overlay & drill-down testing."""
        with Session(self.engine) as session:
            assets = session.scalars(
                select(MediaAssetRow)
                .where(
                    MediaAssetRow.project_id == project_id,
                    MediaAssetRow.root_alias == root_alias,
                    MediaAssetRow.media_type == "image",
                )
                .order_by(MediaAssetRow.id.asc())
                .limit(max_images)
            ).all()

        if not assets:
            raise ValueError("No indexed images in this project yet. Run a Catalog scan first.")

        rm = self.catalog.get_root_manager(project_id)
        gt_map: dict[str, list[dict[str, Any]]] = {}
        preds_a: dict[str, list[dict[str, Any]]] = {}
        preds_b: dict[str, list[dict[str, Any]]] = {}
        slices_map: dict[str, list[str]] = {}
        dims_map: dict[str, tuple[int, int]] = {}

        classes = ["vehicle", "pedestrian", "cyclist", "traffic_sign"]
        for idx, asset in enumerate(assets):
            rel = asset.relative_path
            w, h = asset.width or 640, asset.height or 480
            if not asset.width or not asset.height:
                try:
                    with Image.open(rm.resolve(root_alias, rel, require_writable=False)) as im:
                        w, h = im.size
                except Exception:
                    pass
            dims_map[rel] = (int(w), int(h))

            c1 = classes[idx % len(classes)]
            c2 = classes[(idx + 1) % len(classes)]
            b1 = [round(w * 0.12, 1), round(h * 0.25, 1), round(w * 0.46, 1), round(h * 0.78, 1)]
            b2 = [round(w * 0.56, 1), round(h * 0.20, 1), round(w * 0.86, 1), round(h * 0.74, 1)]
            gt_map[rel] = [
                {"label": c1, "box_xyxy": b1},
                {"label": c2, "box_xyxy": b2},
            ]
            slices_map[rel] = ["night_hard" if idx % 3 == 0 else "day_clear", f"class:{c1}"]

            # Model A: hits b1 on most, misses b2 every 2nd image (FN), adds occasional FP or class swap
            pa_list: list[dict[str, Any]] = [
                {"label": c1 if idx % 5 != 0 else c2, "box_xyxy": [b1[0] + 4, b1[1] + 3, b1[2] - 4, b1[3] - 3], "score": 0.86}
            ]
            if idx % 2 == 1:
                pa_list.append({"label": c2, "box_xyxy": [b2[0] + 6, b2[1] + 4, b2[2] - 6, b2[3] - 4], "score": 0.78})
            if idx % 3 == 0:
                pa_list.append({"label": "cone", "box_xyxy": [round(w * 0.02, 1), round(h * 0.04, 1), round(w * 0.14, 1), round(h * 0.20, 1)], "score": 0.74})
            preds_a[rel] = pa_list

            # Model B: fixes most of Model A's missed b2 objects & removes FPs, with 1 deliberate regression on idx % 7 == 0
            pb_list: list[dict[str, Any]] = [
                {"label": c1, "box_xyxy": [b1[0] + 2, b1[1] + 2, b1[2] - 2, b1[3] - 2], "score": 0.94}
            ]
            if idx % 7 != 0:
                pb_list.append({"label": c2, "box_xyxy": [b2[0] + 2, b2[1] + 2, b2[2] - 2, b2[3] - 2], "score": 0.91})
            preds_b[rel] = pb_list

        run_a = self.register_eval_run(
            project_id=project_id,
            run_name="Model A (Baseline v1)",
            model_name="rtdetr-r50vd-v1",
            root_alias=root_alias,
            gt_by_sample=gt_map,
            preds_by_sample=preds_a,
            slices_by_sample=slices_map,
            dimensions_by_sample=dims_map,
        )
        run_b = self.register_eval_run(
            project_id=project_id,
            run_name="Model B (Candidate v2)",
            model_name="rtdetr-r50vd-v2",
            root_alias=root_alias,
            gt_by_sample=gt_map,
            preds_by_sample=preds_b,
            slices_by_sample=slices_map,
            dimensions_by_sample=dims_map,
        )
        diff = self.diff_eval_runs(project_id=project_id, run_a_id=run_a["id"], run_b_id=run_b["id"])
        return {"run_a": run_a, "run_b": run_b, "diff": diff}
