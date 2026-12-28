"""PII, Safety & Compliance Pre-Filter: Deterministic Face/Plate Redaction & Audit Receipts (F116)."""

from __future__ import annotations

import hashlib
import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal

import cv2
import numpy as np


def _file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _find_cascade(filename: str, models_dir: Path | None = None) -> cv2.CascadeClassifier | None:
    candidates: list[Path] = []
    if models_dir is not None:
        candidates.append(models_dir / filename)
        candidates.append(models_dir / "haarcascades" / filename)
    hc_dir = getattr(getattr(cv2, "data", None), "haarcascades", None)
    if hc_dir:
        candidates.append(Path(hc_dir) / filename)
    for p in candidates:
        if p.exists() and p.is_file():
            clf = cv2.CascadeClassifier(str(p))
            if not clf.empty():
                return clf
    return None


def _detect_faces_fallback_ycrcb(img_bgr: np.ndarray) -> list[list[int]]:
    """Deterministic offline skin-oval face candidate detector when Haar XML weights are absent."""
    h, w = img_bgr.shape[:2]
    min_dim = max(24, int(min(h, w) * 0.06))
    ycrcb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2YCrCb)
    mask_ycrcb = cv2.inRange(ycrcb, np.array([65, 133, 77], dtype=np.uint8), np.array([245, 173, 127], dtype=np.uint8))
    # Classic Peer et al. RGB chroma guard to avoid merging dark/neutral gray-brown backgrounds
    b_ch = img_bgr[:, :, 0].astype(np.int16)
    g_ch = img_bgr[:, :, 1].astype(np.int16)
    r_ch = img_bgr[:, :, 2].astype(np.int16)
    rgb_skin = ((r_ch > 95) & (g_ch > 40) & (b_ch > 20) & (r_ch > g_ch) & (r_ch > b_ch) & ((r_ch - g_ch) > 15)).astype(np.uint8) * 255
    mask = cv2.bitwise_and(mask_ycrcb, rgb_skin)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    boxes: list[list[int]] = []
    for cnt in contours:
        x, y, bw, bh = cv2.boundingRect(cnt)
        if bw < min_dim or bh < min_dim:
            continue
        if bw > w * 0.85 and bh > h * 0.85:
            continue
        aspect = bw / max(float(bh), 1.0)
        area = cv2.contourArea(cnt)
        fill_ratio = area / max(float(bw * bh), 1.0)
        if 0.60 <= aspect <= 1.35 and fill_ratio >= 0.45:
            boxes.append([int(x), int(y), int(x + bw), int(y + bh)])
    return boxes


def _detect_plates_heuristic(img_bgr: np.ndarray) -> list[list[int]]:
    """Deterministic morphological high-contrast rectangular strip detector for license plates."""
    h, w = img_bgr.shape[:2]
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    grad_x = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    grad_x = cv2.convertScaleAbs(grad_x)
    blur = cv2.GaussianBlur(grad_x, (5, 5), 0)
    _, thresh = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    rect_k = cv2.getStructuringElement(cv2.MORPH_RECT, (17, 5))
    closed = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, rect_k)
    closed = cv2.erode(closed, None, iterations=1)
    closed = cv2.dilate(closed, None, iterations=1)

    contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    boxes: list[list[int]] = []
    min_w = max(40, int(w * 0.08))
    min_h = max(14, int(h * 0.03))
    for cnt in contours:
        x, y, bw, bh = cv2.boundingRect(cnt)
        if bw < min_w or bh < min_h or bw > w * 0.65 or bh > h * 0.35:
            continue
        aspect = bw / max(float(bh), 1.0)
        if not (2.0 <= aspect <= 6.5):
            continue
        roi_edges = thresh[y : y + bh, x : x + bw]
        edge_density = float(np.mean(roi_edges > 0))
        if edge_density >= 0.28:
            boxes.append([int(x), int(y), int(x + bw), int(y + bh)])
    return boxes


def _detect_corner_watermark(img_bgr: np.ndarray) -> bool:
    """Lightweight heuristic checking if any corner 12% band has unusually sharp text-like edges vs interior."""
    h, w = img_bgr.shape[:2]
    if h < 120 or w < 120:
        return False
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(gray, 100, 220)
    ch, cw = max(16, int(h * 0.12)), max(32, int(w * 0.22))
    corners = [
        edges[:ch, :cw],
        edges[:ch, w - cw :],
        edges[h - ch :, :cw],
        edges[h - ch :, w - cw :],
    ]
    center = edges[h // 4 : (3 * h) // 4, w // 4 : (3 * w) // 4]
    center_density = float(np.mean(center > 0))
    max_corner = max(float(np.mean(c > 0)) for c in corners)
    return max_corner > 0.18 and max_corner > (center_density * 2.5 + 0.06)


def _apply_redaction_region(
    img: np.ndarray,
    box_xyxy: list[int],
    *,
    style: Literal["gaussian_blur", "pixelate", "solid_black"] = "gaussian_blur",
    padding_ratio: float = 0.08,
) -> list[int]:
    h, w = img.shape[:2]
    x1, y1, x2, y2 = box_xyxy
    pad_x = int((x2 - x1) * padding_ratio)
    pad_y = int((y2 - y1) * padding_ratio)
    rx1 = max(0, x1 - pad_x)
    ry1 = max(0, y1 - pad_y)
    rx2 = min(w, x2 + pad_x)
    ry2 = min(h, y2 + pad_y)
    if rx2 <= rx1 or ry2 <= ry1:
        return [rx1, ry1, rx2, ry2]

    roi = img[ry1:ry2, rx1:rx2]
    if style == "solid_black":
        img[ry1:ry2, rx1:rx2] = 0
    elif style == "pixelate":
        rh, rw = roi.shape[:2]
        small_w = max(2, min(12, rw // 8))
        small_h = max(2, min(12, rh // 8))
        small = cv2.resize(roi, (small_w, small_h), interpolation=cv2.INTER_LINEAR)
        img[ry1:ry2, rx1:rx2] = cv2.resize(small, (rw, rh), interpolation=cv2.INTER_NEAREST)
    else:
        k = max(15, ((min(rx2 - rx1, ry2 - ry1) // 3) | 1))
        k = min(k, 99)
        img[ry1:ry2, rx1:rx2] = cv2.GaussianBlur(roi, (k, k), 0)
    return [rx1, ry1, rx2, ry2]


def run_pii_redaction_batch(
    *,
    sources: list[tuple[Path, str]],
    output_dir: Path,
    models_dir: Path | None = None,
    redact_faces: bool = True,
    redact_plates: bool = True,
    style: Literal["gaussian_blur", "pixelate", "solid_black"] = "gaussian_blur",
    padding_ratio: float = 0.08,
    min_resolution: int = 128,
    max_aspect_ratio: float = 4.0,
    explicit_regions_by_path: dict[str, list[dict[str, Any]]] | None = None,
) -> dict[str, Any]:
    """Deterministically redact faces, license plates, and explicit PII regions with immutable audit receipts."""
    t0 = time.perf_counter()
    output_dir.mkdir(parents=True, exist_ok=True)

    face_clf = _find_cascade("haarcascade_frontalface_default.xml", models_dir) if redact_faces else None
    plate_clf = _find_cascade("haarcascade_russian_plate_number.xml", models_dir) if redact_plates else None
    detector_backend = {
        "faces": "opencv_haar_cascade" if face_clf is not None else ("opencv_ycrcb_oval_fallback" if redact_faces else "disabled"),
        "plates": "opencv_haar_plate_cascade" if plate_clf is not None else ("opencv_sobel_rect_heuristic" if redact_plates else "disabled"),
    }

    total_faces = 0
    total_plates = 0
    total_manual = 0
    flagged_compliance_images = 0
    items: list[dict[str, Any]] = []

    for src_path, rel_path in sources:
        if not src_path.exists() or not src_path.is_file():
            continue
        img = cv2.imread(str(src_path))
        if img is None:
            continue
        h, w = img.shape[:2]
        src_sha = _file_sha256(src_path)
        redacted_boxes: list[dict[str, Any]] = []
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

        # 1. Faces
        f_count = 0
        if redact_faces:
            if face_clf is not None:
                dets = face_clf.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(24, 24))
                f_boxes = [[int(x), int(y), int(x + bw), int(y + bh)] for (x, y, bw, bh) in dets]
            else:
                f_boxes = _detect_faces_fallback_ycrcb(img)
            for bx in f_boxes:
                applied = _apply_redaction_region(img, bx, style=style, padding_ratio=padding_ratio)
                redacted_boxes.append({"type": "face", "box_xyxy": applied})
                f_count += 1

        # 2. License plates
        p_count = 0
        if redact_plates:
            if plate_clf is not None:
                dets = plate_clf.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=4, minSize=(40, 14))
                p_boxes = [[int(x), int(y), int(x + bw), int(y + bh)] for (x, y, bw, bh) in dets]
            else:
                p_boxes = _detect_plates_heuristic(img)
            for bx in p_boxes:
                applied = _apply_redaction_region(img, bx, style=style, padding_ratio=padding_ratio)
                redacted_boxes.append({"type": "license_plate", "box_xyxy": applied})
                p_count += 1

        # 3. Explicit manual or custom-detector PII boxes
        m_count = 0
        explicit = (explicit_regions_by_path or {}).get(rel_path) or []
        for reg in explicit:
            raw_b = reg.get("box_xyxy")
            if isinstance(raw_b, list) and len(raw_b) == 4:
                bx = [int(round(float(v))) for v in raw_b]
                applied = _apply_redaction_region(img, bx, style=style, padding_ratio=padding_ratio)
                redacted_boxes.append({"type": str(reg.get("type") or "manual_pii"), "box_xyxy": applied})
                m_count += 1

        # 4. Compliance checks (aspect ratio, low-res, corner watermark)
        aspect = round(max(w / max(float(h), 1.0), h / max(float(w), 1.0)), 3)
        compliance_flags: list[str] = []
        if min(w, h) < min_resolution:
            compliance_flags.append("low_resolution")
        if aspect > max_aspect_ratio:
            compliance_flags.append("extreme_aspect_ratio")
        if _detect_corner_watermark(img):
            compliance_flags.append("possible_corner_watermark")
        if compliance_flags:
            flagged_compliance_images += 1

        out_name = f"redacted_{src_path.stem}.jpg"
        out_path = output_dir / out_name
        cv2.imwrite(str(out_path), img, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
        out_sha = _file_sha256(out_path)

        total_faces += f_count
        total_plates += p_count
        total_manual += m_count
        items.append(
            {
                "source_relative_path": rel_path,
                "output_filename": out_name,
                "width": w,
                "height": h,
                "aspect_ratio": aspect,
                "source_sha256": src_sha,
                "redacted_sha256": out_sha,
                "faces_redacted": f_count,
                "plates_redacted": p_count,
                "manual_regions_redacted": m_count,
                "total_regions_redacted": f_count + p_count + m_count,
                "redacted_boxes": redacted_boxes,
                "compliance_flags": compliance_flags,
            }
        )

    elapsed = round(time.perf_counter() - t0, 4)
    receipt_core = {
        "schema": "visionops.pii_redaction_receipt.v1",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "style": style,
        "detector_backend": detector_backend,
        "images_processed": len(items),
        "total_faces_redacted": total_faces,
        "total_plates_redacted": total_plates,
        "total_manual_regions_redacted": total_manual,
        "total_regions_redacted": total_faces + total_plates + total_manual,
        "compliance_flagged_images": flagged_compliance_images,
        "elapsed_seconds": elapsed,
        "items": items,
    }
    receipt_sha256 = hashlib.sha256(json.dumps(receipt_core, sort_keys=True).encode("utf-8")).hexdigest()
    receipt_core["receipt_sha256"] = receipt_sha256

    manifest_path = output_dir / "redaction_audit_manifest.json"
    manifest_path.write_text(json.dumps(receipt_core, indent=2), encoding="utf-8")
    receipt_core["manifest_file"] = str(manifest_path)
    receipt_core["output_dir"] = str(output_dir)
    receipt_core["total_manual_redacted"] = total_manual
    return receipt_core


def redact_images_pii_batch(
    *,
    items: list[tuple[Path, str]],
    output_dir: Path,
    detect_faces: bool = True,
    detect_plates: bool = True,
    style: Literal["gaussian_blur", "pixelate", "solid_black"] = "gaussian_blur",
    padding_ratio: float = 0.08,
    min_res_compliance: int = 128,
    manual_boxes_by_path: dict[str, list[list[int]]] | None = None,
    models_dir: Path | None = None,
) -> dict[str, Any]:
    explicit_regions: dict[str, list[dict[str, Any]]] | None = None
    if manual_boxes_by_path:
        explicit_regions = {
            rel: [{"type": "manual_pii", "box_xyxy": [int(v) for v in b]} for b in boxes]
            for rel, boxes in manual_boxes_by_path.items()
        }
    return run_pii_redaction_batch(
        sources=items,
        output_dir=output_dir,
        models_dir=models_dir,
        redact_faces=detect_faces,
        redact_plates=detect_plates,
        style=style,
        padding_ratio=padding_ratio,
        min_resolution=min_res_compliance,
        explicit_regions_by_path=explicit_regions,
    )
