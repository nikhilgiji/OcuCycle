"""Production OCR Detect-Then-Read Engine: Crop & Perspective Deskew, Deterministic
Validation (VIN ISO 3779, IBAN ISO 7064, Luhn, Regex, Lexicon), CER/WER Evaluation &
Synthetic OCR Crop Bootstrapping.

Pure Apache-2.0 / MIT / BSD using OpenCV, Pillow, and NumPy — zero external API lock-in.
"""

from __future__ import annotations

import json
import math
import random
import re
import time
from collections import Counter
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont, ImageOps

# ISO 3779 VIN transliteration & weights
_VIN_TRANS: dict[str, int] = {
    **{str(i): i for i in range(10)},
    "A": 1, "B": 2, "C": 3, "D": 4, "E": 5, "F": 6, "G": 7, "H": 8,
    "J": 1, "K": 2, "L": 3, "M": 4, "N": 5, "P": 7, "R": 9,
    "S": 2, "T": 3, "U": 4, "V": 5, "W": 6, "X": 7, "Y": 8, "Z": 9,
}
_VIN_WEIGHTS = (8, 7, 6, 5, 4, 3, 2, 10, 0, 9, 8, 7, 6, 5, 4, 3, 2)

# Common OCR visually confusable characters (digit-expected contexts)
_DIGIT_CONFUSABLES = str.maketrans({"O": "0", "o": "0", "Q": "0", "I": "1", "l": "1", "|": "1", "S": "5", "s": "5", "B": "8", "Z": "2", "z": "2"})
_VIN_CONFUSABLES = str.maketrans({"O": "0", "Q": "0", "I": "1"})


def _order_quad_points(pts: np.ndarray) -> np.ndarray:
    """Order 4 corner points consistently as [top-left, top-right, bottom-right, bottom-left]."""
    rect = np.zeros((4, 2), dtype=np.float32)
    s = pts.sum(axis=1)
    diff = np.diff(pts, axis=1).reshape(-1)
    rect[0] = pts[np.argmin(s)]
    rect[2] = pts[np.argmax(s)]
    rect[1] = pts[np.argmin(diff)]
    rect[3] = pts[np.argmax(diff)]
    return rect


def _estimate_skew_angle_deg(gray: np.ndarray) -> float:
    """Estimate dominant text-line skew angle strictly within [-45, +45] degrees via Otsu minAreaRect."""
    inv = cv2.bitwise_not(gray)
    _, thresh = cv2.threshold(inv, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
    coords = np.column_stack(np.where(thresh > 0))
    if len(coords) < 20:
        return 0.0
    xy = coords[:, ::-1].astype(np.float32)
    rect = cv2.minAreaRect(xy)
    (rw, rh) = rect[1]
    angle = float(rect[2])
    if rw < rh:
        angle += 90.0
    # Normalize cleanly into [-45, +45] so horizontal text lines never flip sideways
    while angle > 45.0:
        angle -= 90.0
    while angle < -45.0:
        angle += 90.0
    return angle


def crop_and_deskew_roi(
    image_path: Path,
    *,
    bbox: list[float] | None = None,
    quad: list[list[float]] | None = None,
    output_path: Path | None = None,
    auto_deskew: bool = True,
    clahe: bool = True,
    pad_px: int = 4,
) -> dict[str, Any]:
    """Crop an OCR Region of Interest (bbox or 4-point quad), rectify perspective/skew,
    and normalize contrast via CLAHE so small OCR/VLM readers receive crisp activations.
    """
    t0 = time.perf_counter()
    with Image.open(image_path) as raw_im:
        rgb = np.asarray(ImageOps.exif_transpose(raw_im).convert("RGB"))
    h, w = rgb.shape[:2]
    rectification_mode = "full_frame"
    estimated_skew_deg = 0.0

    if quad is not None and len(quad) == 4:
        pts = _order_quad_points(np.asarray(quad, dtype=np.float32))
        w_top = float(np.linalg.norm(pts[1] - pts[0]))
        w_bot = float(np.linalg.norm(pts[2] - pts[3]))
        h_right = float(np.linalg.norm(pts[2] - pts[1]))
        h_left = float(np.linalg.norm(pts[3] - pts[0]))
        dst_w = max(8, int(round(max(w_top, w_bot))))
        dst_h = max(8, int(round(max(h_left, h_right))))
        dst = np.array([[0, 0], [dst_w - 1, 0], [dst_w - 1, dst_h - 1], [0, dst_h - 1]], dtype=np.float32)
        H_mat = cv2.getPerspectiveTransform(pts, dst)
        crop = cv2.warpPerspective(rgb, H_mat, (dst_w, dst_h), flags=cv2.INTER_CUBIC, borderValue=(255, 255, 255))
        rectification_mode = "perspective_4pt"
    else:
        if bbox is not None and len(bbox) == 4:
            x1 = max(0, int(math.floor(float(bbox[0]))) - int(pad_px))
            y1 = max(0, int(math.floor(float(bbox[1]))) - int(pad_px))
            x2 = min(w, int(math.ceil(float(bbox[2]))) + int(pad_px))
            y2 = min(h, int(math.ceil(float(bbox[3]))) + int(pad_px))
            crop = rgb[y1:max(y1 + 2, y2), x1:max(x1 + 2, x2)].copy()
            rectification_mode = "bbox_crop"
        else:
            crop = rgb.copy()

        if auto_deskew and crop.shape[0] >= 12 and crop.shape[1] >= 12:
            gray = cv2.cvtColor(crop, cv2.COLOR_RGB2GRAY)
            estimated_skew_deg = _estimate_skew_angle_deg(gray)
            if abs(estimated_skew_deg) >= 0.75:
                ch, cw = crop.shape[:2]
                M = cv2.getRotationMatrix2D((cw / 2.0, ch / 2.0), estimated_skew_deg, 1.0)
                cos_a, sin_a = abs(float(M[0, 0])), abs(float(M[0, 1]))
                nw = int(math.ceil(ch * sin_a + cw * cos_a))
                nh = int(math.ceil(ch * cos_a + cw * sin_a))
                M[0, 2] += (nw / 2.0) - (cw / 2.0)
                M[1, 2] += (nh / 2.0) - (ch / 2.0)
                crop = cv2.warpAffine(crop, M, (nw, nh), flags=cv2.INTER_CUBIC, borderValue=(255, 255, 255))
                rectification_mode = f"{rectification_mode}+deskew"

    if clahe and crop.shape[0] >= 8 and crop.shape[1] >= 8:
        lab = cv2.cvtColor(crop, cv2.COLOR_RGB2LAB)
        l_ch, a_ch, b_ch = cv2.split(lab)
        clahe_op = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        l_eq = clahe_op.apply(l_ch)
        crop = cv2.cvtColor(cv2.merge((l_eq, a_ch, b_ch)), cv2.COLOR_LAB2RGB)

    out_str: str | None = None
    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(crop, mode="RGB").save(output_path)
        out_str = str(output_path.resolve())

    return {
        "operation": "ocr.crop_and_deskew",
        "rectification_mode": rectification_mode,
        "estimated_skew_deg": round(estimated_skew_deg, 3),
        "crop_width": int(crop.shape[1]),
        "crop_height": int(crop.shape[0]),
        "clahe_applied": clahe,
        "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 3),
        "output_path": out_str,
    }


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
            cost = 0 if ca == cb else 1
            cur.append(min(cur[-1] + 1, prev[j] + 1, prev[j - 1] + cost))
        prev = cur
    return prev[-1]


def _check_vin(raw: str) -> tuple[bool, str]:
    s = re.sub(r"[\s-]+", "", raw.upper())
    if len(s) != 17:
        return False, f"VIN must be 17 characters (got {len(s)})"
    if any(ch in {"I", "O", "Q"} for ch in s):
        return False, "VIN contains forbidden characters (I, O, or Q)"
    total = 0
    for ch, w in zip(s, _VIN_WEIGHTS):
        if ch not in _VIN_TRANS:
            return False, f"Invalid VIN character: {ch!r}"
        total += _VIN_TRANS[ch] * w
    rem = total % 11
    expected = "X" if rem == 10 else str(rem)
    if s[8] != expected:
        return False, f"ISO 3779 check digit mismatch at position 9 (expected {expected!r}, got {s[8]!r})"
    return True, "Valid ISO 3779 VIN checksum"


def _check_iban(raw: str) -> tuple[bool, str]:
    s = re.sub(r"[\s-]+", "", raw.upper())
    if len(s) < 15 or len(s) > 34 or not re.fullmatch(r"[A-Z]{2}[0-9]{2}[A-Z0-9]+", s):
        return False, "Malformed IBAN structure"
    rearranged = s[4:] + s[:4]
    expanded = "".join(str(ord(ch) - 55) if ch.isalpha() else ch for ch in rearranged)
    if int(expanded) % 97 != 1:
        return False, "ISO 7064 Mod-97 IBAN checksum failed"
    return True, "Valid ISO 7064 Mod-97 IBAN"


def _check_luhn(raw: str) -> tuple[bool, str]:
    digits = re.sub(r"[\s-]+", "", raw)
    if not digits.isdigit() or len(digits) < 2:
        return False, "Luhn input must contain at least 2 digits"
    total = 0
    parity = len(digits) % 2
    for idx, ch in enumerate(digits):
        d = int(ch)
        if idx % 2 == parity:
            d *= 2
            if d > 9:
                d -= 9
        total += d
    if total % 10 != 0:
        return False, f"Luhn checksum failed (mod 10 = {total % 10})"
    return True, "Valid Luhn checksum"


def validate_ocr_text(
    text: str,
    *,
    validator: str = "regex",
    pattern: str | None = None,
    lexicon: list[str] | None = None,
    max_edit_distance: int = 2,
    auto_repair_confusables: bool = True,
) -> dict[str, Any]:
    """Deterministically verify and optionally repair OCR reads using checksums, regex, or lexicon decoding."""
    raw = str(text or "").strip()
    v = validator.strip().lower()
    repaired = raw
    repairs_applied: list[str] = []

    if v == "vin":
        ok, reason = _check_vin(raw)
        if not ok and auto_repair_confusables:
            cand = re.sub(r"[\s-]+", "", raw.upper()).translate(_VIN_CONFUSABLES)
            ok2, reason2 = _check_vin(cand)
            if ok2:
                repaired = cand
                ok, reason = True, f"{reason2} (auto-repaired confusable chars)"
                repairs_applied.append("vin_confusable_repair")
    elif v == "iban":
        ok, reason = _check_iban(raw)
        if not ok and auto_repair_confusables and len(raw) >= 4:
            cleaned = re.sub(r"[\s-]+", "", raw.upper())
            cand = cleaned[:2] + cleaned[2:4].translate(_DIGIT_CONFUSABLES) + cleaned[4:]
            ok2, reason2 = _check_iban(cand)
            if ok2:
                repaired = cand
                ok, reason = True, f"{reason2} (auto-repaired check digits)"
                repairs_applied.append("iban_check_digit_repair")
    elif v == "luhn":
        ok, reason = _check_luhn(raw)
        if not ok and auto_repair_confusables:
            cand = re.sub(r"[\s-]+", "", raw).translate(_DIGIT_CONFUSABLES)
            ok2, reason2 = _check_luhn(cand)
            if ok2:
                repaired = cand
                ok, reason = True, f"{reason2} (auto-repaired digit confusables)"
                repairs_applied.append("luhn_digit_confusable_repair")
    elif v == "regex":
        if not pattern:
            raise ValueError("pattern is required when validator='regex'.")
        ok = bool(re.fullmatch(pattern, raw))
        reason = "Matches target regex pattern" if ok else f"Does not match regex {pattern!r}"
        if not ok and auto_repair_confusables:
            # Try gentle O/Q/I/l -> 0/1 repair first (preserves valid letters like B/S/Z in prefixes),
            # then full digit-confusable map as fallback.
            for cand in (raw.translate(_VIN_CONFUSABLES), raw.translate(_DIGIT_CONFUSABLES)):
                if re.fullmatch(pattern, cand):
                    repaired = cand
                    ok = True
                    reason = "Matches target regex after confusable digit repair"
                    repairs_applied.append("regex_digit_confusable_repair")
                    break
    elif v == "lexicon":
        vocab = [str(w).strip() for w in (lexicon or []) if str(w).strip()]
        if not vocab:
            raise ValueError("lexicon must be a non-empty list when validator='lexicon'.")
        if raw in vocab:
            ok, reason = True, "Exact lexicon match"
        else:
            scored = sorted(((w, _levenshtein(raw.lower(), w.lower())) for w in vocab), key=lambda kv: kv[1])
            best_word, best_dist = scored[0]
            if best_dist <= int(max_edit_distance):
                repaired = best_word
                ok = True
                reason = f"Snapped to lexicon entry {best_word!r} (edit distance={best_dist})"
                repairs_applied.append(f"lexicon_snap_d{best_dist}")
            else:
                ok = False
                reason = f"Closest lexicon entry {best_word!r} exceeds max_edit_distance={max_edit_distance} (dist={best_dist})"
    else:
        raise ValueError(f"Unsupported OCR validator: {validator!r}")

    return {
        "validator": v,
        "raw_text": raw,
        "validated_text": repaired,
        "valid": ok,
        "was_repaired": repaired != raw,
        "repairs_applied": repairs_applied,
        "reason": reason,
    }


def _word_levenshtein(ref_words: list[str], hyp_words: list[str]) -> int:
    if ref_words == hyp_words:
        return 0
    if not ref_words:
        return len(hyp_words)
    if not hyp_words:
        return len(ref_words)
    prev = list(range(len(hyp_words) + 1))
    for i, rw in enumerate(ref_words, start=1):
        cur = [i]
        for j, hw in enumerate(hyp_words, start=1):
            cost = 0 if rw == hw else 1
            cur.append(min(cur[-1] + 1, prev[j] + 1, prev[j - 1] + cost))
        prev = cur
    return prev[-1]


def evaluate_ocr(
    samples: list[dict[str, Any]],
    *,
    case_sensitive: bool = True,
    validator: str | None = None,
    pattern: str | None = None,
    lexicon: list[str] | None = None,
) -> dict[str, Any]:
    """Evaluate OCR predictions with exact CER, WER, Normalized Edit Similarity, Exact Field Match & Checksum Pass Rate."""
    t0 = time.perf_counter()
    if not samples:
        raise ValueError("At least one OCR sample ('gt_text', 'pred_text') is required.")

    total_char_edits = 0
    total_ref_chars = 0
    total_word_edits = 0
    total_ref_words = 0
    exact_matches = 0
    checksum_passes = 0
    norm_sims: list[float] = []
    confusions: Counter[str] = Counter()
    per_sample: list[dict[str, Any]] = []

    for idx, s in enumerate(samples):
        gt_raw = str(s.get("gt_text") or "").strip()
        pr_raw = str(s.get("pred_text") or "").strip()
        gt = gt_raw if case_sensitive else gt_raw.lower()
        pr = pr_raw if case_sensitive else pr_raw.lower()

        c_edit = _levenshtein(gt, pr)
        c_len = max(1, len(gt))
        s_cer = c_edit / c_len
        norm_sim = 1.0 - (c_edit / max(1, len(gt), len(pr)))
        norm_sims.append(norm_sim)

        gt_w = gt.split()
        pr_w = pr.split()
        w_edit = _word_levenshtein(gt_w, pr_w)
        w_len = max(1, len(gt_w))

        total_char_edits += c_edit
        total_ref_chars += len(gt)
        total_word_edits += w_edit
        total_ref_words += len(gt_w)
        is_exact = gt == pr
        if is_exact:
            exact_matches += 1

        # Track 1-to-1 same-length substitution confusions (e.g. 0 -> O, 1 -> I)
        if len(gt) == len(pr):
            for cg, cp in zip(gt, pr):
                if cg != cp:
                    confusions[f"{cg}->{cp}"] += 1

        val_res: dict[str, Any] | None = None
        if validator:
            val_res = validate_ocr_text(pr_raw, validator=validator, pattern=pattern, lexicon=lexicon)
            if val_res["valid"]:
                checksum_passes += 1

        per_sample.append(
            {
                "sample_id": str(s.get("sample_id") or f"ocr_{idx:04d}"),
                "gt_text": gt_raw,
                "pred_text": pr_raw,
                "exact_match": is_exact,
                "cer": round(s_cer, 5),
                "wer": round(w_edit / w_len, 5),
                "normalized_edit_similarity": round(norm_sim, 5),
                "validation": val_res,
            }
        )

    n = len(samples)
    cer = total_char_edits / max(1, total_ref_chars)
    wer = total_word_edits / max(1, total_ref_words)
    return {
        "task": "ocr",
        "samples_evaluated": n,
        "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 3),
        "summary": {
            "cer": round(cer, 5),
            "wer": round(wer, 5),
            "normalized_edit_similarity": round(float(np.mean(norm_sims)), 5),
            "exact_field_match_rate": round(exact_matches / n, 5),
            "checksum_pass_rate": round(checksum_passes / n, 5) if validator else None,
        },
        "top_character_confusions": [{"pair": k, "count": v} for k, v in confusions.most_common(10)],
        "worst_samples": sorted(per_sample, key=lambda r: r["cer"], reverse=True)[:15],
        "per_sample": per_sample[:200],
    }


def generate_synthetic_ocr_crops(
    texts: list[str],
    output_dir: Path,
    *,
    width: int = 320,
    height: int = 80,
    seed: int = 42,
    max_angle_deg: float = 8.0,
    add_blur: bool = True,
    add_jpeg_noise: bool = True,
) -> dict[str, Any]:
    """Generate realistic synthetic OCR crops (rotation, blur, background variation, JPEG noise)
    with ground-truth manifest for zero-cost OCR pre-training / eval bootstrapping.
    """
    t0 = time.perf_counter()
    if not texts:
        raise ValueError("texts must contain at least one target string.")
    rng = random.Random(seed)
    output_dir.mkdir(parents=True, exist_ok=True)
    font = ImageFont.load_default()
    manifest_items: list[dict[str, Any]] = []

    for idx, txt in enumerate(texts):
        bg_val = rng.randint(215, 252)
        fg_val = rng.randint(10, 65)
        img = Image.new("RGB", (int(width), int(height)), color=(bg_val, bg_val, max(200, bg_val - rng.randint(0, 12))))
        draw = ImageDraw.Draw(img)
        tx = rng.randint(12, max(14, int(width * 0.18)))
        ty = rng.randint(12, max(14, int(height * 0.35)))
        draw.text((tx, ty), str(txt), fill=(fg_val, fg_val, fg_val), font=font)

        angle = rng.uniform(-float(max_angle_deg), float(max_angle_deg)) if max_angle_deg > 0 else 0.0
        if abs(angle) > 0.2:
            img = img.rotate(angle, resample=Image.Resampling.BICUBIC, fillcolor=(bg_val, bg_val, bg_val))
        if add_blur and rng.random() < 0.5:
            img = img.filter(ImageFilter.GaussianBlur(radius=rng.uniform(0.3, 1.1)))

        fname = f"synth_ocr_{idx:05d}.jpg"
        quality = rng.randint(55, 92) if add_jpeg_noise else 95
        img.save(output_dir / fname, format="JPEG", quality=quality)
        manifest_items.append(
            {
                "sample_id": f"synth_ocr_{idx:05d}",
                "filename": fname,
                "gt_text": str(txt),
                "angle_deg": round(angle, 2),
                "jpeg_quality": quality,
            }
        )

    manifest = {
        "operation": "ocr.generate_synthetic_crops",
        "count": len(manifest_items),
        "seed": seed,
        "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        "items": manifest_items,
    }
    (output_dir / "ocr_synth_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest
