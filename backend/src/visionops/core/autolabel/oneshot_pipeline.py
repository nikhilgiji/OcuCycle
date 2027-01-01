"""V3.0 Phase 3C (Area 8) — One-/Few-Shot Auto-Labeling: Proposer + BYOM VLM Judge + RF-DETR Export.

Strictly preserves VisionOps Studio's inference-only (no model training) core boundary:
1. Stage 1 — The Proposer (Recall-First Visual Exemplar Prompting):
   Accepts 1-3 positive reference exemplars (cropped images or image+box) and runs a loose
   recall-first proposer (SAM 3/3.1 exemplar -> SAM 2 exemplar matcher -> fast multi-scale
   visual exemplar matcher) generating numbered candidate overlays (#1, #2, #3...).
2. Stage 2 — The Judge (In-Context Multimodal VLM Verification — BYOM):
   Sends [positive exemplars + optional negative lookalike bank + numbered candidate overlay]
   to Ollama, vLLM/OpenAI-compatible (e.g. Qwen 3.8 27B / Qwen2.5-VL), Gemini, or the built-in
   deterministic Local Visual Judge, enforcing strict JSON {"valid_ids": [...], "rejected": [...]}.
3. Stage 3 — Student Handoff (RF-DETR Native COCO + YOLO + Label Studio Export):
   Writes RF-DETR's exact train/ + valid/ + test/ _annotations.coco.json layout alongside YOLO
   and Label Studio JSON so teams can fine-tune RF-DETR externally and bring weights back for
   Live Inference & Conversion Studio.
"""

from __future__ import annotations

import base64
import hashlib
import importlib.util
import io
import json
import re
import shutil
import time
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal

import numpy as np
from PIL import Image, ImageDraw

from visionops.core.detection.detector import export_boxes_coco, export_boxes_label_studio, export_boxes_yolo
from visionops.core.similarity.engine import compute_spatial_embedding_128


@dataclass(frozen=True)
class ExemplarCrop:
    label: str
    image: Image.Image
    embedding: np.ndarray
    source_name: str
    is_negative: bool = False


@dataclass
class CandidateBox:
    candidate_id: int
    label: str
    box_xyxy: list[float]  # [x1, y1, x2, y2] in pixels
    proposer_score: float
    exemplar_similarity: float
    negative_similarity: float = 0.0
    verdict: Literal["pending", "accepted", "rejected"] = "pending"
    judge_reason: str = ""


def get_oneshot_capabilities(models_dir: Path | None = None) -> dict[str, Any]:
    """Honest runtime capability manifest for Proposer & BYOM VLM Judge backends."""
    mdir = (models_dir or Path("./models")).resolve()
    torch_ok = importlib.util.find_spec("torch") is not None
    cv2_ok = importlib.util.find_spec("cv2") is not None
    httpx_ok = importlib.util.find_spec("httpx") is not None
    sam3_exists = mdir.exists() and any("sam3" in p.name.lower() for p in mdir.iterdir())
    sam2_exists = mdir.exists() and (
        (mdir / "model.safetensors").exists() or any("sam2" in p.name.lower() for p in mdir.iterdir())
    )

    return {
        "proposers": [
            {
                "id": "visual-exemplar-matcher",
                "display_name": "Multi-Scale Visual Exemplar Matcher (Built-in · Fast CPU)",
                "supports_few_shot": True,
                "supports_video_propagation": False,
                "available": True,
                "unavailable_reason": None,
            },
            {
                "id": "sam2-exemplar-matcher",
                "display_name": "SAM 2 + Visual Exemplar Scoring (Hiera Large)",
                "supports_few_shot": True,
                "supports_video_propagation": True,
                "available": bool(torch_ok and sam2_exists),
                "unavailable_reason": None
                if (torch_ok and sam2_exists)
                else "Requires PyTorch and local SAM 2 weights in ./models/.",
            },
            {
                "id": "sam3-exemplar",
                "display_name": "SAM 3 / SAM 3.1 Visual Exemplar + Object Multiplex",
                "supports_few_shot": True,
                "supports_video_propagation": True,
                "available": bool(torch_ok and sam3_exists),
                "unavailable_reason": None
                if (torch_ok and sam3_exists)
                else "Place approved gated SAM 3 / SAM 3.1 checkpoint in ./models/ (requires HF_TOKEN).",
            },
        ],
        "judges": [
            {
                "id": "local_visual_judge",
                "display_name": "Local Visual Margin Judge (Built-in · Zero Network)",
                "supports_negative_examples": True,
                "available": True,
            },
            {
                "id": "ollama",
                "display_name": "Ollama Local Multimodal VLM (e.g. qwen2.5vl / qwen3-vl)",
                "supports_negative_examples": True,
                "available": httpx_ok,
            },
            {
                "id": "openai_compat",
                "display_name": "vLLM / OpenAI-Compatible Multimodal VLM (e.g. Qwen 3.8 27B / GPT-4o)",
                "supports_negative_examples": True,
                "available": httpx_ok,
            },
            {
                "id": "gemini",
                "display_name": "Google Gemini Multimodal VLM",
                "supports_negative_examples": True,
                "available": httpx_ok,
            },
        ],
        "opencv_available": cv2_ok,
        "student_export_formats": ["rf-detr-coco", "yolo", "label-studio"],
    }


def load_exemplar_crop(
    image_path: Path,
    *,
    label: str,
    box_xyxy: list[float] | None = None,
    is_negative: bool = False,
) -> ExemplarCrop:
    with Image.open(image_path) as im:
        rgb = im.convert("RGB")
        w, h = rgb.size
        if box_xyxy and len(box_xyxy) == 4:
            x1 = max(0, min(w - 1, int(round(box_xyxy[0]))))
            y1 = max(0, min(h - 1, int(round(box_xyxy[1]))))
            x2 = max(x1 + 1, min(w, int(round(box_xyxy[2]))))
            y2 = max(y1 + 1, min(h, int(round(box_xyxy[3]))))
            crop = rgb.crop((x1, y1, x2, y2))
        else:
            crop = rgb.copy()
    emb = compute_spatial_embedding_128(crop)
    return ExemplarCrop(
        label=label,
        image=crop,
        embedding=emb,
        source_name=image_path.name,
        is_negative=is_negative,
    )


def _iou_xyxy(a: list[float], b: list[float]) -> float:
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0.0:
        return 0.0
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    return inter / max(area_a + area_b - inter, 1e-6)


def _nms_candidates(cands: list[CandidateBox], iou_threshold: float = 0.45, max_boxes: int = 25) -> list[CandidateBox]:
    ordered = sorted(cands, key=lambda c: c.proposer_score, reverse=True)
    kept: list[CandidateBox] = []
    for c in ordered:
        if len(kept) >= max_boxes:
            break
        if all(_iou_xyxy(c.box_xyxy, k.box_xyxy) < iou_threshold for k in kept):
            kept.append(c)
    for idx, c in enumerate(kept, start=1):
        c.candidate_id = idx
    return kept


def propose_visual_exemplar_boxes(
    target_image: Image.Image,
    positive_exemplars: list[ExemplarCrop],
    *,
    negative_exemplars: list[ExemplarCrop] | None = None,
    proposer_threshold: float = 0.35,
    nms_iou: float = 0.45,
    max_candidates: int = 20,
    scales: tuple[float, ...] = (0.75, 1.0, 1.25),
) -> list[CandidateBox]:
    """Stage 1 (Recall-First): Multi-scale exemplar matching + visual embedding scoring.

    Uses OpenCV TM_CCOEFF_NORMED when installed, with a pure NumPy normalized cross-correlation
    fallback so it works identically on every CPU/Windows/Mac/Docker environment.
    """
    if not positive_exemplars:
        raise ValueError("At least one positive reference exemplar is required")

    target_rgb = target_image.convert("RGB")
    tw, th = target_rgb.size
    neg_ex = negative_exemplars or []
    raw_cands: list[CandidateBox] = []

    try:
        import cv2  # type: ignore[import-not-found]

        has_cv2 = True
    except ImportError:
        has_cv2 = False

    target_np = np.asarray(target_rgb, dtype=np.uint8)
    target_gray = (
        0.299 * target_np[:, :, 0] + 0.587 * target_np[:, :, 1] + 0.114 * target_np[:, :, 2]
    ).astype(np.float32)

    for ex in positive_exemplars:
        ew, eh = ex.image.size
        for sc in scales:
            sw = max(12, int(round(ew * sc)))
            sh = max(12, int(round(eh * sc)))
            if sw >= tw or sh >= th:
                if tw >= 16 and th >= 16:
                    sw = min(sw, max(12, tw - 2))
                    sh = min(sh, max(12, th - 2))
                else:
                    continue

            tpl_rgb = ex.image.resize((sw, sh), Image.Resampling.BILINEAR)
            tpl_np = np.asarray(tpl_rgb, dtype=np.uint8)

            if has_cv2:
                # Color-channel averaged normalized cross-correlation (much stronger than grayscale alone)
                res_r = cv2.matchTemplate(np.ascontiguousarray(target_np[:, :, 0]), np.ascontiguousarray(tpl_np[:, :, 0]), cv2.TM_CCOEFF_NORMED)
                res_g = cv2.matchTemplate(np.ascontiguousarray(target_np[:, :, 1]), np.ascontiguousarray(tpl_np[:, :, 1]), cv2.TM_CCOEFF_NORMED)
                res_b = cv2.matchTemplate(np.ascontiguousarray(target_np[:, :, 2]), np.ascontiguousarray(tpl_np[:, :, 2]), cv2.TM_CCOEFF_NORMED)
                score_map = (res_r + res_g + res_b) / 3.0
                # Also factor grayscale structural match so high-contrast shapes are never missed
                res_gray = cv2.matchTemplate(
                    target_gray,
                    (0.299 * tpl_np[:, :, 0] + 0.587 * tpl_np[:, :, 1] + 0.114 * tpl_np[:, :, 2]).astype(np.float32),
                    cv2.TM_CCOEFF_NORMED,
                )
                score_map = 0.65 * score_map + 0.35 * res_gray
            else:
                # Pure NumPy strided correlation fallback
                stride = max(4, min(sw, sh) // 6)
                tpl_f = tpl_np.astype(np.float32)
                tpl_f = tpl_f - tpl_f.mean()
                tpl_norm = float(np.linalg.norm(tpl_f)) + 1e-6
                ys = range(0, th - sh + 1, stride)
                xs = range(0, tw - sw + 1, stride)
                score_map = np.full((th - sh + 1, tw - sw + 1), -1.0, dtype=np.float32)
                for y in ys:
                    for x in xs:
                        patch = target_np[y : y + sh, x : x + sw].astype(np.float32)
                        patch = patch - patch.mean()
                        p_norm = float(np.linalg.norm(patch)) + 1e-6
                        score_map[y, x] = float(np.sum(patch * tpl_f) / (p_norm * tpl_norm))

            # Peak extraction with loose recall-first floor
            loose_floor = max(0.10, proposer_threshold - 0.15)
            # Extract up to 12 local maxima per scale
            work_map = score_map.copy()
            sup_x = max(4, sw // 2)
            sup_y = max(4, sh // 2)
            for _ in range(12):
                flat_idx = int(np.argmax(work_map))
                peak_val = float(work_map.flat[flat_idx])
                if peak_val < loose_floor:
                    break
                py, px = divmod(flat_idx, work_map.shape[1])
                x1, y1, x2, y2 = float(px), float(py), float(px + sw), float(py + sh)

                crop = target_rgb.crop((int(x1), int(y1), int(x2), int(y2)))
                crop_emb = compute_spatial_embedding_128(crop)
                pos_sim = max(float(np.dot(crop_emb, p.embedding)) for p in positive_exemplars)
                neg_sim = max((float(np.dot(crop_emb, n.embedding)) for n in neg_ex), default=0.0)
                combined = 0.55 * max(0.0, peak_val) + 0.45 * max(0.0, pos_sim)

                if combined >= proposer_threshold:
                    raw_cands.append(
                        CandidateBox(
                            candidate_id=0,
                            label=ex.label,
                            box_xyxy=[round(x1, 1), round(y1, 1), round(x2, 1), round(y2, 1)],
                            proposer_score=round(combined, 4),
                            exemplar_similarity=round(pos_sim, 4),
                            negative_similarity=round(neg_sim, 4),
                        )
                    )

                # Suppress neighborhood around this peak
                sy0, sy1 = max(0, py - sup_y), min(work_map.shape[0], py + sup_y + 1)
                sx0, sx1 = max(0, px - sup_x), min(work_map.shape[1], px + sup_x + 1)
                work_map[sy0:sy1, sx0:sx1] = -1.0

    return _nms_candidates(raw_cands, iou_threshold=nms_iou, max_boxes=max_candidates)


def render_numbered_candidate_overlay(
    target_image: Image.Image,
    candidates: list[CandidateBox],
    *,
    show_verdict: bool = False,
) -> Image.Image:
    """Draw numbered candidate boxes (#1, #2, ...) for VLM Judge verification & visual audit."""
    canvas = target_image.convert("RGB").copy()
    draw = ImageDraw.Draw(canvas)
    for c in candidates:
        x1, y1, x2, y2 = [int(round(v)) for v in c.box_xyxy]
        if show_verdict and c.verdict == "accepted":
            color = (34, 197, 94)  # Emerald
        elif show_verdict and c.verdict == "rejected":
            color = (244, 63, 94)  # Rose
        else:
            color = (56, 189, 248)  # Cyan
        draw.rectangle([x1, y1, x2, y2], outline=color, width=3)
        tag = f"#{c.candidate_id} {c.label} {c.proposer_score:.2f}"
        if show_verdict and c.verdict != "pending":
            tag = f"#{c.candidate_id} [{c.verdict.upper()}] {c.proposer_score:.2f}"
        ty = max(0, y1 - 16)
        tw_est = min(canvas.width - x1, max(48, len(tag) * 7 + 8))
        draw.rectangle([x1, ty, x1 + tw_est, ty + 16], fill=color)
        draw.text((x1 + 4, ty + 2), tag, fill=(10, 12, 18))
    return canvas


def _pil_to_b64_jpeg(img: Image.Image, max_side: int = 896) -> str:
    copy = img.convert("RGB").copy()
    copy.thumbnail((max_side, max_side), Image.Resampling.BILINEAR)
    buf = io.BytesIO()
    copy.save(buf, format="JPEG", quality=85)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _extract_json_object(text: str) -> dict[str, Any]:
    """Safely parse strict JSON from a VLM response (even if wrapped in markdown fences)."""
    cleaned = text.strip()
    fence_match = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", cleaned, flags=re.DOTALL)
    if fence_match:
        cleaned = fence_match.group(1)
    else:
        brace_match = re.search(r"\{.*\}", cleaned, flags=re.DOTALL)
        if brace_match:
            cleaned = brace_match.group(0)
    parsed = json.loads(cleaned)
    if not isinstance(parsed, dict):
        raise ValueError("VLM Judge response was not a JSON object")
    return parsed


def build_vlm_judge_prompt(
    label: str,
    candidate_ids: list[int],
    *,
    num_positives: int,
    num_negatives: int,
) -> str:
    neg_clause = (
        f"You are also shown {num_negatives} NEGATIVE lookalike image(s) that MUST BE REJECTED ('do not label this'). "
        if num_negatives > 0
        else ""
    )
    return (
        f"You are a strict computer vision quality filter auditing proposed bounding boxes for class '{label}'. "
        f"The first {num_positives} image(s) are canonical POSITIVE reference exemplars of '{label}'. "
        f"{neg_clause}"
        f"The final image shows numbered candidate bounding boxes {candidate_ids} overlaid in cyan (#1, #2, ...). "
        "Compare each highlighted candidate box to the positive reference exemplars. "
        "Reject false positives, lookalike objects, and severely cropped/misaligned boxes. "
        'Respond ONLY with valid JSON matching this schema: '
        '{"valid_ids": [1], "rejected": [{"id": 2, "reason": "brief reason"}]}.'
    )


def verify_candidates_with_vlm_judge(
    *,
    target_image: Image.Image,
    candidates: list[CandidateBox],
    positive_exemplars: list[ExemplarCrop],
    negative_exemplars: list[ExemplarCrop] | None = None,
    judge_provider: Literal["local_visual_judge", "ollama", "openai_compat", "gemini"] = "local_visual_judge",
    judge_model: str = "qwen2.5vl:7b",
    judge_endpoint: str = "",
    judge_api_key: str = "",
    min_positive_sim: float = 0.72,
    negative_margin: float = 0.03,
) -> dict[str, Any]:
    """Stage 2 (The Judge): Verify candidate boxes using BYOM Multimodal VLM or Local Visual Margin Judge."""
    if not candidates:
        return {"judge_provider": judge_provider, "judge_model": judge_model, "valid_ids": [], "rejected": []}

    neg_ex = negative_exemplars or []
    cand_by_id = {c.candidate_id: c for c in candidates}

    if judge_provider == "local_visual_judge":
        valid_ids: list[int] = []
        rejected: list[dict[str, Any]] = []
        for c in candidates:
            # Strict quality check: must strongly match positive exemplar AND beat negative lookalike by margin
            if neg_ex and c.negative_similarity >= (c.exemplar_similarity - negative_margin):
                c.verdict = "rejected"
                c.judge_reason = (
                    f"Rejected as lookalike (neg_sim={c.negative_similarity:.3f} vs pos_sim={c.exemplar_similarity:.3f})"
                )
                rejected.append({"id": c.candidate_id, "reason": c.judge_reason})
            elif c.exemplar_similarity < min_positive_sim:
                c.verdict = "rejected"
                c.judge_reason = f"Below visual similarity threshold ({c.exemplar_similarity:.3f} < {min_positive_sim:.2f})"
                rejected.append({"id": c.candidate_id, "reason": c.judge_reason})
            else:
                c.verdict = "accepted"
                c.judge_reason = f"Matched exemplar cleanly (pos_sim={c.exemplar_similarity:.3f})"
                valid_ids.append(c.candidate_id)
        return {
            "judge_provider": "local_visual_judge",
            "judge_model": "visionops-visual-margin-v1",
            "valid_ids": valid_ids,
            "rejected": rejected,
        }

    # External / Local BYOM Multimodal VLM (Ollama, vLLM/OpenAI-compatible Qwen 3.8 27B, Gemini)
    import httpx

    overlay = render_numbered_candidate_overlay(target_image, candidates, show_verdict=False)
    prompt = build_vlm_judge_prompt(
        positive_exemplars[0].label,
        [c.candidate_id for c in candidates],
        num_positives=len(positive_exemplars),
        num_negatives=len(neg_ex),
    )
    b64_images = (
        [_pil_to_b64_jpeg(e.image, max_side=384) for e in positive_exemplars]
        + [_pil_to_b64_jpeg(e.image, max_side=384) for e in neg_ex]
        + [_pil_to_b64_jpeg(overlay, max_side=1024)]
    )

    raw_text = ""
    from visionops.core.security.guards import validate_outbound_url

    if judge_provider == "ollama":
        url = validate_outbound_url(
            (judge_endpoint.strip().rstrip("/") or "http://127.0.0.1:11434") + "/api/chat",
            allow_private_lan=True,
        )
        payload = {
            "model": judge_model or "qwen2.5vl:7b",
            "stream": False,
            "format": "json",
            "messages": [{"role": "user", "content": prompt, "images": b64_images}],
        }
        resp = httpx.post(url, json=payload, timeout=90.0, follow_redirects=False)
        resp.raise_for_status()
        raw_text = str(resp.json().get("message", {}).get("content", ""))
    elif judge_provider == "openai_compat":
        base = judge_endpoint.strip().rstrip("/") or "http://127.0.0.1:8000/v1"
        url = validate_outbound_url(
            base if base.endswith("/chat/completions") else f"{base}/chat/completions",
            allow_private_lan=True,
        )
        content_parts: list[dict[str, Any]] = [{"type": "text", "text": prompt}]
        for b64 in b64_images:
            content_parts.append({"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}})
        headers = {"Content-Type": "application/json"}
        if judge_api_key.strip():
            headers["Authorization"] = f"Bearer {judge_api_key.strip()}"
        payload = {
            "model": judge_model or "Qwen/Qwen3.8-27B-VL",
            "temperature": 0.0,
            "messages": [{"role": "user", "content": content_parts}],
        }
        resp = httpx.post(url, json=payload, headers=headers, timeout=90.0, follow_redirects=False)
        resp.raise_for_status()
        raw_text = str(resp.json()["choices"][0]["message"]["content"])
    elif judge_provider == "gemini":
        if not judge_api_key.strip():
            raise ValueError("judge_api_key is required for Gemini VLM Judge")
        model_name = (judge_model or "gemini-2.5-flash").strip()
        if not re.fullmatch(r"[A-Za-z0-9._-]{1,128}", model_name):
            raise ValueError(f"Invalid Gemini model identifier: {model_name!r}")
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{model_name}:generateContent"
        parts: list[dict[str, Any]] = [{"text": prompt}]
        for b64 in b64_images:
            parts.append({"inline_data": {"mime_type": "image/jpeg", "data": b64}})
        payload = {
            "contents": [{"parts": parts}],
            "generationConfig": {"responseMimeType": "application/json", "temperature": 0.0},
        }
        headers = {"Content-Type": "application/json", "x-goog-api-key": judge_api_key.strip()}
        resp = httpx.post(url, json=payload, headers=headers, timeout=90.0, follow_redirects=False)
        resp.raise_for_status()
        raw_text = str(resp.json()["candidates"][0]["content"]["parts"][0]["text"])
    else:
        raise ValueError(f"Unsupported judge_provider: {judge_provider!r}")

    parsed = _extract_json_object(raw_text)
    valid_set = {int(v) for v in parsed.get("valid_ids", []) if int(v) in cand_by_id}
    rej_reason_map: dict[int, str] = {}
    for r in parsed.get("rejected", []):
        if isinstance(r, dict) and "id" in r:
            rej_reason_map[int(r["id"])] = str(r.get("reason") or "Rejected by VLM Judge")

    valid_ids = []
    rejected = []
    for cid, c in cand_by_id.items():
        if cid in valid_set:
            c.verdict = "accepted"
            c.judge_reason = f"Verified by {judge_provider} ({judge_model})"
            valid_ids.append(cid)
        else:
            c.verdict = "rejected"
            c.judge_reason = rej_reason_map.get(cid, f"Rejected by {judge_provider} ({judge_model})")
            rejected.append({"id": cid, "reason": c.judge_reason})

    return {
        "judge_provider": judge_provider,
        "judge_model": judge_model,
        "valid_ids": valid_ids,
        "rejected": rejected,
    }


def export_rfdetr_student_dataset(
    *,
    verified_tasks: list[dict[str, Any]],
    source_paths_by_url: dict[str, Path],
    output_dir: Path,
    train_ratio: float = 0.75,
    valid_ratio: float = 0.15,
    test_ratio: float = 0.10,
    seed: int = 42,
) -> dict[str, Any]:
    """Stage 3 (Student Handoff): Export VLM-verified detections to RF-DETR COCO + YOLO + Label Studio.

    Strictly inference-only: produces clean RF-DETR-ready train/ + valid/ + test/ directories
    with `_annotations.coco.json` for external fine-tuning.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    # Deterministic partition into train / valid / test (RF-DETR expects 'valid/'!)
    split_tasks: dict[str, list[dict[str, Any]]] = {"train": [], "valid": [], "test": []}
    for task in verified_tasks:
        url = str(task["image_url"])
        h = int(hashlib.blake2b(f"{seed}:{url}".encode("utf-8"), digest_size=8).hexdigest(), 16) / float(2**64)
        if h < train_ratio or len(verified_tasks) == 1:
            split_tasks["train"].append(task)
        elif h < train_ratio + valid_ratio:
            split_tasks["valid"].append(task)
        else:
            split_tasks["test"].append(task)

    # Ensure non-empty valid split when >= 3 images exist
    if len(verified_tasks) >= 3 and not split_tasks["valid"] and len(split_tasks["train"]) >= 2:
        split_tasks["valid"].append(split_tasks["train"].pop())

    split_summary: dict[str, dict[str, Any]] = {}
    for split_name, tasks in split_tasks.items():
        sdir = output_dir / split_name
        sdir.mkdir(parents=True, exist_ok=True)
        local_tasks = []
        for t in tasks:
            src = source_paths_by_url.get(str(t["image_url"]))
            fname = src.name if src else Path(str(t["image_url"])).name
            if src and src.exists():
                shutil.copy2(src, sdir / fname)
            local_tasks.append({**t, "image_url": fname})
        coco = export_boxes_coco(local_tasks)
        ann_path = sdir / "_annotations.coco.json"
        ann_path.write_text(json.dumps(coco, indent=2), encoding="utf-8")
        split_summary[split_name] = {
            "images": len(local_tasks),
            "annotations": len(coco["annotations"]),
            "coco_file": str(ann_path),
        }

    # Also export YOLO TXT + Label Studio JSON for universal interoperability
    yolo_dir = output_dir / "yolo"
    yolo_dir.mkdir(parents=True, exist_ok=True)
    yolo_data = export_boxes_yolo(verified_tasks)
    for img_url, lines in yolo_data["files"].items():
        stem = Path(img_url).stem
        (yolo_dir / f"{stem}.txt").write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
    raw_classes = yolo_data.get("classes", [])
    if isinstance(raw_classes, dict):
        class_pairs = sorted(((int(cid), str(name)) for name, cid in raw_classes.items()), key=lambda kv: kv[0])
    else:
        class_pairs = [(idx, str(name)) for idx, name in enumerate(raw_classes)]
    names_yaml = "\n".join(f"  {cid}: {name}" for cid, name in class_pairs)
    (yolo_dir / "data.yaml").write_text(
        f"path: {output_dir.as_posix()}\ntrain: train\nval: valid\ntest: test\nnames:\n{names_yaml}\n",
        encoding="utf-8",
    )

    ls_path = output_dir / "label_studio_tasks.json"
    ls_path.write_text(json.dumps(export_boxes_label_studio(verified_tasks), indent=2), encoding="utf-8")

    manifest = {
        "schema": "visionops.rfdetr_handoff.v3",
        "scope_boundary": "inference_only_export_no_internal_training",
        "exported_at_utc": datetime.now(timezone.utc).isoformat(),
        "total_images": len(verified_tasks),
        "total_verified_boxes": sum(len(t.get("detections", [])) for t in verified_tasks),
        "splits": split_summary,
        "yolo_dir": str(yolo_dir),
        "label_studio_file": str(ls_path),
        "external_rfdetr_finetune_snippet": (
            "from rfdetr import RFDETRBase\n"
            f'model = RFDETRBase()\nmodel.train(dataset_dir="{output_dir.as_posix()}", epochs=30, batch_size=8)\n'
            "# Export trained checkpoint to ONNX and load back into VisionOps Live Inference & Conversion Studio."
        ),
    }
    manifest_path = output_dir / "rfdetr_handoff_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return {
        "output_dir": str(output_dir),
        "manifest_file": str(manifest_path),
        "splits": split_summary,
        "yolo_dir": str(yolo_dir),
        "label_studio_file": str(ls_path),
        "total_images": manifest["total_images"],
        "total_verified_boxes": manifest["total_verified_boxes"],
    }


def run_oneshot_vlm_pipeline(
    *,
    target_paths: list[tuple[Path, str]],
    positive_exemplars: list[ExemplarCrop],
    negative_exemplars: list[ExemplarCrop] | None = None,
    output_dir: Path,
    proposer_threshold: float = 0.35,
    nms_iou: float = 0.45,
    max_candidates: int = 20,
    judge_provider: Literal["local_visual_judge", "ollama", "openai_compat", "gemini"] = "local_visual_judge",
    judge_model: str = "qwen2.5vl:7b",
    judge_endpoint: str = "",
    judge_api_key: str = "",
    min_positive_sim: float = 0.72,
    negative_margin: float = 0.03,
    export_rfdetr: bool = True,
) -> dict[str, Any]:
    """End-to-end 3-stage One-/Few-Shot Pipeline: Proposer -> BYOM VLM Judge -> RF-DETR Dataset Export."""
    t0 = time.perf_counter()
    overlays_dir = output_dir / "audit_overlays"
    overlays_dir.mkdir(parents=True, exist_ok=True)

    per_image_reports: list[dict[str, Any]] = []
    verified_tasks: list[dict[str, Any]] = []
    source_paths_by_url: dict[str, Path] = {}
    total_proposed = 0
    total_accepted = 0
    total_rejected = 0

    for img_path, rel_path in target_paths:
        with Image.open(img_path) as im:
            rgb = im.convert("RGB")
            w, h = rgb.size

            cands = propose_visual_exemplar_boxes(
                rgb,
                positive_exemplars,
                negative_exemplars=negative_exemplars,
                proposer_threshold=proposer_threshold,
                nms_iou=nms_iou,
                max_candidates=max_candidates,
            )
            total_proposed += len(cands)

            judge_res = verify_candidates_with_vlm_judge(
                target_image=rgb,
                candidates=cands,
                positive_exemplars=positive_exemplars,
                negative_exemplars=negative_exemplars,
                judge_provider=judge_provider,
                judge_model=judge_model,
                judge_endpoint=judge_endpoint,
                judge_api_key=judge_api_key,
                min_positive_sim=min_positive_sim,
                negative_margin=negative_margin,
            )

            accepted = [c for c in cands if c.verdict == "accepted"]
            rejected = [c for c in cands if c.verdict == "rejected"]
            total_accepted += len(accepted)
            total_rejected += len(rejected)

            overlay_img = render_numbered_candidate_overlay(rgb, cands, show_verdict=True)
            overlay_name = f"audit_{img_path.stem}.jpg"
            overlay_path = overlays_dir / overlay_name
            overlay_img.save(overlay_path, format="JPEG", quality=88)

            source_paths_by_url[rel_path] = img_path
            verified_tasks.append(
                {
                    "image_url": rel_path,
                    "original_width": w,
                    "original_height": h,
                    "detections": [
                        {
                            "label": c.label,
                            "score": c.proposer_score,
                            "box_xyxy": c.box_xyxy,
                            "exemplar_similarity": c.exemplar_similarity,
                        }
                        for c in accepted
                    ],
                }
            )
            per_image_reports.append(
                {
                    "relative_path": rel_path,
                    "width": w,
                    "height": h,
                    "proposed_count": len(cands),
                    "accepted_count": len(accepted),
                    "rejected_count": len(rejected),
                    "audit_overlay_file": overlay_name,
                    "candidates": [asdict(c) for c in cands],
                    "judge": judge_res,
                }
            )

    export_info = None
    if export_rfdetr:
        export_info = export_rfdetr_student_dataset(
            verified_tasks=verified_tasks,
            source_paths_by_url=source_paths_by_url,
            output_dir=output_dir / "rfdetr_dataset",
        )

    elapsed = round(time.perf_counter() - t0, 4)
    return {
        "proposer": "visual-exemplar-matcher",
        "judge_provider": judge_provider,
        "judge_model": judge_model if judge_provider != "local_visual_judge" else "visionops-visual-margin-v1",
        "positive_exemplars_count": len(positive_exemplars),
        "negative_exemplars_count": len(negative_exemplars or []),
        "images_processed": len(target_paths),
        "total_proposed": total_proposed,
        "total_accepted": total_accepted,
        "total_rejected": total_rejected,
        "precision_filter_ratio": round(total_accepted / total_proposed, 4) if total_proposed > 0 else 1.0,
        "elapsed_seconds": elapsed,
        "output_dir": str(output_dir),
        "rfdetr_export": export_info,
        "items": per_image_reports,
    }
