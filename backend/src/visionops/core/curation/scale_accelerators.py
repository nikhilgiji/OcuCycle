"""Wave 3 High-Speed Pre-Training Accelerators (F111 / F112 / F113 · Pure Apache-2.0).

1. F112 — Accelerated ANN Deduplication (`FAISS IVF-PQ` when installed, else Chunked BLAS Cosine)
2. F111 — Dual-Pass Vision-Language Curation Funnel (Pass 1 cheap drop -> Pass 2 heavy SigLIP 2 /
          OpenCLIP / DINOv2 scorer on survivors only; enforces SigLIP 2 lowercase + max_length=64!)
3. F113 — Local Synthetic Dense Recaptioning & Text/Watermark Overlay Detector via local OpenAI-
          compatible vLLM/SGLang/Ollama VLM server or deterministic offline visual/OCR heuristic.
"""

from __future__ import annotations

import base64
import importlib.util
import json
import time
from pathlib import Path
from typing import Any, Literal
from urllib.parse import urlparse

import numpy as np
from PIL import Image


def _l2_normalize(vectors: np.ndarray) -> np.ndarray:
    arr = np.asarray(vectors, dtype=np.float32)
    if arr.ndim != 2 or arr.shape[0] == 0:
        return arr
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    norms = np.where(norms == 0.0, 1.0, norms)
    return arr / norms


# ==========================================================================
# F112: Accelerated ANN Deduplication (FAISS IVF-PQ / Chunked BLAS Fallback)
# ==========================================================================
def accelerated_ann_dedup(
    *,
    assets: list[dict[str, Any]],
    vectors: np.ndarray,
    similarity_threshold: float = 0.94,
    top_k: int = 8,
    nlist: int = 32,
    m_subquantizers: int = 8,
    nbits: int = 8,
    nprobe: int = 8,
    block_size: int = 512,
) -> dict[str, Any]:
    """Compress & search embeddings via FAISS IVF-PQ (when installed) or Chunked BLAS Cosine."""
    t0 = time.perf_counter()
    n = len(assets)
    if n == 0 or vectors.size == 0:
        return {
            "backend": "none",
            "total_vectors": 0,
            "duplicate_clusters_count": 0,
            "redundant_count": 0,
            "redundancy_pct": 0.0,
            "clusters": [],
            "elapsed_ms": 0.0,
        }

    normed = np.ascontiguousarray(_l2_normalize(vectors), dtype=np.float32)
    dim = int(normed.shape[1])
    k = min(max(2, top_k), n)

    parent = list(range(n))

    def _find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def _union(a: int, b: int) -> None:
        ra, rb = _find(a), _find(b)
        if ra != rb:
            if ra < rb:
                parent[rb] = ra
            else:
                parent[ra] = rb

    pair_sims: dict[tuple[int, int], float] = {}
    has_faiss = importlib.util.find_spec("faiss") is not None
    backend_used = "numpy_chunked_blas"

    if has_faiss:
        import faiss  # type: ignore[import-not-found]

        # Use IVF-PQ when dataset is large enough to train centroids & codebooks; else IndexFlatIP
        min_train = max(256, nlist * 8)
        if n >= min_train and dim % m_subquantizers == 0:
            quantizer = faiss.IndexFlatIP(dim)
            eff_nlist = min(nlist, max(4, n // 16))
            index = faiss.IndexIVFPQ(quantizer, dim, eff_nlist, m_subquantizers, nbits, faiss.METRIC_INNER_PRODUCT)
            index.train(normed)
            index.add(normed)
            index.nprobe = min(nprobe, eff_nlist)
            backend_used = "faiss_ivf_pq"
        else:
            index = faiss.IndexFlatIP(dim)
            index.add(normed)
            backend_used = "faiss_flat_ip"

        sims, idxs = index.search(normed, k)
        for i in range(n):
            for rank in range(k):
                j = int(idxs[i, rank])
                s = float(sims[i, rank])
                if j >= 0 and j != i and s >= similarity_threshold:
                    a, b = (i, j) if i < j else (j, i)
                    _union(a, b)
                    pair_sims[(a, b)] = max(pair_sims.get((a, b), 0.0), s)
    else:
        # Constant-memory tiled BLAS inner product (float32)
        for start in range(0, n, block_size):
            end = min(n, start + block_size)
            chunk = normed[start:end]
            sim_block = chunk @ normed.T
            rows_idx, cols_idx = np.where(sim_block >= similarity_threshold)
            for r_local, c_global in zip(rows_idx.tolist(), cols_idx.tolist(), strict=True):
                r_global = start + r_local
                if c_global <= r_global:
                    continue
                s = float(sim_block[r_local, c_global])
                _union(r_global, c_global)
                pair_sims[(r_global, c_global)] = s

    groups: dict[int, list[int]] = {}
    for i in range(n):
        groups.setdefault(_find(i), []).append(i)

    clusters: list[dict[str, Any]] = []
    redundant_total = 0
    for root, members in sorted(groups.items(), key=lambda kv: len(kv[1]), reverse=True):
        if len(members) < 2:
            continue
        redundant_total += len(members) - 1
        mset = set(members)
        edge_sims = [v for (a, b), v in pair_sims.items() if a in mset and b in mset]
        mean_sim = round(sum(edge_sims) / len(edge_sims), 4) if edge_sims else similarity_threshold
        clusters.append(
            {
                "cluster_id": f"ann_dup_{root}",
                "size": len(members),
                "mean_similarity": mean_sim,
                "canonical_keep": assets[members[0]],
                "duplicates_to_drop": [assets[m] for m in members[1:]],
            }
        )

    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    return {
        "backend": backend_used,
        "faiss_installed": has_faiss,
        "total_vectors": n,
        "dim": dim,
        "similarity_threshold": similarity_threshold,
        "duplicate_clusters_count": len(clusters),
        "redundant_count": redundant_total,
        "unique_survivors_count": n - redundant_total,
        "redundancy_pct": round((redundant_total / n) * 100.0, 2),
        "vectors_per_second": round(n / max(elapsed_ms / 1000.0, 1e-5), 1),
        "elapsed_ms": elapsed_ms,
        "clusters": clusters[:100],
    }


# ==========================================================================
# F111: Dual-Pass Vision-Language Curation Funnel (SigLIP 2 / OpenCLIP / CPU)
# ==========================================================================
def normalize_siglip2_prompt(text: str, max_tokens: int = 64) -> dict[str, Any]:
    """Enforce SigLIP 2 text pooling invariants (lowercase + fixed max_length=64 padding spec)."""
    lowered = text.strip().lower()
    tokens = lowered.split()[:max_tokens]
    return {
        "normalized_text": lowered,
        "token_count": len(tokens),
        "max_length": max_tokens,
        "padding": "max_length",
        "lowercased": True,
    }


def _compute_pass1_fast_score(img_path: Path) -> dict[str, float]:
    """Cheap Pass-1 CPU visual richness score (sharpness + contrast + exposure + resolution)."""
    with Image.open(img_path) as im:
        w, h = im.size
        thumb = im.convert("RGB").resize((128, 128), Image.Resampling.BILINEAR)
        arr = np.asarray(thumb, dtype=np.float32)

    gray = 0.299 * arr[:, :, 0] + 0.587 * arr[:, :, 1] + 0.114 * arr[:, :, 2]
    # Fast finite-difference sharpness proxy
    gx = np.abs(np.diff(gray, axis=1)).mean()
    gy = np.abs(np.diff(gray, axis=0)).mean()
    sharpness = float(min(1.0, (gx + gy) / 35.0))
    contrast = float(min(1.0, gray.std() / 64.0))
    mean_luma = float(gray.mean() / 255.0)
    exposure = float(max(0.0, 1.0 - abs(mean_luma - 0.5) * 2.0))
    color_sat = float(min(1.0, (arr.max(axis=2) - arr.min(axis=2)).mean() / 90.0))
    res_bonus = float(min(1.0, (w * h) / (640 * 480)))

    score = 0.35 * sharpness + 0.25 * contrast + 0.15 * exposure + 0.15 * color_sat + 0.10 * res_bonus
    return {
        "pass1_score": round(float(score), 4),
        "sharpness": round(sharpness, 4),
        "contrast": round(contrast, 4),
        "exposure": round(exposure, 4),
        "color_sat": round(color_sat, 4),
        "width": w,
        "height": h,
    }


def _find_local_vl_model_dir(models_dir: Path | None) -> Path | None:
    if models_dir is None:
        return None
    try:
        if not models_dir.exists():
            return None
        entries = sorted(models_dir.iterdir())
    except OSError:
        return None
    for entry in entries:
        try:
            lname = entry.name.lower()
            if not any(k in lname for k in ("siglip", "clip")):
                continue
            if entry.is_dir() and (entry / "config.json").exists():
                if any(entry.glob("*.safetensors")) or any(entry.glob("*.bin")):
                    return entry
        except OSError:
            continue
    return None


def _score_pass2_neural_hf(
    survivor_paths: list[Path],
    prompt: str,
    model_dir: Path,
    use_bf16_fp16: bool = True,
) -> tuple[list[float], str]:
    """Run local Transformers SigLIP 2 / CLIP scoring on Pass-1 survivors only."""
    import torch  # type: ignore[import-not-found]
    from transformers import AutoModel, AutoProcessor  # type: ignore[import-not-found]

    device = "cuda" if torch.cuda.is_available() else ("mps" if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available() else "cpu")
    dtype = torch.bfloat16 if (use_bf16_fp16 and device == "cuda" and torch.cuda.is_bf16_supported()) else (
        torch.float16 if (use_bf16_fp16 and device in {"cuda", "mps"}) else torch.float32
    )
    processor = AutoProcessor.from_pretrained(str(model_dir), local_files_only=True)
    model = AutoModel.from_pretrained(str(model_dir), local_files_only=True, torch_dtype=dtype).to(device)
    model.eval()

    is_siglip = "siglip" in model_dir.name.lower()
    text_in = prompt.strip().lower() if is_siglip else prompt.strip()
    scores: list[float] = []

    with torch.no_grad():
        for start in range(0, len(survivor_paths), 16):
            batch_paths = survivor_paths[start : start + 16]
            pil_imgs = [Image.open(p).convert("RGB") for p in batch_paths]
            try:
                proc_kwargs: dict[str, Any] = {"text": [text_in], "images": pil_imgs, "return_tensors": "pt"}
                if is_siglip:
                    proc_kwargs["padding"] = "max_length"
                    proc_kwargs["max_length"] = 64
                    proc_kwargs["truncation"] = True
                else:
                    proc_kwargs["padding"] = True
                    proc_kwargs["truncation"] = True
                inputs = processor(**proc_kwargs).to(device)
                out = model(**inputs)
                logits = out.logits_per_image.squeeze(-1).float().cpu()
                probs = torch.sigmoid(logits) if is_siglip else torch.softmax(logits, dim=0)
                scores.extend([round(float(v), 4) for v in probs.tolist()])
            finally:
                for im in pil_imgs:
                    im.close()
    return scores, f"hf_{model_dir.name} ({device}, {str(dtype).replace('torch.', '')})"


def _score_pass2_cpu_semantic(survivor_paths: list[Path], prompt: str) -> tuple[list[float], str]:
    """Deterministic multi-scale spatial/color-richness & prompt-keyword alignment fallback on survivors."""
    low = prompt.lower()
    wants_bright = any(k in low for k in ("day", "sunny", "bright", "outdoor", "clear"))
    wants_dark = any(k in low for k in ("night", "dark", "low-light", "tunnel"))
    scores: list[float] = []
    for p in survivor_paths:
        with Image.open(p) as im:
            arr = np.asarray(im.convert("RGB").resize((224, 224), Image.Resampling.BILINEAR), dtype=np.float32)
        gray = 0.299 * arr[:, :, 0] + 0.587 * arr[:, :, 1] + 0.114 * arr[:, :, 2]
        # 4x4 grid local variance measures spatial detail / object density
        grid = gray.reshape(4, 56, 4, 56).std(axis=(1, 3)).mean() / 55.0
        detail = float(min(1.0, grid))
        luma = float(gray.mean() / 255.0)
        prompt_fit = 0.85
        if wants_bright:
            prompt_fit = float(min(1.0, 0.4 + luma * 0.8))
        elif wants_dark:
            prompt_fit = float(min(1.0, 0.4 + (1.0 - luma) * 0.8))
        edge_energy = float(min(1.0, (np.abs(np.diff(gray, axis=1)).mean() + np.abs(np.diff(gray, axis=0)).mean()) / 32.0))
        final = 0.45 * detail + 0.35 * edge_energy + 0.20 * prompt_fit
        scores.append(round(float(final), 4))
    return scores, "deterministic_multiscale_cpu"


def run_dual_pass_vl_funnel(
    *,
    image_items: list[tuple[Path, str]],
    target_prompt: str = "high quality clear industrial or street scene object",
    pass1_drop_ratio: float = 0.70,
    pass2_min_score: float = 0.35,
    models_dir: Path | None = None,
    use_bf16_fp16: bool = True,
) -> dict[str, Any]:
    """Dual-pass Vision-Language funnel (F111): cheap Pass-1 drop -> heavy Pass-2 encoder on survivors only."""
    siglip_meta = normalize_siglip2_prompt(target_prompt, max_tokens=64)
    n = len(image_items)
    if n == 0:
        return {
            "total_images": 0,
            "pass1_survivors": 0,
            "pass2_kept": 0,
            "gpu_compute_saved_pct": 0.0,
            "pass2_backend": "none",
            "siglip2_text_spec": siglip_meta,
            "kept": [],
            "dropped_pass1": [],
        }

    # PASS 1: Fast CPU pre-filter
    t1 = time.perf_counter()
    p1_scored: list[dict[str, Any]] = []
    for abs_p, rel in image_items:
        try:
            metrics = _compute_pass1_fast_score(abs_p)
            p1_scored.append({"abs_path": abs_p, "relative_path": rel, **metrics})
        except Exception as exc:
            p1_scored.append({"abs_path": abs_p, "relative_path": rel, "pass1_score": -1.0, "error": str(exc)})

    p1_scored.sort(key=lambda r: r["pass1_score"], reverse=True)
    keep_after_p1 = max(1, int(round(n * (1.0 - min(max(pass1_drop_ratio, 0.0), 0.95)))))
    survivors = [r for r in p1_scored[:keep_after_p1] if r["pass1_score"] >= 0.0]
    dropped_p1 = p1_scored[keep_after_p1:]
    pass1_ms = round((time.perf_counter() - t1) * 1000.0, 2)

    # PASS 2: Heavy Vision-Language encoder on survivors ONLY
    t2 = time.perf_counter()
    vl_dir = _find_local_vl_model_dir(models_dir)
    surv_paths = [r["abs_path"] for r in survivors]
    if vl_dir is not None and importlib.util.find_spec("torch") and importlib.util.find_spec("transformers"):
        try:
            p2_scores, p2_backend = _score_pass2_neural_hf(surv_paths, target_prompt, vl_dir, use_bf16_fp16=use_bf16_fp16)
        except Exception:
            p2_scores, p2_backend = _score_pass2_cpu_semantic(surv_paths, target_prompt)
    else:
        p2_scores, p2_backend = _score_pass2_cpu_semantic(surv_paths, target_prompt)
    pass2_ms = round((time.perf_counter() - t2) * 1000.0, 2)

    kept: list[dict[str, Any]] = []
    dropped_p2: list[dict[str, Any]] = []
    for rec, s2 in zip(survivors, p2_scores, strict=True):
        clean_rec = {k: v for k, v in rec.items() if k != "abs_path"}
        clean_rec["pass2_score"] = s2
        if s2 >= pass2_min_score:
            kept.append(clean_rec)
        else:
            dropped_p2.append(clean_rec)
    kept.sort(key=lambda r: r["pass2_score"], reverse=True)

    gpu_saved_pct = round(((n - len(survivors)) / n) * 100.0, 2) if n else 0.0
    return {
        "total_images": n,
        "pass1_survivors": len(survivors),
        "pass1_dropped": len(dropped_p1),
        "pass2_kept": len(kept),
        "pass2_dropped": len(dropped_p2),
        "gpu_compute_saved_pct": gpu_saved_pct,
        "pass1_elapsed_ms": pass1_ms,
        "pass2_elapsed_ms": pass2_ms,
        "pass2_backend": p2_backend,
        "siglip2_text_spec": siglip_meta,
        "kept": kept[:200],
        "dropped_pass1": [{k: v for k, v in r.items() if k != "abs_path"} for r in dropped_p1[:50]],
    }


# ==========================================================================
# F113: Local Synthetic Dense Recaptioning & Text/Watermark Overlay Detection
# ==========================================================================
def _detect_text_overlay_and_describe_local(img_path: Path) -> dict[str, Any]:
    """Deterministic zero-API local visual descriptor + high-contrast text/watermark overlay detector."""
    with Image.open(img_path) as im:
        w, h = im.size
        rgb = np.asarray(im.convert("RGB").resize((256, 256), Image.Resampling.BILINEAR), dtype=np.uint8)

    gray = (0.299 * rgb[:, :, 0] + 0.587 * rgb[:, :, 1] + 0.114 * rgb[:, :, 2]).astype(np.float32)
    mean_luma = float(gray.mean())
    lighting = "dark" if mean_luma < 65 else ("dim" if mean_luma < 115 else ("bright" if mean_luma > 185 else "balanced"))
    aspect = w / max(h, 1)
    framing = "widescreen" if aspect > 1.55 else ("portrait" if aspect < 0.85 else "standard")

    # Dominant palette hint
    r_m, g_m, b_m = float(rgb[:, :, 0].mean()), float(rgb[:, :, 1].mean()), float(rgb[:, :, 2].mean())
    if r_m > g_m + 18 and r_m > b_m + 18:
        tone = "warm-reddish"
    elif b_m > r_m + 18 and b_m > g_m + 12:
        tone = "cool-blue"
    elif g_m > r_m + 15 and g_m > b_m + 15:
        tone = "natural-green"
    else:
        tone = "neutral-toned"

    # Horizontal high-frequency stroke density in top/bottom 18% bands & corners (text/watermark proxy)
    dx = np.abs(np.diff(gray, axis=1))
    strong_strokes = (dx > 38.0).astype(np.float32)
    top_band = float(strong_strokes[:46, :].mean())
    bot_band = float(strong_strokes[-46:, :].mean())
    center_band = float(strong_strokes[80:176, 48:208].mean())
    corner_max = max(
        float(strong_strokes[:42, :72].mean()),
        float(strong_strokes[:42, -72:].mean()),
        float(strong_strokes[-42:, :72].mean()),
        float(strong_strokes[-42:, -72:].mean()),
    )
    overlay_ratio = round(max(top_band, bot_band, corner_max), 4)
    has_text_overlay = bool(overlay_ratio >= 0.085 and overlay_ratio > center_band * 1.35)
    possible_watermark = bool(corner_max >= 0.095)

    short_caption = f"{lighting} {framing} {tone} scene ({w}x{h})"
    dense_caption = (
        f"A {lighting}, {tone} {framing} image captured at {w}x{h} resolution. "
        + ("High-contrast text or watermark strokes detected near frame margins." if has_text_overlay else "Clean frame margins without prominent text overlays.")
    )
    return {
        "short_caption": short_caption,
        "dense_caption": dense_caption,
        "spatial_tags": [lighting, framing, tone],
        "has_text_overlay": has_text_overlay,
        "possible_watermark": possible_watermark,
        "text_overlay_score": overlay_ratio,
        "engine": "local_deterministic_vision_ocr",
    }


def run_local_vlm_recaption_and_ocr(
    *,
    image_items: list[tuple[Path, str]],
    output_dir: Path | None = None,
    vlm_endpoint_url: str | None = None,
    vlm_model_name: str = "Qwen/Qwen2.5-VL-7B-Instruct",
    prompt: str = "Provide JSON with keys short_caption, dense_caption, detected_text, and possible_watermark (bool).",
    timeout_s: float = 20.0,
) -> dict[str, Any]:
    """Local-only dense recaptioning + OCR/watermark detection via local vLLM/SGLang or offline fallback (F113)."""
    t0 = time.perf_counter()
    results: list[dict[str, Any]] = []
    vlm_hits = 0
    fallback_hits = 0

    use_local_vlm = bool(vlm_endpoint_url and vlm_endpoint_url.strip())
    if use_local_vlm:
        import httpx

        endpoint = vlm_endpoint_url.strip().rstrip("/")  # type: ignore[union-attr]
        parsed = urlparse(endpoint)
        if parsed.scheme not in {"http", "https"}:
            raise ValueError("vlm_endpoint_url must be http:// or https://")

        with httpx.Client(timeout=timeout_s) as client:
            for abs_p, rel in image_items:
                local_meta = _detect_text_overlay_and_describe_local(abs_p)
                try:
                    b64 = base64.b64encode(abs_p.read_bytes()).decode("ascii")
                    mime = "image/png" if abs_p.suffix.lower() == ".png" else "image/jpeg"
                    resp = client.post(
                        endpoint,
                        json={
                            "model": vlm_model_name,
                            "messages": [
                                {
                                    "role": "user",
                                    "content": [
                                        {"type": "text", "text": prompt},
                                        {"type": "image_url", "image_url": {"url": f"data:{mime};base64,{b64}"}},
                                    ],
                                }
                            ],
                            "max_tokens": 256,
                            "temperature": 0.1,
                        },
                    )
                    resp.raise_for_status()
                    content = resp.json()["choices"][0]["message"]["content"]
                    vlm_hits += 1
                    results.append(
                        {
                            "relative_path": rel,
                            "short_caption": str(content)[:160],
                            "dense_caption": str(content),
                            "spatial_tags": local_meta["spatial_tags"],
                            "has_text_overlay": local_meta["has_text_overlay"],
                            "possible_watermark": local_meta["possible_watermark"],
                            "text_overlay_score": local_meta["text_overlay_score"],
                            "engine": f"local_vlm:{vlm_model_name}",
                        }
                    )
                except Exception as exc:
                    fallback_hits += 1
                    results.append({"relative_path": rel, **local_meta, "vlm_fallback_reason": str(exc)})
    else:
        for abs_p, rel in image_items:
            fallback_hits += 1
            results.append({"relative_path": rel, **_detect_text_overlay_and_describe_local(abs_p)})

    jsonl_path: str | None = None
    if output_dir is not None:
        out = output_dir.resolve()
        out.mkdir(parents=True, exist_ok=True)
        jp = out / "recaptions_ocr.jsonl"
        jp.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in results) + ("\n" if results else ""), encoding="utf-8")
        jsonl_path = str(jp)

    elapsed = max(round(time.perf_counter() - t0, 4), 0.0001)
    watermarks_flagged = sum(1 for r in results if r.get("possible_watermark"))
    text_overlays_flagged = sum(1 for r in results if r.get("has_text_overlay"))

    return {
        "processed_count": len(results),
        "vlm_server_hits": vlm_hits,
        "local_fallback_hits": fallback_hits,
        "watermarks_flagged": watermarks_flagged,
        "text_overlays_flagged": text_overlays_flagged,
        "images_per_second": round(len(results) / elapsed, 2),
        "elapsed_seconds": elapsed,
        "jsonl_path": jsonl_path,
        "items": results[:100],
    }
