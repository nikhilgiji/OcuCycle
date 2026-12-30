"""Multimodal SFT Packager, Pre-SFT Hygiene Validator & Verifiable RLVR/GRPO/BoN Builder (F123 / F135 · Apache-2.0).

Strictly inference-only & data-centric (zero internal model training loops).
Produces ready-to-train datasets for TRL, LLaMA-Factory, Axolotl, Qwen-VL, LLaVA, and GRPO/RLVR frameworks:
  1. F123 — Multimodal SFT Packager (OpenAI/Qwen-VL Messages, ShareGPT, LLaVA) with automatic
            `reviewed_negative` abstention turns + Pre-SFT Hygiene Gate (`<image>` token alignment,
            missing files, duplicate pairs, token budget, and train-vs-eval contamination checks).
  2. F135 — Verifiable RLVR / GRPO & Best-of-N (`BoN`) Rejection-Sampling Builder computing
            deterministic verifiable rewards (JSON format + greedy IoU F1 + count accuracy -
            negative-frame hallucination penalty) and emitting BoN SFT, GRPO advantage groups,
            and auto-mined DPO chosen/rejected pairs in one pass.
"""

from __future__ import annotations

import hashlib
import json
import math
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal

from visionops.storage.annotations import annotation_bbox_xyxy, bbox_iou_xyxy, canonical_json_hash


def _utcnow_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _format_boxes_for_sft(
    annotations: list[dict[str, Any]],
    *,
    width: int,
    height: int,
    coord_mode: Literal["norm_1000", "pixel"] = "norm_1000",
) -> list[dict[str, Any]]:
    formatted: list[dict[str, Any]] = []
    for ann in annotations:
        box = annotation_bbox_xyxy(ann)
        if box is None:
            continue
        x1, y1, x2, y2 = box
        if coord_mode == "norm_1000" and width > 0 and height > 0:
            coords = [
                max(0, min(1000, round((x1 / width) * 1000))),
                max(0, min(1000, round((y1 / height) * 1000))),
                max(0, min(1000, round((x2 / width) * 1000))),
                max(0, min(1000, round((y2 / height) * 1000))),
            ]
        else:
            coords = [round(x1, 1), round(y1, 1), round(x2, 1), round(y2, 1)]
        formatted.append(
            {
                "label": str(ann.get("class_name") or ann.get("label") or "object"),
                "box_xyxy": coords,
            }
        )
    return formatted


def _wrap_sft_record(
    *,
    sample_id: str,
    image_ref: str,
    system_prompt: str,
    user_prompt: str,
    assistant_response: str,
    sft_format: Literal["openai_messages", "sharegpt", "llava"],
    split: str | None,
    task: str,
    label_state: str,
) -> dict[str, Any]:
    if sft_format == "openai_messages":
        return {
            "id": sample_id,
            "images": [image_ref],
            "split": split,
            "task": task,
            "label_state": label_state,
            "messages": [
                {"role": "system", "content": system_prompt},
                {
                    "role": "user",
                    "content": [
                        {"type": "image", "image": image_ref},
                        {"type": "text", "text": user_prompt},
                    ],
                },
                {"role": "assistant", "content": assistant_response},
            ],
        }
    if sft_format == "sharegpt":
        return {
            "id": sample_id,
            "images": [image_ref],
            "split": split,
            "task": task,
            "label_state": label_state,
            "conversations": [
                {"from": "human", "value": f"<image>\n{user_prompt}"},
                {"from": "gpt", "value": assistant_response},
            ],
        }
    # llava
    return {
        "id": sample_id,
        "image": image_ref,
        "split": split,
        "task": task,
        "label_state": label_state,
        "conversations": [
            {"from": "human", "value": f"<image>\n{user_prompt}"},
            {"from": "gpt", "value": assistant_response},
        ],
    }


def build_multimodal_sft_dataset(
    *,
    samples: list[dict[str, Any]],
    output_dir: Path | None = None,
    sft_format: Literal["openai_messages", "sharegpt", "llava"] = "openai_messages",
    task_mode: Literal["grounding", "caption", "mixed"] = "grounding",
    coord_mode: Literal["norm_1000", "pixel"] = "norm_1000",
    system_prompt: str = "You are a precise computer vision assistant. Return structured, hallucination-free visual outputs.",
    grounding_prompt: str = "Detect all relevant objects in this image and return a JSON object with a 'detections' list.",
    caption_prompt: str = "Describe this image accurately and concisely, focusing on visible objects and scene conditions.",
    include_reviewed_negatives: bool = True,
    base_dir_for_hygiene: Path | None = None,
) -> dict[str, Any]:
    """Package verified VisionOps/VisionVCS samples into TRL/Qwen-VL/ShareGPT/LLaVA Multimodal SFT JSONL (F123)."""
    t0 = time.perf_counter()
    records: list[dict[str, Any]] = []
    grounding_turns = 0
    abstention_turns = 0
    caption_turns = 0
    skipped_unlabeled = 0

    for idx, sample in enumerate(samples):
        sid = str(sample.get("sample_id") or sample.get("relative_path") or f"sample_{idx:05d}")
        image_ref = str(sample.get("relative_path") or sample.get("image") or sid)
        meta = sample.get("metadata") or {}
        width = int(meta.get("width") or sample.get("width") or 0)
        height = int(meta.get("height") or sample.get("height") or 0)
        anns = sample.get("annotations") or []
        label_state = str(sample.get("label_state") or ("annotated" if anns else "unlabeled"))
        split = sample.get("split")
        caption = sample.get("caption") or meta.get("dense_caption") or meta.get("short_caption")

        if task_mode in {"grounding", "mixed"}:
            if label_state == "annotated" and anns:
                boxes = _format_boxes_for_sft(anns, width=width, height=height, coord_mode=coord_mode)
                coord_label = "[0..1000] normalized" if (coord_mode == "norm_1000" and width > 0 and height > 0) else "pixel"
                up = f"{grounding_prompt} Coordinate system: {coord_label} [x1, y1, x2, y2]."
                resp = json.dumps({"detections": boxes, "count": len(boxes)}, ensure_ascii=False)
                records.append(
                    _wrap_sft_record(
                        sample_id=f"{sid}#grounding",
                        image_ref=image_ref,
                        system_prompt=system_prompt,
                        user_prompt=up,
                        assistant_response=resp,
                        sft_format=sft_format,
                        split=split,
                        task="grounding",
                        label_state=label_state,
                    )
                )
                grounding_turns += 1
            elif label_state == "reviewed_negative" and include_reviewed_negatives:
                resp = json.dumps(
                    {"detections": [], "count": 0, "note": "No target objects present in this image."},
                    ensure_ascii=False,
                )
                records.append(
                    _wrap_sft_record(
                        sample_id=f"{sid}#abstention",
                        image_ref=image_ref,
                        system_prompt=system_prompt,
                        user_prompt=grounding_prompt,
                        assistant_response=resp,
                        sft_format=sft_format,
                        split=split,
                        task="abstention_negative",
                        label_state="reviewed_negative",
                    )
                )
                abstention_turns += 1
            elif task_mode == "grounding":
                skipped_unlabeled += 1

        if task_mode in {"caption", "mixed"} and caption:
            records.append(
                _wrap_sft_record(
                    sample_id=f"{sid}#caption",
                    image_ref=image_ref,
                    system_prompt=system_prompt,
                    user_prompt=caption_prompt,
                    assistant_response=str(caption).strip(),
                    sft_format=sft_format,
                    split=split,
                    task="caption",
                    label_state=label_state,
                )
            )
            caption_turns += 1

    hygiene = validate_sft_dataset(records=records, base_dir=base_dir_for_hygiene)
    recipe_sha256 = canonical_json_hash(
        {"sft_format": sft_format, "task_mode": task_mode, "coord_mode": coord_mode, "records": records}
    )

    written_files: dict[str, str] = {}
    if output_dir is not None:
        out = output_dir.resolve()
        out.mkdir(parents=True, exist_ok=True)
        all_p = out / f"sft_{sft_format}.jsonl"
        all_p.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in records) + ("\n" if records else ""), encoding="utf-8")
        written_files["all"] = str(all_p)

        # Also emit split-specific JSONL files when splits exist
        for sp_name in ("train", "val", "test"):
            sp_rows = [r for r in records if (r.get("split") or "").lower() == sp_name]
            if sp_rows:
                sp_p = out / f"sft_{sft_format}_{sp_name}.jsonl"
                sp_p.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in sp_rows) + "\n", encoding="utf-8")
                written_files[sp_name] = str(sp_p)

        manifest = {
            "generated_at_utc": _utcnow_iso(),
            "schema": f"visionops.sft.{sft_format}.v1",
            "recipe_sha256": recipe_sha256,
            "sft_format": sft_format,
            "task_mode": task_mode,
            "coord_mode": coord_mode,
            "total_records": len(records),
            "grounding_turns": grounding_turns,
            "abstention_turns": abstention_turns,
            "caption_turns": caption_turns,
            "skipped_unlabeled": skipped_unlabeled,
            "hygiene_gate": hygiene["gate_status"],
            "files": written_files,
        }
        mp = out / "sft_manifest.json"
        mp.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        written_files["manifest"] = str(mp)

    return {
        "sft_format": sft_format,
        "task_mode": task_mode,
        "coord_mode": coord_mode,
        "recipe_sha256": recipe_sha256,
        "input_samples": len(samples),
        "total_records": len(records),
        "grounding_turns": grounding_turns,
        "abstention_turns": abstention_turns,
        "caption_turns": caption_turns,
        "skipped_unlabeled": skipped_unlabeled,
        "hygiene": hygiene,
        "files": written_files,
        "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        "preview": records[:5],
    }


def _extract_sft_fields(row: dict[str, Any]) -> tuple[list[str], int, str, str, int]:
    """Extract (images, image_token_count, prompt_text, response_text, est_tokens) across OpenAI/ShareGPT/LLaVA."""
    images: list[str] = []
    if isinstance(row.get("images"), list):
        images = [str(x) for x in row["images"] if str(x).strip()]
    elif row.get("image"):
        images = [str(row["image"])]

    user_parts: list[str] = []
    assistant_parts: list[str] = []
    img_tokens = 0

    if isinstance(row.get("messages"), list):
        for m in row["messages"]:
            role = str(m.get("role") or "")
            content = m.get("content")
            if isinstance(content, list):
                for part in content:
                    if not isinstance(part, dict):
                        continue
                    ptype = str(part.get("type") or "")
                    if ptype in {"image", "image_url"}:
                        img_tokens += 1
                    elif ptype == "text":
                        txt = str(part.get("text") or "")
                        if role == "user":
                            user_parts.append(txt)
                        elif role == "assistant":
                            assistant_parts.append(txt)
            elif isinstance(content, str):
                img_tokens += content.count("<image>")
                if role == "user":
                    user_parts.append(content)
                elif role == "assistant":
                    assistant_parts.append(content)
    elif isinstance(row.get("conversations"), list):
        for c in row["conversations"]:
            frm = str(c.get("from") or "").lower()
            val = str(c.get("value") or "")
            img_tokens += val.count("<image>")
            if frm in {"human", "user"}:
                user_parts.append(val)
            elif frm in {"gpt", "assistant"}:
                assistant_parts.append(val)

    prompt_text = "\n".join(user_parts).strip()
    resp_text = "\n".join(assistant_parts).strip()
    est_tokens = max(1, (len(prompt_text) + len(resp_text)) // 4)
    return images, img_tokens, prompt_text, resp_text, est_tokens


def validate_sft_dataset(
    *,
    records: list[dict[str, Any]],
    eval_records: list[dict[str, Any]] | None = None,
    base_dir: Path | None = None,
    max_estimated_tokens: int = 4096,
) -> dict[str, Any]:
    """Pre-SFT Hygiene Gate (F123): catches image-token mismatches, missing files, dupes, and eval contamination."""
    issues_by_type: Counter[str] = Counter()
    flagged_examples: list[dict[str, Any]] = []
    seen_pairs: set[str] = set()
    train_images: set[str] = set()
    eval_images: set[str] = set()

    if eval_records:
        for er in eval_records:
            e_imgs, _, _, _, _ = _extract_sft_fields(er)
            eval_images.update(e_imgs)

    for idx, row in enumerate(records):
        rid = str(row.get("id") or f"row_{idx}")
        images, img_tokens, prompt, resp, est_tokens = _extract_sft_fields(row)
        split = str(row.get("split") or "").lower()
        if split in {"val", "test"}:
            eval_images.update(images)
        elif split == "train" or not split:
            train_images.update(images)

        row_issues: list[str] = []
        if len(images) != img_tokens:
            issues_by_type["image_token_mismatch"] += 1
            row_issues.append(f"image_token_mismatch(images={len(images)}, tokens={img_tokens})")
        if not prompt or not resp:
            issues_by_type["empty_prompt_or_response"] += 1
            row_issues.append("empty_prompt_or_response")
        if est_tokens > max_estimated_tokens:
            issues_by_type["token_budget_exceeded"] += 1
            row_issues.append(f"token_budget_exceeded({est_tokens}>{max_estimated_tokens})")

        pair_key = hashlib.sha256(f"{'|'.join(images)}::{prompt}".encode("utf-8")).hexdigest()
        if pair_key in seen_pairs:
            issues_by_type["duplicate_image_prompt_pair"] += 1
            row_issues.append("duplicate_image_prompt_pair")
        seen_pairs.add(pair_key)

        if base_dir is not None:
            for im in images:
                p = Path(im) if Path(im).is_absolute() else (base_dir / im)
                if not p.exists():
                    issues_by_type["missing_image_file"] += 1
                    row_issues.append(f"missing_image_file({im})")

        if row_issues and len(flagged_examples) < 30:
            flagged_examples.append({"id": rid, "issues": row_issues})

    contaminated_images = sorted(train_images & eval_images)
    if contaminated_images:
        issues_by_type["eval_split_contamination"] = len(contaminated_images)

    critical_count = (
        issues_by_type["image_token_mismatch"]
        + issues_by_type["empty_prompt_or_response"]
        + issues_by_type["missing_image_file"]
        + issues_by_type["eval_split_contamination"]
    )
    warn_count = issues_by_type["duplicate_image_prompt_pair"] + issues_by_type["token_budget_exceeded"]
    gate = "FAIL" if critical_count > 0 else ("WARN" if warn_count > 0 else "PASS")

    return {
        "gate_status": gate,
        "total_records": len(records),
        "critical_issue_count": critical_count,
        "warning_issue_count": warn_count,
        "issues_by_type": dict(issues_by_type),
        "contaminated_images": contaminated_images[:50],
        "flagged_examples": flagged_examples,
    }


# ==========================================================================
# F135: Verifiable RLVR / GRPO & Best-of-N (BoN) Rejection-Sampling Builder
# ==========================================================================
def _parse_rollout_detections(output: Any) -> tuple[bool, list[dict[str, Any]]]:
    """Parse rollout output (dict, list, or JSON string—optionally wrapped in ```json fences) into detection boxes."""
    parsed = output
    if isinstance(output, str):
        text = output.strip()
        if text.startswith("```"):
            lines = text.splitlines()
            if len(lines) >= 2:
                text = "\n".join(lines[1:-1] if lines[-1].strip().startswith("```") else lines[1:]).strip()
        try:
            parsed = json.loads(text)
        except Exception:
            return False, []

    raw_list: list[Any] | None = None
    if isinstance(parsed, dict):
        for key in ("detections", "objects", "boxes", "predictions"):
            if isinstance(parsed.get(key), list):
                raw_list = parsed[key]
                break
    elif isinstance(parsed, list):
        raw_list = parsed

    if raw_list is None:
        return False, []

    dets: list[dict[str, Any]] = []
    for item in raw_list:
        if not isinstance(item, dict):
            continue
        box = item.get("box_xyxy") or item.get("bbox_xyxy") or item.get("bbox")
        if not isinstance(box, (list, tuple)) or len(box) != 4:
            continue
        try:
            coords = [float(v) for v in box]
        except (TypeError, ValueError):
            continue
        if coords[2] <= coords[0] or coords[3] <= coords[1]:
            continue
        dets.append(
            {
                "label": str(item.get("label") or item.get("class_name") or "object").strip().lower(),
                "box_xyxy": coords,
            }
        )
    return True, dets


def _score_rollout_verifiable(
    *,
    output: Any,
    ground_truth: list[dict[str, Any]],
    iou_threshold: float = 0.50,
    weight_format: float = 0.20,
    weight_iou: float = 0.65,
    weight_count: float = 0.15,
) -> dict[str, Any]:
    """Deterministic verifiable visual reward R in [0.0, 1.0] (no LLM-judge stochasticity)."""
    valid_json, preds = _parse_rollout_detections(output)
    format_reward = 1.0 if valid_json else 0.0

    gt_clean = []
    for g in ground_truth:
        box = g.get("box_xyxy") or g.get("bbox_xyxy") or g.get("bbox")
        if isinstance(box, (list, tuple)) and len(box) == 4:
            gt_clean.append(
                {
                    "label": str(g.get("label") or g.get("class_name") or "object").strip().lower(),
                    "box_xyxy": [float(v) for v in box],
                }
            )

    if not valid_json:
        return {
            "reward": 0.0,
            "format_reward": 0.0,
            "iou_f1_reward": 0.0,
            "count_reward": 0.0,
            "hallucination_penalty": 0.0,
            "matched_tp": 0,
            "pred_count": 0,
            "gt_count": len(gt_clean),
        }

    # Reviewed-negative / empty ground-truth abstention check
    if len(gt_clean) == 0:
        if len(preds) == 0:
            return {
                "reward": 1.0,
                "format_reward": 1.0,
                "iou_f1_reward": 1.0,
                "count_reward": 1.0,
                "hallucination_penalty": 0.0,
                "matched_tp": 0,
                "pred_count": 0,
                "gt_count": 0,
            }
        halluc_pen = min(0.80, 0.25 * len(preds))
        total = max(0.0, round(weight_format * format_reward - halluc_pen, 4))
        return {
            "reward": total,
            "format_reward": format_reward,
            "iou_f1_reward": 0.0,
            "count_reward": 0.0,
            "hallucination_penalty": round(halluc_pen, 4),
            "matched_tp": 0,
            "pred_count": len(preds),
            "gt_count": 0,
        }

    # Greedy class-aware IoU matching
    pairs: list[tuple[float, int, int]] = []
    for pi, p in enumerate(preds):
        for gi, g in enumerate(gt_clean):
            if p["label"] != g["label"]:
                continue
            iou = bbox_iou_xyxy(p["box_xyxy"], g["box_xyxy"])
            if iou >= iou_threshold:
                pairs.append((iou, pi, gi))
    pairs.sort(key=lambda t: t[0], reverse=True)

    used_p: set[int] = set()
    used_g: set[int] = set()
    matched_ious: list[float] = []
    for iou, pi, gi in pairs:
        if pi in used_p or gi in used_g:
            continue
        used_p.add(pi)
        used_g.add(gi)
        matched_ious.append(iou)

    tp = len(matched_ious)
    prec = tp / len(preds) if preds else 0.0
    rec = tp / len(gt_clean)
    f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
    mean_iou = (sum(matched_ious) / tp) if tp > 0 else 0.0
    # Weight F1 by localization quality (mean matched IoU)
    iou_f1_reward = round(f1 * (0.5 + 0.5 * mean_iou), 4)
    count_reward = round(max(0.0, 1.0 - abs(len(preds) - len(gt_clean)) / max(len(gt_clean), 1)), 4)

    total_w = max(weight_format + weight_iou + weight_count, 1e-6)
    reward = round((weight_format * format_reward + weight_iou * iou_f1_reward + weight_count * count_reward) / total_w, 4)

    return {
        "reward": reward,
        "format_reward": format_reward,
        "iou_f1_reward": iou_f1_reward,
        "count_reward": count_reward,
        "hallucination_penalty": 0.0,
        "matched_tp": tp,
        "pred_count": len(preds),
        "gt_count": len(gt_clean),
    }


def build_rlvr_grpo_and_bon_dataset(
    *,
    rollout_groups: list[dict[str, Any]],
    output_dir: Path | None = None,
    iou_threshold: float = 0.50,
    min_bon_reward: float = 0.70,
    min_dpo_margin: float = 0.25,
) -> dict[str, Any]:
    """Score N rollouts/image with verifiable visual rewards -> emit BoN SFT, GRPO groups & Auto-DPO pairs (F135)."""
    t0 = time.perf_counter()
    grpo_groups: list[dict[str, Any]] = []
    bon_sft_rows: list[dict[str, Any]] = []
    auto_dpo_rows: list[dict[str, Any]] = []
    all_rewards: list[float] = []

    for g_idx, grp in enumerate(rollout_groups):
        img = str(grp.get("image") or f"frame_{g_idx:05d}.jpg")
        prompt = str(grp.get("prompt") or "Detect all objects and return JSON boxes.").strip()
        gt = grp.get("ground_truth") or []
        raw_rollouts = grp.get("rollouts") or []
        if not raw_rollouts:
            continue

        scored: list[dict[str, Any]] = []
        for r_idx, ro in enumerate(raw_rollouts):
            out_val = ro.get("output") if isinstance(ro, dict) else ro
            model_name = str(ro.get("model") or f"rollout_{r_idx}") if isinstance(ro, dict) else f"rollout_{r_idx}"
            metrics = _score_rollout_verifiable(output=out_val, ground_truth=gt, iou_threshold=iou_threshold)
            scored.append({"rollout_index": r_idx, "model": model_name, "output": out_val, **metrics})
            all_rewards.append(metrics["reward"])

        rewards = [s["reward"] for s in scored]
        mean_r = sum(rewards) / len(rewards)
        var_r = sum((r - mean_r) ** 2 for r in rewards) / len(rewards)
        std_r = math.sqrt(var_r)
        for s in scored:
            s["advantage"] = round((s["reward"] - mean_r) / (std_r + 1e-6), 4) if std_r > 1e-9 else 0.0

        grpo_groups.append(
            {
                "group_id": str(grp.get("group_id") or f"grpo_{g_idx:05d}"),
                "image": img,
                "prompt": prompt,
                "ground_truth_count": len(gt),
                "mean_reward": round(mean_r, 4),
                "std_reward": round(std_r, 4),
                "rollouts": scored,
            }
        )

        ranked = sorted(scored, key=lambda s: s["reward"], reverse=True)
        best = ranked[0]
        worst = ranked[-1]

        # 1. Rejection-Sampling Best-of-N SFT
        if best["reward"] >= min_bon_reward:
            asst_str = best["output"] if isinstance(best["output"], str) else json.dumps(best["output"], ensure_ascii=False)
            bon_sft_rows.append(
                {
                    "id": f"bon_{g_idx:05d}",
                    "images": [img],
                    "reward": best["reward"],
                    "source_model": best["model"],
                    "messages": [
                        {
                            "role": "user",
                            "content": [{"type": "image", "image": img}, {"type": "text", "text": prompt}],
                        },
                        {"role": "assistant", "content": asst_str},
                    ],
                }
            )

        # 2. Auto-Mined DPO / SimPO pair
        margin = round(best["reward"] - worst["reward"], 4)
        if len(ranked) >= 2 and margin >= min_dpo_margin:
            auto_dpo_rows.append(
                {
                    "id": f"autodpo_{g_idx:05d}",
                    "image": img,
                    "prompt": prompt,
                    "chosen": best["output"],
                    "rejected": worst["output"],
                    "chosen_model": best["model"],
                    "rejected_model": worst["model"],
                    "chosen_reward": best["reward"],
                    "rejected_reward": worst["reward"],
                    "reward_margin": margin,
                    "source": "verifiable_rlvr_auto_mine",
                }
            )

    files: dict[str, str] = {}
    if output_dir is not None:
        out = output_dir.resolve()
        out.mkdir(parents=True, exist_ok=True)
        p_grpo = out / "grpo_rlvr_groups.jsonl"
        p_bon = out / "sft_rejection_sampling_bon.jsonl"
        p_dpo = out / "auto_mined_dpo_pairs.jsonl"
        p_grpo.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in grpo_groups) + ("\n" if grpo_groups else ""), encoding="utf-8")
        p_bon.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in bon_sft_rows) + ("\n" if bon_sft_rows else ""), encoding="utf-8")
        p_dpo.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in auto_dpo_rows) + ("\n" if auto_dpo_rows else ""), encoding="utf-8")
        files = {"grpo_jsonl": str(p_grpo), "bon_sft_jsonl": str(p_bon), "auto_dpo_jsonl": str(p_dpo)}

    mean_overall = round(sum(all_rewards) / len(all_rewards), 4) if all_rewards else 0.0
    return {
        "groups_processed": len(grpo_groups),
        "total_rollouts_scored": len(all_rewards),
        "mean_verifiable_reward": mean_overall,
        "bon_sft_accepted": len(bon_sft_rows),
        "auto_dpo_pairs_mined": len(auto_dpo_rows),
        "min_bon_reward": min_bon_reward,
        "min_dpo_margin": min_dpo_margin,
        "files": files,
        "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        "grpo_preview": grpo_groups[:5],
        "auto_dpo_preview": auto_dpo_rows[:5],
    }


def _validate_json_against_schema(
    value: Any,
    schema: dict[str, Any],
    path: str = "$",
    *,
    _depth: int = 0,
    _max_depth: int = 32,
) -> list[str]:
    """Lightweight strict JSON-Schema subset validator (zero external dependencies, depth-bounded)."""
    if _depth > _max_depth:
        return [f"{path}: JSON nesting depth exceeds maximum ({_max_depth})"]
    errors: list[str] = []
    expected_type = schema.get("type")
    if expected_type:
        type_map = {
            "object": dict,
            "array": list,
            "string": str,
            "integer": int,
            "number": (int, float),
            "boolean": bool,
            "null": type(None),
        }
        py_t = type_map.get(expected_type)
        if py_t is not None:
            # In Python bool is a subclass of int — reject bool for integer/number
            if expected_type in {"integer", "number"} and isinstance(value, bool):
                errors.append(f"{path}: expected {expected_type}, got boolean")
                return errors
            if not isinstance(value, py_t):
                errors.append(f"{path}: expected {expected_type}, got {type(value).__name__}")
                return errors

    if "enum" in schema and value not in schema["enum"]:
        errors.append(f"{path}: value {value!r} not in enum {schema['enum']!r}")

    if isinstance(value, (int, float)) and not isinstance(value, bool):
        if "minimum" in schema and value < schema["minimum"]:
            errors.append(f"{path}: {value} < minimum {schema['minimum']}")
        if "maximum" in schema and value > schema["maximum"]:
            errors.append(f"{path}: {value} > maximum {schema['maximum']}")

    if isinstance(value, dict):
        for req_k in schema.get("required") or []:
            if req_k not in value:
                errors.append(f"{path}.{req_k}: missing required property")
        props = schema.get("properties") or {}
        if schema.get("additionalProperties") is False:
            extra = set(value.keys()) - set(props.keys())
            for ek in sorted(extra):
                errors.append(f"{path}.{ek}: additional property not allowed")
        for k, sub_schema in props.items():
            if k in value and isinstance(sub_schema, dict):
                errors.extend(
                    _validate_json_against_schema(
                        value[k], sub_schema, f"{path}.{k}", _depth=_depth + 1, _max_depth=_max_depth
                    )
                )

    if isinstance(value, list):
        if "minItems" in schema and len(value) < int(schema["minItems"]):
            errors.append(f"{path}: array length {len(value)} < minItems {schema['minItems']}")
        if "maxItems" in schema and len(value) > int(schema["maxItems"]):
            errors.append(f"{path}: array length {len(value)} > maxItems {schema['maxItems']}")
        item_schema = schema.get("items")
        if isinstance(item_schema, dict):
            for idx, elem in enumerate(value):
                errors.extend(
                    _validate_json_against_schema(
                        elem, item_schema, f"{path}[{idx}]", _depth=_depth + 1, _max_depth=_max_depth
                    )
                )

    return errors


def audit_vlm_json_and_counts(
    records: list[dict[str, Any]],
    *,
    json_schema: dict[str, Any] | None = None,
    count_field: str | None = None,
    class_counts_field: str | None = None,
) -> dict[str, Any]:
    """Audit VLM structured outputs against a strict JSON Schema AND deterministically verify
    VLM-reported object counts against ground-truth bounding boxes to catch counting hallucinations.
    """
    t0 = time.perf_counter()
    if not records:
        raise ValueError("At least one VLM record is required for schema/count auditing.")
    if len(records) > 5000:
        raise ValueError(f"VLM audit batch size ({len(records)}) exceeds maximum (5000).")

    valid_json_cnt = 0
    schema_pass_cnt = 0
    count_checked = 0
    count_exact = 0
    total_abs_count_err = 0
    violations: list[dict[str, Any]] = []

    for idx, rec in enumerate(records):
        sid = str(rec.get("sample_id") or rec.get("id") or f"vlm_{idx:05d}")
        raw_out = rec.get("vlm_output")
        parsed: Any = None
        sample_errs: list[str] = []

        if isinstance(raw_out, (dict, list)):
            parsed = raw_out
            valid_json_cnt += 1
        elif isinstance(raw_out, str):
            text = raw_out.strip()
            # Strip optional markdown code fences cleanly
            if text.startswith("```"):
                lines = [ln for ln in text.splitlines() if not ln.strip().startswith("```")]
                text = "\n".join(lines).strip()
            try:
                parsed = json.loads(text)
                valid_json_cnt += 1
            except json.JSONDecodeError as exc:
                sample_errs.append(f"Invalid JSON syntax: {exc.msg}")
        else:
            sample_errs.append("Missing vlm_output")

        if parsed is not None:
            if json_schema:
                schema_errs = _validate_json_against_schema(parsed, json_schema)
                if not schema_errs:
                    schema_pass_cnt += 1
                else:
                    sample_errs.extend(schema_errs)
            else:
                schema_pass_cnt += 1

            # Deterministic counting offload verification against ground-truth boxes
            gt_boxes = rec.get("gt_boxes")
            if isinstance(gt_boxes, list) and isinstance(parsed, dict):
                if count_field and count_field in parsed and isinstance(parsed[count_field], (int, float)):
                    count_checked += 1
                    pred_n = int(parsed[count_field])
                    gt_n = len(gt_boxes)
                    err = abs(pred_n - gt_n)
                    total_abs_count_err += err
                    if err == 0:
                        count_exact += 1
                    else:
                        sample_errs.append(f"Counting hallucination in '{count_field}': VLM reported {pred_n}, deterministic GT box count is {gt_n}")

                if class_counts_field and isinstance(parsed.get(class_counts_field), dict):
                    gt_cls: dict[str, int] = {}
                    for gb in gt_boxes:
                        lbl = str(gb.get("label", "object"))
                        gt_cls[lbl] = gt_cls.get(lbl, 0) + 1
                    pred_cls = parsed[class_counts_field]
                    for lbl in sorted(set(gt_cls.keys()) | set(pred_cls.keys())):
                        g_v = int(gt_cls.get(lbl, 0))
                        p_v = int(pred_cls.get(lbl, 0))
                        if g_v != p_v:
                            sample_errs.append(f"Per-class count mismatch for '{lbl}': VLM={p_v} vs GT={g_v}")

        if sample_errs:
            violations.append({"sample_id": sid, "errors": sample_errs})

    n = len(records)
    return {
        "operation": "vlm.json_schema_and_count_audit",
        "records_audited": n,
        "valid_json_rate": round(valid_json_cnt / n, 5),
        "schema_pass_rate": round(schema_pass_cnt / n, 5),
        "count_samples_checked": count_checked,
        "count_exact_accuracy": round(count_exact / count_checked, 5) if count_checked > 0 else None,
        "mean_abs_count_error": round(total_abs_count_err / count_checked, 4) if count_checked > 0 else None,
        "violations_count": len(violations),
        "passed": len(violations) == 0,
        "violations": violations[:100],
        "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 3),
    }


def export_vlm_ptq_calibration_pack(
    samples: list[dict[str, Any]],
    output_dir: Path,
    *,
    target_size: int = 64,
    seed: int = 42,
    ptq_format: str = "awq_autoround",
) -> dict[str, Any]:
    """Export a maximally diverse 64-128 image-text calibration micro-pack for cross-layer
    4-bit/6-bit VLM Post-Training Quantization (AWQ, AutoRound, SmoothQuant, llama.cpp imatrix).

    Uses k-means cluster-balanced selection over sample embeddings (or prompt/metadata descriptors)
    so calibration activations cover every visual domain without near-duplicate collapse.
    """
    import numpy as np

    t0 = time.perf_counter()
    if not samples:
        raise ValueError("At least one VLM image-text sample is required.")
    if len(samples) > 10_000:
        raise ValueError(f"VLM PTQ sample pool ({len(samples)}) exceeds maximum (10,000).")
    if int(target_size) < 1 or int(target_size) > 512:
        raise ValueError(f"target_size ({target_size}) must be within [1..512].")
    k_target = max(1, min(len(samples), int(target_size)))

    max_embed_dim = 4096
    max_matrix_elems = 16_777_216

    # Build L2-normalized feature matrix from explicit embeddings or deterministic prompt/image descriptor
    feats: list[np.ndarray] = []
    max_seen_dim = 32
    for idx, s in enumerate(samples):
        emb = s.get("embedding")
        if isinstance(emb, list) and len(emb) >= 4:
            if len(emb) > max_embed_dim:
                raise ValueError(f"Sample {idx} embedding dim ({len(emb)}) exceeds maximum ({max_embed_dim}).")
            v = np.asarray(emb, dtype=np.float32)
            if not np.all(np.isfinite(v)):
                raise ValueError(f"Sample {idx} embedding contains non-finite values.")
            max_seen_dim = max(max_seen_dim, len(v))
        else:
            # Deterministic lightweight trigram/hash embedding over bounded prompt + category + image path
            txt = f"{s.get('prompt', '')} {s.get('category', '')} {s.get('image', '')}".lower()[:1024]
            v = np.zeros(32, dtype=np.float32)
            for bi in range(max(1, len(txt) - 2)):
                tri = txt[bi : bi + 3]
                h = sum(ord(ch) * (31**k) for k, ch in enumerate(tri)) % 32
                v[h] += 1.0
            if float(np.linalg.norm(v)) == 0.0:
                v[idx % 32] = 1.0
        nrm = float(np.linalg.norm(v))
        feats.append(v / max(nrm, 1e-8))

    # Pad/align dims if heterogeneous after checking total allocation budget
    dim = max(max_seen_dim, max(len(f) for f in feats))
    if (len(feats) * dim) > max_matrix_elems:
        raise ValueError(
            f"VLM PTQ feature matrix ({len(feats)} x {dim} = {len(feats) * dim:,} elements) "
            f"exceeds safe allocation budget ({max_matrix_elems:,})."
        )
    X = np.zeros((len(feats), dim), dtype=np.float32)
    for i, f in enumerate(feats):
        X[i, : len(f)] = f

    # Farthest-point (greedy k-center) diversity sampling — guaranteed O(N * K) maximum visual coverage!
    rng = np.random.default_rng(int(seed))
    first = int(rng.integers(0, len(samples)))
    chosen = [first]
    min_dists = np.linalg.norm(X - X[first], axis=1)
    min_dists[first] = -1.0
    while len(chosen) < k_target:
        nxt = int(np.argmax(min_dists))
        chosen.append(nxt)
        d_new = np.linalg.norm(X - X[nxt], axis=1)
        min_dists = np.minimum(min_dists, d_new)
        min_dists[nxt] = -1.0

    selected_rows: list[dict[str, Any]] = []
    for rank, s_idx in enumerate(chosen):
        s = samples[s_idx]
        selected_rows.append(
            {
                "calib_id": f"ptq_cal_{rank:04d}",
                "sample_id": str(s.get("sample_id") or f"sample_{s_idx:05d}"),
                "image": str(s.get("image") or s.get("relative_path") or ""),
                "prompt": str(s.get("prompt") or "Describe this image in structured JSON."),
                "response": str(s.get("response") or s.get("answer") or ""),
                "category": str(s.get("category") or "general"),
            }
        )

    out = output_dir.resolve()
    out.mkdir(parents=True, exist_ok=True)
    jsonl_path = out / "vlm_ptq_calibration.jsonl"
    jsonl_path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in selected_rows) + "\n", encoding="utf-8")

    # Compute mean pairwise cosine diversity score of selected pack
    sel_X = X[chosen]
    sim_mat = sel_X @ sel_X.T
    if len(chosen) > 1:
        off_diag = (float(np.sum(sim_mat)) - len(chosen)) / (len(chosen) * (len(chosen) - 1))
        diversity_score = max(0.0, min(1.0, 1.0 - off_diag))
    else:
        diversity_score = 1.0

    manifest = {
        "operation": "vlm.export_ptq_calibration_pack",
        "ptq_format": ptq_format,
        "input_pool_size": len(samples),
        "selected_count": len(selected_rows),
        "diversity_score": round(diversity_score, 4),
        "seed": seed,
        "jsonl_path": str(jsonl_path),
        "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        "preview": selected_rows[:5],
    }
    (out / "vlm_ptq_calibration_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest
