"""60-Second Instant Demo Mode (`ocucycle demo`).

Generates a self-contained, 100% pure Apache-2.0 / CC0 synthetic multimodal vision pack
pre-populated with:
- Diverse daylight, dusk, night, and motion-blurred street frames across train/val/test
- A short synthetic video clip in input/ for Video Studio & Live Inference
- Indexed Dataset Catalog + Visual Embeddings + Brain Quality Scores
- Two Git VisionVCS branches (`main` + `fix/night-pedestrians`) + immutable tag `v1.0-demo`
- Two versioned Model Evaluation Runs (Model A baseline vs. Model B fine-tuned) with
  real TP/FP/FN + TIDE run-vs-run diffs for clickable Catalog drill-down
- Sample Maker-Checker team review queue items
"""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

from visionops.config import Settings
from visionops.core.analytics.duckdb_engine import CatalogAnalyticsEngine
from visionops.core.collaboration.review_engine import MakerCheckerReviewStore
from visionops.core.similarity.engine import SimilarityEngine
from visionops.storage.catalog import DEFAULT_PROJECT_ID, MediaCatalog
from visionops.storage.sharding import ContentAddressedBlobStore
from visionops.storage.vcs import VisionVCSRepo

DEMO_CLASSES = [
    {"id": 0, "name": "car", "color": "#2563eb"},
    {"id": 1, "name": "pedestrian", "color": "#16a34a"},
    {"id": 2, "name": "cyclist", "color": "#ea580c"},
    {"id": 3, "name": "traffic_light", "color": "#eab308"},
]


def _render_synthetic_scene(
    idx: int,
    rng: random.Random,
    *,
    width: int = 640,
    height: int = 360,
) -> tuple[Image.Image, list[dict[str, Any]], dict[str, Any]]:
    """Render a crisp synthetic street frame with exact pixel ground-truth bounding boxes."""
    lighting = "night" if idx % 3 == 0 else ("dusk" if idx % 3 == 1 else "day")
    is_blurry = (idx % 5 == 0)
    split = "train" if idx < 16 else ("val" if idx < 20 else "test")

    if lighting == "night":
        sky_rgb = (14, 20, 38)
        road_rgb = (24, 28, 36)
        lane_rgb = (180, 170, 90)
    elif lighting == "dusk":
        sky_rgb = (92, 68, 96)
        road_rgb = (56, 58, 66)
        lane_rgb = (225, 200, 120)
    else:
        sky_rgb = (135, 190, 235)
        road_rgb = (82, 86, 94)
        lane_rgb = (242, 236, 175)

    img = Image.new("RGB", (width, height), sky_rgb)
    draw = ImageDraw.Draw(img)

    # Horizon & road
    horizon = int(height * 0.45)
    draw.rectangle([0, horizon, width, height], fill=road_rgb)
    # Buildings skyline
    for bx in range(0, width, 64):
        bh = rng.randint(45, 115)
        shade = rng.randint(-12, 18)
        b_col = tuple(max(10, min(240, c + shade - 18)) for c in sky_rgb)
        draw.rectangle([bx + 2, horizon - bh, bx + 58, horizon], fill=b_col)
    # Road lane dashes
    for lx in range(20, width, 75):
        draw.rectangle([lx, int(height * 0.72), lx + 38, int(height * 0.74)], fill=lane_rgb)

    gt_boxes: list[dict[str, Any]] = []

    # 1. Cars (1-2 per frame)
    n_cars = 1 + (idx % 2)
    for c_idx in range(n_cars):
        cx1 = 48 + c_idx * 250 + rng.randint(0, 60)
        cy1 = horizon + 34 + rng.randint(0, 55)
        cw = rng.randint(110, 150)
        ch = rng.randint(58, 76)
        cx2 = min(width - 12, cx1 + cw)
        cy2 = min(height - 14, cy1 + ch)
        body_col = rng.choice([(44, 108, 214), (205, 58, 52), (218, 224, 232), (38, 152, 118)])
        if lighting == "night":
            body_col = tuple(int(v * 0.55) for v in body_col)
        draw.rectangle([cx1, cy1 + 14, cx2, cy2 - 8], fill=body_col, outline=(20, 22, 28), width=2)
        draw.rectangle([cx1 + 18, cy1, cx2 - 18, cy1 + 18], fill=body_col, outline=(20, 22, 28), width=2)
        draw.ellipse([cx1 + 14, cy2 - 18, cx1 + 36, cy2], fill=(20, 20, 22))
        draw.ellipse([cx2 - 36, cy2 - 18, cx2 - 14, cy2], fill=(20, 20, 22))
        gt_boxes.append({"class_name": "car", "label": "car", "bbox_xyxy": [float(cx1), float(cy1), float(cx2), float(cy2)]})

    # 2. Pedestrians (especially on night frames so branch diff & model comparison shine)
    if idx % 2 == 0 or lighting == "night":
        px1 = rng.randint(180, 520)
        py1 = horizon + 20 + rng.randint(0, 50)
        pw = rng.randint(28, 42)
        ph = rng.randint(76, 102)
        px2 = min(width - 10, px1 + pw)
        py2 = min(height - 10, py1 + ph)
        coat = (210, 145, 78) if lighting != "night" else (78, 86, 104)
        draw.ellipse([px1 + 6, py1, px2 - 6, py1 + 20], fill=(212, 178, 148))
        draw.rectangle([px1 + 4, py1 + 20, px2 - 4, py2 - 22], fill=coat)
        draw.rectangle([px1 + 6, py2 - 22, px1 + 14, py2], fill=(34, 42, 62))
        draw.rectangle([px2 - 14, py2 - 22, px2 - 6, py2], fill=(34, 42, 62))
        gt_boxes.append({"class_name": "pedestrian", "label": "pedestrian", "bbox_xyxy": [float(px1), float(py1), float(px2), float(py2)]})

    # 3. Cyclist or traffic light
    if idx % 4 == 1:
        bx1 = rng.randint(60, 440)
        by1 = horizon + 45 + rng.randint(0, 35)
        bx2 = min(width - 12, bx1 + 72)
        by2 = min(height - 10, by1 + 78)
        draw.ellipse([bx1, by2 - 28, bx1 + 28, by2], outline=(230, 120, 40), width=3)
        draw.ellipse([bx2 - 28, by2 - 28, bx2, by2], outline=(230, 120, 40), width=3)
        draw.rectangle([bx1 + 22, by1 + 10, bx2 - 22, by2 - 24], fill=(224, 112, 36))
        gt_boxes.append({"class_name": "cyclist", "label": "cyclist", "bbox_xyxy": [float(bx1), float(by1), float(bx2), float(by2)]})
    else:
        tx1 = width - 82 - (idx % 3) * 18
        ty1 = 26 + (idx % 2) * 12
        tx2 = tx1 + 28
        ty2 = ty1 + 74
        draw.rectangle([tx1, ty1, tx2, ty2], fill=(30, 32, 36), outline=(120, 125, 134), width=2)
        draw.ellipse([tx1 + 6, ty1 + 6, tx2 - 6, ty1 + 24], fill=(220, 48, 48))
        draw.ellipse([tx1 + 6, ty1 + 28, tx2 - 6, ty1 + 46], fill=(232, 185, 42))
        draw.ellipse([tx1 + 6, ty1 + 50, tx2 - 6, ty1 + 68], fill=(42, 198, 92))
        gt_boxes.append({"class_name": "traffic_light", "label": "traffic_light", "bbox_xyxy": [float(tx1), float(ty1), float(tx2), float(ty2)]})

    if is_blurry:
        img = img.filter(ImageFilter.GaussianBlur(radius=2.8))

    meta = {
        "width": width,
        "height": height,
        "lighting": lighting,
        "motion_blur": is_blurry,
        "split": split,
        "scene_tags": [lighting, "blurry" if is_blurry else "sharp", split],
    }
    return img, gt_boxes, meta


def _write_demo_video(video_path: Path, frames: list[Image.Image], fps: float = 4.0) -> bool:
    """Write a small synthetic MP4/AVI video clip using OpenCV if installed."""
    if not frames:
        return False
    try:
        import cv2  # type: ignore[import-not-found]
    except ImportError:
        return False

    video_path.parent.mkdir(parents=True, exist_ok=True)
    w, h = frames[0].size
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(video_path), fourcc, float(fps), (w, h))
    if not writer.isOpened():
        return False
    try:
        for fr in frames:
            rgb = np.asarray(fr.convert("RGB"))
            writer.write(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
    finally:
        writer.release()
    return video_path.is_file() and video_path.stat().st_size > 0


def bootstrap_instant_demo(
    cfg: Settings,
    catalog: MediaCatalog,
    similarity: SimilarityEngine,
    analytics: CatalogAnalyticsEngine,
    reviews: MakerCheckerReviewStore,
    *,
    project_slug: str = "ocucycle-demo",
    project_name: str = "OcuCycle 60s Starter Demo",
    num_images: int = 24,
    include_video: bool = True,
    seed: int = 42,
    overwrite: bool = False,
) -> dict[str, Any]:
    """Seed an isolated 60-second instant demo workspace showcasing every core OcuCycle feature."""
    num_images = max(8, min(int(num_images), 120))
    rng = random.Random(seed)

    existing = catalog.get_project(project_slug)
    if existing is None:
        for proj in catalog.list_projects():
            if proj.get("slug") == project_slug:
                existing = proj
                break

    if existing is not None and not overwrite:
        pid = existing["id"]
        stats = catalog.get_stats(pid)
        eval_runs = analytics.list_eval_runs(pid)
        art_dir = Path(existing["artifacts_root_path"]).resolve() if pid != DEFAULT_PROJECT_ID else cfg.state_dir.resolve()
        vcs = VisionVCSRepo(art_dir / "visionvcs", blob_store=ContentAddressedBlobStore(art_dir / "blob_store"))
        return {
            "status": "already_exists",
            "project": existing,
            "catalog": stats,
            "vcs": vcs.status(),
            "eval_runs": eval_runs,
            "message": f"Demo project '{project_slug}' is already ready. Pass overwrite=True (--overwrite) to regenerate.",
        }

    if existing is None:
        project = catalog.create_project(
            name=project_name,
            slug=project_slug,
            description=(
                "Pure Apache-2.0 instant starter workspace: 24 synthetic street scenes, short clip, "
                "2 VisionVCS branches (main + fix/night-pedestrians), Brain quality scores, and Model A vs. B eval runs."
            ),
        )
    else:
        project = existing

    pid = project["id"]
    rm = catalog.get_root_manager(pid)
    out_dir = rm.resolve("output", "demo_pack", require_writable=True)
    out_dir.mkdir(parents=True, exist_ok=True)

    rendered_frames: list[Image.Image] = []
    gt_by_sample: dict[str, list[dict[str, Any]]] = {}
    model_a_preds: dict[str, list[dict[str, Any]]] = {}
    model_b_preds: dict[str, list[dict[str, Any]]] = {}
    slices_by_sample: dict[str, list[str]] = {}
    dims_by_sample: dict[str, tuple[int, int]] = {}
    staged_main: list[dict[str, Any]] = []
    branch_patch_samples: list[dict[str, Any]] = []
    review_candidates: list[str] = []

    coco_images: list[dict[str, Any]] = []
    coco_annotations: list[dict[str, Any]] = []
    cat_id_by_name = {c["name"]: c["id"] for c in DEMO_CLASSES}
    ann_seq = 1

    for i in range(num_images):
        img, gt_boxes, meta = _render_synthetic_scene(i, rng)
        split = meta["split"]
        lighting = meta["lighting"]
        fname = f"{split}_{lighting}_{i:03d}.jpg"
        split_dir = out_dir / split
        split_dir.mkdir(parents=True, exist_ok=True)
        img_path = split_dir / fname
        img.save(img_path, format="JPEG", quality=90)
        if i < 12:
            rendered_frames.append(img)

        rel_path = f"demo_pack/{split}/{fname}"
        dims_by_sample[rel_path] = (meta["width"], meta["height"])
        slices_by_sample[rel_path] = list(meta["scene_tags"])

        # Ground truth in main (intentionally leave out 1 tiny occluded night pedestrian on 2 frames for branch diff!)
        main_gt = list(gt_boxes)
        branch_gt = list(gt_boxes)
        if lighting == "night" and i in (0, 6):
            extra_ped = {"class_name": "pedestrian", "label": "pedestrian", "bbox_xyxy": [36.0, 186.0, 70.0, 274.0]}
            branch_gt.append(extra_ped)
            branch_patch_samples.append(
                {
                    "sample_id": rel_path,
                    "root_alias": "output",
                    "relative_path": rel_path,
                    "source_path": str(img_path),
                    "split": split,
                    "label_state": "annotated",
                    "annotations": branch_gt,
                    "metadata": meta,
                }
            )
            review_candidates.append(rel_path)
        elif meta["motion_blur"] and len(review_candidates) < 4:
            review_candidates.append(rel_path)

        gt_by_sample[rel_path] = main_gt
        staged_main.append(
            {
                "sample_id": rel_path,
                "root_alias": "output",
                "relative_path": rel_path,
                "source_path": str(img_path),
                "split": split,
                "label_state": "annotated",
                "annotations": main_gt,
                "metadata": meta,
            }
        )

        # Build COCO export entry
        coco_images.append({"id": i + 1, "file_name": rel_path, "width": meta["width"], "height": meta["height"]})
        for box in main_gt:
            x1, y1, x2, y2 = box["bbox_xyxy"]
            coco_annotations.append(
                {
                    "id": ann_seq,
                    "image_id": i + 1,
                    "category_id": cat_id_by_name[box["label"]],
                    "bbox": [x1, y1, round(x2 - x1, 2), round(y2 - y1, 2)],
                    "area": round((x2 - x1) * (y2 - y1), 2),
                    "iscrowd": 0,
                }
            )
            ann_seq += 1

        # Model A (Baseline): misses night pedestrians + drops occasional traffic lights + 2 false positives
        preds_a: list[dict[str, Any]] = []
        preds_b: list[dict[str, Any]] = []
        for box in main_gt:
            x1, y1, x2, y2 = box["bbox_xyxy"]
            lbl = box["label"]
            if lbl == "pedestrian" and lighting == "night":
                # Model A misses night pedestrians (FN); Model B catches them!
                preds_b.append({"label": lbl, "box_xyxy": [x1 + 2, y1 + 1, x2 - 1, y2 - 1], "score": 0.86})
            else:
                preds_a.append({"label": lbl, "box_xyxy": [x1 + 3, y1 + 2, x2 - 2, y2 - 1], "score": 0.81})
                preds_b.append({"label": lbl, "box_xyxy": [x1 + 1, y1 + 1, x2 - 1, y2 - 1], "score": 0.92})
        if i in (3, 9):
            # Model A false positive background hallucination
            preds_a.append({"label": "car", "box_xyxy": [12.0, 280.0, 96.0, 342.0], "score": 0.62})
        if i == 11:
            # Model B minor single FP regression so run-vs-run diff showcases both gains and regressions
            preds_b.append({"label": "cyclist", "box_xyxy": [520.0, 260.0, 588.0, 336.0], "score": 0.54})

        model_a_preds[rel_path] = preds_a
        model_b_preds[rel_path] = preds_b

    # Save portable COCO ground truth manifest
    coco_path = out_dir / "demo_coco_gt.json"
    coco_path.write_text(
        json.dumps(
            {
                "info": {"description": "OcuCycle 60s Starter Demo (Pure Apache-2.0 Synthetic)", "version": "1.0"},
                "categories": [{"id": c["id"], "name": c["name"]} for c in DEMO_CLASSES],
                "images": coco_images,
                "annotations": coco_annotations,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    # Optional synthetic demo video clip in input/
    video_created = False
    if include_video:
        in_dir = rm.resolve("input", "", require_writable=False)
        video_created = _write_demo_video(in_dir / "demo_street_clip.mp4", rendered_frames, fps=4.0)

    # 1. Scan Catalog (output + input)
    scan_out = catalog.scan_directory_streaming(project_id=pid, root_alias="output", media_type="all")
    scan_in = catalog.scan_directory_streaming(project_id=pid, root_alias="input", media_type="all")

    # 2. Git VisionVCS: commit on main, tag v1.0-demo, cut branch fix/night-pedestrians with real semantic diff
    art_dir = Path(project["artifacts_root_path"]).resolve() if pid != DEFAULT_PROJECT_ID else cfg.state_dir.resolve()
    bstore = ContentAddressedBlobStore(art_dir / "blob_store")
    vcs = VisionVCSRepo(art_dir / "visionvcs", blob_store=bstore)
    vcs.update_ontology(DEMO_CLASSES)
    vcs.stage_samples(staged_main)
    main_commit = vcs.commit(message="Initial Apache-2.0 demo dataset (train/val/test)", author="ocucycle-demo")
    main_cid = main_commit["commit_id"]
    try:
        vcs.create_tag("v1.0-demo", ref=main_cid, message="60-second starter baseline")
    except ValueError:
        pass

    branch_name = "fix/night-pedestrians"
    existing_branches = {b["name"] for b in vcs.list_branches()}
    if branch_name not in existing_branches:
        vcs.create_branch(branch_name, from_ref=main_cid)
    vcs.switch_branch(branch_name)
    if branch_patch_samples:
        vcs.stage_samples(branch_patch_samples)
    branch_commit = vcs.commit(
        message="Add 2 occluded night pedestrian ground-truth boxes",
        author="ocucycle-demo",
        allow_empty=True,
    )
    vcs.switch_branch("main")
    vcs_diff = vcs.diff("main", branch_name)

    # 3. Embeddings & Brain Auto-Quality Scoring
    embed_res = similarity.index_catalog_embeddings(
        project_id=pid,
        root_alias="output",
        parent_dir="",
        embedder_id="visionops-spatial-v1",
        chunk_size=64,
    )
    quality_res = analytics.score_project_quality(project_id=pid, root_alias="output", max_samples=500)

    # 4. Versioned Model A vs. Model B Evaluation Runs + SQL Run Diff
    run_a = analytics.register_eval_run(
        project_id=pid,
        run_name="Model A — RT-DETR-R50 Baseline (v1)",
        model_name="rtdetr-r50vd-v1",
        task_type="detection",
        root_alias="output",
        gt_by_sample=gt_by_sample,
        preds_by_sample=model_a_preds,
        slices_by_sample=slices_by_sample,
        dimensions_by_sample=dims_by_sample,
        source_commit_id=main_cid,
    )
    run_b = analytics.register_eval_run(
        project_id=pid,
        run_name="Model B — RT-DETR-R50 Fine-Tuned (v2)",
        model_name="rtdetr-r50vd-v2",
        task_type="detection",
        root_alias="output",
        gt_by_sample=gt_by_sample,
        preds_by_sample=model_b_preds,
        slices_by_sample=slices_by_sample,
        dimensions_by_sample=dims_by_sample,
        source_commit_id=branch_commit["commit_id"],
    )
    run_diff = analytics.diff_eval_runs(project_id=pid, run_a_id=run_a["id"], run_b_id=run_b["id"])

    # 5. Seed Maker-Checker Review Queue with challenging night/blurry frames
    review_res = reviews.enqueue_samples(
        project_id=pid,
        root_alias="output",
        relative_paths=review_candidates[:4] or list(gt_by_sample.keys())[:2],
        initial_status="needs_review",
        assignee="qa-reviewer",
        priority=2,
        labels_by_path={p: gt_by_sample[p] for p in review_candidates[:4] if p in gt_by_sample},
        actor="ocucycle-demo",
    )

    return {
        "status": "ready",
        "license": "Apache-2.0",
        "project": project,
        "images_generated": num_images,
        "video_generated": video_created,
        "coco_gt_path": str(coco_path),
        "catalog": {
            "output_indexed": scan_out.get("scanned_files", num_images),
            "input_indexed": scan_in.get("scanned_files", 0),
        },
        "vcs": {
            "main_commit_id": main_cid,
            "branch": branch_name,
            "branch_commit_id": branch_commit["commit_id"],
            "tag": "v1.0-demo",
            "diff_summary": vcs_diff.get("summary", {}),
        },
        "embeddings_indexed": int(embed_res.get("computed", 0)) + int(embed_res.get("skipped_cached", 0)),
        "quality_scored": int(quality_res.get("scored_count", 0)),
        "eval_runs": {
            "model_a": {"id": run_a["id"], "run_name": run_a["run_name"], "summary": run_a["summary"]},
            "model_b": {"id": run_b["id"], "run_name": run_b["run_name"], "summary": run_b["summary"]},
            "diff_summary": {
                **(run_diff.get("deltas") or {}),
                "fixed_fn": int(((run_diff.get("drilldowns") or {}).get("b_fixed_a_fn") or {}).get("count", 0)),
                "fixed_fp": int(((run_diff.get("drilldowns") or {}).get("b_fixed_a_fp") or {}).get("count", 0)),
                "regressed_fn": int(((run_diff.get("drilldowns") or {}).get("b_regressed_fn") or {}).get("count", 0)),
                "regressed_fp": int(((run_diff.get("drilldowns") or {}).get("b_regressed_fp") or {}).get("count", 0)),
            },
        },
        "review_queue_seeded": review_res.get("created", 0) + review_res.get("updated", 0),
    }
