"""Image Tiling/Stitching & Seeded Deterministic Augmentation (VO-003 / VO-021)."""

from __future__ import annotations

import json
import math
import random
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageEnhance, ImageOps


@dataclass(frozen=True)
class TileRecord:
    filename: str
    x: int
    y: int
    width: int
    height: int


def tile_image_to_dir(
    image_path: Path,
    output_dir: Path,
    *,
    tile_size: int = 256,
    overlap: int = 32,
    image_format: str = "jpg",
) -> dict:
    if tile_size <= 0 or overlap < 0 or overlap >= tile_size:
        raise ValueError("overlap must be >= 0 and < tile_size")

    output_dir.mkdir(parents=True, exist_ok=True)
    ext = image_format.lower().lstrip(".")
    if ext not in {"jpg", "jpeg", "png", "webp"}:
        ext = "jpg"
    pil_fmt = "JPEG" if ext in {"jpg", "jpeg"} else ext.upper()

    tiles: list[TileRecord] = []
    with Image.open(image_path) as im:
        im = ImageOps.exif_transpose(im).convert("RGB")
        orig_w, orig_h = im.size
        step = tile_size - overlap

        idx = 0
        for y in range(0, orig_h, step):
            for x in range(0, orig_w, step):
                x2 = min(orig_w, x + tile_size)
                y2 = min(orig_h, y + tile_size)
                crop = im.crop((x, y, x2, y2))
                fname = f"{image_path.stem}_tile_{idx:04d}_x{x}_y{y}.{ext}"
                crop.save(output_dir / fname, format=pil_fmt)
                tiles.append(TileRecord(filename=fname, x=x, y=y, width=x2 - x, height=y2 - y))
                idx += 1
                if x2 >= orig_w:
                    break
            if y + tile_size >= orig_h:
                break

    manifest = {
        "schema_version": 1,
        "source_name": image_path.name,
        "orig_width": orig_w,
        "orig_height": orig_h,
        "tile_size": tile_size,
        "overlap": overlap,
        "tile_count": len(tiles),
        "tiles": [asdict(t) for t in tiles],
    }
    (output_dir / "tiles_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def stitch_tiles_from_dir(tiles_dir: Path, output_path: Path) -> tuple[int, int]:
    manifest = json.loads((tiles_dir / "tiles_manifest.json").read_text(encoding="utf-8"))
    orig_w, orig_h = int(manifest["orig_width"]), int(manifest["orig_height"])
    canvas = Image.new("RGB", (orig_w, orig_h))
    for t in manifest["tiles"]:
        with Image.open(tiles_dir / t["filename"]) as tile_im:
            canvas.paste(tile_im.convert("RGB"), (int(t["x"]), int(t["y"])))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(output_path)
    return (orig_w, orig_h)


def augment_image_deterministic(
    image_path: Path,
    output_dir: Path,
    *,
    seed: int = 42,
    copies: int = 2,
    allow_flip_h: bool = True,
    brightness_range: tuple[float, float] = (0.85, 1.15),
    contrast_range: tuple[float, float] = (0.85, 1.15),
) -> dict:
    """Generate deterministic seeded augmented images with recorded transform parameters."""
    output_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed)
    records: list[dict] = []

    with Image.open(image_path) as base:
        base_rgb = ImageOps.exif_transpose(base).convert("RGB")
        for i in range(copies):
            work = base_rgb.copy()
            flipped_h = allow_flip_h and rng.choice([True, False])
            if flipped_h:
                work = ImageOps.mirror(work)
            b_factor = round(rng.uniform(*brightness_range), 3)
            c_factor = round(rng.uniform(*contrast_range), 3)
            work = ImageEnhance.Brightness(work).enhance(b_factor)
            work = ImageEnhance.Contrast(work).enhance(c_factor)

            fname = f"{image_path.stem}_aug{i:02d}_s{seed}.jpg"
            work.save(output_dir / fname, format="JPEG", quality=92)
            records.append(
                {
                    "filename": fname,
                    "seed": seed,
                    "copy_index": i,
                    "flip_horizontal": flipped_h,
                    "brightness": b_factor,
                    "contrast": c_factor,
                }
            )

    manifest = {
        "schema_version": 1,
        "source_name": image_path.name,
        "seed": seed,
        "count": len(records),
        "augmentations": records,
    }
    (output_dir / "augment_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def _tile_feather_weight_2d(h: int, w: int, overlap: int) -> np.ndarray:
    """2D separable raised-cosine (Hann) feather weight map eliminating tile boundary seams."""
    ov = max(1, int(overlap))
    wy = np.ones(h, dtype=np.float32)
    wx = np.ones(w, dtype=np.float32)
    ramp_y = min(ov, h // 2)
    ramp_x = min(ov, w // 2)
    if ramp_y > 1:
        t = np.linspace(0.0, math.pi, ramp_y, dtype=np.float32)
        fade = 0.5 * (1.0 - np.cos(t))
        fade = np.maximum(fade, 1e-3)
        wy[:ramp_y] = fade
        wy[-ramp_y:] = fade[::-1]
    if ramp_x > 1:
        t = np.linspace(0.0, math.pi, ramp_x, dtype=np.float32)
        fade = 0.5 * (1.0 - np.cos(t))
        fade = np.maximum(fade, 1e-3)
        wx[:ramp_x] = fade
        wx[-ramp_x:] = fade[::-1]
    return np.outer(wy, wx)[:, :, None]


def stitch_tiles_weighted(tiles_dir: Path, output_path: Path) -> dict[str, Any]:
    """Seamless overlapping tile stitcher using 2D raised-cosine weighted blending (zero seam artifacts)."""
    manifest = json.loads((tiles_dir / "tiles_manifest.json").read_text(encoding="utf-8"))
    orig_w, orig_h = int(manifest["orig_width"]), int(manifest["orig_height"])
    overlap = max(2, int(manifest.get("overlap", 32)))

    accum = np.zeros((orig_h, orig_w, 3), dtype=np.float32)
    weight_sum = np.zeros((orig_h, orig_w, 1), dtype=np.float32)

    for t in manifest["tiles"]:
        tx, ty = int(t["x"]), int(t["y"])
        with Image.open(tiles_dir / t["filename"]) as tile_im:
            arr = np.asarray(tile_im.convert("RGB"), dtype=np.float32)
        th, tw = arr.shape[:2]
        w2d = _tile_feather_weight_2d(th, tw, overlap)
        # Keep full weight along outer global image borders so edges don't darken
        if tx == 0:
            w2d[:, : min(overlap, tw // 2), :] = 1.0
        if ty == 0:
            w2d[: min(overlap, th // 2), :, :] = 1.0
        if tx + tw >= orig_w:
            w2d[:, max(0, tw - overlap) :, :] = 1.0
        if ty + th >= orig_h:
            w2d[max(0, th - overlap) :, :, :] = 1.0

        accum[ty : ty + th, tx : tx + tw, :] += arr * w2d
        weight_sum[ty : ty + th, tx : tx + tw, :] += w2d

    blended = np.clip(accum / np.maximum(weight_sum, 1e-6), 0.0, 255.0).astype(np.uint8)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(blended, mode="RGB").save(output_path)
    return {
        "operation": "image.stitch_tiles_weighted",
        "width": orig_w,
        "height": orig_h,
        "tiles_blended": len(manifest["tiles"]),
        "overlap_px": overlap,
        "blending": "raised_cosine_hann",
        "output_path": str(output_path.resolve()),
    }


def augment_mosaic_4(
    items: list[dict[str, Any]],
    output_path: Path,
    *,
    canvas_size: int = 640,
    seed: int = 42,
    min_box_side: float = 4.0,
) -> dict[str, Any]:
    """Box-aware 4-image Mosaic augmentation preserving & clipping all 2D bounding boxes accurately.

    Each item: {"image_path": Path|str, "boxes": [{"bbox":[x1,y1,x2,y2], "label": str}]}.
    """
    if len(items) < 4:
        raise ValueError("augment_mosaic_4 requires 4 input items.")
    rng = random.Random(seed)
    cs = max(128, int(canvas_size))
    xc = int(rng.uniform(0.35, 0.65) * cs)
    yc = int(rng.uniform(0.35, 0.65) * cs)

    canvas = Image.new("RGB", (cs, cs), color=(114, 114, 114))
    quads = [
        (0, 0, xc, yc),
        (xc, 0, cs, yc),
        (0, yc, xc, cs),
        (xc, yc, cs, cs),
    ]
    out_boxes: list[dict[str, Any]] = []

    for item, (qx1, qy1, qx2, qy2) in zip(items[:4], quads):
        qw, qh = max(1, qx2 - qx1), max(1, qy2 - qy1)
        with Image.open(Path(item["image_path"])) as im:
            rgb = ImageOps.exif_transpose(im).convert("RGB")
            ow, oh = rgb.size
            resized = rgb.resize((qw, qh), Image.Resampling.BILINEAR)
            canvas.paste(resized, (qx1, qy1))
        sx, sy = qw / max(1, ow), qh / max(1, oh)
        for b in item.get("boxes") or []:
            bx1, by1, bx2, by2 = [float(v) for v in b["bbox"]]
            nx1 = max(float(qx1), min(float(qx2), qx1 + bx1 * sx))
            ny1 = max(float(qy1), min(float(qy2), qy1 + by1 * sy))
            nx2 = max(float(qx1), min(float(qx2), qx1 + bx2 * sx))
            ny2 = max(float(qy1), min(float(qy2), qy1 + by2 * sy))
            if (nx2 - nx1) >= min_box_side and (ny2 - ny1) >= min_box_side:
                out_boxes.append(
                    {
                        "bbox": [round(nx1, 2), round(ny1, 2), round(nx2, 2), round(ny2, 2)],
                        "label": str(b.get("label", "object")),
                    }
                )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(output_path)
    return {
        "operation": "augment.mosaic_4",
        "canvas_size": cs,
        "center": [xc, yc],
        "boxes_count": len(out_boxes),
        "boxes": out_boxes,
        "output_path": str(output_path.resolve()),
    }


def augment_mixup(
    item_a: dict[str, Any],
    item_b: dict[str, Any],
    output_path: Path,
    *,
    alpha: float = 0.5,
) -> dict[str, Any]:
    """Box-aware MixUp blending two images with alpha weight and preserving weighted labels."""
    lam = min(0.95, max(0.05, float(alpha)))
    with Image.open(Path(item_a["image_path"])) as ima, Image.open(Path(item_b["image_path"])) as imb:
        ra = ImageOps.exif_transpose(ima).convert("RGB")
        rb = ImageOps.exif_transpose(imb).convert("RGB")
        w, h = ra.size
        bw, bh = rb.size
        rb_resized = rb.resize((w, h), Image.Resampling.BILINEAR)
        arr_a = np.asarray(ra, dtype=np.float32)
        arr_b = np.asarray(rb_resized, dtype=np.float32)
        mixed = np.clip(lam * arr_a + (1.0 - lam) * arr_b, 0.0, 255.0).astype(np.uint8)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(mixed, mode="RGB").save(output_path)

    sx, sy = w / max(1, bw), h / max(1, bh)
    boxes: list[dict[str, Any]] = []
    for b in item_a.get("boxes") or []:
        boxes.append({"bbox": [round(float(v), 2) for v in b["bbox"]], "label": str(b.get("label", "object")), "mix_weight": round(lam, 4)})
    for b in item_b.get("boxes") or []:
        bx1, by1, bx2, by2 = [float(v) for v in b["bbox"]]
        boxes.append(
            {
                "bbox": [round(bx1 * sx, 2), round(by1 * sy, 2), round(bx2 * sx, 2), round(by2 * sy, 2)],
                "label": str(b.get("label", "object")),
                "mix_weight": round(1.0 - lam, 4),
            }
        )
    return {
        "operation": "augment.mixup",
        "alpha": round(lam, 4),
        "width": w,
        "height": h,
        "boxes_count": len(boxes),
        "boxes": boxes,
        "output_path": str(output_path.resolve()),
    }


def _box_iou_xyxy(a: list[float], b: list[float]) -> float:
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    aa = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    ab = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    return inter / max(aa + ab - inter, 1e-12)


def augment_copy_paste(
    bg_item: dict[str, Any],
    donor_item: dict[str, Any],
    output_path: Path,
    *,
    max_objects: int = 3,
    max_overlap_iou: float = 0.25,
    seed: int = 42,
) -> dict[str, Any]:
    """Object Copy-Paste augmentation copying rare objects from donor into background with IoU occlusion guard."""
    rng = random.Random(seed)
    with Image.open(Path(bg_item["image_path"])) as bg_im, Image.open(Path(donor_item["image_path"])) as dn_im:
        canvas = ImageOps.exif_transpose(bg_im).convert("RGB")
        donor = ImageOps.exif_transpose(dn_im).convert("RGB")
        bw, bh = canvas.size
        dw, dh = donor.size

        boxes = [{"bbox": [float(v) for v in b["bbox"]], "label": str(b.get("label", "object"))} for b in (bg_item.get("boxes") or [])]
        donor_boxes = list(donor_item.get("boxes") or [])
        rng.shuffle(donor_boxes)
        pasted = 0

        for db in donor_boxes:
            if pasted >= max(1, int(max_objects)):
                break
            x1 = max(0, min(dw - 1, int(round(float(db["bbox"][0])))))
            y1 = max(0, min(dh - 1, int(round(float(db["bbox"][1])))))
            x2 = max(x1 + 2, min(dw, int(round(float(db["bbox"][2])))))
            y2 = max(y1 + 2, min(dh, int(round(float(db["bbox"][3])))))
            ow, oh = x2 - x1, y2 - y1
            if ow >= bw or oh >= bh or ow < 4 or oh < 4:
                continue
            placed_box: list[float] | None = None
            for _ in range(20):
                px = rng.randint(0, bw - ow)
                py = rng.randint(0, bh - oh)
                cand = [float(px), float(py), float(px + ow), float(py + oh)]
                if all(_box_iou_xyxy(cand, eb["bbox"]) <= float(max_overlap_iou) for eb in boxes):
                    placed_box = cand
                    break
            if placed_box is not None:
                crop = donor.crop((x1, y1, x2, y2))
                canvas.paste(crop, (int(placed_box[0]), int(placed_box[1])))
                boxes.append({"bbox": [round(v, 2) for v in placed_box], "label": str(db.get("label", "object")), "pasted": True})
                pasted += 1

    output_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(output_path)
    return {
        "operation": "augment.copy_paste",
        "width": bw,
        "height": bh,
        "pasted_objects": pasted,
        "boxes_count": len(boxes),
        "boxes": boxes,
        "output_path": str(output_path.resolve()),
    }


def augment_obb_rotate(
    image_path: Path,
    obb_boxes: list[dict[str, Any]],
    *,
    angle_deg: float,
    output_path: Path,
    expand: bool = True,
) -> dict[str, Any]:
    """Angle-safe Oriented Bounding Box (OBB) rotation transforming both pixels and rotated box
    coordinates/angles cleanly without clipping corners.

    Each OBB box: {"cx", "cy", "w", "h", "angle_deg", "label"} (clockwise image-space degrees).
    """
    import cv2

    with Image.open(image_path) as im:
        rgb = np.asarray(ImageOps.exif_transpose(im).convert("RGB"))
    h, w = rgb.shape[:2]
    cx0, cy0 = w / 2.0, h / 2.0

    # OpenCV getRotationMatrix2D uses counter-clockwise positive angle; map clockwise angle_deg cleanly
    rot_ccw = -float(angle_deg)
    M = cv2.getRotationMatrix2D((cx0, cy0), rot_ccw, 1.0)
    if expand:
        cos_a = abs(float(M[0, 0]))
        sin_a = abs(float(M[0, 1]))
        new_w = int(math.ceil(h * sin_a + w * cos_a))
        new_h = int(math.ceil(h * cos_a + w * sin_a))
        M[0, 2] += (new_w / 2.0) - cx0
        M[1, 2] += (new_h / 2.0) - cy0
    else:
        new_w, new_h = w, h

    rotated = cv2.warpAffine(rgb, M, (new_w, new_h), flags=cv2.INTER_LINEAR, borderValue=(114, 114, 114))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(rotated, mode="RGB").save(output_path)

    transformed: list[dict[str, Any]] = []
    for rb in obb_boxes:
        bcx, bcy = float(rb["cx"]), float(rb["cy"])
        bw, bh = float(rb["w"]), float(rb["h"])
        bang = float(rb.get("angle_deg", 0.0))

        # Transform exact 4 corners via affine matrix M
        rad = math.radians(bang)
        ca, sa = math.cos(rad), math.sin(rad)
        dx, dy = bw / 2.0, bh / 2.0
        local_corners = [(-dx, -dy), (dx, -dy), (dx, dy), (-dx, dy)]
        orig_pts = np.array([[bcx + x * ca - y * sa, bcy + x * sa + y * ca, 1.0] for x, y in local_corners], dtype=np.float64)
        new_pts = (orig_pts @ M.T)
        ncx = float(np.mean(new_pts[:, 0]))
        ncy = float(np.mean(new_pts[:, 1]))
        new_angle = ((bang + float(angle_deg) + 180.0) % 360.0) - 180.0
        corners_clipped = bool(
            np.any(new_pts[:, 0] < -1e-3)
            or np.any(new_pts[:, 0] > new_w + 1e-3)
            or np.any(new_pts[:, 1] < -1e-3)
            or np.any(new_pts[:, 1] > new_h + 1e-3)
        )
        transformed.append(
            {
                "label": str(rb.get("label", "object")),
                "cx": round(ncx, 3),
                "cy": round(ncy, 3),
                "w": round(bw, 3),
                "h": round(bh, 3),
                "angle_deg": round(new_angle, 3),
                "corners": [[round(float(p[0]), 2), round(float(p[1]), 2)] for p in new_pts],
                "corners_clipped": corners_clipped,
            }
        )

    return {
        "operation": "augment.obb_rotate",
        "angle_deg": float(angle_deg),
        "expand": expand,
        "orig_size": [w, h],
        "new_size": [new_w, new_h],
        "any_corners_clipped": any(b["corners_clipped"] for b in transformed),
        "obb_boxes": transformed,
        "output_path": str(output_path.resolve()),
    }
