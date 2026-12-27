"""Pure-Python Image Studio transforms with coordinate provenance (VO-003 / AT-06)."""

from __future__ import annotations

import csv
import json
import os
import shutil
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

from PIL import Image, ImageOps

from visionops import __version__
from visionops.core.video.naming import sanitize_filename_component


@dataclass(frozen=True)
class ImageTransformConfig:
    resize_mode: str = "none"  # "none" | "exact" | "fit" | "letterbox"
    width: int | None = None
    height: int | None = None
    rotate_deg: int = 0  # 0 | 90 | 180 | 270
    flip_horizontal: bool = False
    flip_vertical: bool = False
    color_mode: str = "keep"  # "keep" | "rgb" | "grayscale"
    output_format: str = "jpg"  # "jpg" | "png" | "webp"
    quality: int = 90


@dataclass(frozen=True)
class TransformProvenance:
    orig_width: int
    orig_height: int
    out_width: int
    out_height: int
    scale_x: float
    scale_y: float
    pad_left: int
    pad_top: int
    rotate_deg: int
    flip_horizontal: bool
    flip_vertical: bool


def transform_single_image(
    img: Image.Image,
    config: ImageTransformConfig,
) -> tuple[Image.Image, TransformProvenance]:
    # Respect EXIF orientation first
    work = ImageOps.exif_transpose(img)
    orig_w, orig_h = work.size

    if config.rotate_deg in {90, 180, 270}:
        # PIL rotate is counter-clockwise; negative for clockwise
        work = work.rotate(-config.rotate_deg, expand=True)

    if config.flip_horizontal:
        work = ImageOps.mirror(work)
    if config.flip_vertical:
        work = ImageOps.flip(work)

    pre_resize_w, pre_resize_h = work.size
    scale_x = 1.0
    scale_y = 1.0
    pad_left = 0
    pad_top = 0

    if config.resize_mode != "none" and config.width and config.height:
        tw, th = max(1, int(config.width)), max(1, int(config.height))
        if config.resize_mode == "exact":
            scale_x = tw / pre_resize_w
            scale_y = th / pre_resize_h
            work = work.resize((tw, th), Image.Resampling.BILINEAR)
        elif config.resize_mode == "fit":
            scale = min(tw / pre_resize_w, th / pre_resize_h)
            nw, nh = max(1, round(pre_resize_w * scale)), max(1, round(pre_resize_h * scale))
            scale_x = nw / pre_resize_w
            scale_y = nh / pre_resize_h
            work = work.resize((nw, nh), Image.Resampling.BILINEAR)
        elif config.resize_mode == "letterbox":
            scale = min(tw / pre_resize_w, th / pre_resize_h)
            nw, nh = max(1, round(pre_resize_w * scale)), max(1, round(pre_resize_h * scale))
            scale_x = nw / pre_resize_w
            scale_y = nh / pre_resize_h
            resized = work.resize((nw, nh), Image.Resampling.BILINEAR)
            canvas_mode = "L" if work.mode == "L" else "RGB"
            canvas = Image.new(canvas_mode, (tw, th), color=0)
            pad_left = (tw - nw) // 2
            pad_top = (th - nh) // 2
            canvas.paste(resized.convert(canvas_mode), (pad_left, pad_top))
            work = canvas
        else:
            raise ValueError(f"Unsupported resize_mode: {config.resize_mode!r}")

    if config.color_mode == "grayscale":
        work = work.convert("L")
    elif config.color_mode == "rgb":
        work = work.convert("RGB")

    out_w, out_h = work.size
    prov = TransformProvenance(
        orig_width=orig_w,
        orig_height=orig_h,
        out_width=out_w,
        out_height=out_h,
        scale_x=round(scale_x, 6),
        scale_y=round(scale_y, 6),
        pad_left=pad_left,
        pad_top=pad_top,
        rotate_deg=config.rotate_deg,
        flip_horizontal=config.flip_horizontal,
        flip_vertical=config.flip_vertical,
    )
    return work, prov


def map_point_to_original(x: float, y: float, prov: TransformProvenance) -> tuple[float, float]:
    """Inverse-map a point from transformed image space back to pre-transform space (for resize/letterbox)."""
    ux = (x - prov.pad_left) / prov.scale_x if prov.scale_x else x
    uy = (y - prov.pad_top) / prov.scale_y if prov.scale_y else y
    return (round(ux, 4), round(uy, 4))


def transform_image_batch(
    sources: list[tuple[Path, str]],
    output_dir: Path,
    config: ImageTransformConfig,
    *,
    is_cancelled: Callable[[], bool] | None = None,
    on_progress: Callable[[int, int], None] | None = None,
) -> dict:
    started = time.perf_counter()
    output_dir.mkdir(parents=True, exist_ok=True)
    staging_dir = output_dir / f".staging_{int(time.time() * 1000)}"
    staging_dir.mkdir(parents=True, exist_ok=True)

    ext = config.output_format.lower().lstrip(".")
    if ext not in {"jpg", "jpeg", "png", "webp"}:
        ext = "jpg"
    pil_fmt = "JPEG" if ext in {"jpg", "jpeg"} else ext.upper()

    records: list[dict] = []
    # Pre-assign collision-free output names deterministically so parallel workers never collide
    planned_names: list[tuple[int, Path, str, str]] = []
    used_names: set[str] = set()
    for idx, (src_path, rel_src) in enumerate(sources):
        safe_stem = sanitize_filename_component(src_path.stem, fallback=f"img_{idx:05d}")
        out_name = f"{safe_stem}.{ext}"
        if out_name in used_names or (output_dir / out_name).exists():
            out_name = f"{safe_stem}_{idx:05d}.{ext}"
        used_names.add(out_name)
        planned_names.append((idx, src_path, rel_src, out_name))

    def _process_one(item: tuple[int, Path, str, str]) -> dict:
        idx, src_path, rel_src, out_name = item
        if is_cancelled and is_cancelled():
            raise InterruptedError("Image transform cancelled by user")
        with Image.open(src_path) as im:
            out_im, prov = transform_single_image(im, config)
            if pil_fmt == "JPEG" and out_im.mode not in {"RGB", "L"}:
                out_im = out_im.convert("RGB")
            elif pil_fmt == "WEBP" and out_im.mode not in {"RGB", "RGBA", "L"}:
                out_im = out_im.convert("RGB")
            elif pil_fmt == "PNG" and out_im.mode == "CMYK":
                out_im = out_im.convert("RGB")

            tmp_file = staging_dir / out_name
            save_kwargs: dict = {}
            if pil_fmt == "JPEG":
                save_kwargs = {"quality": max(1, min(100, int(config.quality)))}
            elif pil_fmt == "WEBP":
                save_kwargs = {"quality": max(1, min(100, int(config.quality))), "method": 4}
            elif pil_fmt == "PNG":
                save_kwargs = {"compress_level": 3}
            out_im.save(tmp_file, format=pil_fmt, **save_kwargs)
            final_path = output_dir / out_name
            tmp_file.replace(final_path)

        return {
            "index": idx,
            "source_relative_path": rel_src,
            "output_filename": out_name,
            "orig_width": prov.orig_width,
            "orig_height": prov.orig_height,
            "out_width": prov.out_width,
            "out_height": prov.out_height,
            "scale_x": prov.scale_x,
            "scale_y": prov.scale_y,
            "pad_left": prov.pad_left,
            "pad_top": prov.pad_top,
            "size_bytes": final_path.stat().st_size,
            "format": ext,
        }

    try:
        if len(planned_names) >= 8:
            workers = max(2, min(8, os.cpu_count() or 4))
            done = 0
            with ThreadPoolExecutor(max_workers=workers) as pool:
                for rec in pool.map(_process_one, planned_names):
                    records.append(rec)
                    done += 1
                    if on_progress and (done % 4 == 0 or done == len(planned_names)):
                        on_progress(done, len(planned_names))
        else:
            for item in planned_names:
                rec = _process_one(item)
                records.append(rec)
                if on_progress:
                    on_progress(len(records), len(planned_names))

        elapsed = round(time.perf_counter() - started, 4)
        now_utc = datetime.now(timezone.utc).isoformat()

        manifest = {
            "schema_version": 1,
            "app_version": __version__,
            "operation": "image.transform",
            "created_at_utc": now_utc,
            "config": asdict(config),
            "images_processed": len(records),
            "elapsed_seconds": elapsed,
            "images": records,
        }

        tmp_json = staging_dir / "manifest.json"
        tmp_json.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        tmp_json.replace(output_dir / "manifest.json")

        tmp_csv = staging_dir / "manifest.csv"
        fieldnames = [
            "index", "source_relative_path", "output_filename",
            "orig_width", "orig_height", "out_width", "out_height",
            "scale_x", "scale_y", "pad_left", "pad_top", "size_bytes", "format",
        ]
        with tmp_csv.open("w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(records)
        tmp_csv.replace(output_dir / "manifest.csv")

        tmp_complete = staging_dir / "COMPLETE.json"
        tmp_complete.write_text(
            json.dumps({"completed_at_utc": now_utc, "images_processed": len(records)}, indent=2),
            encoding="utf-8",
        )
        tmp_complete.replace(output_dir / "COMPLETE.json")

        return {
            "total_images_processed": len(records),
            "elapsed_seconds": elapsed,
            "output_dir": str(output_dir),
        }
    finally:
        shutil.rmtree(staging_dir, ignore_errors=True)
