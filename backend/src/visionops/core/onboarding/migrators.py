"""1-Command External Dataset Migrators (`ocucycle import-from`).

Imports datasets directly from:
- ``fiftyone``: FiftyOne exported directories (``samples.json`` + ``data/``, or COCO export)
- ``roboflow``: Roboflow COCO or YOLO ``.zip`` / directory exports (with ``data.yaml``)
- ``label_studio``: Label Studio JSON task exports (rectanglelabels, polygonlabels, choices)
- ``cvat``: CVAT XML 1.1 backup ``.xml`` or ``.zip`` archives

All archives pass through Stage 5 ``safe_extract_archive`` (Zip-Slip / Tar-Slip / symlink /
decompression-bomb protection) before importing media into an isolated OcuCycle project and
committing canonical annotations into Git VisionVCS.
"""

from __future__ import annotations

import json
import re
import shutil
import tempfile
from pathlib import Path
from typing import Any, Literal

import yaml
from PIL import Image

from visionops.config import Settings
from visionops.core.datasets.formats import import_cvat_xml
from visionops.core.security.guards import safe_extract_archive
from visionops.storage.annotations import default_ontology, import_coco_annotations
from visionops.storage.catalog import DEFAULT_PROJECT_ID, MediaCatalog
from visionops.storage.roots import ALLOWED_IMAGE_EXTENSIONS
from visionops.storage.sharding import ContentAddressedBlobStore
from visionops.storage.vcs import VisionVCSRepo

MigratorSource = Literal["fiftyone", "roboflow", "label_studio", "cvat"]
SUPPORTED_MIGRATOR_SOURCES: tuple[str, ...] = ("fiftyone", "roboflow", "label_studio", "cvat")

_ARCHIVE_SUFFIXES = (".zip", ".tar", ".tar.gz", ".tgz", ".tar.bz2", ".tar.xz")


def _slugify(value: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", (value or "imported").lower()).strip("-")
    return (slug or "imported")[:48]


def _image_size(path: Path) -> tuple[int, int]:
    try:
        with Image.open(path) as im:
            return int(im.width), int(im.height)
    except Exception:
        return 0, 0


def _index_images_in_dir(root: Path) -> dict[str, Path]:
    by_rel: dict[str, Path] = {}
    by_name: dict[str, Path] = {}
    if not root.is_dir():
        return {}
    for p in sorted(root.rglob("*")):
        if not p.is_file() or p.is_symlink():
            continue
        if p.suffix.lower() not in ALLOWED_IMAGE_EXTENSIONS:
            continue
        rel = p.relative_to(root).as_posix()
        by_rel[rel] = p
        by_name.setdefault(p.name, p)
    return {**by_name, **by_rel}


def _resolve_media_file(raw_ref: str, search_root: Path, lookup: dict[str, Path]) -> Path | None:
    if not raw_ref:
        return None
    cleaned = raw_ref.strip()
    if cleaned.startswith("file://"):
        cleaned = cleaned[7:]
    if "?d=" in cleaned:
        # Label Studio local-files URL format: /data/local-files/?d=images/foo.jpg
        cleaned = cleaned.split("?d=", 1)[1]
    cleaned = cleaned.lstrip("/").replace("\\", "/")
    if cleaned in lookup:
        return lookup[cleaned]
    base = Path(cleaned).name
    if base in lookup:
        return lookup[base]
    candidate = (search_root / cleaned)
    if candidate.is_file():
        return candidate
    direct = Path(raw_ref)
    if direct.is_absolute() and direct.is_file():
        return direct
    return None


def _parse_fiftyone(root: Path) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Parse FiftyOne FiftyOneDataset (`samples.json`) or FiftyOne COCO export (`labels.json`)."""
    search_root = root if root.is_dir() else root.parent
    lookup = _index_images_in_dir(search_root)

    samples_json = root if (root.is_file() and root.name.endswith(".json")) else (search_root / "samples.json")
    if not samples_json.is_file():
        # Check nested subdirectory (common in zipped exports) or COCO labels.json
        for cand in sorted(search_root.rglob("samples.json")):
            samples_json = cand
            search_root = cand.parent
            lookup = _index_images_in_dir(search_root)
            break

    if not samples_json.is_file():
        coco_cand = next(iter(sorted(search_root.rglob("labels.json"))), None)
        if coco_cand is None:
            coco_cand = next(iter(sorted(search_root.rglob("*.json"))), None)
        if coco_cand is not None and coco_cand.is_file():
            data = json.loads(coco_cand.read_text(encoding="utf-8"))
            if isinstance(data, dict) and "images" in data and "annotations" in data:
                per_sample, ont = import_coco_annotations(data)
                records: list[dict[str, Any]] = []
                for fname, info in per_sample.items():
                    src = _resolve_media_file(fname, coco_cand.parent, lookup)
                    records.append(
                        {
                            "sample_name": Path(fname).name,
                            "source_file": src,
                            "split": "train",
                            "width": info.get("width", 0),
                            "height": info.get("height", 0),
                            "annotations": info.get("annotations", []),
                            "metadata": {"imported_from": "fiftyone_coco"},
                        }
                    )
                return records, ont.get("classes", [])
        raise ValueError(f"Could not find FiftyOne samples.json or labels.json under {root}")

    payload = json.loads(samples_json.read_text(encoding="utf-8"))
    raw_samples = payload.get("samples", payload) if isinstance(payload, dict) else payload
    if not isinstance(raw_samples, list):
        raise ValueError("Invalid FiftyOne samples.json structure: expected list of samples.")

    class_names: list[str] = []
    seen_classes: set[str] = set()
    records = []

    for idx, item in enumerate(raw_samples):
        if not isinstance(item, dict):
            continue
        fp = str(item.get("filepath") or item.get("filename") or f"sample_{idx:05d}.jpg")
        src = _resolve_media_file(fp, search_root, lookup)
        meta_obj = item.get("metadata") or {}
        w = int(meta_obj.get("width") or 0)
        h = int(meta_obj.get("height") or 0)
        if (w <= 0 or h <= 0) and src is not None:
            w, h = _image_size(src)

        tags = [str(t) for t in (item.get("tags") or [])]
        split = "train"
        for tag in tags:
            tl = tag.lower()
            if tl in ("val", "validation", "valid"):
                split = "val"
            elif tl == "test":
                split = "test"
            elif tl == "train":
                split = "train"

        anns: list[dict[str, Any]] = []
        # Support FiftyOne ground_truth / detections fields
        for field_name in ("ground_truth", "detections", "predictions", "labels"):
            field_val = item.get(field_name)
            if not isinstance(field_val, dict):
                continue
            dets = field_val.get("detections")
            if isinstance(dets, list):
                for det in dets:
                    if not isinstance(det, dict):
                        continue
                    lbl = str(det.get("label") or "object").strip() or "object"
                    if lbl not in seen_classes:
                        seen_classes.add(lbl)
                        class_names.append(lbl)
                    bb = det.get("bounding_box") or det.get("bbox")
                    if isinstance(bb, list) and len(bb) == 4:
                        # FiftyOne bounding_box is normalized [x, y, w, h] in [0, 1]
                        bx, by, bw, bh = [float(v) for v in bb]
                        if max(bx, by, bw, bh) <= 1.05 and w > 0 and h > 0:
                            x1, y1 = bx * w, by * h
                            x2, y2 = (bx + bw) * w, (by + bh) * h
                        else:
                            x1, y1, x2, y2 = bx, by, bx + bw, by + bh
                        anns.append(
                            {
                                "class_name": lbl,
                                "label": lbl,
                                "bbox_xyxy": [round(x1, 2), round(y1, 2), round(x2, 2), round(y2, 2)],
                                **({"score": float(det["confidence"])} if det.get("confidence") is not None else {}),
                            }
                        )
            elif "label" in field_val and isinstance(field_val["label"], str):
                lbl = field_val["label"].strip()
                if lbl and lbl not in seen_classes:
                    seen_classes.add(lbl)
                    class_names.append(lbl)

        records.append(
            {
                "sample_name": Path(fp).name,
                "source_file": src,
                "split": split,
                "width": w,
                "height": h,
                "annotations": anns,
                "metadata": {"imported_from": "fiftyone", "tags": tags},
            }
        )

    classes = [{"id": i, "name": n} for i, n in enumerate(class_names)]
    return records, classes


def _parse_roboflow(root: Path) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Parse Roboflow COCO (`_annotations.coco.json`) or YOLO (`data.yaml` + images/labels)."""
    search_root = root if root.is_dir() else root.parent

    # 1. Check Roboflow COCO format first
    coco_files = sorted(search_root.rglob("_annotations.coco.json"))
    if coco_files:
        records: list[dict[str, Any]] = []
        all_classes: dict[str, int] = {}
        for cf in coco_files:
            parent_name = cf.parent.name.lower()
            split = "val" if parent_name in ("valid", "val", "validation") else ("test" if parent_name == "test" else "train")
            lookup = _index_images_in_dir(cf.parent)
            data = json.loads(cf.read_text(encoding="utf-8"))
            per_sample, ont = import_coco_annotations(data)
            for c in ont.get("classes", []):
                all_classes.setdefault(c["name"], len(all_classes))
            for fname, info in per_sample.items():
                src = _resolve_media_file(fname, cf.parent, lookup)
                records.append(
                    {
                        "sample_name": Path(fname).name,
                        "source_file": src,
                        "split": split,
                        "width": info.get("width", 0),
                        "height": info.get("height", 0),
                        "annotations": info.get("annotations", []),
                        "metadata": {"imported_from": "roboflow_coco"},
                    }
                )
        classes = [{"id": idx, "name": name} for name, idx in all_classes.items()]
        return records, classes

    # 2. Roboflow YOLO format (`data.yaml`)
    yaml_path = next(iter(sorted(search_root.rglob("data.yaml"))), None)
    if yaml_path is None:
        yaml_path = next(iter(sorted(search_root.rglob("dataset.yaml"))), None)
    if yaml_path is None:
        raise ValueError(f"Could not find Roboflow _annotations.coco.json or data.yaml under {root}")

    base_dir = yaml_path.parent
    cfg_data = yaml.safe_load(yaml_path.read_text(encoding="utf-8")) or {}
    raw_names = cfg_data.get("names") or []
    if isinstance(raw_names, dict):
        names_map = {int(k): str(v) for k, v in raw_names.items()}
    else:
        names_map = {i: str(n) for i, n in enumerate(raw_names)}
    classes = [{"id": cid, "name": cname} for cid, cname in sorted(names_map.items())]

    records = []
    for folder_name, canonical_split in (("train", "train"), ("valid", "val"), ("val", "val"), ("test", "test")):
        img_dir = base_dir / folder_name / "images"
        lbl_dir = base_dir / folder_name / "labels"
        if not img_dir.is_dir():
            continue
        for img_path in sorted(img_dir.iterdir()):
            if not img_path.is_file() or img_path.suffix.lower() not in ALLOWED_IMAGE_EXTENSIONS:
                continue
            w, h = _image_size(img_path)
            lbl_file = lbl_dir / f"{img_path.stem}.txt"
            anns: list[dict[str, Any]] = []
            if lbl_file.is_file():
                for line in lbl_file.read_text(encoding="utf-8").splitlines():
                    parts = line.strip().split()
                    if len(parts) < 5:
                        continue
                    cid = int(float(parts[0]))
                    cname = names_map.get(cid, f"class_{cid}")
                    if len(parts) == 5:
                        cx, cy, bw, bh = [float(v) for v in parts[1:5]]
                        x1 = (cx - bw / 2.0) * w
                        y1 = (cy - bh / 2.0) * h
                        x2 = (cx + bw / 2.0) * w
                        y2 = (cy + bh / 2.0) * h
                        anns.append(
                            {"class_name": cname, "label": cname, "bbox_xyxy": [round(x1, 2), round(y1, 2), round(x2, 2), round(y2, 2)]}
                        )
                    elif len(parts) >= 7 and (len(parts) - 1) % 2 == 0:
                        coords = [float(v) for v in parts[1:]]
                        pts = [[round(coords[k] * w, 2), round(coords[k + 1] * h, 2)] for k in range(0, len(coords), 2)]
                        xs = [p[0] for p in pts]
                        ys = [p[1] for p in pts]
                        anns.append(
                            {
                                "class_name": cname,
                                "label": cname,
                                "bbox_xyxy": [min(xs), min(ys), max(xs), max(ys)],
                                "polygon": pts,
                            }
                        )
            records.append(
                {
                    "sample_name": img_path.name,
                    "source_file": img_path,
                    "split": canonical_split,
                    "width": w,
                    "height": h,
                    "annotations": anns,
                    "metadata": {"imported_from": "roboflow_yolo"},
                }
            )
    return records, classes


def _parse_label_studio(root: Path) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Parse Label Studio JSON task export (rectanglelabels, polygonlabels, choices)."""
    search_root = root if root.is_dir() else root.parent
    lookup = _index_images_in_dir(search_root)

    if root.is_file():
        json_file = root
    else:
        json_file = next(iter(sorted(search_root.rglob("*.json"))), None)
        if json_file is None:
            raise ValueError(f"No Label Studio .json export file found under {root}")

    tasks = json.loads(json_file.read_text(encoding="utf-8"))
    if isinstance(tasks, dict) and "tasks" in tasks:
        tasks = tasks["tasks"]
    if not isinstance(tasks, list):
        raise ValueError("Invalid Label Studio JSON export: expected list of task objects.")

    class_names: list[str] = []
    seen_classes: set[str] = set()
    records: list[dict[str, Any]] = []

    for idx, task in enumerate(tasks):
        if not isinstance(task, dict):
            continue
        data = task.get("data") or {}
        img_ref = str(data.get("image") or data.get("img") or data.get("filepath") or f"task_{idx:05d}.jpg")
        src = _resolve_media_file(img_ref, search_root, lookup)
        w, h = _image_size(src) if src is not None else (0, 0)

        anns: list[dict[str, Any]] = []
        tags: list[str] = []
        ann_blocks = task.get("annotations") or task.get("predictions") or []
        for block in ann_blocks:
            if not isinstance(block, dict):
                continue
            for res in block.get("result") or []:
                if not isinstance(res, dict):
                    continue
                ow = int(res.get("original_width") or w or 1000)
                oh = int(res.get("original_height") or h or 1000)
                if w <= 0:
                    w = ow
                if h <= 0:
                    h = oh
                val = res.get("value") or {}
                rtype = str(res.get("type") or "").lower()
                if rtype == "rectanglelabels" or "rectanglelabels" in val:
                    lbls = val.get("rectanglelabels") or ["object"]
                    lbl = str(lbls[0])
                    if lbl not in seen_classes:
                        seen_classes.add(lbl)
                        class_names.append(lbl)
                    x1 = float(val.get("x", 0.0)) / 100.0 * ow
                    y1 = float(val.get("y", 0.0)) / 100.0 * oh
                    x2 = x1 + float(val.get("width", 0.0)) / 100.0 * ow
                    y2 = y1 + float(val.get("height", 0.0)) / 100.0 * oh
                    anns.append({"class_name": lbl, "label": lbl, "bbox_xyxy": [round(x1, 2), round(y1, 2), round(x2, 2), round(y2, 2)]})
                elif rtype == "polygonlabels" or "polygonlabels" in val:
                    lbls = val.get("polygonlabels") or ["object"]
                    lbl = str(lbls[0])
                    if lbl not in seen_classes:
                        seen_classes.add(lbl)
                        class_names.append(lbl)
                    pts = [
                        [round(float(pt[0]) / 100.0 * ow, 2), round(float(pt[1]) / 100.0 * oh, 2)]
                        for pt in (val.get("points") or [])
                        if isinstance(pt, (list, tuple)) and len(pt) >= 2
                    ]
                    if pts:
                        xs = [p[0] for p in pts]
                        ys = [p[1] for p in pts]
                        anns.append(
                            {"class_name": lbl, "label": lbl, "bbox_xyxy": [min(xs), min(ys), max(xs), max(ys)], "polygon": pts}
                        )
                elif rtype == "choices" or "choices" in val:
                    tags.extend(str(c) for c in (val.get("choices") or []))

        records.append(
            {
                "sample_name": Path(img_ref.split("?d=")[-1]).name,
                "source_file": src,
                "split": "train",
                "width": w,
                "height": h,
                "annotations": anns,
                "metadata": {"imported_from": "label_studio", "task_id": task.get("id"), "choices": tags},
            }
        )

    classes = [{"id": i, "name": n} for i, n in enumerate(class_names)]
    return records, classes


def _parse_cvat(root: Path) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Parse CVAT XML 1.1 (`annotations.xml` or single `.xml` + optional `images/`)."""
    search_root = root if root.is_dir() else root.parent
    lookup = _index_images_in_dir(search_root)

    if root.is_file():
        xml_file = root
    else:
        xml_file = search_root / "annotations.xml"
        if not xml_file.is_file():
            xml_file = next(iter(sorted(search_root.rglob("*.xml"))), None)
        if xml_file is None or not xml_file.is_file():
            raise ValueError(f"No CVAT XML annotation file found under {root}")

    samples_dict, ont = import_cvat_xml(xml_file.read_text(encoding="utf-8"))
    records: list[dict[str, Any]] = []
    for sid, entry in samples_dict.items():
        src = _resolve_media_file(sid, xml_file.parent, lookup)
        records.append(
            {
                "sample_name": Path(sid).name,
                "source_file": src,
                "split": "train",
                "width": int(entry.get("width") or 0),
                "height": int(entry.get("height") or 0),
                "annotations": list(entry.get("annotations") or []),
                "metadata": {"imported_from": "cvat"},
            }
        )
    return records, list(ont.get("classes") or [])


def import_external_dataset(
    cfg: Settings,
    catalog: MediaCatalog,
    *,
    source_type: MigratorSource,
    source_path: Path,
    project_name: str | None = None,
    project_slug: str | None = None,
    project_id: str | None = None,
    dataset_subdir: str = "",
    commit_message: str | None = None,
) -> dict[str, Any]:
    """Import a FiftyOne, Roboflow, Label Studio, or CVAT dataset into an isolated project + VisionVCS commit."""
    src_type = str(source_type).strip().lower()
    if src_type not in SUPPORTED_MIGRATOR_SOURCES:
        raise ValueError(f"Unsupported migrator source {source_type!r}. Supported: {SUPPORTED_MIGRATOR_SOURCES}")

    src_path = Path(source_path).resolve()
    if not src_path.exists():
        raise FileNotFoundError(f"Import source does not exist: {src_path}")

    temp_ctx: tempfile.TemporaryDirectory[str] | None = None
    working_source = src_path
    try:
        if src_path.is_file() and src_path.name.lower().endswith(_ARCHIVE_SUFFIXES):
            temp_ctx = tempfile.TemporaryDirectory(prefix="ocucycle_import_")
            extracted_root = Path(temp_ctx.name)
            safe_extract_archive(src_path, extracted_root)
            working_source = extracted_root

        if src_type == "fiftyone":
            records, classes = _parse_fiftyone(working_source)
        elif src_type == "roboflow":
            records, classes = _parse_roboflow(working_source)
        elif src_type == "label_studio":
            records, classes = _parse_label_studio(working_source)
        else:
            records, classes = _parse_cvat(working_source)

        if not records:
            raise ValueError(f"No samples found in {src_type} export at {src_path}")

        # Resolve or create isolated target OcuCycle project
        if project_id:
            project = catalog.get_project(project_id)
            if project is None:
                raise ValueError(f"Target project not found: {project_id!r}")
        else:
            clean_stem = src_path.stem.replace(".tar", "")
            p_name = (project_name or f"Import {src_type.title()} — {clean_stem}").strip()
            p_slug = _slugify(project_slug or f"{src_type}-{clean_stem}")
            existing = catalog.get_project(p_slug)
            if existing is None:
                for p in catalog.list_projects():
                    if p.get("slug") == p_slug:
                        existing = p
                        break
            project = existing or catalog.create_project(
                name=p_name,
                slug=p_slug,
                description=f"Imported via `ocucycle import-from {src_type}` from {src_path.name}",
            )

        pid = project["id"]
        rm = catalog.get_root_manager(pid)
        subdir = (dataset_subdir or f"imported_{src_type}").strip("/")
        dest_root = rm.resolve("output", subdir, require_writable=True)
        dest_root.mkdir(parents=True, exist_ok=True)

        copied_media = 0
        staged_samples: list[dict[str, Any]] = []
        split_counts: dict[str, int] = {}

        for rec in records:
            sp = str(rec.get("split") or "train")
            split_counts[sp] = split_counts.get(sp, 0) + 1
            sample_name = Path(str(rec["sample_name"])).name
            rel_path = f"{subdir}/{sp}/{sample_name}"
            src_file: Path | None = rec.get("source_file")
            dst_file = dest_root / sp / sample_name
            source_path_for_vcs: str | None = None
            if src_file is not None and src_file.is_file():
                dst_file.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(src_file, dst_file)
                copied_media += 1
                source_path_for_vcs = str(dst_file)

            anns = list(rec.get("annotations") or [])
            staged_item: dict[str, Any] = {
                "sample_id": rel_path,
                "root_alias": "output",
                "relative_path": rel_path,
                "split": sp,
                "label_state": "annotated" if anns else "unlabeled",
                "annotations": anns,
                "metadata": {
                    "width": int(rec.get("width") or 0),
                    "height": int(rec.get("height") or 0),
                    **(rec.get("metadata") or {}),
                },
            }
            if source_path_for_vcs:
                staged_item["source_path"] = source_path_for_vcs
            staged_samples.append(staged_item)

        scan_res = catalog.scan_directory_streaming(project_id=pid, root_alias="output", media_type="all")

        art_dir = Path(project["artifacts_root_path"]).resolve() if pid != DEFAULT_PROJECT_ID else cfg.state_dir.resolve()
        vcs = VisionVCSRepo(art_dir / "visionvcs", blob_store=ContentAddressedBlobStore(art_dir / "blob_store"))
        if classes:
            vcs.update_ontology(classes)
        else:
            vcs.update_ontology(default_ontology()["classes"])
        vcs.stage_samples(staged_samples)
        commit = vcs.commit(
            message=commit_message or f"Imported {src_type} dataset ({len(staged_samples)} samples)",
            author=f"migrator:{src_type}",
            allow_empty=True,
        )

        total_annotations = sum(len(s["annotations"]) for s in staged_samples)
        return {
            "status": "imported",
            "source_type": src_type,
            "source_path": str(src_path),
            "project": project,
            "output_relative_dir": subdir,
            "samples_imported": len(staged_samples),
            "media_files_copied": copied_media,
            "annotations_imported": total_annotations,
            "splits": split_counts,
            "classes": [c["name"] for c in classes],
            "catalog_indexed": scan_res.get("scanned_files", 0),
            "vcs_commit_id": commit.get("commit_id"),
        }
    finally:
        if temp_ctx is not None:
            temp_ctx.cleanup()
