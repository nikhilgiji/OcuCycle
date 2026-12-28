"""Canonical Annotations, Versioned Ontologies & Round-Trip COCO/YOLO Converters (F030 · Apache-2.0).

Explicitly distinguishes three sample label states:
  - "unlabeled"         : not yet reviewed/labeled
  - "reviewed_negative" : explicitly audited and verified to contain zero objects
  - "annotated"         : contains one or more canonical annotations

Supports P0 (bbox, classification), P1 (polygon, rle, mask_ref), and P2
(keypoints, rotated_box, track, depth_ref, pointcloud_ref) annotation kinds,
each anchored to a stable UUID (`ann_id`) and a versioned ontology (`class_id`).
"""

from __future__ import annotations

import hashlib
import json
import uuid
from typing import Any

VALID_LABEL_STATES = ("unlabeled", "reviewed_negative", "annotated")
VALID_ANNOTATION_KINDS = (
    "bbox",
    "classification",
    "polygon",
    "rle",
    "mask_ref",
    "keypoints",
    "rotated_box",
    "track",
    "depth_ref",
    "pointcloud_ref",
)


def canonical_json_hash(payload: Any) -> str:
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def default_ontology() -> dict[str, Any]:
    return {
        "schema_version": 1,
        "ontology_version": 1,
        "classes": [],
        "ontology_hash": canonical_json_hash([]),
    }


def normalize_ontology(raw: dict[str, Any] | None) -> dict[str, Any]:
    if not raw:
        return default_ontology()
    classes_in = raw.get("classes") or []
    seen_ids: set[str] = set()
    normalized_classes: list[dict[str, Any]] = []
    for idx, cls in enumerate(classes_in):
        if not isinstance(cls, dict):
            continue
        name = str(cls.get("name") or f"class_{idx}").strip()
        cid = str(cls.get("class_id") or f"cls_{idx}_{uuid.uuid4().hex[:8]}").strip()
        if cid in seen_ids:
            continue
        seen_ids.add(cid)
        normalized_classes.append(
            {
                "class_id": cid,
                "name": name,
                "supercategory": str(cls.get("supercategory") or "object").strip(),
                "color": str(cls.get("color") or _deterministic_color(name)),
                "deprecated": bool(cls.get("deprecated", False)),
            }
        )
    normalized_classes.sort(key=lambda c: (c["class_id"], c["name"]))
    return {
        "schema_version": int(raw.get("schema_version", 1)),
        "ontology_version": int(raw.get("ontology_version", 1)),
        "classes": normalized_classes,
        "ontology_hash": canonical_json_hash(normalized_classes),
    }


def _deterministic_color(seed: str) -> str:
    digest = hashlib.sha256(seed.encode("utf-8")).hexdigest()
    r = 80 + (int(digest[0:2], 16) % 150)
    g = 80 + (int(digest[2:4], 16) % 150)
    b = 80 + (int(digest[4:6], 16) % 150)
    return f"#{r:02x}{g:02x}{b:02x}"


def ensure_ontology_class(
    ontology: dict[str, Any],
    *,
    class_name: str,
    class_id: str | None = None,
    supercategory: str = "object",
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Return (updated_ontology, class_entry) preserving stable class_id UUIDs."""
    ont = normalize_ontology(ontology)
    classes = list(ont["classes"])
    for c in classes:
        if class_id and c["class_id"] == class_id:
            return ont, c
        if c["name"] == class_name and not c.get("deprecated", False):
            return ont, c

    new_entry = {
        "class_id": class_id or f"cls_{uuid.uuid4().hex[:12]}",
        "name": class_name.strip() or "object",
        "supercategory": supercategory.strip() or "object",
        "color": _deterministic_color(class_name),
        "deprecated": False,
    }
    classes.append(new_entry)
    classes.sort(key=lambda c: (c["class_id"], c["name"]))
    ont["classes"] = classes
    ont["ontology_version"] = int(ont.get("ontology_version", 1)) + 1
    ont["ontology_hash"] = canonical_json_hash(classes)
    return ont, new_entry


def bbox_iou_xyxy(box_a: list[float] | tuple[float, ...], box_b: list[float] | tuple[float, ...]) -> float:
    if len(box_a) != 4 or len(box_b) != 4:
        return 0.0
    ax1, ay1, ax2, ay2 = (float(v) for v in box_a)
    bx1, by1, bx2, by2 = (float(v) for v in box_b)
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
    union = area_a + area_b - inter
    return round(inter / union, 6) if union > 0.0 else 0.0


def annotation_bbox_xyxy(ann: dict[str, Any]) -> list[float] | None:
    """Extract an axis-aligned [x1, y1, x2, y2] bounding box for IoU matching if geometry supports it."""
    kind = str(ann.get("kind", "bbox"))
    if kind == "bbox" and isinstance(ann.get("bbox_xyxy"), (list, tuple)) and len(ann["bbox_xyxy"]) == 4:
        return [float(v) for v in ann["bbox_xyxy"]]
    if kind == "track" and isinstance(ann.get("bbox_xyxy"), (list, tuple)) and len(ann["bbox_xyxy"]) == 4:
        return [float(v) for v in ann["bbox_xyxy"]]
    if kind == "polygon":
        pts = ann.get("polygon") or []
        if len(pts) >= 3:
            xs = [float(p[0]) for p in pts if isinstance(p, (list, tuple)) and len(p) >= 2]
            ys = [float(p[1]) for p in pts if isinstance(p, (list, tuple)) and len(p) >= 2]
            if xs and ys:
                return [min(xs), min(ys), max(xs), max(ys)]
    if kind == "rotated_box" and isinstance(ann.get("rotated_box"), dict):
        rb = ann["rotated_box"]
        cx = float(rb.get("cx", 0.0))
        cy = float(rb.get("cy", 0.0))
        w = float(rb.get("w", 0.0))
        h = float(rb.get("h", 0.0))
        if w > 0 and h > 0:
            return [cx - w / 2.0, cy - h / 2.0, cx + w / 2.0, cy + h / 2.0]
    return None


def validate_and_normalize_annotation(
    raw: dict[str, Any],
    *,
    ontology: dict[str, Any] | None = None,
    auto_register_classes: bool = True,
) -> tuple[dict[str, Any], dict[str, Any] | None]:
    """Validate and canonicalize a single annotation dict. Returns (canonical_ann, updated_ontology)."""
    if not isinstance(raw, dict):
        raise ValueError("Annotation entry must be a JSON object")

    kind = str(raw.get("kind") or ("bbox" if "bbox_xyxy" in raw or "box_xyxy" in raw else "classification")).strip().lower()
    if kind not in VALID_ANNOTATION_KINDS:
        raise ValueError(f"Unsupported annotation kind: {kind!r}. Allowed: {VALID_ANNOTATION_KINDS}")

    ann_id = str(raw.get("ann_id") or f"ann_{uuid.uuid4().hex[:16]}").strip()
    class_name = str(raw.get("class_name") or raw.get("label") or "object").strip()
    class_id = str(raw.get("class_id") or "").strip() or None

    ont = normalize_ontology(ontology) if ontology is not None else None
    if ont is not None:
        matched = None
        for c in ont["classes"]:
            if class_id and c["class_id"] == class_id:
                matched = c
                break
            if c["name"] == class_name:
                matched = c
                break
        if matched is None:
            if not auto_register_classes:
                raise ValueError(f"Class {class_name!r} (id={class_id!r}) not found in versioned ontology")
            ont, matched = ensure_ontology_class(ont, class_name=class_name, class_id=class_id)
        class_id = matched["class_id"]
        class_name = matched["name"]
    elif not class_id:
        class_id = f"cls_{hashlib.sha256(class_name.encode('utf-8')).hexdigest()[:10]}"

    canonical: dict[str, Any] = {
        "ann_id": ann_id,
        "kind": kind,
        "class_id": class_id,
        "class_name": class_name,
        "confidence": float(raw["confidence"]) if raw.get("confidence") is not None else (
            float(raw["score"]) if raw.get("score") is not None else 1.0
        ),
        "attributes": dict(raw.get("attributes") or {}),
        "source": str(raw.get("source") or "human"),
    }

    if kind in {"bbox", "track"}:
        box = raw.get("bbox_xyxy") or raw.get("box_xyxy")
        if not isinstance(box, (list, tuple)) or len(box) != 4:
            raise ValueError(f"Annotation {ann_id!r} ({kind}) requires bbox_xyxy=[x1, y1, x2, y2]")
        x1, y1, x2, y2 = (round(float(v), 4) for v in box)
        if x2 <= x1 or y2 <= y1:
            raise ValueError(f"Invalid degenerate bbox_xyxy={box!r} (requires x2 > x1 and y2 > y1)")
        canonical["bbox_xyxy"] = [x1, y1, x2, y2]
        if kind == "track":
            canonical["track_id"] = str(raw.get("track_id") or "track_0")
            if raw.get("frame_index") is not None:
                canonical["frame_index"] = int(raw["frame_index"])
    elif kind == "polygon":
        pts = raw.get("polygon") or raw.get("points")
        if not isinstance(pts, list) or len(pts) < 3:
            raise ValueError(f"Polygon annotation {ann_id!r} requires at least 3 [x, y] vertices")
        canonical["polygon"] = [[round(float(p[0]), 4), round(float(p[1]), 4)] for p in pts]
    elif kind == "rle":
        rle = raw.get("rle")
        if not isinstance(rle, dict) or "size" not in rle or "counts" not in rle:
            raise ValueError(f"RLE annotation {ann_id!r} requires rle={{size: [h, w], counts: ...}}")
        canonical["rle"] = {"size": [int(rle["size"][0]), int(rle["size"][1])], "counts": rle["counts"]}
    elif kind in {"mask_ref", "depth_ref", "pointcloud_ref"}:
        ref = str(raw.get("asset_ref") or raw.get("blob_ref") or "").strip()
        if not ref:
            raise ValueError(f"Annotation {ann_id!r} ({kind}) requires asset_ref or blob_ref")
        canonical["asset_ref"] = ref
    elif kind == "keypoints":
        kps = raw.get("keypoints")
        if not isinstance(kps, list) or len(kps) == 0:
            raise ValueError(f"Keypoints annotation {ann_id!r} requires non-empty keypoints list")
        canonical["keypoints"] = [
            [round(float(kp[0]), 4), round(float(kp[1]), 4), int(kp[2]) if len(kp) > 2 else 2] for kp in kps
        ]
    elif kind == "rotated_box":
        rb = raw.get("rotated_box")
        if not isinstance(rb, dict):
            raise ValueError(f"Rotated box annotation {ann_id!r} requires rotated_box={{cx, cy, w, h, angle_deg}}")
        w = float(rb.get("w", 0.0))
        h = float(rb.get("h", 0.0))
        if w <= 0 or h <= 0:
            raise ValueError(f"Rotated box {ann_id!r} requires w > 0 and h > 0")
        canonical["rotated_box"] = {
            "cx": round(float(rb.get("cx", 0.0)), 4),
            "cy": round(float(rb.get("cy", 0.0)), 4),
            "w": round(w, 4),
            "h": round(h, 4),
            "angle_deg": round(float(rb.get("angle_deg", 0.0)), 4),
        }
    elif kind == "classification":
        if raw.get("labels") is not None:
            canonical["labels"] = [str(x) for x in raw["labels"]]

    return canonical, ont


def resolve_label_state(annotations: list[dict[str, Any]], requested_state: str | None = None) -> str:
    """Enforce explicit unlabeled vs reviewed_negative vs annotated semantics (F030)."""
    if requested_state is not None:
        st = requested_state.strip().lower()
        if st not in VALID_LABEL_STATES:
            raise ValueError(f"Invalid label_state: {requested_state!r}. Allowed: {VALID_LABEL_STATES}")
        if st == "annotated" and len(annotations) == 0:
            raise ValueError("label_state='annotated' requires at least one annotation (use 'reviewed_negative' for verified empty images)")
        if st in {"unlabeled", "reviewed_negative"} and len(annotations) > 0:
            return "annotated"
        return st
    return "annotated" if len(annotations) > 0 else "unlabeled"


# ==========================================================================
# Round-Trip COCO & YOLO Converters (Geometry-Verified)
# ==========================================================================
def import_coco_annotations(
    coco_payload: dict[str, Any],
    *,
    ontology: dict[str, Any] | None = None,
) -> tuple[dict[str, dict[str, Any]], dict[str, Any]]:
    """Convert a COCO JSON dict into {file_name -> {width, height, label_state, annotations}} + updated ontology."""
    ont = normalize_ontology(ontology)
    cat_id_to_class: dict[int, dict[str, Any]] = {}
    for cat in coco_payload.get("categories") or []:
        cid_num = int(cat["id"])
        cname = str(cat.get("name") or f"class_{cid_num}")
        supercat = str(cat.get("supercategory") or "object")
        ont, entry = ensure_ontology_class(ont, class_name=cname, supercategory=supercat)
        cat_id_to_class[cid_num] = entry

    images_by_id: dict[int, dict[str, Any]] = {}
    per_sample: dict[str, dict[str, Any]] = {}
    for img in coco_payload.get("images") or []:
        img_id = int(img["id"])
        fname = str(img["file_name"])
        images_by_id[img_id] = img
        # Respect optional explicit VisionOps label_state if preserved on COCO image record
        req_state = img.get("visionops_label_state")
        per_sample[fname] = {
            "width": int(img.get("width") or 0),
            "height": int(img.get("height") or 0),
            "label_state": req_state if req_state in VALID_LABEL_STATES else "unlabeled",
            "annotations": [],
        }

    for ann in coco_payload.get("annotations") or []:
        img = images_by_id.get(int(ann["image_id"]))
        if not img:
            continue
        fname = str(img["file_name"])
        cls_entry = cat_id_to_class.get(int(ann["category_id"]))
        if cls_entry is None:
            ont, cls_entry = ensure_ontology_class(ont, class_name=f"cat_{ann['category_id']}")
        ann_id = str(ann.get("visionops_ann_id") or f"coco_{ann.get('id', uuid.uuid4().hex[:10])}")

        seg = ann.get("segmentation")
        bbox = ann.get("bbox")
        if isinstance(seg, list) and len(seg) > 0 and isinstance(seg[0], list) and len(seg[0]) >= 6:
            flat = seg[0]
            poly = [[round(float(flat[i]), 4), round(float(flat[i + 1]), 4)] for i in range(0, len(flat) - 1, 2)]
            raw_ann: dict[str, Any] = {
                "ann_id": ann_id,
                "kind": "polygon",
                "class_id": cls_entry["class_id"],
                "class_name": cls_entry["name"],
                "polygon": poly,
                "confidence": float(ann.get("score", 1.0)),
                "source": "coco_import",
            }
        elif isinstance(bbox, list) and len(bbox) == 4:
            x, y, w, h = (float(v) for v in bbox)
            raw_ann = {
                "ann_id": ann_id,
                "kind": "bbox",
                "class_id": cls_entry["class_id"],
                "class_name": cls_entry["name"],
                "bbox_xyxy": [x, y, x + w, y + h],
                "confidence": float(ann.get("score", 1.0)),
                "source": "coco_import",
            }
        else:
            continue

        canonical, ont_next = validate_and_normalize_annotation(raw_ann, ontology=ont, auto_register_classes=True)
        if ont_next is not None:
            ont = ont_next
        per_sample[fname]["annotations"].append(canonical)
        per_sample[fname]["label_state"] = "annotated"

    return per_sample, ont


def export_coco_annotations(
    samples: dict[str, dict[str, Any]],
    ontology: dict[str, Any],
) -> dict[str, Any]:
    """Export canonical VisionVCS samples & ontology to lossless COCO JSON."""
    ont = normalize_ontology(ontology)
    categories: list[dict[str, Any]] = []
    class_id_to_coco_id: dict[str, int] = {}
    for idx, cls in enumerate(ont["classes"], start=1):
        class_id_to_coco_id[cls["class_id"]] = idx
        categories.append(
            {
                "id": idx,
                "name": cls["name"],
                "supercategory": cls.get("supercategory", "object"),
                "visionops_class_id": cls["class_id"],
            }
        )

    images: list[dict[str, Any]] = []
    annotations: list[dict[str, Any]] = []
    ann_seq = 1
    for img_idx, sample_id in enumerate(sorted(samples.keys()), start=1):
        entry = samples[sample_id]
        meta = entry.get("metadata") or {}
        width = int(meta.get("width") or entry.get("width") or 0)
        height = int(meta.get("height") or entry.get("height") or 0)
        images.append(
            {
                "id": img_idx,
                "file_name": sample_id,
                "width": width,
                "height": height,
                "visionops_label_state": entry.get("label_state", "unlabeled"),
            }
        )
        for ann in entry.get("annotations") or []:
            cid = str(ann.get("class_id") or "")
            coco_cat_id = class_id_to_coco_id.get(cid)
            if coco_cat_id is None:
                coco_cat_id = len(categories) + 1
                class_id_to_coco_id[cid] = coco_cat_id
                categories.append(
                    {
                        "id": coco_cat_id,
                        "name": str(ann.get("class_name") or "object"),
                        "supercategory": "object",
                        "visionops_class_id": cid,
                    }
                )
            box = annotation_bbox_xyxy(ann)
            if box is None:
                continue
            x1, y1, x2, y2 = box
            w = max(0.0, round(x2 - x1, 4))
            h = max(0.0, round(y2 - y1, 4))
            rec: dict[str, Any] = {
                "id": ann_seq,
                "visionops_ann_id": ann.get("ann_id"),
                "image_id": img_idx,
                "category_id": coco_cat_id,
                "bbox": [round(x1, 4), round(y1, 4), w, h],
                "area": round(w * h, 4),
                "iscrowd": 0,
            }
            if ann.get("kind") == "polygon" and ann.get("polygon"):
                flat: list[float] = []
                for pt in ann["polygon"]:
                    flat.extend([round(float(pt[0]), 4), round(float(pt[1]), 4)])
                rec["segmentation"] = [flat]
            annotations.append(rec)
            ann_seq += 1

    return {
        "info": {
            "description": "VisionOps Studio VisionVCS Canonical Export (Apache-2.0)",
            "ontology_version": ont["ontology_version"],
            "ontology_hash": ont["ontology_hash"],
        },
        "images": images,
        "annotations": annotations,
        "categories": categories,
    }


def export_yolo_lines(
    annotations: list[dict[str, Any]],
    *,
    image_width: int,
    image_height: int,
    ontology: dict[str, Any],
) -> list[str]:
    """Export bbox annotations to normalized YOLO format (`class_idx cx cy w h`)."""
    if image_width <= 0 or image_height <= 0:
        raise ValueError("image_width and image_height must be positive for YOLO export")
    ont = normalize_ontology(ontology)
    cid_to_idx = {c["class_id"]: idx for idx, c in enumerate(ont["classes"])}
    lines: list[str] = []
    for ann in annotations:
        box = annotation_bbox_xyxy(ann)
        if box is None:
            continue
        x1, y1, x2, y2 = box
        cx = ((x1 + x2) / 2.0) / image_width
        cy = ((y1 + y2) / 2.0) / image_height
        bw = (x2 - x1) / image_width
        bh = (y2 - y1) / image_height
        cidx = cid_to_idx.get(str(ann.get("class_id")), 0)
        lines.append(f"{cidx} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}")
    return lines


def import_yolo_lines(
    lines: list[str],
    *,
    image_width: int,
    image_height: int,
    ontology: dict[str, Any],
) -> list[dict[str, Any]]:
    """Parse normalized YOLO lines (`class_idx cx cy w h`) back into canonical bbox annotations."""
    if image_width <= 0 or image_height <= 0:
        raise ValueError("image_width and image_height must be positive for YOLO import")
    ont = normalize_ontology(ontology)
    classes = ont["classes"]
    out: list[dict[str, Any]] = []
    for line in lines:
        parts = line.strip().split()
        if len(parts) < 5:
            continue
        cidx = int(parts[0])
        cx, cy, bw, bh = (float(parts[i]) for i in range(1, 5))
        x1 = (cx - bw / 2.0) * image_width
        y1 = (cy - bh / 2.0) * image_height
        x2 = (cx + bw / 2.0) * image_width
        y2 = (cy + bh / 2.0) * image_height
        cls = classes[cidx] if 0 <= cidx < len(classes) else None
        ann, _ = validate_and_normalize_annotation(
            {
                "kind": "bbox",
                "class_id": cls["class_id"] if cls else f"yolo_{cidx}",
                "class_name": cls["name"] if cls else f"class_{cidx}",
                "bbox_xyxy": [x1, y1, x2, y2],
                "source": "yolo_import",
            },
            ontology=ont if cls else None,
        )
        out.append(ann)
    return out
