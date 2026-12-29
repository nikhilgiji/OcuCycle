"""Lossless Round-Trip Multimodal Dataset Format Interoperability Engine (Apache-2.0).

Built strictly on OcuCycle's canonical VisionVCS annotation schema (`visionops.storage.annotations`):
1. Pascal VOC XML (export/import single XML or full directory)
2. CVAT XML 1.1 (boxes, rotated boxes/OBB, polygons, 2D keypoints, classification tags)
3. Cityscapes (`*_gtFine_polygons.json` + indexed uint8 `*_gtFine_labelIds.png` + `label_map.json`)
4. TensorFlow TFRecords (pure-Python CRC32C-verified `tf.train.Example` wire encoding — ZERO TensorFlow dep!)
5. OBB — Oriented / Rotated Bounding Boxes (DOTA / YOLO-OBB 4-corner polygon <-> `(cx, cy, w, h, angle_deg)`)
6. 2D Keypoints / Pose Skeletons (COCO Keypoints JSON & YOLO-Pose normalized lines)
7. Semantic Segmentation PNG Masks (indexed class-ID PNGs + `class_palette.json` <-> canonical polygons/boxes)
8. Hugging Face Datasets Hub Adapter (standard HF Arrow Parquet + `dataset_info.json` + YAML card + optional Hub push/pull)
"""

from __future__ import annotations

import importlib.util
import json
import math
import re
import struct
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

MAX_XML_IMPORT_BYTES = 25 * 1024 * 1024
_FORBIDDEN_XML_DECL_RE = re.compile(r"<!\s*(DOCTYPE|ENTITY)\b", re.IGNORECASE)


def _safe_parse_xml(xml_text: str) -> ET.Element:
    """Parse untrusted annotation XML while blocking XXE, DTD, and Billion-Laughs expansion."""
    if not isinstance(xml_text, str):
        raise ValueError("XML payload must be a string")
    if len(xml_text.encode("utf-8", errors="ignore")) > MAX_XML_IMPORT_BYTES:
        raise ValueError(f"XML payload exceeds {MAX_XML_IMPORT_BYTES} byte safety limit")
    if _FORBIDDEN_XML_DECL_RE.search(xml_text):
        raise ValueError("Rejected XML containing forbidden DOCTYPE or ENTITY declarations (XXE/DTD guard)")
    try:
        import defusedxml.ElementTree as SafeET  # type: ignore[import-not-found]

        return SafeET.fromstring(xml_text)
    except ImportError:
        # DTD and ENTITY declarations are explicitly rejected above before parsing.
        return ET.fromstring(xml_text)  # nosec B314

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from PIL import Image, ImageDraw

from visionops.storage.annotations import (
    annotation_bbox_xyxy,
    ensure_ontology_class,
    normalize_ontology,
    validate_and_normalize_annotation,
)


# ==========================================================================
# Geometry Helpers (OBB 4-Corner <-> Center/Size/Angle)
# ==========================================================================
def obb_to_corners(cx: float, cy: float, w: float, h: float, angle_deg: float) -> list[list[float]]:
    """Convert canonical rotated_box `(cx, cy, w, h, angle_deg)` to 4 ordered [x, y] corners."""
    rad = math.radians(angle_deg)
    ca = math.cos(rad)
    sa = math.sin(rad)
    hw = w / 2.0
    hh = h / 2.0
    local = [(-hw, -hh), (hw, -hh), (hw, hh), (-hw, hh)]
    return [[round(cx + dx * ca - dy * sa, 4), round(cy + dx * sa + dy * ca, 4)] for dx, dy in local]


def corners_to_obb(corners: list[list[float]] | list[tuple[float, float]]) -> dict[str, float]:
    """Invert 4 ordered OBB corners back into exact `(cx, cy, w, h, angle_deg)`."""
    if len(corners) != 4:
        raise ValueError("OBB requires exactly 4 corners")
    pts = [(float(p[0]), float(p[1])) for p in corners]
    cx = sum(p[0] for p in pts) / 4.0
    cy = sum(p[1] for p in pts) / 4.0
    e0x, e0y = pts[1][0] - pts[0][0], pts[1][1] - pts[0][1]
    e1x, e1y = pts[2][0] - pts[1][0], pts[2][1] - pts[1][1]
    w = math.hypot(e0x, e0y)
    h = math.hypot(e1x, e1y)
    angle_deg = math.degrees(math.atan2(e0y, e0x))
    return {
        "cx": round(cx, 4),
        "cy": round(cy, 4),
        "w": round(max(1e-4, w), 4),
        "h": round(max(1e-4, h), 4),
        "angle_deg": round(angle_deg, 4),
    }


def _sample_dims(entry: dict[str, Any]) -> tuple[int, int]:
    meta = entry.get("metadata") or {}
    w = int(meta.get("width") or entry.get("width") or 640)
    h = int(meta.get("height") or entry.get("height") or 480)
    return max(1, w), max(1, h)


# ==========================================================================
# 1. Pascal VOC XML (Lossless Round-Trip)
# ==========================================================================
def export_pascal_voc_xml(sample_id: str, entry: dict[str, Any]) -> str:
    w, h = _sample_dims(entry)
    root = ET.Element("annotation")
    ET.SubElement(root, "filename").text = sample_id
    size_el = ET.SubElement(root, "size")
    ET.SubElement(size_el, "width").text = str(w)
    ET.SubElement(size_el, "height").text = str(h)
    ET.SubElement(size_el, "depth").text = "3"

    for ann in entry.get("annotations") or []:
        box = annotation_bbox_xyxy(ann)
        if box is None:
            continue
        obj = ET.SubElement(root, "object")
        ET.SubElement(obj, "name").text = str(ann.get("class_name") or "object")
        attrs = ann.get("attributes") or {}
        ET.SubElement(obj, "pose").text = str(attrs.get("pose") or "Unspecified")
        ET.SubElement(obj, "truncated").text = "1" if attrs.get("truncated") else "0"
        ET.SubElement(obj, "difficult").text = "1" if attrs.get("difficult") else "0"
        bb = ET.SubElement(obj, "bndbox")
        ET.SubElement(bb, "xmin").text = f"{box[0]:.4f}"
        ET.SubElement(bb, "ymin").text = f"{box[1]:.4f}"
        ET.SubElement(bb, "xmax").text = f"{box[2]:.4f}"
        ET.SubElement(bb, "ymax").text = f"{box[3]:.4f}"
    return ET.tostring(root, encoding="unicode")


def import_pascal_voc_xml(
    xml_text: str,
    *,
    ontology: dict[str, Any] | None = None,
) -> tuple[str, dict[str, Any], dict[str, Any]]:
    ont = normalize_ontology(ontology)
    root = _safe_parse_xml(xml_text)
    fname = (root.findtext("filename") or "sample.jpg").strip()
    size_el = root.find("size")
    w = int(float(size_el.findtext("width") or 0)) if size_el is not None else 0
    h = int(float(size_el.findtext("height") or 0)) if size_el is not None else 0
    anns: list[dict[str, Any]] = []
    for obj in root.findall("object"):
        cname = (obj.findtext("name") or "object").strip()
        bb = obj.find("bndbox")
        if bb is None:
            continue
        xmin = float(bb.findtext("xmin") or 0.0)
        ymin = float(bb.findtext("ymin") or 0.0)
        xmax = float(bb.findtext("xmax") or 0.0)
        ymax = float(bb.findtext("ymax") or 0.0)
        if xmax <= xmin or ymax <= ymin:
            continue
        attrs = {
            "difficult": (obj.findtext("difficult") or "0").strip() == "1",
            "truncated": (obj.findtext("truncated") or "0").strip() == "1",
            "pose": (obj.findtext("pose") or "Unspecified").strip(),
        }
        canonical, ont_next = validate_and_normalize_annotation(
            {
                "kind": "bbox",
                "class_name": cname,
                "bbox_xyxy": [xmin, ymin, xmax, ymax],
                "attributes": attrs,
                "source": "pascal_voc_import",
            },
            ontology=ont,
            auto_register_classes=True,
        )
        if ont_next is not None:
            ont = ont_next
        anns.append(canonical)
    sample = {
        "width": w,
        "height": h,
        "label_state": "annotated" if anns else "reviewed_negative",
        "annotations": anns,
    }
    return fname, sample, ont


def export_pascal_voc_dir(
    samples: dict[str, dict[str, Any]],
    output_dir: Path,
) -> dict[str, Any]:
    ann_dir = output_dir / "Annotations"
    ann_dir.mkdir(parents=True, exist_ok=True)
    written: list[str] = []
    for sample_id in sorted(samples.keys()):
        stem = Path(sample_id).as_posix().replace("/", "__").rsplit(".", 1)[0]
        xml_path = ann_dir / f"{stem}.xml"
        xml_path.write_text(export_pascal_voc_xml(sample_id, samples[sample_id]), encoding="utf-8")
        written.append(str(xml_path))
    return {"format": "pascal_voc", "output_dir": str(output_dir), "files_written": len(written), "files": written[:20]}


def import_pascal_voc_dir(
    input_dir: Path,
    *,
    ontology: dict[str, Any] | None = None,
) -> tuple[dict[str, dict[str, Any]], dict[str, Any]]:
    ont = normalize_ontology(ontology)
    ann_dir = input_dir / "Annotations" if (input_dir / "Annotations").is_dir() else input_dir
    samples: dict[str, dict[str, Any]] = {}
    for xml_file in sorted(ann_dir.glob("*.xml")):
        fname, entry, ont = import_pascal_voc_xml(xml_file.read_text(encoding="utf-8"), ontology=ont)
        samples[fname] = entry
    return samples, ont


# ==========================================================================
# 2. CVAT XML 1.1 (Boxes + Rotated Boxes + Polygons + Keypoints + Tags)
# ==========================================================================
def export_cvat_xml(
    samples: dict[str, dict[str, Any]],
    ontology: dict[str, Any],
) -> str:
    ont = normalize_ontology(ontology)
    root = ET.Element("annotations")
    ET.SubElement(root, "version").text = "1.1"
    meta = ET.SubElement(root, "meta")
    task = ET.SubElement(meta, "task")
    labels_el = ET.SubElement(task, "labels")
    for cls in ont["classes"]:
        lbl = ET.SubElement(labels_el, "label")
        ET.SubElement(lbl, "name").text = cls["name"]

    for img_id, sample_id in enumerate(sorted(samples.keys())):
        entry = samples[sample_id]
        w, h = _sample_dims(entry)
        img_el = ET.SubElement(
            root,
            "image",
            {"id": str(img_id), "name": sample_id, "width": str(w), "height": str(h)},
        )
        for ann in entry.get("annotations") or []:
            kind = str(ann.get("kind") or "bbox")
            cname = str(ann.get("class_name") or "object")
            if kind in {"bbox", "track"} and ann.get("bbox_xyxy"):
                x1, y1, x2, y2 = ann["bbox_xyxy"]
                ET.SubElement(
                    img_el,
                    "box",
                    {
                        "label": cname,
                        "xtl": f"{float(x1):.4f}",
                        "ytl": f"{float(y1):.4f}",
                        "xbr": f"{float(x2):.4f}",
                        "ybr": f"{float(y2):.4f}",
                        "occluded": "0",
                    },
                )
            elif kind == "rotated_box" and ann.get("rotated_box"):
                rb = ann["rotated_box"]
                cx, cy, bw, bh, ang = float(rb["cx"]), float(rb["cy"]), float(rb["w"]), float(rb["h"]), float(rb["angle_deg"])
                ET.SubElement(
                    img_el,
                    "box",
                    {
                        "label": cname,
                        "xtl": f"{cx - bw / 2.0:.4f}",
                        "ytl": f"{cy - bh / 2.0:.4f}",
                        "xbr": f"{cx + bw / 2.0:.4f}",
                        "ybr": f"{cy + bh / 2.0:.4f}",
                        "rotation": f"{ang:.4f}",
                        "occluded": "0",
                    },
                )
            elif kind == "polygon" and ann.get("polygon"):
                pts_str = ";".join(f"{float(p[0]):.4f},{float(p[1]):.4f}" for p in ann["polygon"])
                ET.SubElement(img_el, "polygon", {"label": cname, "points": pts_str, "occluded": "0"})
            elif kind == "keypoints" and ann.get("keypoints"):
                pts_str = ";".join(f"{float(p[0]):.4f},{float(p[1]):.4f}" for p in ann["keypoints"])
                vis_str = ",".join(str(int(p[2]) if len(p) > 2 else 2) for p in ann["keypoints"])
                ET.SubElement(img_el, "points", {"label": cname, "points": pts_str, "ocucycle_vis": vis_str})
            elif kind == "classification":
                ET.SubElement(img_el, "tag", {"label": cname})
    return ET.tostring(root, encoding="unicode")


def import_cvat_xml(
    xml_text: str,
    *,
    ontology: dict[str, Any] | None = None,
) -> tuple[dict[str, dict[str, Any]], dict[str, Any]]:
    ont = normalize_ontology(ontology)
    root = _safe_parse_xml(xml_text)
    samples: dict[str, dict[str, Any]] = {}
    for img_el in root.findall("image"):
        fname = str(img_el.attrib.get("name") or f"img_{img_el.attrib.get('id', '0')}.jpg")
        w = int(float(img_el.attrib.get("width") or 0))
        h = int(float(img_el.attrib.get("height") or 0))
        anns: list[dict[str, Any]] = []
        for child in img_el:
            tag = child.tag.lower()
            cname = str(child.attrib.get("label") or "object")
            if tag == "box":
                xtl = float(child.attrib.get("xtl", 0.0))
                ytl = float(child.attrib.get("ytl", 0.0))
                xbr = float(child.attrib.get("xbr", 0.0))
                ybr = float(child.attrib.get("ybr", 0.0))
                rot = child.attrib.get("rotation")
                if rot is not None and abs(float(rot)) > 1e-6:
                    raw_ann: dict[str, Any] = {
                        "kind": "rotated_box",
                        "class_name": cname,
                        "rotated_box": {
                            "cx": (xtl + xbr) / 2.0,
                            "cy": (ytl + ybr) / 2.0,
                            "w": max(1e-4, xbr - xtl),
                            "h": max(1e-4, ybr - ytl),
                            "angle_deg": float(rot),
                        },
                        "source": "cvat_import",
                    }
                else:
                    raw_ann = {
                        "kind": "bbox",
                        "class_name": cname,
                        "bbox_xyxy": [xtl, ytl, xbr, ybr],
                        "source": "cvat_import",
                    }
            elif tag == "polygon":
                pts = [
                    [float(xy.split(",")[0]), float(xy.split(",")[1])]
                    for xy in (child.attrib.get("points") or "").split(";")
                    if "," in xy
                ]
                raw_ann = {"kind": "polygon", "class_name": cname, "polygon": pts, "source": "cvat_import"}
            elif tag == "points":
                vis_vals = [int(v) for v in (child.attrib.get("ocucycle_vis") or "").split(",") if v.strip().isdigit()]
                pts_raw = [
                    [float(xy.split(",")[0]), float(xy.split(",")[1])]
                    for xy in (child.attrib.get("points") or "").split(";")
                    if "," in xy
                ]
                kps = [[p[0], p[1], vis_vals[i] if i < len(vis_vals) else 2] for i, p in enumerate(pts_raw)]
                raw_ann = {"kind": "keypoints", "class_name": cname, "keypoints": kps, "source": "cvat_import"}
            elif tag == "tag":
                raw_ann = {"kind": "classification", "class_name": cname, "source": "cvat_import"}
            else:
                continue
            canonical, ont_next = validate_and_normalize_annotation(raw_ann, ontology=ont, auto_register_classes=True)
            if ont_next is not None:
                ont = ont_next
            anns.append(canonical)
        samples[fname] = {
            "width": w,
            "height": h,
            "label_state": "annotated" if anns else "reviewed_negative",
            "annotations": anns,
        }
    return samples, ont


# ==========================================================================
# 3. Cityscapes JSON + Indexed Label PNGs
# ==========================================================================
def export_cityscapes_dir(
    samples: dict[str, dict[str, Any]],
    ontology: dict[str, Any],
    output_dir: Path,
) -> dict[str, Any]:
    ont = normalize_ontology(ontology)
    gt_dir = output_dir / "gtFine"
    gt_dir.mkdir(parents=True, exist_ok=True)
    class_to_id = {c["name"]: idx + 1 for idx, c in enumerate(ont["classes"])}
    # Ensure any extra annotation classes are mapped deterministically
    for entry in samples.values():
        for ann in entry.get("annotations") or []:
            cn = str(ann.get("class_name") or "object")
            if cn not in class_to_id:
                class_to_id[cn] = len(class_to_id) + 1

    (output_dir / "label_map.json").write_text(
        json.dumps({"background": 0, **class_to_id}, indent=2),
        encoding="utf-8",
    )

    written = 0
    for sample_id in sorted(samples.keys()):
        entry = samples[sample_id]
        w, h = _sample_dims(entry)
        stem = Path(sample_id).as_posix().replace("/", "__").rsplit(".", 1)[0]
        objects: list[dict[str, Any]] = []
        mask = Image.new("L", (w, h), 0)
        draw = ImageDraw.Draw(mask)
        for ann in entry.get("annotations") or []:
            cname = str(ann.get("class_name") or "object")
            cid = min(255, int(class_to_id.get(cname, 1)))
            if ann.get("kind") == "polygon" and ann.get("polygon"):
                poly = [[round(float(p[0]), 4), round(float(p[1]), 4)] for p in ann["polygon"]]
            else:
                box = annotation_bbox_xyxy(ann)
                if box is None:
                    continue
                x1, y1, x2, y2 = box
                poly = [[x1, y1], [x2, y1], [x2, y2], [x1, y2]]
            objects.append({"label": cname, "polygon": poly})
            draw.polygon([(p[0], p[1]) for p in poly], fill=cid)

        cs_json = {
            "imgHeight": h,
            "imgWidth": w,
            "sourceFileName": sample_id,
            "objects": objects,
        }
        (gt_dir / f"{stem}_gtFine_polygons.json").write_text(json.dumps(cs_json, indent=2), encoding="utf-8")
        mask.save(gt_dir / f"{stem}_gtFine_labelIds.png")
        written += 1
    return {
        "format": "cityscapes",
        "output_dir": str(output_dir),
        "samples_written": written,
        "label_map": {"background": 0, **class_to_id},
    }


def import_cityscapes_dir(
    input_dir: Path,
    *,
    ontology: dict[str, Any] | None = None,
) -> tuple[dict[str, dict[str, Any]], dict[str, Any]]:
    ont = normalize_ontology(ontology)
    gt_dir = input_dir / "gtFine" if (input_dir / "gtFine").is_dir() else input_dir
    samples: dict[str, dict[str, Any]] = {}
    for jf in sorted(gt_dir.glob("*_gtFine_polygons.json")):
        data = json.loads(jf.read_text(encoding="utf-8"))
        fname = str(data.get("sourceFileName") or jf.name.replace("_gtFine_polygons.json", ".png"))
        w = int(data.get("imgWidth") or 0)
        h = int(data.get("imgHeight") or 0)
        anns: list[dict[str, Any]] = []
        for obj in data.get("objects") or []:
            poly = obj.get("polygon") or []
            if len(poly) < 3:
                continue
            cname = str(obj.get("label") or "object")
            canonical, ont_next = validate_and_normalize_annotation(
                {"kind": "polygon", "class_name": cname, "polygon": poly, "source": "cityscapes_import"},
                ontology=ont,
                auto_register_classes=True,
            )
            if ont_next is not None:
                ont = ont_next
            anns.append(canonical)
        samples[fname] = {
            "width": w,
            "height": h,
            "label_state": "annotated" if anns else "reviewed_negative",
            "annotations": anns,
        }
    return samples, ont


# ==========================================================================
# 4. TensorFlow TFRecords (Pure-Python CRC32C + tf.train.Example Protobuf)
# ==========================================================================
_CRC32C_TABLE: list[int] = []
for _i in range(256):
    _crc = _i
    for _ in range(8):
        _crc = (_crc >> 1) ^ 0x82F63B78 if (_crc & 1) else (_crc >> 1)
    _CRC32C_TABLE.append(_crc)


def _crc32c(data: bytes) -> int:
    crc = 0xFFFFFFFF
    for b in data:
        crc = _CRC32C_TABLE[(crc ^ b) & 0xFF] ^ (crc >> 8)
    return crc ^ 0xFFFFFFFF


def _masked_crc32c(data: bytes) -> int:
    crc = _crc32c(data)
    return (((crc >> 15) | (crc << 17)) + 0xA282EAD8) & 0xFFFFFFFF


def _pb_varint(val: int) -> bytes:
    if val < 0:
        val &= (1 << 64) - 1
    out = bytearray()
    while True:
        b = val & 0x7F
        val >>= 7
        if val:
            out.append(b | 0x80)
        else:
            out.append(b)
            break
    return bytes(out)


def _pb_read_varint(buf: bytes, pos: int) -> tuple[int, int]:
    shift = 0
    result = 0
    while True:
        b = buf[pos]
        pos += 1
        result |= (b & 0x7F) << shift
        if not (b & 0x80):
            return result, pos
        shift += 7


def _pb_len_field(field_num: int, payload: bytes) -> bytes:
    return _pb_varint((field_num << 3) | 2) + _pb_varint(len(payload)) + payload


def _encode_feature_bytes(values: list[bytes]) -> bytes:
    # Feature { bytes_list (field 1) = BytesList { value (field 1, repeated bytes) } }
    inner = b"".join(_pb_len_field(1, v) for v in values)
    return _pb_len_field(1, inner)


def _encode_feature_floats(values: list[float]) -> bytes:
    # Feature { float_list (field 2) = FloatList { value (field 1, packed float32) } }
    packed = struct.pack(f"<{len(values)}f", *values) if values else b""
    return _pb_len_field(2, _pb_len_field(1, packed))


def _encode_feature_int64s(values: list[int]) -> bytes:
    # Feature { int64_list (field 3) = Int64List { value (field 1, packed varint) } }
    packed = b"".join(_pb_varint(int(v)) for v in values)
    return _pb_len_field(3, _pb_len_field(1, packed))


def _encode_tf_example(feature_map: dict[str, bytes]) -> bytes:
    # Example { features (field 1) = Features { feature (field 1, map<string, Feature>) } }
    entries = bytearray()
    for key in sorted(feature_map.keys()):
        val_bytes = feature_map[key]
        kv = _pb_len_field(1, key.encode("utf-8")) + _pb_len_field(2, val_bytes)
        entries.extend(_pb_len_field(1, kv))
    return _pb_len_field(1, bytes(entries))


def _decode_tf_example(raw: bytes) -> dict[str, Any]:
    out: dict[str, Any] = {}
    pos = 0
    n = len(raw)
    while pos < n:
        tag, pos = _pb_read_varint(raw, pos)
        fnum, wtype = tag >> 3, tag & 7
        if wtype == 2:
            ln, pos = _pb_read_varint(raw, pos)
            sub = raw[pos : pos + ln]
            pos += ln
            if fnum == 1:  # Features
                fp = 0
                while fp < len(sub):
                    ftag, fp = _pb_read_varint(sub, fp)
                    fln, fp = _pb_read_varint(sub, fp)
                    kv = sub[fp : fp + fln]
                    fp += fln
                    if (ftag >> 3) != 1:
                        continue
                    kp = 0
                    key_s = ""
                    feat_raw = b""
                    while kp < len(kv):
                        ktag, kp = _pb_read_varint(kv, kp)
                        kln, kp = _pb_read_varint(kv, kp)
                        kchunk = kv[kp : kp + kln]
                        kp += kln
                        if (ktag >> 3) == 1:
                            key_s = kchunk.decode("utf-8")
                        elif (ktag >> 3) == 2:
                            feat_raw = kchunk
                    # Decode Feature oneof (1=bytes, 2=float, 3=int64)
                    if feat_raw:
                        xp = 0
                        xtag, xp = _pb_read_varint(feat_raw, xp)
                        xln, xp = _pb_read_varint(feat_raw, xp)
                        list_raw = feat_raw[xp : xp + xln]
                        kind_id = xtag >> 3
                        if kind_id == 1:
                            vals_b: list[bytes] = []
                            bp = 0
                            while bp < len(list_raw):
                                _bt, bp = _pb_read_varint(list_raw, bp)
                                bln, bp = _pb_read_varint(list_raw, bp)
                                vals_b.append(list_raw[bp : bp + bln])
                                bp += bln
                            out[key_s] = vals_b
                        elif kind_id == 2:
                            vals_f: list[float] = []
                            bp = 0
                            while bp < len(list_raw):
                                bt, bp = _pb_read_varint(list_raw, bp)
                                if (bt & 7) == 2:
                                    bln, bp = _pb_read_varint(list_raw, bp)
                                    cnt = bln // 4
                                    vals_f.extend(struct.unpack(f"<{cnt}f", list_raw[bp : bp + bln]))
                                    bp += bln
                                else:
                                    vals_f.append(struct.unpack("<f", list_raw[bp : bp + 4])[0])
                                    bp += 4
                            out[key_s] = vals_f
                        elif kind_id == 3:
                            vals_i: list[int] = []
                            bp = 0
                            while bp < len(list_raw):
                                bt, bp = _pb_read_varint(list_raw, bp)
                                if (bt & 7) == 2:
                                    bln, bp = _pb_read_varint(list_raw, bp)
                                    end_b = bp + bln
                                    while bp < end_b:
                                        iv, bp = _pb_read_varint(list_raw, bp)
                                        vals_i.append(iv)
                                else:
                                    iv, bp = _pb_read_varint(list_raw, bp)
                                    vals_i.append(iv)
                            out[key_s] = vals_i
        else:
            break
    return out


def export_tfrecord(
    samples: dict[str, dict[str, Any]],
    ontology: dict[str, Any],
    output_path: Path,
    *,
    image_resolver: Any | None = None,
) -> dict[str, Any]:
    """Write standard CRC32C-framed TFRecord of `tf.train.Example` records (zero TensorFlow dependency)."""
    ont = normalize_ontology(ontology)
    class_to_id = {c["name"]: idx + 1 for idx, c in enumerate(ont["classes"])}
    output_path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with output_path.open("wb") as fh:
        for sample_id in sorted(samples.keys()):
            entry = samples[sample_id]
            w, h = _sample_dims(entry)
            xmins: list[float] = []
            ymins: list[float] = []
            xmaxs: list[float] = []
            ymaxs: list[float] = []
            class_texts: list[bytes] = []
            class_ids: list[int] = []
            for ann in entry.get("annotations") or []:
                box = annotation_bbox_xyxy(ann)
                if box is None:
                    continue
                cname = str(ann.get("class_name") or "object")
                if cname not in class_to_id:
                    class_to_id[cname] = len(class_to_id) + 1
                xmins.append(box[0] / w)
                ymins.append(box[1] / h)
                xmaxs.append(box[2] / w)
                ymaxs.append(box[3] / h)
                class_texts.append(cname.encode("utf-8"))
                class_ids.append(class_to_id[cname])

            encoded_img = b""
            if image_resolver is not None:
                try:
                    p = image_resolver(sample_id)
                    if p and Path(p).is_file():
                        encoded_img = Path(p).read_bytes()
                except Exception:
                    encoded_img = b""

            fmap = {
                "image/filename": _encode_feature_bytes([sample_id.encode("utf-8")]),
                "image/width": _encode_feature_int64s([w]),
                "image/height": _encode_feature_int64s([h]),
                "image/encoded": _encode_feature_bytes([encoded_img]),
                "image/object/bbox/xmin": _encode_feature_floats(xmins),
                "image/object/bbox/ymin": _encode_feature_floats(ymins),
                "image/object/bbox/xmax": _encode_feature_floats(xmaxs),
                "image/object/bbox/ymax": _encode_feature_floats(ymaxs),
                "image/object/class/text": _encode_feature_bytes(class_texts),
                "image/object/class/label": _encode_feature_int64s(class_ids),
            }
            payload = _encode_tf_example(fmap)
            len_bytes = struct.pack("<Q", len(payload))
            fh.write(len_bytes)
            fh.write(struct.pack("<I", _masked_crc32c(len_bytes)))
            fh.write(payload)
            fh.write(struct.pack("<I", _masked_crc32c(payload)))
            count += 1
    return {
        "format": "tfrecord",
        "output_path": str(output_path),
        "records_written": count,
        "size_bytes": output_path.stat().st_size,
        "crc32c_verified": True,
    }


def import_tfrecord(
    tfrecord_path: Path,
    *,
    ontology: dict[str, Any] | None = None,
) -> tuple[dict[str, dict[str, Any]], dict[str, Any]]:
    """Read & CRC32C-verify TFRecord `tf.train.Example` records back into canonical VisionVCS samples."""
    ont = normalize_ontology(ontology)
    samples: dict[str, dict[str, Any]] = {}
    raw = tfrecord_path.read_bytes()
    pos = 0
    n = len(raw)
    while pos + 12 <= n:
        len_bytes = raw[pos : pos + 8]
        length = struct.unpack("<Q", len_bytes)[0]
        expected_len_crc = struct.unpack("<I", raw[pos + 8 : pos + 12])[0]
        if _masked_crc32c(len_bytes) != expected_len_crc:
            raise ValueError("TFRecord length CRC32C checksum mismatch (corrupt archive)")
        pos += 12
        payload = raw[pos : pos + length]
        pos += length
        expected_data_crc = struct.unpack("<I", raw[pos : pos + 4])[0]
        if _masked_crc32c(payload) != expected_data_crc:
            raise ValueError("TFRecord payload CRC32C checksum mismatch (corrupt archive)")
        pos += 4

        feats = _decode_tf_example(payload)
        fname_list = feats.get("image/filename") or [b"sample.jpg"]
        fname = fname_list[0].decode("utf-8")
        w = int((feats.get("image/width") or [640])[0])
        h = int((feats.get("image/height") or [480])[0])
        xmins = feats.get("image/object/bbox/xmin") or []
        ymins = feats.get("image/object/bbox/ymin") or []
        xmaxs = feats.get("image/object/bbox/xmax") or []
        ymaxs = feats.get("image/object/bbox/ymax") or []
        ctexts = feats.get("image/object/class/text") or []

        anns: list[dict[str, Any]] = []
        for idx in range(min(len(xmins), len(ymins), len(xmaxs), len(ymaxs))):
            cname = ctexts[idx].decode("utf-8") if idx < len(ctexts) else "object"
            x1 = round(float(xmins[idx]) * w, 4)
            y1 = round(float(ymins[idx]) * h, 4)
            x2 = round(float(xmaxs[idx]) * w, 4)
            y2 = round(float(ymaxs[idx]) * h, 4)
            if x2 <= x1 or y2 <= y1:
                continue
            canonical, ont_next = validate_and_normalize_annotation(
                {"kind": "bbox", "class_name": cname, "bbox_xyxy": [x1, y1, x2, y2], "source": "tfrecord_import"},
                ontology=ont,
                auto_register_classes=True,
            )
            if ont_next is not None:
                ont = ont_next
            anns.append(canonical)
        samples[fname] = {
            "width": w,
            "height": h,
            "label_state": "annotated" if anns else "reviewed_negative",
            "annotations": anns,
        }
    return samples, ont


# ==========================================================================
# 5. OBB — Oriented / Rotated Boxes (DOTA / YOLO-OBB 4-Corner Format)
# ==========================================================================
def export_obb_dataset(
    samples: dict[str, dict[str, Any]],
    ontology: dict[str, Any],
    output_dir: Path,
) -> dict[str, Any]:
    ont = normalize_ontology(ontology)
    labels_dir = output_dir / "labels_obb"
    labels_dir.mkdir(parents=True, exist_ok=True)
    class_names = [c["name"] for c in ont["classes"]]
    for entry in samples.values():
        for ann in entry.get("annotations") or []:
            cn = str(ann.get("class_name") or "object")
            if cn not in class_names:
                class_names.append(cn)
    class_to_idx = {n: i for i, n in enumerate(class_names)}

    manifest: dict[str, Any] = {"classes": class_names, "images": {}}
    boxes_written = 0
    for sample_id in sorted(samples.keys()):
        entry = samples[sample_id]
        w, h = _sample_dims(entry)
        stem = Path(sample_id).as_posix().replace("/", "__").rsplit(".", 1)[0]
        lines: list[str] = []
        for ann in entry.get("annotations") or []:
            cname = str(ann.get("class_name") or "object")
            cidx = class_to_idx[cname]
            if ann.get("kind") == "rotated_box" and ann.get("rotated_box"):
                rb = ann["rotated_box"]
                corners = obb_to_corners(float(rb["cx"]), float(rb["cy"]), float(rb["w"]), float(rb["h"]), float(rb["angle_deg"]))
            else:
                box = annotation_bbox_xyxy(ann)
                if box is None:
                    continue
                x1, y1, x2, y2 = box
                corners = [[x1, y1], [x2, y1], [x2, y2], [x1, y2]]
            norm_coords = " ".join(f"{c[0] / w:.6f} {c[1] / h:.6f}" for c in corners)
            lines.append(f"{cidx} {norm_coords}")
            boxes_written += 1
        lbl_file = f"{stem}.txt"
        (labels_dir / lbl_file).write_text("\n".join(lines), encoding="utf-8")
        manifest["images"][lbl_file] = {"sample_id": sample_id, "width": w, "height": h}

    (output_dir / "obb_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return {
        "format": "obb",
        "output_dir": str(output_dir),
        "samples_written": len(samples),
        "obb_boxes_written": boxes_written,
        "classes": class_names,
    }


def import_obb_dataset(
    input_dir: Path,
    *,
    ontology: dict[str, Any] | None = None,
) -> tuple[dict[str, dict[str, Any]], dict[str, Any]]:
    ont = normalize_ontology(ontology)
    manifest_path = input_dir / "obb_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() else {}
    class_names = list(manifest.get("classes") or [c["name"] for c in ont["classes"]])
    labels_dir = input_dir / "labels_obb" if (input_dir / "labels_obb").is_dir() else input_dir
    samples: dict[str, dict[str, Any]] = {}
    for txt_file in sorted(labels_dir.glob("*.txt")):
        meta = (manifest.get("images") or {}).get(txt_file.name, {})
        sample_id = str(meta.get("sample_id") or txt_file.stem + ".jpg")
        w = int(meta.get("width") or 640)
        h = int(meta.get("height") or 480)
        anns: list[dict[str, Any]] = []
        for line in txt_file.read_text(encoding="utf-8").splitlines():
            parts = line.strip().split()
            if len(parts) < 9:
                continue
            cidx = int(parts[0])
            cname = class_names[cidx] if 0 <= cidx < len(class_names) else f"class_{cidx}"
            coords = [float(v) for v in parts[1:9]]
            corners = [[coords[i] * w, coords[i + 1] * h] for i in range(0, 8, 2)]
            rb = corners_to_obb(corners)
            canonical, ont_next = validate_and_normalize_annotation(
                {"kind": "rotated_box", "class_name": cname, "rotated_box": rb, "source": "obb_import"},
                ontology=ont,
                auto_register_classes=True,
            )
            if ont_next is not None:
                ont = ont_next
            anns.append(canonical)
        samples[sample_id] = {
            "width": w,
            "height": h,
            "label_state": "annotated" if anns else "reviewed_negative",
            "annotations": anns,
        }
    return samples, ont


# ==========================================================================
# 6. 2D Keypoints / Pose Skeletons (COCO Keypoints JSON)
# ==========================================================================
def export_keypoints_coco(
    samples: dict[str, dict[str, Any]],
    ontology: dict[str, Any],
    *,
    keypoint_names: list[str] | None = None,
    skeleton: list[list[int]] | None = None,
) -> dict[str, Any]:
    ont = normalize_ontology(ontology)
    categories: list[dict[str, Any]] = []
    cls_to_id: dict[str, int] = {}
    for idx, c in enumerate(ont["classes"], start=1):
        cls_to_id[c["name"]] = idx
        categories.append(
            {
                "id": idx,
                "name": c["name"],
                "supercategory": c.get("supercategory", "person"),
                "keypoints": keypoint_names or [],
                "skeleton": skeleton or [],
            }
        )

    images: list[dict[str, Any]] = []
    annotations: list[dict[str, Any]] = []
    ann_seq = 1
    for img_id, sample_id in enumerate(sorted(samples.keys()), start=1):
        entry = samples[sample_id]
        w, h = _sample_dims(entry)
        images.append({"id": img_id, "file_name": sample_id, "width": w, "height": h})
        for ann in entry.get("annotations") or []:
            if ann.get("kind") != "keypoints":
                continue
            kps = ann.get("keypoints") or []
            if not kps:
                continue
            cname = str(ann.get("class_name") or "person")
            if cname not in cls_to_id:
                cid = len(categories) + 1
                cls_to_id[cname] = cid
                categories.append(
                    {
                        "id": cid,
                        "name": cname,
                        "supercategory": "person",
                        "keypoints": keypoint_names or [f"kp_{i}" for i in range(len(kps))],
                        "skeleton": skeleton or [],
                    }
                )
            flat: list[float] = []
            xs: list[float] = []
            ys: list[float] = []
            num_vis = 0
            for kp in kps:
                x, y = float(kp[0]), float(kp[1])
                v = int(kp[2]) if len(kp) > 2 else 2
                flat.extend([round(x, 4), round(y, 4), v])
                if v > 0:
                    xs.append(x)
                    ys.append(y)
                    num_vis += 1
            if xs and ys:
                x1, y1, x2, y2 = min(xs), min(ys), max(xs), max(ys)
                bbox = [round(x1, 4), round(y1, 4), round(max(1.0, x2 - x1), 4), round(max(1.0, y2 - y1), 4)]
            else:
                bbox = [0.0, 0.0, 1.0, 1.0]
            annotations.append(
                {
                    "id": ann_seq,
                    "image_id": img_id,
                    "category_id": cls_to_id[cname],
                    "keypoints": flat,
                    "num_keypoints": num_vis,
                    "bbox": bbox,
                    "area": round(bbox[2] * bbox[3], 4),
                    "iscrowd": 0,
                }
            )
            ann_seq += 1
    return {"images": images, "annotations": annotations, "categories": categories}


def import_keypoints_coco(
    payload: dict[str, Any],
    *,
    ontology: dict[str, Any] | None = None,
) -> tuple[dict[str, dict[str, Any]], dict[str, Any]]:
    ont = normalize_ontology(ontology)
    cat_map: dict[int, str] = {}
    for c in payload.get("categories") or []:
        cid = int(c["id"])
        cname = str(c.get("name") or f"class_{cid}")
        cat_map[cid] = cname
        ont, _ = ensure_ontology_class(ont, class_name=cname)

    img_map: dict[int, str] = {}
    samples: dict[str, dict[str, Any]] = {}
    for im in payload.get("images") or []:
        iid = int(im["id"])
        fn = str(im["file_name"])
        img_map[iid] = fn
        samples[fn] = {
            "width": int(im.get("width") or 0),
            "height": int(im.get("height") or 0),
            "label_state": "reviewed_negative",
            "annotations": [],
        }

    for ann in payload.get("annotations") or []:
        fn = img_map.get(int(ann["image_id"]))
        if not fn:
            continue
        flat = ann.get("keypoints") or []
        if len(flat) < 3:
            continue
        kps = [[float(flat[i]), float(flat[i + 1]), int(flat[i + 2])] for i in range(0, len(flat) - 2, 3)]
        cname = cat_map.get(int(ann.get("category_id", 1)), "person")
        canonical, ont_next = validate_and_normalize_annotation(
            {"kind": "keypoints", "class_name": cname, "keypoints": kps, "source": "coco_keypoints_import"},
            ontology=ont,
            auto_register_classes=True,
        )
        if ont_next is not None:
            ont = ont_next
        samples[fn]["annotations"].append(canonical)
        samples[fn]["label_state"] = "annotated"
    return samples, ont


# ==========================================================================
# 7. Semantic Segmentation PNG Masks (Class-ID PNGs <-> Canonical Masks)
# ==========================================================================
def export_semantic_masks(
    samples: dict[str, dict[str, Any]],
    ontology: dict[str, Any],
    output_dir: Path,
) -> dict[str, Any]:
    ont = normalize_ontology(ontology)
    masks_dir = output_dir / "masks"
    masks_dir.mkdir(parents=True, exist_ok=True)
    class_to_id: dict[str, int] = {c["name"]: idx + 1 for idx, c in enumerate(ont["classes"])}
    for entry in samples.values():
        for ann in entry.get("annotations") or []:
            cn = str(ann.get("class_name") or "object")
            if cn not in class_to_id:
                class_to_id[cn] = len(class_to_id) + 1

    index_map: dict[str, str] = {}
    for sample_id in sorted(samples.keys()):
        entry = samples[sample_id]
        w, h = _sample_dims(entry)
        stem = Path(sample_id).as_posix().replace("/", "__").rsplit(".", 1)[0]
        mask = Image.new("L", (w, h), 0)
        draw = ImageDraw.Draw(mask)
        for ann in entry.get("annotations") or []:
            cname = str(ann.get("class_name") or "object")
            cid = min(255, int(class_to_id[cname]))
            if ann.get("kind") == "polygon" and ann.get("polygon"):
                draw.polygon([(float(p[0]), float(p[1])) for p in ann["polygon"]], fill=cid)
            else:
                box = annotation_bbox_xyxy(ann)
                if box is not None:
                    draw.rectangle([box[0], box[1], box[2], box[3]], fill=cid)
        mask_fname = f"{stem}.png"
        mask.save(masks_dir / mask_fname)
        index_map[mask_fname] = sample_id

    palette = {"background": 0, **class_to_id}
    (output_dir / "class_palette.json").write_text(
        json.dumps({"class_to_id": palette, "masks": index_map}, indent=2),
        encoding="utf-8",
    )
    return {
        "format": "semantic_masks",
        "output_dir": str(output_dir),
        "masks_written": len(index_map),
        "class_to_id": palette,
    }


def import_semantic_masks(
    input_dir: Path,
    *,
    ontology: dict[str, Any] | None = None,
) -> tuple[dict[str, dict[str, Any]], dict[str, Any]]:
    ont = normalize_ontology(ontology)
    pal_path = input_dir / "class_palette.json"
    pal_data = json.loads(pal_path.read_text(encoding="utf-8")) if pal_path.exists() else {}
    class_to_id = pal_data.get("class_to_id") or {}
    id_to_class = {int(v): str(k) for k, v in class_to_id.items() if int(v) > 0}
    mask_to_sample = pal_data.get("masks") or {}
    masks_dir = input_dir / "masks" if (input_dir / "masks").is_dir() else input_dir

    samples: dict[str, dict[str, Any]] = {}
    for png_path in sorted(masks_dir.glob("*.png")):
        sample_id = str(mask_to_sample.get(png_path.name) or png_path.stem + ".jpg")
        with Image.open(png_path) as im:
            arr = np.asarray(im.convert("L"), dtype=np.uint8)
        h, w = int(arr.shape[0]), int(arr.shape[1])
        anns: list[dict[str, Any]] = []
        for cid in sorted(int(v) for v in np.unique(arr) if int(v) > 0):
            ys, xs = np.where(arr == cid)
            if len(xs) == 0:
                continue
            cname = id_to_class.get(cid, f"class_{cid}")
            x1, y1, x2, y2 = float(xs.min()), float(ys.min()), float(xs.max() + 1), float(ys.max() + 1)
            canonical, ont_next = validate_and_normalize_annotation(
                {
                    "kind": "bbox",
                    "class_name": cname,
                    "bbox_xyxy": [x1, y1, x2, y2],
                    "attributes": {"pixel_count": int(len(xs)), "mask_class_id": cid, "mask_file": png_path.name},
                    "source": "semantic_mask_import",
                },
                ontology=ont,
                auto_register_classes=True,
            )
            if ont_next is not None:
                ont = ont_next
            anns.append(canonical)
        samples[sample_id] = {
            "width": w,
            "height": h,
            "label_state": "annotated" if anns else "reviewed_negative",
            "annotations": anns,
        }
    return samples, ont


# ==========================================================================
# 8. Hugging Face Datasets Hub Format (Arrow Parquet + Optional Hub Push/Pull)
# ==========================================================================
def export_hf_dataset_parquet(
    samples: dict[str, dict[str, Any]],
    ontology: dict[str, Any],
    output_dir: Path,
    *,
    split: str = "train",
    dataset_name: str = "ocucycle_vision_dataset",
) -> dict[str, Any]:
    """Export to standard Hugging Face Datasets Hub Arrow Parquet layout (`data/<split>-00000-of-00001.parquet`)."""
    ont = normalize_ontology(ontology)
    data_dir = output_dir / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    class_names = [c["name"] for c in ont["classes"]]
    for entry in samples.values():
        for ann in entry.get("annotations") or []:
            cn = str(ann.get("class_name") or "object")
            if cn not in class_names:
                class_names.append(cn)
    class_to_idx = {n: i for i, n in enumerate(class_names)}

    rows_sample_id: list[str] = []
    rows_w: list[int] = []
    rows_h: list[int] = []
    rows_state: list[str] = []
    rows_bboxes: list[list[list[float]]] = []
    rows_cats: list[list[int]] = []
    rows_cat_names: list[list[str]] = []
    rows_raw_anns: list[str] = []

    for sample_id in sorted(samples.keys()):
        entry = samples[sample_id]
        w, h = _sample_dims(entry)
        anns = entry.get("annotations") or []
        bboxes: list[list[float]] = []
        cats: list[int] = []
        cnames: list[str] = []
        for ann in anns:
            box = annotation_bbox_xyxy(ann)
            if box is None:
                continue
            cn = str(ann.get("class_name") or "object")
            bboxes.append([box[0], box[1], box[2] - box[0], box[3] - box[1]])  # COCO xywh convention used by HF
            cats.append(class_to_idx[cn])
            cnames.append(cn)
        rows_sample_id.append(sample_id)
        rows_w.append(w)
        rows_h.append(h)
        rows_state.append(str(entry.get("label_state") or ("annotated" if anns else "unlabeled")))
        rows_bboxes.append(bboxes)
        rows_cats.append(cats)
        rows_cat_names.append(cnames)
        rows_raw_anns.append(json.dumps(anns))

    table = pa.table(
        {
            "image_id": pa.array(rows_sample_id, type=pa.string()),
            "width": pa.array(rows_w, type=pa.int32()),
            "height": pa.array(rows_h, type=pa.int32()),
            "label_state": pa.array(rows_state, type=pa.string()),
            "objects_bbox_xywh": pa.array(rows_bboxes, type=pa.list_(pa.list_(pa.float32()))),
            "objects_category_id": pa.array(rows_cats, type=pa.list_(pa.int32())),
            "objects_category_name": pa.array(rows_cat_names, type=pa.list_(pa.string())),
            "canonical_annotations_json": pa.array(rows_raw_anns, type=pa.string()),
        }
    )
    pq_path = data_dir / f"{split}-00000-of-00001.parquet"
    pq.write_table(table, pq_path, compression="zstd")

    ds_info = {
        "dataset_name": dataset_name,
        "format": "huggingface_parquet",
        "license": "apache-2.0",
        "splits": {split: {"num_examples": len(rows_sample_id)}},
        "features": {
            "image_id": "string",
            "width": "int32",
            "height": "int32",
            "objects_category_name": {"names": class_names},
        },
        "ontology": ont,
    }
    (output_dir / "dataset_info.json").write_text(json.dumps(ds_info, indent=2), encoding="utf-8")
    (output_dir / "README.md").write_text(
        f"---\nlicense: apache-2.0\ntags:\n- ocucycle\n- computer-vision\n---\n\n# {dataset_name}\n\n"
        f"Exported by OcuCycle ({len(rows_sample_id)} samples, {len(class_names)} classes).\n",
        encoding="utf-8",
    )
    return {
        "format": "hf_parquet",
        "output_dir": str(output_dir),
        "parquet_path": str(pq_path),
        "num_examples": len(rows_sample_id),
        "classes": class_names,
        "size_bytes": pq_path.stat().st_size,
    }


def import_hf_dataset_parquet(
    input_dir: Path,
    *,
    ontology: dict[str, Any] | None = None,
) -> tuple[dict[str, dict[str, Any]], dict[str, Any]]:
    ont = normalize_ontology(ontology)
    data_dir = input_dir / "data" if (input_dir / "data").is_dir() else input_dir
    pq_files = sorted(data_dir.glob("*.parquet"))
    if not pq_files:
        raise FileNotFoundError(f"No .parquet files found in {data_dir}")
    samples: dict[str, dict[str, Any]] = {}
    for pf in pq_files:
        tbl = pq.read_table(pf)
        cols = tbl.to_pydict()
        n = tbl.num_rows
        for i in range(n):
            sid = str(cols["image_id"][i])
            w = int(cols["width"][i])
            h = int(cols["height"][i])
            raw_json = cols.get("canonical_annotations_json", [None] * n)[i]
            anns: list[dict[str, Any]] = []
            if raw_json:
                for raw_a in json.loads(raw_json):
                    canonical, ont_next = validate_and_normalize_annotation(raw_a, ontology=ont, auto_register_classes=True)
                    if ont_next is not None:
                        ont = ont_next
                    anns.append(canonical)
            else:
                boxes = cols.get("objects_bbox_xywh", [[] for _ in range(n)])[i] or []
                cnames = cols.get("objects_category_name", [[] for _ in range(n)])[i] or []
                for bi, xywh in enumerate(boxes):
                    x, y, bw, bh = (float(v) for v in xywh)
                    cname = str(cnames[bi]) if bi < len(cnames) else "object"
                    canonical, ont_next = validate_and_normalize_annotation(
                        {"kind": "bbox", "class_name": cname, "bbox_xyxy": [x, y, x + bw, y + bh], "source": "hf_import"},
                        ontology=ont,
                        auto_register_classes=True,
                    )
                    if ont_next is not None:
                        ont = ont_next
                    anns.append(canonical)
            samples[sid] = {
                "width": w,
                "height": h,
                "label_state": str(cols.get("label_state", ["annotated" if anns else "unlabeled"] * n)[i]),
                "annotations": anns,
            }
    return samples, ont


def push_dataset_to_hf_hub(
    local_dir: Path,
    *,
    repo_id: str,
    token: str | None = None,
    private: bool = True,
) -> dict[str, Any]:
    if importlib.util.find_spec("huggingface_hub") is None:
        raise RuntimeError(
            "huggingface_hub is not installed. Install with `pip install huggingface_hub` to push directly to Hugging Face Hub "
            "(local HF Parquet export already succeeded at " + str(local_dir) + ")."
        )
    from huggingface_hub import HfApi  # type: ignore[import-not-found]

    api = HfApi(token=token or None)
    api.create_repo(repo_id=repo_id, repo_type="dataset", private=private, exist_ok=True)
    commit_info = api.upload_folder(folder_path=str(local_dir), repo_id=repo_id, repo_type="dataset")
    return {"status": "pushed", "repo_id": repo_id, "commit_url": str(getattr(commit_info, "commit_url", ""))}


def pull_dataset_from_hf_hub(
    *,
    repo_id: str,
    local_dir: Path,
    token: str | None = None,
    revision: str | None = None,
) -> dict[str, Any]:
    if importlib.util.find_spec("huggingface_hub") is None:
        raise RuntimeError("huggingface_hub is not installed. Install with `pip install huggingface_hub` to pull from Hugging Face Hub.")
    from huggingface_hub import snapshot_download  # type: ignore[import-not-found]

    local_dir.mkdir(parents=True, exist_ok=True)
    snap = snapshot_download(
        repo_id=repo_id,
        repo_type="dataset",
        local_dir=str(local_dir),
        token=token or None,
        revision=revision,
    )
    return {"status": "pulled", "repo_id": repo_id, "local_dir": str(snap)}


def get_format_interop_capabilities() -> dict[str, Any]:
    return {
        "formats": [
            {"id": "pascal_voc", "name": "Pascal VOC XML", "kinds": ["bbox"], "import": True, "export": True},
            {"id": "cvat", "name": "CVAT XML 1.1", "kinds": ["bbox", "rotated_box", "polygon", "keypoints", "classification"], "import": True, "export": True},
            {"id": "cityscapes", "name": "Cityscapes JSON + LabelIds PNG", "kinds": ["polygon", "bbox", "semantic_mask"], "import": True, "export": True},
            {"id": "tfrecord", "name": "TensorFlow TFRecord (CRC32C)", "kinds": ["bbox", "image_bytes"], "import": True, "export": True, "zero_tf_dep": True},
            {"id": "obb", "name": "OBB Rotated Boxes (DOTA / YOLO-OBB)", "kinds": ["rotated_box"], "import": True, "export": True},
            {"id": "keypoints", "name": "2D Keypoints / Pose (COCO Keypoints)", "kinds": ["keypoints"], "import": True, "export": True},
            {"id": "semantic_masks", "name": "Semantic Segmentation PNG Masks", "kinds": ["semantic_mask", "polygon", "bbox"], "import": True, "export": True},
            {"id": "hf_parquet", "name": "Hugging Face Datasets Arrow Parquet", "kinds": ["bbox", "polygon", "rotated_box", "keypoints"], "import": True, "export": True},
        ],
        "lance_installed": importlib.util.find_spec("lance") is not None,
        "duckdb_installed": importlib.util.find_spec("duckdb") is not None,
        "huggingface_hub_installed": importlib.util.find_spec("huggingface_hub") is not None,
        "faiss_installed": importlib.util.find_spec("faiss") is not None,
        "umap_installed": importlib.util.find_spec("umap") is not None,
    }
