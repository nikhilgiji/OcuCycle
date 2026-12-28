"""High-level ergonomic Python SDK `OcuCycleDataset` with PyTorch, HuggingFace, WebDataset & Jupyter support.

Pure Apache-2.0 — works directly against local OcuCycle workspaces (zero daemon required)
or remote OcuCycle servers, with zero-friction conversion to:
- ``torch.utils.data.DataLoader``
- Hugging Face ``datasets.Dataset`` (or ``pyarrow.Table`` fallback)
- Deterministic WebDataset ``.tar`` shards + ``DeterministicShardStreamer``
- Self-contained interactive HTML/SVG Jupyter & Colab grid previews
"""

from __future__ import annotations

import base64
import html
import io
import json
import uuid
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterator, Sequence, overload

import numpy as np
from PIL import Image

from visionops.config import Settings
from visionops.storage.catalog import DEFAULT_PROJECT_ID, AssetQueryFilter, MediaCatalog
from visionops.storage.sharding import ContentAddressedBlobStore, export_webdataset_shards
from visionops.storage.streaming_and_ray import DeterministicShardStreamer
from visionops.storage.vcs import VisionVCSRepo

_CLASS_PALETTE = (
    "#2563eb",
    "#16a34a",
    "#ea580c",
    "#9333ea",
    "#0891b2",
    "#e11d48",
    "#ca8a04",
    "#4f46e5",
)


def _color_for_label(label: str) -> str:
    idx = sum(ord(ch) for ch in label) % len(_CLASS_PALETTE)
    return _CLASS_PALETTE[idx]


def _encode_thumb_data_uri(image_path: Path | None, max_width: int = 320) -> tuple[str, int, int]:
    if image_path is None or not image_path.is_file():
        return "", 0, 0
    try:
        with Image.open(image_path) as im:
            orig_w, orig_h = int(im.width), int(im.height)
            rgb = im.convert("RGB")
            if orig_w > max_width:
                scale = max_width / float(orig_w)
                rgb = rgb.resize((max(1, int(orig_w * scale)), max(1, int(orig_h * scale))), Image.Resampling.BILINEAR)
            buf = io.BytesIO()
            rgb.save(buf, format="JPEG", quality=80)
            b64 = base64.b64encode(buf.getvalue()).decode("ascii")
            return f"data:image/jpeg;base64,{b64}", orig_w, orig_h
    except Exception:
        return "", 0, 0


def _ann_label(ann: dict[str, Any]) -> str:
    return str(ann.get("class_name") or ann.get("label") or "object")


def _svg_boxes_markup(annotations: list[dict[str, Any]], width: int, height: int) -> str:
    if not annotations or width <= 0 or height <= 0:
        return ""
    rects: list[str] = []
    for ann in annotations:
        box = ann.get("bbox_xyxy") or ann.get("box_xyxy")
        if not isinstance(box, (list, tuple)) or len(box) != 4:
            continue
        x1, y1, x2, y2 = [float(v) for v in box]
        bw = max(1.0, x2 - x1)
        bh = max(1.0, y2 - y1)
        lbl = _ann_label(ann)
        col = _color_for_label(lbl)
        safe_lbl = html.escape(lbl)
        rects.append(
            f'<rect x="{x1:.1f}" y="{y1:.1f}" width="{bw:.1f}" height="{bh:.1f}" '
            f'fill="none" stroke="{col}" stroke-width="{max(2.0, width / 180.0):.1f}" />'
            f'<text x="{x1 + 3:.1f}" y="{max(14.0, y1 - 3):.1f}" fill="{col}" '
            f'font-size="{max(12.0, width / 32.0):.1f}" font-family="ui-sans-serif,system-ui,sans-serif" '
            f'font-weight="600">{safe_lbl}</text>'
        )
    if not rects:
        return ""
    return (
        f'<svg class="ocu-overlay" viewBox="0 0 {width} {height}" preserveAspectRatio="none" '
        f'style="position:absolute;inset:0;width:100%;height:100%;pointer-events:none;">'
        + "".join(rects)
        + "</svg>"
    )


class JupyterPreviewHTML:
    """Self-contained HTML preview object implementing ``_repr_html_()`` for Jupyter & Colab."""

    def __init__(self, html_str: str) -> None:
        self.data = html_str

    def _repr_html_(self) -> str:
        return self.data

    def __str__(self) -> str:
        return self.data


@dataclass
class OcuCycleSample:
    """Single multimodal sample inside an ``OcuCycleDataset``."""

    sample_id: str
    relative_path: str
    image_path: Path | None = None
    split: str = "train"
    width: int = 0
    height: int = 0
    label_state: str = "unlabeled"
    annotations: list[dict[str, Any]] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)
    root_alias: str = "output"

    def load_image(self, mode: str = "RGB") -> Image.Image:
        if self.image_path is None or not self.image_path.is_file():
            raise FileNotFoundError(f"Sample image file not found: {self.image_path or self.relative_path}")
        with Image.open(self.image_path) as im:
            return im.convert(mode)

    def to_dict(self) -> dict[str, Any]:
        return {
            "sample_id": self.sample_id,
            "relative_path": self.relative_path,
            "image_path": str(self.image_path) if self.image_path else None,
            "split": self.split,
            "width": self.width,
            "height": self.height,
            "label_state": self.label_state,
            "annotations": list(self.annotations),
            "metadata": dict(self.metadata),
            "root_alias": self.root_alias,
        }

    def _repr_html_(self) -> str:
        uri, w, h = _encode_thumb_data_uri(self.image_path, max_width=420)
        vw = self.width or w
        vh = self.height or h
        svg = _svg_boxes_markup(self.annotations, vw, vh)
        labels = sorted({_ann_label(a) for a in self.annotations})
        pills = "".join(
            f'<span style="display:inline-block;padding:2px 7px;margin:2px;border-radius:999px;font-size:11px;'
            f'background:{_color_for_label(lbl)}22;color:{_color_for_label(lbl)};font-weight:600;">'
            f"{html.escape(lbl)}</span>"
            for lbl in labels
        )
        img_block = (
            f'<div style="position:relative;width:100%;max-width:420px;border-radius:8px;overflow:hidden;'
            f'background:#0f172a;"><img src="{uri}" style="display:block;width:100%;height:auto;" />{svg}</div>'
            if uri
            else '<div style="padding:24px;background:#1e293b;color:#94a3b8;border-radius:8px;">No local image file</div>'
        )
        return (
            '<div style="font-family:ui-sans-serif,system-ui,sans-serif;border:1px solid #cbd5e1;'
            'border-radius:10px;padding:12px;max-width:448px;background:#ffffff;color:#0f172a;">'
            f'<div style="font-weight:700;font-size:13px;margin-bottom:6px;">{html.escape(self.sample_id)} '
            f'<span style="font-weight:500;font-size:11px;color:#475569;">({html.escape(self.split)} · {vw}×{vh})</span></div>'
            f"{img_block}"
            f'<div style="margin-top:8px;">{pills or "<span style=color:#64748b;font-size:11px;>Unlabeled</span>"}</div>'
            "</div>"
        )


def _default_detection_collate(batch: list[tuple[Any, dict[str, Any]]]) -> tuple[list[Any], list[dict[str, Any]]]:
    images = [item[0] for item in batch]
    targets = [item[1] for item in batch]
    return images, targets


class OcuCycleDataset(Sequence[OcuCycleSample]):
    """Ergonomic, pure Apache-2.0 multimodal dataset wrapper for training & notebooks."""

    def __init__(
        self,
        samples: list[OcuCycleSample],
        *,
        name: str = "ocucycle_dataset",
        project_id: str = DEFAULT_PROJECT_ID,
        vcs_ref: str = "HEAD",
        ontology: dict[str, Any] | None = None,
    ) -> None:
        self._samples = list(samples)
        self.name = name
        self.project_id = project_id
        self.vcs_ref = vcs_ref
        self.ontology = ontology or {"classes": []}

    @classmethod
    def from_samples(
        cls,
        samples: Sequence[OcuCycleSample],
        *,
        name: str = "ocucycle_dataset",
        ontology: dict[str, Any] | None = None,
    ) -> OcuCycleDataset:
        return cls(list(samples), name=name, ontology=ontology)

    @classmethod
    def from_local(
        cls,
        *,
        state_dir: Path | str,
        output_root: Path | str | None = None,
        input_root: Path | str | None = None,
        project_id: str = DEFAULT_PROJECT_ID,
        vcs_ref: str = "HEAD",
        split: str | None = None,
        name: str | None = None,
    ) -> OcuCycleDataset:
        """Load a dataset directly from a local OcuCycle project (VisionVCS tree or MediaCatalog)."""
        st_dir = Path(state_dir).resolve()
        out_root = Path(output_root).resolve() if output_root else (st_dir.parent.parent / "data" / "output").resolve()
        in_root = Path(input_root).resolve() if input_root else (st_dir.parent.parent / "data" / "input").resolve()
        cfg = Settings(state_dir=st_dir, output_root=out_root, input_root=in_root)
        catalog = MediaCatalog(cfg)
        proj = catalog.get_project(project_id)
        if proj is None:
            for cand in catalog.list_projects():
                if cand.get("slug") == project_id:
                    proj = cand
                    project_id = cand["id"]
                    break
        if proj is None:
            raise ValueError(f"Unknown OcuCycle project: {project_id!r}")

        rm = catalog.get_root_manager(project_id)
        art_dir = st_dir if project_id == DEFAULT_PROJECT_ID else Path(proj["artifacts_root_path"]).resolve()
        vcs = VisionVCSRepo(art_dir / "visionvcs", blob_store=ContentAddressedBlobStore(art_dir / "blob_store"))

        samples: list[OcuCycleSample] = []
        ontology: dict[str, Any] = {"classes": []}
        tree_samples: dict[str, Any] = {}
        try:
            cid = vcs.resolve_ref(vcs_ref)
            tree_samples, ontology = vcs.get_commit_tree(cid)
        except Exception:
            tree_samples = {}

        if tree_samples:
            for sid in sorted(tree_samples.keys()):
                entry = tree_samples[sid]
                sp = str(entry.get("split") or "train")
                if split and sp != split:
                    continue
                alias = str(entry.get("root_alias") or "output")
                rel = str(entry.get("relative_path") or sid)
                img_path: Path | None = None
                try:
                    cand = rm.resolve(alias, rel, require_writable=False)
                    if cand.is_file():
                        img_path = cand
                except Exception:
                    img_path = None
                meta = dict(entry.get("metadata") or {})
                samples.append(
                    OcuCycleSample(
                        sample_id=sid,
                        relative_path=rel,
                        image_path=img_path,
                        split=sp,
                        width=int(meta.get("width") or 0),
                        height=int(meta.get("height") or 0),
                        label_state=str(entry.get("label_state") or "unlabeled"),
                        annotations=list(entry.get("annotations") or []),
                        metadata=meta,
                        root_alias=alias,
                    )
                )
        else:
            # Fallback to indexed MediaCatalog images when no VisionVCS commit exists yet
            page = catalog.query_assets_keyset(
                AssetQueryFilter(project_id=project_id, root_alias="output", media_type="image"),
                limit=500,
                include_total=False,
            )
            for row in page.get("items", []):
                rel = str(row["relative_path"])
                img_path = None
                try:
                    cand = rm.resolve("output", rel, require_writable=False)
                    if cand.is_file():
                        img_path = cand
                except Exception:
                    pass
                samples.append(
                    OcuCycleSample(
                        sample_id=rel,
                        relative_path=rel,
                        image_path=img_path,
                        split="unassigned",
                        width=int(row.get("width") or 0),
                        height=int(row.get("height") or 0),
                        root_alias="output",
                    )
                )

        return cls(
            samples,
            name=name or proj.get("name") or project_id,
            project_id=project_id,
            vcs_ref=vcs_ref,
            ontology=ontology,
        )

    def __len__(self) -> int:
        return len(self._samples)

    @overload
    def __getitem__(self, index: int) -> OcuCycleSample: ...

    @overload
    def __getitem__(self, index: slice) -> OcuCycleDataset: ...

    def __getitem__(self, index: int | slice) -> OcuCycleSample | OcuCycleDataset:
        if isinstance(index, slice):
            return OcuCycleDataset(
                self._samples[index],
                name=self.name,
                project_id=self.project_id,
                vcs_ref=self.vcs_ref,
                ontology=self.ontology,
            )
        return self._samples[index]

    def __iter__(self) -> Iterator[OcuCycleSample]:
        return iter(self._samples)

    def select_split(self, split: str) -> OcuCycleDataset:
        target = split.strip().lower()
        return OcuCycleDataset(
            [s for s in self._samples if s.split.lower() == target],
            name=f"{self.name}[{target}]",
            project_id=self.project_id,
            vcs_ref=self.vcs_ref,
            ontology=self.ontology,
        )

    def filter(self, predicate: Callable[[OcuCycleSample], bool]) -> OcuCycleDataset:
        return OcuCycleDataset(
            [s for s in self._samples if predicate(s)],
            name=self.name,
            project_id=self.project_id,
            vcs_ref=self.vcs_ref,
            ontology=self.ontology,
        )

    def class_counts(self) -> dict[str, int]:
        counts: Counter[str] = Counter()
        for s in self._samples:
            for ann in s.annotations:
                counts[_ann_label(ann)] += 1
        return dict(counts.most_common())

    def summary(self) -> dict[str, Any]:
        splits = Counter(s.split for s in self._samples)
        return {
            "name": self.name,
            "project_id": self.project_id,
            "vcs_ref": self.vcs_ref,
            "num_samples": len(self._samples),
            "splits": dict(splits),
            "total_annotations": sum(len(s.annotations) for s in self._samples),
            "class_counts": self.class_counts(),
        }

    # ------------------------------------------------------------------
    # Framework Conversions: PyTorch DataLoader, HuggingFace & WebDataset
    # ------------------------------------------------------------------
    def to_pytorch_dataset(
        self,
        *,
        transform: Callable[[Image.Image], Any] | None = None,
        return_tensor: bool = True,
    ) -> Any:
        """Return a ``torch.utils.data.Dataset`` yielding ``(image, target_dict)`` tuples."""
        import torch
        from torch.utils.data import Dataset

        samples = self._samples
        classes = sorted(self.class_counts().keys())
        label_to_id = {name: i for i, name in enumerate(classes)}

        class _TorchOcuCycleDataset(Dataset):
            def __len__(self) -> int:
                return len(samples)

            def __getitem__(self, idx: int) -> tuple[Any, dict[str, Any]]:
                s = samples[idx]
                img = s.load_image("RGB")
                if transform is not None:
                    img_out = transform(img)
                elif return_tensor:
                    arr = np.asarray(img, dtype=np.float32) / 255.0
                    img_out = torch.from_numpy(arr).permute(2, 0, 1).contiguous()
                else:
                    img_out = img

                boxes: list[list[float]] = []
                labels: list[int] = []
                label_names: list[str] = []
                for ann in s.annotations:
                    bb = ann.get("bbox_xyxy") or ann.get("box_xyxy")
                    if isinstance(bb, (list, tuple)) and len(bb) == 4:
                        boxes.append([float(v) for v in bb])
                        lname = _ann_label(ann)
                        label_names.append(lname)
                        labels.append(label_to_id.get(lname, -1))

                target = {
                    "sample_id": s.sample_id,
                    "split": s.split,
                    "boxes": torch.tensor(boxes, dtype=torch.float32) if boxes else torch.zeros((0, 4), dtype=torch.float32),
                    "labels": torch.tensor(labels, dtype=torch.int64) if labels else torch.zeros((0,), dtype=torch.int64),
                    "label_names": label_names,
                }
                return img_out, target

        return _TorchOcuCycleDataset()

    def to_pytorch_dataloader(
        self,
        *,
        batch_size: int = 8,
        shuffle: bool = False,
        num_workers: int = 0,
        transform: Callable[[Image.Image], Any] | None = None,
        return_tensor: bool = True,
        collate_fn: Callable[..., Any] | None = None,
    ) -> Any:
        """Create a ready-to-iterate ``torch.utils.data.DataLoader``."""
        from torch.utils.data import DataLoader

        ds = self.to_pytorch_dataset(transform=transform, return_tensor=return_tensor)
        return DataLoader(
            ds,
            batch_size=max(1, int(batch_size)),
            shuffle=bool(shuffle),
            num_workers=max(0, int(num_workers)),
            collate_fn=collate_fn or _default_detection_collate,
        )

    def to_arrow_table(self, *, include_images: bool = False) -> Any:
        """Convert dataset metadata, annotations, and optional image bytes to a PyArrow Table."""
        import pyarrow as pa

        rows: list[dict[str, Any]] = []
        for s in self._samples:
            boxes = [
                [float(v) for v in (a.get("bbox_xyxy") or a.get("box_xyxy"))]
                for a in s.annotations
                if isinstance(a.get("bbox_xyxy") or a.get("box_xyxy"), (list, tuple))
                and len(a.get("bbox_xyxy") or a.get("box_xyxy")) == 4
            ]
            labels = [_ann_label(a) for a in s.annotations]
            row: dict[str, Any] = {
                "sample_id": s.sample_id,
                "relative_path": s.relative_path,
                "image_path": str(s.image_path) if s.image_path else "",
                "split": s.split,
                "width": int(s.width),
                "height": int(s.height),
                "labels": labels,
                "bboxes_xyxy": boxes,
                "annotations_json": json.dumps(s.annotations),
            }
            if include_images:
                row["image_bytes"] = s.image_path.read_bytes() if (s.image_path and s.image_path.is_file()) else b""
            rows.append(row)
        return pa.Table.from_pylist(rows)

    def to_huggingface_dataset(self, *, include_images: bool = False) -> Any:
        """Convert to ``datasets.Dataset`` (if HuggingFace ``datasets`` is installed) or ``pyarrow.Table``."""
        table = self.to_arrow_table(include_images=include_images)
        try:
            import datasets as hf_datasets  # type: ignore[import-not-found]

            return hf_datasets.Dataset(table)
        except ImportError:
            return table

    def to_webdataset(
        self,
        output_dir: Path | str,
        *,
        shard_max_mb: float = 100.0,
        deduplicate_exact: bool = False,
        split_name: str = "train",
    ) -> dict[str, Any]:
        """Export samples into deterministic WebDataset ``.tar`` shards + ready ``DeterministicShardStreamer``."""
        out_path = Path(output_dir).resolve()
        out_path.mkdir(parents=True, exist_ok=True)
        items: list[dict[str, Any]] = []
        for s in self._samples:
            if s.image_path is None or not s.image_path.is_file():
                continue
            items.append(
                {
                    "abs_path": str(s.image_path),
                    "relative_path": s.relative_path,
                    "root_alias": s.root_alias,
                    "split": s.split,
                    "metadata": {
                        "sample_id": s.sample_id,
                        "split": s.split,
                        "width": s.width,
                        "height": s.height,
                        "annotations": s.annotations,
                    },
                }
            )
        if not items:
            raise ValueError("No samples with readable local image files found for WebDataset export.")

        manifest = export_webdataset_shards(
            items=items,
            output_dir=out_path,
            shard_max_mb=shard_max_mb,
            deduplicate_exact=deduplicate_exact,
            split_name=split_name,
        )
        streamer = DeterministicShardStreamer(out_path, shuffle_shards=False)
        return {"shards_dir": str(out_path), "manifest": manifest, "streamer": streamer}

    # ------------------------------------------------------------------
    # Interactive Jupyter / Colab HTML Grid Preview
    # ------------------------------------------------------------------
    def _build_grid_html(self, *, limit: int = 12, split: str | None = None, show_boxes: bool = True) -> str:
        subset = [s for s in self._samples if not split or s.split.lower() == split.lower()]
        shown = subset[: max(1, min(int(limit), 48))]
        widget_id = f"ocu_grid_{uuid.uuid4().hex[:8]}"
        splits_present = sorted({s.split for s in subset})
        summary = self.summary()

        cards_html: list[str] = []
        for s in shown:
            uri, w, h = _encode_thumb_data_uri(s.image_path, max_width=280)
            vw = s.width or w
            vh = s.height or h
            svg = _svg_boxes_markup(s.annotations, vw, vh) if show_boxes else ""
            lbls = sorted({_ann_label(a) for a in s.annotations})
            badges = "".join(
                f'<span style="padding:1px 6px;border-radius:999px;font-size:10px;background:{_color_for_label(l)}22;'
                f'color:{_color_for_label(l)};font-weight:600;margin-right:3px;">{html.escape(l)}</span>'
                for l in lbls[:4]
            )
            media = (
                f'<div style="position:relative;aspect-ratio:16/9;background:#0f172a;overflow:hidden;">'
                f'<img src="{uri}" style="width:100%;height:100%;object-fit:cover;display:block;" />{svg}</div>'
                if uri
                else '<div style="aspect-ratio:16/9;background:#1e293b;color:#94a3b8;display:flex;align-items:center;'
                'justify-content:center;font-size:11px;">No image on disk</div>'
            )
            cards_html.append(
                f'<div class="{widget_id}-card" data-split="{html.escape(s.split)}" '
                'style="border:1px solid #cbd5e1;border-radius:8px;overflow:hidden;background:#ffffff;">'
                f"{media}"
                '<div style="padding:7px 8px;">'
                f'<div style="font-size:11px;font-weight:600;white-space:nowrap;overflow:hidden;text-overflow:ellipsis;" '
                f'title="{html.escape(s.sample_id)}">{html.escape(Path(s.sample_id).name)}</div>'
                f'<div style="font-size:10px;color:#64748b;margin:2px 0 4px;">{html.escape(s.split)} · '
                f"{len(s.annotations)} box(es)</div>"
                f"<div>{badges}</div>"
                "</div></div>"
            )

        split_buttons = "".join(
            f'<button type="button" onclick="(function(){{'
            f"document.querySelectorAll('.{widget_id}-card').forEach(function(c){{"
            f"c.style.display=({json.dumps(sp)}==='all'||c.dataset.split==={json.dumps(sp)})?'':'none';}});"
            f'}})()" style="padding:3px 9px;border-radius:6px;border:1px solid #cbd5e1;background:#f8fafc;'
            f'cursor:pointer;font-size:11px;margin-right:4px;">{html.escape(sp)}</button>'
            for sp in (["all"] + splits_present)
        )
        toggle_boxes_btn = (
            f'<button type="button" onclick="(function(){{'
            f"document.querySelectorAll('#{widget_id} .ocu-overlay').forEach(function(el){{"
            f"el.style.display=(el.style.display==='none')?'':'none';}});"
            f'}})()" style="padding:3px 9px;border-radius:6px;border:1px solid #2563eb;background:#eff6ff;'
            'color:#1d4ed8;cursor:pointer;font-size:11px;font-weight:600;">Toggle Boxes</button>'
        )

        return (
            f'<div id="{widget_id}" style="font-family:ui-sans-serif,system-ui,sans-serif;border:1px solid #cbd5e1;'
            'border-radius:12px;padding:12px;background:#f8fafc;color:#0f172a;">'
            '<div style="display:flex;flex-wrap:wrap;align-items:center;justify-content:space-between;gap:8px;'
            'margin-bottom:10px;">'
            f'<div><strong style="font-size:14px;">OcuCycleDataset: {html.escape(self.name)}</strong> '
            f'<span style="font-size:12px;color:#475569;">({summary["num_samples"]} samples · '
            f'{summary["total_annotations"]} boxes · showing {len(shown)})</span></div>'
            f"<div>{split_buttons}{toggle_boxes_btn}</div>"
            "</div>"
            '<div style="display:grid;grid-template-columns:repeat(auto-fill,minmax(200px,1fr));gap:10px;">'
            + "".join(cards_html)
            + "</div></div>"
        )

    def show_grid(self, *, limit: int = 12, split: str | None = None, show_boxes: bool = True) -> Any:
        """Render an interactive HTML/SVG thumbnail & box preview widget for Jupyter / Colab."""
        markup = self._build_grid_html(limit=limit, split=split, show_boxes=show_boxes)
        try:
            from IPython.display import HTML  # type: ignore[import-not-found]

            return HTML(markup)
        except ImportError:
            return JupyterPreviewHTML(markup)

    def _repr_html_(self) -> str:
        return self._build_grid_html(limit=8, show_boxes=True)
