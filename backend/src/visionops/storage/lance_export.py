"""Unified Multimodal Lance / Arrow Columnar Dataset Exporter (Apache-2.0).

Exports unified multimodal rows combining:
  - Media metadata + optional embedded raw image bytes
  - Embedding float32 vectors (from SimilarityEngine)
  - Brain quality scores (blur, brightness, uniqueness, representativeness, hardness, mistakenness)
  - Canonical annotations JSON + class lists + split metadata

Writes a native versioned `.lance` dataset when `lance` (pylance) is installed,
or a lossless Lance-compatible Apache Arrow Parquet + IPC bundle (`dataset.parquet` +
`dataset.arrow` + `lance_manifest.json`) with zero extra dependencies.
"""

from __future__ import annotations

import importlib.util
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.ipc as pa_ipc
import pyarrow.parquet as pq
from sqlalchemy import select
from sqlalchemy.orm import Session

from visionops.core.similarity.engine import AssetEmbeddingRow, SimilarityEngine
from visionops.storage.analytics_models import SamplePredictionRow, SampleQualityRow
from visionops.storage.catalog import DEFAULT_PROJECT_ID, MediaAssetRow, MediaCatalog


def export_multimodal_lance_dataset(
    catalog: MediaCatalog,
    similarity: SimilarityEngine,
    *,
    project_id: str = DEFAULT_PROJECT_ID,
    output_dir: Path,
    root_alias: str = "output",
    parent_dir: str = "",
    embedder_id: str = "visionops-spatial-v1",
    include_image_bytes: bool = False,
    limit: int = 50000,
) -> dict[str, Any]:
    """Export unified media + vectors + annotations + quality scores into Lance or Arrow Parquet bundle."""
    t0 = time.perf_counter()
    output_dir.mkdir(parents=True, exist_ok=True)
    roots = catalog.get_root_manager(project_id)

    with Session(catalog.engine) as session:
        q = (
            select(MediaAssetRow)
            .where(
                MediaAssetRow.project_id == project_id,
                MediaAssetRow.root_alias == root_alias,
                MediaAssetRow.media_type == "image",
            )
            .order_by(MediaAssetRow.id.asc())
            .limit(max(1, min(limit, 200000)))
        )
        if parent_dir.strip():
            prefix = parent_dir.strip().strip("/")
            q = q.where(
                (MediaAssetRow.parent_dir == prefix) | (MediaAssetRow.parent_dir.like(f"{prefix}/%"))
            )
        assets = session.scalars(q).all()

        emb_rows = session.execute(
            select(
                AssetEmbeddingRow.relative_path,
                AssetEmbeddingRow.vector_blob,
                AssetEmbeddingRow.dim,
                AssetEmbeddingRow.sha256_hash,
            ).where(
                AssetEmbeddingRow.project_id == project_id,
                AssetEmbeddingRow.root_alias == root_alias,
                AssetEmbeddingRow.embedder_id == embedder_id,
            )
        ).all()
        emb_map: dict[str, tuple[list[float], str]] = {}
        emb_dim = 0
        for rel, blob, dim, sha in emb_rows:
            emb_dim = int(dim)
            vec = np.frombuffer(blob, dtype=np.float32, count=int(dim)).tolist()
            emb_map[str(rel)] = (vec, str(sha or ""))

        qual_rows = session.scalars(
            select(SampleQualityRow).where(
                SampleQualityRow.project_id == project_id,
                SampleQualityRow.root_alias == root_alias,
            )
        ).all()
        qual_map = {r.relative_path: r for r in qual_rows}

        pred_rows = session.scalars(
            select(SamplePredictionRow).where(
                SamplePredictionRow.project_id == project_id,
                SamplePredictionRow.root_alias == root_alias,
            )
        ).all()
        gt_map: dict[str, str] = {}
        for pr in pred_rows:
            if pr.relative_path not in gt_map and pr.gt_json and pr.gt_json != "[]":
                gt_map[pr.relative_path] = pr.gt_json

    tags_path = similarity._project_artifacts_dir(project_id) / "sample_tags.json"
    tags_map: dict[str, list[str]] = {}
    if tags_path.exists():
        try:
            tags_map = json.loads(tags_path.read_text(encoding="utf-8"))
        except Exception:
            tags_map = {}

    cols: dict[str, list[Any]] = {
        "sample_id": [],
        "root_alias": [],
        "relative_path": [],
        "parent_dir": [],
        "size_bytes": [],
        "width": [],
        "height": [],
        "sha256": [],
        "split": [],
        "label_state": [],
        "classes_json": [],
        "tags_json": [],
        "annotations_json": [],
        "blur_score": [],
        "brightness": [],
        "uniqueness": [],
        "representativeness": [],
        "hardness": [],
        "mistakenness": [],
        "embedding": [],
    }
    if include_image_bytes:
        cols["image_bytes"] = []

    zero_vec = [0.0] * emb_dim if emb_dim > 0 else []
    for a in assets:
        rel = str(a.relative_path)
        qm = qual_map.get(rel)
        em = emb_map.get(rel)
        cols["sample_id"].append(rel)
        cols["root_alias"].append(str(a.root_alias))
        cols["relative_path"].append(rel)
        cols["parent_dir"].append(str(a.parent_dir))
        cols["size_bytes"].append(int(a.size_bytes))
        cols["width"].append(int(qm.width) if (qm and qm.width is not None) else 0)
        cols["height"].append(int(qm.height) if (qm and qm.height is not None) else 0)
        cols["sha256"].append(em[1] if em else "")
        cols["split"].append(str(qm.split) if qm else "unassigned")
        cols["label_state"].append(str(qm.label_state) if qm else "unlabeled")
        cols["classes_json"].append(str(qm.classes_json) if qm else "[]")
        cols["tags_json"].append(json.dumps(tags_map.get(rel, [])))
        cols["annotations_json"].append(gt_map.get(rel, "[]"))
        cols["blur_score"].append(float(qm.blur_score) if (qm and qm.blur_score is not None) else None)
        cols["brightness"].append(float(qm.brightness) if (qm and qm.brightness is not None) else None)
        cols["uniqueness"].append(float(qm.uniqueness) if (qm and qm.uniqueness is not None) else None)
        cols["representativeness"].append(float(qm.representativeness) if (qm and qm.representativeness is not None) else None)
        cols["hardness"].append(float(qm.hardness) if (qm and qm.hardness is not None) else None)
        cols["mistakenness"].append(float(qm.mistakenness) if (qm and qm.mistakenness is not None) else None)
        cols["embedding"].append(em[0] if em else zero_vec)
        if include_image_bytes:
            img_b = b""
            try:
                p = roots.resolve(str(a.root_alias), rel, require_writable=False)
                if p.is_file():
                    img_b = p.read_bytes()
            except Exception:
                img_b = b""
            cols["image_bytes"].append(img_b)

    arrays: dict[str, pa.Array] = {
        "sample_id": pa.array(cols["sample_id"], type=pa.string()),
        "root_alias": pa.array(cols["root_alias"], type=pa.string()),
        "relative_path": pa.array(cols["relative_path"], type=pa.string()),
        "parent_dir": pa.array(cols["parent_dir"], type=pa.string()),
        "size_bytes": pa.array(cols["size_bytes"], type=pa.int64()),
        "width": pa.array(cols["width"], type=pa.int32()),
        "height": pa.array(cols["height"], type=pa.int32()),
        "sha256": pa.array(cols["sha256"], type=pa.string()),
        "split": pa.array(cols["split"], type=pa.string()),
        "label_state": pa.array(cols["label_state"], type=pa.string()),
        "classes_json": pa.array(cols["classes_json"], type=pa.string()),
        "tags_json": pa.array(cols["tags_json"], type=pa.string()),
        "annotations_json": pa.array(cols["annotations_json"], type=pa.string()),
        "blur_score": pa.array(cols["blur_score"], type=pa.float32()),
        "brightness": pa.array(cols["brightness"], type=pa.float32()),
        "uniqueness": pa.array(cols["uniqueness"], type=pa.float32()),
        "representativeness": pa.array(cols["representativeness"], type=pa.float32()),
        "hardness": pa.array(cols["hardness"], type=pa.float32()),
        "mistakenness": pa.array(cols["mistakenness"], type=pa.float32()),
        "embedding": pa.array(cols["embedding"], type=pa.list_(pa.float32())),
    }
    if include_image_bytes:
        arrays["image_bytes"] = pa.array(cols["image_bytes"], type=pa.binary())

    table = pa.table(arrays)
    lance_installed = importlib.util.find_spec("lance") is not None
    format_used = "arrow_parquet_bundle"
    lance_uri: str | None = None

    if lance_installed:
        try:
            import lance  # type: ignore[import-not-found]

            ds_path = output_dir / "dataset.lance"
            lance.write_dataset(table, str(ds_path), mode="overwrite")
            format_used = "lance"
            lance_uri = str(ds_path)
        except Exception:
            format_used = "arrow_parquet_bundle"

    # Always write Arrow Parquet + IPC so DuckDB/Polars/Arrow can query zero-copy directly
    pq_path = output_dir / "dataset.parquet"
    ipc_path = output_dir / "dataset.arrow"
    pq.write_table(table, pq_path, compression="zstd")
    with pa_ipc.new_file(str(ipc_path), table.schema) as writer:
        writer.write_table(table)

    manifest = {
        "schema_version": "ocucycle.lance_bundle.v1",
        "project_id": project_id,
        "format_used": format_used,
        "lance_native_uri": lance_uri,
        "parquet_path": str(pq_path),
        "arrow_ipc_path": str(ipc_path),
        "row_count": int(table.num_rows),
        "embedding_dim": emb_dim,
        "embeddings_populated": len(emb_map),
        "include_image_bytes": include_image_bytes,
        "columns": table.column_names,
        "exported_at_unix": time.time(),
    }
    (output_dir / "lance_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    return {
        **manifest,
        "output_dir": str(output_dir),
        "parquet_bytes": pq_path.stat().st_size,
        "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
    }
