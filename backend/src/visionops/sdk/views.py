"""Composable lazy dataset views compiled directly to read-only DuckDB SQL + zero-copy Arrow (Stage 2).

Example:
    from visionops.sdk.views import OcuCycleView

    view = (
        OcuCycleView.from_catalog(analytics, project_id="default")
        .match("blur_score < 40")
        .filter_labels(class_name="pedestrian", min_boxes=1)
        .sort_by("hardness", desc=True)
        .limit(50)
    )
    print(view.to_sql())
    result = view.execute()
    patches = view.to_patches()
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from visionops.core.analytics.duckdb_engine import (
    CatalogAnalyticsEngine,
    compile_nl_to_sql_where,
    validate_readonly_sql_where,
)
from visionops.storage.catalog import DEFAULT_PROJECT_ID


@dataclass(frozen=True)
class OcuCycleView:
    """Immutable, chainable lazy view over an OcuCycle project catalog (FiftyOne-style ergonomics, DuckDB speed)."""

    _analytics: CatalogAnalyticsEngine
    project_id: str = DEFAULT_PROJECT_ID
    root_alias: str = "output"
    media_type: str = "image"
    run_id: str | None = None
    _predicates: tuple[str, ...] = field(default_factory=tuple)
    _split: str = ""
    _label_state: str = ""
    _class_name: str = ""
    _error_type: str = ""
    _sort_by: str = "mtime_desc"
    _limit: int = 200
    _offset: int = 0
    _patch_mode: bool = False
    _frame_mode: bool = False

    @classmethod
    def from_catalog(
        cls,
        analytics: CatalogAnalyticsEngine,
        *,
        project_id: str = DEFAULT_PROJECT_ID,
        root_alias: str = "output",
        media_type: str = "image",
        run_id: str | None = None,
    ) -> "OcuCycleView":
        return cls(
            _analytics=analytics,
            project_id=project_id,
            root_alias=root_alias,
            media_type=media_type,
            run_id=run_id,
        )

    def _clone(self, **changes: Any) -> "OcuCycleView":
        vals = {
            "_analytics": self._analytics,
            "project_id": self.project_id,
            "root_alias": self.root_alias,
            "media_type": self.media_type,
            "run_id": self.run_id,
            "_predicates": self._predicates,
            "_split": self._split,
            "_label_state": self._label_state,
            "_class_name": self._class_name,
            "_error_type": self._error_type,
            "_sort_by": self._sort_by,
            "_limit": self._limit,
            "_offset": self._offset,
            "_patch_mode": self._patch_mode,
            "_frame_mode": self._frame_mode,
        }
        vals.update(changes)
        return OcuCycleView(**vals)

    def match(self, expr: str) -> "OcuCycleView":
        """Append a safe SQL WHERE predicate or natural-language filter expression."""
        _mode, where_sql = compile_nl_to_sql_where(expr)
        return self._clone(_predicates=self._predicates + (where_sql,))

    def filter_labels(
        self,
        *,
        class_name: str = "",
        split: str = "",
        label_state: str = "",
        min_boxes: int | None = None,
        min_confidence: float | None = None,
        error_type: str = "",
    ) -> "OcuCycleView":
        """Filter samples by class, split, label state, minimum box count, confidence, or TIDE error type."""
        preds = list(self._predicates)
        if min_boxes is not None:
            preds.append(f"box_count >= {int(min_boxes)}")
        if min_confidence is not None:
            preds.append(f"avg_confidence >= {float(min_confidence)}")
        return self._clone(
            _predicates=tuple(preds),
            _class_name=class_name or self._class_name,
            _split=split or self._split,
            _label_state=label_state or self._label_state,
            _error_type=error_type or self._error_type,
        )

    def sort_by(self, field_name: str, *, desc: bool = True) -> "OcuCycleView":
        """Sort the lazy view by quality, error, size, or timestamp fields."""
        mapping = {
            "mtime": "mtime_desc",
            "id": "id_asc",
            "size": "size_desc",
            "name": "name_asc",
            "uniqueness": "uniqueness_desc",
            "representativeness": "representativeness_desc",
            "hardness": "hardness_desc",
            "mistakenness": "mistakenness_desc",
            "blur": "blur_desc" if desc else "blur_asc",
            "blur_score": "blur_desc" if desc else "blur_asc",
            "brightness": "brightness_desc" if desc else "brightness_asc",
            "fp": "fp_desc",
            "fn": "fn_desc",
            "box_count": "box_count_desc",
        }
        return self._clone(_sort_by=mapping.get(field_name.strip().lower(), field_name))

    def limit(self, n: int, *, offset: int = 0) -> "OcuCycleView":
        return self._clone(_limit=max(1, int(n)), _offset=max(0, int(offset)))

    def to_patches(self) -> "OcuCycleView":
        """Switch execution output to object/bounding-box patch records extracted from matching samples."""
        return self._clone(_patch_mode=True, _frame_mode=False)

    def to_frames(self) -> "OcuCycleView":
        """Switch execution scope to video/frame assets."""
        return self._clone(_frame_mode=True, _patch_mode=False, media_type="all")

    def to_sql(self) -> str:
        """Return the compiled read-only DuckDB WHERE clause."""
        if not self._predicates:
            return "1 = 1"
        return validate_readonly_sql_where(" AND ".join(f"({p})" for p in self._predicates))

    def execute(self) -> dict[str, Any]:
        """Materialize the lazy view through the read-only DuckDB engine."""
        where_expr = f"sql:{self.to_sql()}" if self._predicates else ""
        res = self._analytics.query_facets_and_slice(
            project_id=self.project_id,
            root_alias=self.root_alias,
            media_type=self.media_type,
            nl_or_sql=where_expr,
            split=self._split,
            label_state=self._label_state,
            class_name=self._class_name,
            error_type=self._error_type,
            run_id=self.run_id,
            sort_by=self._sort_by,
            limit=self._limit,
            offset=self._offset,
        )
        if self._patch_mode:
            paths = [it["relative_path"] for it in res["items"]]
            ov = self._analytics.get_batch_overlays(
                project_id=self.project_id,
                relative_paths=paths,
                run_a_id=self.run_id,
                include_gt=True,
            )["overlays"]
            patches: list[dict[str, Any]] = []
            for rel in paths:
                entry = ov.get(rel, {})
                for src_key in ("gt", "model_a"):
                    for box in entry.get(src_key, []):
                        patches.append(
                            {
                                "relative_path": rel,
                                "source": src_key,
                                "label": box.get("label"),
                                "box_xyxy": box.get("box_xyxy"),
                                "score": box.get("score"),
                                "match_status": box.get("match_status"),
                            }
                        )
            res["view_mode"] = "patches"
            res["patches"] = patches
            res["patch_count"] = len(patches)
        elif self._frame_mode:
            res["view_mode"] = "frames"
        else:
            res["view_mode"] = "samples"
        return res

    def to_arrow(self):
        """Return matching view rows directly as a zero-copy PyArrow Table."""
        import pyarrow as pa  # type: ignore[import-not-found]

        res = self.execute()
        rows = res.get("patches") if self._patch_mode else res.get("items", [])
        if not rows:
            return pa.table({})
        return pa.Table.from_pylist(rows)
