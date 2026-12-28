"""Built-in Example OcuCycle Plugin: Dataset Folder & Class Balance Report (Apache-2.0)."""

from __future__ import annotations

from collections import Counter
from typing import Any

from pydantic import BaseModel, Field

from visionops.core.plugins import OperatorContext, ocucycle_operator

_IMG_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


class BalanceReportParams(BaseModel):
    root: str = Field(default="output", description="Root to inspect: output or input")
    imbalance_ratio_warn: float = Field(default=5.0, ge=1.1, le=100.0, description="Warn when max/min class count exceeds this ratio")


@ocucycle_operator(
    name="class_balance_report",
    title="Folder / Class Balance & Gini Report",
    description="Computes sample distribution across top-level folders/classes and calculates Gini imbalance coefficient.",
    category="analytics",
    params_model=BalanceReportParams,
    requires_approval=False,
)
def run_class_balance_report(ctx: OperatorContext, params: BalanceReportParams) -> dict[str, Any]:
    base = ctx.input_root if params.root == "input" else ctx.output_root
    counts: Counter[str] = Counter()
    if base.exists():
        for p in base.rglob("*"):
            if p.is_file() and p.suffix.lower() in _IMG_EXTS:
                rel = p.relative_to(base).as_posix()
                bucket = rel.split("/", 1)[0] if "/" in rel else "(root)"
                counts[bucket] += 1

    vals = sorted(counts.values())
    total = sum(vals)
    gini = 0.0
    if vals and total > 0:
        n = len(vals)
        cum = sum((2 * (i + 1) - n - 1) * v for i, v in enumerate(vals))
        gini = round(cum / (n * total), 4)
    ratio = round((max(vals) / max(1, min(vals))), 3) if vals else 1.0
    return {
        "project_id": ctx.project_id,
        "root": params.root,
        "total_images": total,
        "buckets": len(counts),
        "gini_imbalance": gini,
        "max_to_min_ratio": ratio,
        "imbalance_warning": ratio > params.imbalance_ratio_warn,
        "distribution": dict(counts.most_common(30)),
    }
