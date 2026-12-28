"""Built-in Example OcuCycle Plugin: Aspect Ratio & Resolution Auditor (Apache-2.0).

Drop any Python file like this into `plugins/` to automatically generate:
- A native UI form panel (from the Pydantic schema)
- A durable background job (`plugin.run`)
- A CLI subcommand (`vision plugin run aspect_ratio_auditor`)
- An MCP agent tool (`plugin.aspect_ratio_auditor`)
"""

from __future__ import annotations

from collections import Counter
from typing import Any

from PIL import Image
from pydantic import BaseModel, Field

from visionops.core.plugins import OperatorContext, ocucycle_operator

_IMG_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}


class AspectRatioParams(BaseModel):
    subfolder: str = Field(default="", description="Optional subfolder under output/ to inspect")
    min_edge_px: int = Field(default=256, ge=16, le=8192, description="Flag images smaller than this edge")
    max_aspect_ratio: float = Field(default=3.0, gt=1.0, le=20.0, description="Flag extreme panoramic/tall aspect ratios")
    max_files: int = Field(default=1000, ge=1, le=50000, description="Maximum images to inspect")


@ocucycle_operator(
    name="aspect_ratio_auditor",
    title="Aspect Ratio & Resolution Auditor",
    description="Scans output/ images in a sandboxed subprocess and flags undersized or extreme aspect-ratio outliers.",
    category="quality",
    params_model=AspectRatioParams,
    requires_approval=False,
)
def run_aspect_ratio_audit(ctx: OperatorContext, params: AspectRatioParams) -> dict[str, Any]:
    target = (ctx.output_root / params.subfolder.strip("/")).resolve()
    try:
        target.relative_to(ctx.output_root.resolve())
    except ValueError as exc:
        raise ValueError("Subfolder escapes project output root") from exc
    if not target.exists():
        return {"scanned": 0, "flagged_count": 0, "resolutions": {}, "flagged": []}

    res_hist: Counter[str] = Counter()
    flagged: list[dict[str, Any]] = []
    scanned = 0
    for path in sorted(target.rglob("*")):
        if scanned >= params.max_files:
            break
        if not path.is_file() or path.suffix.lower() not in _IMG_EXTS:
            continue
        try:
            with Image.open(path) as im:
                w, h = im.size
        except Exception:
            continue
        scanned += 1
        res_hist[f"{w}x{h}"] += 1
        ar = max(w / max(1, h), h / max(1, w))
        reasons: list[str] = []
        if min(w, h) < params.min_edge_px:
            reasons.append(f"min_edge<{params.min_edge_px}")
        if ar > params.max_aspect_ratio:
            reasons.append(f"aspect_ratio={ar:.2f}>{params.max_aspect_ratio}")
        if reasons:
            flagged.append(
                {
                    "relative_path": path.relative_to(ctx.output_root).as_posix(),
                    "width": w,
                    "height": h,
                    "aspect_ratio": round(ar, 3),
                    "reasons": reasons,
                }
            )

    return {
        "project_id": ctx.project_id,
        "scanned": scanned,
        "flagged_count": len(flagged),
        "top_resolutions": dict(res_hist.most_common(10)),
        "flagged": flagged[:100],
    }
