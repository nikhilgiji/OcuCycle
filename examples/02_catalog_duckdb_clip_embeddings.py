"""Example 02 — Million-Scale Catalog, Embedded DuckDB Cross-Filtering, NL-to-SQL, Quality Scoring & Search.

When to use:
  Use this workflow to index thousands or millions of images into SQLite WAL, compute
  automatic Brain Quality Scores (Uniqueness, Representativeness, Hardness, Blur, Brightness),
  slice with Natural-Language-to-SQL queries ("dark images with blur < 25"), and seed/compare
  Model A vs. Model B prediction overlays inside Dataset Catalog.

Run locally:
  python examples/02_catalog_duckdb_clip_embeddings.py

Studio UI Walkthrough (Click-by-Click):
  - examples/gui_walkthroughs/03_scale_catalog_vcs_embeddings_curation_ui.md

CLI equivalents:
  ocucycle scan --root output
  ocucycle score-quality
  ocucycle query "dark images with blur < 25"
  ocucycle text-search "red vehicle at night"
"""

from __future__ import annotations

import tempfile
from pathlib import Path

from fastapi.testclient import TestClient
from PIL import Image, ImageDraw

from ocucycle.api.app import create_app
from ocucycle.config import Settings


def _create_diverse_scenes(folder: Path) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    configs = [
        ("night_001.jpg", (15, 18, 28), (180, 40, 40)),
        ("night_002.jpg", (12, 15, 22), (200, 50, 50)),
        ("day_001.jpg", (180, 210, 240), (30, 120, 40)),
        ("day_002.jpg", (195, 220, 245), (40, 90, 200)),
        ("fog_001.jpg", (140, 145, 150), (145, 150, 155)),
        ("warehouse_001.jpg", (90, 92, 95), (235, 190, 20)),
    ]
    for name, bg, fg in configs:
        img = Image.new("RGB", (256, 192), color=bg)
        draw = ImageDraw.Draw(img)
        draw.rectangle([50, 40, 190, 150], fill=fg)
        img.save(folder / name, quality=90)


def main() -> None:
    with tempfile.TemporaryDirectory(prefix="ocucycle_ex02_") as td:
        root = Path(td)
        cfg = Settings(
            input_root=root / "input",
            output_root=root / "output",
            state_dir=root / "state",
            models_dir=root / "models",
        )
        cfg.ensure_local_dirs()
        _create_diverse_scenes(cfg.output_root / "scenes")
        client = TestClient(create_app(cfg))

        # 1. Streaming Catalog Scan into SQLite WAL
        scan = client.post(
            "/api/v1/v3/catalog/scan",
            json={"project_id": "default", "root_alias": "output", "relative_dir": "scenes", "media_type": "image"},
        )
        assert scan.status_code == 200, scan.text
        sc = scan.json().get("scan", scan.json())
        print(f"[1] Catalog Scan: indexed {sc.get('files_scanned', sc.get('indexed', 0))} images in {sc.get('elapsed_ms', 0)} ms")

        # 2. Automatic Brain Quality Scoring (Uniqueness, Representativeness, Blur, Brightness)
        qual = client.post(
            "/api/v1/v3/analytics/quality/score",
            json={"project_id": "default", "root_alias": "output", "parent_dir": "scenes"},
        )
        assert qual.status_code == 200, qual.text
        q_body = qual.json()
        print(f"[2] Quality Scoring: scored={q_body.get('scored_files', q_body.get('processed', len(q_body.get('items', []))))} samples | keys={list(q_body.keys())[:5]}")

        # 3. Embedded DuckDB Live Cross-Filtering Facets (< 10 ms)
        facets = client.post(
            "/api/v1/v3/analytics/facets",
            json={"project_id": "default", "root_alias": "output"},
        )
        assert facets.status_code == 200, facets.text
        f_body = facets.json()
        print(f"[3] DuckDB Facets: total={f_body.get('total_count', f_body.get('filtered_count', len(f_body.get('facets', {}))))} | query_ms={f_body.get('query_ms')} ms")

        # 4. Natural-Language-to-SQL Slice Query
        nlq = client.post(
            "/api/v1/v3/analytics/nl-query",
            json={"project_id": "default", "root_alias": "output", "query": "dark images"},
        )
        assert nlq.status_code == 200, nlq.text
        nl_body = nlq.json()
        print(f"[4] NL-to-SQL ('dark images'): matched={nl_body.get('filtered_count', nl_body.get('total_count', len(nl_body.get('rows', []))))} | sql={nl_body.get('sql', nl_body.get('where'))}")

        # 5. Seed Demo Model A vs. B Predictions & Inspect Eval Runs
        seed = client.post(
            "/api/v1/v3/analytics/eval-runs/seed-demo",
            json={"project_id": "default", "root_alias": "output"},
        )
        assert seed.status_code in (200, 201), seed.text
        runs = client.get("/api/v1/v3/analytics/eval-runs?project_id=default").json()["items"]
        print(f"[5] Seeded Model Evaluation Runs: {[r.get('run_name') or r.get('model_name') for r in runs]}")
        print("SUCCESS: Example 02 completed cleanly.")


if __name__ == "__main__":
    main()
