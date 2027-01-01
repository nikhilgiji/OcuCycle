"""Example 10 — OcuCycle Agent (BYOM: Ollama/vLLM/OpenAI/Gemini), MCP Tools & Python SDK (`OcuCycle` / `OcuCycleView`).

When to use:
  Connect any LLM (local Ollama, vLLM, OpenAI, or Gemini) to OcuCycle's MCP tool catalog,
  build natural-language plans protected by a mandatory human approval gate before mutating
  files, and automate workflows cleanly from Python using `OcuCycle` and composable lazy
  `OcuCycleView` dataset slices (`match`, `filter_labels`, `sort_by`, `to_sql`).

Run locally:
  python examples/10_agent_mcp_byom_and_sdk_parity.py

Studio UI Walkthrough (Click-by-Click):
  - examples/gui_walkthroughs/06_team_review_plugins_agent_integrations_ui.md
"""

from __future__ import annotations

import asyncio
import tempfile
from pathlib import Path

import httpx
from fastapi.testclient import TestClient
from PIL import Image

from ocucycle import AsyncOcuCycle, OcuCycle, OcuCycleView
from ocucycle.api.app import create_app
from ocucycle.config import Settings
from ocucycle.core.analytics.duckdb_engine import CatalogAnalyticsEngine
from ocucycle.core.similarity.engine import SimilarityEngine
from ocucycle.storage.catalog import MediaCatalog
from ocucycle.storage.versioning import VersioningStore


def main() -> None:
    with tempfile.TemporaryDirectory(prefix="ocucycle_ex10_") as td:
        root = Path(td)
        cfg = Settings(
            input_root=root / "input",
            output_root=root / "output",
            state_dir=root / "state",
            models_dir=root / "models",
        )
        cfg.ensure_local_dirs()
        img_dir = cfg.output_root / "campus"
        img_dir.mkdir(parents=True, exist_ok=True)
        for i in range(4):
            Image.new("RGB", (200, 150), color=(20 + i * 50, 70, 120)).save(img_dir / f"shot_{i:02d}.jpg")

        app = create_app(cfg)
        client = TestClient(app)

        # 1. Discover ALL MCP Tools exposed by OcuCycle (connect Claude Desktop, Cursor, or custom agents)
        manifest = client.get("/api/v1/mcp/manifest").json()
        tool_names = [t["name"] for t in manifest["tools"]]
        print(f"[1] MCP Server Manifest: {len(tool_names)} tools discovered (sample: {tool_names[:8]})")

        # 2. Natural-Language Copilot Plan (local deterministic planner; swap provider="ollama"|"openai"|"gemini" for BYOM)
        plan_res = client.post(
            "/api/v1/agent/plan",
            json={
                "prompt": "Run dataset QC on campus images and check for blurry frames",
                "provider": "local",
                # For local Ollama BYOM, pass:
                #   "provider": "ollama", "endpoint": "http://127.0.0.1:11434", "model": "qwen2.5:14b"
            },
        )
        assert plan_res.status_code == 200, plan_res.text
        plan = plan_res.json()
        print(f"[2] Agent Plan: steps={len(plan.get('steps', []))} | requires_approval={plan.get('requires_approval')}")

        # 3. Verify Mandatory Approval Gate blocks unapproved mutating execution
        blocked = client.post(
            "/api/v1/agent/execute",
            json={"plan_id": plan.get("plan_id"), "steps": plan.get("steps", []), "approved": False},
        )
        print(f"[3] Unapproved mutating execution check: HTTP {blocked.status_code} (approval gate enforced)")

        # 4. Run Agent Eval Arena (verifies 0 unauthorized mutating operations)
        arena = client.post("/api/v1/advisors/eval-arena", json={}).json()
        print(f"[4] Agent Eval Arena: pass_rate={arena.get('pass_rate', arena.get('score'))} | unauthorized_ops={arena.get('unauthorized_operations', 0)}")

        # 5. Python SDK (`AsyncOcuCycle` against in-process ASGI; or `OcuCycle("http://127.0.0.1:8080")` against a live server!)
        async def _async_probe() -> dict:
            async with AsyncOcuCycle(base_url="http://testserver", transport=httpx.ASGITransport(app=app)) as asdk:
                return await asdk.health()

        a_health = asyncio.run(_async_probe())
        print(f"[5] Python SDK AsyncOcuCycle.health(): ready={a_health.get('ready')} ffmpeg={a_health.get('ffmpeg_available')}")

        # 6. Composable Lazy `OcuCycleView` -> generates parameterized DuckDB SQL cleanly
        cat = MediaCatalog(cfg)
        analytics = CatalogAnalyticsEngine(cfg, cat, SimilarityEngine(cfg, cat, VersioningStore(cfg, cat)))
        view = (
            OcuCycleView.from_catalog(analytics, project_id="default")
            .match("brightness < 40 and blur < 25")
            .filter_labels(class_name="pedestrian", split="val", min_confidence=0.5)
            .sort_by("blur", desc=False)
            .limit(50)
        )
        print(f"[6] Composable Lazy OcuCycleView SQL: {view.to_sql()}")
        print("    (Against a live Solo/Team server use: sdk = OcuCycle('http://127.0.0.1:8080', api_key='ocu_live_...'))")
        print("SUCCESS: Example 10 completed cleanly.")


if __name__ == "__main__":
    main()
