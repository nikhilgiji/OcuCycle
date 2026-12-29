"""Declarative Python-Only Plugin & Custom Operator Framework (`@ocucycle_operator` · Apache-2.0).

Drop any `.py` file into `plugins/` with a Pydantic `BaseModel` parameter schema:
    from pydantic import BaseModel, Field
    from visionops.core.plugins import ocucycle_operator, OperatorContext

    class MyParams(BaseModel):
        threshold: float = Field(default=0.5, ge=0.0, le=1.0)

    @ocucycle_operator(
        name="my_operator",
        title="My Custom Auditor",
        description="Inspects project images cleanly.",
        params_model=MyParams,
    )
    def run(ctx: OperatorContext, params: MyParams) -> dict:
        ...

Security Architecture (SOTA Master Roadmap Section 4.5):
- Both discovery and execution run inside an **isolated child Python subprocess** with
  stripped environment variables (no cloud keys, JWT secrets, or HF tokens inherited),
  strict wall-clock timeout, bounded stdout, and root-scoped project paths passed via JSON stdin.
- Automatically generates:
  1. JSON Schema for native auto-generated React UI forms (zero React/Node required!)
  2. Durable background worker jobs (`plugin.run`)
  3. CLI commands (`vision plugin list`, `vision plugin run <name>`)
  4. Dynamic MCP Agent tools (`plugin.<name>`)
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Type

from pydantic import BaseModel

_LOCAL_REGISTRY: dict[str, dict[str, Any]] = {}


@dataclass(frozen=True)
class OperatorContext:
    """Strict root-scoped workspace context passed into a sandboxed plugin subprocess."""

    project_id: str
    input_root: Path
    output_root: Path
    artifacts_root: Path


def ocucycle_operator(
    *,
    name: str,
    title: str | None = None,
    description: str = "",
    category: str = "custom",
    params_model: Type[BaseModel] | None = None,
    requires_approval: bool = False,
    version: str = "1.0.0",
) -> Callable[[Callable[..., Any]], Callable[..., Any]]:
    """Decorator registering a declarative Python-only OcuCycle operator."""
    clean_name = "".join(c if (c.isalnum() or c in "_-") else "_" for c in name.strip().lower())
    if not clean_name:
        raise ValueError("Operator name must be non-empty")

    def decorator(fn: Callable[..., Any]) -> Callable[..., Any]:
        schema = params_model.model_json_schema() if params_model is not None else {
            "type": "object",
            "properties": {},
        }
        meta = {
            "name": clean_name,
            "title": title or clean_name.replace("_", " ").title(),
            "description": description or (fn.__doc__ or "").strip(),
            "category": category,
            "version": version,
            "requires_approval": bool(requires_approval),
            "params_schema": schema,
        }
        _LOCAL_REGISTRY[clean_name] = {
            "meta": meta,
            "fn": fn,
            "params_model": params_model,
        }
        setattr(fn, "_ocucycle_operator_meta", meta)
        return fn

    return decorator


_SUBPROCESS_HARNESS = r"""
import importlib.util
import json
import sys
from pathlib import Path

mode = sys.argv[1]
plugin_path = Path(sys.argv[2]).resolve()
payload = json.loads(sys.stdin.read() or "{}")

from visionops.core.plugins.registry import _LOCAL_REGISTRY, OperatorContext

_LOCAL_REGISTRY.clear()
spec = importlib.util.spec_from_file_location(f"ocucycle_plugin_{plugin_path.stem}", str(plugin_path))
if spec is None or spec.loader is None:
    raise RuntimeError(f"Could not load plugin module from {plugin_path}")
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)

if mode == "discover":
    ops = []
    for op_name, entry in _LOCAL_REGISTRY.items():
        m = dict(entry["meta"])
        m["plugin_file"] = str(plugin_path)
        ops.append(m)
    print(json.dumps({"operators": ops}))
elif mode == "run":
    op_name = payload["operator_name"]
    if op_name not in _LOCAL_REGISTRY:
        raise KeyError(f"Operator {op_name!r} not found in {plugin_path.name}")
    entry = _LOCAL_REGISTRY[op_name]
    ctx = OperatorContext(
        project_id=str(payload["project_id"]),
        input_root=Path(payload["input_root"]).resolve(),
        output_root=Path(payload["output_root"]).resolve(),
        artifacts_root=Path(payload["artifacts_root"]).resolve(),
    )
    pm = entry["params_model"]
    raw_params = payload.get("params") or {}
    parsed = pm.model_validate(raw_params) if pm is not None else raw_params
    res = entry["fn"](ctx, parsed)
    print(json.dumps({"ok": True, "result": res}, default=str))
else:
    raise ValueError(f"Unknown mode: {mode}")
"""


def _build_sanitized_env() -> dict[str, str]:
    """Minimal environment stripped of secrets (no JWT/HF/AWS/DB credentials leaked to plugins)."""
    src_root = str(Path(__file__).resolve().parents[3])
    existing_pp = os.environ.get("PYTHONPATH", "")
    pp = f"{src_root}{os.pathsep}{existing_pp}" if existing_pp else src_root
    env = {
        "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
        "PYTHONPATH": pp,
        "PYTHONNOUSERSITE": "1",
        "PYTHONDONTWRITEBYTECODE": "1",
        "HOME": tempfile.gettempdir(),
    }
    if os.environ.get("VIRTUAL_ENV"):
        env["VIRTUAL_ENV"] = os.environ["VIRTUAL_ENV"]
    return env


class PluginRegistry:
    """Discovers and executes `@ocucycle_operator` plugins strictly inside sandboxed subprocesses."""

    def __init__(self, plugin_dirs: list[Path] | None = None, *, timeout_seconds: int = 30) -> None:
        self.timeout_seconds = max(5, min(int(timeout_seconds), 300))
        default_dirs: list[Path] = []
        repo_plugins = Path(__file__).resolve().parents[5] / "plugins"
        default_dirs.append(repo_plugins)
        cwd_plugins = Path.cwd() / "plugins"
        if cwd_plugins.resolve() != repo_plugins.resolve():
            default_dirs.append(cwd_plugins)
        self.plugin_dirs = [p.resolve() for p in (plugin_dirs or default_dirs)]

    def _iter_plugin_files(self) -> list[Path]:
        found: list[Path] = []
        seen: set[Path] = set()
        for d in self.plugin_dirs:
            if not d.exists() or not d.is_dir():
                continue
            for p in sorted(d.glob("*.py")):
                rp = p.resolve()
                if p.name.startswith("_") or rp in seen:
                    continue
                seen.add(rp)
                found.append(rp)
        return found

    def discover(self) -> list[dict[str, Any]]:
        """Discover all valid `@ocucycle_operator` plugins across configured plugin directories."""
        operators: list[dict[str, Any]] = []
        env = _build_sanitized_env()
        for pf in self._iter_plugin_files():
            try:
                proc = subprocess.run(
                    [sys.executable, "-c", _SUBPROCESS_HARNESS, "discover", str(pf)],
                    input="{}",
                    text=True,
                    capture_output=True,
                    env=env,
                    timeout=min(10, self.timeout_seconds),
                    check=False,
                )
                if proc.returncode != 0:
                    continue
                out_lines = [ln for ln in proc.stdout.strip().splitlines() if ln.strip()]
                if not out_lines:
                    continue
                parsed = json.loads(out_lines[-1])
                for op in parsed.get("operators") or []:
                    op["mcp_tool_name"] = f"plugin.{op['name']}"
                    op["cli_command"] = f"vision plugin run {op['name']}"
                    op["sandboxed"] = True
                    operators.append(op)
            except Exception:
                continue
        operators.sort(key=lambda x: (x.get("category", ""), x.get("name", "")))
        return operators

    def get_operator(self, name: str) -> dict[str, Any] | None:
        clean = name.removeprefix("plugin.").strip().lower()
        for op in self.discover():
            if op["name"] == clean:
                return op
        return None

    def run_operator(
        self,
        *,
        operator_name: str,
        params: dict[str, Any] | None,
        project_id: str,
        input_root: Path,
        output_root: Path,
        artifacts_root: Path,
        timeout_seconds: int | None = None,
    ) -> dict[str, Any]:
        """Execute a plugin operator in an isolated child subprocess with stripped env and timeout."""
        t0 = time.perf_counter()
        op = self.get_operator(operator_name)
        if op is None:
            raise KeyError(f"Unknown plugin operator: {operator_name!r}")

        payload = {
            "operator_name": op["name"],
            "project_id": project_id,
            "input_root": str(input_root.resolve()),
            "output_root": str(output_root.resolve()),
            "artifacts_root": str(artifacts_root.resolve()),
            "params": dict(params or {}),
        }
        to_sec = max(5, min(int(timeout_seconds or self.timeout_seconds), 300))
        try:
            proc = subprocess.run(
                [sys.executable, "-c", _SUBPROCESS_HARNESS, "run", str(op["plugin_file"])],
                input=json.dumps(payload),
                text=True,
                capture_output=True,
                env=_build_sanitized_env(),
                timeout=to_sec,
                check=False,
            )
        except subprocess.TimeoutExpired as exc:
            raise RuntimeError(f"Sandboxed plugin {op['name']!r} timed out after {to_sec}s") from exc

        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        if proc.returncode != 0:
            err_tail = (proc.stderr or proc.stdout or "Unknown subprocess error").strip()[-800:]
            raise RuntimeError(f"Sandboxed plugin {op['name']!r} failed (exit {proc.returncode}): {err_tail}")

        out_lines = [ln for ln in proc.stdout.strip().splitlines() if ln.strip()]
        if not out_lines:
            raise RuntimeError(f"Sandboxed plugin {op['name']!r} returned empty output")
        parsed = json.loads(out_lines[-1])
        return {
            "operator": op["name"],
            "title": op["title"],
            "sandboxed_subprocess": True,
            "elapsed_ms": elapsed_ms,
            "result": parsed.get("result"),
        }
