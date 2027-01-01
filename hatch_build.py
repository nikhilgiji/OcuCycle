"""Hatchling build hook for OcuCycle.

Allows editable installs (`pip install -e .`) to succeed on fresh checkouts
before `npm --prefix frontend run build` has created `frontend/dist/`, while
preserving strict `frontend/dist` bundling on standard release wheels.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from hatchling.builders.hooks.plugin.interface import BuildHookInterface


class CustomBuildHook(BuildHookInterface):
    def initialize(self, version: str, build_data: dict[str, Any]) -> None:
        dist_dir = Path(self.root) / "frontend" / "dist"
        if version == "editable" and not dist_dir.exists():
            self.build_config.force_include.pop(str(dist_dir), None)
            self.build_config.force_include.pop("frontend/dist", None)
