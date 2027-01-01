"""OcuCycle — Apache-2.0 End-to-End Computer Vision Data, Post-Training & Spatial Studio.

First-class Python entry point:
    from ocucycle import (
        OcuCycle,
        OcuCycleClient,
        AsyncOcuCycle,
        AsyncOcuCycleClient,
        OcuCycleView,
        ocucycle_operator,
        OperatorContext,
        Settings,
        create_app,
    )

All internal subpackages are also accessible directly under the ``ocucycle.*``
namespace (e.g. ``from ocucycle.core.evaluation.tide import compute_tide_diagnostics``).
"""

from __future__ import annotations

import importlib
import importlib.abc
import importlib.machinery
import importlib.util
import sys
from typing import Any

from visionops import __version__
from visionops.api.app import create_app
from visionops.config import Settings
from visionops.core.plugins import OperatorContext, PluginRegistry, ocucycle_operator
from visionops.sdk.async_client import AsyncJobHandle, AsyncOcuCycle, AsyncOcuCycleClient
from visionops.sdk.client import JobHandle, OcuCycle, OcuCycleClient
from visionops.sdk.dataset import JupyterPreviewHTML, OcuCycleDataset, OcuCycleSample
from visionops.sdk.views import OcuCycleView


class _OcuCycleAliasLoader(importlib.abc.Loader):
    def __init__(self, target_name: str) -> None:
        self._target_name = target_name

    def create_module(self, spec: importlib.machinery.ModuleSpec) -> Any:
        mod = importlib.import_module(self._target_name)
        sys.modules[spec.name] = mod
        return mod

    def exec_module(self, module: Any) -> None:
        return None


class _OcuCycleAliasFinder(importlib.abc.MetaPathFinder):
    """Allow importing any OcuCycle submodule via `ocucycle.<subpkg>` cleanly."""

    _LOCAL_SUBMODULES = frozenset({"sdk", "desktop"})

    def find_spec(self, fullname: str, path: Any = None, target: Any = None) -> importlib.machinery.ModuleSpec | None:
        if not fullname.startswith("ocucycle."):
            return None
        suffix = fullname[len("ocucycle.") :]
        top = suffix.split(".", 1)[0]
        if top in self._LOCAL_SUBMODULES and "." not in suffix:
            return None
        target_name = f"visionops.{suffix}"
        if target_name in sys.modules:
            existing = sys.modules[target_name]
            is_pkg = hasattr(existing, "__path__")
        else:
            target_spec = importlib.util.find_spec(target_name)
            if target_spec is None:
                return None
            is_pkg = target_spec.submodule_search_locations is not None
        spec = importlib.machinery.ModuleSpec(
            fullname,
            _OcuCycleAliasLoader(target_name),
            is_package=is_pkg,
        )
        if is_pkg:
            spec.submodule_search_locations = []
        return spec


if not any(isinstance(f, _OcuCycleAliasFinder) for f in sys.meta_path):
    # Insert at index 0 so PathFinder never loads a duplicate module copy
    # through an aliased parent package's __path__ (which would re-execute ORM tables).
    sys.meta_path.insert(0, _OcuCycleAliasFinder())

__all__ = [
    "__version__",
    "OcuCycle",
    "OcuCycleClient",
    "AsyncOcuCycle",
    "AsyncOcuCycleClient",
    "OcuCycleDataset",
    "OcuCycleSample",
    "JupyterPreviewHTML",
    "OcuCycleView",
    "JobHandle",
    "AsyncJobHandle",
    "ocucycle_operator",
    "OperatorContext",
    "PluginRegistry",
    "Settings",
    "create_app",
]
