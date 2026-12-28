"""OcuCycle — Pure Apache-2.0 End-to-End Computer Vision Data, Post-Training & Spatial Studio.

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
"""

from __future__ import annotations

from visionops import __version__
from visionops.api.app import create_app
from visionops.config import Settings
from visionops.core.plugins import OperatorContext, PluginRegistry, ocucycle_operator
from visionops.sdk.async_client import AsyncJobHandle, AsyncOcuCycle, AsyncOcuCycleClient
from visionops.sdk.client import JobHandle, OcuCycle, OcuCycleClient
from visionops.sdk.dataset import JupyterPreviewHTML, OcuCycleDataset, OcuCycleSample
from visionops.sdk.views import OcuCycleView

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
