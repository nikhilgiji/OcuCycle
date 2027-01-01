"""First-class OcuCycle desktop/browser launcher (`python -m ocucycle.desktop`)."""

from __future__ import annotations

from visionops.desktop import *  # noqa: F401, F403
from visionops.desktop import main

if __name__ == "__main__":
    raise SystemExit(main())
