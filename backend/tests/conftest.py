"""Shared pytest bootstrap hooks for OcuCycle test suites."""

from __future__ import annotations

import os
import sys

# On macOS, LLVM OpenMP bundled inside PyTorch (`torch/lib/libomp.dylib`) calls
# POSIX `shm_open()` at import time unless `KMP_USE_SHM=0`. Inside restricted
# macOS sandboxes that deny POSIX shared memory, that raises SIGABRT (exit 134)
# on the first `import torch`. Defaulting `KMP_USE_SHM=0` only when unset keeps
# full PyTorch/MPS test execution working across both native hosts and sandboxes.
if sys.platform == "darwin":
    os.environ.setdefault("KMP_USE_SHM", "0")
