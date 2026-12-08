"""NTC-Lab: reproducible research platform for neural texture compression."""

import os

# Must be set before the first cuBLAS handle is created for deterministic matmuls.
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

__version__ = "0.1.0"
