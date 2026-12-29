"""Expose pinned sibling modules when running a single test file."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import plan3
