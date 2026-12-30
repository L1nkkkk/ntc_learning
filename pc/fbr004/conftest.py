"""Enable direct test invocation from a clean worktree."""

import sys
from pathlib import Path

here = Path(__file__).resolve().parent
sys.path[:0] = [str(here), str(here.parent / "fbr003")]
import plan3  # noqa: E402, F401
