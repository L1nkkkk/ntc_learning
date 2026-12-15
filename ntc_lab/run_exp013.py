"""Run EXP-013 in an isolated CPU environment, without installing ntc_lab."""

import os
from pathlib import Path
import sys

from run_exp011b import main

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
    for var in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"):
        os.environ[var] = "1"
    if sys.argv[1:2] in (["check"], ["verify"], ["smoke"], ["run"]):
        from ntc_lab.exp013 import foreground
        raise SystemExit(foreground(sys.argv[1:]))
    raise SystemExit(main(sys.argv[1:], "exp013"))
