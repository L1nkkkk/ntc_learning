"""EXP-014 foreground commands and resumable background launcher."""

import os
from pathlib import Path
import sys

from run_exp011b import main


if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
    os.environ.setdefault("NTC_ASTCENC_TIMEOUT", "300")
    if sys.argv[1:2] in (["check"], ["verify"], ["smoke"], ["run"]):
        from ntc_lab.exp014 import foreground
        raise SystemExit(foreground(sys.argv[1:]))
    raise SystemExit(main(sys.argv[1:], "exp014"))
