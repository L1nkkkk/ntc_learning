"""EXP-012 uses the EXP-011B launcher with its own job lock, log and pause flag."""

import sys
from run_exp011b import main


if __name__ == "__main__":
    if sys.argv[1:2] in (["check"], ["verify"], ["smoke"]):
        from ntc_lab.exp012 import foreground
        raise SystemExit(foreground(sys.argv[1:]))
    raise SystemExit(main(sys.argv[1:], "exp012"))
