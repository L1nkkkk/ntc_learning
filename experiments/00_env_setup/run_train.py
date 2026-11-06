"""Run FNTC training with a local patch for an upstream bug.

Upstream `FNTC` HEAD (4dda4c2 "[Fix] Align SR base compression with baseline
material formats") makes `model.py` import
`Common.Material.compression.compressed_normal_encoding`, but that function does
not exist anywhere in the repo -- the commit is broken and `train.py` dies with
`ImportError` before doing anything.

The intended behaviour is visible in `Common/Material/compression.py:190-192`
(the SR/base material path does the same thing). This launcher injects the
missing helper into the module before `train.py` is executed, so nothing under
`third_party/` is modified.

Usage (from third_party/NeuralTextureTraining, FNTC env active):

    python <repo>/experiments/00_env_setup/run_train.py --config ... --data_dir ... --save_dir ...

All arguments are forwarded to train.py unchanged.
"""

import os
import runpy
import sys

sys.path.insert(0, os.getcwd())

import Common.Material.compression as _compression  # noqa: E402


def _compressed_normal_encoding(normal_encoding: str, fmt) -> str:
    """Normal encoding actually stored by a compressed material format.

    BC5 keeps two channels, so an `xyz` model is stored as `xy` (Z is rebuilt on
    decode). Every other format stores the model's own encoding.
    """
    name = str(getattr(fmt, "name", fmt)).upper()
    encoding = str(normal_encoding).lower()
    return "xy" if name == "BC5" and encoding == "xyz" else encoding


if not hasattr(_compression, "compressed_normal_encoding"):
    _compression.compressed_normal_encoding = _compressed_normal_encoding
    print("[patch] injected Common.Material.compression.compressed_normal_encoding "
          "(missing upstream)", flush=True)

sys.argv = ["train.py", *sys.argv[1:]]
runpy.run_path("train.py", run_name="__main__")
