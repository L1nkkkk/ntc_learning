"""Build the differentiable-ASTC CUDA extension used by FNTC.

Run from third_party/NeuralTextureTraining with the FNTC env active
(see env.ps1), so that CUDA_HOME and the 14.38 MSVC toolset are in PATH:

    python <repo>/experiments/00_env_setup/build_astc_ext.py

The extension is cached inside torch's extensions dir; the astcenc C++ sources
are taken from <repo>/tools/astc_encoder_source/Source (auto-downloaded here if
missing). Nothing under third_party/ is modified.
"""

import os
import sys

sys.path.insert(0, os.getcwd())

from Core.ASTC_Aware.build import native_extension  # noqa: E402

module = native_extension()
print("ASTC differentiable extension OK:", getattr(module, "__name__", module))
