"""Run FNTC training with the full pipeline unlocked (no submodule edits).

Upstream FNTC HEAD (4dda4c2 "[Fix] Align SR base compression with baseline
material formats") has two defects that make a normal config_pc.yaml run fail:

1. `model.py` imports `Common.Material.compression.compressed_normal_encoding`,
   a function that does not exist anywhere in the repo. `train.py` dies at
   import time. (Already worked around by experiments/00_env_setup/run_train.py.)
2. `Common/Material/reconstruction.py:117` calls
   `MaterialCompression.normal_encoding(dataset)`, which was never implemented
   (git log -S finds no such method in history). `export_sr_base` only runs in
   the final material report, so training finishes but the report crashes --
   this is why the smoke config had to disable super resolution.

`export_sr_base` writes the result into `SR_Base/metadata.json`. That field is
part of the deployment contract read by the UE inference side, so it must agree
with `model.py:78`, which records
`sr_base_codec['normal_encoding'] = compressed_normal_encoding(...)` into
`network_data.npz`'s inference_spec. Both come from the same rule, visible in
`Common/Material/compression.py:190-192` (prepare_textures): BC5 stores two
channels, so an xyz canonical layout is stored as xy; every other format keeps
the dataset's own encoding.

Usage (from third_party/NeuralTextureTraining, FNTC env active):

    python <repo>/experiments/01_full_pipeline/run_train_full.py \
        --config <config.yaml> --mode train --data_dir ./data/test --save_dir <dir>

All arguments are forwarded to train.py unchanged.
"""

import os
import runpy
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
NTT_ROOT = REPO_ROOT / "third_party" / "NeuralTextureTraining"


def _compressed_normal_encoding(normal_encoding: str, fmt) -> str:
    """Normal encoding actually stored by a compressed material format."""
    name = str(getattr(fmt, "name", fmt)).upper()
    encoding = str(normal_encoding).lower()
    return "xy" if name == "BC5" and encoding == "xyz" else encoding


def _material_normal_encoding(self, dataset) -> str:
    """Encoding stored in the compressed SR-base normal texture.

    Mirrors prepare_textures (compression.py:190-192) and the sr_base_codec
    contract in model.py:78, so metadata.json and network_data.npz agree.
    """
    if "normal" in dataset.texture_packing:
        return _compressed_normal_encoding(dataset.normal_encoding, self.formats["normal"])
    return dataset.normal_encoding


def apply_patches():
    """Inject the missing upstream helpers into Common.Material.compression."""
    sys.path.insert(0, str(NTT_ROOT))
    import Common.Material.compression as compression  # noqa: E402
    injected = []
    if not hasattr(compression, "compressed_normal_encoding"):
        compression.compressed_normal_encoding = _compressed_normal_encoding
        injected.append("compressed_normal_encoding")
    if not hasattr(compression.MaterialCompression, "normal_encoding"):
        compression.MaterialCompression.normal_encoding = _material_normal_encoding
        injected.append("MaterialCompression.normal_encoding")
    return injected


def main():
    sys.path.insert(0, os.getcwd())
    injected = apply_patches()
    if injected:
        print(f"[patch] injected {', '.join(injected)} (missing upstream)", flush=True)
    sys.argv = ["train.py", *sys.argv[1:]]
    runpy.run_path("train.py", run_name="__main__")


if __name__ == "__main__":
    main()
