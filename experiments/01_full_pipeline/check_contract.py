"""Verify the UE-facing normal-encoding contract produced by the patch.

Run from the workspace root:
    .venv\\Scripts\\python.exe experiments\\01_full_pipeline\\check_contract.py

No GPU or training needed: part 1 checks the patch logic (including the
BC5 + xyz -> xy branch that config_pc.yaml's default "xy" never exercises),
part 2 checks the real artifacts written by run_train_full.py.
"""

import json
import sys
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(ROOT / "third_party" / "NeuralTextureTraining"))

import numpy as np  # noqa: E402
from run_train_full import apply_patches  # noqa: E402

injected = apply_patches()
print("[patch]", ", ".join(injected) if injected else "already present")

import Common.Material.compression as compression  # noqa: E402

# 1) Pure logic. BC5 + xyz is the branch that actually changes the stored
#    encoding, and therefore the one the UE decoder must get right.
cases = [
    ("xyz", "BC5", "xy"),
    ("xy", "BC5", "xy"),
    ("xyz", "BC7", "xyz"),
    ("hemi_oct", "BC5", "hemi_oct"),
]
for enc, fmt, expected in cases:
    ds = SimpleNamespace(normal_encoding=enc, texture_packing={"normal": ["normal"]})
    obj = SimpleNamespace(formats={"normal": SimpleNamespace(name=fmt)})
    got = compression.MaterialCompression.normal_encoding(obj, ds)
    ref = compression.compressed_normal_encoding(enc, SimpleNamespace(name=fmt))
    assert got == expected == ref, (enc, fmt, got, expected, ref)
    print(f"  normal_encoding={enc:9s} format={fmt:5s} -> {got}")

no_normal = SimpleNamespace(normal_encoding="xyz", texture_packing={"diffuse": ["diffuse"]})
obj = SimpleNamespace(formats={"normal": SimpleNamespace(name="BC5")})
assert compression.MaterialCompression.normal_encoding(obj, no_normal) == "xyz"
print("  no normal group                -> xyz (fallback)")

# 2) Real artifacts: SR_Base/metadata.json must agree with network_data.npz
run = ROOT / "results" / "01_full_pipeline"
metas = sorted(run.rglob("SR_Base/metadata.json"))
npzs = sorted(run.rglob("network_data.npz"))
assert metas and npzs, "run run_train_full.py first"
m = json.loads(metas[-1].read_text(encoding="utf-8"))
v = np.load(npzs[-1], allow_pickle=True)["inference_spec"]
if v.dtype == np.uint8:
    spec = json.loads(bytes(v.tolist()).decode())
else:
    spec = json.loads(str(v.item() if v.ndim == 0 else v.tolist()))
codec = spec["super_resolution"]["codec"]
assert m["normal_encoding"] == codec["normal_encoding"], (m["normal_encoding"], codec["normal_encoding"])
assert spec["super_resolution"]["enabled"] and spec["cnn"] is not None
print()
print("  metadata.json normal_encoding =", m["normal_encoding"])
print("  npz inference_spec codec      =", codec["normal_encoding"])
print("  UE contract MATCH = True")
