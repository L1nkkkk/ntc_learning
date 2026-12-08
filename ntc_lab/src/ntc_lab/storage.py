"""Storage accounting.

Two numbers are kept strictly apart:

* theoretical  = (#scalars that must be stored) x (bytes per scalar)
* actual       = size on disk of a concrete serialisation of the payload

The theoretical number is what a codec *could* reach; the actual number contains
container overhead (zip headers, per-tensor shape/dtype records, ...).  They are
never mixed in the reports.
"""

from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path
from typing import Any, Dict

import numpy as np
import torch
import torch.nn as nn

from .models import build_model


def payload_arrays(model: nn.Module) -> Dict[str, np.ndarray]:
    """Every tensor needed at decode time, as float32 numpy arrays."""
    out: Dict[str, np.ndarray] = {}
    for key, value in model.state_dict().items():
        out[key] = value.detach().cpu().to(torch.float32).numpy()
    return out


def _group_of(name: str) -> str:
    """Coarse group for reporting: top-level module of the state-dict key."""
    return name.split(".")[0]


def storage_report(
    model: nn.Module, model_config: Dict[str, Any], num_pixels: int
) -> Dict[str, Any]:
    payload = payload_arrays(model)
    by_tensor = {k: int(a.size) for k, a in payload.items()}
    by_group: Dict[str, int] = {}
    for key, n in by_tensor.items():
        by_group[_group_of(key)] = by_group.get(_group_of(key), 0) + n
    scalars = int(sum(by_tensor.values()))

    header = json.dumps(model_config, sort_keys=True).encode("utf-8")
    actual: Dict[str, int] = {}
    with tempfile.TemporaryDirectory() as tmp:
        p = os.path.join(tmp, "payload_fp32.npz")
        np.savez(p, **payload)
        actual["npz_fp32"] = os.path.getsize(p)

        p = os.path.join(tmp, "payload_fp32_compressed.npz")
        np.savez_compressed(p, **payload)
        actual["npz_fp32_compressed"] = os.path.getsize(p)

        p = os.path.join(tmp, "payload_fp16.npz")
        np.savez(p, **{k: a.astype(np.float16) for k, a in payload.items()})
        actual["npz_fp16"] = os.path.getsize(p)

        p = os.path.join(tmp, "state_dict.pt")
        torch.save(model.state_dict(), p)
        actual["torch_state_dict_fp32"] = os.path.getsize(p)

    theoretical = {"fp32": 4 * scalars, "fp16": 2 * scalars}
    bpp = {f"theoretical_{k}": 8.0 * v / num_pixels for k, v in theoretical.items()}
    bpp.update({k: 8.0 * v / num_pixels for k, v in actual.items()})
    return {
        "scalars": scalars,
        "by_group": by_group,
        "by_tensor": by_tensor,
        "theoretical_bytes": theoretical,
        "actual_bytes": actual,
        "config_header_bytes": len(header),
        "bpp": bpp,
    }


def verify_roundtrip(
    model_name: str,
    model_config: Dict[str, Any],
    payload_path: str | Path,
    coords: torch.Tensor,
    expected: torch.Tensor,
) -> float:
    """Rebuild a model from its archived payload and compare against `expected`.

    Returns the maximum absolute difference after clamping to [0, 1]; this checks
    that the file we measured is really the model that produced the reconstruction.
    The re-evaluation runs on the GPU when one is available: CPU and CUDA float32
    arithmetic differ by ~3e-5 on these networks, which would otherwise be reported
    as a payload error.
    """
    model, _ = build_model(model_name, dict(model_config), budget=None)
    with np.load(payload_path) as data:
        state = {k: torch.from_numpy(data[k]) for k in data.files}
    model.load_state_dict(state)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device).eval()
    with torch.no_grad():
        out = model(coords.to(device)).clamp(0.0, 1.0).cpu()
    return float((out - expected).abs().max().item())
