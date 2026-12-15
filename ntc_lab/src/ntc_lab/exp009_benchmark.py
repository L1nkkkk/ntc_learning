"""EXP-009 Task 6: PyTorch CUDA uncompressed Shader Benchmark & Theoretical Complexity.

Measurement boundary (strictly labelled):
  - `pytorch_cuda_uncompressed_reference`: real CUDA Event timing of uncompressed FP32
    feature grids sampled by PyTorch CUDA code. This is NOT native mobile ASTC TMU timing.
  - Native hardware ASTC sampling on RTX 5060 (textureCompressionASTC_LDR=false) is UNMEASURED.
  - All instruction/fetch counts are theoretical per-texel counts.
"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import torch

from .exp008_infra import DualTexMultiscaleFNTCModel, SharedMipFNTCModel, append_row_csv, load_completed_keys
from .exp009_infra import EXP009Config, SCAG2Model, exp009_reports_dir
from .exp009_tasks0_1 import _make_tiny_material


SCENARIOS = (
    "A_lod0", "B_lod0.5", "C_lod1", "D_lod1.5", "E_lod2.5",
    "F_lod_gradient", "G_perspective_ground", "H_grazing_angle",
    "I_multi_material", "J_mixed_intra_cross",
)


def make_scenario(name: str, width: int, height: int, device: torch.device, seed: int = 0) -> Tuple[torch.Tensor, torch.Tensor]:
    yy, xx = torch.meshgrid(
        torch.arange(height, device=device, dtype=torch.float32),
        torch.arange(width, device=device, dtype=torch.float32),
        indexing="ij",
    )
    u = (xx + 0.5) / float(width)
    v = (yy + 0.5) / float(height)
    uv = torch.stack([u.reshape(-1), v.reshape(-1)], dim=-1).contiguous()
    if name == "A_lod0":
        lod = torch.zeros(width * height, device=device, dtype=torch.float32)
    elif name == "B_lod0.5":
        lod = torch.full((width * height,), 0.5, device=device, dtype=torch.float32)
    elif name == "C_lod1":
        lod = torch.ones(width * height, device=device, dtype=torch.float32)
    elif name == "D_lod1.5":
        lod = torch.full((width * height,), 1.5, device=device, dtype=torch.float32)
    elif name == "E_lod2.5":
        lod = torch.full((width * height,), 2.5, device=device, dtype=torch.float32)
    elif name == "F_lod_gradient":
        lod = (u * 4.0).reshape(-1).clamp(0.0, 4.0)
    elif name == "G_perspective_ground":
        # Perspective-like nonlinear V compression + increasing LOD toward horizon
        v_p = (0.02 + 0.98 * (1.0 - v) ** 0.55).reshape(-1)
        uv = torch.stack([u.reshape(-1), v_p], dim=-1).contiguous()
        lod = (0.5 + 3.5 * (v ** 1.4)).reshape(-1).clamp(0.0, 4.0)
    elif name == "H_grazing_angle":
        v_p = (0.05 + 0.90 * v).reshape(-1)
        uv = torch.stack([u.reshape(-1), v_p], dim=-1).contiguous()
        lod = (0.25 + 3.75 * (0.55 * v + 0.45 * torch.abs(torch.sin(2.0 * math.pi * u)))).reshape(-1).clamp(0.0, 4.0)
    elif name == "I_multi_material":
        q = ((xx >= width * 0.5).long() + 2 * (yy >= height * 0.5).long())
        u2 = torch.where(q == 0, u * 1.7, torch.where(q == 1, u * 1.2 + 0.25, torch.where(q == 2, u * 0.7 + 0.1, u * 1.4 + 0.55)))
        v2 = torch.where(q == 0, v * 1.3, torch.where(q == 1, v * 0.6 + 0.4, torch.where(q == 2, v * 1.1 + 0.2, v * 0.8 + 0.1)))
        uv = torch.stack([(u2 % 1.0).reshape(-1), (v2 % 1.0).reshape(-1)], dim=-1).contiguous()
        lod = (0.5 + 0.8 * q.to(torch.float32)).clamp(0.0, 3.5).reshape(-1)
    elif name == "J_mixed_intra_cross":
        gen = torch.Generator(device=device).manual_seed(int(seed) + 17)
        choices = torch.tensor([0.5, 1.5, 2.5, 3.5], device=device, dtype=torch.float32)
        idx = torch.randint(0, 4, (width * height,), generator=gen, device=device)
        lod = choices[idx]
    else:
        raise ValueError(f"Unknown scenario {name!r}")
    return uv, lod.contiguous()


def build_benchmark_models(device: torch.device, size: int = 512, out_channels: int = 9) -> List[Dict[str, Any]]:
    specs: List[Dict[str, Any]] = []
    for var in (
        "V0_G2_Original", "V2_G2_Scalar", "V3_G2_SCA4", "V4_G2_SCA8",
        "V5_G2_SCA8_Bias", "V6_G2_PerGroup8", "V7_G2_Full", "V8_G2_SharedGain",
    ):
        m = SCAG2Model(size, size, out_channels, variant=var, boundary_mode="clamp_last", seed=0).to(device).eval()
        specs.append({"model_id": var, "family": "g2_sca", "variant": var, "model": m})
    d1 = SharedMipFNTCModel(size, size, out_channels, mode="D1_bias", boundary_mode="clamp_last", seed=0).to(device).eval()
    specs.append({"model_id": "D1_Bias_6x6", "family": "d1_bias", "variant": "D1_bias", "model": d1})
    dual = DualTexMultiscaleFNTCModel(
        size, size, out_channels, (size, size), (max(1, size // 2), max(1, size // 2)),
        activation="affine", seed=0,
    ).to(device).eval()
    specs.append({"model_id": "Dual_1R_0.5R", "family": "dual", "variant": "Dual_affine", "model": dual})
    return specs


def _theory_metrics(family: str, lod: torch.Tensor, max_mip: int) -> Dict[str, float]:
    lc = torch.clamp(lod, 0.0, float(max_mip))
    l0 = torch.floor(lc)
    frac = lc - l0
    nonint = frac > 1e-3
    cross = ((l0.long() % 2) == 1) & nonint
    p_cross = float(cross.float().mean().item())
    if family == "g2_sca":
        fetches = torch.where(~nonint, torch.full_like(lc, 2.0), torch.where(cross, torch.full_like(lc, 4.0), torch.full_like(lc, 2.0)))
        avg_fetch = float(fetches.mean().item())
    elif family == "d1_bias":
        avg_fetch = float(torch.where(nonint, torch.full_like(lc, 3.0), torch.full_like(lc, 2.0)).mean().item())
    else:
        avg_fetch = 4.0
    return {"cross_group_pixel_ratio": p_cross, "theory_avg_fetches": avg_fetch}


def _run_once(model: torch.nn.Module, uv: torch.Tensor, lod: torch.Tensor, mat, chunk: int) -> None:
    n = uv.shape[0]
    for i in range(0, n, chunk):
        _ = model.forward_lod(uv[i:i + chunk], lod[i:i + chunk], mat, apply_clamp=True, normalize_normal=True)


def run_task6_benchmark(
    cfg: EXP009Config,
    *,
    resolutions: Sequence[Tuple[int, int]] = ((512, 512), (1920, 1080), (2560, 1440)),
    scenarios: Sequence[str] = SCENARIOS,
    model_ids: Optional[Sequence[str]] = None,
    repeats: int = 5,
    warmup: int = 1,
    chunk_size: int = 262144,
    skip_existing: bool = True,
) -> pd.DataFrame:
    out_csv = exp009_reports_dir() / "task6_benchmark.csv"
    done = load_completed_keys(out_csv, ["measurement_class", "model_id", "scenario", "width", "height"]) if skip_existing else set()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    mat = _make_tiny_material(32)
    all_models = build_benchmark_models(device)
    if model_ids is not None:
        wanted = set(model_ids)
        all_models = [m for m in all_models if m["model_id"] in wanted]
    torch.backends.cudnn.benchmark = False

    for (width, height) in resolutions:
        n_pix = int(width * height)
        for scenario in scenarios:
            uv, lod = make_scenario(scenario, width, height, device, seed=0)
            for mi in all_models:
                key = ("pytorch_cuda_uncompressed_reference", mi["model_id"], scenario, str(width), str(height))
                if key in done:
                    continue
                model = mi["model"]
                family = mi["family"]
                max_mip = int(getattr(model, "max_mip", 9))
                th = _theory_metrics(family, lod, max_mip)
                if model_ids is not None and mi["model_id"] not in set(model_ids):
                    continue
                try:
                    with torch.no_grad():
                        for _ in range(max(0, int(warmup))):
                            _run_once(model, uv, lod, mat, chunk_size)
                        if device.type == "cuda":
                            torch.cuda.synchronize(device)
                        times: List[float] = []
                        for _ in range(max(1, int(repeats))):
                            start = torch.cuda.Event(enable_timing=True)
                            end = torch.cuda.Event(enable_timing=True)
                            start.record()
                            _run_once(model, uv, lod, mat, chunk_size)
                            end.record()
                            torch.cuda.synchronize(device)
                            times.append(float(start.elapsed_time(end)))
                        med = float(np.median(times))
                        p95 = float(np.percentile(times, 95))
                        mean_t = float(np.mean(times))
                    if device.type != "cuda":
                        t0 = time.perf_counter()
                        _run_once(model, uv, lod, mat, chunk_size)
                        med = p95 = mean_t = (time.perf_counter() - t0) * 1000.0
                    if hasattr(model, "runtime_complexity_stats"):
                        rt = model.runtime_complexity_stats()
                        macs = int(rt.get("decoder_macs_per_texel", 0))
                        extra = int(rt.get("extra_mod_ops_per_texel", 0))
                    else:
                        macs, extra = 8 * mat.num_channels, 0
                    try:
                        acct = model.byte_accounting("6x6") if family == "g2_sca" else {}
                        param_bytes = int(acct.get("decoder_bytes_fp16", 0)) if acct else int(sum(p.numel() for name, p in model.named_parameters() if not name.startswith(("grids.", "pyr0.", "pyr1."))) * 2)
                    except Exception:
                        param_bytes = int(sum(p.numel() for name, p in model.named_parameters() if not name.startswith(("grids.", "pyr0.", "pyr1."))) * 2)
                    if hasattr(model, "grids"):
                        tex_bytes_fp32 = int(sum(g.numel() * 4 for g in model.grids))
                    else:
                        tex_bytes_fp32 = int(sum(g.numel() * 4 for g in model.pyr0) + sum(g.numel() * 4 for g in model.pyr1))
                    rec = {
                        "measurement_class": "pytorch_cuda_uncompressed_reference",
                        "model_id": mi["model_id"], "variant": mi["variant"], "family": family,
                        "scenario": scenario, "width": int(width), "height": int(height), "n_pixels": n_pix,
                        "repeats": int(repeats), "warmup": int(warmup), "chunk_size": int(chunk_size),
                        "median_ms": med, "p95_ms": p95, "mean_ms": mean_t,
                        "ms_per_megapixel": med / max(n_pix / 1e6, 1e-9),
                        "cross_group_pixel_ratio": th["cross_group_pixel_ratio"],
                        "theory_avg_fetches": th["theory_avg_fetches"],
                        "decoder_macs": macs, "extra_mod_ops": extra,
                        "param_bytes_fp16": int(param_bytes),
                        "texture_bytes_fp32_uncompressed": int(tex_bytes_fp32),
                        "gpu_alloc_estimate_bytes": int(tex_bytes_fp32 + param_bytes),
                        "native_astc_hardware_measured": False,
                        "notes": "CUDA Event timing on uncompressed FP32 feature grids via PyTorch CUDA; native ASTC TMU timing unmeasured on RTX 5060 (textureCompressionASTC_LDR=false).",
                    }
                    append_row_csv(out_csv, rec)
                except Exception as exc:
                    print("[benchmark] failed", mi["model_id"], scenario, width, height, exc)
            del uv, lod
            if device.type == "cuda":
                torch.cuda.empty_cache()
    return pd.read_csv(out_csv) if out_csv.exists() else pd.DataFrame()
