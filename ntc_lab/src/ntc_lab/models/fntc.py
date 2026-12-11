"""Fast Neural Texture Compression (FNTC) models, samplers, QAT, and staged asset codecs.

Faithfully implements the public FNTC architecture from:
  - KillerAery blog (https://www.cnblogs.com/KillerAery/p/19284313)
  - NeuralTextureTraining (`FNTC` branch @ 4dda4c2, `config_mobile.yaml`)

Key properties:
  - Two 4-channel 2D feature textures (`Quality`: HxW + HxW; `Performance`: HxW + (H/2)x(W/2))
  - Deterministic texel-center circular repeat bilinear sampling (`align_corners=False` wrap)
  - Zero positional encoding (`0` dims)
  - Single-layer lightweight decoder `8 -> C_out` with `hard_swish` (plus ablation variants)
  - Exact 8-bit uniform quantization grid (`[-255/512, +0.5]`, `step=1/256`) + cosine QAT + wrap tie
  - Complete closed-loop disk export & fresh reload for FP32, RGBA8, ASTC 4x4 / 6x6 / 8x8
"""

from __future__ import annotations

import json
import math
import shutil
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image

from ..codecs.astc_codec import OfficialASTCCodec, parse_astc_header
from ..data.pbr import MaterialSet
from ..pbr_metrics import evaluate_pbr_reconstruction


# --------------------------------------------------------------------------------------
# 1. Texel-Center Circular Repeat Bilinear Sampling
# --------------------------------------------------------------------------------------

def sample_bilinear_repeat(
    grid: torch.Tensor,
    uv: torch.Tensor,
    *,
    use_grid_sample: bool = False,
) -> torch.Tensor:
    """Texel-center circular repeat bilinear sampling.

    Matches `Core/Feature_Grid/sampling.py:bilinear_repeat` (`pos = mod(uv, 1)*res - 0.5`):
      - `grid`: `[H, W, C]` float tensor
      - `uv`:   `[N, 2]` normalized coordinates in `(u, v)` order (wraps modulo 1)
    Returns `[N, C]`.
    """
    h, w, c = grid.shape
    if use_grid_sample:
        img = grid.permute(2, 0, 1).unsqueeze(0)
        padded = F.pad(img, (1, 1, 1, 1), mode="circular")
        uv_w = torch.remainder(uv, 1.0)
        scale = padded.new_tensor((float(w), float(h)))
        gs_grid = (2.0 * (uv_w * scale + 1.0) / (scale + 2.0) - 1.0).view(1, 1, -1, 2)
        return F.grid_sample(padded, gs_grid, mode="bilinear", align_corners=False).squeeze(0).squeeze(1).t()

    u = torch.remainder(uv[:, 0], 1.0)
    v = torch.remainder(uv[:, 1], 1.0)
    pos_x = u * float(w) - 0.5
    pos_y = v * float(h) - 0.5

    ix0 = torch.floor(pos_x).long()
    iy0 = torch.floor(pos_y).long()
    fx = (pos_x - ix0.to(pos_x.dtype)).unsqueeze(-1)
    fy = (pos_y - iy0.to(pos_y.dtype)).unsqueeze(-1)

    x0 = torch.remainder(ix0, w)
    x1 = torch.remainder(ix0 + 1, w)
    y0 = torch.remainder(iy0, h)
    y1 = torch.remainder(iy0 + 1, h)

    flat = grid.reshape(h * w, c)
    v00 = flat.index_select(0, y0 * w + x0)
    v10 = flat.index_select(0, y0 * w + x1)
    v01 = flat.index_select(0, y1 * w + x0)
    v11 = flat.index_select(0, y1 * w + x1)

    return (
        v00 * (1.0 - fx) * (1.0 - fy)
        + v10 * fx * (1.0 - fy)
        + v01 * (1.0 - fx) * fy
        + v11 * fx * fy
    )


def sample_bilinear_repeat_trace(
    grid: np.ndarray,
    u: float,
    v: float,
) -> Dict[str, Any]:
    """NumPy single-UV trace matching `sample_bilinear_repeat` bit-for-bit."""
    h, w, c = grid.shape
    uw = float(u % 1.0)
    vw = float(v % 1.0)
    pos_x = uw * w - 0.5
    pos_y = vw * h - 0.5
    ix0 = int(math.floor(pos_x))
    iy0 = int(math.floor(pos_y))
    fx = float(pos_x - ix0)
    fy = float(pos_y - iy0)
    x0 = ix0 % w
    x1 = (ix0 + 1) % w
    y0 = iy0 % h
    y1 = (iy0 + 1) % h
    w00 = (1.0 - fx) * (1.0 - fy)
    w10 = fx * (1.0 - fy)
    w01 = (1.0 - fx) * fy
    w11 = fx * fy
    v00 = grid[y0, x0].astype(np.float64)
    v10 = grid[y0, x1].astype(np.float64)
    v01 = grid[y1, x0].astype(np.float64)
    v11 = grid[y1, x1].astype(np.float64)
    z = w00 * v00 + w10 * v10 + w01 * v01 + w11 * v11
    return {
        "resolution": [int(h), int(w)],
        "channels": int(c),
        "uv_wrapped": [uw, vw],
        "pos_cont": [float(pos_x), float(pos_y)],
        "corners": {"x0": int(x0), "y0": int(y0), "x1": int(x1), "y1": int(y1)},
        "frac": {"fx": fx, "fy": fy},
        "weights": {"w00": w00, "w10": w10, "w01": w01, "w11": w11},
        "corner_values": {
            "v00": v00.tolist(),
            "v10": v10.tolist(),
            "v01": v01.tolist(),
            "v11": v11.tolist(),
        },
        "z": z.tolist(),
    }


def make_texel_center_uvs(height: int, width: int, device: Optional[torch.device] = None) -> torch.Tensor:
    """Row-major texel center UVs in `(u, v)` order: `((x+0.5)/W, (y+0.5)/H)`."""
    ys = (torch.arange(height, dtype=torch.float32, device=device) + 0.5) / float(height)
    xs = (torch.arange(width, dtype=torch.float32, device=device) + 0.5) / float(width)
    yy, xx = torch.meshgrid(ys, xs, indexing="ij")
    return torch.stack([xx, yy], dim=-1).reshape(-1, 2)


# --------------------------------------------------------------------------------------
# 2. Exact 8-bit Quantization, QAT Noise Schedule & Wrap Boundary Constraint
# --------------------------------------------------------------------------------------

@dataclass(frozen=True)
class FNTCQuantSpec:
    quantize_bits: int = 8

    @property
    def step_count(self) -> int:
        return 1 << int(self.quantize_bits)

    @property
    def step(self) -> float:
        return 1.0 / float(self.step_count)

    @property
    def quant_min(self) -> float:
        n = float(self.step_count)
        return -(n - 1.0) / (2.0 * n)  # -255/512 = -0.498046875 for 8-bit

    @property
    def quant_max(self) -> float:
        return 0.5


DEFAULT_QUANT_SPEC = FNTCQuantSpec(quantize_bits=8)


def quantize_feature_tensor(x: torch.Tensor, spec: FNTCQuantSpec = DEFAULT_QUANT_SPEC) -> torch.Tensor:
    n = float(spec.step_count)
    ints = torch.round((x - spec.quant_min) * n).clamp(0.0, n - 1.0)
    return ints / n + spec.quant_min


def quantize_feature_ste(x: torch.Tensor, spec: FNTCQuantSpec = DEFAULT_QUANT_SPEC) -> torch.Tensor:
    q = quantize_feature_tensor(x, spec)
    return x + (q - x).detach()


def feature_to_unorm_np(arr: np.ndarray, spec: FNTCQuantSpec = DEFAULT_QUANT_SPEC) -> np.ndarray:
    """Official `Core/Feature_Grid/feature_grid.py:feature_to_unorm`: [-255/512, +0.5] -> [0, 1]."""
    n = float(spec.step_count)
    return np.clip((arr.astype(np.float64) - spec.quant_min) * n / (n - 1.0), 0.0, 1.0)


def feature_to_uint8_np(arr: np.ndarray, spec: FNTCQuantSpec = DEFAULT_QUANT_SPEC) -> np.ndarray:
    """Bijective float -> uint8 matching `feature_to_unorm` quantized to 0..255."""
    unorm = feature_to_unorm_np(arr, spec)
    return np.clip(np.round(unorm * float(spec.step_count - 1)), 0, spec.step_count - 1).astype(np.uint8)


def uint8_to_feature_np(
    arr_u8: np.ndarray,
    spec: FNTCQuantSpec = DEFAULT_QUANT_SPEC,
    dequant_mode: Literal["official", "shader_minus_half"] = "official",
) -> np.ndarray:
    """Decode uint8 feature texture back to float32 latent space.

    - `official`: `u8 / 256.0 + (-255/512)` (exact bijection to training QAT grid)
    - `shader_minus_half`: `u8 / 255.0 - 0.5` (blog shader snippet literal formula)
    """
    u_f = arr_u8.astype(np.float64)
    if dequant_mode == "official":
        return (u_f / float(spec.step_count) + spec.quant_min).astype(np.float32)
    if dequant_mode == "shader_minus_half":
        return (u_f / float(spec.step_count - 1) - 0.5).astype(np.float32)
    raise ValueError(f"Unknown dequant_mode {dequant_mode!r}")


def qat_noise_multiplier(
    current_iter: int,
    max_iter: int,
    *,
    schedule: str = "cosine",
    warmup_frac: float = 0.1,
    mult_start: float = 1.0,
    mult_end: float = 0.25,
) -> float:
    if schedule == "none":
        return 1.0
    t_max = max(1, int(max_iter) - 1)
    t = min(max(int(current_iter), 0), t_max)
    w = int(float(warmup_frac) * t_max)
    if t <= w:
        return float(mult_start)
    p = float(t - w) / float(max(1, t_max - w))
    c = 0.5 * (1.0 + math.cos(math.pi * p))
    return float(mult_end + (mult_start - mult_end) * c)


@torch.no_grad()
def enforce_wrap_boundary_inplace(grid: torch.Tensor, strength: float = 1.0) -> None:
    """Tie left/right, top/bottom, and four corners for seamless wrap sampling."""
    s = max(0.0, min(1.0, float(strength)))
    if s <= 0.0:
        return
    om = 1.0 - s
    left = grid[:, 0, :].clone()
    right = grid[:, -1, :].clone()
    lr = 0.5 * (left + right)
    grid[:, 0, :] = left * om + lr * s
    grid[:, -1, :] = right * om + lr * s

    top = grid[0, :, :].clone()
    bottom = grid[-1, :, :].clone()
    tb = 0.5 * (top + bottom)
    grid[0, :, :] = top * om + tb * s
    grid[-1, :, :] = bottom * om + tb * s

    c00 = grid[0, 0, :].clone()
    c01 = grid[0, -1, :].clone()
    c10 = grid[-1, 0, :].clone()
    c11 = grid[-1, -1, :].clone()
    ca = 0.25 * (c00 + c01 + c10 + c11)
    grid[0, 0, :] = c00 * om + ca * s
    grid[0, -1, :] = c01 * om + ca * s
    grid[-1, 0, :] = c10 * om + ca * s
    grid[-1, -1, :] = c11 * om + ca * s


# --------------------------------------------------------------------------------------
# 3. Decoder Variants & Exact Analytical Complexity
# --------------------------------------------------------------------------------------

FNTC_ACTIVATIONS = ("affine", "leaky_relu", "hard_gelu", "hard_swish", "exp003_mlp")


def apply_fntc_activation(x: torch.Tensor, activation: str) -> torch.Tensor:
    if activation == "affine":
        return x
    if activation == "leaky_relu":
        return F.leaky_relu(x, negative_slope=0.01)
    if activation == "hard_gelu":
        return x * torch.clamp((x + 1.5) * (1.0 / 3.0), min=0.0, max=1.0)
    if activation == "hard_swish":
        return x * torch.clamp(x + 3.0, min=0.0, max=6.0) * (1.0 / 6.0)
    raise ValueError(f"Unsupported FNTC output activation {activation!r}")


class FNTCDecoder(nn.Module):
    """FNTC decoder: single-layer `8 -> C_out` (with optional activation) or EXP-003 MLP ref."""

    def __init__(
        self,
        in_dim: int = 8,
        out_dim: int = 9,
        activation: str = "hard_swish",
        *,
        mlp_hidden: int = 64,
        mlp_depth: int = 2,
        extra_const_one: bool = False,
        seed: int = 0,
    ) -> None:
        super().__init__()
        self.in_dim = int(in_dim)
        self.out_dim = int(out_dim)
        self.activation = str(activation)
        self.mlp_hidden = int(mlp_hidden)
        self.mlp_depth = int(mlp_depth)
        self.extra_const_one = bool(extra_const_one)

        if self.activation not in FNTC_ACTIVATIONS:
            raise ValueError(f"Unknown FNTC activation {self.activation!r}")

        torch.manual_seed(int(seed))
        if self.activation == "exp003_mlp":
            layers: List[nn.Module] = []
            d_in = self.in_dim
            for _ in range(self.mlp_depth):
                layers.append(nn.Linear(d_in, self.mlp_hidden))
                layers.append(nn.ReLU(inplace=False))
                d_in = self.mlp_hidden
            layers.append(nn.Linear(d_in, self.out_dim))
            self.net = nn.Sequential(*layers)
            self.linear = None
            self.extra_bias = None
        else:
            # Standard 8 -> C_out linear layer (or 9 -> C_out with explicit const-one mimicking tcnn CutlassMLP)
            eff_in = self.in_dim + (1 if self.extra_const_one else 0)
            self.linear = nn.Linear(eff_in, self.out_dim, bias=not self.extra_const_one)
            self.extra_bias = (
                nn.Parameter(torch.zeros(self.out_dim, dtype=torch.float32))
                if self.extra_const_one
                else None
            )
            self.net = None

    def forward_linear(self, z: torch.Tensor) -> torch.Tensor:
        if self.activation == "exp003_mlp":
            assert self.net is not None
            return self.net(z)
        assert self.linear is not None
        if self.extra_const_one:
            ones = torch.ones((z.shape[0], 1), device=z.device, dtype=z.dtype)
            out = self.linear(torch.cat([z, ones], dim=-1))
            if self.extra_bias is not None:
                out = out + self.extra_bias
            return out
        return self.linear(z)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        h = self.forward_linear(z)
        if self.activation == "exp003_mlp":
            return h
        return apply_fntc_activation(h, self.activation)

    def complexity_stats(self) -> Dict[str, Any]:
        """Exact decoder parameter count and analytical per-texel MACs / activation ops."""
        params = int(sum(p.numel() for p in self.parameters()))
        if self.activation == "exp003_mlp":
            assert self.net is not None
            macs = 0
            bias_adds = 0
            act_ops = 0
            for mod in self.net:
                if isinstance(mod, nn.Linear):
                    macs += int(mod.in_features * mod.out_features)
                    if mod.bias is not None:
                        bias_adds += int(mod.out_features)
                elif isinstance(mod, nn.ReLU):
                    act_ops += self.mlp_hidden
        else:
            eff_in = self.in_dim + (1 if self.extra_const_one else 0)
            macs = int(eff_in * self.out_dim)
            bias_adds = int(self.out_dim)
            ops_map = {
                "affine": 0,
                "leaky_relu": 2 * self.out_dim,   # min(x, 0) + mul/sub
                "hard_gelu": 4 * self.out_dim,    # add, mul, clamp, mul
                "hard_swish": 4 * self.out_dim,   # add, clamp, mul(1/6), mul
            }
            act_ops = int(ops_map[self.activation])
        # Bilinear filtering cost for two 4-ch feature textures: 2 grids * (4 weights * 4 ch) = 32 MACs/texel
        sampler_macs = 32
        return {
            "decoder_params": params,
            "decoder_bytes_fp32": params * 4,
            "decoder_bytes_fp16": params * 2,
            "decoder_macs_per_texel": macs,
            "decoder_bias_adds_per_texel": bias_adds,
            "decoder_act_ops_per_texel": act_ops,
            "decoder_flops_per_texel": 2 * macs + bias_adds + act_ops,
            "sampler_bilinear_macs_per_texel": sampler_macs,
            "total_flops_incl_sampler_per_texel": 2 * (macs + sampler_macs) + bias_adds + act_ops,
        }


# --------------------------------------------------------------------------------------
# 4. Complete FNTC Model (Feature Grids + Decoder)
# --------------------------------------------------------------------------------------

class FNTCModel(nn.Module):
    """Two-grid FNTC model supporting Quality (`H, H`) and Performance (`H, H/2`) presets."""

    def __init__(
        self,
        height: int,
        width: int,
        out_channels: int,
        *,
        preset: Literal["quality", "performance"] = "quality",
        activation: str = "hard_swish",
        init_scale: float = 0.05,
        quantize_bits: int = 8,
        qat_enable: bool = True,
        qat_warmup_frac: float = 0.1,
        qat_mult_start: float = 1.0,
        qat_mult_end: float = 0.25,
        wrap_interval: int = 16,
        wrap_strength: float = 1.0,
        output_clamp: Literal["ste_01", "none"] = "ste_01",
        mlp_hidden: int = 64,
        mlp_depth: int = 2,
        extra_const_one: bool = False,
        use_grid_sample: bool = False,
        seed: int = 0,
    ) -> None:
        super().__init__()
        if preset not in ("quality", "performance"):
            raise ValueError(f"preset must be 'quality' or 'performance', got {preset!r}")

        self.height = int(height)
        self.width = int(width)
        self.out_channels = int(out_channels)
        self.preset = str(preset)
        self.activation = str(activation)
        self.init_scale = float(init_scale)
        self.quant_spec = FNTCQuantSpec(quantize_bits=int(quantize_bits))
        self.qat_enable = bool(qat_enable)
        self.qat_warmup_frac = float(qat_warmup_frac)
        self.qat_mult_start = float(qat_mult_start)
        self.qat_mult_end = float(qat_mult_end)
        self.wrap_interval = max(1, int(wrap_interval))
        self.wrap_strength = float(wrap_strength)
        self.output_clamp = str(output_clamp)
        self.extra_const_one = bool(extra_const_one)
        self.use_grid_sample = bool(use_grid_sample)
        self.seed = int(seed)

        self.current_iter = 0
        self.max_iter = 1

        res0 = (self.height, self.width)
        res1 = (
            (self.height, self.width)
            if self.preset == "quality"
            else (max(1, self.height // 2), max(1, self.width // 2))
        )
        self.grid_shapes: List[Tuple[int, int, int]] = [
            (res0[0], res0[1], 4),
            (res1[0], res1[1], 4),
        ]

        gen = torch.Generator().manual_seed(int(seed))
        grids = []
        for gh, gw, gc in self.grid_shapes:
            g = (torch.rand(gh, gw, gc, generator=gen, dtype=torch.float32) * 2.0 - 1.0) * self.init_scale
            grids.append(nn.Parameter(g))
        self.grids = nn.ParameterList(grids)

        self.decoder = FNTCDecoder(
            in_dim=8,
            out_dim=self.out_channels,
            activation=self.activation,
            mlp_hidden=mlp_hidden,
            mlp_depth=mlp_depth,
            extra_const_one=self.extra_const_one,
            seed=seed,
        )

    def _effective_grids(self) -> List[torch.Tensor]:
        if not (self.qat_enable and self.training):
            return [self.grids[0], self.grids[1]]
        step = self.quant_spec.step
        mult = qat_noise_multiplier(
            self.current_iter,
            self.max_iter,
            schedule="cosine",
            warmup_frac=self.qat_warmup_frac,
            mult_start=self.qat_mult_start,
            mult_end=self.qat_mult_end,
        )
        out: List[torch.Tensor] = []
        for g in self.grids:
            if mult > 0.0:
                noise = (torch.rand_like(g) - 0.5) * (step * mult)
                noisy = g + noise
            else:
                noisy = g
            out.append(quantize_feature_ste(noisy, self.quant_spec))
        return out

    def sample_latent(self, uv: torch.Tensor) -> torch.Tensor:
        g0, g1 = self._effective_grids()
        use_gs = self.use_grid_sample and g0.is_cuda
        z0 = sample_bilinear_repeat(g0, uv, use_grid_sample=use_gs)
        z1 = sample_bilinear_repeat(g1, uv, use_grid_sample=use_gs)
        return torch.cat([z0, z1], dim=-1)

    def decode_latent(self, z: torch.Tensor, *, apply_clamp: Optional[bool] = None) -> torch.Tensor:
        out = self.decoder(z)
        use_clamp = (self.output_clamp == "ste_01") if apply_clamp is None else bool(apply_clamp)
        if use_clamp:
            bounded = out.clamp(0.0, 1.0)
            if self.training:
                return bounded.detach() + (out - out.detach())
            return bounded
        return out

    def forward(self, uv: torch.Tensor) -> torch.Tensor:
        z = self.sample_latent(uv)
        return self.decode_latent(z)

    @torch.no_grad()
    def post_step_clamp(self, step_idx: int) -> None:
        for g in self.grids:
            g.clamp_(min=self.quant_spec.quant_min, max=self.quant_spec.quant_max)
            if self.wrap_strength > 0.0 and (step_idx % self.wrap_interval == 0):
                enforce_wrap_boundary_inplace(g, strength=self.wrap_strength)

    @torch.no_grad()
    def render_full_image(self, batch_rows: int = 256) -> np.ndarray:
        """Render full `[H, W, C]` float32 material without clamping unless requested at eval."""
        self.eval()
        device = self.grids[0].device
        g0, g1 = self.grids[0], self.grids[1]
        # Direct center read for full-res grid0 (`(x+0.5)/W`), bilinear repeat for grid1
        if g0.shape[0] == self.height and g0.shape[1] == self.width:
            z0_full = g0.reshape(-1, 4)
        else:
            uv_all = make_texel_center_uvs(self.height, self.width, device=device)
            z0_full = sample_bilinear_repeat(g0, uv_all)
        uv_all = make_texel_center_uvs(self.height, self.width, device=device)
        z1_full = sample_bilinear_repeat(g1, uv_all)
        z_all = torch.cat([z0_full, z1_full], dim=-1)
        chunks = []
        chunk_sz = max(1024, batch_rows * self.width)
        for start in range(0, z_all.shape[0], chunk_sz):
            out = self.decoder(z_all[start : start + chunk_sz])
            chunks.append(out.cpu())
        pred = torch.cat(chunks, dim=0).reshape(self.height, self.width, self.out_channels)
        return pred.numpy().astype(np.float32)

    def metadata_dict(self) -> Dict[str, Any]:
        return {
            "format": "ntc_lab_fntc_v1",
            "height": self.height,
            "width": self.width,
            "out_channels": self.out_channels,
            "preset": self.preset,
            "activation": self.activation,
            "mlp_hidden": self.decoder.mlp_hidden,
            "mlp_depth": self.decoder.mlp_depth,
            "extra_const_one": self.extra_const_one,
            "output_clamp": self.output_clamp,
            "quantize_bits": self.quant_spec.quantize_bits,
            "quant_min": self.quant_spec.quant_min,
            "quant_max": self.quant_spec.quant_max,
            "grid_shapes": [list(s) for s in self.grid_shapes],
        }


# --------------------------------------------------------------------------------------
# 5. Staged Compression Export & Strict Disk-Reload Closed-Loop Reconstruction (Task 3)
# --------------------------------------------------------------------------------------

FNTC_STAGES = ("fp32", "rgba8", "astc4x4", "astc6x6", "astc8x8")


def _export_decoder_npz(decoder: FNTCDecoder, path: Path) -> int:
    arrays: Dict[str, np.ndarray] = {}
    for k, v in decoder.state_dict().items():
        arrays[k] = v.detach().cpu().to(torch.float32).numpy()
    np.savez(path, **arrays)
    return int(path.stat().st_size)


def _load_decoder_from_npz(meta: Dict[str, Any], path: Path, device: str = "cpu") -> FNTCDecoder:
    dec = FNTCDecoder(
        in_dim=8,
        out_dim=int(meta["out_channels"]),
        activation=str(meta["activation"]),
        mlp_hidden=int(meta.get("mlp_hidden", 64)),
        mlp_depth=int(meta.get("mlp_depth", 2)),
        extra_const_one=bool(meta.get("extra_const_one", False)),
    )
    with np.load(path, allow_pickle=False) as zf:
        sd = {k: torch.from_numpy(zf[k].astype(np.float32)) for k in zf.files}
    dec.load_state_dict(sd, strict=True)
    dec.to(device)
    dec.eval()
    return dec


def _save_rgba8_png(arr_u8: np.ndarray, path: Path) -> None:
    Image.fromarray(arr_u8, mode="RGBA").save(path, format="PNG", compress_level=6)


def _load_rgba8_png(path: Path) -> np.ndarray:
    with Image.open(path) as im:
        return np.asarray(im.convert("RGBA"), dtype=np.uint8)


def _grid_latent_error(ref: np.ndarray, test: np.ndarray) -> Dict[str, float]:
    diff = ref.astype(np.float64) - test.astype(np.float64)
    mse_val = float(np.mean(diff ** 2))
    mae_val = float(np.mean(np.abs(diff)))
    max_abs = float(np.max(np.abs(diff)))
    # Peak-to-peak range of 8-bit feature space is ~1.0 (quant_max - quant_min = 0.998047)
    psnr_val = float("inf") if mse_val <= 0.0 else float(10.0 * math.log10(1.0 / mse_val))
    return {"mse": mse_val, "mae": mae_val, "max_abs": max_abs, "psnr": psnr_val}


def export_fntc_stage(
    model: FNTCModel,
    stage: str,
    out_dir: Path,
    *,
    astc_codec: Optional[OfficialASTCCodec] = None,
    astc_quality: str = "medium",
    color_mode: str = "linear",
) -> Dict[str, Any]:
    """Serialize ONE stage (`fp32 | rgba8 | astc4x4 | astc6x6 | astc8x8`) strictly to disk."""
    if stage not in FNTC_STAGES:
        raise ValueError(f"Unsupported FNTC stage {stage!r}; expected one of {FNTC_STAGES}")
    if color_mode not in ("linear", "srgb", "srgb_gpu_decode", "normal"):
        raise ValueError(f"Unsupported color_mode {color_mode!r}")

    out_dir = Path(out_dir)
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    meta = model.metadata_dict()
    meta["stage"] = stage
    meta["color_mode"] = color_mode
    meta["astc_quality"] = astc_quality if stage.startswith("astc") else None

    dec_path = out_dir / "decoder.npz"
    decoder_file_bytes = _export_decoder_npz(model.decoder, dec_path)
    dec_stats = model.decoder.complexity_stats()
    decoder_payload_bytes = int(dec_stats["decoder_bytes_fp32"])

    g0 = model.grids[0].detach().cpu().to(torch.float32).numpy()
    g1 = model.grids[1].detach().cpu().to(torch.float32).numpy()

    feature_payload_bytes = 0
    feature_container_bytes = 0
    astc_headers: List[Dict[str, Any]] = []

    if stage == "fp32":
        p0, p1 = out_dir / "grid0_fp32.npy", out_dir / "grid1_fp32.npy"
        np.save(p0, g0)
        np.save(p1, g1)
        feature_payload_bytes = int(g0.nbytes + g1.nbytes)
        feature_container_bytes = int(p0.stat().st_size + p1.stat().st_size)
    elif stage == "rgba8":
        u0 = feature_to_uint8_np(g0, model.quant_spec)
        u1 = feature_to_uint8_np(g1, model.quant_spec)
        p0, p1 = out_dir / "grid0_rgba8.png", out_dir / "grid1_rgba8.png"
        _save_rgba8_png(u0, p0)
        _save_rgba8_png(u1, p1)
        # Raw GPU texture memory footprint is exact H*W*4 bytes per grid
        feature_payload_bytes = int(u0.nbytes + u1.nbytes)
        feature_container_bytes = int(p0.stat().st_size + p1.stat().st_size)
    else:
        block = {"astc4x4": "4x4", "astc6x6": "6x6", "astc8x8": "8x8"}[stage]
        codec = OfficialASTCCodec(
            block=block,
            quality=astc_quality,
            astcenc_path=astc_codec.executable if astc_codec is not None else None,
        )
        u0 = feature_to_uint8_np(g0, model.quant_spec)
        u1 = feature_to_uint8_np(g1, model.quant_spec)
        astc0 = out_dir / f"grid0_{stage}.astc"
        astc1 = out_dir / f"grid1_{stage}.astc"
        enc_profile = "srgb" if color_mode == "srgb_gpu_decode" else color_mode
        # Strict linear LDR encoding (`-cl`); misconfigured `srgb`/`normal` is only for diagnostic tests
        h0 = codec.encode_rgba_to_file(u0, astc0, color_profile=enc_profile)
        h1 = codec.encode_rgba_to_file(u1, astc1, color_profile=enc_profile)
        astc_headers = [asdict(h0), asdict(h1)]
        feature_payload_bytes = int(h0.payload_bytes + h1.payload_bytes)
        feature_container_bytes = int(h0.file_bytes + h1.file_bytes)

    meta["astc_headers"] = astc_headers
    meta_path = out_dir / "meta.json"
    meta_path.write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    metadata_bytes = int(meta_path.stat().st_size)

    num_pixels = int(model.height * model.width)
    raw_uncompressed_bytes = int(num_pixels * model.out_channels)  # 8-bit/ch reference matching EXP-003
    total_runtime_bytes = feature_payload_bytes + decoder_payload_bytes
    total_package_bytes = feature_container_bytes + decoder_file_bytes + metadata_bytes

    return {
        "stage": stage,
        "dir": str(out_dir),
        "feature_payload_bytes": int(feature_payload_bytes),
        "feature_container_bytes": int(feature_container_bytes),
        "decoder_payload_bytes": int(decoder_payload_bytes),
        "decoder_file_bytes": int(decoder_file_bytes),
        "metadata_bytes": int(metadata_bytes),
        "total_runtime_bytes": int(total_runtime_bytes),
        "total_package_bytes": int(total_package_bytes),
        "raw_uncompressed_bytes": raw_uncompressed_bytes,
        "bpp_runtime": 8.0 * float(total_runtime_bytes) / float(num_pixels),
        "bpp_package": 8.0 * float(total_package_bytes) / float(num_pixels),
        "bpp_feature_only": 8.0 * float(feature_payload_bytes) / float(num_pixels),
        "compression_ratio_runtime": float(raw_uncompressed_bytes) / float(max(1, total_runtime_bytes)),
        "compression_ratio_package": float(raw_uncompressed_bytes) / float(max(1, total_package_bytes)),
        "astc_headers": astc_headers,
    }


def load_fntc_stage_and_reconstruct(
    stage_dir: Path,
    *,
    astc_codec: Optional[OfficialASTCCodec] = None,
    dequant_mode: Literal["official", "shader_minus_half"] = "official",
    device: str = "cpu",
) -> Tuple[np.ndarray, List[np.ndarray], Dict[str, Any]]:
    """Reload serialized FNTC stage assets purely from disk and reconstruct full `[H, W, C]` texture."""
    stage_dir = Path(stage_dir)
    meta = json.loads((stage_dir / "meta.json").read_text(encoding="utf-8"))
    stage = str(meta["stage"])
    color_mode = str(meta.get("color_mode", "linear"))
    qspec = FNTCQuantSpec(quantize_bits=int(meta.get("quantize_bits", 8)))
    dec = _load_decoder_from_npz(meta, stage_dir / "decoder.npz", device=device)

    if stage == "fp32":
        g0 = np.load(stage_dir / "grid0_fp32.npy").astype(np.float32)
        g1 = np.load(stage_dir / "grid1_fp32.npy").astype(np.float32)
    elif stage == "rgba8":
        u0 = _load_rgba8_png(stage_dir / "grid0_rgba8.png")
        u1 = _load_rgba8_png(stage_dir / "grid1_rgba8.png")
        g0 = uint8_to_feature_np(u0, qspec, dequant_mode=dequant_mode)
        g1 = uint8_to_feature_np(u1, qspec, dequant_mode=dequant_mode)
    elif stage.startswith("astc"):
        block = {"astc4x4": "4x4", "astc6x6": "6x6", "astc8x8": "8x8"}[stage]
        codec = OfficialASTCCodec(
            block=block,
            quality=str(meta.get("astc_quality") or "medium"),
            astcenc_path=astc_codec.executable if astc_codec is not None else None,
        )
        astc0 = stage_dir / f"grid0_{stage}.astc"
        astc1 = stage_dir / f"grid1_{stage}.astc"
        dec_profile = "srgb" if color_mode == "srgb_gpu_decode" else color_mode
        u0, _ = codec.decode_file_to_rgba(astc0, color_profile=dec_profile)
        u1, _ = codec.decode_file_to_rgba(astc1, color_profile=dec_profile)
        if color_mode == "srgb_gpu_decode":
            from ..data.pbr import srgb_to_linear
            # Simulate GPU hardware ASTC_SRGB_BLOCK applying sRGB->Linear transfer to RGB channels
            for u_arr in (u0, u1):
                rgb_lin = srgb_to_linear(u_arr[..., :3].astype(np.float64) / 255.0)
                u_arr[..., :3] = np.clip(np.rint(rgb_lin * 255.0), 0, 255).astype(np.uint8)
        g0 = uint8_to_feature_np(u0, qspec, dequant_mode=dequant_mode)
        g1 = uint8_to_feature_np(u1, qspec, dequant_mode=dequant_mode)
    else:
        raise ValueError(f"Unsupported stage {stage!r}")

    h, w, c_out = int(meta["height"]), int(meta["width"]), int(meta["out_channels"])
    t_g0 = torch.from_numpy(g0).to(device)
    t_g1 = torch.from_numpy(g1).to(device)

    with torch.no_grad():
        if g0.shape[0] == h and g0.shape[1] == w:
            z0 = t_g0.reshape(-1, 4)
        else:
            uv_all = make_texel_center_uvs(h, w, device=torch.device(device))
            z0 = sample_bilinear_repeat(t_g0, uv_all)
        uv_all = make_texel_center_uvs(h, w, device=torch.device(device))
        z1 = sample_bilinear_repeat(t_g1, uv_all)
        z_all = torch.cat([z0, z1], dim=-1)
        chunks = []
        chunk_sz = max(4096, 128 * w)
        for s in range(0, z_all.shape[0], chunk_sz):
            out = dec(z_all[s : s + chunk_sz])
            chunks.append(out.cpu())
        recon = torch.cat(chunks, dim=0).reshape(h, w, c_out).numpy().astype(np.float32)
    return recon, [g0, g1], meta


def evaluate_fntc_stages(
    model: FNTCModel,
    mat: MaterialSet,
    export_root: Path,
    *,
    stages: Sequence[str] = FNTC_STAGES,
    astc_codec: Optional[OfficialASTCCodec] = None,
    astc_quality: str = "medium",
    color_mode: str = "linear",
    dequant_mode: Literal["official", "shader_minus_half"] = "official",
    compute_ssim: bool = True,
    device: str = "cpu",
) -> Tuple[List[Dict[str, Any]], Dict[str, np.ndarray]]:
    """Run closed-loop disk export & reload reconstruction for every requested stage."""
    codec = astc_codec or OfficialASTCCodec()
    export_root = Path(export_root)
    g0_ref = model.grids[0].detach().cpu().to(torch.float32).numpy()
    g1_ref = model.grids[1].detach().cpu().to(torch.float32).numpy()

    rows: List[Dict[str, Any]] = []
    recons: Dict[str, np.ndarray] = {}
    latent_prev_rgba8: Optional[List[np.ndarray]] = None
    psnr_fp32: Optional[float] = None
    psnr_rgba8: Optional[float] = None

    for stage in stages:
        sdir = export_root / stage
        pkg = export_fntc_stage(
            model,
            stage,
            sdir,
            astc_codec=codec,
            astc_quality=astc_quality,
            color_mode=color_mode,
        )
        recon, [g0_rec, g1_rec], _meta = load_fntc_stage_and_reconstruct(
            sdir,
            astc_codec=codec,
            dequant_mode=dequant_mode,
            device=device,
        )
        recons[stage] = recon
        mat_eval = evaluate_pbr_reconstruction(mat, recon, compute_ssim=compute_ssim)

        e0 = _grid_latent_error(g0_ref, g0_rec)
        e1 = _grid_latent_error(g1_ref, g1_rec)
        comb_mse = float(
            (e0["mse"] * g0_ref.size + e1["mse"] * g1_ref.size) / float(g0_ref.size + g1_ref.size)
        )
        comb_psnr = float("inf") if comb_mse <= 0.0 else float(10.0 * math.log10(1.0 / comb_mse))

        if stage == "rgba8":
            latent_prev_rgba8 = [g0_rec, g1_rec]

        astc_only_latent_mse = 0.0
        if stage.startswith("astc") and latent_prev_rgba8 is not None:
            a0 = _grid_latent_error(latent_prev_rgba8[0], g0_rec)["mse"]
            a1 = _grid_latent_error(latent_prev_rgba8[1], g1_rec)["mse"]
            astc_only_latent_mse = float(
                (a0 * g0_ref.size + a1 * g1_ref.size) / float(g0_ref.size + g1_ref.size)
            )

        ch_psnr = float(mat_eval["overall"]["channel_weighted_psnr"])
        if stage == "fp32":
            psnr_fp32 = ch_psnr
        if stage == "rgba8":
            psnr_rgba8 = ch_psnr

        delta_vs_fp32 = float(ch_psnr - psnr_fp32) if psnr_fp32 is not None else 0.0
        delta_vs_rgba8 = (
            float(ch_psnr - psnr_rgba8) if (psnr_rgba8 is not None and stage.startswith("astc")) else 0.0
        )

        # Compute mean SSIM across non-normal maps + RGB SSIM summary
        ssim_vals = [
            float(v["ssim"]) for v in mat_eval["per_map"].values() if "ssim" in v and math.isfinite(float(v["ssim"]))
        ]
        mean_ssim = float(np.mean(ssim_vals)) if ssim_vals else float("nan")
        albedo_m = mat_eval["per_map"].get("albedo", {})
        normal_m = mat_eval["per_map"].get("normal", {})
        rough_m = mat_eval["per_map"].get("roughness", {})
        ao_m = mat_eval["per_map"].get("ao", {})
        height_m = mat_eval["per_map"].get("height", {})

        rows.append(
            {
                "stage": stage,
                "stage_dir": pkg["dir"],
                "feature_payload_bytes": pkg["feature_payload_bytes"],
                "feature_container_bytes": pkg["feature_container_bytes"],
                "decoder_payload_bytes": pkg["decoder_payload_bytes"],
                "decoder_file_bytes": pkg["decoder_file_bytes"],
                "metadata_bytes": pkg["metadata_bytes"],
                "total_runtime_bytes": pkg["total_runtime_bytes"],
                "total_package_bytes": pkg["total_package_bytes"],
                "raw_uncompressed_bytes": pkg["raw_uncompressed_bytes"],
                "bpp_runtime": pkg["bpp_runtime"],
                "bpp_package": pkg["bpp_package"],
                "bpp_feature_only": pkg["bpp_feature_only"],
                "compression_ratio_runtime": pkg["compression_ratio_runtime"],
                "compression_ratio_package": pkg["compression_ratio_package"],
                "latent_mse": comb_mse,
                "latent_psnr": comb_psnr,
                "latent_grid0_mse": e0["mse"],
                "latent_grid0_mae": e0["mae"],
                "latent_grid0_max_abs": e0["max_abs"],
                "latent_grid1_mse": e1["mse"],
                "latent_grid1_mae": e1["mae"],
                "latent_grid1_max_abs": e1["max_abs"],
                "astc_only_latent_mse": astc_only_latent_mse,
                "total_mse": float(mat_eval["overall"]["total_mse"]),
                "channel_weighted_psnr": ch_psnr,
                "macro_map_psnr": float(mat_eval["overall"]["macro_map_psnr"]),
                "semantic_weighted_psnr": float(mat_eval["overall"]["semantic_weighted_psnr"]),
                "mean_ssim": mean_ssim,
                "albedo_psnr": float(albedo_m.get("psnr", float("nan"))),
                "albedo_ssim": float(albedo_m.get("ssim", float("nan"))),
                "normal_psnr": float(normal_m.get("psnr", float("nan"))),
                "normal_ang_mean_deg": float(normal_m.get("ang_mean_deg", float("nan"))),
                "normal_ang_p95_deg": float(normal_m.get("ang_p95_deg", float("nan"))),
                "roughness_psnr": float(rough_m.get("psnr", float("nan"))),
                "ao_psnr": float(ao_m.get("psnr", float("nan"))),
                "height_psnr": float(height_m.get("psnr", float("nan"))),
                "delta_psnr_vs_fp32": delta_vs_fp32,
                "delta_psnr_vs_rgba8": delta_vs_rgba8,
                "per_map_json": json.dumps(mat_eval["per_map"], ensure_ascii=False),
            }
        )
    return rows, recons
