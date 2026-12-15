"""EXP-009 Infrastructure: FNTC-G2-SCA model family, config and shared helpers.

Architecture:
  X_k = concat(G_{2k}, G_{2k+1}) in R^8
  T_{2k}   = W X_k + b_l           (even LOD: unit scale)
  T_{2k+1} = W (s odot X_k) + b_l  (odd LOD: shared channel attenuation s)
  Within group lambda=2k+t:   T = W [(1 + t(s-1)) odot X_k] + b_l
  Across group lambda=2k+1+t: T = W [(1-t)(s odot X_k) + t X_{k+1}] + b_l
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import yaml

from .exp008_infra import SharedMipFNTCModel
from .exp006_baseline import ASTCEncodeCache


@dataclass
class EXP009Config:
    raw: Dict[str, Any]
    pbr_root: Path
    output_dir: Path
    data_seed: int
    phase1_materials: List[str]
    core_materials: List[str]
    all_materials: List[str]
    seeds: List[int]
    astc_quality: str
    train_by_size: Dict[int, Dict[str, Any]]
    eval_protocol: Dict[str, Any]

    @classmethod
    def load(cls, config_path: Optional[Path | str] = None) -> "EXP009Config":
        return load_exp009_config(Path(config_path) if config_path is not None else None)


def ntc_lab_root() -> Path:
    return Path(__file__).resolve().parents[2]


def exp009_root(cfg: Optional[EXP009Config] = None) -> Path:
    base = cfg.output_dir if cfg is not None else (ntc_lab_root() / "runs")
    p = base / "exp009_shared_sca"
    p.mkdir(parents=True, exist_ok=True)
    return p


def exp009_reports_dir() -> Path:
    p = ntc_lab_root() / "reports" / "exp009"
    p.mkdir(parents=True, exist_ok=True)
    for sub in ("figures", "visualizations", "shader_reference", "astc_binaries", "deploy", "benchmark"):
        (p / sub).mkdir(parents=True, exist_ok=True)
    return p


def load_exp009_config(config_path: Optional[Path] = None) -> EXP009Config:
    root = ntc_lab_root()
    p = Path(config_path) if config_path is not None else (root / "configs" / "exp009_sca.yaml")
    raw = yaml.safe_load(p.read_text(encoding="utf-8"))
    tbs = {int(k): dict(v) for k, v in raw.get("train_by_size", {}).items()}
    eval_proto = dict(raw.get("eval_protocol", {}))
    return EXP009Config(
        raw=raw,
        pbr_root=(root / raw.get("pbr_root", "../datasets/pbr_exp003")).resolve(),
        output_dir=(root / raw.get("output_dir", "runs")).resolve(),
        data_seed=int(raw.get("data_seed", 0)),
        phase1_materials=list(raw.get("phase1_materials", [])),
        core_materials=list(raw.get("core_materials", [])),
        all_materials=list(raw.get("all_materials", [])),
        seeds=[int(s) for s in raw.get("seeds", [0, 1, 2])],
        astc_quality=str(raw.get("astc_quality", "medium")),
        train_by_size=tbs,
        eval_protocol=eval_proto,
    )


def get_astc_cache(cfg: Optional[EXP009Config] = None) -> ASTCEncodeCache:
    cdir = exp009_root(cfg) / "astc_cache"
    cdir.mkdir(parents=True, exist_ok=True)
    qual = cfg.astc_quality if cfg is not None else "medium"
    return ASTCEncodeCache(cdir, quality=qual)


VARIANT_SPECS: Dict[str, Dict[str, Any]] = {
    "V0_G2_Original": {"scale_kind": "none", "bias_kind": "shared", "max_scale": 1.0},
    "V1_G2_Bias": {"scale_kind": "none", "bias_kind": "per_lod", "max_scale": 1.0},
    "V2_G2_Scalar": {"scale_kind": "scalar", "bias_kind": "shared", "max_scale": 1.0},
    "V3_G2_SCA4": {"scale_kind": "sca4", "bias_kind": "shared", "max_scale": 1.0},
    "V4_G2_SCA8": {"scale_kind": "sca8", "bias_kind": "shared", "max_scale": 1.0},
    "V5_G2_SCA8_Bias": {"scale_kind": "sca8", "bias_kind": "per_lod", "max_scale": 1.0},
    "V6_G2_PerGroup8": {"scale_kind": "pergroup8", "bias_kind": "shared", "max_scale": 1.0},
    "V7_G2_Full": {"scale_kind": "pergroup8", "bias_kind": "per_lod", "max_scale": 1.0},
    "V8_G2_SharedGain": {"scale_kind": "sca8", "bias_kind": "shared", "max_scale": 2.0},
}


def make_random_uv(n: int, seed: int, device: str | torch.device = "cuda") -> torch.Tensor:
    g = torch.Generator(device=device).manual_seed(int(seed))
    return torch.rand((int(n), 2), generator=g, device=device, dtype=torch.float32)


def protocol_uv_seed(material_name: str, base_seed: int, tag: str = "test") -> int:
    import zlib
    h = zlib.crc32(f"{material_name}|{tag}|{int(base_seed)}".encode("utf-8"))
    return int(h % (2**31 - 1))


class SCAG2Model(SharedMipFNTCModel):
    """G2-grouped FNTC with shared channel attenuation (EXP-009)."""

    def __init__(
        self,
        height: int,
        width: int,
        out_channels: int,
        *,
        variant: str = "V4_G2_SCA8",
        boundary_mode: str = "clamp_last",
        quantize_bits: int = 8,
        qat_enable: bool = False,
        qat_warmup_frac: float = 0.1,
        qat_mult_start: float = 1.0,
        qat_mult_end: float = 0.25,
        init_scale: float = 0.05,
        seed: int = 0,
    ) -> None:
        if variant not in VARIANT_SPECS:
            raise ValueError(f"Unknown SCA variant {variant!r}; valid: {sorted(VARIANT_SPECS)}")
        super().__init__(
            height, width, out_channels,
            mode="G2_grouped",
            boundary_mode=boundary_mode,
            quantize_bits=quantize_bits,
            qat_enable=qat_enable,
            qat_warmup_frac=qat_warmup_frac,
            qat_mult_start=qat_mult_start,
            qat_mult_end=qat_mult_end,
            init_scale=init_scale,
            seed=seed,
        )
        self.variant = str(variant)
        self.variant_spec = dict(VARIANT_SPECS[variant])
        self.scale_kind = str(self.variant_spec["scale_kind"])
        self.bias_kind = str(self.variant_spec["bias_kind"])
        self.scale_max = float(self.variant_spec.get("max_scale", 1.0))
        self.num_groups = int((self.num_levels + 1) // 2)

        if self.bias_kind == "per_lod":
            self.b = None
            self.b_indep = nn.Parameter(torch.zeros((self.num_levels, self.out_channels), dtype=torch.float32))
        else:
            assert self.b is not None

        self.sca_raw: Optional[nn.Parameter]
        init_raw = -0.05 if self.scale_max <= 1.0 + 1e-6 else 0.0
        if self.scale_kind == "scalar":
            self.sca_raw = nn.Parameter(torch.full((1,), init_raw, dtype=torch.float32))
        elif self.scale_kind == "sca4":
            self.sca_raw = nn.Parameter(torch.full((4,), init_raw, dtype=torch.float32))
        elif self.scale_kind == "sca8":
            self.sca_raw = nn.Parameter(torch.full((8,), init_raw, dtype=torch.float32))
        elif self.scale_kind == "pergroup8":
            self.sca_raw = nn.Parameter(torch.full((self.num_groups, 8), init_raw, dtype=torch.float32))
        else:
            self.sca_raw = None

    def _scale_from_raw(self, raw: torch.Tensor) -> torch.Tensor:
        return torch.clamp(1.0 + raw, 0.0, float(self.scale_max))

    def get_sca_vector(self, lod_int: int) -> torch.Tensor:
        dev = self.grids[0].device
        ones = torch.ones(8, device=dev, dtype=torch.float32)
        l = max(0, min(int(lod_int), self.max_mip))
        if self.sca_raw is None or (l % 2 == 0):
            return ones
        if self.scale_kind == "scalar":
            s = self._scale_from_raw(self.sca_raw.view(())).reshape(1).expand(4)
            return torch.cat([s, ones[4:]], dim=0)
        if self.scale_kind == "sca4":
            s = self._scale_from_raw(self.sca_raw)
            return torch.cat([s, ones[4:]], dim=0)
        if self.scale_kind == "sca8":
            return self._scale_from_raw(self.sca_raw)
        if self.scale_kind == "pergroup8":
            k = min(l // 2, self.num_groups - 1)
            return self._scale_from_raw(self.sca_raw[k])
        return ones

    def _bias_for_lod(self, lod_int: int) -> torch.Tensor:
        if self.b is not None:
            return self.b
        assert self.b_indep is not None
        return self.b_indep[lod_int]

    def _bias_interp(self, l0: int, l1: int, t: Any) -> torch.Tensor:
        if self.b is not None:
            return self.b
        assert self.b_indep is not None
        return (1.0 - t) * self.b_indep[l0] + t * self.b_indep[l1]

    def decode_integer_lod_raw(
        self,
        uv: torch.Tensor,
        lod_int: int,
        *,
        eff_grids: Optional[Sequence[torch.Tensor]] = None,
        eff_aux: Optional[Sequence[torch.Tensor]] = None,
    ) -> torch.Tensor:
        if eff_grids is None:
            eff_grids = self._effective_grids()
        l = max(0, min(int(lod_int), self.max_mip))
        idxs = self.branch_indices(l)
        f0 = self._sample_phys_mip(eff_grids, idxs[0], uv, 0)
        f1 = self._sample_phys_mip(eff_grids, idxs[1], uv, 1)
        if (l % 2 == 1) and (self.sca_raw is not None):
            sv = self.get_sca_vector(l)
            f0 = f0 * sv[:4].unsqueeze(0)
            f1 = f1 * sv[4:].unsqueeze(0)
        z = torch.cat([f0, f1], dim=-1)
        assert self.W is not None
        return F.linear(z, self.W, self._bias_for_lod(l))

    def _decode_continuous_scalar(
        self,
        uv: torch.Tensor,
        l0: int,
        l1: int,
        t: float,
        eff_grids: Sequence[torch.Tensor],
    ) -> torch.Tensor:
        assert self.W is not None
        if l0 % 2 == 0:
            g = (l0 // 2) * 2
            f0 = self._sample_phys_mip(eff_grids, g, uv, 0)
            f1 = self._sample_phys_mip(eff_grids, g + 1, uv, 1)
            if self.sca_raw is not None:
                s_odd = self.get_sca_vector(l0 + 1)
                sc = 1.0 + float(t) * (s_odd - 1.0)
                f0 = f0 * sc[:4].unsqueeze(0)
                f1 = f1 * sc[4:].unsqueeze(0)
            bias = self._bias_interp(l0, l1, float(t))
            return F.linear(torch.cat([f0, f1], dim=-1), self.W, bias)
        g = (l0 // 2) * 2
        s_odd = self.get_sca_vector(l0) if self.sca_raw is not None else torch.ones(8, device=uv.device)
        f0_k = self._sample_phys_mip(eff_grids, g, uv, 0) * s_odd[:4].unsqueeze(0)
        f1_k = self._sample_phys_mip(eff_grids, g + 1, uv, 1) * s_odd[4:].unsqueeze(0)
        f0_n = self._sample_phys_mip(eff_grids, g + 2, uv, 0)
        f1_n = self._sample_phys_mip(eff_grids, g + 3, uv, 1)
        w0 = 1.0 - float(t)
        f0 = w0 * f0_k + float(t) * f0_n
        f1 = w0 * f1_k + float(t) * f1_n
        bias = self._bias_interp(l0, l1, float(t))
        return F.linear(torch.cat([f0, f1], dim=-1), self.W, bias)

    def _decode_continuous_vec(
        self,
        uv: torch.Tensor,
        l0: int,
        l1: int,
        t: torch.Tensor,
        eff_grids: Sequence[torch.Tensor],
    ) -> torch.Tensor:
        assert self.W is not None
        t_col = t.view(-1, 1).to(dtype=torch.float32)
        if l0 % 2 == 0:
            g = (l0 // 2) * 2
            f0 = self._sample_phys_mip(eff_grids, g, uv, 0)
            f1 = self._sample_phys_mip(eff_grids, g + 1, uv, 1)
            if self.sca_raw is not None:
                s_odd = self.get_sca_vector(l0 + 1)
                sc = 1.0 + t_col * (s_odd.unsqueeze(0) - 1.0)
                f0 = f0 * sc[:, :4]
                f1 = f1 * sc[:, 4:]
            bias = self._bias_interp(l0, l1, t_col)
            return F.linear(torch.cat([f0, f1], dim=-1), self.W, bias)
        g = (l0 // 2) * 2
        s_odd = self.get_sca_vector(l0) if self.sca_raw is not None else torch.ones(8, device=uv.device)
        f0_k = self._sample_phys_mip(eff_grids, g, uv, 0) * s_odd[:4].unsqueeze(0)
        f1_k = self._sample_phys_mip(eff_grids, g + 1, uv, 1) * s_odd[4:].unsqueeze(0)
        f0_n = self._sample_phys_mip(eff_grids, g + 2, uv, 0)
        f1_n = self._sample_phys_mip(eff_grids, g + 3, uv, 1)
        w0 = 1.0 - t_col
        f0 = w0 * f0_k + t_col * f0_n
        f1 = w0 * f1_k + t_col * f1_n
        bias = self._bias_interp(l0, l1, t_col)
        return F.linear(torch.cat([f0, f1], dim=-1), self.W, bias)

    def decode_continuous_lod_raw(
        self,
        uv: torch.Tensor,
        lod: float | torch.Tensor,
        *,
        use_merged_fast_path: bool = True,
        eff_grids: Optional[Sequence[torch.Tensor]] = None,
        eff_aux: Optional[Sequence[torch.Tensor]] = None,
    ) -> torch.Tensor:
        if eff_grids is None:
            eff_grids = self._effective_grids()
        if isinstance(lod, (int, float)):
            lf = max(0.0, min(float(lod), float(self.max_mip)))
            l0 = int(math.floor(lf))
            l1 = min(l0 + 1, self.max_mip)
            t = lf - float(l0)
            if t <= 1e-7 or l0 == l1:
                return self.decode_integer_lod_raw(uv, l0, eff_grids=eff_grids)
            return self._decode_continuous_scalar(uv, l0, l1, t, eff_grids)
        lod_c = torch.clamp(lod, 0.0, float(self.max_mip))
        l0_t = torch.floor(lod_c).long()
        out = torch.empty((uv.shape[0], self.out_channels), device=uv.device, dtype=torch.float32)
        for l0 in range(self.num_levels):
            mask = l0_t == l0
            if not mask.any():
                continue
            uv_m = uv[mask]
            t_m = lod_c[mask] - float(l0)
            l1 = min(l0 + 1, self.max_mip)
            if l0 == l1 or float(t_m.max().item()) <= 1e-7:
                out[mask] = self.decode_integer_lod_raw(uv_m, l0, eff_grids=eff_grids)
            else:
                out[mask] = self._decode_continuous_vec(uv_m, l0, l1, t_m, eff_grids)
        return out

    def effective_jacobian_for_lod_mip(self, lod_int: int, mip_idx: int) -> Optional[torch.Tensor]:
        assert self.W is not None
        l = max(0, min(int(lod_int), self.max_mip))
        idxs = self.branch_indices(l)
        scale = self.get_sca_vector(l) if (l % 2 == 1 and self.sca_raw is not None) else torch.ones(8, device=self.W.device)
        J: Optional[torch.Tensor] = None
        for bi, raw_idx in enumerate(idxs):
            if raw_idx > self.max_mip:
                if self.boundary_mode == "zero":
                    continue
                eff_idx = self.max_mip
            else:
                eff_idx = raw_idx
            if eff_idx != mip_idx:
                continue
            W_sub = self.W[:, 4 * bi : 4 * (bi + 1)] * scale[4 * bi : 4 * (bi + 1)].view(1, 4)
            J = W_sub if J is None else (J + W_sub)
        return J

    def decoder_param_count(self) -> int:
        cnt = 0
        for name, p in self.named_parameters():
            if name.startswith("grids.") or name.startswith("aux_grids."):
                continue
            cnt += int(p.numel())
        return cnt

    def runtime_complexity_stats(self) -> Dict[str, Any]:
        c = self.out_channels
        extra = 0
        if self.scale_kind == "scalar":
            extra = 1
        elif self.scale_kind == "sca4":
            extra = 4
        elif self.scale_kind in ("sca8", "pergroup8"):
            extra = 8
        return {
            "mode": self.variant,
            "decoder_params": self.decoder_param_count(),
            "decoder_bytes_fp16": self.decoder_param_count() * 2,
            "decoder_macs_per_texel": 8 * c,
            "extra_mod_ops_per_texel": extra,
            "extra_scale_mad_per_texel": extra,
            "int_lod_bilinear_fetches": 2,
            "cont_lod_bilinear_fetches": 2,
            "cont_lod_cross_group_fetches": 4,
        }

    @torch.no_grad()
    def export_scale_values(self) -> Dict[str, Any]:
        out: Dict[str, Any] = {"variant": self.variant, "scale_kind": self.scale_kind, "bias_kind": self.bias_kind}
        if self.sca_raw is not None:
            vals = self._scale_from_raw(self.sca_raw).detach().cpu().numpy()
            out["scale_values"] = vals.tolist()
            out["scale_min"] = float(vals.min())
            out["scale_max"] = float(vals.max())
            out["scale_mean"] = float(vals.mean())
            out["scale_std"] = float(vals.std())
        else:
            out["scale_values"] = [1.0] * 8
            out["scale_min"] = 1.0
            out["scale_max"] = 1.0
            out["scale_mean"] = 1.0
            out["scale_std"] = 0.0
        return out

    def export_deployment_params(self) -> Dict[str, np.ndarray]:
        params: Dict[str, np.ndarray] = {
            "W": self.W.detach().cpu().numpy().astype(np.float16),
            "meta_variant": np.array([self.variant]),
            "meta_scale_kind": np.array([self.scale_kind]),
            "meta_bias_kind": np.array([self.bias_kind]),
        }
        if self.b is not None:
            params["b"] = self.b.detach().cpu().numpy().astype(np.float16)
        else:
            assert self.b_indep is not None
            params["b_per_lod"] = self.b_indep.detach().cpu().numpy().astype(np.float16)
        if self.sca_raw is not None:
            params["scale"] = self._scale_from_raw(self.sca_raw).detach().cpu().numpy().astype(np.float16)
        return params
