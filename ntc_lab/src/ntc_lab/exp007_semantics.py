"""EXP-007 Task 4: Material Semantic Dimensionality Reduction (S0-S4)."""

from __future__ import annotations

import copy
import json
import math
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from .codecs.astc_aware import (
    apply_latent_basis_transform,
    decode_grids_with_decoder,
    fine_tune_decoder_post_astc,
)
from .codecs.astc_codec import OfficialASTCCodec
from .data.pbr import MaterialSet, linear_to_srgb, load_pbr_material, srgb_to_linear
from .exp006_alternating import run_alternating_astc_decoder_opt
from .exp006_baseline import ASTCEncodeCache, compute_unified_byte_accounting, evaluate_pbr_all_psnrs
from .exp007_baseline import EXP007Config, exp007_reports_dir, exp007_root
from .fntc_train import compute_fntc_loss_weights
from .models.fntc import (
    DEFAULT_QUANT_SPEC,
    FNTCDecoder,
    FNTCModel,
    _export_decoder_npz,
    enforce_wrap_boundary_inplace,
    feature_to_uint8_np,
    make_texel_center_uvs,
    qat_noise_multiplier,
    quantize_feature_ste,
    sample_bilinear_repeat,
    uint8_to_feature_np,
)


# --------------------------------------------------------------------------------------
# 1. Dataset Semantic Audit (Upper-Hemisphere Normals, Constant Maps, Color Correlations)
# --------------------------------------------------------------------------------------

def audit_dataset_semantics(cfg: EXP007Config, *, size: int = 512, skip_existing: bool = True) -> Dict[str, Any]:
    """Audit all 6 core + 3 unseen materials for `nz >= 0`, constant channels, and Albedo PCA/YCoCg compaction."""
    rep_dir = exp007_reports_dir()
    out_csv = rep_dir / "task4_dataset_semantic_audit.csv"
    if skip_existing and out_csv.exists():
        return {"audit_csv": str(out_csv)}

    pbr_root = Path(cfg.pbr_root)
    rows: List[Dict[str, Any]] = []
    for grp, mlist in (("core", cfg.all_materials), ("unseen", cfg.unseen_materials)):
        for mn in mlist:
            mat = load_pbr_material(mn, size=size, pbr_root=pbr_root, seed=cfg.data_seed)
            t = mat.tensor  # [H, W, C] in [0,1]
            info: Dict[str, Any] = {
                "group": grp, "material": mn, "size": size, "num_channels": mat.num_channels,
                "maps": ",".join(m.name for m in mat.maps),
            }
            const_maps: List[str] = []
            for m in mat.maps:
                sl = t[..., m.start_ch : m.start_ch + m.num_ch]
                std_m = float(np.std(sl))
                rng_m = float(np.max(sl) - np.min(sl))
                info[f"{m.name}_std"] = std_m
                info[f"{m.name}_range"] = rng_m
                if m.name == "normal" and m.num_ch == 3:
                    vec = sl * 2.0 - 1.0
                    nrm = np.linalg.norm(vec, axis=-1, keepdims=True)
                    vec_u = vec / np.maximum(nrm, 1e-8)
                    nz = vec_u[..., 2]
                    slope_mask = nz < 0.7
                    info["normal_nz_min"] = float(np.min(nz))
                    info["normal_nz_neg_frac"] = float(np.mean(nz < 0.0))
                    info["normal_high_slope_frac"] = float(np.mean(slope_mask))
                    info["normal_unit_len_mean"] = float(np.mean(nrm))
                elif m.name == "albedo" and m.num_ch == 3:
                    flat_a = sl.reshape(-1, 3).astype(np.float64)
                    cov = np.cov(flat_a, rowvar=False)
                    evals = np.sort(np.linalg.eigvalsh(cov))[::-1]
                    tot = max(float(np.sum(evals)), 1e-12)
                    info["albedo_pca1_var_ratio"] = float(evals[0] / tot)
                    info["albedo_pca2_var_ratio"] = float((evals[0] + evals[1]) / tot)
                else:
                    if std_m < 0.01 or rng_m < 0.04:
                        const_maps.append(m.name)
            info["near_constant_maps"] = ",".join(const_maps) if const_maps else "none"
            info["num_near_constant"] = len(const_maps)
            rows.append(info)

    df = pd.DataFrame(rows)
    df.to_csv(out_csv, index=False)
    print(f"[task4 audit] Audited {len(df)} materials; min nz across all = {df['normal_nz_min'].min():.4f}, max neg frac = {df['normal_nz_neg_frac'].max():.6f}", flush=True)
    return {"audit_csv": str(out_csv)}


# --------------------------------------------------------------------------------------
# 2. Exact Differentiable Semantic Encoders / Decoders (S1 Normal, S2 Color, S4 Const)
# --------------------------------------------------------------------------------------

def _encode_octahedral_np(n_xyz: np.ndarray) -> np.ndarray:
    """Unit normal `[..., 3]` in `[-1, 1]` -> octahedral `[..., 2]` stored in `[0, 1]`."""
    l1 = np.sum(np.abs(n_xyz), axis=-1, keepdims=True)
    p = n_xyz[..., :2] / np.maximum(l1, 1e-8)
    neg = n_xyz[..., 2:3] < 0.0
    sign_xy = np.where(p >= 0.0, 1.0, -1.0)
    wrapped = (1.0 - np.abs(p[..., ::-1])) * sign_xy
    oct2 = np.where(neg, wrapped, p)
    return np.clip(0.5 * (oct2 + 1.0), 0.0, 1.0).astype(np.float32)


def _decode_octahedral_torch(oct01: torch.Tensor) -> torch.Tensor:
    """Octahedral `[..., 2]` in `[0, 1]` -> unit normal `[..., 3]` in `[0, 1]`."""
    ox = oct01[..., 0] * 2.0 - 1.0
    oy = oct01[..., 1] * 2.0 - 1.0
    nz = 1.0 - torch.abs(ox) - torch.abs(oy)
    # Soft branch for lower hemisphere (only activates when nz < 0)
    neg = (nz < 0.0).to(oct01.dtype)
    sx = torch.where(ox >= 0.0, torch.ones_like(ox), -torch.ones_like(ox))
    sy = torch.where(oy >= 0.0, torch.ones_like(oy), -torch.ones_like(oy))
    wx = (1.0 - torch.abs(oy)) * sx
    wy = (1.0 - torch.abs(ox)) * sy
    nx = ox * (1.0 - neg) + wx * neg
    ny = oy * (1.0 - neg) + wy * neg
    vec = torch.stack([nx, ny, nz], dim=-1)
    vec = vec / torch.linalg.norm(vec, dim=-1, keepdim=True).clamp_min(1e-8)
    return 0.5 * (vec + 1.0)


def _decode_xy_hemisphere_torch(xy01: torch.Tensor) -> torch.Tensor:
    """2D XY `[..., 2]` in `[0, 1]` -> unit disk clamp -> `nz = sqrt(max(0, 1 - nx^2 - ny^2))` -> `[0, 1]`."""
    nxy = xy01 * 2.0 - 1.0
    r2 = torch.sum(nxy * nxy, dim=-1, keepdim=True)
    # Safe projection onto unit disk when predicted (nx, ny) exceeds circle
    over = r2 > 1.0
    scale = torch.where(over, torch.rsqrt(r2.clamp_min(1e-8)), torch.ones_like(r2))
    nxy_safe = nxy * scale
    nz = torch.sqrt(torch.clamp(1.0 - torch.sum(nxy_safe * nxy_safe, dim=-1, keepdim=True), min=0.0) + 1e-8)
    vec = torch.cat([nxy_safe, nz], dim=-1)
    return 0.5 * (vec + 1.0)


# YCoCg linear matrices for [0,1] RGB <-> [Y, Co+0.5, Cg+0.5]
_RGB_TO_YCOCG = np.array([
    [0.25,  0.50,  0.25],
    [0.50,  0.00, -0.50],
    [-0.25, 0.50, -0.25],
], dtype=np.float32)

_YCOCG_TO_RGB = np.array([
    [1.0,  1.0, -1.0],
    [1.0,  0.0,  1.0],
    [1.0, -1.0, -1.0],
], dtype=np.float32)


class SemanticFNTCModel(nn.Module):
    """FNTC model supporting semantic targets (`S1_XY`, `S1_Oct`, `S2_Lin`, `S2_YCoCg`, `S2_PCA`, `S4_Const`, 1-tex vs 2-tex)."""

    def __init__(
        self,
        mat: MaterialSet,
        *,
        res0: Tuple[int, int],
        res1: Optional[Tuple[int, int]] = None,  # None => 1-texture 4D latent!
        normal_mode: str = "xyz",   # xyz | xy | oct
        color_mode: str = "srgb",   # srgb | linear | ycocg | pca
        const_channels: Optional[Dict[int, float]] = None,
        seed: int = 0,
    ) -> None:
        super().__init__()
        self.height = mat.height
        self.width = mat.width
        self.full_out_channels = mat.num_channels
        self.normal_mode = str(normal_mode)
        self.color_mode = str(color_mode)
        self.single_tex = res1 is None
        self.latent_dim = 4 if self.single_tex else 8
        self.quant_spec = DEFAULT_QUANT_SPEC
        self.qat_enable = True
        self.current_iter = 0
        self.max_iter = 1

        # Map slices cleanly
        self.albedo_slice = (mat.map_by_name("albedo").start_ch, mat.map_by_name("albedo").start_ch + 3) if mat.has_map("albedo") else None
        self.normal_slice = (mat.map_by_name("normal").start_ch, mat.map_by_name("normal").start_ch + 3) if mat.has_map("normal") else None
        self.const_channels = dict(const_channels or {})

        # Precompute color transform matrices if PCA/YCoCg
        if self.albedo_slice is not None and self.color_mode == "pca":
            a0, a1 = self.albedo_slice
            alb_flat = mat.tensor[..., a0:a1].reshape(-1, 3).astype(np.float64)
            mu = alb_flat.mean(axis=0).astype(np.float32)
            cov = np.cov(alb_flat - mu[None, :], rowvar=False)
            evals, evecs = np.linalg.eigh(cov)
            order = np.argsort(evals)[::-1]
            P = evecs[:, order].T.astype(np.float32)  # [3, 3] rows = PCs
            self.register_buffer("color_mu", torch.from_numpy(mu))
            self.register_buffer("color_fwd", torch.from_numpy(P))
            self.register_buffer("color_inv", torch.from_numpy(P.T.copy()))
        elif self.albedo_slice is not None and self.color_mode == "ycocg":
            self.register_buffer("color_mu", torch.zeros(3, dtype=torch.float32))
            self.register_buffer("color_fwd", torch.from_numpy(_RGB_TO_YCOCG))
            self.register_buffer("color_inv", torch.from_numpy(_YCOCG_TO_RGB))
        else:
            self.register_buffer("color_mu", torch.zeros(3, dtype=torch.float32))
            self.register_buffer("color_fwd", torch.eye(3, dtype=torch.float32))
            self.register_buffer("color_inv", torch.eye(3, dtype=torch.float32))

        # Determine active decoder output indices
        # Channels: 0..C-1; if normal_mode in ("xy","oct"), normal third channel dropped;
        # if ch in const_channels, dropped!
        drop_set = set(self.const_channels.keys())
        if self.normal_slice is not None and self.normal_mode in ("xy", "oct"):
            drop_set.add(self.normal_slice[0] + 2)
        self.active_channels: List[int] = [c for c in range(self.full_out_channels) if c not in drop_set]
        self.dec_out_dim = len(self.active_channels)

        gen = torch.Generator().manual_seed(int(seed))
        grids = [nn.Parameter((torch.rand(res0[0], res0[1], 4, generator=gen) * 2.0 - 1.0) * 0.05)]
        if res1 is not None:
            grids.append(nn.Parameter((torch.rand(res1[0], res1[1], 4, generator=gen) * 2.0 - 1.0) * 0.05))
        self.grids = nn.ParameterList(grids)

        # Pure Affine Decoder (zero scalar ops!) initialized around mid-range [0.5] to avoid dead [0,1] clamp boundaries
        self.decoder = FNTCDecoder(in_dim=self.latent_dim, out_dim=self.dec_out_dim, activation="affine", seed=seed)
        with torch.no_grad():
            self.decoder.linear.bias.fill_(0.5)
            if self.albedo_slice is not None and self.color_mode == "linear":
                a0 = self.albedo_slice[0]
                idx_m = {ch: i for i, ch in enumerate(self.active_channels)}
                for k in range(3):
                    if (a0 + k) in idx_m:
                        self.decoder.linear.bias[idx_m[a0 + k]] = 0.25

    def extra_runtime_ops_and_meta(self) -> Dict[str, Any]:
        """Exact shader ALU + metadata bytes accounting for each semantic mode."""
        d_stats = self.decoder.complexity_stats()
        extra_ops = 0
        # S1 extra ALU ops per pixel
        if self.normal_mode == "xy":
            extra_ops += 5  # 2 muls + 1 add + 1 sub + 1 sqrt (+ clamp)
        elif self.normal_mode == "oct":
            extra_ops += 12  # abs/sign/oct fold + normalize
        if self.color_mode == "linear":
            extra_ops += 9  # linear->srgb display transfer (or 0 if rendering directly in linear lighting!)
        # Note: YCoCg and PCA linear transforms CAN be folded directly into Affine W[:, :], b[:] => 0 extra ops!
        meta_bytes = 2 + 2 * len(self.const_channels)  # 2-byte mask + FP16 scalar per eliminated constant channel
        return {
            **d_stats,
            "decoder_extra_scalar_ops": int(extra_ops),
            "decoder_total_ops": int(2 * d_stats["decoder_macs_per_texel"] + d_stats["decoder_bias_adds_per_texel"] + extra_ops),
            "metadata_bytes": int(meta_bytes),
            "texture_fetches": 1 if self.single_tex else 2,
        }

    def fold_color_transform_into_affine(self) -> None:
        """Exact lossless absorption of YCoCg/PCA inverse matrix into `AffineDecoder` weights -> 0 shader ops!"""
        if self.color_mode not in ("ycocg", "pca") or self.albedo_slice is None:
            return
        a0 = self.albedo_slice[0]
        idx_map = {ch: i for i, ch in enumerate(self.active_channels)}
        if not all((a0 + k) in idx_map for k in range(3)):
            return
        rows = [idx_map[a0 + k] for k in range(3)]
        M = self.color_inv.detach().cpu()  # [3, 3]
        mu = self.color_mu.detach().cpu()
        with torch.no_grad():
            W_sub = self.decoder.linear.weight[rows, :].clone()  # [3, in_dim]
            b_sub = self.decoder.linear.bias[rows].clone()       # [3]
            if self.color_mode == "ycocg":
                # Co, Cg were shifted by +0.5 during training: y = M @ (raw - [0, 0.5, 0.5])
                shift = torch.tensor([0.0, 0.5, 0.5], dtype=b_sub.dtype)
                W_new = M @ W_sub
                b_new = M @ (b_sub - shift)
            else:
                # y = P^T @ (raw - 0.5) + mu
                shift = torch.tensor([0.5, 0.5, 0.5], dtype=b_sub.dtype)
                W_new = M @ W_sub
                b_new = M @ (b_sub - shift) + mu
            self.decoder.linear.weight[rows, :] = W_new
            self.decoder.linear.bias[rows] = b_new
        self.color_mode = "srgb"  # Now identical to direct sRGB output with zero extra ALU!

    def reconstruct_material_from_raw(self, raw_active: torch.Tensor) -> torch.Tensor:
        """Assemble full `[N, C_full]` sRGB/normalized material tensor from decoder's active outputs."""
        n = raw_active.shape[0]
        dev = raw_active.device
        dtype = raw_active.dtype
        out_cols: List[torch.Tensor] = [torch.empty(0, device=dev)] * self.full_out_channels
        idx_map = {ch: i for i, ch in enumerate(self.active_channels)}

        for ch in range(self.full_out_channels):
            if ch in self.const_channels:
                out_cols[ch] = torch.full((n,), float(self.const_channels[ch]), device=dev, dtype=dtype)
            elif ch in idx_map:
                out_cols[ch] = raw_active[:, idx_map[ch]]

        # Albedo semantic reconstruction
        if self.albedo_slice is not None:
            a0 = self.albedo_slice[0]
            alb_raw = torch.stack([out_cols[a0], out_cols[a0 + 1], out_cols[a0 + 2]], dim=-1)
            if self.color_mode == "linear":
                # Keep gradient alive below 0.0031308 so dark texels never hit dead-clamp zero grad
                alb_lin_safe = alb_raw.clamp_min(0.0031308)
                alb_srgb = torch.where(
                    alb_raw <= 0.0031308,
                    alb_raw * 12.92,
                    1.055 * torch.pow(alb_lin_safe, 1.0 / 2.4) - 0.055,
                )
            elif self.color_mode == "ycocg":
                shift = alb_raw.new_tensor([0.0, 0.5, 0.5])
                alb_srgb = torch.matmul(alb_raw - shift, self.color_inv.t())
            elif self.color_mode == "pca":
                shift = alb_raw.new_tensor([0.5, 0.5, 0.5])
                alb_srgb = torch.matmul(alb_raw - shift, self.color_inv.t()) + self.color_mu
            else:
                alb_srgb = alb_raw
            for k in range(3):
                out_cols[a0 + k] = alb_srgb[:, k]

        # Normal semantic reconstruction (STE clamp prevents dead 0/1 gradient lock on narrow decoders)
        def _ste01(x: torch.Tensor) -> torch.Tensor:
            xc = x.clamp(0.0, 1.0)
            return x + (xc - x).detach() if self.training else xc

        if self.normal_slice is not None:
            n0 = self.normal_slice[0]
            if self.normal_mode == "xy":
                n_xy = _ste01(torch.stack([out_cols[n0], out_cols[n0 + 1]], dim=-1))
                n_xyz = _decode_xy_hemisphere_torch(n_xy)
                for k in range(3):
                    out_cols[n0 + k] = n_xyz[:, k]
            elif self.normal_mode == "oct":
                n_oct = _ste01(torch.stack([out_cols[n0], out_cols[n0 + 1]], dim=-1))
                n_xyz = _decode_octahedral_torch(n_oct)
                for k in range(3):
                    out_cols[n0 + k] = n_xyz[:, k]

        full = torch.stack(out_cols, dim=-1)
        b = full.clamp(0.0, 1.0)
        return full + (b - full).detach() if self.training else b

    def _effective_grids(self) -> List[torch.Tensor]:
        if not (self.qat_enable and self.training):
            return list(self.grids)
        step = self.quant_spec.step
        mult = qat_noise_multiplier(self.current_iter, self.max_iter, schedule="cosine", warmup_frac=0.1, mult_start=1.0, mult_end=0.25)
        out = []
        for g in self.grids:
            noisy = g + (torch.rand_like(g) - 0.5) * (step * mult) if mult > 0 else g
            out.append(quantize_feature_ste(noisy, self.quant_spec))
        return out

    def forward(self, uv: torch.Tensor) -> torch.Tensor:
        gs = self._effective_grids()
        use_gs = gs[0].is_cuda
        feats = [sample_bilinear_repeat(g, uv, use_grid_sample=use_gs) for g in gs]
        z = torch.cat(feats, dim=-1) if len(feats) > 1 else feats[0]
        raw_active = self.decoder(z)
        return self.reconstruct_material_from_raw(raw_active)

    @torch.no_grad()
    def post_step_clamp(self, step_idx: int) -> None:
        for g in self.grids:
            g.clamp_(self.quant_spec.quant_min, self.quant_spec.quant_max)
            if step_idx % 16 == 0:
                enforce_wrap_boundary_inplace(g, strength=1.0)


def _train_semantic_model(
    model: SemanticFNTCModel,
    mat: MaterialSet,
    *,
    steps: int = 2500,
    samples_per_step: int = 16384,
    reg_weight: float = 0.05,
    reg_block: str = "6x6",
    property_loss_mode: str = "standard",  # standard | specular_weighted
    seed: int = 0,
    device: str = "cuda",
) -> Tuple[SemanticFNTCModel, float]:
    """Train `SemanticFNTCModel` with endpoint_fit reg & optional S3 property-specific loss."""
    from .codecs.astc_aware import compute_feature_regularization_loss

    dev = torch.device(device if (device == "cuda" and torch.cuda.is_available()) else "cpu")
    torch.manual_seed(int(seed))
    model = model.to(dev).train()
    model.max_iter = steps
    h, w, c_out = mat.height, mat.width, mat.num_channels
    gt_all = torch.from_numpy(mat.tensor.astype(np.float32)).to(dev).reshape(h * w, c_out)
    uv_all = make_texel_center_uvs(h, w, device=dev)
    loss_w = compute_fntc_loss_weights(mat).to(dev).view(1, c_out)

    # S3: boost Roughness & Metalness sensitivity in low-roughness specular regions
    if property_loss_mode == "specular_weighted":
        pw = torch.ones((h * w, c_out), dtype=torch.float32, device=dev) * loss_w
        if mat.has_map("roughness"):
            rm = mat.map_by_name("roughness")
            r_vals = gt_all[:, rm.start_ch]
            # Glossy pixels (low roughness) exhibit much steeper BRDF sensitivity d(GGX)/d(r)
            pw[:, rm.start_ch] *= (1.0 + 1.5 * torch.clamp(1.0 - r_vals, 0.0, 1.0))
        if mat.has_map("metalness"):
            mm = mat.map_by_name("metalness")
            pw[:, mm.start_ch] *= 1.35
    else:
        pw = None

    params = [{"params": model.grids.parameters(), "lr": 0.008}, {"params": model.decoder.parameters(), "lr": 0.005}]
    opt = torch.optim.Adam(params)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=0.0004)
    bx, by = [int(x) for x in reg_block.lower().split("x")]

    t0 = time.perf_counter()
    for step in range(steps):
        model.current_iter = step
        opt.zero_grad(set_to_none=True)
        idx = torch.randint(0, h * w, (samples_per_step,), device=dev) if h * w > samples_per_step else slice(None)
        uv = uv_all[idx]
        tgt = gt_all[idx]
        pred = model(uv)
        w_cur = pw[idx] if pw is not None else loss_w
        loss = torch.mean(((pred - tgt) ** 2) * w_cur)
        if reg_weight > 0.0:
            reg = compute_feature_regularization_loss(list(model.grids), reg_type="endpoint_fit", block_size=(bx, by))
            loss = loss + reg_weight * reg
        loss.backward()
        opt.step()
        sch.step()
        model.post_step_clamp(step)
    train_s = float(time.perf_counter() - t0)
    return model.cpu().eval(), train_s


def _encode_eval_semantic_astc(
    model: SemanticFNTCModel,
    mat: MaterialSet,
    out_dir: Path,
    *,
    block0: str,
    block1: Optional[str],
    codec: OfficialASTCCodec,
    cache: ASTCEncodeCache,
    device: str = "cuda",
) -> Dict[str, Any]:
    """Encode 1-tex or 2-tex semantic model to legal ASTC, fine-tune decoder bias/weights, and evaluate."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    dev = torch.device(device if (device == "cuda" and torch.cuda.is_available()) else "cpu")

    # Absorb linear color transforms into AffineDecoder before ASTC export if applicable!
    model = copy.deepcopy(model)
    model.fold_color_transform_into_affine()

    g0 = model.grids[0].detach().numpy()
    if model.single_tex:
        # 1-texture ASTC encode + quick affine fine-tuning in semantic output space
        g0_a, raw0, _ = cache.encode_and_decode(g0, block=block0, astc_codec=codec)
        p0 = out_dir / "grid0.astc"
        p0.write_bytes(raw0)

        # Fine-tune decoder directly in semantic reconstruction space
        dec_ft = copy.deepcopy(model.decoder).to(dev).train()
        uv_all = make_texel_center_uvs(mat.height, mat.width, device=dev)
        with torch.no_grad():
            t_g0 = torch.from_numpy(g0_a).to(dev)
            z0 = t_g0.reshape(-1, 4) if (g0_a.shape[0] == mat.height and g0_a.shape[1] == mat.width) else sample_bilinear_repeat(t_g0, uv_all)
        gt_all = torch.from_numpy(mat.tensor.astype(np.float32)).to(dev).reshape(-1, mat.num_channels)
        lw = compute_fntc_loss_weights(mat).to(dev).view(1, mat.num_channels)

        wrap_mod = copy.deepcopy(model).to(dev)
        wrap_mod.decoder = dec_ft
        wrap_mod.train()
        opt = torch.optim.Adam(wrap_mod.decoder.parameters(), lr=0.005)
        for _ in range(400):
            opt.zero_grad(set_to_none=True)
            out_m = wrap_mod.reconstruct_material_from_raw(wrap_mod.decoder(z0))
            loss = torch.mean(((out_m - gt_all) ** 2) * lw)
            loss.backward()
            opt.step()
        wrap_mod.eval()
        with torch.no_grad():
            rec = wrap_mod.reconstruct_material_from_raw(wrap_mod.decoder(z0)).reshape(mat.height, mat.width, mat.num_channels).cpu().numpy()

        dec_path = out_dir / "decoder.npz"
        dec_b = _export_decoder_npz(wrap_mod.decoder, dec_path)
        ev = evaluate_pbr_all_psnrs(mat, rec, compute_ssim=True, with_render=True)
        # Single-texture byte accounting
        ex_ops = wrap_mod.extra_runtime_ops_and_meta()
        feat_pay = len(raw0) - 16
        pkg_b = len(raw0) + dec_b + ex_ops["metadata_bytes"]
        rt_fp32 = feat_pay + ex_ops["decoder_bytes_fp32"] + ex_ops["metadata_bytes"]
        rt_fp16 = feat_pay + ex_ops["decoder_bytes_fp16"] + ex_ops["metadata_bytes"]
        from .exp005_rd_filtering import compute_astc_mip_chain_payload_bytes
        import zlib
        mip_b = compute_astc_mip_chain_payload_bytes(g0.shape[1], g0.shape[0], block0) + ex_ops["decoder_bytes_fp16"] + ex_ops["metadata_bytes"]
        zlib_b = len(zlib.compress(raw0 + dec_path.read_bytes(), level=9))
        bf = {
            "grid0_shape": f"{g0.shape[0]}x{g0.shape[1]}", "grid1_shape": "none",
            "block0": block0, "block1": "none", "all_valid_128bit": True,
            "feature_payload_bytes": feat_pay,
            "total_runtime_bytes_fp32": rt_fp32, "total_runtime_bytes_fp16": rt_fp16,
            "total_package_bytes": pkg_b, "mip_chain_payload_bytes": mip_b, "total_zlib9_bytes": zlib_b,
            "bpp_runtime": 8.0 * rt_fp32 / mat.num_pixels, "bpp_runtime_fp16": 8.0 * rt_fp16 / mat.num_pixels,
            "bpp_package": 8.0 * pkg_b / mat.num_pixels, "bpp_mip_chain": 8.0 * mip_b / mat.num_pixels,
            "bpp_zlib9": 8.0 * zlib_b / mat.num_pixels, **ex_ops,
        }
    else:
        assert block1 is not None
        g1 = model.grids[1].detach().numpy()
        g0_a, raw0, _ = cache.encode_and_decode(g0, block=block0, astc_codec=codec)
        g1_a, raw1, _ = cache.encode_and_decode(g1, block=block1, astc_codec=codec)
        p0, p1 = out_dir / "grid0.astc", out_dir / "grid1.astc"
        p0.write_bytes(raw0)
        p1.write_bytes(raw1)

        uv_all = make_texel_center_uvs(mat.height, mat.width, device=dev)
        with torch.no_grad():
            t0, t1 = torch.from_numpy(g0_a).to(dev), torch.from_numpy(g1_a).to(dev)
            z0 = t0.reshape(-1, 4) if (g0_a.shape[0] == mat.height and g0_a.shape[1] == mat.width) else sample_bilinear_repeat(t0, uv_all)
            z1 = t1.reshape(-1, 4) if (g1_a.shape[0] == mat.height and g1_a.shape[1] == mat.width) else sample_bilinear_repeat(t1, uv_all)
            z_all = torch.cat([z0, z1], dim=-1)

        gt_all = torch.from_numpy(mat.tensor.astype(np.float32)).to(dev).reshape(-1, mat.num_channels)
        lw = compute_fntc_loss_weights(mat).to(dev).view(1, mat.num_channels)

        wrap_mod = copy.deepcopy(model).to(dev)
        wrap_mod.train()
        opt = torch.optim.Adam(wrap_mod.decoder.parameters(), lr=0.005)
        for _ in range(500):
            opt.zero_grad(set_to_none=True)
            out_m = wrap_mod.reconstruct_material_from_raw(wrap_mod.decoder(z_all))
            loss = torch.mean(((out_m - gt_all) ** 2) * lw)
            loss.backward()
            opt.step()
        wrap_mod.eval()
        with torch.no_grad():
            rec = wrap_mod.reconstruct_material_from_raw(wrap_mod.decoder(z_all)).reshape(mat.height, mat.width, mat.num_channels).cpu().numpy()

        dec_path = out_dir / "decoder.npz"
        dec_b = _export_decoder_npz(wrap_mod.decoder, dec_path)
        ev = evaluate_pbr_all_psnrs(mat, rec, compute_ssim=True, with_render=True)
        ex_ops = wrap_mod.extra_runtime_ops_and_meta()
        bf = compute_unified_byte_accounting(
            astc_path0=p0, astc_path1=p1,
            decoder_stats=ex_ops, decoder_file_bytes=dec_b,
            metadata_bytes=ex_ops["metadata_bytes"], num_pixels=mat.num_pixels, extra_files=[dec_path],
        )
        bf.update({"decoder_extra_scalar_ops": ex_ops["decoder_extra_scalar_ops"], "texture_fetches": 2})

    # Add high-slope normal angular error, subpixel error, & Mip1 normal stability
    if mat.has_map("normal"):
        nm = mat.map_by_name("normal")
        gt_n = mat.tensor[..., nm.start_ch : nm.start_ch + 3] * 2.0 - 1.0
        gt_n = gt_n / np.maximum(np.linalg.norm(gt_n, axis=-1, keepdims=True), 1e-8)
        rc_n = rec[..., nm.start_ch : nm.start_ch + 3] * 2.0 - 1.0
        rc_n = rc_n / np.maximum(np.linalg.norm(rc_n, axis=-1, keepdims=True), 1e-8)
        ang = np.degrees(np.arccos(np.clip(np.sum(gt_n * rc_n, axis=-1), -1.0, 1.0)))
        slope_mask = gt_n[..., 2] < 0.7
        ev["normal_high_slope_deg"] = float(np.mean(ang[slope_mask])) if np.any(slope_mask) else float(np.mean(ang))

        # Mip1 box-downsampled normal stability
        gt_n_m1 = 0.25 * (gt_n[0::2, 0::2] + gt_n[0::2, 1::2] + gt_n[1::2, 0::2] + gt_n[1::2, 1::2])
        gt_n_m1 = gt_n_m1 / np.maximum(np.linalg.norm(gt_n_m1, axis=-1, keepdims=True), 1e-8)
        rc_n_m1 = 0.25 * (rc_n[0::2, 0::2] + rc_n[0::2, 1::2] + rc_n[1::2, 0::2] + rc_n[1::2, 1::2])
        rc_n_m1 = rc_n_m1 / np.maximum(np.linalg.norm(rc_n_m1, axis=-1, keepdims=True), 1e-8)
        ang_m1 = np.degrees(np.arccos(np.clip(np.sum(gt_n_m1 * rc_n_m1, axis=-1), -1.0, 1.0)))
        ev["mip1_normal_ang_deg"] = float(np.mean(ang_m1))
    else:
        ev["normal_high_slope_deg"] = float("nan")
        ev["mip1_normal_ang_deg"] = float("nan")

    # Subpixel half-texel bilinear consistency PSNR
    gt_sub = 0.25 * (mat.tensor[0:-1, 0:-1] + mat.tensor[0:-1, 1:] + mat.tensor[1:, 0:-1] + mat.tensor[1:, 1:])
    rc_sub = 0.25 * (rec[0:-1, 0:-1] + rec[0:-1, 1:] + rec[1:, 0:-1] + rec[1:, 1:])
    lw_np = np.ones((1, 1, mat.num_channels), dtype=np.float64)
    sub_mse = float(np.mean((gt_sub.astype(np.float64) - rc_sub.astype(np.float64)) ** 2 * lw_np))
    ev["subpixel_psnr"] = float(10.0 * math.log10(1.0 / max(sub_mse, 1e-12)))

    return {**ev, **bf}


def run_task4_semantic_experiments(
    cfg: EXP007Config,
    *,
    materials: Optional[Sequence[str]] = None,
    size: int = 512,
    skip_existing: bool = True,
) -> Dict[str, Any]:
    """Task 4: Run S0 baseline + S1 (XY/Oct) + S2 (Lin/YCoCg/PCA) + S3/S4 (Spec/Const) including tight-capacity RD checks."""
    rep_dir = exp007_reports_dir()
    out_csv = rep_dir / f"task4_semantics_sz{size}.csv"
    if skip_existing and out_csv.exists():
        return {"task4_csv": str(out_csv)}

    audit_dataset_semantics(cfg, size=size, skip_existing=skip_existing)
    mats = list(materials) if materials is not None else list(cfg.phase1_materials) + ["metal_plates013"]
    # Deduplicate while preserving order
    mats = list(dict.fromkeys(mats))
    pbr_root = Path(cfg.pbr_root)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    codec = OfficialASTCCodec(quality=cfg.astc_quality)
    cache = ASTCEncodeCache(cache_dir=Path(cfg.exp006_root) / "_astc_cache", quality=cfg.astc_quality)
    run_dir = exp007_root(cfg) / f"task4_sz{size}"
    rows: List[Dict[str, Any]] = []

    for mn in mats:
        mat = load_pbr_material(mn, size=size, pbr_root=pbr_root, seed=cfg.data_seed)
        # Detect constant / near-constant scalar maps for S4
        const_map: Dict[int, float] = {}
        for m in mat.maps:
            if m.name in ("albedo", "normal"):
                continue
            sl = mat.tensor[..., m.start_ch]
            if float(np.std(sl)) < 0.01:
                const_map[m.start_ch] = float(np.mean(sl))

        # Test matched capacity (6x6/6x6 @ 4.524 bpp) AND reduced capacity (1-tex 4D @ 5x5 = 5.12 bpp & 8x8 = 2.00 bpp, plus 2-tex 8x8/8x8 @ 2.510 bpp)
        configs = [
            # Matched rate 4.524 bpp (2-tex 6x6/6x6)
            ("S0_Baseline_XYZ_sRGB", (size, size), (size // 2, size // 2), "6x6", "6x6", "xyz", "srgb", {}, "standard"),
            ("S1_NormalXY", (size, size), (size // 2, size // 2), "6x6", "6x6", "xy", "srgb", {}, "standard"),
            ("S1_NormalOct", (size, size), (size // 2, size // 2), "6x6", "6x6", "oct", "srgb", {}, "standard"),
            ("S2_AlbedoLinear", (size, size), (size // 2, size // 2), "6x6", "6x6", "xyz", "linear", {}, "standard"),
            ("S2_AlbedoYCoCg_Folded", (size, size), (size // 2, size // 2), "6x6", "6x6", "xyz", "ycocg", {}, "standard"),
            ("S2_AlbedoPCA_Folded", (size, size), (size // 2, size // 2), "6x6", "6x6", "xyz", "pca", {}, "standard"),
            ("S3_SpecularWeighted", (size, size), (size // 2, size // 2), "6x6", "6x6", "xyz", "srgb", {}, "specular_weighted"),
            ("S4_Combined_XY_PCA_Const", (size, size), (size // 2, size // 2), "6x6", "6x6", "xy", "pca", const_map, "specular_weighted"),
            # Reduced-capacity 2-texture 8x8/8x8 (~2.51 bpp) & 1-texture 4D (~3.56 bpp at 6x6, 1 TMU fetch!)
            ("S0_8x8_XYZ", (size, size), (size // 2, size // 2), "8x8", "8x8", "xyz", "srgb", {}, "standard"),
            ("S4_8x8_XY_PCA_Const", (size, size), (size // 2, size // 2), "8x8", "8x8", "xy", "pca", const_map, "specular_weighted"),
            ("S0_1Tex4D_6x6_XYZ", (size, size), None, "6x6", None, "xyz", "srgb", {}, "standard"),
            ("S4_1Tex4D_6x6_XY_PCA_Const", (size, size), None, "6x6", None, "xy", "pca", const_map, "specular_weighted"),
        ]

        for tag, r0, r1, b0, b1, nm_m, cm_m, cmap, pl_m in configs:
            mod = SemanticFNTCModel(mat, res0=r0, res1=r1, normal_mode=nm_m, color_mode=cm_m, const_channels=cmap, seed=0)
            mod, tr_s = _train_semantic_model(mod, mat, steps=(2500 if size <= 512 else 3500), reg_block=b0, property_loss_mode=pl_m, seed=0, device=device)
            ev = _encode_eval_semantic_astc(
                mod, mat, run_dir / f"{mn}_{tag}", block0=b0, block1=b1, codec=codec, cache=cache, device=device
            )
            rows.append({
                "material": mn, "size": size, "variant": tag,
                "normal_mode": nm_m, "color_mode": cm_m, "n_const_dropped": len(cmap),
                "dec_out_dim": mod.dec_out_dim, "train_seconds": tr_s,
                **ev,
            })
        print(f"[task4] Completed S0..S4 semantics for {mn} @ {size}x{size}", flush=True)

    df = pd.DataFrame(rows)
    df.to_csv(out_csv, index=False)

    # Dedicated S4 constant / near-constant channel elimination check:
    # Real low-variance metalness channel on composite_planks037a (std=0.0219 -> replace by constant mean)
    from .data.pbr import REAL_MATERIAL_NAMES
    s4_csv = rep_dir / f"task4_s4_const_ablation_sz{size}.csv"
    s4_rows: List[Dict[str, Any]] = []
    if "composite_planks037a" in REAL_MATERIAL_NAMES:
        cp_mat = load_pbr_material("composite_planks037a", size=size, pbr_root=pbr_root, seed=cfg.data_seed)
        mm = cp_mat.map_by_name("metalness")
        lowvar_map = {mm.start_ch: float(np.mean(cp_mat.tensor[..., mm.start_ch]))}
        for tag, r1, cmap in (
            ("S0_Full10ch_8x8", (size // 2, size // 2), {}),
            ("S4_DropLowVarMetal_8x8", (size // 2, size // 2), lowvar_map),
            ("S0_1Tex4D_6x6", None, {}),
            ("S4_1Tex4D_DropLowVarMetal_6x6", None, lowvar_map),
        ):
            mod = SemanticFNTCModel(cp_mat, res0=(size, size), res1=r1, normal_mode="xyz", color_mode="srgb", const_channels=cmap, seed=0)
            mod, tr_s = _train_semantic_model(mod, cp_mat, steps=(2500 if size <= 512 else 3500), reg_block=("8x8" if r1 else "6x6"), seed=0, device=device)
            ev = _encode_eval_semantic_astc(mod, cp_mat, run_dir / f"planks_{tag}", block0=("8x8" if r1 else "6x6"), block1=("8x8" if r1 else None), codec=codec, cache=cache, device=device)
            s4_rows.append({"material": cp_mat.name, "variant": tag, "n_const_dropped": len(cmap), "dec_out_dim": mod.dec_out_dim, "train_seconds": tr_s, **ev})
        pd.DataFrame(s4_rows).to_csv(s4_csv, index=False)

    return {"task4_csv": str(out_csv), "s4_csv": str(s4_csv)}
