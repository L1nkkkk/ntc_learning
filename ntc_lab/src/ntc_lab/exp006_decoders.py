"""EXP-006 Task 6: Lightweight Decoder Expressiveness vs ASTC Compressibility (Track A & Track B)."""

from __future__ import annotations

import copy
import math
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

from .codecs.astc_aware import (
    _normalize_and_clamp_cw4,
    apply_latent_basis_transform,
    build_astc_candidate_configs,
    decode_grids_with_decoder,
    fine_tune_decoder_post_astc,
    sample_latent_from_grids,
    train_fntc_regularized,
)
from .codecs.astc_codec import OfficialASTCCodec
from .codecs.astc_inspector import analyze_rgba_astc_compressibility, extract_astc_block_payloads
from .data.pbr import MaterialSet, load_pbr_material
from .exp006_baseline import (
    ASTCEncodeCache,
    EXP006Config,
    compute_unified_byte_accounting,
    evaluate_pbr_all_psnrs,
    select_blocks_from_pools,
)
from .models.fntc import (
    DEFAULT_QUANT_SPEC,
    FNTCQuantSpec,
    apply_fntc_activation,
    enforce_wrap_boundary_inplace,
    feature_to_uint8_np,
    make_texel_center_uvs,
    qat_noise_multiplier,
    quantize_feature_ste,
    sample_bilinear_repeat,
    uint8_to_feature_np,
)


TRACK_A_VARIANTS = ("A_affine", "A_leaky_relu", "A_hard_swish", "A_hard_gelu", "A_poly2_swish")
TRACK_B_VARIANTS = (
    "B1_cross_interact",
    "B2_feat_square",
    "B3_lowrank_r4",
    "B4_mlp_8_8_C",
    "B4_mlp_8_12_C",
    "B4_mlp_8_16_C",
)


class FlexibleDecoder(nn.Module):
    """Unified Track A & Track B lightweight FNTC decoder with exact complexity accounting."""

    def __init__(self, out_dim: int, variant: str = "A_hard_swish", seed: int = 0) -> None:
        super().__init__()
        self.in_dim = 8
        self.out_dim = int(out_dim)
        self.variant = str(variant)
        self.activation = self.variant
        self.extra_const_one = False
        torch.manual_seed(int(seed))

        if variant in TRACK_A_VARIANTS:
            self.linear = nn.Linear(8, self.out_dim, bias=True)
            self.net = None
        elif variant == "B1_cross_interact":
            # [a, b, a * b] -> 12 dims -> C + hard_swish
            self.linear = nn.Linear(12, self.out_dim, bias=True)
            self.net = None
        elif variant == "B2_feat_square":
            # [z, z^2] -> 16 dims -> C + hard_swish
            self.linear = nn.Linear(16, self.out_dim, bias=True)
            self.net = None
        elif variant == "B3_lowrank_r4":
            # Wz + V((Uz) * (Pz)) + b, rank r=4
            self.rank = 4
            self.linear = nn.Linear(8, self.out_dim, bias=True)
            self.U = nn.Linear(8, self.rank, bias=False)
            self.P = nn.Linear(8, self.rank, bias=False)
            self.V = nn.Linear(self.rank, self.out_dim, bias=False)
            with torch.no_grad():
                nn.init.normal_(self.V.weight, std=0.05)
            self.net = None
        elif variant.startswith("B4_mlp_8_"):
            hid = int(variant.split("_")[3])
            self.mlp_hidden = hid
            self.linear = None
            self.net = nn.Sequential(
                nn.Linear(8, hid, bias=True),
                nn.ReLU(inplace=False),
                nn.Linear(hid, self.out_dim, bias=True),
            )
        else:
            raise ValueError(f"Unknown decoder variant {variant!r}")

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        if self.variant in ("A_affine", "A_leaky_relu", "A_hard_swish", "A_hard_gelu"):
            assert self.linear is not None
            act = self.variant[2:]
            return apply_fntc_activation(self.linear(z), act)
        if self.variant == "A_poly2_swish":
            assert self.linear is not None
            h = self.linear(z)
            # Lightweight degree-2 piecewise smooth gate: x * clamp(0.2*x + 0.5, 0, 1)
            return h * torch.clamp(0.2 * h + 0.5, min=0.0, max=1.0)
        if self.variant == "B1_cross_interact":
            assert self.linear is not None
            a, b = z[:, :4], z[:, 4:]
            h = torch.cat([a, b, a * b], dim=-1)
            return apply_fntc_activation(self.linear(h), "hard_swish")
        if self.variant == "B2_feat_square":
            assert self.linear is not None
            h = torch.cat([z, z * z], dim=-1)
            return apply_fntc_activation(self.linear(h), "hard_swish")
        if self.variant == "B3_lowrank_r4":
            assert self.linear is not None
            y = self.linear(z) + self.V(self.U(z) * self.P(z))
            return apply_fntc_activation(y, "hard_swish")
        assert self.net is not None
        return apply_fntc_activation(self.net(z), "hard_swish")

    def complexity_stats(self) -> Dict[str, Any]:
        params = int(sum(p.numel() for p in self.parameters()))
        c = self.out_dim
        if self.variant in TRACK_A_VARIANTS:
            macs = 8 * c
            bias_adds = c
            extra_mul = 0
            act_map = {"A_affine": 0, "A_leaky_relu": 2 * c, "A_hard_swish": 4 * c, "A_hard_gelu": 4 * c, "A_poly2_swish": 4 * c}
            act_ops = act_map[self.variant]
            track = "Track_A"
        elif self.variant == "B1_cross_interact":
            macs = 12 * c
            bias_adds = c
            extra_mul = 4  # a * b
            act_ops = 4 * c
            track = "Track_B"
        elif self.variant == "B2_feat_square":
            macs = 16 * c
            bias_adds = c
            extra_mul = 8  # z * z
            act_ops = 4 * c
            track = "Track_B"
        elif self.variant == "B3_lowrank_r4":
            r = self.rank
            macs = 8 * c + 2 * (8 * r) + r * c
            bias_adds = c
            extra_mul = r  # U z * P z
            act_ops = 4 * c
            track = "Track_B"
        else:
            hid = self.mlp_hidden
            macs = 8 * hid + hid * c
            bias_adds = hid + c
            extra_mul = 0
            act_ops = hid + 4 * c  # hidden ReLU + output hard_swish
            track = "Track_B"

        return {
            "track": track,
            "decoder_params": params,
            "decoder_bytes_fp32": params * 4,
            "decoder_bytes_fp16": params * 2,
            "decoder_macs_per_texel": int(macs),
            "decoder_bias_adds_per_texel": int(bias_adds),
            "decoder_extra_scalar_ops": int(extra_mul),
            "decoder_act_ops_per_texel": int(act_ops),
            "decoder_flops_per_texel": int(2 * macs + bias_adds + extra_mul + act_ops),
        }


class FlexibleDecoderFNTCModel(nn.Module):
    """Standard Performance `(R, R/2)` FNTC model wrapping `FlexibleDecoder`."""

    def __init__(
        self,
        height: int,
        width: int,
        out_channels: int,
        variant: str = "A_hard_swish",
        *,
        preset: str = "performance",
        seed: int = 0,
    ) -> None:
        super().__init__()
        self.height = int(height)
        self.width = int(width)
        self.out_channels = int(out_channels)
        self.variant = str(variant)
        self.preset = str(preset)
        self.quant_spec = FNTCQuantSpec(quantize_bits=8)
        self.qat_enable = True
        self.qat_warmup_frac = 0.1
        self.qat_mult_start = 1.0
        self.qat_mult_end = 0.25
        self.wrap_interval = 16
        self.wrap_strength = 1.0
        self.output_clamp = "ste_01"
        self.use_grid_sample = True
        self.current_iter = 0
        self.max_iter = 1

        res0 = (self.height, self.width)
        res1 = (self.height, self.width) if preset == "quality" else (self.height // 2, self.width // 2)
        gen = torch.Generator().manual_seed(int(seed))
        self.grids = nn.ParameterList([
            nn.Parameter((torch.rand(res0[0], res0[1], 4, generator=gen) * 2.0 - 1.0) * 0.05),
            nn.Parameter((torch.rand(res1[0], res1[1], 4, generator=gen) * 2.0 - 1.0) * 0.05),
        ])
        self.decoder = FlexibleDecoder(out_dim=self.out_channels, variant=variant, seed=seed)

    def _effective_grids(self) -> List[torch.Tensor]:
        if not (self.qat_enable and self.training):
            return [self.grids[0], self.grids[1]]
        step = self.quant_spec.step
        mult = qat_noise_multiplier(
            self.current_iter, self.max_iter, schedule="cosine",
            warmup_frac=self.qat_warmup_frac, mult_start=self.qat_mult_start, mult_end=self.qat_mult_end,
        )
        out = []
        for g in self.grids:
            noisy = g + (torch.rand_like(g) - 0.5) * (step * mult) if mult > 0.0 else g
            out.append(quantize_feature_ste(noisy, self.quant_spec))
        return out

    def forward(self, uv: torch.Tensor) -> torch.Tensor:
        g0, g1 = self._effective_grids()
        use_gs = self.use_grid_sample and g0.is_cuda
        z = torch.cat([
            sample_bilinear_repeat(g0, uv, use_grid_sample=use_gs),
            sample_bilinear_repeat(g1, uv, use_grid_sample=use_gs),
        ], dim=-1)
        out = self.decoder(z)
        b = out.clamp(0.0, 1.0)
        return out + (b - out).detach() if self.training else b

    @torch.no_grad()
    def post_step_clamp(self, step_idx: int) -> None:
        for g in self.grids:
            g.clamp_(self.quant_spec.quant_min, self.quant_spec.quant_max)
            if step_idx % self.wrap_interval == 0:
                enforce_wrap_boundary_inplace(g, strength=self.wrap_strength)


def _export_flex_decoder_npz(dec: FlexibleDecoder, out_path: Path) -> int:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    arrays = {k.replace(".", "_"): v.detach().cpu().numpy().astype(np.float32) for k, v in dec.state_dict().items()}
    np.savez(out_path, **arrays)
    return int(out_path.stat().st_size)


def _compute_flex_metrics(
    decoder: FlexibleDecoder,
    g0: np.ndarray,
    g1: np.ndarray,
    mat: MaterialSet,
    block: str,
    device: str = "cuda",
) -> Dict[str, Any]:
    """Exact autograd Jacobian `M_pix = J^T J` & block metrics for arbitrary Track A/B decoders."""
    dev = torch.device(device if (device == "cuda" and torch.cuda.is_available()) else "cpu")
    dec = copy.deepcopy(decoder).to(dev).eval()
    h, w, c_out = mat.height, mat.width, mat.num_channels
    uv = make_texel_center_uvs(h, w, device=dev)
    z_all = sample_latent_from_grids(g0, g1, uv)

    M_pix = torch.zeros((h * w, 8, 8), dtype=torch.float32, device="cpu")
    for s in range(0, h * w, 8192):
        zc = z_all[s : s + 8192].detach().clone().requires_grad_(True)
        yc = dec(zc).clamp(0.0, 1.0)
        J_cols = []
        for ch in range(c_out):
            grad_ch = torch.autograd.grad(
                yc[:, ch].sum(), zc, retain_graph=(ch < c_out - 1), create_graph=False
            )[0]
            J_cols.append(grad_ch)
        Jc = torch.stack(J_cols, dim=1)  # [B, C, 8]
        Mc = torch.einsum("nci,ncj->nij", Jc, Jc)
        M_pix[s : s + 8192] = Mc.detach().cpu()

    M_pix_np = M_pix.numpy().reshape(h, w, 8, 8)
    M_glob = np.mean(M_pix_np, axis=(0, 1))
    diag8 = np.maximum(np.diag(M_glob), 1e-12)
    cw0 = _normalize_and_clamp_cw4(diag8[:4])
    cw1 = _normalize_and_clamp_cw4(diag8[4:])

    bx, by = [int(x) for x in block.lower().split("x")]

    def _agg(gh: int, gw: int, sl: slice) -> np.ndarray:
        nbx, nby = math.ceil(gw / bx), math.ceil(gh / by)
        M_tex = np.zeros((gh, gw, 4, 4), dtype=np.float64)
        w_tex = np.zeros((gh, gw), dtype=np.float64)
        if gh == h and gw == w:
            M_tex[...] = M_pix_np[..., sl, sl]
            w_tex[...] = 1.0
        else:
            xs = (np.arange(w, dtype=np.float64) + 0.5) / float(w)
            ys = (np.arange(h, dtype=np.float64) + 0.5) / float(h)
            px, py = xs * gw - 0.5, ys * gh - 0.5
            ix0, iy0 = np.floor(px).astype(np.int64), np.floor(py).astype(np.int64)
            fx, fy = px - ix0, py - iy0
            x0, x1 = ix0 % gw, (ix0 + 1) % gw
            y0, y1 = iy0 % gh, (iy0 + 1) % gh
            M_sub = M_pix_np[..., sl, sl].astype(np.float64)
            for oy, fyw in ((y0, 1.0 - fy), (y1, fy)):
                for ox, fxw in ((x0, 1.0 - fx), (x1, fx)):
                    wt = fyw[:, None] * fxw[None, :]
                    np.add.at(M_tex, (oy[:, None], ox[None, :]), M_sub * (wt[..., None, None] ** 2))
                    np.add.at(w_tex, (oy[:, None], ox[None, :]), wt ** 2)
        M_blk = np.zeros((nby, nbx, 4, 4), dtype=np.float64)
        for byi in range(nby):
            ys, ye = byi * by, min(gh, (byi + 1) * by)
            for bxi in range(nbx):
                xs, xe = bxi * bx, min(gw, (bxi + 1) * bx)
                ws = float(np.sum(w_tex[ys:ye, xs:xe]))
                M_blk[byi, bxi] = np.sum(M_tex[ys:ye, xs:xe], axis=(0, 1)) / max(ws, 1e-12)
        return M_blk

    return {
        "M_global_8x8": M_glob,
        "M_blk0": _agg(g0.shape[0], g0.shape[1], slice(0, 4)),
        "M_blk1": _agg(g1.shape[0], g1.shape[1], slice(4, 8)),
        "cw0": cw0,
        "cw1": cw1,
    }


def run_task6_decoders(
    cfg: EXP006Config,
    root: Path,
    *,
    materials: Optional[Sequence[str]] = None,
    seeds: Sequence[int] = (0,),
    blocks: Sequence[str] = ("6x6", "8x8"),
    size: int = 512,
    skip_existing: bool = True,
) -> Dict[str, Any]:
    """Task 6: Evaluate Track A & Track B decoders through full training + ASTC + M6 pipeline."""
    t6_dir = root / "task6_decoders"
    t6_dir.mkdir(parents=True, exist_ok=True)
    out_csv = t6_dir / "decoders_track_ab.csv"
    if skip_existing and out_csv.exists():
        return {"decoders_csv": str(out_csv)}

    mats = list(materials) if materials is not None else list(cfg.all_materials)
    pbr_root = Path(cfg.pbr_root)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    codec = OfficialASTCCodec(quality=cfg.astc_quality)
    cache = ASTCEncodeCache(cache_dir=root / "_astc_cache", quality=cfg.astc_quality)
    model_dir = t6_dir / "models"
    model_dir.mkdir(parents=True, exist_ok=True)

    all_variants = list(TRACK_A_VARIANTS) + list(TRACK_B_VARIANTS)
    rows: List[Dict[str, Any]] = []

    for mat_name in mats:
        mat = load_pbr_material(mat_name, size=size, pbr_root=pbr_root, seed=cfg.data_seed)
        for seed in seeds:
            for variant in all_variants:
                ckpt = model_dir / f"{mat_name}__sz{size}__{variant}__s{seed}.pt"
                spec = cfg.train_spec_for_size(size, device=device)
                model = FlexibleDecoderFNTCModel(
                    height=size, width=size, out_channels=mat.num_channels,
                    variant=variant, preset="performance", seed=seed,
                )
                if ckpt.exists():
                    st = torch.load(ckpt, map_location="cpu", weights_only=True)
                    model.load_state_dict(st["model"])
                    train_s = float(st.get("train_seconds", 0.0))
                else:
                    out = train_fntc_regularized(
                        model, mat, spec, reg_type="endpoint_fit", reg_weight=0.05, reg_block="6x6", seed=seed
                    )
                    model = model.cpu().eval()
                    train_s = float(out.seconds)
                    torch.save({"model": model.state_dict(), "train_seconds": train_s}, ckpt)

                g0 = model.grids[0].detach().numpy()
                g1 = model.grids[1].detach().numpy()
                rec_fp32 = decode_grids_with_decoder(model.decoder, g0, g1, size, size, device=device)
                ev_fp32 = evaluate_pbr_all_psnrs(mat, rec_fp32, compute_ssim=False)

                qspec = DEFAULT_QUANT_SPEC
                g0_u8 = uint8_to_feature_np(feature_to_uint8_np(g0, qspec), qspec, dequant_mode="official")
                g1_u8 = uint8_to_feature_np(feature_to_uint8_np(g1, qspec), qspec, dequant_mode="official")
                rec_u8 = decode_grids_with_decoder(model.decoder, g0_u8, g1_u8, size, size, device=device)
                ev_u8 = evaluate_pbr_all_psnrs(mat, rec_u8, compute_ssim=False)

                g0_6, raw0_6, _ = cache.encode_and_decode(g0, block="6x6", astc_codec=codec)
                g1_6, raw1_6, _ = cache.encode_and_decode(g1, block="6x6", astc_codec=codec)
                insp0 = analyze_rgba_astc_compressibility(
                    feature_to_uint8_np(g0, qspec) / 255.0,
                    feature_to_uint8_np(g0_6, qspec) / 255.0,
                    raw0_6,
                )
                insp1 = analyze_rgba_astc_compressibility(
                    feature_to_uint8_np(g1, qspec) / 255.0,
                    feature_to_uint8_np(g1_6, qspec) / 255.0,
                    raw1_6,
                )
                g0_l1_rmse = math.sqrt(max(0.0, float(insp0["aggregate_stats"]["line1_residual"])))
                g1_l1_rmse = math.sqrt(max(0.0, float(insp1["aggregate_stats"]["line1_residual"])))

                # Track A linear-first models support exact M4-D; Track B uses raw trained coordinates
                # (plus W1 compensation works for B4_mlp, but keeping Track B unrotated avoids breaking a*b/z^2)
                if variant in TRACK_A_VARIANTS:
                    # Exact compensation for Track A via FNTCDecoder-compatible weight transform
                    dec_d = copy.deepcopy(model.decoder)
                    # Convert FlexibleDecoder linear weight using apply_latent_basis_transform logic on proxy FNTCDecoder
                    from .models.fntc import FNTCDecoder as _FD
                    proxy = _FD(8, mat.num_channels, activation=(variant[2:] if variant != "A_poly2_swish" else "hard_swish"))
                    with torch.no_grad():
                        proxy.linear.weight.copy_(dec_d.linear.weight)
                        proxy.linear.bias.copy_(dec_d.linear.bias)
                    proxy_d, g0_d, g1_d, _ = apply_latent_basis_transform(
                        proxy, g0, g1, method="decoder_metric_rotation", mat=mat, device=device
                    )
                    with torch.no_grad():
                        dec_d.linear.weight.copy_(proxy_d.linear.weight)
                        dec_d.linear.bias.copy_(proxy_d.linear.bias)
                else:
                    dec_d = copy.deepcopy(model.decoder)
                    g0_d, g1_d = g0.copy(), g1.copy()

                for blk in blocks:
                    # 1) Direct single-shot ASTC (using global Jacobian -cw via autograd)
                    fm = _compute_flex_metrics(dec_d, g0_d, g1_d, mat, block=blk, device=device)
                    g0_a1, raw0_1, _ = cache.encode_and_decode(g0_d, block=blk, cw=fm["cw0"], astc_codec=codec)
                    g1_a1, raw1_1, _ = cache.encode_and_decode(g1_d, block=blk, cw=fm["cw1"], astc_codec=codec)
                    rec_dir = decode_grids_with_decoder(dec_d, g0_a1, g1_a1, size, size, device=device)
                    ev_dir = evaluate_pbr_all_psnrs(mat, rec_dir, compute_ssim=False)
                    lat_mse_dir = float(0.8 * np.mean((g0_d - g0_a1) ** 2) + 0.2 * np.mean((g1_d - g1_a1) ** 2))

                    # 2) Full M6-compatible pipeline (M4-C 11-cand + M1 800-step FT)
                    cfgs0, cfgs1 = build_astc_candidate_configs(
                        fm["cw0"], fm["cw1"], fm["M_global_8x8"],
                        M_blk0=fm["M_blk0"], M_blk1=fm["M_blk1"], num_candidates=11, quality=cfg.astc_quality,
                    )
                    cands0, cands1 = [], []
                    for cc in cfgs0:
                        gd, raw, dt = cache.encode_and_decode(
                            g0_d, block=blk, cw=cc["cw"], decode_unorm8=cc["decode_unorm8"], extra_args=cc["extra"], astc_codec=codec
                        )
                        hdr, blks = extract_astc_block_payloads(raw)
                        cands0.append({"cfg": cc, "hdr": hdr, "blocks": blks, "grid": gd, "encode_s": dt})
                    for cc in cfgs1:
                        gd, raw, dt = cache.encode_and_decode(
                            g1_d, block=blk, cw=cc["cw"], decode_unorm8=cc["decode_unorm8"], extra_args=cc["extra"], astc_codec=codec
                        )
                        hdr, blks = extract_astc_block_payloads(raw)
                        cands1.append({"cfg": cc, "hdr": hdr, "blocks": blks, "grid": gd, "encode_s": dt})

                    sel = select_blocks_from_pools(
                        dec_d, g0_d, g1_d, mat, cands0, cands1,
                        M_blk0=fm["M_blk0"], M_blk1=fm["M_blk1"],
                        block0=blk, block1=blk, selection_mode="material_true", device=device,
                    )
                    dec_ft, _ = fine_tune_decoder_post_astc(
                        dec_d, sel["g0_comp"], sel["g1_comp"], mat, steps=800, seed=seed, device=device
                    )
                    odir = t6_dir / "assets" / f"{mat_name}_s{seed}_{variant}_{blk}"
                    odir.mkdir(parents=True, exist_ok=True)
                    p0, p1 = odir / "grid0.astc", odir / "grid1.astc"
                    p0.write_bytes(sel["raw0"])
                    p1.write_bytes(sel["raw1"])
                    dec_path = odir / "decoder.npz"
                    dec_bytes = _export_flex_decoder_npz(dec_ft, dec_path)

                    c_v = OfficialASTCCodec(block=blk, quality=cfg.astc_quality, astcenc_path=codec.executable)
                    u0_v, _ = c_v.decode_file_to_rgba(p0, color_profile="linear")
                    u1_v, _ = c_v.decode_file_to_rgba(p1, color_profile="linear")
                    g0_v = uint8_to_feature_np(u0_v, DEFAULT_QUANT_SPEC, dequant_mode="official")
                    g1_v = uint8_to_feature_np(u1_v, DEFAULT_QUANT_SPEC, dequant_mode="official")

                    rec_m6 = decode_grids_with_decoder(dec_ft, g0_v, g1_v, size, size, device=device)
                    ev_m6 = evaluate_pbr_all_psnrs(mat, rec_m6, compute_ssim=True, with_render=True)
                    dstats = dec_ft.complexity_stats()
                    bf = compute_unified_byte_accounting(
                        astc_path0=p0, astc_path1=p1,
                        decoder_stats=dstats, decoder_file_bytes=dec_bytes,
                        metadata_bytes=0, num_pixels=mat.num_pixels, extra_files=[dec_path],
                    )
                    rows.append({
                        "material": mat_name, "seed": seed, "size": size,
                        "variant": variant, "block": blk,
                        "track": dstats["track"],
                        "fp32_psnr": ev_fp32["channel_weighted_psnr"],
                        "rgba8_psnr": ev_u8["channel_weighted_psnr"],
                        "direct_astc_psnr": ev_dir["channel_weighted_psnr"],
                        "astc_compress_drop_db": ev_fp32["channel_weighted_psnr"] - ev_dir["channel_weighted_psnr"],
                        "m6_drop_vs_fp32_db": ev_fp32["channel_weighted_psnr"] - ev_m6["channel_weighted_psnr"],
                        "latent_astc_mse": lat_mse_dir,
                        "g0_line1_rmse": g0_l1_rmse,
                        "g1_line1_rmse": g1_l1_rmse,
                        "train_seconds": train_s,
                        **ev_m6, **bf,
                    })
                print(f"[task6] {mat_name} s{seed} {variant}: FP32={ev_fp32['channel_weighted_psnr']:.2f}", flush=True)

    pd.DataFrame(rows).to_csv(out_csv, index=False)
    return {"decoders_csv": str(out_csv)}
