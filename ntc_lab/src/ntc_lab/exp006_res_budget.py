"""EXP-006 Task 2: Feature Grid Resolution & Spatial Capacity vs ASTC Precision Tradeoff."""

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

from .codecs.astc_aware import (
    apply_latent_basis_transform,
    compute_global_channel_weights,
    decode_grids_with_decoder,
    fine_tune_decoder_post_astc,
    train_fntc_regularized,
)
from .codecs.astc_codec import OfficialASTCCodec
from .codecs.astc_inspector import analyze_rgba_astc_compressibility
from .data.pbr import MaterialSet, load_pbr_material
from .exp005 import _load_fntc_checkpoint, _save_fntc_checkpoint
from .exp005_rd_filtering import compute_pareto_frontier
from .exp006_baseline import (
    ASTCEncodeCache,
    EXP006Config,
    build_candidate_pool_for_grids,
    compute_unified_byte_accounting,
    evaluate_pbr_all_psnrs,
    select_blocks_from_pools,
)
from .models.fntc import (
    DEFAULT_QUANT_SPEC,
    FNTCQuantSpec,
    FNTCDecoder,
    _export_decoder_npz,
    enforce_wrap_boundary_inplace,
    feature_to_uint8_np,
    make_texel_center_uvs,
    quantize_feature_ste,
    qat_noise_multiplier,
    sample_bilinear_repeat,
    uint8_to_feature_np,
)


class FlexibleResFNTCModel(nn.Module):
    """FNTC model supporting arbitrary `(gh0, gw0)` and `(gh1, gw1)` feature grid resolutions."""

    def __init__(
        self,
        height: int,
        width: int,
        out_channels: int,
        res0: Tuple[int, int],
        res1: Tuple[int, int],
        *,
        activation: str = "hard_swish",
        init_scale: float = 0.05,
        quantize_bits: int = 8,
        qat_enable: bool = True,
        qat_warmup_frac: float = 0.1,
        qat_mult_start: float = 1.0,
        qat_mult_end: float = 0.25,
        wrap_interval: int = 16,
        wrap_strength: float = 1.0,
        output_clamp: str = "ste_01",
        use_grid_sample: bool = True,
        seed: int = 0,
    ) -> None:
        super().__init__()
        self.height = int(height)
        self.width = int(width)
        self.out_channels = int(out_channels)
        self.res0 = (int(res0[0]), int(res0[1]))
        self.res1 = (int(res1[0]), int(res1[1]))
        self.preset = "custom"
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
        self.use_grid_sample = bool(use_grid_sample)
        self.seed = int(seed)
        self.current_iter = 0
        self.max_iter = 1

        self.grid_shapes = [(self.res0[0], self.res0[1], 4), (self.res1[0], self.res1[1], 4)]
        gen = torch.Generator().manual_seed(int(seed))
        grids = []
        for gh, gw, gc in self.grid_shapes:
            g = (torch.rand(gh, gw, gc, generator=gen, dtype=torch.float32) * 2.0 - 1.0) * self.init_scale
            grids.append(nn.Parameter(g))
        self.grids = nn.ParameterList(grids)
        self.decoder = FNTCDecoder(in_dim=8, out_dim=self.out_channels, activation=self.activation, seed=seed)

    def _effective_grids(self) -> List[torch.Tensor]:
        if not (self.qat_enable and self.training):
            return [self.grids[0], self.grids[1]]
        step = self.quant_spec.step
        mult = qat_noise_multiplier(
            self.current_iter, self.max_iter, schedule="cosine",
            warmup_frac=self.qat_warmup_frac, mult_start=self.qat_mult_start, mult_end=self.qat_mult_end,
        )
        out: List[torch.Tensor] = []
        for g in self.grids:
            noisy = g + (torch.rand_like(g) - 0.5) * (step * mult) if mult > 0.0 else g
            out.append(quantize_feature_ste(noisy, self.quant_spec))
        return out

    def sample_latent(self, uv: torch.Tensor) -> torch.Tensor:
        g0, g1 = self._effective_grids()
        use_gs = self.use_grid_sample and g0.is_cuda
        z0 = sample_bilinear_repeat(g0, uv, use_grid_sample=use_gs)
        z1 = sample_bilinear_repeat(g1, uv, use_grid_sample=use_gs)
        return torch.cat([z0, z1], dim=-1)

    def forward(self, uv: torch.Tensor) -> torch.Tensor:
        z = self.sample_latent(uv)
        out = self.decoder(z)
        if self.output_clamp == "ste_01":
            b = out.clamp(0.0, 1.0)
            return out + (b - out).detach() if self.training else b
        return out

    @torch.no_grad()
    def post_step_clamp(self, step_idx: int) -> None:
        for g in self.grids:
            g.clamp_(self.quant_spec.quant_min, self.quant_spec.quant_max)
            if step_idx % self.wrap_interval == 0:
                enforce_wrap_boundary_inplace(g, strength=self.wrap_strength)


def _compute_latent_spectrum_stats(grid: np.ndarray) -> Dict[str, float]:
    """Radial FFT high-frequency energy fraction (>25% Nyquist & >50% Nyquist) + gradient energy."""
    gh, gw, gc = grid.shape
    hf25_list, hf50_list = [], []
    cy, cx = gh // 2, gw // 2
    yy, xx = np.ogrid[:gh, :gw]
    rad = np.sqrt((yy - cy) ** 2 + (xx - cx) ** 2)
    rmax = 0.5 * min(gh, gw)
    m25 = rad >= 0.25 * rmax
    m50 = rad >= 0.50 * rmax
    for ch in range(gc):
        f = np.fft.fftshift(np.fft.fft2(grid[:, :, ch].astype(np.float64)))
        pwr = np.abs(f) ** 2
        tot = float(np.sum(pwr)) + 1e-12
        hf25_list.append(float(np.sum(pwr[m25]) / tot))
        hf50_list.append(float(np.sum(pwr[m50]) / tot))
    grad_e = float(np.mean(np.diff(grid, axis=0) ** 2) + np.mean(np.diff(grid, axis=1) ** 2))
    return {
        "hf25_ratio": float(np.mean(hf25_list)),
        "hf50_ratio": float(np.mean(hf50_list)),
        "grad_energy": grad_e,
    }


def _eval_subpixel_psnr(
    dec: FNTCDecoder,
    g0: np.ndarray,
    g1: np.ndarray,
    mat: MaterialSet,
    *,
    shift_x: float = 0.5,
    shift_y: float = 0.5,
    device: str = "cuda",
) -> float:
    """Evaluate half-texel shifted subpixel bilinear reconstruction vs bilinear-shifted GT."""
    dev = torch.device(device if (device == "cuda" and torch.cuda.is_available()) else "cpu")
    h, w = mat.height, mat.width
    uv = make_texel_center_uvs(h, w, device=dev)
    uv_shift = uv.clone()
    uv_shift[:, 0] = (uv_shift[:, 0] + shift_x / float(w)) % 1.0
    uv_shift[:, 1] = (uv_shift[:, 1] + shift_y / float(h)) % 1.0
    tg0 = torch.from_numpy(g0.astype(np.float32)).to(dev)
    tg1 = torch.from_numpy(g1.astype(np.float32)).to(dev)
    gt_t = torch.from_numpy(mat.tensor.astype(np.float32)).to(dev)
    dec_d = copy.deepcopy(dec).to(dev).eval()
    with torch.no_grad():
        z = torch.cat([sample_bilinear_repeat(tg0, uv_shift), sample_bilinear_repeat(tg1, uv_shift)], dim=-1)
        pred = dec_d(z).clamp(0.0, 1.0)
        gt_s = sample_bilinear_repeat(gt_t, uv_shift).clamp(0.0, 1.0)
        mse = float(torch.mean((pred - gt_s) ** 2).item())
    return float(-10.0 * math.log10(max(mse, 1e-12)))


def run_task2_resolution_budget(
    cfg: EXP006Config,
    root: Path,
    *,
    materials: Optional[Sequence[str]] = None,
    seeds: Sequence[int] = (0,),
    size: int = 512,
    skip_existing: bool = True,
) -> Dict[str, Any]:
    """Task 2: Train from scratch across 8 `(s0, s1)` resolution pairs & search `Res x ASTC Block`."""
    t2_dir = root / "task2_resolution_budget"
    t2_dir.mkdir(parents=True, exist_ok=True)
    res_csv = t2_dir / "res_x_block_sweep.csv"
    m6_csv = t2_dir / "res_pareto_m6.csv"
    if skip_existing and res_csv.exists() and m6_csv.exists():
        return {"res_sweep_csv": str(res_csv), "res_pareto_m6_csv": str(m6_csv)}

    mats = list(materials) if materials is not None else list(cfg.all_materials)
    pbr_root = Path(cfg.pbr_root)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    codec = OfficialASTCCodec(quality=cfg.astc_quality)
    cache = ASTCEncodeCache(cache_dir=root / "_astc_cache", quality=cfg.astc_quality)

    # Focused block set spanning 4x4..12x12 for joint Res x Block frontier
    block_set = ["4x4", "5x4", "5x5", "6x5", "6x6", "8x6", "8x8", "10x8", "12x12"]
    res_pairs = [(float(s0), float(s1)) for s0, s1 in cfg.resolution_pairs]

    model_dir = t2_dir / "models"
    model_dir.mkdir(parents=True, exist_ok=True)
    rows: List[Dict[str, Any]] = []
    trained_bundles: Dict[Tuple[str, int, str], Dict[str, Any]] = {}

    for mat_name in mats:
        mat = load_pbr_material(mat_name, size=size, pbr_root=pbr_root, seed=cfg.data_seed)
        for seed in seeds:
            for s0, s1 in res_pairs:
                r0 = (max(8, int(round(size * s0))), max(8, int(round(size * s0))))
                r1 = (max(8, int(round(size * s1))), max(8, int(round(size * s1))))
                rtag = f"{s0:.2f}R_{s1:.2f}R"
                ckpt = model_dir / f"{mat_name}__sz{size}__{rtag}__s{seed}.pt"

                spec = cfg.train_spec_for_size(size, device=device)
                model = FlexibleResFNTCModel(
                    height=size, width=size, out_channels=mat.num_channels,
                    res0=r0, res1=r1, activation="hard_swish", use_grid_sample=True, seed=seed,
                )
                if ckpt.exists():
                    state = torch.load(ckpt, map_location="cpu", weights_only=True)
                    model.load_state_dict(state["model"])
                    train_s = float(state.get("train_seconds", 0.0))
                else:
                    out = train_fntc_regularized(
                        model, mat, spec, reg_type="endpoint_fit", reg_weight=0.05, reg_block="6x6", seed=seed
                    )
                    model = model.cpu().eval()
                    train_s = float(out.seconds)
                    torch.save({"model": model.state_dict(), "train_seconds": train_s}, ckpt)

                g0 = model.grids[0].detach().numpy()
                g1 = model.grids[1].detach().numpy()

                # FP32 & RGBA8 quality + latent spectrum + intra-block residual
                rec_fp32 = decode_grids_with_decoder(model.decoder, g0, g1, size, size, device=device)
                ev_fp32 = evaluate_pbr_all_psnrs(mat, rec_fp32, compute_ssim=False)

                qspec = DEFAULT_QUANT_SPEC
                g0_u8 = uint8_to_feature_np(feature_to_uint8_np(g0, qspec), qspec, dequant_mode="official")
                g1_u8 = uint8_to_feature_np(feature_to_uint8_np(g1, qspec), qspec, dequant_mode="official")
                rec_u8 = decode_grids_with_decoder(model.decoder, g0_u8, g1_u8, size, size, device=device)
                ev_u8 = evaluate_pbr_all_psnrs(mat, rec_u8, compute_ssim=False)

                sp0 = _compute_latent_spectrum_stats(g0)
                sp1 = _compute_latent_spectrum_stats(g1)

                # Apply M4-D decoder_metric_rotation before ASTC block sweep
                dec_d, g0_d, g1_d, _ = apply_latent_basis_transform(
                    model.decoder, g0, g1, method="decoder_metric_rotation", mat=mat, device=device
                )
                cw_i = compute_global_channel_weights(dec_d, g0_d, g1_d, mat=mat, device=device)
                trained_bundles[(mat_name, seed, rtag)] = {
                    "s0": s0, "s1": s1, "r0": r0, "r1": r1,
                    "dec": dec_d, "g0": g0_d, "g1": g1_d,
                    "fp32_psnr": ev_fp32["channel_weighted_psnr"],
                    "rgba8_psnr": ev_u8["channel_weighted_psnr"],
                    "train_seconds": train_s,
                }

                # Encode each of the 9 block sizes ONCE per grid (18 astcenc calls total!)
                enc0 = {b: cache.encode_and_decode(g0_d, block=b, cw=cw_i["cw0"], astc_codec=codec) for b in block_set}
                enc1 = {b: cache.encode_and_decode(g1_d, block=b, cw=cw_i["cw1"], astc_codec=codec) for b in block_set}
                g0_6, raw0_6, _ = enc0["6x6"]
                g1_6, raw1_6, _ = enc1["6x6"]
                insp0 = analyze_rgba_astc_compressibility(
                    feature_to_uint8_np(g0_d, qspec) / 255.0,
                    feature_to_uint8_np(g0_6, qspec) / 255.0,
                    raw0_6,
                )
                insp1 = analyze_rgba_astc_compressibility(
                    feature_to_uint8_np(g1_d, qspec) / 255.0,
                    feature_to_uint8_np(g1_6, qspec) / 255.0,
                    raw1_6,
                )
                g0_l1_rmse = math.sqrt(max(0.0, float(insp0["aggregate_stats"]["line1_residual"])))
                g1_l1_rmse = math.sqrt(max(0.0, float(insp1["aggregate_stats"]["line1_residual"])))

                # Evaluate symmetric + key asymmetric pairs `(b0, b1)` (coarse-grid1 & coarse-grid0)
                pairs_to_eval = [(b, b) for b in block_set] + [
                    ("4x4", "6x6"), ("4x4", "8x8"), ("5x4", "8x8"),
                    ("5x5", "8x8"), ("6x6", "8x8"), ("6x6", "10x8"),
                    ("6x6", "12x12"), ("8x8", "12x12"),
                ]
                dec_stats = dec_d.complexity_stats()
                for b0, b1 in pairs_to_eval:
                    g0_a, raw0, _ = enc0[b0]
                    g1_a, raw1, _ = enc1[b1]
                    rec_a = decode_grids_with_decoder(dec_d, g0_a, g1_a, size, size, device=device)
                    ev_a = evaluate_pbr_all_psnrs(mat, rec_a, compute_ssim=False)
                    subpix_p = _eval_subpixel_psnr(dec_d, g0_a, g1_a, mat, device=device)
                    bf = compute_unified_byte_accounting(
                        raw_bytes0=raw0, raw_bytes1=raw1,
                        decoder_stats=dec_stats,
                        decoder_file_bytes=dec_stats["decoder_bytes_fp32"],
                        metadata_bytes=0, num_pixels=mat.num_pixels,
                    )
                    rows.append({
                        "material": mat_name, "seed": seed, "size": size,
                        "res_pair": rtag, "scale0": s0, "scale1": s1,
                        "block0": b0, "block1": b1,
                        "fp32_psnr": ev_fp32["channel_weighted_psnr"],
                        "rgba8_psnr": ev_u8["channel_weighted_psnr"],
                        "subpixel_psnr": subpix_p,
                        "astc_gap_db": ev_fp32["channel_weighted_psnr"] - ev_a["channel_weighted_psnr"],
                        "g0_hf25": sp0["hf25_ratio"], "g1_hf25": sp1["hf25_ratio"],
                        "g0_line1_rmse": g0_l1_rmse,
                        "g1_line1_rmse": g1_l1_rmse,
                        "train_seconds": train_s,
                        **ev_a, **bf,
                    })
            print(f"[task2] Trained & swept all 8 resolutions for {mat_name} seed={seed}", flush=True)

    df_res = pd.DataFrame(rows)
    df_res.to_csv(res_csv, index=False)

    # Run full M6 polish (M4-C + M1) on Pareto-frontier points per resolution pair + key equal-bpp comparisons
    mean_df = df_res.groupby(["res_pair", "scale0", "scale1", "block0", "block1"], as_index=False).agg(
        {"bpp_runtime": "mean", "channel_weighted_psnr": "mean"}
    )
    pareto_all = compute_pareto_frontier(mean_df.to_dict("records"), x_key="bpp_runtime", y_key="channel_weighted_psnr")
    polish_targets = set(
        (str(r["res_pair"]), str(r["block0"]), str(r["block1"]))
        for r in pareto_all
    )
    # Add representative equal-rate tradeoffs (~2.5, ~4.5, ~7.2, ~10-14 bpp) across resolutions
    for item in [
        ("1.00R_1.00R", "4x4", "4x4"),
        ("1.00R_1.00R", "6x6", "6x6"),
        ("1.00R_0.75R", "6x6", "6x6"),
        ("1.00R_0.50R", "6x6", "6x6"),
        ("1.00R_0.50R", "8x8", "8x8"),
        ("0.75R_0.50R", "5x5", "5x5"),
        ("0.75R_0.50R", "6x6", "6x6"),
        ("0.50R_0.50R", "4x4", "4x4"),
        ("0.50R_0.50R", "5x4", "5x4"),
        ("0.50R_0.25R", "4x4", "4x4"),
    ]:
        polish_targets.add(item)

    m6_rows: List[Dict[str, Any]] = []
    assets_d = t2_dir / "m6_assets"
    for mat_name in mats:
        mat = load_pbr_material(mat_name, size=size, pbr_root=pbr_root, seed=cfg.data_seed)
        for seed in seeds:
            for rtag, b0, b1 in sorted(polish_targets):
                bnd = trained_bundles[(mat_name, seed, rtag)]
                dec_d, g0_d, g1_d = bnd["dec"], bnd["g0"], bnd["g1"]
                pinfo = build_candidate_pool_for_grids(
                    dec_d, g0_d, g1_d, mat, block0=b0, block1=b1,
                    quality=cfg.astc_quality, num_candidates=11, cache=cache,
                    astc_codec=codec, device=device,
                )
                sel = select_blocks_from_pools(
                    dec_d, g0_d, g1_d, mat, pinfo["cands0"], pinfo["cands1"],
                    M_blk0=pinfo["M_blk0"], M_blk1=pinfo["M_blk1"],
                    block0=b0, block1=b1, selection_mode="material_true", device=device,
                )
                dec_ft, _ = fine_tune_decoder_post_astc(
                    dec_d, sel["g0_comp"], sel["g1_comp"], mat, steps=800, seed=seed, device=device
                )
                odir = assets_d / f"{mat_name}_s{seed}_{rtag}_{b0}_{b1}"
                odir.mkdir(parents=True, exist_ok=True)
                p0, p1 = odir / "grid0.astc", odir / "grid1.astc"
                p0.write_bytes(sel["raw0"])
                p1.write_bytes(sel["raw1"])
                dec_path = odir / "decoder.npz"
                dec_bytes = _export_decoder_npz(dec_ft, dec_path)

                c0_v = OfficialASTCCodec(block=b0, quality=cfg.astc_quality, astcenc_path=codec.executable)
                c1_v = OfficialASTCCodec(block=b1, quality=cfg.astc_quality, astcenc_path=codec.executable)
                u0_v, _ = c0_v.decode_file_to_rgba(p0, color_profile="linear")
                u1_v, _ = c1_v.decode_file_to_rgba(p1, color_profile="linear")
                g0_v = uint8_to_feature_np(u0_v, DEFAULT_QUANT_SPEC, dequant_mode="official")
                g1_v = uint8_to_feature_np(u1_v, DEFAULT_QUANT_SPEC, dequant_mode="official")

                rec_ft = decode_grids_with_decoder(dec_ft, g0_v, g1_v, size, size, device=device)
                ev = evaluate_pbr_all_psnrs(mat, rec_ft, compute_ssim=True, with_render=True)
                subpix_p = _eval_subpixel_psnr(dec_ft, g0_v, g1_v, mat, device=device)
                bf = compute_unified_byte_accounting(
                    astc_path0=p0, astc_path1=p1,
                    decoder_stats=dec_ft.complexity_stats(),
                    decoder_file_bytes=dec_bytes, metadata_bytes=0,
                    num_pixels=mat.num_pixels, extra_files=[dec_path],
                )
                m6_rows.append({
                    "material": mat_name, "seed": seed, "size": size,
                    "res_pair": rtag, "scale0": bnd["s0"], "scale1": bnd["s1"],
                    "block0": b0, "block1": b1,
                    "fp32_psnr": bnd["fp32_psnr"], "rgba8_psnr": bnd["rgba8_psnr"],
                    "subpixel_psnr": subpix_p,
                    **ev, **bf,
                })
            print(f"[task2] Full M6 polish complete for {mat_name} seed={seed} ({len(polish_targets)} points)", flush=True)

    pd.DataFrame(m6_rows).to_csv(m6_csv, index=False)
    return {"res_sweep_csv": str(res_csv), "res_pareto_m6_csv": str(m6_csv)}
