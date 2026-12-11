"""EXP-006 Task 0: Config, checkpoint reuse, unified accounting, and M0/M6 baseline verification."""

from __future__ import annotations

import copy
import json
import math
import time
import zlib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
import yaml

from .codecs.astc_aware import (
    apply_latent_basis_transform,
    decode_grids_with_decoder,
    export_and_eval_custom_grids,
    fine_tune_decoder_post_astc,
    select_astc_block_candidates,
    train_fntc_regularized,
)
from .codecs.astc_codec import OfficialASTCCodec, expected_astc_payload_bytes, parse_astc_header
from .data.pbr import DEFAULT_PBR_ROOT, MaterialSet, load_pbr_material
from .exp005 import _load_fntc_checkpoint, _save_fntc_checkpoint
from .exp005_rd_filtering import (
    compute_astc_mip_chain_payload_bytes,
    compute_zlib9_size,
    evaluate_pbr_shaded_rendering,
)
from .fntc_train import FNTCTrainSpec, train_fntc_model
from .models.fntc import (
    DEFAULT_QUANT_SPEC,
    FNTCDecoder,
    FNTCModel,
    _export_decoder_npz,
    feature_to_uint8_np,
    uint8_to_feature_np,
)
from .pbr_metrics import evaluate_pbr_reconstruction

_REPO_ROOT = Path(__file__).resolve().parents[3]


@dataclass
class EXP006Config:
    name: str = "exp006_rd_optimization"
    description: str = ""
    pbr_root: str = str(DEFAULT_PBR_ROOT)
    exp004_root: str = str(_REPO_ROOT / "runs" / "exp004_fntc")
    exp005_root: str = str(_REPO_ROOT / "runs" / "exp005_decoder_aware_astc")
    output_dir: str = str(_REPO_ROOT / "runs")
    data_seed: int = 0
    phase1_materials: List[str] = field(
        default_factory=lambda: ["stone_paving070", "composite_rusty_metal", "ground_068"]
    )
    all_materials: List[str] = field(
        default_factory=lambda: [
            "ground_068", "stone_paving070", "brick_092",
            "fabric_084", "composite_rusty_metal", "metal_plates013",
        ]
    )
    unseen_materials: List[str] = field(
        default_factory=lambda: ["wood_098", "leather_037", "composite_planks037a"]
    )
    seeds: List[int] = field(default_factory=lambda: [0, 1, 2])
    astc_quality: str = "medium"
    all_14_astc_blocks: List[str] = field(
        default_factory=lambda: [
            "4x4", "5x4", "5x5", "6x5", "6x6", "8x5", "8x6",
            "8x8", "10x5", "10x6", "10x8", "10x10", "12x10", "12x12",
        ]
    )
    resolution_pairs: List[List[float]] = field(
        default_factory=lambda: [
            [1.0, 1.0], [1.0, 0.75], [1.0, 0.5], [1.0, 0.25],
            [0.75, 0.75], [0.75, 0.5], [0.5, 0.5], [0.5, 0.25],
        ]
    )
    main_configs: List[Dict[str, Any]] = field(default_factory=list)
    ext_configs: List[Dict[str, Any]] = field(default_factory=list)
    train_by_size: Dict[int, Dict[str, Any]] = field(default_factory=dict)

    @classmethod
    def load(cls, path: str | Path) -> "EXP006Config":
        p = Path(path).resolve()
        with open(p, "r", encoding="utf-8") as fh:
            d = dict(yaml.safe_load(fh))
        raw_pbr = Path(d.get("pbr_root", "../datasets/pbr_exp003"))
        if not raw_pbr.is_absolute():
            cand = (p.parent.parent / raw_pbr).resolve()
            if not cand.exists() and DEFAULT_PBR_ROOT.exists():
                cand = DEFAULT_PBR_ROOT
            d["pbr_root"] = str(cand)
        for key in ("exp004_root", "exp005_root", "output_dir"):
            if key in d and not Path(d[key]).is_absolute():
                d[key] = str((_REPO_ROOT / d[key]).resolve())
        if "train_by_size" in d:
            d["train_by_size"] = {int(k): dict(v) for k, v in d["train_by_size"].items()}
        return cls(**d)

    def train_spec_for_size(self, size: int, **overrides: Any) -> FNTCTrainSpec:
        raw = dict(self.train_by_size[int(size)])
        raw.update(overrides)
        return FNTCTrainSpec(**raw)


def exp006_root(cfg: EXP006Config) -> Path:
    r = Path(cfg.output_dir) / cfg.name
    r.mkdir(parents=True, exist_ok=True)
    return r


# --------------------------------------------------------------------------------------
# 1. Unified Evaluation & Accounting (Task 0 Corrections)
# --------------------------------------------------------------------------------------

def evaluate_pbr_all_psnrs(
    mat: MaterialSet,
    recon: np.ndarray,
    *,
    compute_ssim: bool = True,
    with_render: bool = False,
) -> Dict[str, Any]:
    """Compute all 4 PSNR definitions + per-map metrics + optional Cook-Torrance render metrics."""
    ev = evaluate_pbr_reconstruction(mat, recon, compute_ssim=compute_ssim)
    per_ch = ev.get("per_channel", [])
    ch_psnrs = [float(x["psnr"]) for x in per_ch if math.isfinite(float(x["psnr"]))]
    mean_ch_psnr = float(np.mean(ch_psnrs)) if ch_psnrs else float("nan")

    per_map = ev.get("per_map", {})
    ssim_vals = [float(v["ssim"]) for v in per_map.values() if "ssim" in v and math.isfinite(float(v["ssim"]))]
    albedo_m = per_map.get("albedo", {})
    normal_m = per_map.get("normal", {})
    rough_m = per_map.get("roughness", {})
    metal_m = per_map.get("metalness", per_map.get("metallic", {}))
    ao_m = per_map.get("ao", {})
    height_m = per_map.get("height", {})

    out: Dict[str, Any] = {
        "out_channels": int(mat.num_channels),
        # Explicitly separated PSNR definitions (Task 0):
        # 1) global_mse_psnr == channel_weighted_psnr: 10*log10(1 / mean_{y,x,c}((T-T_hat)^2))
        "global_mse_psnr": float(ev["overall"]["channel_weighted_psnr"]),
        "channel_weighted_psnr": float(ev["overall"]["channel_weighted_psnr"]),
        # 2) mean_channel_psnr: unweighted arithmetic average of individual channel PSNRs
        "mean_channel_psnr": mean_ch_psnr,
        # 3) macro_map_psnr: unweighted average of semantic map PSNRs
        "macro_map_psnr": float(ev["overall"]["macro_map_psnr"]),
        # 4) semantic_weighted_psnr: 0.35 Albedo + 0.35 Normal + 0.30 MeanScalars
        "semantic_weighted_psnr": float(ev["overall"]["semantic_weighted_psnr"]),
        "mean_ssim": float(np.mean(ssim_vals)) if ssim_vals else float("nan"),
        "albedo_psnr": float(albedo_m.get("psnr", float("nan"))),
        "albedo_psnr_linear": float(albedo_m.get("psnr_linear", float("nan"))),
        "albedo_ssim": float(albedo_m.get("ssim", float("nan"))),
        "normal_psnr": float(normal_m.get("psnr", float("nan"))),
        "normal_ang_mean_deg": float(normal_m.get("ang_mean_deg", float("nan"))),
        "normal_ang_p95_deg": float(normal_m.get("ang_p95_deg", float("nan"))),
        "roughness_psnr": float(rough_m.get("psnr", float("nan"))),
        "metalness_psnr": float(metal_m.get("psnr", float("nan"))),
        "ao_psnr": float(ao_m.get("psnr", float("nan"))),
        "height_psnr": float(height_m.get("psnr", float("nan"))),
    }
    if with_render:
        out.update(evaluate_pbr_shaded_rendering(mat, recon, compute_ssim=compute_ssim))
    return out


def compute_unified_byte_accounting(
    *,
    astc_path0: Optional[Path] = None,
    astc_path1: Optional[Path] = None,
    raw_bytes0: Optional[bytes] = None,
    raw_bytes1: Optional[bytes] = None,
    decoder_stats: Dict[str, Any],
    decoder_file_bytes: int = 0,
    metadata_bytes: int = 0,
    num_pixels: int,
    extra_files: Sequence[Path] = (),
) -> Dict[str, Any]:
    """Unified exact storage accounting separating GPU payload, disk package, mip chain, and zlib-9."""
    if raw_bytes0 is None:
        assert astc_path0 is not None
        raw_bytes0 = astc_path0.read_bytes()
    if raw_bytes1 is None:
        assert astc_path1 is not None
        raw_bytes1 = astc_path1.read_bytes()

    h0 = parse_astc_header(raw_bytes0)
    h1 = parse_astc_header(raw_bytes1)
    exp0 = expected_astc_payload_bytes(h0.width, h0.height, h0.block)
    exp1 = expected_astc_payload_bytes(h1.width, h1.height, h1.block)
    all_valid = (h0.payload_bytes == exp0) and (h1.payload_bytes == exp1)

    feat_payload = int(h0.payload_bytes + h1.payload_bytes)
    feat_container = int(len(raw_bytes0) + len(raw_bytes1))

    dec_params = int(decoder_stats["decoder_params"])
    dec_fp32 = int(decoder_stats["decoder_bytes_fp32"])
    dec_fp16 = int(decoder_stats["decoder_bytes_fp16"])

    # GPU runtime payload (Mip 0)
    rt_fp32 = feat_payload + dec_fp32 + int(metadata_bytes)
    rt_fp16 = feat_payload + dec_fp16 + int(metadata_bytes)

    # Full ASTC Mip Chain GPU payload (Mip 0 down to 1x1 for both grids)
    mip_feat = int(
        compute_astc_mip_chain_payload_bytes(h0.width, h0.height, h0.block)
        + compute_astc_mip_chain_payload_bytes(h1.width, h1.height, h1.block)
    )
    mip_rt_fp16 = mip_feat + dec_fp16 + int(metadata_bytes)

    # Disk package bytes (.astc headers + serialized decoder.npz + metadata)
    if decoder_file_bytes <= 0:
        decoder_file_bytes = dec_fp32
    pkg_bytes = feat_container + int(decoder_file_bytes) + int(metadata_bytes)

    # Secondary lossless zlib-9 compressed package bytes
    blob = raw_bytes0 + raw_bytes1
    for fp in extra_files:
        if Path(fp).exists():
            blob += Path(fp).read_bytes()
    zlib9_bytes = len(zlib.compress(blob, level=9))

    return {
        "grid0_shape": f"{h0.height}x{h0.width}",
        "grid1_shape": f"{h1.height}x{h1.width}",
        "block0": h0.block,
        "block1": h1.block,
        "all_valid_128bit": bool(all_valid),
        "decoder_params": dec_params,
        "decoder_bytes_fp32": dec_fp32,
        "decoder_bytes_fp16": dec_fp16,
        "decoder_macs_per_texel": int(decoder_stats.get("decoder_macs_per_texel", 0)),
        "decoder_flops_per_texel": int(decoder_stats.get("decoder_flops_per_texel", 0)),
        "decoder_extra_scalar_ops": int(decoder_stats.get("decoder_extra_scalar_ops", 0)),
        "metadata_bytes": int(metadata_bytes),
        "feature_payload_bytes": feat_payload,
        "feature_container_bytes": feat_container,
        "total_runtime_bytes_fp32": int(rt_fp32),
        "total_runtime_bytes_fp16": int(rt_fp16),
        "total_runtime_bytes": int(rt_fp32),  # compat alias with EXP-005
        "total_package_bytes": int(pkg_bytes),
        "mip_chain_feature_bytes": int(mip_feat),
        "mip_chain_payload_bytes": int(mip_rt_fp16),
        "total_zlib9_bytes": int(zlib9_bytes),
        "bpp_feature_only": 8.0 * float(feat_payload) / float(num_pixels),
        "bpp_runtime": 8.0 * float(rt_fp32) / float(num_pixels),
        "bpp_runtime_fp16": 8.0 * float(rt_fp16) / float(num_pixels),
        "bpp_package": 8.0 * float(pkg_bytes) / float(num_pixels),
        "bpp_mip_chain": 8.0 * float(mip_rt_fp16) / float(num_pixels),
        "bpp_zlib9": 8.0 * float(zlib9_bytes) / float(num_pixels),
    }


# --------------------------------------------------------------------------------------
# 2. Checkpoint Reuse & Training Helpers (Reusing EXP-004 & EXP-005 Caches!)
# --------------------------------------------------------------------------------------

def get_or_train_m0_checkpoint(
    cfg: EXP006Config,
    mat: MaterialSet,
    preset: str,
    seed: int,
    *,
    activation: str = "hard_swish",
) -> Tuple[FNTCModel, Path]:
    """Reuse EXP-004 / EXP-005 M0 checkpoints cleanly before training fresh."""
    exp4 = Path(cfg.exp004_root)
    exp5 = Path(cfg.exp005_root)
    sz = mat.height

    candidates = []
    if activation == "hard_swish":
        candidates.append(exp4 / "task1_models" / f"{mat.name}__sz{sz}__{preset}__s{seed}")
    else:
        candidates.append(exp4 / "task2_models" / f"{mat.name}__sz{sz}__{preset}__{activation}__s{seed}")
    candidates.append(exp5 / "base_models" / f"{mat.name}__sz{sz}__{preset}__{activation}__s{seed}")
    cand6 = exp006_root(cfg) / "models_m0" / f"{mat.name}__sz{sz}__{preset}__{activation}__s{seed}"
    candidates.append(cand6)

    for c in candidates:
        if (c / "model.pt").exists():
            m, _ = _load_fntc_checkpoint(c)
            return m, c

    device = "cuda" if torch.cuda.is_available() else "cpu"
    spec = cfg.train_spec_for_size(sz, device=device)
    model = FNTCModel(
        height=sz, width=mat.width, out_channels=mat.num_channels,
        preset=preset, activation=activation, use_grid_sample=True, seed=seed,
    )
    out = train_fntc_model(model, mat, spec, seed=seed)
    _save_fntc_checkpoint(model, out, cand6)
    return model.cpu().eval(), cand6


def get_or_train_m2_checkpoint(
    cfg: EXP006Config,
    mat: MaterialSet,
    preset: str,
    block: str,
    seed: int,
    *,
    reg_type: str = "endpoint_fit",
    reg_weight: float = 0.05,
) -> Tuple[FNTCModel, Path]:
    """Reuse EXP-005 M2 endpoint_fit checkpoints cleanly before training fresh."""
    exp5 = Path(cfg.exp005_root)
    sz = mat.height
    cands = []
    if reg_type == "endpoint_fit" and abs(reg_weight - 0.05) < 1e-8:
        cands.append(exp5 / "phase3_m2_models" / f"{mat.name}__sz{sz}__{preset}__blk{block}__s{seed}")
        if sz == 512 and preset == "performance" and block == "6x6" and seed == 0:
            cands.append(exp5 / "m2_sweep_models" / f"{mat.name}__perf_6x6__endpoint_fit_w0.05__s0")
    cand6 = (
        exp006_root(cfg)
        / "models_m2"
        / f"{mat.name}__sz{sz}__{preset}__blk{block}__{reg_type}_w{reg_weight}__s{seed}"
    )
    cands.append(cand6)

    for c in cands:
        if (c / "model.pt").exists():
            m, _ = _load_fntc_checkpoint(c)
            return m, c

    device = "cuda" if torch.cuda.is_available() else "cpu"
    spec = cfg.train_spec_for_size(sz, device=device)
    model = FNTCModel(
        height=sz, width=mat.width, out_channels=mat.num_channels,
        preset=preset, activation="hard_swish", use_grid_sample=True, seed=seed,
    )
    out = train_fntc_regularized(
        model, mat, spec, reg_type=reg_type, reg_weight=reg_weight, reg_block=block, seed=seed
    )
    _save_fntc_checkpoint(model, out, cand6)
    return model.cpu().eval(), cand6


# --------------------------------------------------------------------------------------
# 3. Task 0 Verification: Regenerate M6 & Audit Accounting on Phase 1 Materials
# --------------------------------------------------------------------------------------

def run_task0_verify_baseline(
    cfg: EXP006Config,
    root: Path,
    *,
    skip_existing: bool = True,
) -> Dict[str, Any]:
    """Verify exact M0/M6 regeneration from EXP-005 code + corrected Task 0 accounting."""
    out_csv = root / "task0_baseline_audit.csv"
    if skip_existing and out_csv.exists():
        return {"task0_csv": str(out_csv)}

    pbr_root = Path(cfg.pbr_root)
    codec = OfficialASTCCodec(quality=cfg.astc_quality)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    qspec = DEFAULT_QUANT_SPEC
    assets_root = root / "task0_verify_assets"
    assets_root.mkdir(parents=True, exist_ok=True)

    rows: List[Dict[str, Any]] = []
    # Verify regeneration on phase1_materials (3 mats) x main_configs (seed 0) AND audit all 6 mats from EXP-005 csv
    for cspec in cfg.main_configs:
        sz = int(cspec["size"])
        preset = str(cspec["preset"])
        blk = str(cspec["block"])
        cname = str(cspec["name"])
        for mat_name in cfg.phase1_materials:
            mat = load_pbr_material(mat_name, size=sz, pbr_root=pbr_root, seed=cfg.data_seed)
            m0_mod, _ = get_or_train_m0_checkpoint(cfg, mat, preset, 0)
            m2_mod, _ = get_or_train_m2_checkpoint(cfg, mat, preset, blk, 0)
            g0_0, g1_0 = m0_mod.grids[0].detach().numpy(), m0_mod.grids[1].detach().numpy()
            g0_2, g1_2 = m2_mod.grids[0].detach().numpy(), m2_mod.grids[1].detach().numpy()

            # M0
            m0_dir = assets_root / f"{mat_name}__{cname}__s0" / "M0"
            _, rec_m0, _, [p0_m0, p1_m0] = export_and_eval_custom_grids(
                g0_0, g1_0, m0_mod.decoder, mat, m0_dir, block0=blk, quality=cfg.astc_quality,
                preset=preset, astc_codec=codec, device=device,
            )
            ev0 = evaluate_pbr_all_psnrs(mat, rec_m0, compute_ssim=True, with_render=True)
            bf0 = compute_unified_byte_accounting(
                astc_path0=p0_m0, astc_path1=p1_m0,
                decoder_stats=m0_mod.decoder.complexity_stats(),
                decoder_file_bytes=(m0_dir / "decoder.npz").stat().st_size,
                metadata_bytes=0, num_pixels=mat.num_pixels,
                extra_files=[m0_dir / "decoder.npz"],
            )
            rows.append({"material": mat_name, "config": cname, "preset": preset, "size": sz, "seed": 0, "method": "M0_regen", **ev0, **bf0})

            # M6: M2 -> M4-D -> M4-C -> M1
            dec_m5, g0_m5, g1_m5, _ = apply_latent_basis_transform(
                m2_mod.decoder, g0_2, g1_2, method="decoder_metric_rotation", mat=mat, device=device
            )
            m5_dir = assets_root / f"{mat_name}__{cname}__s0" / "M5"
            sel_m5 = select_astc_block_candidates(
                dec_m5, g0_m5, g1_m5, mat, m5_dir, block=blk, quality=cfg.astc_quality,
                num_candidates=11, selection_modes=("material_true",), preset=preset,
                astc_codec=codec, device=device,
            )
            mt5 = sel_m5["modes"]["material_true"]
            c_blk = OfficialASTCCodec(block=blk, quality=cfg.astc_quality)
            u0_5, _ = c_blk.decode_file_to_rgba(Path(mt5["p0_path"]), color_profile="linear")
            u1_5, _ = c_blk.decode_file_to_rgba(Path(mt5["p1_path"]), color_profile="linear")
            g0_5d = uint8_to_feature_np(u0_5, qspec, dequant_mode="official")
            g1_5d = uint8_to_feature_np(u1_5, qspec, dequant_mode="official")

            dec_m6, _ = fine_tune_decoder_post_astc(
                dec_m5, g0_5d, g1_5d, mat, steps=800, seed=0, device=device
            )
            m6_dir = assets_root / f"{mat_name}__{cname}__s0" / "M6"
            m6_dir.mkdir(parents=True, exist_ok=True)
            dec_path6 = m6_dir / "decoder.npz"
            dec_file6 = _export_decoder_npz(dec_m6, dec_path6)
            rec_m6 = decode_grids_with_decoder(dec_m6, g0_5d, g1_5d, sz, sz, device=device)
            ev6 = evaluate_pbr_all_psnrs(mat, rec_m6, compute_ssim=True, with_render=True)
            bf6 = compute_unified_byte_accounting(
                astc_path0=Path(mt5["p0_path"]), astc_path1=Path(mt5["p1_path"]),
                decoder_stats=dec_m6.complexity_stats(),
                decoder_file_bytes=dec_file6,
                metadata_bytes=0, num_pixels=mat.num_pixels,
                extra_files=[dec_path6],
            )
            rows.append({"material": mat_name, "config": cname, "preset": preset, "size": sz, "seed": 0, "method": "M6_regen", **ev6, **bf6})

    df = pd.DataFrame(rows)
    df.to_csv(out_csv, index=False)

    # Cross-check exact regeneration against EXP-005 archived phase3_ablation.csv
    exp5_abl_path = _REPO_ROOT / "ntc_lab" / "reports" / "exp005" / "phase3_ablation.csv"
    if exp5_abl_path.exists():
        exp5_abl = pd.read_csv(exp5_abl_path)
        merged = df.copy()
        merged["base_method"] = merged["method"].str.replace("_regen", "")
        ref = exp5_abl[
            (exp5_abl["seed"] == 0)
            & (exp5_abl["material"].isin(cfg.phase1_materials))
            & (exp5_abl["method"].isin(["M0", "M6"]))
        ]
        cmp = merged.merge(
            ref[["material", "config", "method", "channel_weighted_psnr"]],
            left_on=["material", "config", "base_method"],
            right_on=["material", "config", "method"],
            suffixes=("", "_exp005"),
        )
        max_diff = float(np.max(np.abs(cmp["channel_weighted_psnr"] - cmp["channel_weighted_psnr_exp005"]))) if len(cmp) else 0.0
    else:
        cmp = pd.DataFrame()
        max_diff = float("nan")
    print(f"[task0] Verified M0/M6 regeneration across {len(cmp)} pairs; max |dPSNR| vs EXP-005 = {max_diff:.4f} dB", flush=True)
    return {"task0_csv": str(out_csv), "max_regen_diff_db": max_diff}


# --------------------------------------------------------------------------------------
# 4. Shared ASTC Cache & General Asymmetric / Arbitrary-Resolution Candidate Selector
# --------------------------------------------------------------------------------------

class ASTCEncodeCache:
    """Disk-backed deterministic cache avoiding redundant `astcenc` calls on identical uint8 grids."""

    def __init__(self, cache_dir: Optional[Path] = None, quality: str = "medium") -> None:
        self.cache_dir = Path(cache_dir) if cache_dir is not None else None
        if self.cache_dir is not None:
            self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.quality = str(quality)
        self._mem: Dict[str, Tuple[np.ndarray, bytes, float]] = {}
        self.hits = 0
        self.misses = 0

    def _make_key(
        self,
        u8: np.ndarray,
        block: str,
        cw: Optional[Sequence[float]],
        decode_unorm8: bool,
        extra_args: Sequence[str],
    ) -> str:
        import hashlib

        h = hashlib.sha1()
        h.update(u8.shape[0].to_bytes(4, "little"))
        h.update(u8.shape[1].to_bytes(4, "little"))
        h.update(u8.tobytes())
        cw_str = "none" if cw is None else ",".join(f"{float(x):.4f}" for x in cw)
        meta = f"{block}|{self.quality}|{cw_str}|{int(bool(decode_unorm8))}|{' '.join(extra_args)}"
        h.update(meta.encode("utf-8"))
        return h.hexdigest()[:24]

    def encode_and_decode(
        self,
        grid_f32: np.ndarray,
        *,
        block: str,
        cw: Optional[Sequence[float]] = None,
        decode_unorm8: bool = False,
        extra_args: Sequence[str] = (),
        astc_codec: Optional[OfficialASTCCodec] = None,
    ) -> Tuple[np.ndarray, bytes, float]:
        from .codecs.astc_aware import encode_rgba_astc_custom
        import tempfile

        qspec = DEFAULT_QUANT_SPEC
        u8 = feature_to_uint8_np(grid_f32, qspec)
        key = self._make_key(u8, block, cw, decode_unorm8, extra_args)
        if key in self._mem:
            self.hits += 1
            g_d, raw, dt = self._mem[key]
            return g_d, raw, 0.0

        exe = astc_codec.executable if astc_codec is not None else None
        dec_codec = OfficialASTCCodec(block=block, quality=self.quality, astcenc_path=exe)

        if self.cache_dir is not None:
            p_astc = self.cache_dir / f"{key}.astc"
            p_dec = self.cache_dir / f"{key}.npy"
            if p_astc.exists() and p_dec.exists():
                self.hits += 1
                g_d = np.load(p_dec)
                raw = p_astc.read_bytes()
                self._mem[key] = (g_d, raw, 0.0)
                return g_d, raw, 0.0

        self.misses += 1
        if self.cache_dir is not None:
            p_astc = self.cache_dir / f"{key}.astc"
            p_dec = self.cache_dir / f"{key}.npy"
            _, dt = encode_rgba_astc_custom(
                u8, p_astc, block=block, quality=self.quality,
                channel_weights=cw, decode_unorm8=decode_unorm8,
                extra_args=extra_args, astcenc_path=exe,
            )
            u_dec, _ = dec_codec.decode_file_to_rgba(p_astc, color_profile="linear")
            g_d = uint8_to_feature_np(u_dec, qspec, dequant_mode="official")
            raw = p_astc.read_bytes()
            np.save(p_dec, g_d)
        else:
            with tempfile.TemporaryDirectory() as tmpd:
                p_astc = Path(tmpd) / "tmp.astc"
                _, dt = encode_rgba_astc_custom(
                    u8, p_astc, block=block, quality=self.quality,
                    channel_weights=cw, decode_unorm8=decode_unorm8,
                    extra_args=extra_args, astcenc_path=exe,
                )
                u_dec, _ = dec_codec.decode_file_to_rgba(p_astc, color_profile="linear")
                g_d = uint8_to_feature_np(u_dec, qspec, dequant_mode="official")
                raw = p_astc.read_bytes()
        self._mem[key] = (g_d, raw, float(dt))
        return g_d, raw, float(dt)


def _compose_grid_blocks(
    sel: np.ndarray,
    cand_grids: Sequence[np.ndarray],
    gh: int,
    gw: int,
    bx: int,
    by: int,
) -> np.ndarray:
    out = np.empty((gh, gw, 4), dtype=np.float32)
    nby_g, nbx_g = sel.shape
    for byi in range(nby_g):
        ys, ye = byi * by, min(gh, (byi + 1) * by)
        for bxi in range(nbx_g):
            xs, xe = bxi * bx, min(gw, (bxi + 1) * bx)
            out[ys:ye, xs:xe] = cand_grids[int(sel[byi, bxi])][ys:ye, xs:xe]
    return out


def _assemble_blocks_from_cands(
    sel: np.ndarray,
    cands: Sequence[Dict[str, Any]],
) -> bytes:
    from .codecs.astc_inspector import assemble_astc_bytes

    hdr = cands[0]["hdr"]
    out_blk = np.empty_like(cands[0]["blocks"])
    nby_g, nbx_g = sel.shape
    for byi in range(nby_g):
        for bxi in range(nbx_g):
            out_blk[byi, bxi] = cands[int(sel[byi, bxi])]["blocks"][byi, bxi]
    return assemble_astc_bytes(hdr, out_blk)


def build_candidate_pool_for_grids(
    decoder: Any,
    g0_float: np.ndarray,
    g1_float: np.ndarray,
    mat: MaterialSet,
    *,
    block0: str,
    block1: str,
    quality: str = "medium",
    num_candidates: int = 11,
    cache: Optional[ASTCEncodeCache] = None,
    astc_codec: Optional[OfficialASTCCodec] = None,
    extra_cws0: Sequence[Sequence[float]] = (),
    extra_cws1: Sequence[Sequence[float]] = (),
    device: str = "cpu",
) -> Dict[str, Any]:
    """Generate legal ASTC candidate encodings for arbitrary `(block0, block1)` and arbitrary grid resolutions."""
    from .codecs.astc_aware import (
        _normalize_and_clamp_cw4,
        build_astc_candidate_configs,
        compute_local_block_metrics,
    )
    from .codecs.astc_inspector import extract_astc_block_payloads

    if cache is None:
        cache = ASTCEncodeCache(cache_dir=None, quality=quality)

    bm = compute_local_block_metrics(
        decoder, g0_float, g1_float, mat=mat, block0=block0, block1=block1, device=device
    )
    M_blk0 = bm["M_blk0"]
    M_blk1 = bm["M_blk1"]
    M_glob = np.array(bm["M_global_8x8"], dtype=np.float64)
    diag8 = np.maximum(np.diag(M_glob), 1e-12)
    cw0 = _normalize_and_clamp_cw4(diag8[:4])
    cw1 = _normalize_and_clamp_cw4(diag8[4:])
    cfgs0, cfgs1 = build_astc_candidate_configs(
        cw0, cw1, M_glob, M_blk0=M_blk0, M_blk1=M_blk1, num_candidates=num_candidates, quality=quality
    )
    for idx_e, ecw in enumerate(extra_cws0):
        cfgs0.append({"tag": f"extra_err{idx_e}", "cw": list(ecw), "decode_unorm8": False, "extra": []})
    for idx_e, ecw in enumerate(extra_cws1):
        cfgs1.append({"tag": f"extra_err{idx_e}", "cw": list(ecw), "decode_unorm8": False, "extra": []})

    t0 = time.perf_counter()
    cands0: List[Dict[str, Any]] = []
    cands1: List[Dict[str, Any]] = []
    for cfg_c in cfgs0:
        g_d, raw, dt = cache.encode_and_decode(
            g0_float, block=block0, cw=cfg_c["cw"],
            decode_unorm8=cfg_c["decode_unorm8"], extra_args=cfg_c["extra"], astc_codec=astc_codec,
        )
        hdr, blks = extract_astc_block_payloads(raw)
        cands0.append({"cfg": cfg_c, "hdr": hdr, "blocks": blks, "grid": g_d, "encode_s": dt})

    for cfg_c in cfgs1:
        g_d, raw, dt = cache.encode_and_decode(
            g1_float, block=block1, cw=cfg_c["cw"],
            decode_unorm8=cfg_c["decode_unorm8"], extra_args=cfg_c["extra"], astc_codec=astc_codec,
        )
        hdr, blks = extract_astc_block_payloads(raw)
        cands1.append({"cfg": cfg_c, "hdr": hdr, "blocks": blks, "grid": g_d, "encode_s": dt})

    return {
        "cands0": cands0,
        "cands1": cands1,
        "M_blk0": M_blk0,
        "M_blk1": M_blk1,
        "M_global_8x8": M_glob,
        "pool_seconds": float(time.perf_counter() - t0),
    }


def select_blocks_from_pools(
    decoder: Any,
    g0_float: np.ndarray,
    g1_float: np.ndarray,
    mat: MaterialSet,
    cands0: Sequence[Dict[str, Any]],
    cands1: Sequence[Dict[str, Any]],
    *,
    M_blk0: Optional[np.ndarray] = None,
    M_blk1: Optional[np.ndarray] = None,
    block0: str,
    block1: str,
    selection_mode: str = "material_true",
    init_sel0: Optional[np.ndarray] = None,
    init_sel1: Optional[np.ndarray] = None,
    device: str = "cuda",
) -> Dict[str, Any]:
    """Select optimal blocks per-grid from candidate pools supporting asymmetric `(block0, block1)`
    and arbitrary `(H0,W0), (H1,W1)` with exact 2x2 checkerboard bilinear halo coupling.
    """
    from .models.fntc import make_texel_center_uvs, sample_bilinear_repeat

    bx0, by0 = [int(x) for x in block0.lower().split("x")]
    bx1, by1 = [int(x) for x in block1.lower().split("x")]
    gh0, gw0 = g0_float.shape[:2]
    gh1, gw1 = g1_float.shape[:2]
    nby0, nbx0 = cands0[0]["blocks"].shape[:2]
    nby1, nbx1 = cands1[0]["blocks"].shape[:2]
    h, w, c_out = mat.height, mat.width, mat.num_channels

    grids0 = [c["grid"] for c in cands0]
    grids1 = [c["grid"] for c in cands1]

    def _pick_quad(g_ref: np.ndarray, cands: Sequence[Dict[str, Any]], M_b: Optional[np.ndarray], bx: int, by: int, nby_g: int, nbx_g: int) -> np.ndarray:
        gh, gw = g_ref.shape[:2]
        sc = np.zeros((len(cands), nby_g, nbx_g), dtype=np.float64)
        for ci, c in enumerate(cands):
            err = c["grid"].astype(np.float64) - g_ref.astype(np.float64)
            for byi in range(nby_g):
                ys, ye = byi * by, min(gh, (byi + 1) * by)
                for bxi in range(nbx_g):
                    xs, xe = bxi * bx, min(gw, (bxi + 1) * bx)
                    e = err[ys:ye, xs:xe].reshape(-1, 4)
                    if M_b is None:
                        sc[ci, byi, bxi] = float(np.mean(np.sum(e * e, axis=1)))
                    else:
                        sc[ci, byi, bxi] = float(np.mean(np.einsum("ki,ij,kj->k", e, M_b[byi, bxi], e)))
        return np.argmin(sc, axis=0).astype(np.int32)

    t0 = time.perf_counter()
    if selection_mode == "latent_mse":
        sel0 = _pick_quad(g0_float, cands0, None, bx0, by0, nby0, nbx0)
        sel1 = _pick_quad(g1_float, cands1, None, bx1, by1, nby1, nbx1)
    elif selection_mode == "decoder_quad":
        sel0 = _pick_quad(g0_float, cands0, M_blk0, bx0, by0, nby0, nbx0)
        sel1 = _pick_quad(g1_float, cands1, M_blk1, bx1, by1, nby1, nbx1)
    elif selection_mode == "material_true":
        sel0 = init_sel0.copy() if init_sel0 is not None else _pick_quad(g0_float, cands0, M_blk0, bx0, by0, nby0, nbx0)
        sel1 = init_sel1.copy() if init_sel1 is not None else _pick_quad(g1_float, cands1, M_blk1, bx1, by1, nby1, nbx1)

        dev = torch.device(device if (device == "cpu" or torch.cuda.is_available()) else "cpu")
        dec_dev = copy.deepcopy(decoder).to(dev).eval()
        gt_flat = torch.from_numpy(mat.tensor.astype(np.float32)).to(dev).reshape(h * w, c_out)
        uv_all = make_texel_center_uvs(h, w, device=dev)

        def _sample_feat(g_np: np.ndarray) -> torch.Tensor:
            tg = torch.from_numpy(g_np).to(dev)
            if g_np.shape[0] == h and g_np.shape[1] == w:
                return tg.reshape(-1, 4)
            return sample_bilinear_repeat(tg, uv_all)

        def _update_grid_blocks(
            active_cands: Sequence[Dict[str, Any]],
            sel_active: np.ndarray,
            gh_a: int, gw_a: int, bx_a: int, by_a: int, nby_a: int, nbx_a: int,
            z_fixed: torch.Tensor,
            is_grid0: bool,
        ) -> np.ndarray:
            grids_a = [c["grid"] for c in active_cands]
            cur_g = _compose_grid_blocks(sel_active, grids_a, gh_a, gw_a, bx_a, by_a)
            if gh_a == h and gw_a == w:
                # Texel-aligned: zero cross-block bilinear coupling!
                err_c = np.zeros((len(active_cands), nby_a, nbx_a), dtype=np.float64)
                for ci, c in enumerate(active_cands):
                    za = _sample_feat(c["grid"])
                    z_in = torch.cat([za, z_fixed], dim=-1) if is_grid0 else torch.cat([z_fixed, za], dim=-1)
                    pred = dec_dev(z_in).clamp(0.0, 1.0)
                    px_err = torch.mean((pred - gt_flat) ** 2, dim=-1).reshape(h, w).cpu().numpy()
                    for byi in range(nby_a):
                        ys, ye = byi * by_a, min(h, (byi + 1) * by_a)
                        for bxi in range(nbx_a):
                            xs, xe = bxi * bx_a, min(w, (bxi + 1) * bx_a)
                            err_c[ci, byi, bxi] = float(np.mean(px_err[ys:ye, xs:xe]))
                return np.argmin(err_c, axis=0).astype(np.int32)

            # Resampled grid: 4 checkerboard phases respecting exact bilinear border + support
            scale_y = h / float(gh_a)
            scale_x = w / float(gw_a)
            pad_y = max(1, int(math.ceil(scale_y)))
            pad_x = max(1, int(math.ceil(scale_x)))
            for par_y in (0, 1):
                for par_x in (0, 1):
                    best_err = np.full((nby_a, nbx_a), float("inf"), dtype=np.float64)
                    best_ci = sel_active.copy()
                    for ci, c in enumerate(active_cands):
                        trial = cur_g.copy()
                        for byi in range(par_y, nby_a, 2):
                            ys, ye = byi * by_a, min(gh_a, (byi + 1) * by_a)
                            for bxi in range(par_x, nbx_a, 2):
                                xs, xe = bxi * bx_a, min(gw_a, (bxi + 1) * bx_a)
                                trial[ys:ye, xs:xe] = c["grid"][ys:ye, xs:xe]
                        za = _sample_feat(trial)
                        z_in = torch.cat([za, z_fixed], dim=-1) if is_grid0 else torch.cat([z_fixed, za], dim=-1)
                        pred = dec_dev(z_in).clamp(0.0, 1.0)
                        px_err = torch.mean((pred - gt_flat) ** 2, dim=-1).reshape(h, w).cpu().numpy()
                        for byi in range(par_y, nby_a, 2):
                            mys = max(0, int(math.floor(byi * by_a * scale_y)) - pad_y)
                            mye = min(h, int(math.ceil((byi + 1) * by_a * scale_y)) + pad_y)
                            for bxi in range(par_x, nbx_a, 2):
                                mxs = max(0, int(math.floor(bxi * bx_a * scale_x)) - pad_x)
                                mxe = min(w, int(math.ceil((bxi + 1) * bx_a * scale_x)) + pad_x)
                                val = float(np.mean(px_err[mys:mye, mxs:mxe]))
                                if val < best_err[byi, bxi]:
                                    best_err[byi, bxi] = val
                                    best_ci[byi, bxi] = ci
                    for byi in range(par_y, nby_a, 2):
                        for bxi in range(par_x, nbx_a, 2):
                            sel_active[byi, bxi] = best_ci[byi, bxi]
                    cur_g = _compose_grid_blocks(sel_active, grids_a, gh_a, gw_a, bx_a, by_a)
            return sel_active

        with torch.no_grad():
            g1_cur = _compose_grid_blocks(sel1, grids1, gh1, gw1, bx1, by1)
            z1_cur = _sample_feat(g1_cur)
            sel0 = _update_grid_blocks(cands0, sel0, gh0, gw0, bx0, by0, nby0, nbx0, z1_cur, True)
            g0_cur = _compose_grid_blocks(sel0, grids0, gh0, gw0, bx0, by0)
            z0_cur = _sample_feat(g0_cur)
            sel1 = _update_grid_blocks(cands1, sel1, gh1, gw1, bx1, by1, nby1, nbx1, z0_cur, False)
            g1_cur = _compose_grid_blocks(sel1, grids1, gh1, gw1, bx1, by1)
            z1_cur = _sample_feat(g1_cur)
            sel0 = _update_grid_blocks(cands0, sel0, gh0, gw0, bx0, by0, nby0, nbx0, z1_cur, True)
    else:
        raise ValueError(f"Unknown selection_mode {selection_mode!r}")

    select_s = float(time.perf_counter() - t0)
    raw0 = _assemble_blocks_from_cands(sel0, cands0)
    raw1 = _assemble_blocks_from_cands(sel1, cands1)
    g0_comp = _compose_grid_blocks(sel0, grids0, gh0, gw0, bx0, by0)
    g1_comp = _compose_grid_blocks(sel1, grids1, gh1, gw1, bx1, by1)
    return {
        "sel0": sel0,
        "sel1": sel1,
        "raw0": raw0,
        "raw1": raw1,
        "g0_comp": g0_comp,
        "g1_comp": g1_comp,
        "select_seconds": select_s,
    }

