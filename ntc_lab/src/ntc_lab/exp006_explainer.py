"""EXP-006 Task 10: Interactive Research Lab Data & PNG Asset Exporter (`exp006_lab.html`)."""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
from PIL import Image
import torch

from .codecs.astc_aware import decode_grids_with_decoder
from .codecs.astc_codec import OfficialASTCCodec
from .codecs.astc_inspector import decode_astc_bytes_python, extract_astc_block_payloads, parse_astc_block_128bit
from .data.pbr import load_pbr_material
from .exp005_rd_filtering import render_pbr_cook_torrance
from .exp006_astc_block_opt import decode_editable_block_u8, parse_editable_block_128bit
from .exp006_baseline import EXP006Config, get_or_train_m0_checkpoint
from .models.fntc import DEFAULT_QUANT_SPEC, FNTCDecoder, _load_decoder_from_npz, uint8_to_feature_np


def _save_rgb_png(arr01: np.ndarray, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    u8 = np.clip(np.round(arr01.astype(np.float64) * 255.0), 0.0, 255.0).astype(np.uint8)
    Image.fromarray(u8, mode="RGB").save(path, compress_level=6)


def _err_heatmap_rgb(err_deg: np.ndarray, max_deg: float = 15.0) -> np.ndarray:
    v = np.clip(err_deg.astype(np.float64) / max_deg, 0.0, 1.0)
    r = np.clip(1.6 * v - 0.05, 0.0, 1.0)
    g = np.clip(2.0 * (v - 0.38), 0.0, 1.0)
    b = np.clip(np.where(v < 0.45, v * 1.3, 0.6 - (v - 0.45) * 1.1), 0.0, 1.0)
    return np.stack([r, g, b], axis=-1)


def _load_npz_decoder(npz_path: Path, out_dim: int, activation: str = "hard_swish") -> FNTCDecoder:
    return _load_decoder_from_npz({"out_channels": out_dim, "activation": activation}, npz_path, device="cpu")


def export_exp006_explainer(
    cfg: EXP006Config,
    run_root: Path,
    *,
    docs_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    repo_root = Path(__file__).resolve().parents[3]
    out_docs = Path(docs_dir) if docs_dir is not None else (repo_root / "docs" / "explainer")
    assets_dir = out_docs / "exp006_assets"
    assets_dir.mkdir(parents=True, exist_ok=True)
    pbr_root = Path(cfg.pbr_root)
    qspec = DEFAULT_QUANT_SPEC
    device = "cuda" if torch.cuda.is_available() else "cpu"

    def _safe_records(csv_path: Path) -> List[Dict[str, Any]]:
        if not csv_path.exists():
            return []
        df = pd.read_csv(csv_path)
        return json.loads(df.to_json(orient="records"))

    data: Dict[str, Any] = {
        "meta": {
            "materials": list(cfg.all_materials),
            "phase1_materials": list(cfg.phase1_materials),
            "unseen_materials": list(cfg.unseen_materials),
            "all_14_blocks": list(cfg.all_14_astc_blocks),
            "resolution_pairs": list(cfg.resolution_pairs),
            "simulation_note": "RTX 5060 lacks hardware ASTC sampler; all ASTC metrics use real official astcenc v5.3.0 bitstreams + CPU/GPU reference bilinear/trilinear simulation.",
        },
        # Page A: Tested points only! Untested configs compute exact theoretical payload in JS without predicting PSNR.
        "page_a_rate_sweep": _safe_records(run_root / "task1_rate_alloc/rate_alloc_14x14_sweep.csv"),
        "page_a_rate_m6": _safe_records(run_root / "task1_rate_alloc/rate_alloc_pareto_m6.csv"),
        "page_a_res_sweep": _safe_records(run_root / "task2_resolution_budget/res_x_block_sweep.csv"),
        "page_a_res_m6": _safe_records(run_root / "task2_resolution_budget/res_pareto_m6.csv"),
        "page_a_adaptive": _safe_records(run_root / "task1_rate_alloc/rate_alloc_adaptive_comparison.csv"),
        # Page B: Latent Transform Isolation & Search
        "page_b_mech": _safe_records(run_root / "task3_latent_opt/latent_mechanism_isolation.csv"),
        "page_b_search": _safe_records(run_root / "task3_latent_opt/latent_search_optimizers.csv"),
        "page_b_corr": _safe_records(run_root / "task3_latent_opt/latent_surrogate_correlations.csv"),
        # Page C: Alternating Optimization Curves & Summary
        "page_c_curves": _safe_records(run_root / "task4_alternating/alternating_curves.csv"),
        "page_c_summary": _safe_records(run_root / "task4_alternating/alternating_summary.csv"),
        # Page D: Real 128-bit ASTC Block Inspector (M6 vs Task 5 Block Opt)
        "page_d_ablation": _safe_records(run_root / "task5_block_opt/block_opt_ablation.csv"),
        "page_d_blocks": {},
        # Page E: Track A & Track B Decoders
        "page_e_decoders": _safe_records(run_root / "task6_decoders/decoders_track_ab.csv"),
        # Page F: Master Dashboard (Task 7 + Task 8/9 + Visual Assets)
        "page_f_multiscale": _safe_records(run_root / "task7_multiscale/multiscale_filtering.csv"),
        "page_f_validation": _safe_records(run_root / "task8_9_validation/extended_validation_all.csv"),
        "page_f_direct_astc": _safe_records(run_root / "task8_9_validation/direct_astc_all_materials.csv"),
        "page_f_presets": _safe_records(run_root / "task8_9_validation/optimizer_presets_bench.csv"),
        "page_f_visuals": {},
    }

    # Export real ASTC block payloads for Page D (top high-error & interesting blocks from Task 5)
    codec6 = OfficialASTCCodec(block="6x6", quality=cfg.astc_quality)
    for mat_name in cfg.phase1_materials:
        m6_p = run_root / "task5_block_opt/assets" / f"{mat_name}_s0_6x6_4_M6_Start" / "grid0.astc"
        t5_p = run_root / "task5_block_opt/assets" / f"{mat_name}_s0_6x6_7_T5_EpWtModeOpt" / "grid0.astc"
        if m6_p.exists() and t5_p.exists():
            raw_m6 = m6_p.read_bytes()
            raw_t5 = t5_p.read_bytes()
            _, blks_m6 = extract_astc_block_payloads(raw_m6)
            _, blks_t5 = extract_astc_block_payloads(raw_t5)
            # Find blocks where Task 5 modified bytes
            diff_mask = np.any(blks_m6 != blks_t5, axis=-1)
            ys_xs = np.argwhere(diff_mask)
            samples = []
            # Include up to 12 modified blocks
            for idx_b in range(min(12, len(ys_xs))):
                byi, bxi = int(ys_xs[idx_b][0]), int(ys_xs[idx_b][1])
                pcb6 = bytes(blks_m6[byi, bxi])
                pcb5 = bytes(blks_t5[byi, bxi])
                info6 = parse_astc_block_128bit(pcb6, 6, 6, block_x_idx=bxi, block_y_idx=byi, decode_pixels=True)
                info5 = parse_astc_block_128bit(pcb5, 6, 6, block_x_idx=bxi, block_y_idx=byi, decode_pixels=True)
                ed6 = parse_editable_block_128bit(pcb6, 6, 6)
                ed5 = parse_editable_block_128bit(pcb5, 6, 6)
                samples.append({
                    "by": byi, "bx": bxi,
                    "m6_hex": pcb6.hex(),
                    "t5_hex": pcb5.hex(),
                    "m6": {
                        **info6.summary_dict(),
                        "w1_grid": info6.weights_p1_grid.tolist() if info6.weights_p1_grid is not None else [],
                        "raw_cvals": ed6.raw_cvals if ed6 else [],
                        "w_indices": ed6.w_indices if ed6 else [],
                        "patch_u8": info6.decoded_rgba_u8.tolist() if info6.decoded_rgba_u8 is not None else [],
                    },
                    "t5": {
                        **info5.summary_dict(),
                        "w1_grid": info5.weights_p1_grid.tolist() if info5.weights_p1_grid is not None else [],
                        "raw_cvals": ed5.raw_cvals if ed5 else [],
                        "w_indices": ed5.w_indices if ed5 else [],
                        "patch_u8": info5.decoded_rgba_u8.tolist() if info5.decoded_rgba_u8 is not None else [],
                    },
                })
            data["page_d_blocks"][mat_name] = samples

    # Export visual PNGs for Page F (GT vs M0 vs M6 vs EXP006_Alt at 512^2 perf 6x6)
    for mat_name in cfg.phase1_materials:
        mat = load_pbr_material(mat_name, size=512, pbr_root=pbr_root, seed=cfg.data_seed)
        gt_alb = mat.tensor[..., :3]
        gt_n = mat.tensor[..., 3:6] * 2.0 - 1.0
        gt_ren = render_pbr_cook_torrance(mat, mat.tensor, view_dir=(0.0, -0.45, 0.893), light_dir=(0.0, 0.45, 0.893))
        _save_rgb_png(gt_alb, assets_dir / f"{mat_name}_gt_albedo.png")
        _save_rgb_png(gt_ren, assets_dir / f"{mat_name}_gt_render.png")
        vis_entry: Dict[str, Any] = {
            "gt_albedo": f"exp006_assets/{mat_name}_gt_albedo.png",
            "gt_render": f"exp006_assets/{mat_name}_gt_render.png",
            "methods": {},
        }

        # Check Task 8/9 saved assets for M6 & EXP006, and reconstruct M0
        m0_mod, _ = get_or_train_m0_checkpoint(cfg, mat, "performance", 0)
        from .exp006_baseline import ASTCEncodeCache
        tmp_cache = ASTCEncodeCache(run_root / "_astc_cache", quality=cfg.astc_quality)
        g0_m0, _, _ = tmp_cache.encode_and_decode(m0_mod.grids[0].detach().numpy(), block="6x6", astc_codec=codec6)
        g1_m0, _, _ = tmp_cache.encode_and_decode(m0_mod.grids[1].detach().numpy(), block="6x6", astc_codec=codec6)
        rec_m0 = decode_grids_with_decoder(m0_mod.decoder, g0_m0, g1_m0, 512, 512, device=device)

        recons = {"M0": rec_m0}
        for mtag in ("M6", "EXP006"):
            adir = run_root / "task8_9_validation/assets" / f"{mat_name}_512_performance_6x6_6x6_s0" / mtag
            if (adir / "grid0.astc").exists() and (adir / "decoder.npz").exists():
                u0, _ = codec6.decode_file_to_rgba(adir / "grid0.astc", color_profile="linear")
                u1, _ = codec6.decode_file_to_rgba(adir / "grid1.astc", color_profile="linear")
                dec = _load_npz_decoder(adir / "decoder.npz", mat.num_channels)
                recons[mtag] = decode_grids_with_decoder(
                    dec,
                    uint8_to_feature_np(u0, qspec, dequant_mode="official"),
                    uint8_to_feature_np(u1, qspec, dequant_mode="official"),
                    512, 512, device=device,
                )

        for mtag, rec in recons.items():
            alb = np.clip(rec[..., :3], 0.0, 1.0)
            pr_n = np.clip(rec[..., 3:6], 0.0, 1.0) * 2.0 - 1.0
            pr_n = pr_n / np.maximum(np.linalg.norm(pr_n, axis=-1, keepdims=True), 1e-8)
            dot = np.clip(np.sum(gt_n * pr_n, axis=-1), -1.0, 1.0)
            ang = np.degrees(np.arccos(dot))
            n_err_rgb = _err_heatmap_rgb(ang, max_deg=15.0)
            ren = render_pbr_cook_torrance(mat, rec, view_dir=(0.0, -0.45, 0.893), light_dir=(0.0, 0.45, 0.893))
            _save_rgb_png(alb, assets_dir / f"{mat_name}_{mtag}_albedo.png")
            _save_rgb_png(n_err_rgb, assets_dir / f"{mat_name}_{mtag}_nerr.png")
            _save_rgb_png(ren, assets_dir / f"{mat_name}_{mtag}_render.png")
            vis_entry["methods"][mtag] = {
                "albedo": f"exp006_assets/{mat_name}_{mtag}_albedo.png",
                "normal_err": f"exp006_assets/{mat_name}_{mtag}_nerr.png",
                "render": f"exp006_assets/{mat_name}_{mtag}_render.png",
                "mean_ang_deg": float(np.mean(ang)),
            }
        data["page_f_visuals"][mat_name] = vis_entry

    data_js_path = out_docs / "exp006_data.js"
    data_js_path.write_text(
        "window.EXP006_DATA = " + json.dumps(data, ensure_ascii=False) + ";\n",
        encoding="utf-8",
    )
    return {"data_js": str(data_js_path), "assets_dir": str(assets_dir)}
