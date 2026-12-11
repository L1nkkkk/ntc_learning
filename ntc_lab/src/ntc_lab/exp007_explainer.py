"""EXP-007 Task 10: Real-Data & Real-Checkpoint Exporter for `docs/explainer/exp007_lab.html` (Pages A-G)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
from PIL import Image
import torch

from .codecs.astc_aware import decode_grids_with_decoder
from .codecs.astc_codec import OfficialASTCCodec
from .codecs.astc_inspector import extract_astc_block_payloads, parse_astc_block_128bit
from .data.pbr import load_pbr_material
from .exp005_rd_filtering import render_pbr_cook_torrance
from .exp006_astc_block_opt import parse_editable_block_128bit
from .exp006_decoders import FlexibleDecoder
from .exp007_baseline import EXP007Config, exp007_reports_dir, exp007_root, get_or_train_affine_checkpoint
from .exp007_native_param import ASTCNativeDualGridModel, LegalASTCNativeGrid, build_curated_legal_mode_bank
from .fntc_train import compute_fntc_loss_weights
from .models.fntc import DEFAULT_QUANT_SPEC, make_texel_center_uvs, uint8_to_feature_np


def _save_rgb_png(arr01: np.ndarray, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    u8 = np.clip(np.round(arr01.astype(np.float64) * 255.0), 0.0, 255.0).astype(np.uint8)
    Image.fromarray(u8, mode="RGB").save(path, compress_level=6)


def _err_heatmap_rgb(err01: np.ndarray, vmax: float = 0.15) -> np.ndarray:
    v = np.clip(err01.astype(np.float64) / vmax, 0.0, 1.0)
    r = np.clip(1.6 * v - 0.05, 0.0, 1.0)
    g = np.clip(2.0 * (v - 0.38), 0.0, 1.0)
    b = np.clip(np.where(v < 0.45, v * 1.3, 0.6 - (v - 0.45) * 1.1), 0.0, 1.0)
    return np.stack([r, g, b], axis=-1)


def _safe_records(csv_path: Path) -> List[Dict[str, Any]]:
    if not csv_path.exists():
        return []
    df = pd.read_csv(csv_path)
    return json.loads(df.to_json(orient="records"))


def _compute_real_computational_graph_trace(cfg: EXP007Config) -> Dict[str, Any]:
    """Run one real forward + backward + Adam + quantization trace on stone_paving070 (256^2) for Page B."""
    mat = load_pbr_material("stone_paving070", size=256, pbr_root=Path(cfg.pbr_root), seed=cfg.data_seed)
    m_aff, _, _ = get_or_train_affine_checkpoint(cfg, mat, "performance", "6x6", seed=0, variant="A_affine")
    g0_np = m_aff.grids[0].detach().numpy()
    g1_np = m_aff.grids[1].detach().numpy()
    bank = build_curated_legal_mode_bank(6, 6)
    ng0 = LegalASTCNativeGrid.from_uniform_mode(g0_np.shape[0], g0_np.shape[1], 6, 6, bank[0], init_grid_np=g0_np)
    ng1 = LegalASTCNativeGrid.from_uniform_mode(g1_np.shape[0], g1_np.shape[1], 6, 6, bank[0], init_grid_np=g1_np)
    model = ASTCNativeDualGridModel(256, 256, ng0, ng1, FlexibleDecoder(mat.num_channels, variant="A_affine", seed=0), use_quant_ste=True)
    with torch.no_grad():
        model.decoder.linear.weight.copy_(m_aff.decoder.linear.weight)
        model.decoder.linear.bias.copy_(m_aff.decoder.linear.bias)

    uv = make_texel_center_uvs(256, 256)
    gt = torch.from_numpy(mat.tensor.astype(np.float32)).reshape(-1, mat.num_channels)
    lw = compute_fntc_loss_weights(mat).view(1, mat.num_channels)

    opt = torch.optim.Adam(model.parameters(), lr=0.008)
    opt.zero_grad()
    g0_rec, g1_rec = model.reconstruct_grids()
    pred = model(uv)
    loss = torch.mean(((pred - gt) ** 2) * lw)
    loss.backward()

    def _stat(t: Optional[torch.Tensor]) -> Dict[str, Any]:
        if t is None:
            return {"shape": [], "min": 0.0, "max": 0.0, "norm": 0.0}
        arr = t.detach().cpu().numpy()
        return {
            "shape": list(arr.shape),
            "min": float(np.min(arr)),
            "max": float(np.max(arr)),
            "mean": float(np.mean(arr)),
            "norm": float(np.linalg.norm(arr)),
        }

    trace: Dict[str, Any] = {
        "material": "stone_paving070",
        "size": 256,
        "block": "6x6",
        "loss_mse": float(loss.item()),
        "psnr_step_db": float(10.0 * np.log10(1.0 / max(float(loss.item()), 1e-12))),
        "nodes": [
            {"id": "params", "label": "1. ASTC Block Params (e0, e1, w1)", "forward": {"e0": _stat(ng0.e0), "e1": _stat(ng0.e1), "w1": _stat(ng0.w1)}, "grad": {"e0": _stat(ng0.e0.grad), "e1": _stat(ng0.e1.grad), "w1": _stat(ng0.w1.grad)}},
            {"id": "quant", "label": "2. BISE LUT Quant + Blue-Contract STE", "forward": {"c_qm": int(ng0.c_qm[0].item()), "w_qm": int(ng0.w_qm[0].item()), "c_levels": int(bank[0].color_qm), "w_levels": int(bank[0].w_qm)}, "grad": {"ste_passthrough": 1.0}},
            {"id": "recon", "label": "3. Infill & Feature Recon (g0, g1)", "forward": {"g0": _stat(g0_rec), "g1": _stat(g1_rec)}, "grad": {"g0_blocks": int(ng0.n_blk), "g1_blocks": int(ng1.n_blk)}},
            {"id": "sample", "label": "4. Bilinear Repeat Sampling (z in R^8)", "forward": {"uv": [256 * 256, 2], "z_dim": 8}, "grad": {"bilinear_taps": 4}},
            {"id": "decoder", "label": "5. Affine Decoder (W z + b)", "forward": {"W": _stat(model.decoder.linear.weight), "b": _stat(model.decoder.linear.bias), "out": _stat(pred)}, "grad": {"W": _stat(model.decoder.linear.weight.grad), "b": _stat(model.decoder.linear.bias.grad)}},
            {"id": "loss", "label": "6. Weighted Material Loss & Backprop", "forward": {"mse": float(loss.item()), "psnr_db": float(10.0 * np.log10(1.0 / max(float(loss.item()), 1e-12)))}, "grad": {"total_e0_norm": _stat(ng0.e0.grad)["norm"], "total_w1_norm": _stat(ng0.w1.grad)["norm"]}},
        ],
    }

    e0_before = ng0.e0[0, 0].detach().clone()
    opt.step()
    model.post_step_clamp()
    e0_after = ng0.e0[0, 0].detach().clone()
    raw0, _ = ng0.export_legal_astc_bytes()
    trace["adam_sample_block0"] = {
        "e0_before": [round(float(x), 5) for x in e0_before.tolist()],
        "e0_grad": [round(float(x), 6) for x in ng0.e0.grad[0, 0].tolist()],
        "e0_after_adam": [round(float(x), 5) for x in e0_after.tolist()],
        "raw_astc_bytes_len": len(raw0),
        "header_bytes": 16,
        "block0_hex": raw0[16:32].hex(),
    }
    return trace


def build_exp007_explainer(
    cfg: EXP007Config,
    *,
    docs_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    """Generate `docs/explainer/exp007_data.js`, real PNG assets, and `docs/explainer/exp007_lab.html`."""
    repo_root = Path(__file__).resolve().parents[3]
    out_docs = Path(docs_dir) if docs_dir is not None else (repo_root / "docs" / "explainer")
    assets_dir = out_docs / "exp007_assets"
    assets_dir.mkdir(parents=True, exist_ok=True)
    rep = exp007_reports_dir()
    pbr_root = Path(cfg.pbr_root)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    # 1) Page A real ASTC blocks from existing EXP-006 / EXP-007 assets (1p-sp, 1p-dp, 2p-sp)
    page_a_blocks: Dict[str, List[Dict[str, Any]]] = {}
    exp6_assets = Path(cfg.exp006_root) / "task8_9_validation" / "assets"
    codec6 = OfficialASTCCodec(block="6x6", quality=cfg.astc_quality)
    for mn in cfg.phase1_materials:
        astc_p = exp6_assets / f"{mn}_512_performance_6x6_6x6_s0" / "EXP006" / "grid0.astc"
        dec_p = exp6_assets / f"{mn}_512_performance_6x6_6x6_s0" / "EXP006" / "decoder.npz"
        if not astc_p.exists():
            continue
        raw = astc_p.read_bytes()
        _, blks = extract_astc_block_payloads(raw)
        samples: List[Dict[str, Any]] = []
        want_types = {"1p_sp": False, "1p_dp": False, "2p": False}
        for byi in range(blks.shape[0]):
            for bxi in range(blks.shape[1]):
                pcb = bytes(blks[byi, bxi])
                ed = parse_editable_block_128bit(pcb, 6, 6)
                info = parse_astc_block_128bit(pcb, 6, 6, block_x_idx=bxi, block_y_idx=byi, decode_pixels=True)
                if ed is None or info.is_error:
                    continue
                kind = "2p" if ed.part_count >= 2 else ("1p_dp" if ed.is_dual_plane else "1p_sp")
                if want_types[kind] and len(samples) >= 6:
                    continue
                if not want_types[kind] or len(samples) < 6:
                    want_types[kind] = True
                    samples.append({
                        "bx": int(bxi), "by": int(byi), "kind": kind,
                        "hex": pcb.hex(),
                        "part_count": int(ed.part_count), "part_idx": int(ed.part_idx),
                        "is_dual_plane": bool(ed.is_dual_plane), "plane2_comp": int(ed.plane2_comp),
                        "xw": int(ed.xw), "yw": int(ed.yw),
                        "w_qm": int(ed.w_qm), "color_qm": int(ed.color_qm),
                        "cems": [int(c) for c in ed.cems],
                        "ep0_u8": [int(x) for x in info.endpoints_u8[0][0]] if info.endpoints_u8 else [0, 0, 0, 0],
                        "ep1_u8": [int(x) for x in info.endpoints_u8[0][1]] if info.endpoints_u8 else [0, 0, 0, 0],
                        "endpoints_all": [[[int(x) for x in e0], [int(x) for x in e1]] for e0, e1 in info.endpoints_u8],
                        "w_grid_64": info.weights_p1_grid.tolist() if info.weights_p1_grid is not None else [],
                        "w2_grid_64": info.weights_p2_grid.tolist() if info.weights_p2_grid is not None else [],
                        "part_map": info.partition_map.tolist() if info.partition_map is not None else [],
                        "decoded_rgba": info.decoded_rgba_u8.tolist() if info.decoded_rgba_u8 is not None else [],
                    })
                if all(want_types.values()) and len(samples) >= 6:
                    break
            if all(want_types.values()) and len(samples) >= 6:
                break
        page_a_blocks[mn] = samples

    # 2) Visual comparison PNG assets (GT vs EXP006 vs EXP007 UltraLow 1.15bpp / Low 2.5bpp / Balanced 4.5bpp)
    visuals: Dict[str, Any] = {}
    t9_assets = exp007_root(cfg) / "task9_validation" / "sz512"
    for mn in cfg.phase1_materials:
        mat = load_pbr_material(mn, size=512, pbr_root=pbr_root, seed=cfg.data_seed)
        vis_m: Dict[str, str] = {}
        # GT albedo, normal, shaded
        if mat.has_map("albedo"):
            am = mat.map_by_name("albedo")
            gt_alb = mat.tensor[..., am.start_ch : am.end_ch]
            p = assets_dir / f"{mn}_gt_albedo.png"
            _save_rgb_png(gt_alb, p); vis_m["gt_albedo"] = f"exp007_assets/{p.name}"
        if mat.has_map("normal"):
            nm = mat.map_by_name("normal")
            gt_n = mat.tensor[..., nm.start_ch : nm.end_ch]
            p = assets_dir / f"{mn}_gt_normal.png"
            _save_rgb_png(gt_n, p); vis_m["gt_normal"] = f"exp007_assets/{p.name}"
        gt_sh = render_pbr_cook_torrance(mat, mat.tensor)
        p_sh = assets_dir / f"{mn}_gt_shaded.png"
        _save_rgb_png(gt_sh, p_sh); vis_m["gt_shaded"] = f"exp007_assets/{p_sh.name}"

        for tag in ("EXP007_UltraLow_0.5R_0.25R_6x6", "EXP007_Low_1R_0.5R_8x8", "EXP007_Balanced_1R_0.5R_6x6"):
            adir = t9_assets / f"{mn}_{tag}_s0"
            g0p, g1p, dp = adir / "grid0.astc", adir / "grid1.astc", adir / "decoder.npz"
            if g0p.exists() and g1p.exists() and dp.exists():
                npz = np.load(dp)
                dec = FlexibleDecoder(mat.num_channels, variant="A_affine")
                w_key = "linear.weight" if "linear.weight" in npz else "weight"
                b_key = "linear.bias" if "linear.bias" in npz else "bias"
                with torch.no_grad():
                    dec.linear.weight.copy_(torch.from_numpy(npz[w_key].astype(np.float32)))
                    dec.linear.bias.copy_(torch.from_numpy(npz[b_key].astype(np.float32)))
                blk = "8x8" if "8x8" in tag else "6x6"
                cv = OfficialASTCCodec(block=blk, quality=cfg.astc_quality)
                u0, _ = cv.decode_file_to_rgba(g0p, color_profile="linear")
                u1, _ = cv.decode_file_to_rgba(g1p, color_profile="linear")
                g0 = uint8_to_feature_np(u0, DEFAULT_QUANT_SPEC, dequant_mode="official")
                g1 = uint8_to_feature_np(u1, DEFAULT_QUANT_SPEC, dequant_mode="official")
                rec = np.clip(decode_grids_with_decoder(dec, g0, g1, 512, 512, device=device), 0.0, 1.0)
                sh_r = render_pbr_cook_torrance(mat, rec)
                p_sr = assets_dir / f"{mn}_{tag}_shaded.png"
                _save_rgb_png(sh_r, p_sr); vis_m[f"{tag}_shaded"] = f"exp007_assets/{p_sr.name}"
                if mat.has_map("normal"):
                    nm = mat.map_by_name("normal")
                    p_nr = assets_dir / f"{mn}_{tag}_normal.png"
                    _save_rgb_png(rec[..., nm.start_ch : nm.end_ch], p_nr); vis_m[f"{tag}_normal"] = f"exp007_assets/{p_nr.name}"
                p_er = assets_dir / f"{mn}_{tag}_err.png"
                _save_rgb_png(_err_heatmap_rgb(np.abs(sh_r - gt_sh).mean(axis=-1), vmax=0.12), p_er)
                vis_m[f"{tag}_err"] = f"exp007_assets/{p_er.name}"
        visuals[mn] = vis_m

    # 3) Assemble full JSON payload from real CSVs + real computation graph trace
    data: Dict[str, Any] = {
        "meta": {
            "phase1_materials": list(cfg.phase1_materials),
            "core_materials": list(cfg.all_materials),
            "unseen_materials": list(cfg.unseen_materials),
            "hardware_note": "RTX 5060 lacks desktop native ASTC HW sampler; ASTC metrics decode real official astcenc v5.3.0 bitstreams + PyTorch reference sampler.",
        },
        "page_a_blocks": page_a_blocks,
        "page_a_math_decomp": _safe_records(rep / "task1_astc_math_decomposition.csv"),
        "page_a_affine_rank": _safe_records(rep / "task1_affine_two_grid_rank.csv"),
        "page_b_trace": _compute_real_computational_graph_trace(cfg),
        "page_b_legality": _safe_records(rep / "task2_legality_verification.csv"),
        "page_b_n0_n3": _safe_records(rep / "task2_native_param_sz256_6x6.csv"),
        "page_c_tracks_256": _safe_records(rep / "task3_training_tracks_sz256_6x6.csv"),
        "page_c_tracks_512": _safe_records(rep / "task3_training_tracks_sz512_6x6.csv"),
        "page_d_semantics": _safe_records(rep / "task4_semantics_sz512.csv"),
        "page_d_audit": _safe_records(rep / "task4_dataset_semantic_audit.csv"),
        "page_e_jacobians": _safe_records(rep / "task0_errata_decoder_jacobians.csv"),
        "page_e_objectives": _safe_records(rep / "task5_objectives_sz512_6x6.csv"),
        "page_f_ultralow": _safe_records(rep / "task6_ultralow_rd_sz512.csv"),
        "page_f_latent_audit": _safe_records(rep / "task6_latent_dim_audit_sz512.csv"),
        "page_g_errata_t2": _safe_records(rep / "task0_errata_task2_6x6.csv"),
        "page_g_affine_6mat": _safe_records(rep / "task0_affine_6mat_validation.csv"),
        "page_g_multiscale": _safe_records(rep / "task7_multiscale_sz512_6x6.csv"),
        "page_g_e0_e5": _safe_records(rep / "task8_e0_e5_matrix_sz512_6x6.csv"),
        "page_g_strict_budgets": _safe_records(rep / "task9_strict_budget_matrix.csv"),
        "page_g_final_val": _safe_records(rep / "task9_final_validation_full.csv"),
        "page_g_visuals": visuals,
    }

    data_js = out_docs / "exp007_data.js"
    data_js.write_text("window.EXP007_DATA = " + json.dumps(data, ensure_ascii=False) + ";\n", encoding="utf-8")
    return {"data_js": str(data_js), "assets_dir": str(assets_dir)}
