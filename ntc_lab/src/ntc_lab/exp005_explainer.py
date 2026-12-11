"""EXP-005 Task 9 Interactive Research Lab Data & PNG Asset Exporter."""

from __future__ import annotations

import copy
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
from PIL import Image
import torch

from .codecs.astc_aware import (
    apply_latent_basis_transform,
    compute_local_block_metrics,
    decode_grids_with_decoder,
)
from .codecs.astc_codec import OfficialASTCCodec
from .codecs.astc_inspector import decode_astc_bytes_python, parse_astc_block_128bit
from .data.pbr import MaterialSet, load_pbr_material
from .exp005_rd_filtering import render_pbr_cook_torrance
from .fntc_jacobian import compute_decoder_jacobian, sample_latent_from_grids
from .models.fntc import (
    DEFAULT_QUANT_SPEC,
    FNTCDecoder,
    FNTCModel,
    feature_to_uint8_np,
    make_texel_center_uvs,
    uint8_to_feature_np,
)


def _save_rgb_png(arr01: np.ndarray, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    u8 = np.clip(np.round(arr01.astype(np.float64) * 255.0), 0.0, 255.0).astype(np.uint8)
    Image.fromarray(u8, mode="RGB").save(path, compress_level=6)


def _save_gray_png(arr01: np.ndarray, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    u8 = np.clip(np.round(arr01.astype(np.float64) * 255.0), 0.0, 255.0).astype(np.uint8)
    rgb = np.stack([u8, u8, u8], axis=-1)
    Image.fromarray(rgb, mode="RGB").save(path, compress_level=6)


def _error_heatmap_rgb(err_map: np.ndarray, gain: float = 8.0) -> np.ndarray:
    """Inferno-like perceptual error heatmap for [H, W] scalar error."""
    v = np.clip(err_map.astype(np.float64) * gain, 0.0, 1.0)
    r = np.clip(1.6 * v - 0.1, 0.0, 1.0)
    g = np.clip(2.0 * (v - 0.38), 0.0, 1.0)
    b = np.clip(np.where(v < 0.45, v * 1.4, 0.63 - (v - 0.45) * 1.1), 0.0, 1.0)
    return np.stack([r, g, b], axis=-1)


def _downsample_nearest_list(arr: np.ndarray, size: int = 64) -> List[List[List[float]]]:
    h, w = arr.shape[:2]
    yi = np.linspace(0, h - 1, size).astype(int)
    xi = np.linspace(0, w - 1, size).astype(int)
    sub = arr[np.ix_(yi, xi)]
    return np.round(sub.astype(np.float64), 4).tolist()


def export_exp005_explainer(
    cfg: Any,
    run_root: Path,
    *,
    docs_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    from .exp005 import _get_or_train_base_fntc, _load_fntc_checkpoint

    repo_root = Path(__file__).resolve().parents[3]
    out_docs = Path(docs_dir) if docs_dir is not None else (repo_root / "docs" / "explainer")
    assets_dir = out_docs / "exp005_assets"
    assets_dir.mkdir(parents=True, exist_ok=True)
    pbr_root = Path(cfg.pbr_root)
    qspec = DEFAULT_QUANT_SPEC
    codec6 = OfficialASTCCodec(block="6x6", quality=cfg.astc_quality)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    data: Dict[str, Any] = {
        "meta": {
            "generated_at_run": str(run_root.name),
            "materials": list(cfg.all_materials),
            "inspector_materials": list(cfg.phase1_materials),
            "simulation_note": "RTX 5060 lacks hardware ASTC sampler; all ASTC metrics use real official astcenc v5.3.0 bitstreams + Python/CPU reference bilinear/trilinear simulation.",
        },
        "page_a_blocks": {},
        "page_b_jacobian": {},
        "page_c_distortion": {},
        "page_d_basis": {},
        "page_e_rd": {},
    }

    # 1. Page E Tables (Aggregated & Raw Research Metrics from Phase 1/2/3)
    def _read_csv_records(fname: str) -> List[Dict[str, Any]]:
        p = run_root / fname
        if not p.exists():
            return []
        df = pd.read_csv(p)
        # Drop huge JSON blob columns if any to keep exp005_data.json snappy
        drop_cols = [c for c in df.columns if c.endswith("_json")]
        if drop_cols:
            df = df.drop(columns=drop_cols)
        return json.loads(df.to_json(orient="records"))

    data["page_e_rd"] = {
        "ablation": _read_csv_records("phase3_ablation.csv"),
        "direct_astc": _read_csv_records("phase3_direct_astc.csv"),
        "asymmetric": _read_csv_records("phase3_fntc_asymmetric.csv"),
        "filtering_regression": _read_csv_records("phase3_filtering_regression.csv"),
        "filtering_factors": _read_csv_records("phase3_filtering_factors.csv"),
        "phase2_m4c": _read_csv_records("phase2_m4c_candidates.csv"),
        "phase2_m4d": _read_csv_records("phase2_m4d_basis.csv"),
        "phase2_m3": _read_csv_records("phase2_m3_aitl.csv"),
        "task2_compressibility": _read_csv_records("task2_astc_compressibility.csv"),
    }

    # 2. Pages A, B, C, D + Visual Comparison PNGs for the 3 representative materials (perf_512_6x6 s0)
    for mat_name in cfg.phase1_materials:
        mat = load_pbr_material(mat_name, size=512, pbr_root=pbr_root, seed=cfg.data_seed)
        model, _ = _get_or_train_base_fntc(cfg, mat, "performance", 0, activation="hard_swish")
        g0 = model.grids[0].detach().numpy()
        g1 = model.grids[1].detach().numpy()

        # Save GT renders & maps
        _save_rgb_png(mat.tensor[..., 0:3], assets_dir / f"{mat_name}__gt__albedo.png")
        _save_rgb_png(mat.tensor[..., 3:6], assets_dir / f"{mat_name}__gt__normal.png")
        _save_gray_png(mat.tensor[..., 6], assets_dir / f"{mat_name}__gt__roughness.png")
        _save_rgb_png(render_pbr_cook_torrance(mat, mat.tensor), assets_dir / f"{mat_name}__gt__shaded.png")

        # Load real M0, M4, M6 assets from phase3 (or phase1/phase2 fallback)
        def _load_variant_assets(mtag: str) -> Optional[Dict[str, Any]]:
            abl_tag = run_root / "phase3_assets" / "ablation" / f"{mat_name}__perf_512_6x6__s0"
            base = abl_tag / mtag
            if mtag == "M0":
                p0, p1, dec_p = base / "grid0.astc", base / "grid1.astc", base / "decoder.npz"
                if not p0.exists():
                    fb = run_root / "phase1_assets" / f"{mat_name}__perf_512_6x6__s0" / "M0"
                    p0, p1, dec_p = fb / "grid0.astc", fb / "grid1.astc", fb / "decoder.npz"
            elif mtag == "M4":
                mdir = base / "material_true"
                p0, p1, dec_p = mdir / "grid0.astc", mdir / "grid1.astc", mdir / "decoder.npz"
            elif mtag == "M6":
                mdir = abl_tag / "M5" / "material_true"
                p0 = mdir / "grid0.astc"
                p1 = mdir / "grid1.astc"
                dec_p = base / "decoder.npz"
            else:
                p0, p1, dec_p = base / "grid0.astc", base / "grid1.astc", base / "decoder.npz"
            if not (p0.exists() and p1.exists()):
                return None
            u0_d, _ = codec6.decode_file_to_rgba(p0, color_profile="linear")
            u1_d, _ = codec6.decode_file_to_rgba(p1, color_profile="linear")
            g0_d = uint8_to_feature_np(u0_d, qspec, dequant_mode="official")
            g1_d = uint8_to_feature_np(u1_d, qspec, dequant_mode="official")
            dec = copy.deepcopy(model.decoder)
            if dec_p.exists():
                npz = np.load(dec_p)
                dec.load_state_dict({k: torch.from_numpy(npz[k]) for k in npz.files}, strict=True)
            rec = np.clip(decode_grids_with_decoder(dec, g0_d, g1_d, 512, 512, device=device), 0.0, 1.0)
            _save_rgb_png(rec[..., 0:3], assets_dir / f"{mat_name}__{mtag}__albedo.png")
            _save_rgb_png(rec[..., 3:6], assets_dir / f"{mat_name}__{mtag}__normal.png")
            _save_gray_png(rec[..., 6], assets_dir / f"{mat_name}__{mtag}__roughness.png")
            _save_rgb_png(render_pbr_cook_torrance(mat, rec), assets_dir / f"{mat_name}__{mtag}__shaded.png")
            err = np.sqrt(np.mean((rec - mat.tensor) ** 2, axis=-1))
            _save_rgb_png(_error_heatmap_rgb(err, gain=8.0), assets_dir / f"{mat_name}__{mtag}__errheat.png")
            return {"p0": p0, "p1": p1, "g0_d": g0_d, "g1_d": g1_d, "dec": dec, "rec": rec}

        v_m0 = _load_variant_assets("M0")
        _load_variant_assets("M4")
        _load_variant_assets("M6")

        # Direct ASTC 6x6 packed visualization for visual comparison
        from .codecs.astc_codec import run_astc_material_baseline
        d6_res = run_astc_material_baseline(mat, block="6x6", layout="packed", quality=cfg.astc_quality)
        d6_rec = np.clip(d6_res["recon"], 0.0, 1.0)
        _save_rgb_png(d6_rec[..., 0:3], assets_dir / f"{mat_name}__direct6x6__albedo.png")
        _save_rgb_png(d6_rec[..., 3:6], assets_dir / f"{mat_name}__direct6x6__normal.png")
        _save_gray_png(d6_rec[..., 6], assets_dir / f"{mat_name}__direct6x6__roughness.png")
        _save_rgb_png(render_pbr_cook_torrance(mat, d6_rec), assets_dir / f"{mat_name}__direct6x6__shaded.png")
        d6_err = np.sqrt(np.mean((d6_rec - mat.tensor) ** 2, axis=-1))
        _save_rgb_png(_error_heatmap_rgb(d6_err, gain=8.0), assets_dir / f"{mat_name}__direct6x6__errheat.png")

        # ---- Page A: Real ASTC Block Inspector (Grid 0 & Grid 1) ----
        if v_m0 is not None:
            bm = compute_local_block_metrics(model.decoder, g0, g1, mat=mat, block0="6x6", device=device)
            u0_pre = feature_to_uint8_np(g0, qspec)
            u1_pre = feature_to_uint8_np(g1, qspec)
            raw0 = v_m0["p0"].read_bytes()
            raw1 = v_m0["p1"].read_bytes()
            u0_py, _, infos0 = decode_astc_bytes_python(raw0)
            u1_py, _, infos1 = decode_astc_bytes_python(raw1)

            # Save Grid0/Grid1 pre & post PNGs
            _save_rgb_png(u0_pre[..., :3] / 255.0, assets_dir / f"{mat_name}__g0_pre_rgb.png")
            _save_rgb_png(u0_py[..., :3] / 255.0, assets_dir / f"{mat_name}__g0_post_rgb.png")
            _save_rgb_png(u1_pre[..., :3] / 255.0, assets_dir / f"{mat_name}__g1_pre_rgb.png")
            _save_rgb_png(u1_py[..., :3] / 255.0, assets_dir / f"{mat_name}__g1_post_rgb.png")

            def _pick_blocks(u_pre: np.ndarray, u_post: np.ndarray, g_pre: np.ndarray, g_post: np.ndarray,
                             raw_b: bytes, infos: List[Any], M_blk: np.ndarray, bx: int = 6, by: int = 6) -> List[Dict[str, Any]]:
                gh, gw, _ = u_pre.shape
                blk_mses = []
                for idx, bi in enumerate(infos):
                    ys, ye = bi.block_y_idx * by, min(gh, (bi.block_y_idx + 1) * by)
                    xs, xe = bi.block_x_idx * bx, min(gw, (bi.block_x_idx + 1) * bx)
                    mse_f = float(np.mean((g_pre[ys:ye, xs:xe] - g_post[ys:ye, xs:xe]) ** 2))
                    blk_mses.append((mse_f, idx))
                blk_mses.sort(key=lambda t: t[0], reverse=True)
                # Top 4 highest-MSE blocks + 4 evenly spaced quartiles
                chosen_idx = [blk_mses[i][1] for i in (0, 2, 6, 15)] + [
                    blk_mses[len(blk_mses) // 4][1],
                    blk_mses[len(blk_mses) // 2][1],
                    blk_mses[3 * len(blk_mses) // 4][1],
                    blk_mses[-2][1],
                ]
                out_blks = []
                for idx in chosen_idx:
                    bi = infos[idx]
                    ys, ye = bi.block_y_idx * by, min(gh, (bi.block_y_idx + 1) * by)
                    xs, xe = bi.block_x_idx * bx, min(gw, (bi.block_x_idx + 1) * bx)
                    ep = g_post[ys:ye, xs:xe] - g_pre[ys:ye, xs:xe]
                    ef = ep.reshape(-1, 4)
                    Mb = M_blk[bi.block_y_idx, bi.block_x_idx]
                    quad_err = float(np.mean(np.einsum("ki,ij,kj->k", ef, Mb, ef)))
                    lat_err = float(np.mean(np.sum(ef * ef, axis=1)))
                    off = 16 + idx * 16
                    blk_hex = raw_b[off : off + 16].hex()
                    out_blks.append({
                        "bx": int(bi.block_x_idx), "by": int(bi.block_y_idx),
                        "block_mode": int(bi.block_mode),
                        "is_void_extent": bool(bi.is_void_extent),
                        "dual_plane": bool(bi.is_dual_plane),
                        "plane2_component": int(bi.plane2_component),
                        "partition_count": int(bi.partition_count),
                        "partition_seed": int(bi.partition_index),
                        "weight_grid": [int(bi.x_weights), int(bi.y_weights)],
                        "weight_quant": int(bi.weight_quant_levels),
                        "endpoint_modes": [int(c) for c in bi.cem_list],
                        "endpoints_u8": [[list(p0), list(p1)] for (p0, p1) in bi.endpoints_u8],
                        "color_quant": int(bi.color_quant_levels),
                        "hex_128bit": blk_hex,
                        "latent_mse": round(lat_err, 7),
                        "decoder_quad_err": round(quad_err, 7),
                        "M_block_4x4": np.round(Mb, 4).tolist(),
                        "pre_u8": u_pre[ys:ye, xs:xe].tolist(),
                        "post_u8": u_post[ys:ye, xs:xe].tolist(),
                    })
                return out_blks

            data["page_a_blocks"][mat_name] = {
                "grid0": _pick_blocks(u0_pre, u0_py, g0, v_m0["g0_d"], raw0, infos0, bm["M_blk0"]),
                "grid1": _pick_blocks(u1_pre, u1_py, g1, v_m0["g1_d"], raw1, infos1, bm["M_blk1"]),
            }

            # ---- Page B: Decoder Jacobian Inspector ----
            W_np = model.decoder.linear.weight.detach().numpy()[:, :8].astype(np.float64)
            b_np = (
                model.decoder.linear.bias.detach().numpy().astype(np.float64)
                if model.decoder.linear.bias is not None
                else np.zeros(mat.num_channels, dtype=np.float64)
            )
            # Sample 8x8 spatial UV grid (64 real probe locations across the texture)
            uv_probes = make_texel_center_uvs(8, 8)
            z_p = sample_latent_from_grids(g0, g1, uv_probes)
            z_c = sample_latent_from_grids(v_m0["g0_d"], v_m0["g1_d"], uv_probes)
            eps_p = (z_c - z_p).numpy()
            J_p = compute_decoder_jacobian(model.decoder, z_p, postprocess_mode="clamp_01").numpy()
            with torch.no_grad():
                t_pre = model.decoder(z_p).clamp(0.0, 1.0).numpy()
                t_post = model.decoder(z_c).clamp(0.0, 1.0).numpy()

            probes_list = []
            for pi in range(64):
                Ji = J_p[pi]  # [9, 8]
                _, sv, vt = np.linalg.svd(Ji, full_matrices=False)
                dT_true = t_post[pi] - t_pre[pi]
                dT_tay = Ji @ eps_p[pi]
                probes_list.append({
                    "u": round(float(uv_probes[pi, 0]), 4),
                    "v": round(float(uv_probes[pi, 1]), 4),
                    "z": np.round(z_p[pi].numpy(), 4).tolist(),
                    "eps_astc": np.round(eps_p[pi], 5).tolist(),
                    "J_9x8": np.round(Ji, 4).tolist(),
                    "singular_values": np.round(sv, 4).tolist(),
                    "top_right_singular_vec": np.round(vt[0], 4).tolist(),
                    "true_dT_mse": round(float(np.mean(dT_true ** 2)), 7),
                    "taylor_dT_mse": round(float(np.mean(dT_tay ** 2)), 7),
                })

            data["page_b_jacobian"][mat_name] = {
                "W_9x8": np.round(W_np, 5).tolist(),
                "b_9": np.round(b_np, 5).tolist(),
                "activation": model.decoder.activation,
                "probes": probes_list,
                "z_map_preview_g0": _downsample_nearest_list(g0, 48),
                "z_map_preview_g1": _downsample_nearest_list(g1, 48),
            }

            # ---- Page C: Decoder-Aware Distortion & M4-C Candidate Comparison ----
            # Inspect the 11 candidates from phase2_assets if present
            cand_dir = run_root / "phase2_assets" / "m4c" / f"{mat_name}__perf_512_6x6__s0" / "_candidates"
            cand_records = []
            if cand_dir.exists():
                m_blk0 = bm["M_blk0"]
                # Use the top-error block chosen in Page A!
                b0_ref = data["page_a_blocks"][mat_name]["grid0"][0]
                byi, bxi = b0_ref["by"], b0_ref["bx"]
                ys, ye = byi * 6, min(512, (byi + 1) * 6)
                xs, xe = bxi * 6, min(512, (bxi + 1) * 6)
                Mb_loc = m_blk0[byi, bxi]
                Mg_loc = np.mean(bm["M_pix_8x8"][..., :4, :4], axis=(0, 1))
                Mg_diag = np.diag(np.diag(Mg_loc))
                z_blk_gt = g0[ys:ye, xs:xe]
                z1_blk = sample_latent_from_grids(
                    np.zeros_like(g0), v_m0["g1_d"], make_texel_center_uvs(512, 512)
                ).numpy().reshape(512, 512, 8)[ys:ye, xs:xe, 4:]
                z_full_gt = np.concatenate([z_blk_gt, z1_blk], axis=-1).reshape(-1, 8)
                with torch.no_grad():
                    t_ref_blk = model.decoder(torch.from_numpy(z_full_gt.astype(np.float32))).clamp(0.0, 1.0).numpy()

                for cf in sorted(cand_dir.glob("g0_c*.astc")):
                    uc, _ = codec6.decode_file_to_rgba(cf, color_profile="linear")
                    gc = uint8_to_feature_np(uc, qspec, dequant_mode="official")[ys:ye, xs:xe]
                    e = (gc - z_blk_gt).reshape(-1, 4)
                    z_c_blk = np.concatenate([gc, z1_blk], axis=-1).reshape(-1, 8)
                    with torch.no_grad():
                        t_c_blk = model.decoder(torch.from_numpy(z_c_blk.astype(np.float32))).clamp(0.0, 1.0).numpy()
                    d_t = t_c_blk - t_ref_blk
                    cand_records.append({
                        "tag": cf.stem,
                        "latent_mse": round(float(np.mean(np.sum(e * e, axis=1))), 7),
                        "global_diag_err": round(float(np.mean(np.sum((e @ Mg_diag) * e, axis=1))), 7),
                        "local_quad_err": round(float(np.mean(np.einsum("ki,ij,kj->k", e, Mb_loc, e))), 7),
                        "true_albedo_mse": round(float(np.mean(d_t[:, 0:3] ** 2)), 7),
                        "true_normal_mse": round(float(np.mean(d_t[:, 3:6] ** 2)), 7),
                        "true_scalar_mse": round(float(np.mean(d_t[:, 6:] ** 2)), 7),
                        "true_total_mse": round(float(np.mean(d_t ** 2)), 7),
                    })
            # 2D sensitivity ellipse eigen-info on top 2 principal latent channels
            ev2, evec2 = np.linalg.eigh(bm["M_global_8x8"][:2, :2])
            data["page_c_distortion"][mat_name] = {
                "top2_M_sub": np.round(bm["M_global_8x8"][:4, :4], 4).tolist(),
                "ellipse_evals": np.round(ev2, 4).tolist(),
                "ellipse_angle_deg": round(float(np.degrees(np.arctan2(evec2[1, 1], evec2[0, 1]))), 2),
                "candidates_top_block": cand_records,
            }

            # ---- Page D: M4-D Latent Basis Transformation ----
            dec_b, g0_b, g1_b, b_info = apply_latent_basis_transform(
                model.decoder, g0, g1, method="decoder_metric_rotation", mat=mat, device=device
            )
            # Sample 400 matching latent pairs for pre- vs post-transform scatter plot
            rng_s = np.random.default_rng(42)
            idx_pts = rng_s.choice(512 * 512, size=400, replace=False)
            g0_flat = g0.reshape(-1, 4)[idx_pts]
            g0b_flat = g0_b.reshape(-1, 4)[idx_pts]
            W_comp = dec_b.linear.weight.detach().numpy()[:, :8].astype(np.float64)
            data["page_d_basis"][mat_name] = {
                "pre_quant_max_output_diff": float(b_info["pre_quant_max_output_diff"]),
                "cond_A0": round(float(b_info["cond_A0"]), 3),
                "cond_A1": round(float(b_info["cond_A1"]), 3),
                "A0": np.round(b_info["A0"], 4).tolist(),
                "W_orig_g0": np.round(W_np[:, :4], 4).tolist(),
                "W_comp_g0": np.round(W_comp[:, :4], 4).tolist(),
                "scatter_orig_ch01": np.round(g0_flat[:, :2], 4).tolist(),
                "scatter_xfm_ch01": np.round(g0b_flat[:, :2], 4).tolist(),
                "scatter_orig_ch23": np.round(g0_flat[:, 2:4], 4).tolist(),
                "scatter_xfm_ch23": np.round(g0b_flat[:, 2:4], 4).tolist(),
                "channel_std_orig": np.round(np.std(g0.reshape(-1, 4), axis=0), 4).tolist(),
                "channel_std_xfm": np.round(np.std(g0_b.reshape(-1, 4), axis=0), 4).tolist(),
            }

    json_path = out_docs / "exp005_data.json"
    json_path.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    return {"explainer_json": str(json_path), "assets_dir": str(assets_dir)}
