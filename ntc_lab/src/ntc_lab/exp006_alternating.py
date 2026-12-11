"""EXP-006 Task 4: Monotonic Alternating ASTC Block <-> Decoder Optimization."""

from __future__ import annotations

import copy
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import torch

from .codecs.astc_aware import (
    _kmeans_4d_cw_prototypes,
    _normalize_and_clamp_cw4,
    apply_latent_basis_transform,
    decode_grids_with_decoder,
    fine_tune_decoder_post_astc,
)
from .codecs.astc_codec import OfficialASTCCodec
from .codecs.astc_inspector import assemble_astc_bytes, extract_astc_block_payloads
from .data.pbr import MaterialSet, load_pbr_material
from .exp006_baseline import (
    ASTCEncodeCache,
    EXP006Config,
    build_candidate_pool_for_grids,
    compute_unified_byte_accounting,
    evaluate_pbr_all_psnrs,
    get_or_train_m2_checkpoint,
    select_blocks_from_pools,
)
from .models.fntc import (
    DEFAULT_QUANT_SPEC,
    FNTCDecoder,
    _export_decoder_npz,
    uint8_to_feature_np,
)


def run_alternating_astc_decoder_opt(
    decoder_init: Any,
    g0_float: np.ndarray,
    g1_float: np.ndarray,
    mat: MaterialSet,
    out_dir: Path,
    *,
    block0: str = "6x6",
    block1: str = "6x6",
    quality: str = "medium",
    max_iters: int = 16,
    record_iters: Sequence[int] = (1, 2, 4, 8, 16),
    strategy: str = "keep_history_best",
    ft_steps_per_round: int = 400,
    patience: int = 3,
    min_gain_db: float = 0.002,
    seed: int = 0,
    cache: Optional[ASTCEncodeCache] = None,
    astc_codec: Optional[OfficialASTCCodec] = None,
    device: str = "cuda",
) -> Tuple[Any, Dict[str, Any]]:
    """True alternating optimization `min L(D_theta(S(Decode(B))), T)` with strict monotonic acceptance.

    Strategies (§6.2):
      - `fixed_initial`: keep t=0 11-candidate pool fixed, re-select blocks as theta updates.
      - `refresh_cw`: recompute M_blk & -cw each round and re-encode 11 candidates (no history).
      - `keep_history_best`: prepend winning block stream from t-1 to fresh -cw candidates each round.
      - `high_error_region`: `keep_history_best` + extra -cw k-means prototypes from top-25% error blocks.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    exe = astc_codec.executable if astc_codec is not None else None
    c0_ver = OfficialASTCCodec(block=block0, quality=quality, astcenc_path=exe)
    c1_ver = OfficialASTCCodec(block=block1, quality=quality, astcenc_path=exe)
    qspec = DEFAULT_QUANT_SPEC
    if cache is None:
        cache = ASTCEncodeCache(cache_dir=None, quality=quality)

    def _verify_and_eval_raw(raw0: bytes, raw1: bytes, dec_cand: Any) -> Tuple[float, np.ndarray, np.ndarray, np.ndarray]:
        """Independent astcenc decode verification + true material PSNR."""
        p0_t = out_dir / "_tmp0.astc"
        p1_t = out_dir / "_tmp1.astc"
        p0_t.write_bytes(raw0)
        p1_t.write_bytes(raw1)
        u0_d, _ = c0_ver.decode_file_to_rgba(p0_t, color_profile="linear")
        u1_d, _ = c1_ver.decode_file_to_rgba(p1_t, color_profile="linear")
        g0_d = uint8_to_feature_np(u0_d, qspec, dequant_mode="official")
        g1_d = uint8_to_feature_np(u1_d, qspec, dequant_mode="official")
        rec = np.clip(decode_grids_with_decoder(dec_cand, g0_d, g1_d, mat.height, mat.width, device=device), 0.0, 1.0)
        mse = float(np.mean((rec - mat.tensor) ** 2))
        psnr = float(-10.0 * np.log10(max(mse, 1e-12)))
        return psnr, g0_d, g1_d, rec

    t_start = time.perf_counter()
    # Round 0 initial pool
    init_pool = build_candidate_pool_for_grids(
        decoder_init, g0_float, g1_float, mat,
        block0=block0, block1=block1, quality=quality, num_candidates=11,
        cache=cache, astc_codec=astc_codec, device=device,
    )
    fixed_cands0 = init_pool["cands0"]
    fixed_cands1 = init_pool["cands1"]

    # Round 1 Step A: select initial blocks
    sel_init = select_blocks_from_pools(
        decoder_init, g0_float, g1_float, mat, fixed_cands0, fixed_cands1,
        M_blk0=init_pool["M_blk0"], M_blk1=init_pool["M_blk1"],
        block0=block0, block1=block1, selection_mode="material_true", device=device,
    )
    best_raw0 = sel_init["raw0"]
    best_raw1 = sel_init["raw1"]
    best_dec = copy.deepcopy(decoder_init)
    best_psnr, best_g0d, best_g1d, best_rec = _verify_and_eval_raw(best_raw0, best_raw1, best_dec)

    history: List[Dict[str, Any]] = [{
        "iter": 0,
        "strategy": strategy,
        "best_psnr": float(best_psnr),
        "step_b_psnr": float(best_psnr),
        "step_a_psnr": float(best_psnr),
        "step_b_accepted": True,
        "step_a_accepted": True,
        "round_gain_db": 0.0,
        "elapsed_seconds": float(time.perf_counter() - t_start),
    }]
    no_improve_streak = 0
    bx0, by0 = [int(x) for x in block0.lower().split("x")]
    bx1, by1 = [int(x) for x in block1.lower().split("x")]

    for it in range(1, int(max_iters) + 1):
        # Step B: Freeze real ASTC decoded grids, fine-tune decoder
        dec_ft, _ = fine_tune_decoder_post_astc(
            best_dec, best_g0d, best_g1d, mat,
            steps=ft_steps_per_round, seed=seed + it * 17, device=device,
        )
        psnr_b, _, _, _ = _verify_and_eval_raw(best_raw0, best_raw1, dec_ft)
        step_b_acc = bool(psnr_b > best_psnr + 1e-6)
        if step_b_acc:
            best_dec = dec_ft
            psnr_before_a = best_psnr
            best_psnr = psnr_b
        else:
            psnr_before_a = best_psnr

        # Step C & Step A: Update sensitivity / candidate pool and search blocks
        extra0: List[List[float]] = []
        extra1: List[List[float]] = []
        if strategy == "fixed_initial":
            cands0 = fixed_cands0
            cands1 = fixed_cands1
            mb0 = init_pool["M_blk0"]
            mb1 = init_pool["M_blk1"]
        else:
            # High-error-region targeting computes top-25% error block M_blk prototypes
            if strategy == "high_error_region":
                rec_cur = np.clip(decode_grids_with_decoder(best_dec, best_g0d, best_g1d, mat.height, mat.width, device=device), 0.0, 1.0)
                px_err = np.mean((rec_cur - mat.tensor) ** 2, axis=-1)
                # Build pool first to grab M_blk0, M_blk1
                pool_cur = build_candidate_pool_for_grids(
                    best_dec, g0_float, g1_float, mat,
                    block0=block0, block1=block1, quality=quality, num_candidates=9,
                    cache=cache, astc_codec=astc_codec, device=device,
                )
                mb0, mb1 = pool_cur["M_blk0"], pool_cur["M_blk1"]
                # Top-25% high-error block indices in material space
                nby0, nbx0 = mb0.shape[:2]
                blk_err0 = np.zeros((nby0, nbx0), dtype=np.float64)
                for byi in range(nby0):
                    ys, ye = byi * by0, min(mat.height, (byi + 1) * by0)
                    for bxi in range(nbx0):
                        xs, xe = bxi * bx0, min(mat.width, (bxi + 1) * bx0)
                        blk_err0[byi, bxi] = float(np.mean(px_err[ys:ye, xs:xe]))
                thr0 = np.percentile(blk_err0, 75.0)
                mask0 = (blk_err0 >= thr0).reshape(-1)
                hi_M0 = mb0.reshape(-1, 4, 4)[mask0]
                if len(hi_M0) >= 2:
                    extra0 = _kmeans_4d_cw_prototypes(hi_M0[:, None, :, :], k=2)
                nby1, nbx1 = mb1.shape[:2]
                blk_err1 = np.zeros((nby1, nbx1), dtype=np.float64)
                sy1, sx1 = mat.height / float(g1_float.shape[0]), mat.width / float(g1_float.shape[1])
                for byi in range(nby1):
                    ys, ye = int(byi * by1 * sy1), min(mat.height, int((byi + 1) * by1 * sy1))
                    for bxi in range(nbx1):
                        xs, xe = int(bxi * bx1 * sx1), min(mat.width, int((bxi + 1) * bx1 * sx1))
                        blk_err1[byi, bxi] = float(np.mean(px_err[ys:max(ys + 1, ye), xs:max(xs + 1, xe)]))
                thr1 = np.percentile(blk_err1, 75.0)
                mask1 = (blk_err1 >= thr1).reshape(-1)
                hi_M1 = mb1.reshape(-1, 4, 4)[mask1]
                if len(hi_M1) >= 2:
                    extra1 = _kmeans_4d_cw_prototypes(hi_M1[:, None, :, :], k=2)
                pool_cur = build_candidate_pool_for_grids(
                    best_dec, g0_float, g1_float, mat,
                    block0=block0, block1=block1, quality=quality, num_candidates=9,
                    cache=cache, astc_codec=astc_codec, extra_cws0=extra0, extra_cws1=extra1, device=device,
                )
            else:
                pool_cur = build_candidate_pool_for_grids(
                    best_dec, g0_float, g1_float, mat,
                    block0=block0, block1=block1, quality=quality, num_candidates=11,
                    cache=cache, astc_codec=astc_codec, device=device,
                )
                mb0, mb1 = pool_cur["M_blk0"], pool_cur["M_blk1"]
            cands0 = list(pool_cur["cands0"])
            cands1 = list(pool_cur["cands1"])
            if strategy in ("keep_history_best", "high_error_region"):
                hdr0, blks0 = extract_astc_block_payloads(best_raw0)
                hdr1, blks1 = extract_astc_block_payloads(best_raw1)
                cands0.insert(0, {"cfg": {"tag": "hist_best"}, "hdr": hdr0, "blocks": blks0, "grid": best_g0d, "encode_s": 0.0})
                cands1.insert(0, {"cfg": {"tag": "hist_best"}, "hdr": hdr1, "blocks": blks1, "grid": best_g1d, "encode_s": 0.0})

        init_s0 = np.zeros(mb0.shape[:2], dtype=np.int32) if strategy in ("keep_history_best", "high_error_region") else None
        init_s1 = np.zeros(mb1.shape[:2], dtype=np.int32) if strategy in ("keep_history_best", "high_error_region") else None
        sel_a = select_blocks_from_pools(
            best_dec, g0_float, g1_float, mat, cands0, cands1,
            M_blk0=mb0, M_blk1=mb1, block0=block0, block1=block1,
            selection_mode="material_true", init_sel0=init_s0, init_sel1=init_s1, device=device,
        )
        psnr_a, g0d_a, g1d_a, rec_a = _verify_and_eval_raw(sel_a["raw0"], sel_a["raw1"], best_dec)
        step_a_acc = bool(psnr_a > best_psnr + 1e-6)
        if step_a_acc:
            best_raw0 = sel_a["raw0"]
            best_raw1 = sel_a["raw1"]
            best_g0d = g0d_a
            best_g1d = g1d_a
            best_rec = rec_a
            best_psnr = psnr_a

        total_round_gain = best_psnr - psnr_before_a
        if total_round_gain < min_gain_db:
            no_improve_streak += 1
        else:
            no_improve_streak = 0

        history.append({
            "iter": it,
            "strategy": strategy,
            "best_psnr": float(best_psnr),
            "step_b_psnr": float(psnr_b),
            "step_a_psnr": float(psnr_a),
            "step_b_accepted": step_b_acc,
            "step_a_accepted": step_a_acc,
            "round_gain_db": float(total_round_gain),
            "elapsed_seconds": float(time.perf_counter() - t_start),
        })
        if no_improve_streak >= patience and it >= max(record_iters):
            break
        if no_improve_streak >= patience:
            # Fill remaining milestone markers with early-stop flat line or stop cleanly
            break

    # Save final best assets cleanly
    p0_final = out_dir / "grid0.astc"
    p1_final = out_dir / "grid1.astc"
    p0_final.write_bytes(best_raw0)
    p1_final.write_bytes(best_raw1)
    dec_path = out_dir / "decoder.npz"
    dec_bytes = _export_decoder_npz(best_dec, dec_path)
    for tmpf in (out_dir / "_tmp0.astc", out_dir / "_tmp1.astc"):
        if tmpf.exists():
            tmpf.unlink()

    ev = evaluate_pbr_all_psnrs(mat, best_rec, compute_ssim=True, with_render=True)
    bf = compute_unified_byte_accounting(
        astc_path0=p0_final, astc_path1=p1_final,
        decoder_stats=best_dec.complexity_stats(),
        decoder_file_bytes=dec_bytes,
        metadata_bytes=0, num_pixels=mat.num_pixels,
        extra_files=[dec_path],
    )
    return best_dec, {
        "history": history,
        "final_psnr": float(best_psnr),
        "p0_path": str(p0_final),
        "p1_path": str(p1_final),
        "dec_path": str(dec_path),
        "elapsed_seconds": float(time.perf_counter() - t_start),
        "iters_completed": len(history),
        **ev, **bf,
    }


def run_task4_alternating(
    cfg: EXP006Config,
    root: Path,
    *,
    materials: Optional[Sequence[str]] = None,
    seeds: Sequence[int] = (0,),
    block: str = "6x6",
    size: int = 512,
    skip_existing: bool = True,
) -> Dict[str, Any]:
    """Task 4: Compare 4 alternating candidate strategies across iters 1,2,4,8,16."""
    t4_dir = root / "task4_alternating"
    t4_dir.mkdir(parents=True, exist_ok=True)
    curves_csv = t4_dir / "alternating_curves.csv"
    summary_csv = t4_dir / "alternating_summary.csv"

    if skip_existing and curves_csv.exists() and summary_csv.exists():
        return {"curves_csv": str(curves_csv), "summary_csv": str(summary_csv)}

    mats = list(materials) if materials is not None else list(cfg.all_materials)
    pbr_root = Path(cfg.pbr_root)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    codec = OfficialASTCCodec(quality=cfg.astc_quality)
    cache = ASTCEncodeCache(cache_dir=root / "_astc_cache", quality=cfg.astc_quality)

    strategies = ("fixed_initial", "refresh_cw", "keep_history_best", "high_error_region")
    curve_rows: List[Dict[str, Any]] = []
    summary_rows: List[Dict[str, Any]] = []

    for mat_name in mats:
        mat = load_pbr_material(mat_name, size=size, pbr_root=pbr_root, seed=cfg.data_seed)
        for seed in seeds:
            m2_mod, _ = get_or_train_m2_checkpoint(cfg, mat, "performance", block, seed)
            dec_m4d, g0_m4d, g1_m4d, _ = apply_latent_basis_transform(
                m2_mod.decoder,
                m2_mod.grids[0].detach().numpy(),
                m2_mod.grids[1].detach().numpy(),
                method="decoder_metric_rotation", mat=mat, device=device,
            )
            for strat in strategies:
                out_d = t4_dir / "assets" / f"{mat_name}_s{seed}_{strat}"
                _, res = run_alternating_astc_decoder_opt(
                    dec_m4d, g0_m4d, g1_m4d, mat, out_d,
                    block0=block, block1=block, quality=cfg.astc_quality,
                    max_iters=16, strategy=strat, ft_steps_per_round=400,
                    patience=3, min_gain_db=0.002, seed=seed,
                    cache=cache, astc_codec=codec, device=device,
                )
                hist = res["history"]
                for hrow in hist:
                    curve_rows.append({"material": mat_name, "seed": seed, "block": block, **hrow})

                # Record exact milestone values at 1, 2, 4, 8, 16 (holding final value if early-stopped!)
                milestones = {}
                for m_it in (1, 2, 4, 8, 16):
                    sub = [r for r in hist if r["iter"] <= m_it]
                    milestones[f"psnr_iter{m_it}"] = sub[-1]["best_psnr"]
                    milestones[f"time_iter{m_it}"] = sub[-1]["elapsed_seconds"]

                summary_rows.append({
                    "material": mat_name, "seed": seed, "block": block, "strategy": strat,
                    "iters_completed": res["iters_completed"],
                    "channel_weighted_psnr": res["channel_weighted_psnr"],
                    "mean_channel_psnr": res["mean_channel_psnr"],
                    "macro_map_psnr": res["macro_map_psnr"],
                    "normal_ang_mean_deg": res["normal_ang_mean_deg"],
                    "render_mean_psnr": res["render_mean_psnr"],
                    "bpp_runtime": res["bpp_runtime"],
                    "bpp_zlib9": res["bpp_zlib9"],
                    "elapsed_seconds": res["elapsed_seconds"],
                    **milestones,
                })
                print(
                    f"[task4] {mat_name} s{seed} {strat}: it1={milestones['psnr_iter1']:.3f} -> "
                    f"it{res['iters_completed']}={res['final_psnr']:.3f} ({res['elapsed_seconds']:.1f}s)",
                    flush=True,
                )

    pd.DataFrame(curve_rows).to_csv(curves_csv, index=False)
    pd.DataFrame(summary_rows).to_csv(summary_csv, index=False)
    return {"curves_csv": str(curves_csv), "summary_csv": str(summary_csv)}
