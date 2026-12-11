"""EXP-007 Publication Figures into `ntc_lab/reports/exp007/figures/`."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .exp005_rd_filtering import compute_pareto_frontier
from .exp007_baseline import EXP007Config, exp007_reports_dir


def _apply_style() -> None:
    plt.rcParams.update({
        "figure.dpi": 150,
        "savefig.dpi": 180,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "font.size": 9.5,
        "axes.titlesize": 10.5,
        "legend.fontsize": 8.0,
    })


def generate_exp007_figures(cfg: EXP007Config) -> Dict[str, List[str]]:
    _apply_style()
    rep = exp007_reports_dir()
    fig_dir = rep / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    figs: List[Path] = []

    # Fig 01: Task 0 Errata (Task 2 Fixed 6x6 Monotonicity + Measured Decoder Jacobians)
    p_t2e = rep / "task0_errata_task2_6x6.csv"
    p_jac = rep / "task0_errata_decoder_jacobians.csv"
    if p_t2e.exists() and p_jac.exists():
        t2e = pd.read_csv(p_t2e)
        jac = pd.read_csv(p_jac)
        fig, axes = plt.subplots(1, 2, figsize=(13.0, 4.8))
        axes[0].plot(t2e["old_buggy_bpp"], t2e["old_buggy_astc_psnr"], "o--", color="#d95f02", label="EXP-006 Buggy (block1 unfiltered)")
        axes[0].plot(t2e["bpp_runtime"], t2e["channel_weighted_psnr"], "s-", color="#1b9e77", label="Corrected Strict 6x6/6x6 Direct ASTC")
        if "m6_6x6_psnr" in t2e.columns:
            axes[0].plot(t2e["bpp_runtime"], t2e["m6_6x6_psnr"], "^-", color="#386cb0", label="Corrected Strict 6x6/6x6 M6")
        for _, r in t2e.iterrows():
            axes[0].annotate(str(r["res_pair"]), (r["bpp_runtime"], r["channel_weighted_psnr"]), xytext=(4, 4), textcoords="offset points", fontsize=7.5)
        axes[0].set_xlabel("Runtime Bitrate (bpp)")
        axes[0].set_ylabel("Channel-Weighted PSNR (dB)")
        axes[0].set_title("A. EXP-006 Task 2 Errata: Strict 6x6/6x6 Monotonicity")
        axes[0].legend()

        jg = jac.groupby("variant", sort=False)[["jac_frob_deployed", "amp_ratio_dT_over_dz", "astc_compress_drop_db"]].mean().reset_index()
        x = np.arange(len(jg))
        axes[1].bar(x - 0.18, jg["jac_frob_deployed"], width=0.35, color="#386cb0", label="||J_D||_F (Deployed)")
        axes[1].bar(x + 0.18, jg["amp_ratio_dT_over_dz"], width=0.35, color="#e7298a", label="Measured ||dT|| / ||eps||")
        axes[1].set_xticks(x)
        axes[1].set_xticklabels(jg["variant"], rotation=38, ha="right", fontsize=7.5)
        axes[1].set_ylabel("Magnitude / Amplification Ratio")
        axes[1].set_title("B. Measured Decoder Jacobian & Error Amplification (33 Ckpts)")
        axes[1].legend()
        fig.tight_layout()
        fp = fig_dir / "fig01_task0_errata_and_jacobians.png"
        fig.savefig(fp)
        plt.close(fig)
        figs.append(fp)

    # Fig 02: Task 0 6-Core x 3-Seed Affine vs Hard-Swish
    p_aff = rep / "task0_affine_6mat_validation.csv"
    if p_aff.exists():
        df_a = pd.read_csv(p_aff)
        g = df_a.groupby(["block", "stage", "variant"], as_index=False)[["channel_weighted_psnr", "normal_ang_mean_deg", "render_mean_psnr"]].mean()
        fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.6))
        labels = [f"{r['block']} {r['stage']}" for _, r in g[g["variant"] == "A_affine"].iterrows()]
        v_aff = g[g["variant"] == "A_affine"]["channel_weighted_psnr"].values
        v_hs = g[g["variant"] == "A_hard_swish"]["channel_weighted_psnr"].values
        x = np.arange(len(labels))
        axes[0].bar(x - 0.18, v_aff, width=0.35, color="#1b9e77", label="A_affine (6-mat x 3-seed)")
        axes[0].bar(x + 0.18, v_hs, width=0.35, color="#7570b3", label="A_hard_swish (6-mat x 3-seed)")
        axes[0].set_xticks(x)
        axes[0].set_xticklabels(labels, rotation=20, ha="right", fontsize=8.0)
        axes[0].set_ylabel("Channel-Weighted PSNR (dB)")
        axes[0].set_title("A. 6-Material x 3-Seed Paired Decoder Validation")
        axes[0].legend()

        n_aff = g[g["variant"] == "A_affine"]["normal_ang_mean_deg"].values
        n_hs = g[g["variant"] == "A_hard_swish"]["normal_ang_mean_deg"].values
        axes[1].bar(x - 0.18, n_aff, width=0.35, color="#1b9e77", label="A_affine")
        axes[1].bar(x + 0.18, n_hs, width=0.35, color="#7570b3", label="A_hard_swish")
        axes[1].set_xticks(x)
        axes[1].set_xticklabels(labels, rotation=20, ha="right", fontsize=8.0)
        axes[1].set_ylabel("Normal Mean Angular Error (deg)")
        axes[1].set_title("B. Normal Angular Error (Lower is Better)")
        axes[1].legend()
        fig.tight_layout()
        fp = fig_dir / "fig02_affine_6mat_validation.png"
        fig.savefig(fp)
        plt.close(fig)
        figs.append(fp)

    # Fig 03: Task 1 ASTC Math Error Decomposition & Task 2 N0/N1/N2/N3
    p_t1 = rep / "task1_astc_math_decomposition.csv"
    p_t2 = rep / "task2_native_param_sz256_6x6.csv"
    if p_t1.exists():
        df1 = pd.read_csv(p_t1)
        g1 = df1.groupby("block", sort=False)[
            ["rmse_cont_1p_sp", "rmse_decim_infill", "rmse_quant_bise", "rmse_int_round", "rmse_cont_dual_plane", "rmse_cont_2part", "rmse_real_astcenc"]
        ].mean().reset_index()
        fig, axes = plt.subplots(1, 2 if p_t2.exists() else 1, figsize=(13.5 if p_t2.exists() else 7.2, 4.7))
        ax0 = axes[0] if p_t2.exists() else axes
        x = np.arange(len(g1))
        for col, lbl, colr in (
            ("rmse_cont_1p_sp", "1p-sp Cont", "#386cb0"),
            ("rmse_decim_infill", "+Decim Infill", "#7570b3"),
            ("rmse_quant_bise", "+BISE Quant", "#e7298a"),
            ("rmse_cont_dual_plane", "1p Dual-Plane", "#1b9e77"),
            ("rmse_real_astcenc", "Official astcenc", "#222222"),
        ):
            ax0.plot(x, g1[col], "o-", color=colr, label=lbl)
        ax0.set_xticks(x)
        ax0.set_xticklabels(g1["block"])
        ax0.set_ylabel("Feature Grid RMSE")
        ax0.set_title("A. ASTC Latent Approximation Stage Decomposition")
        ax0.legend()

        if p_t2.exists():
            df2 = pd.read_csv(p_t2)
            g2 = df2.groupby(["param_type", "is_legal_astc"], sort=False, as_index=False)[["pre_export_psnr", "channel_weighted_psnr"]].mean()
            x2 = np.arange(len(g2))
            cols = ["#1b9e77" if bool(lg) else "#ffb454" for lg in g2["is_legal_astc"]]
            axes[1].bar(x2, g2["channel_weighted_psnr"], color=cols)
            axes[1].set_xticks(x2)
            axes[1].set_xticklabels(g2["param_type"], rotation=35, ha="right", fontsize=7.5)
            axes[1].set_ylabel("PSNR (dB)")
            axes[1].set_title("B. Task 2: N0 vs N1 (Non-Legal) vs N2/N3 (Legal 128-bit)")
        fig.tight_layout()
        fp = fig_dir / "fig03_astc_math_and_native_param.png"
        fig.savefig(fp)
        plt.close(fig)
        figs.append(fp)

    # Fig 04: Task 3 Training Tracks (Track A/B/C) + Strategy Comparison
    for sz in (256, 512):
        p_t3 = rep / f"task3_training_tracks_sz{sz}_6x6.csv"
        if p_t3.exists():
            df3 = pd.read_csv(p_t3)
            g3 = df3.groupby(["track", "opt_strategy"], sort=False, as_index=False)[["pre_export_psnr", "channel_weighted_psnr", "quant_drop_db"]].mean()
            fig, ax = plt.subplots(figsize=(11.5, 4.8))
            lbls = [f"{r['track']}\n({r['opt_strategy']})" for _, r in g3.iterrows()]
            x = np.arange(len(g3))
            ax.bar(x - 0.17, g3["pre_export_psnr"], width=0.33, color="#6ea8fe", label="Pre-Export STE/Cont PSNR")
            ax.bar(x + 0.17, g3["channel_weighted_psnr"], width=0.33, color="#1b9e77", label="Real Legal 128-bit ASTC + FT PSNR")
            ax.set_xticks(x)
            ax.set_xticklabels(lbls, rotation=28, ha="right", fontsize=7.8)
            ax.set_ylabel("Channel-Weighted PSNR (dB)")
            ax.set_title(f"Task 3: ASTC-Native Training Tracks & Strategies ({sz}x{sz} 6x6)")
            ax.legend()
            fig.tight_layout()
            fp = fig_dir / f"fig04_task3_tracks_sz{sz}.png"
            fig.savefig(fp)
            plt.close(fig)
            figs.append(fp)

    # Fig 05: Task 4 Semantics & Task 5 Compression-Aware Objectives
    p_t4 = rep / "task4_semantics_sz512.csv"
    p_t5 = rep / "task5_objectives_sz512_6x6.csv"
    if p_t4.exists() or p_t5.exists():
        fig, axes = plt.subplots(1, 2, figsize=(14.0, 4.8))
        if p_t4.exists():
            df4 = pd.read_csv(p_t4)
            g4 = df4.groupby("variant", sort=False, as_index=False)[["channel_weighted_psnr", "normal_ang_mean_deg", "bpp_runtime_fp16"]].mean()
            x4 = np.arange(len(g4))
            axes[0].bar(x4, g4["channel_weighted_psnr"], color="#386cb0")
            axes[0].set_xticks(x4)
            axes[0].set_xticklabels(g4["variant"], rotation=35, ha="right", fontsize=7.5)
            axes[0].set_ylabel("Channel-Weighted PSNR (dB)")
            axes[0].set_title("A. Task 4: Material Semantic Encodings (S0..S4)")
        if p_t5.exists():
            df5 = pd.read_csv(p_t5)
            g5 = df5.groupby("strategy", sort=False, as_index=False)[["raw_direct_astc_psnr", "channel_weighted_psnr"]].mean()
            x5 = np.arange(len(g5))
            axes[1].bar(x5 - 0.18, g5["raw_direct_astc_psnr"], width=0.35, color="#ffb454", label="Raw ASTC (Before M4-D/Alt)")
            axes[1].bar(x5 + 0.18, g5["channel_weighted_psnr"], width=0.35, color="#1b9e77", label="Final ASTC (+M4-D/Alt4)")
            axes[1].set_xticks(x5)
            axes[1].set_xticklabels(g5["strategy"], rotation=42, ha="right", fontsize=7.0)
            axes[1].set_ylabel("Channel-Weighted PSNR (dB)")
            axes[1].set_ylim(0, 39.5)
            axes[1].set_title("B. Task 5: Compression-Aware Objectives (R0..R5)")
            axes[1].legend(loc="upper right")
        fig.tight_layout()
        fp = fig_dir / "fig05_semantics_and_objectives.png"
        fig.savefig(fp)
        plt.close(fig)
        figs.append(fp)

    # Fig 06: Task 6 Ultra-Low-Bitrate Frontier (0.3-5.0 bpp + 1-Tex vs 2-Tex vs Direct ASTC)
    p_t6 = rep / "task6_ultralow_rd_sz512.csv"
    if p_t6.exists():
        df6 = pd.read_csv(p_t6)
        g6 = df6.groupby(["tag", "method_family"], as_index=False)[["bpp_runtime", "channel_weighted_psnr", "render_mean_psnr"]].mean()
        fig, ax = plt.subplots(figsize=(9.5, 5.2))
        colors = {"FNTC_2Tex_8D_Affine": "#1b9e77", "FNTC_1Tex_4D_Affine": "#386cb0", "Direct_packed": "#d95f02", "Direct_per_map": "#7570b3", "Direct_packed_thorough": "#e7298a"}
        for fam, sub in g6.groupby("method_family"):
            sub_s = sub.sort_values("bpp_runtime")
            ax.plot(sub_s["bpp_runtime"], sub_s["channel_weighted_psnr"], "o-", color=colors.get(fam, "#888"), label=fam)
        ax.set_xlabel("Runtime Bitrate (bpp)")
        ax.set_ylabel("Channel-Weighted PSNR (dB)")
        ax.set_title("Task 6: Ultra-Low Bitrate Frontier (0.3 - 5.0 bpp) & 1-Tex vs 2-Tex")
        ax.legend()
        fig.tight_layout()
        fp = fig_dir / "fig06_ultralow_rd_frontier.png"
        fig.savefig(fp)
        plt.close(fig)
        figs.append(fp)

    # Fig 07: Task 7 Multiscale Arbitrary Ratio LOD + Task 8/9 Pareto Frontier
    p_t7 = rep / "task7_multiscale_sz512_6x6.csv"
    p_t9 = rep / "task9_final_validation_full.csv"
    if p_t7.exists() or p_t9.exists():
        fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.8))
        if p_t7.exists():
            df7 = pd.read_csv(p_t7)
            sub7 = df7[df7["eval_mode"].isin(["mip_0", "mip_1", "mip_2", "mip_3", "mip_4", "trilinear_0.5", "trilinear_1.5", "aniso2x_lod1.0"])]
            g7 = sub7.groupby(["method", "eval_mode"], sort=False, as_index=False)["psnr"].mean()
            for meth, msub in g7.groupby("method"):
                axes[0].plot(msub["eval_mode"], msub["psnr"], "o-", label=meth)
            axes[0].tick_params(axis="x", rotation=30, labelsize=7.5)
            axes[0].set_ylabel("PSNR (dB)")
            axes[0].set_title("A. Task 7: Arbitrary-Ratio Generalized LOD Mip & Trilinear Quality")
            axes[0].legend(fontsize=7.2)
        if p_t9.exists():
            df9 = pd.read_csv(p_t9)
            g9 = df9[df9["size"] == 512].groupby(["point_tag", "codec_family"], as_index=False)[["bpp_runtime", "channel_weighted_psnr"]].mean()
            for cf, sub9 in g9.groupby("codec_family"):
                s9 = sub9.sort_values("bpp_runtime")
                axes[1].plot(s9["bpp_runtime"], s9["channel_weighted_psnr"], "s-", label=cf)
            axes[1].set_xlabel("Runtime Bitrate (bpp)")
            axes[1].set_ylabel("Mean PSNR across 6 Core + 3 Unseen (dB)")
            axes[1].set_title("B. Task 9: Final 512x512 Rate-Distortion Frontier (6 Core + 3 Unseen)")
            axes[1].legend(fontsize=7.5)
        fig.tight_layout()
        fp = fig_dir / "fig07_multiscale_and_final_pareto.png"
        fig.savefig(fp)
        plt.close(fig)
        figs.append(fp)

    return {"figures": [str(f) for f in figs]}
