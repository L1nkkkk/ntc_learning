"""EXP-005 Publication-Quality Matplotlib Figures (saved to reports/exp005/figures/)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .exp005_rd_filtering import compute_pareto_frontier


def _setup_style() -> None:
    plt.rcParams.update({
        "figure.dpi": 160,
        "savefig.dpi": 180,
        "font.size": 9.5,
        "axes.titlesize": 10.5,
        "axes.labelsize": 9.5,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "legend.frameon": True,
        "legend.framealpha": 0.9,
        "legend.fontsize": 8.0,
    })


def generate_exp005_figures(run_root: Path, out_dir: Path) -> List[Path]:
    """Render all EXP-005 analysis, mechanism, ablation, RD frontier, and filtering figures."""
    _setup_style()
    out_dir.mkdir(parents=True, exist_ok=True)
    saved: List[Path] = []

    # 1. Task 2 ASTC Compressibility & Predictors
    t2_csv = run_root / "task2_astc_compressibility.csv"
    if t2_csv.exists():
        df2 = pd.read_csv(t2_csv)
        df6 = df2[df2["block"] == "6x6"].copy()
        fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.3))

        # Panel A: Effective rank & 1-line residual by source
        order = ["gt_albedo", "gt_normal", "gt_scalars_packed", "fntc_quality_grid0", "fntc_quality_grid1", "fntc_performance_grid0", "fntc_performance_grid1"]
        labels = ["GT Albedo", "GT Normal", "GT Scalars", "Qual G0", "Qual G1", "Perf G0", "Perf G1"]
        g = df6.groupby("source", as_index=False).mean(numeric_only=True)
        g["ord"] = g["source"].apply(lambda s: order.index(s) if s in order else 99)
        g = g.sort_values("ord")
        x = np.arange(len(g))
        colors = ["#4ec9a0", "#4ec9a0", "#4ec9a0", "#6ea8fe", "#6ea8fe", "#ffb454", "#ffb454"]
        axes[0].bar(x, g["effective_rank"], color=colors[: len(g)], edgecolor="#222", linewidth=0.7)
        axes[0].set_xticks(x)
        axes[0].set_xticklabels([labels[order.index(s)] if s in order else s for s in g["source"]], rotation=22, ha="right")
        axes[0].set_ylabel("Mean Block Effective Rank (1..4)")
        axes[0].set_title("(a) Block Effective Rank: GT vs FNTC Grids")

        # Panel B: 1-line endpoint residual vs ASTC block PSNR
        axes[1].bar(x, g["full_image_astc_psnr"], color=colors[: len(g)], edgecolor="#222", linewidth=0.7)
        axes[1].set_xticks(x)
        axes[1].set_xticklabels([labels[order.index(s)] if s in order else s for s in g["source"]], rotation=22, ha="right")
        axes[1].set_ylabel("ASTC 6x6 Reconstruction PSNR (dB)")
        axes[1].set_title("(b) ASTC 6x6 Feature Reconstruction PSNR")

        # Panel C: Spearman correlation of predictors with real block MSE
        preds = [
            ("corr_line1_spearman", "1-Line Res"),
            ("corr_part2_spearman", "2-Part Res"),
            ("corr_wgrid_spearman", "Weight Decim"),
            ("corr_tv_spearman", "Spatial TV"),
            ("corr_effrank_spearman", "Eff Rank"),
        ]
        lat_sub = df6[df6["source"].str.contains("grid")]
        vals = [lat_sub[c].mean() for c, _ in preds]
        axes[2].barh([n for _, n in preds][::-1], vals[::-1], color="#5b8def", edgecolor="#222")
        axes[2].set_xlim(0.0, 1.05)
        axes[2].set_xlabel("Mean Spearman Correlation vs Real ASTC MSE")
        axes[2].set_title("(c) Local Structural Predictors of ASTC MSE")
        for i, v in enumerate(vals[::-1]):
            axes[2].text(v + 0.02, i, f"{v:.3f}", va="center", fontsize=8)

        fig.tight_layout()
        p = out_dir / "fig01_astc_compressibility.png"
        fig.savefig(p)
        plt.close(fig)
        saved.append(p)

    # 2. Task 3 Jacobian & Controlled Error Propagation
    t3_ctrl = run_root / "task3_controlled_perturbation.csv"
    t3_prop = run_root / "task3_error_propagation.csv"
    if t3_ctrl.exists() and t3_prop.exists():
        dfc = pd.read_csv(t3_ctrl)
        dfp = pd.read_csv(t3_prop)
        fig, axes = plt.subplots(1, 3, figsize=(15.0, 4.4))

        # Panel A: Pixel error correlation: latent MSE vs Taylor J_D eps
        dfp6 = dfp[dfp["block"] == "6x6"].groupby(["preset", "activation"], as_index=False).mean(numeric_only=True)
        short_act = {"affine": "Affine", "leaky_relu": "LeakyR", "hard_swish": "HardSw", "exp003_mlp": "MLP"}
        labels_a = [f"{r.preset[:4]}:{short_act.get(r.activation, r.activation)}" for r in dfp6.itertuples()]
        xa = np.arange(len(dfp6))
        axes[0].bar(xa - 0.18, dfp6["px_corr_latent_vs_dT"], width=0.35, label="Latent ||eps||^2", color="#9aa4b2")
        axes[0].bar(xa + 0.18, dfp6["px_corr_taylor_vs_dT"], width=0.35, label="1st-order ||J_D eps||^2", color="#4ec9a0")
        axes[0].set_xticks(xa)
        axes[0].set_xticklabels(labels_a, fontsize=8, rotation=24, ha="right")
        axes[0].set_ylim(0.5, 1.03)
        axes[0].set_ylabel("Per-Pixel Pearson r vs True dT MSE")
        axes[0].set_title("(a) Spatial Distortion Prediction (Taylor vs Latent MSE)")
        axes[0].legend()

        # Panel B: Controlled equal-L2 perturbations on Quality Hard-Swish 6x6
        sub_c = dfc[(dfc["preset"] == "quality") & (dfc["activation"] == "hard_swish")]
        conds = ["real_astc", "matched_cov_gauss", "matched_diag_gauss", "matched_iso_gauss", "permuted_channel_astc"]
        clabels = ["Real ASTC", "Cov-Matched\nGauss", "Diag-Var\nGauss", "Isotropic\nGauss", "Channel-\nPermuted"]
        c_means = [sub_c[sub_c["condition"] == c]["gt_psnr"].mean() for c in conds]
        c_cols = ["#4ec9a0", "#6ea8fe", "#ffb454", "#e67e22", "#f2777a"]
        axes[1].bar(np.arange(len(conds)), c_means, color=c_cols, edgecolor="#222")
        axes[1].set_xticks(np.arange(len(conds)))
        axes[1].set_xticklabels(clabels, fontsize=7.8)
        axes[1].set_ylabel("Material Reconstruction PSNR (dB)")
        axes[1].set_title("(b) Controlled Equal-L2 Perturbation (Quality Hard-Swish)")
        for i, v in enumerate(c_means):
            axes[1].text(i, v + 0.15, f"{v:.2f}", ha="center", fontsize=8)

        # Panel C: Architecture isolation (Latent MSE vs Jacobian ||J||_F)
        axes[2].scatter(dfp6["latent_eps_mse"], dfp6["comp_gt_psnr"], s=90, color="#6ea8fe", edgecolor="#111")
        offsets_c = {
            ("perf", "hard_swish"): (-52, -13),
            ("qual", "hard_swish"): (6, -12),
            ("qual", "exp003_mlp"): (-58, 6),
        }
        for r in dfp6.itertuples():
            oxy = offsets_c.get((r.preset[:4], r.activation), (5, 5))
            axes[2].annotate(f"{r.preset[:4]}:{short_act.get(r.activation, r.activation)}", (r.latent_eps_mse, r.comp_gt_psnr),
                             textcoords="offset points", xytext=oxy, fontsize=8)
        axes[2].set_xlabel("ASTC Latent Feature MSE")
        axes[2].set_ylabel("Post-ASTC Material PSNR (dB)")
        axes[2].set_title("(c) Post-ASTC PSNR vs Latent Feature MSE Across Decoders")

        fig.tight_layout()
        p = out_dir / "fig02_jacobian_error_propagation.png"
        fig.savefig(p)
        plt.close(fig)
        saved.append(p)

    # 3. Phase 2 Mechanisms (M4-C equal budget, M4-D Basis, M3 vs M0_ext)
    m4c_csv = run_root / "phase2_m4c_candidates.csv"
    m4d_csv = run_root / "phase2_m4d_basis.csv"
    m3_csv = run_root / "phase2_m3_aitl.csv"
    if m4c_csv.exists() and m4d_csv.exists():
        df_c = pd.read_csv(m4c_csv)
        df_d = pd.read_csv(m4d_csv)
        fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.4))

        # Panel A: M4-C equal-candidate delta over single_default
        piv_c = df_c.pivot_table(index=["material", "config", "seed"], columns="mode", values="channel_weighted_psnr")
        for col, lbl, clr in (
            ("latent_mse", "Cand: Latent MSE\n(Equal Budget)", "#9aa4b2"),
            ("decoder_quad", "Cand: Decoder Quad\n(M_block)", "#6ea8fe"),
            ("material_true", "Cand: Material True\n(Checkerboard)", "#4ec9a0"),
        ):
            if col in piv_c.columns and "single_default" in piv_c.columns:
                pass
        modes_c = ["latent_mse", "decoder_quad", "material_true"]
        deltas_c = [(piv_c[m] - piv_c["single_default"]).mean() if m in piv_c.columns else 0.0 for m in modes_c]
        axes[0].bar(np.arange(3), deltas_c, color=["#9aa4b2", "#6ea8fe", "#4ec9a0"], edgecolor="#222")
        axes[0].set_xticks(np.arange(3))
        axes[0].set_xticklabels(["Latent MSE\n(Equal Ctrl)", "Decoder Quad\n(M_block)", "Material True\n(Checkerboard)"], fontsize=8.5)
        axes[0].set_ylabel("Mean Delta PSNR vs Single Default (dB)")
        axes[0].set_title("(a) M4-C Equal-Candidate Selection (Phase 2)")
        for i, v in enumerate(deltas_c):
            axes[0].text(i, v + 0.015, f"+{v:.3f}", ha="center", fontsize=8.5)

        # Panel B: M4-D Basis Transform delta over identity default
        piv_d = df_d.pivot_table(index=["material", "config", "seed"], columns="basis_method", values="astc_cw_psnr")
        b_methods = ["identity", "pca_rotation", "constrained_scaling", "decoder_metric_rotation", "small_joint_opt"]
        b_labels = ["Identity\n(+cw)", "PCA\nRotation", "Constrained\nScaling", "Metric\nRotation", "Joint Cayley\nOpt (M4-D)"]
        b_deltas = [(piv_d[m] - piv_d["identity"]).mean() if m in piv_d.columns else 0.0 for m in b_methods]
        b_cols = ["#9aa4b2" if v <= 0.01 else "#ffb454" if v < 0.25 else "#4ec9a0" for v in b_deltas]
        axes[1].bar(np.arange(len(b_methods)), b_deltas, color=b_cols, edgecolor="#222")
        axes[1].axhline(0.0, color="#333", linewidth=0.8)
        axes[1].set_xticks(np.arange(len(b_methods)))
        axes[1].set_xticklabels(b_labels, fontsize=8)
        axes[1].set_ylabel("Mean Delta PSNR vs Identity (+cw) (dB)")
        axes[1].set_title("(b) M4-D Per-Grid 4x4 Invertible Basis Transform")
        for i, v in enumerate(b_deltas):
            axes[1].text(i, v + (0.02 if v >= 0 else -0.05), f"{v:+.3f}", ha="center", fontsize=8)

        # Panel C: M3 ASTC-in-the-loop vs M0_ext equal-steps control
        if m3_csv.exists():
            df_3 = pd.read_csv(m3_csv)
            piv_3 = df_3.pivot_table(index=["material", "config", "seed"], columns="variant", values="astc_default_psnr")
            if "M0_ext_equal_steps_ctrl" in piv_3.columns and "M3_astc_in_loop_default" in piv_3.columns:
                p1_df = pd.read_csv(run_root / "phase1_m0_m1_m4a.csv")
                m0_ref = p1_df[p1_df["method"] == "M0_baseline"].set_index(["material", "config", "seed"])["channel_weighted_psnr"]
                joined = piv_3.join(m0_ref, how="inner")
                d_ext = (joined["M0_ext_equal_steps_ctrl"] - joined["channel_weighted_psnr"]).mean()
                d_m3 = (joined["M3_astc_in_loop_default"] - joined["channel_weighted_psnr"]).mean()
                d_full = (joined["M3_plus_M4DC_M1"] - joined["channel_weighted_psnr"]).mean() if "M3_plus_M4DC_M1" in joined.columns else 0.0
                axes[2].bar([0, 1, 2], [d_ext, d_m3, d_full], color=["#9aa4b2", "#ffb454", "#4ec9a0"], edgecolor="#222")
                axes[2].set_xticks([0, 1, 2])
                axes[2].set_xticklabels(["M0_ext\n(+600 Normal Steps)", "M3 ASTC-in-Loop\n(+600 STE Steps)", "M3 + M4-D\n+ M4-C + M1"], fontsize=8)
                axes[2].set_ylabel("Mean Delta PSNR vs M0 (dB)")
                axes[2].set_title("(c) M3 ASTC-in-Loop vs Equal-Step Control")
                for i, v in enumerate([d_ext, d_m3, d_full]):
                    axes[2].text(i, v + 0.02, f"{v:+.3f}", ha="center", fontsize=8.5)

        fig.tight_layout()
        p = out_dir / "fig03_phase2_mechanisms.png"
        fig.savefig(p)
        plt.close(fig)
        saved.append(p)

    # 4. Task 6 Full Ablation M0..M6 + Paired Seed Gain Distribution
    abl_csv = run_root / "phase3_ablation.csv"
    if abl_csv.exists():
        df_a = pd.read_csv(abl_csv)
        piv_psnr = df_a.pivot_table(index=["material", "config", "seed"], columns="method", values="channel_weighted_psnr")
        piv_norm = df_a.pivot_table(index=["material", "config", "seed"], columns="method", values="normal_ang_mean_deg")

        methods_ord = [m for m in ["M0", "M1", "M2", "M3", "M4_cand_only", "M4", "M4_plus_M1", "M5", "M6"] if m in piv_psnr.columns]
        cfgs_ord = [c for c in ["perf_512_6x6", "perf_512_8x8", "qual_512_6x6", "perf_1024_6x6"] if c in df_a["config"].unique()]

        fig, axes = plt.subplots(1, 3, figsize=(16.0, 4.6))

        # Panel A: Grouped Delta PSNR vs M0 by Config
        x = np.arange(len(methods_ord))
        w = 0.2
        c_pal = ["#4e79a7", "#f28e2b", "#59a14f", "#b07aa1"]
        for ci, cname in enumerate(cfgs_ord):
            sub_idx = piv_psnr.index.get_level_values("config") == cname
            sub_p = piv_psnr[sub_idx]
            deltas = [(sub_p[m] - sub_p["M0"]).mean() for m in methods_ord]
            axes[0].bar(x + (ci - 1.5) * w, deltas, width=w, label=cname, color=c_pal[ci % len(c_pal)])
        axes[0].axhline(0.0, color="#222", linewidth=0.8)
        axes[0].set_xticks(x)
        axes[0].set_xticklabels(methods_ord, rotation=28, ha="right", fontsize=8)
        axes[0].set_ylabel("Delta PSNR vs M0 (dB)")
        axes[0].set_title("(a) M0..M6 Full Ablation Across Configs (6 Mats x 3 Seeds)")
        axes[0].legend(loc="upper left")

        # Panel B: Paired-seed improvement distribution (M4 - M0, M6 - M0)
        if "M4" in piv_psnr.columns and "M6" in piv_psnr.columns:
            d_m4 = (piv_psnr["M4"] - piv_psnr["M0"]).dropna().values
            d_m41 = (piv_psnr["M4_plus_M1"] - piv_psnr["M0"]).dropna().values if "M4_plus_M1" in piv_psnr.columns else d_m4
            d_m6 = (piv_psnr["M6"] - piv_psnr["M0"]).dropna().values
            bp = axes[1].boxplot([d_m4, d_m41, d_m6], tick_labels=["M4\n(Dec-Aware ASTC)", "M4 + M1\n(+Post-FT)", "M6\n(Full Joint)"], patch_artist=True)
            for patch, clr in zip(bp["boxes"], ["#6ea8fe", "#ffb454", "#4ec9a0"]):
                patch.set_facecolor(clr)
                patch.set_alpha(0.85)
            axes[1].axhline(0.0, color="#333", linestyle="--", linewidth=0.8)
            axes[1].set_ylabel("Paired-Seed Gain Over M0 (dB)")
            axes[1].set_title("(b) Paired-Seed Gain Distribution (All 72 Runs)")

        # Panel C: Normal Angular Error reduction (M0 vs M4 vs M6)
        if "M6" in piv_norm.columns:
            m_sub = [m for m in ["M0", "M1", "M3", "M4", "M5", "M6"] if m in piv_norm.columns]
            dn = [(piv_norm[m] - piv_norm["M0"]).mean() for m in m_sub]
            axes[2].bar(np.arange(len(m_sub)), dn, color="#4ec9a0", edgecolor="#222")
            axes[2].axhline(0.0, color="#222", linewidth=0.8)
            axes[2].set_xticks(np.arange(len(m_sub)))
            axes[2].set_xticklabels(m_sub, fontsize=8.5)
            axes[2].set_ylabel("Mean Normal Angular Error Delta vs M0 (deg)")
            axes[2].set_title("(c) Normal Angular Error Change (Lower is Better)")
            for i, v in enumerate(dn):
                axes[2].text(i, v - 0.02 if v < 0 else v + 0.01, f"{v:+.3f}°", ha="center", fontsize=8)

        fig.tight_layout()
        p = out_dir / "fig04_ablation_m0_m6.png"
        fig.savefig(p)
        plt.close(fig)
        saved.append(p)

    # 5. Task 7 Fair Rate-Distortion Curves & Direct ASTC Pareto Frontier
    dir_csv = run_root / "phase3_direct_astc.csv"
    if abl_csv.exists() and dir_csv.exists():
        df_a = pd.read_csv(abl_csv)
        df_d5 = pd.read_csv(dir_csv)
        df_a512 = df_a[df_a["size"] == 512]
        df_d512 = df_d5[df_d5["size"] == 512]

        # Overall average RD plot (left) + Normal Angular Error RD (right)
        fig, axes = plt.subplots(1, 2, figsize=(14.0, 5.2))
        for layout, lbl, marker, clr in (
            ("packed", "Direct ASTC Packed", "o-", "#777777"),
            ("per_map", "Direct ASTC Per-Map", "s--", "#aaaaaa"),
            ("mixed_packed", "Direct ASTC Mixed Block", "^:", "#3498db"),
        ):
            sub = df_d512[df_d512["layout"] == layout].groupby("codec", as_index=False).mean(numeric_only=True).sort_values("bpp_runtime")
            if len(sub) > 0:
                if layout == "packed":
                    front = pd.DataFrame(compute_pareto_frontier(sub.to_dict("records")))
                    axes[0].plot(front["bpp_runtime"], front["channel_weighted_psnr"], marker, color="#222222", lw=2.0, label="Direct ASTC Packed Pareto")
                    axes[1].plot(front["bpp_runtime"], front["normal_ang_mean_deg"], marker, color="#222222", lw=2.0, label="Direct ASTC Packed")
                else:
                    axes[0].plot(sub["bpp_runtime"], sub["channel_weighted_psnr"], marker, color=clr, alpha=0.85, lw=1.4, label=lbl)
                    axes[1].plot(sub["bpp_runtime"], sub["normal_ang_mean_deg"], marker, color=clr, alpha=0.85, lw=1.4, label=lbl)

        for method, lbl, mkr, clr in (
            ("M0", "FNTC M0 (Baseline)", "D-", "#e74c3c"),
            ("M4", "FNTC M4 (Dec-Aware ASTC)", "P-", "#f39c12"),
            ("M6", "FNTC M6 (Joint Full)", "*-", "#2ecc71"),
        ):
            sub_m = df_a512[df_a512["method"] == method].groupby("config", as_index=False).mean(numeric_only=True).sort_values("bpp_runtime")
            if len(sub_m) > 0:
                axes[0].plot(sub_m["bpp_runtime"], sub_m["channel_weighted_psnr"], mkr, color=clr, lw=2.2, ms=8, label=lbl)
                axes[1].plot(sub_m["bpp_runtime"], sub_m["normal_ang_mean_deg"], mkr, color=clr, lw=2.2, ms=8, label=lbl)

        axes[0].set_xlabel("Actual Runtime Payload (bpp, GPU Textures + Decoder)")
        axes[0].set_ylabel("Channel-Weighted PSNR (dB)")
        axes[0].set_title("(a) 512² Mean Rate-Distortion Curve (All 6 Materials)")
        axes[0].set_xlim(1.0, 14.0)
        axes[0].legend(loc="lower right")

        axes[1].set_xlabel("Actual Runtime Payload (bpp)")
        axes[1].set_ylabel("Normal Mean Angular Error (deg, lower=better)")
        axes[1].set_title("(b) 512² Normal Angular Fidelity vs Bitrate")
        axes[1].set_xlim(1.0, 14.0)
        axes[1].legend(loc="upper right")

        fig.tight_layout()
        p = out_dir / "fig05_rd_pareto_frontier.png"
        fig.savefig(p)
        plt.close(fig)
        saved.append(p)

        # Per-material 6-panel RD plots
        mats = sorted(df_a512["material"].unique())
        fig_m, axes_m = plt.subplots(2, 3, figsize=(15.5, 8.8))
        for ax, mname in zip(axes_m.flat, mats):
            dm = df_d512[(df_d512["material"] == mname) & (df_d512["layout"] == "packed")].sort_values("bpp_runtime")
            dm_mix = df_d512[(df_d512["material"] == mname) & (df_d512["layout"] == "mixed_packed")].sort_values("bpp_runtime")
            ax.plot(dm["bpp_runtime"], dm["channel_weighted_psnr"], "o-", color="#333", lw=1.6, ms=4, label="Direct Packed")
            if len(dm_mix):
                ax.plot(dm_mix["bpp_runtime"], dm_mix["channel_weighted_psnr"], "^:", color="#3498db", lw=1.3, ms=4, label="Direct Mixed")
            for meth, clr, mk in (("M0", "#e74c3c", "D-"), ("M4", "#f39c12", "P-"), ("M6", "#2ecc71", "*-")):
                am = df_a512[(df_a512["material"] == mname) & (df_a512["method"] == meth)].groupby("config", as_index=False).mean(numeric_only=True).sort_values("bpp_runtime")
                ax.plot(am["bpp_runtime"], am["channel_weighted_psnr"], mk, color=clr, lw=1.8, ms=6, label=meth)
            ax.set_title(mname)
            ax.set_xlabel("Runtime bpp")
            ax.set_ylabel("PSNR (dB)")
            ax.set_xlim(1.0, 14.0)
        axes_m.flat[0].legend(loc="lower right", fontsize=7.5)
        fig_m.suptitle("Per-Material 512² Rate-Distortion Curves: FNTC (M0/M4/M6) vs Direct ASTC", fontsize=12)
        fig_m.tight_layout()
        pm = out_dir / "fig05b_per_material_rd.png"
        fig_m.savefig(pm)
        plt.close(fig_m)
        saved.append(pm)

    # 6. Task 8 Filtering Regression & Factor Isolation
    filt_csv = run_root / "phase3_filtering_regression.csv"
    fact_csv = run_root / "phase3_filtering_factors.csv"
    if filt_csv.exists() and fact_csv.exists():
        dff = pd.read_csv(filt_csv)
        dffc = pd.read_csv(fact_csv)
        fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.6))

        # Panel A: Mip 0..4 Method B PSNR across M0, M1, M4, M6 on perf_512_6x6
        sub_f = dff[(dff["preset"] == "performance") & (dff["mode"].isin(["texel_center_mip0", "mip_1", "mip_2", "mip_3", "mip_4"]))]
        for mtag, clr in (("M0", "#e74c3c"), ("M1", "#f39c12"), ("M4_basis_cw", "#3498db"), ("M6_joint", "#2ecc71")):
            sm = sub_f[sub_f["method"] == mtag].groupby("lod", as_index=False).mean(numeric_only=True).sort_values("lod")
            if len(sm):
                axes[0].plot(sm["lod"], sm["method_b_psnr"], "o-", color=clr, lw=2.0, label=mtag)
        axes[0].set_xticks([0, 1, 2, 3, 4])
        axes[0].set_xlabel("Mip Level (Software ASTC Simulation)")
        axes[0].set_ylabel("Method B PSNR vs Physical GT Mip (dB)")
        axes[0].set_title("(a) Mipmap Filtering Regression Check (Perf 6x6)")
        axes[0].legend()

        # Panel B: 5-Factor Root-Cause Decomposition (Method B - Method A linear diff)
        f_order = [
            ("1_qual_affine_noclamp_vs_lin_gt", "1. Qual Affine (Pure Linear)"),
            ("2_qual_affine_clamp_vs_phys_gt", "2. + Clamp & Phys sRGB/Norm"),
            ("3_qual_hard_swish_vs_phys_gt", "3. + Hard-Swish Nonlinearity"),
            ("4_perf_hard_swish_vs_phys_gt", "4. + Half-Res Grid1 Bilinear"),
            ("5_perf_hard_swish_g1_lod_offby1", "5. + Grid1 Off-by-1 LOD"),
        ]
        for fk, flbl in f_order:
            sf = dffc[dffc["factor_probe"] == fk].groupby("mip", as_index=False).mean(numeric_only=True).sort_values("mip")
            if len(sf):
                axes[1].plot(sf["mip"], sf["b_minus_a_lin_db"], "o-", lw=1.8, label=flbl)
        axes[1].axhline(0.0, color="#222", lw=0.8)
        axes[1].set_xticks([0, 1, 2, 3, 4])
        axes[1].set_xlabel("Mip Level")
        axes[1].set_ylabel("Method B - Method A (dB)")
        axes[1].set_title("(b) Mipmap Degradation Root-Cause Isolation")
        axes[1].legend(fontsize=7.5)

        fig.tight_layout()
        p = out_dir / "fig06_filtering_regression.png"
        fig.savefig(p)
        plt.close(fig)
        saved.append(p)

    return saved
