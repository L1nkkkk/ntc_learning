"""EXP-006 Publication Figures & Master CSV Publisher into `ntc_lab/reports/exp006/`."""

from __future__ import annotations

import shutil
from pathlib import Path
from typing import Any, Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .data.pbr import load_pbr_material
from .exp005_rd_filtering import compute_pareto_frontier, render_pbr_cook_torrance
from .exp006_baseline import EXP006Config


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
        "legend.fontsize": 8.2,
    })


def _copy_csvs(run_root: Path, rep_dir: Path) -> None:
    csv_map = [
        ("task0_baseline_audit.csv", "task0_baseline_audit.csv"),
        ("task1_rate_alloc/rate_alloc_14x14_sweep.csv", "task1_rate_alloc_14x14_sweep.csv"),
        ("task1_rate_alloc/rate_alloc_pareto_m6.csv", "task1_rate_alloc_pareto_m6.csv"),
        ("task1_rate_alloc/rate_alloc_adaptive_comparison.csv", "task1_rate_alloc_adaptive.csv"),
        ("task1_rate_alloc/rate_alloc_feature_stats.csv", "task1_feature_stats.csv"),
        ("task2_resolution_budget/res_x_block_sweep.csv", "task2_res_x_block_sweep.csv"),
        ("task2_resolution_budget/res_pareto_m6.csv", "task2_res_pareto_m6.csv"),
        ("task3_latent_opt/latent_mechanism_isolation.csv", "task3_latent_mechanism_isolation.csv"),
        ("task3_latent_opt/latent_search_optimizers.csv", "task3_latent_search_optimizers.csv"),
        ("task3_latent_opt/latent_surrogate_correlations.csv", "task3_latent_surrogate_correlations.csv"),
        ("task4_alternating/alternating_curves.csv", "task4_alternating_curves.csv"),
        ("task4_alternating/alternating_summary.csv", "task4_alternating_summary.csv"),
        ("task5_block_opt/block_opt_ablation.csv", "task5_block_opt_ablation.csv"),
        ("task6_decoders/decoders_track_ab.csv", "task6_decoders_track_ab.csv"),
        ("task7_multiscale/multiscale_filtering.csv", "task7_multiscale_filtering.csv"),
        ("task8_9_validation/extended_validation_all.csv", "task8_extended_validation.csv"),
        ("task8_9_validation/optimizer_presets_bench.csv", "task9_optimizer_presets.csv"),
        ("task8_9_validation/direct_astc_all_materials.csv", "task8_direct_astc_frontier.csv"),
    ]
    for src_rel, dst_name in csv_map:
        src = run_root / src_rel
        if src.exists():
            shutil.copy2(src, rep_dir / dst_name)


def generate_exp006_figures(cfg: EXP006Config, run_root: Path, rep_dir: Path) -> List[Path]:
    _apply_style()
    fig_dir = rep_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    figs: List[Path] = []

    # Fig 01: Task 1 Asymmetric 14x14 RD + Adaptive Predictor
    p_sw = run_root / "task1_rate_alloc/rate_alloc_14x14_sweep.csv"
    p_m6 = run_root / "task1_rate_alloc/rate_alloc_pareto_m6.csv"
    p_ad = run_root / "task1_rate_alloc/rate_alloc_adaptive_comparison.csv"
    if p_sw.exists():
        df_sw = pd.read_csv(p_sw)
        sub = df_sw[df_sw["variant"] == "M2_M4D"]
        fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.6))
        # Panel A: 14x14 PSNR matrix
        blks = list(cfg.all_14_astc_blocks)
        mat_p = sub.groupby(["block0", "block1"])["channel_weighted_psnr"].mean().unstack().reindex(index=blks, columns=blks)
        im = axes[0].imshow(mat_p.values, cmap="viridis", aspect="auto")
        axes[0].set_xticks(range(len(blks)))
        axes[0].set_xticklabels(blks, rotation=55, fontsize=7.5)
        axes[0].set_yticks(range(len(blks)))
        axes[0].set_yticklabels(blks, fontsize=7.5)
        axes[0].set_xlabel("Grid 1 ASTC Block (Half-Res)")
        axes[0].set_ylabel("Grid 0 ASTC Block (Full-Res)")
        axes[0].set_title("A. 14x14 Asymmetric Block Mean PSNR (dB)")
        plt.colorbar(im, ax=axes[0], shrink=0.85)

        # Panel B: Asymmetric vs Symmetric M6 Pareto
        if p_m6.exists():
            df_m6 = pd.read_csv(p_m6)
            gm6 = df_m6.groupby(["block0", "block1", "is_symmetric"], as_index=False).agg(
                {"bpp_runtime": "mean", "channel_weighted_psnr": "mean"}
            )
            sym = gm6[gm6["is_symmetric"]].sort_values("bpp_runtime")
            asy = gm6[~gm6["is_symmetric"]]
            fr = pd.DataFrame(compute_pareto_frontier(gm6.to_dict("records"), x_key="bpp_runtime", y_key="channel_weighted_psnr"))
            axes[1].scatter(asy["bpp_runtime"], asy["channel_weighted_psnr"], s=34, alpha=0.75, color="#5b8def", label="Asymmetric M6 Points")
            axes[1].plot(sym["bpp_runtime"], sym["channel_weighted_psnr"], "o--", color="#ff9f43", label="Symmetric (b0==b1) M6")
            axes[1].plot(fr["bpp_runtime"], fr["channel_weighted_psnr"], "s-", color="#20c997", lw=2.0, label="Pareto Frontier (M6 Asym)")
            last_x = -1e9
            for _, r in fr.iterrows():
                if float(r["bpp_runtime"]) - last_x >= 0.55 or float(r["bpp_runtime"]) > 9.9:
                    axes[1].annotate(f"{r['block0']}/{r['block1']}", (r["bpp_runtime"], r["channel_weighted_psnr"]),
                                     textcoords="offset points", xytext=(3, 4), fontsize=6.5)
                    last_x = float(r["bpp_runtime"])
            axes[1].set_xlabel("Runtime bpp (FP32 Decoder + ASTC)")
            axes[1].set_ylabel("Channel-Weighted PSNR (dB)")
            axes[1].set_title("B. Asymmetric vs Symmetric M6 Frontier (1.0R, 0.5R)")
            axes[1].legend()

        # Panel C: Adaptive Config Selection
        if p_ad.exists():
            df_ad = pd.read_csv(p_ad)
            ga = df_ad.groupby("bracket", as_index=False)[["sym_psnr", "unified_psnr", "predicted_psnr", "oracle_psnr"]].mean()
            x = np.arange(len(ga))
            w = 0.2
            axes[2].bar(x - 1.5 * w, ga["sym_psnr"], w, label="Symmetric", color="#8c96a8")
            axes[2].bar(x - 0.5 * w, ga["unified_psnr"], w, label="Unified Asym", color="#5b8def")
            axes[2].bar(x + 0.5 * w, ga["predicted_psnr"], w, label="Jac+Feat Predicted", color="#20c997")
            axes[2].bar(x + 1.5 * w, ga["oracle_psnr"], w, label="Per-Mat Oracle", color="#ff6b6b")
            axes[2].set_xticks(x)
            axes[2].set_xticklabels(ga["bracket"])
            axes[2].set_ylabel("Mean PSNR (dB)")
            axes[2].set_title("C. Fixed vs Predicted vs Oracle Config")
            axes[2].legend(fontsize=7.5)

        fig.tight_layout()
        fp = fig_dir / "fig01_rate_alloc_14x14_pareto.png"
        fig.savefig(fp)
        plt.close(fig)
        figs.append(fp)

    # Fig 02: Task 2 Resolution x Block Equal-Rate Tradeoff
    p_r = run_root / "task2_resolution_budget/res_x_block_sweep.csv"
    p_rm6 = run_root / "task2_resolution_budget/res_pareto_m6.csv"
    if p_r.exists():
        df_r = pd.read_csv(p_r)
        fig, axes = plt.subplots(1, 2, figsize=(13.2, 4.7))
        for rpair, grp in df_r.groupby("res_pair"):
            g_sym = grp[grp["block0"] == grp["block1"]].groupby("block0", as_index=False).agg(
                {"bpp_runtime": "mean", "channel_weighted_psnr": "mean"}
            ).sort_values("bpp_runtime")
            axes[0].plot(g_sym["bpp_runtime"], g_sym["channel_weighted_psnr"], "o-", markersize=4, label=rpair)
        axes[0].set_xlabel("Runtime bpp")
        axes[0].set_ylabel("Channel-Weighted PSNR (dB)")
        axes[0].set_title("A. Spatial Grid Resolution vs Block Precision (8 Pairs)")
        axes[0].legend(ncol=2, fontsize=7.5)

        # Panel B: FP32 vs RGBA8 vs ASTC Gap by Resolution
        gap_df = df_r[df_r["block0"] == "6x6"].groupby("res_pair", as_index=False).agg(
            {"fp32_psnr": "mean", "rgba8_psnr": "mean", "channel_weighted_psnr": "mean", "subpixel_psnr": "mean"}
        ).sort_values("fp32_psnr", ascending=False)
        x = np.arange(len(gap_df))
        axes[1].plot(x, gap_df["fp32_psnr"], "s-", label="FP32 Unquant")
        axes[1].plot(x, gap_df["rgba8_psnr"], "o-", label="RGBA8 Quant")
        axes[1].plot(x, gap_df["channel_weighted_psnr"], "^-", label="ASTC 6x6")
        axes[1].plot(x, gap_df["subpixel_psnr"], "d--", label="ASTC 6x6 Subpixel")
        axes[1].set_xticks(x)
        axes[1].set_xticklabels(gap_df["res_pair"], rotation=30, fontsize=8)
        axes[1].set_ylabel("Mean PSNR (dB)")
        axes[1].set_title("B. Quantization & ASTC 6x6 Gap across Grid Resolutions")
        axes[1].legend()
        fig.tight_layout()
        fp = fig_dir / "fig02_resolution_vs_block.png"
        fig.savefig(fp)
        plt.close(fig)
        figs.append(fp)

    # Fig 03: Task 3 Mechanism Isolation + Latent Search
    p_m3 = run_root / "task3_latent_opt/latent_mechanism_isolation.csv"
    p_s3 = run_root / "task3_latent_opt/latent_search_optimizers.csv"
    if p_m3.exists():
        df_m3 = pd.read_csv(p_m3)
        gm = df_m3.groupby("mechanism", as_index=False).agg(
            {"channel_weighted_psnr": "mean", "rgba8_psnr": "mean", "fp16_decoder_psnr": "mean"}
        )
        fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.7))
        x = np.arange(len(gm))
        axes[0].barh(x, gm["channel_weighted_psnr"], color="#5b8def", label="ASTC 6x6 FP32 Dec")
        axes[0].scatter(gm["fp16_decoder_psnr"], x, color="#ff6b6b", zorder=5, label="ASTC 6x6 FP16 Dec")
        axes[0].set_yticks(x)
        axes[0].set_yticklabels(gm["mechanism"], fontsize=8.2)
        axes[0].set_xlim(31.8, float(gm["channel_weighted_psnr"].max()) + 0.35)
        axes[0].set_xlabel("Mean Channel-Weighted PSNR (dB)")
        axes[0].set_title("A. 9-Way Latent Transform Isolation (Rotation vs Range Refill)")
        axes[0].invert_yaxis()
        axes[0].legend()

        if p_s3.exists():
            df_s3 = pd.read_csv(p_s3)
            gs = df_s3.groupby("optimizer", as_index=False).agg(
                {"channel_weighted_psnr": "mean", "search_seconds": "mean"}
            )
            axes[1].bar(gs["optimizer"], gs["channel_weighted_psnr"], color="#20c997")
            ymin_s = float(gs["channel_weighted_psnr"].min()) - 0.35
            ymax_s = float(gs["channel_weighted_psnr"].max()) + 0.35
            axes[1].set_ylim(ymin_s, ymax_s)
            for idx, r in gs.iterrows():
                axes[1].text(idx, r["channel_weighted_psnr"] + 0.03, f"{r['channel_weighted_psnr']:.2f}\n({r['search_seconds']:.1f}s)", ha="center", fontsize=8)
            axes[1].set_ylabel("Mean PSNR (dB)")
            axes[1].set_title("B. Real-ASTC Latent Search Optimizers (Starting from MetricRot+Scale)")
            axes[1].tick_params(axis="x", rotation=20)
        fig.tight_layout()
        fp = fig_dir / "fig03_latent_transform_isolation.png"
        fig.savefig(fp)
        plt.close(fig)
        figs.append(fp)

    # Fig 04: Task 4 Alternating Optimization Curves (LOCF through iter 16 across materials)
    p_c4 = run_root / "task4_alternating/alternating_curves.csv"
    if p_c4.exists():
        df_c4 = pd.read_csv(p_c4)
        fig, axes = plt.subplots(1, 2, figsize=(13.0, 4.5))
        max_it = int(df_c4["iter"].max())
        locf_rows: List[Dict[str, Any]] = []
        for (mat_n, sd, strat), grp in df_c4.groupby(["material", "seed", "strategy"]):
            g_s = grp.sort_values("iter")
            last_r = g_s.iloc[-1]
            by_it = {int(r["iter"]): r for _, r in g_s.iterrows()}
            cur_r = by_it[0]
            for it_i in range(max_it + 1):
                if it_i in by_it:
                    cur_r = by_it[it_i]
                locf_rows.append({
                    "strategy": strat, "iter": it_i,
                    "best_psnr": float(cur_r["best_psnr"]),
                    "elapsed_seconds": float(cur_r["elapsed_seconds"]),
                })
        df_locf = pd.DataFrame(locf_rows)
        for strat, grp in df_locf.groupby("strategy"):
            g_it = grp.groupby("iter", as_index=False).agg({"best_psnr": "mean", "elapsed_seconds": "mean"})
            axes[0].plot(g_it["iter"], g_it["best_psnr"], "o-", label=strat)
            axes[1].plot(g_it["elapsed_seconds"], g_it["best_psnr"], "o-", label=strat)
        axes[0].set_xlabel("Alternating Iteration")
        axes[0].set_ylabel("Mean PSNR (dB)")
        axes[0].set_title("A. Alternating Block <-> Decoder Convergence")
        axes[0].legend()
        axes[1].set_xlabel("Offline Optimization Time (seconds)")
        axes[1].set_ylabel("Mean PSNR (dB)")
        axes[1].set_title("B. Quality Gain vs Offline Encoding Time")
        axes[1].legend()
        fig.tight_layout()
        fp = fig_dir / "fig04_alternating_convergence.png"
        fig.savefig(fp)
        plt.close(fig)
        figs.append(fp)

    # Fig 05: Task 5 Direct Legal ASTC Block Optimization
    p_b5 = run_root / "task5_block_opt/block_opt_ablation.csv"
    if p_b5.exists():
        df_b5 = pd.read_csv(p_b5)
        fig, ax = plt.subplots(figsize=(10.5, 4.6))
        for blk, grp in df_b5.groupby("block"):
            gm = grp.groupby("method", as_index=False)["channel_weighted_psnr"].mean().sort_values("method")
            ax.plot(gm["method"], gm["channel_weighted_psnr"], "o-", label=f"ASTC {blk}")
        ax.set_ylabel("Mean PSNR (dB)")
        ax.set_title("Task 5: Free Grid vs §7.1 Non-Legal Prototype vs Direct Legal 128-bit Block Optimization")
        ax.tick_params(axis="x", rotation=25)
        ax.legend()
        fig.tight_layout()
        fp = fig_dir / "fig05_astc_block_opt.png"
        fig.savefig(fp)
        plt.close(fig)
        figs.append(fp)

    # Fig 06: Task 6 Track A vs Track B Decoders
    p_d6 = run_root / "task6_decoders/decoders_track_ab.csv"
    if p_d6.exists():
        df_d6 = pd.read_csv(p_d6)
        fig, axes = plt.subplots(1, 2, figsize=(13.2, 4.6))
        sub6 = df_d6[df_d6["block"] == "6x6"].groupby(["variant", "track"], as_index=False).agg(
            {"decoder_macs_per_texel": "mean", "channel_weighted_psnr": "mean", "fp32_psnr": "mean", "astc_compress_drop_db": "mean"}
        )
        for trk, col in [("Track_A", "#5b8def"), ("Track_B", "#ff6b6b")]:
            st = sub6[sub6["track"] == trk]
            axes[0].scatter(st["decoder_macs_per_texel"], st["channel_weighted_psnr"], s=65, color=col, label=trk)
            for _, r in st.iterrows():
                axes[0].annotate(r["variant"], (r["decoder_macs_per_texel"], r["channel_weighted_psnr"]), fontsize=7, xytext=(4, 3), textcoords="offset points")
        axes[0].set_xlabel("Decoder MACs / Texel")
        axes[0].set_ylabel("Real ASTC 6x6 M6 PSNR (dB)")
        axes[0].set_title("A. Track A vs Track B Decoder Cost-Quality Frontier")
        axes[0].legend()

        x = np.arange(len(sub6))
        axes[1].bar(x, sub6["astc_compress_drop_db"], color=["#5b8def" if t == "Track_A" else "#ff6b6b" for t in sub6["track"]])
        axes[1].set_xticks(x)
        axes[1].set_xticklabels(sub6["variant"], rotation=38, ha="right", fontsize=7.5)
        axes[1].set_ylabel("FP32 -> Direct ASTC Drop (dB, lower=better)")
        axes[1].set_title("B. ASTC Compressibility Gap by Decoder Architecture")
        fig.tight_layout()
        fp = fig_dir / "fig06_decoder_track_ab.png"
        fig.savefig(fp)
        plt.close(fig)
        figs.append(fp)

    # Fig 07: Task 7 Multi-Scale Mip & Filtering
    p_m7 = run_root / "task7_multiscale/multiscale_filtering.csv"
    if p_m7.exists():
        df_m7 = pd.read_csv(p_m7)
        fig, axes = plt.subplots(1, 2, figsize=(13.2, 4.6))
        mip_only = df_m7[df_m7["eval_mode"].str.startswith("mip_")].copy()
        mip_only["mip_i"] = mip_only["lod"].astype(int)
        for meth, grp in mip_only.groupby("method"):
            gm = grp.groupby("mip_i", as_index=False)["psnr"].mean()
            axes[0].plot(gm["mip_i"], gm["psnr"], "o-", label=meth)
        axes[0].set_xlabel("Mip Level")
        axes[0].set_ylabel("PSNR vs Physical GT Mip (dB)")
        axes[0].set_title("A. Mip 0..4 Reconstruction Quality (Real ASTC)")
        axes[0].legend(fontsize=7.5)

        tri = df_m7[df_m7["eval_mode"].str.startswith("trilinear_") | df_m7["eval_mode"].str.startswith("subpixel_")]
        gtri = tri.groupby(["eval_mode", "method"], as_index=False)["psnr"].mean().pivot(index="eval_mode", columns="method", values="psnr")
        gtri.plot(kind="bar", ax=axes[1])
        axes[1].set_ylabel("PSNR (dB)")
        axes[1].set_title("B. Subpixel & Trilinear Filtering Quality")
        axes[1].tick_params(axis="x", rotation=22)
        axes[1].legend(fontsize=7)
        fig.tight_layout()
        fp = fig_dir / "fig07_multiscale_mip_filtering.png"
        fig.savefig(fp)
        plt.close(fig)
        figs.append(fp)

    # Fig 08: Master RD Frontier (Task 8 & 9)
    p_v8 = run_root / "task8_9_validation/extended_validation_all.csv"
    p_d8 = run_root / "task8_9_validation/direct_astc_all_materials.csv"
    if p_v8.exists() and p_d8.exists():
        df_v8 = pd.read_csv(p_v8)
        df_d8 = pd.read_csv(p_d8)
        fig, axes = plt.subplots(1, 2, figsize=(13.8, 4.9))
        # Panel A: Core 6 materials 512^2 RD (Packed, Per-Map, Mixed Direct ASTC vs FNTC M0 / M6 / EXP006)
        core_d = df_d8[(df_d8["size"] == 512) & (df_d8["material"].isin(cfg.all_materials))]
        for lay, lbl, sty, col in [
            ("packed", "Direct ASTC Packed", "--", "#495057"),
            ("per_map", "Direct ASTC Per-Map", ":", "#868e96"),
            ("mixed_packed", "Direct ASTC Mixed", "-.", "#adb5bd"),
        ]:
            sub_d = core_d[core_d["layout"] == lay].groupby("codec", as_index=False).agg(
                {"bpp_runtime": "mean", "channel_weighted_psnr": "mean"}
            )
            if not sub_d.empty:
                fr_d = pd.DataFrame(compute_pareto_frontier(sub_d.to_dict("records"), x_key="bpp_runtime", y_key="channel_weighted_psnr"))
                axes[0].plot(fr_d["bpp_runtime"], fr_d["channel_weighted_psnr"], sty, color=col, lw=1.4, label=lbl)

        core_v = df_v8[df_v8["group"].isin(["core_512", "core_512_asym"])]
        for meth, col, mk in [("M0", "#8c96a8", "o"), ("M6", "#5b8def", "s"), ("EXP006_Alt", "#20c997", "^")]:
            sub = core_v[core_v["method"] == meth].groupby("config", as_index=False).agg(
                {"bpp_runtime": "mean", "channel_weighted_psnr": "mean"}
            ).sort_values("bpp_runtime")
            axes[0].plot(sub["bpp_runtime"], sub["channel_weighted_psnr"], f"{mk}-", color=col, lw=1.8, label=f"FNTC {meth}")
        axes[0].set_xlim(2.0, 12.0)
        axes[0].set_ylim(29.8, 37.8)
        axes[0].set_xlabel("Runtime bpp")
        axes[0].set_ylabel("Mean Channel-Weighted PSNR (dB)")
        axes[0].set_title("A. Master RD Frontier (6 Core Materials x 3 Seeds, 512^2)")
        axes[0].legend(fontsize=7.5)

        # Panel B: Core vs Unseen vs 1024^2 Gain over M6
        comp_rows = []
        for grp_name in ("core_512", "core_512_asym", "core_1024", "unseen_512", "unseen_512_asym"):
            sg = df_v8[df_v8["group"] == grp_name]
            if sg.empty:
                continue
            piv = sg.pivot_table(index=["material", "seed", "config"], columns="method", values="channel_weighted_psnr")
            if "EXP006_Alt" in piv.columns and "M6" in piv.columns and "M0" in piv.columns:
                comp_rows.append({
                    "group": grp_name,
                    "EXP006_vs_M6": float((piv["EXP006_Alt"] - piv["M6"]).mean()),
                    "EXP006_vs_M0": float((piv["EXP006_Alt"] - piv["M0"]).mean()),
                })
        if comp_rows:
            cdf = pd.DataFrame(comp_rows)
            x = np.arange(len(cdf))
            axes[1].bar(x - 0.18, cdf["EXP006_vs_M6"], 0.34, color="#20c997", label="Gain vs M6 (dB)")
            axes[1].bar(x + 0.18, cdf["EXP006_vs_M0"], 0.34, color="#5b8def", label="Gain vs M0 (dB)")
            axes[1].set_xticks(x)
            axes[1].set_xticklabels(cdf["group"], rotation=15, fontsize=8.5)
            axes[1].set_ylabel("PSNR Gain (dB)")
            axes[1].set_title("B. Generalization Across 1024^2 & Unseen Held-Out Materials")
            axes[1].legend()
        fig.tight_layout()
        fp = fig_dir / "fig08_overall_pareto_validation.png"
        fig.savefig(fp)
        plt.close(fig)
        figs.append(fp)

    # Fig 09: Visual Comparisons (GT vs M0 vs M6 vs EXP006 Albedo, Normal Error Heatmap, PBR Specular)
    repo_root = Path(__file__).resolve().parents[3]
    vis_dir = repo_root / "docs" / "explainer" / "exp006_assets"
    mat0 = cfg.phase1_materials[0] if cfg.phase1_materials else "stone_paving070"
    if (vis_dir / f"{mat0}_gt_render.png").exists() and (vis_dir / f"{mat0}_EXP006_render.png").exists():
        from PIL import Image as _Img
        fig, axes = plt.subplots(3, 4, figsize=(12.0, 9.0))
        cols = [("gt", "Ground Truth"), ("M0", "M0 Baseline"), ("M6", "M6 (EXP-005)"), ("EXP006", "EXP-006 Opt")]
        for ci, (tag, title) in enumerate(cols):
            alb_p = vis_dir / f"{mat0}_{'gt_albedo' if tag == 'gt' else f'{tag}_albedo'}.png"
            ren_p = vis_dir / f"{mat0}_{'gt_render' if tag == 'gt' else f'{tag}_render'}.png"
            err_p = vis_dir / f"{mat0}_{tag}_nerr.png"
            if alb_p.exists():
                axes[0, ci].imshow(np.asarray(_Img.open(alb_p)))
            axes[0, ci].set_title(title)
            axes[0, ci].axis("off")
            if tag == "gt":
                axes[1, ci].text(0.5, 0.5, "GT Normal Ref\n(0.0 deg err)", ha="center", va="center", fontsize=9.5)
            elif err_p.exists():
                axes[1, ci].imshow(np.asarray(_Img.open(err_p)))
            axes[1, ci].axis("off")
            if ren_p.exists():
                axes[2, ci].imshow(np.asarray(_Img.open(ren_p)))
            axes[2, ci].axis("off")
        fig.suptitle(f"Visual Comparison on {mat0} (512^2 Perf 6x6): Row 1 Albedo | Row 2 Normal Error (0..15 deg) | Row 3 Cook-Torrance Render", fontsize=11)
        fig.tight_layout()
        fp9 = fig_dir / "fig09_visual_comparisons.png"
        fig.savefig(fp9)
        plt.close(fig)
        figs.append(fp9)

    return figs


def run_exp006_plots_and_explainer(cfg: EXP006Config, run_root: Path) -> Dict[str, Any]:
    from .exp006_explainer import export_exp006_explainer

    repo_root = Path(__file__).resolve().parents[3]
    rep_dir = repo_root / "ntc_lab" / "reports" / "exp006"
    rep_dir.mkdir(parents=True, exist_ok=True)
    _copy_csvs(run_root, rep_dir)
    expl = export_exp006_explainer(cfg, run_root)
    figs = generate_exp006_figures(cfg, run_root, rep_dir)
    return {
        "reports_dir": str(rep_dir),
        "figures": [str(f) for f in figs],
        "explainer": expl,
    }
