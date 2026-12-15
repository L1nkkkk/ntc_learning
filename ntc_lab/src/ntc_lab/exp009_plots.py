"""EXP-009 Figures: PCA, scale response, channel scale, RD curve, benchmark, dynamic rendering."""

from __future__ import annotations

from pathlib import Path
from typing import List

import numpy as np
import pandas as pd

from .exp009_infra import exp009_reports_dir


def _fig_dir() -> Path:
    d = exp009_reports_dir() / "figures"
    d.mkdir(parents=True, exist_ok=True)
    return d


def _read(name: str) -> pd.DataFrame | None:
    p = exp009_reports_dir() / name
    if not p.exists():
        return None
    try:
        return pd.read_csv(p)
    except Exception:
        return None


def generate_exp009_figures() -> List[Path]:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rpt = exp009_reports_dir()
    fdir = _fig_dir()
    out: List[Path] = []

    # Fig 1: Task 0 protocol comparison (LOD0 / mean int / E_delta)
    df = _read("task0_eval_protocol.csv")
    if df is not None and not df.empty:
        try:
            agg = df.groupby("arch_id").agg(
                lod0=("lod0_psnr", "mean"), mean_int=("mean_int_psnr", "mean"),
                edelta=("edelta_overall_all", "mean"),
            ).reset_index()
            fig, axes = plt.subplots(1, 2, figsize=(12, 4.2), dpi=140)
            x = np.arange(len(agg))
            axes[0].bar(x, agg["lod0"], label="LOD0", color="#4C78A8")
            axes[0].bar(x, agg["edelta"], label="E_delta", color="#F58518", alpha=0.8)
            axes[0].set_xticks(x); axes[0].set_xticklabels(agg["arch_id"], rotation=25, ha="right", fontsize=8)
            axes[0].set_ylabel("PSNR (dB) / E_delta"); axes[0].legend()
            axes[0].set_title("EXP-008 Baselines under EXP-009 Random-UV Protocol")
            axes[1].bar(x, agg["mean_int"], color="#54A24B")
            axes[1].set_xticks(x); axes[1].set_xticklabels(agg["arch_id"], rotation=25, ha="right", fontsize=8)
            axes[1].set_ylabel("Mean Int LOD0..5 PSNR (dB)"); axes[1].set_title("Mean Integer LOD Quality")
            fig.tight_layout(); p = fdir / "fig1_task0_protocol.png"; fig.savefig(p, dpi=150); plt.close(fig); out.append(p)
        except Exception as exc:
            print("[plots] fig1 failed", exc)

    # Fig 2: Task 1 PCA variance curves + property explained
    var = _read("task1_residual_pca_variance.csv")
    prop = _read("task1_residual_pca_properties.csv")
    if var is not None and not var.empty:
        try:
            sub = var[(var["normal_weight"] == 1.0)]
            if sub.empty:
                sub = var
            fig, axes = plt.subplots(1, 2, figsize=(12, 4.2), dpi=140)
            mats = list(sub["material"].unique())[:9]
            for mat in mats:
                g0 = sub[(sub["material"] == mat) & (sub["group"].astype(str) == "0")]
                if not g0.empty:
                    axes[0].plot(g0["k"], g0["cum_explained"], marker="o", markersize=3, label=f"{mat}-g0")
            axes[0].set_xlabel("Top-k components"); axes[0].set_ylabel("Cumulative explained ratio")
            axes[0].set_title("Cross-Scale Residual PCA (normal_weight=1.0)")
            axes[0].legend(fontsize=6)
            if prop is not None and not prop.empty:
                pp = prop[(prop["normal_weight"] == 1.0) & (prop["property"] == "normal")]
                grp = pp.groupby("material").agg(top4=("explained_top4", "mean"), share=("energy_share", "mean")).reset_index()
                axes[1].barh(grp["material"], grp["top4"], color="#72B7B2")
                axes[1].set_xlabel("Normal explained_top4"); axes[1].set_title("Normal Residual 4D Explained Ratio")
            fig.tight_layout(); p = fdir / "fig2_task1_pca.png"; fig.savefig(p, dpi=150); plt.close(fig); out.append(p)
        except Exception as exc:
            print("[plots] fig2 failed", exc)

    # Fig 3: Task 2 architecture ablation
    df2 = _read("task2_architecture_ablation.csv")
    if df2 is not None and not df2.empty:
        try:
            d = df2[df2["phase"] != "smoke"] if "phase" in df2.columns else df2
            agg = d.groupby("variant").agg(
                fp32=("fp32_lod0_psnr", "mean"), astc=("astc_final_lod0_psnr", "mean"),
                proto=("proto_lod0_psnr", "mean"), edelta=("proto_edelta_overall_all", "mean"),
                scale_min=("scale_min", "mean"), scale_max=("scale_max", "mean"),
            ).reset_index()
            fig, axes = plt.subplots(1, 2, figsize=(13, 4.5), dpi=140)
            x = np.arange(len(agg))
            axes[0].bar(x - 0.2, agg["fp32"], width=0.4, label="FP32 LOD0")
            axes[0].bar(x + 0.2, agg["astc"], width=0.4, label="ASTC final LOD0")
            axes[0].set_xticks(x); axes[0].set_xticklabels(agg["variant"], rotation=30, ha="right", fontsize=7)
            axes[0].set_ylabel("PSNR (dB)"); axes[0].legend(); axes[0].set_title("G2-SCA Architecture Ablation V0..V8")
            axes[1].bar(x, agg["edelta"], color="#E45756")
            axes[1].set_xticks(x); axes[1].set_xticklabels(agg["variant"], rotation=30, ha="right", fontsize=7)
            axes[1].set_ylabel("E_delta (all) lower is better"); axes[1].set_title("Group Scale Response Error")
            fig.tight_layout(); p = fdir / "fig3_task2_ablation.png"; fig.savefig(p, dpi=150); plt.close(fig); out.append(p)
        except Exception as exc:
            print("[plots] fig3 failed", exc)

    # Fig 4: Task 3 training objectives
    df3 = _read("task3_training_objectives.csv")
    if df3 is not None and not df3.empty:
        try:
            agg = df3.groupby("spec_id").agg(
                fp32=("fp32_proto_lod0_psnr", "mean"),
                edelta=("fp32_proto_edelta_overall_all", "mean"),
                s_max=("scale_max", "mean") if "scale_max" in df3.columns else ("fp32_proto_lod0_psnr", "mean"),
            ).reset_index()
            fig, ax = plt.subplots(figsize=(10, 4.2), dpi=140)
            x = np.arange(len(agg))
            ax.bar(x, agg["fp32"], color="#4C78A8")
            ax.set_xticks(x); ax.set_xticklabels(agg["spec_id"], rotation=30, ha="right", fontsize=8)
            ax.set_ylabel("FP32 LOD0 PSNR (dB)"); ax.set_title("Training Objectives L0-L3 and Attribute Weighting")
            fig.tight_layout(); p = fdir / "fig4_task3_objectives.png"; fig.savefig(p, dpi=150); plt.close(fig); out.append(p)
        except Exception as exc:
            print("[plots] fig4 failed", exc)

    # Fig 5: Task 4 channel scale and FFT
    sc = _read("task4_channel_scale.csv")
    st = _read("task4_channel_stats.csv")
    fft = _read("task4_fft_radial.csv")
    if sc is not None and not sc.empty:
        try:
            sub = sc[(sc["lod"] == 1) | (sc["lod"] == sc["lod"].max())]
            if sub.empty:
                sub = sc
            fig, axes = plt.subplots(1, 2, figsize=(13, 4.2), dpi=140)
            for arch, g in sub.groupby("arch_id"):
                g1 = g[g["lod"] == g["lod"].min()]
                axes[0].plot(g1["latent_channel"], g1["scale"], marker="o", label=str(arch))
            axes[0].axhline(1.0, color="black", linewidth=0.8, linestyle="--")
            axes[0].set_xlabel("Latent channel (0..7)"); axes[0].set_ylabel("Scale")
            axes[0].set_title("Learned Channel Scale"); axes[0].legend(fontsize=6)
            if st is not None and not st.empty and "fft_hf_frac" in st.columns:
                for arch, g in st.groupby("arch_id"):
                    axes[1].bar(np.arange(len(g)) + 0.1 * list(st["arch_id"].unique()).index(arch), g["fft_hf_frac"], alpha=0.5, label=str(arch))
                axes[1].set_xlabel("Latent channel"); axes[1].set_ylabel("High-frequency energy fraction")
                axes[1].set_title("Latent Channel FFT High-Frequency Share"); axes[1].legend(fontsize=6)
            fig.tight_layout(); p = fdir / "fig5_task4_scale_channels.png"; fig.savefig(p, dpi=150); plt.close(fig); out.append(p)
        except Exception as exc:
            print("[plots] fig5 failed", exc)
    if fft is not None and not fft.empty:
        try:
            fig, ax = plt.subplots(figsize=(7, 4), dpi=140)
            for arch, g in fft.groupby("arch_id"):
                gg = g.groupby("r_hi")["energy_frac"].mean().reset_index()
                ax.plot(gg["r_hi"], gg["energy_frac"], marker="o", label=str(arch))
            ax.set_xlabel("Normalized frequency radius"); ax.set_ylabel("Radial energy fraction")
            ax.set_title("Task 4 FFT Radial Energy"); ax.legend(fontsize=7)
            fig.tight_layout(); p = fdir / "fig5b_task4_fft_radial.png"; fig.savefig(p, dpi=150); plt.close(fig); out.append(p)
        except Exception as exc:
            print("[plots] fig5b failed", exc)

    # Fig 6: Task 5 RD frontier
    df5 = _read("task5_block_search.csv")
    if df5 is not None and not df5.empty:
        try:
            d = df5.copy()
            d["bytes_kb"] = d["total_runtime_bytes_fp16"] / 1000.0
            fig, ax = plt.subplots(figsize=(8.5, 5.2), dpi=140)
            for kind, g in d.groupby("kind"):
                agg = g.groupby("arch_id").agg(bpp=("bpp_full_mip_runtime", "mean"), lod0=("astc_final_lod0_psnr", "mean"), meanint=("astc_final_mean_int_psnr", "mean")).reset_index()
                ax.plot(agg["bpp"], agg["lod0"], marker="o", label=f"{kind}: LOD0")
                ax.plot(agg["bpp"], agg["meanint"], marker="s", linestyle="--", alpha=0.6, label=f"{kind}: MeanInt")
            ax.set_xlabel("Full Mip Chain bpp"); ax.set_ylabel("PSNR (dB)")
            ax.set_title("Task 5 ASTC Block / Dual RD Frontier"); ax.legend(fontsize=7)
            fig.tight_layout(); p = fdir / "fig6_task5_rd_curve.png"; fig.savefig(p, dpi=150); plt.close(fig); out.append(p)
        except Exception as exc:
            print("[plots] fig6 failed", exc)

    # Fig 7: Task 6 benchmark
    df6 = _read("task6_benchmark.csv")
    if df6 is not None and not df6.empty:
        try:
            sub = df6[df6["scenario"].isin(["A_lod0", "C_lod1", "J_mixed_intra_cross"])]
            if sub.empty:
                sub = df6
            agg = sub.groupby(["model_id", "scenario"]).agg(ms=("median_ms", "mean")).reset_index()
            piv = agg.pivot(index="model_id", columns="scenario", values="ms").fillna(0.0)
            fig, ax = plt.subplots(figsize=(10, 4.5), dpi=140)
            bottom = np.zeros(len(piv))
            for col in piv.columns:
                ax.bar(piv.index, piv[col], bottom=bottom, label=str(col))
                bottom = bottom + piv[col].to_numpy()
            ax.set_ylabel("Median ms (uncompressed CUDA ref)"); ax.set_title("Task 6 Latency by Scenario (512^2 / averaged)")
            ax.tick_params(axis="x", rotation=30)
            ax.legend(fontsize=7)
            fig.tight_layout(); p = fdir / "fig7_task6_benchmark.png"; fig.savefig(p, dpi=150); plt.close(fig); out.append(p)
        except Exception as exc:
            print("[plots] fig7 failed", exc)

    # Fig 8: Task 7 dynamic metrics
    df7 = _read("task7_dynamic_metrics.csv")
    ff = _read("task7_dynamic_frames.csv")
    if df7 is not None and not df7.empty:
        try:
            fig, axes = plt.subplots(1, 2, figsize=(12, 4.2), dpi=140)
            x = np.arange(len(df7))
            axes[0].bar(x, df7["dynamic_mean_psnr"], color="#4C78A8")
            axes[0].set_xticks(x); axes[0].set_xticklabels(df7["arch_id"], rotation=25, ha="right", fontsize=8)
            axes[0].set_ylabel("Dynamic mean PSNR (dB)"); axes[0].set_title("Task 7 Motion Sequence Quality")
            axes[1].bar(x, df7["temporal_error_mse"], color="#F58518")
            axes[1].set_xticks(x); axes[1].set_xticklabels(df7["arch_id"], rotation=25, ha="right", fontsize=8)
            axes[1].set_ylabel("Temporal error MSE"); axes[1].set_title("Temporal Error (lower is better)")
            fig.tight_layout(); p = fdir / "fig8_task7_dynamic.png"; fig.savefig(p, dpi=150); plt.close(fig); out.append(p)
            if ff is not None and not ff.empty:
                fig, ax = plt.subplots(figsize=(8, 4), dpi=140)
                for arch, g in ff.groupby("arch_id"):
                    ax.plot(g["frame"], g["psnr"], marker="o", markersize=2, label=str(arch))
                ax.set_xlabel("Frame"); ax.set_ylabel("PSNR (dB)"); ax.set_title("Dynamic Frame PSNR")
                ax.legend(fontsize=7)
                fig.tight_layout(); p = fdir / "fig8b_task7_frame_curve.png"; fig.savefig(p, dpi=150); plt.close(fig); out.append(p)
        except Exception as exc:
            print("[plots] fig8 failed", exc)

    return out
