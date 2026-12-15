"""EXP-008 Publication-quality Matplotlib figure generator (`reports/exp008/figures/`)."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .exp008_infra import exp008_reports_dir


def _read_csv_safe(name: str) -> pd.DataFrame:
    p = exp008_reports_dir() / name
    return pd.read_csv(p) if p.exists() else pd.DataFrame()


def _select_target_phase(df: pd.DataFrame, phase_filter: Optional[str]) -> pd.DataFrame:
    if df.empty or "phase" not in df.columns:
        return df
    if phase_filter:
        sub = df[df["phase"] == phase_filter]
        return sub if not sub.empty else df
    # Default: prefer 512x512 phase3 > phase2 > phase1 so curves never mix resolutions
    for ph in ("phase3", "phase2", "phase1"):
        sub = df[df["phase"] == ph]
        if not sub.empty:
            return sub
    return df


def _pareto_frontier(xs: np.ndarray, ys: np.ndarray, *, minimize_y: bool = False) -> Tuple[np.ndarray, np.ndarray]:
    order = np.argsort(xs)
    px, py = [], []
    best = float("inf") if minimize_y else float("-inf")
    for i in order:
        xi, yi = float(xs[i]), float(ys[i])
        if not (np.isfinite(xi) and np.isfinite(yi)):
            continue
        better = (yi < best) if minimize_y else (yi > best)
        if better:
            best = yi
            px.append(xi)
            py.append(yi)
    return np.array(px), np.array(py)


def generate_exp008_figures(
    *,
    phase_filter: Optional[str] = None,
    out_dir: Optional[Path] = None,
) -> List[Path]:
    fig_dir = out_dir or (exp008_reports_dir() / "figures")
    fig_dir.mkdir(parents=True, exist_ok=True)
    generated: List[Path] = []

    # 1. Unified RD Table (strictly apples-to-apples on common 6 core materials, 512x512, seed=0)
    core6 = {"ground_068", "stone_paving070", "brick_092", "fabric_084", "composite_rusty_metal", "metal_plates013"}
    frames = []
    for fname in (
        "final_validation.csv",
        "task9_rd_frontier.csv",
        "task1_dual_texture_baselines.csv",
        "task8_full_ablation.csv",
        "task4_lod_modulation.csv",
    ):
        df = _read_csv_safe(fname)
        if df.empty:
            continue
        if fname == "final_validation.csv" and "phase" in df.columns and (df["phase"] == "phase3").any():
            df = df[(df["phase"] == "phase3") & (df["material"].isin(core6)) & (df["seed"] == 0)].copy()
        else:
            df = _select_target_phase(df, phase_filter).copy()
            if "seed" in df.columns and (df["seed"] == 0).any():
                df = df[df["seed"] == 0]
            if "size" in df.columns and (df["size"] == 512).any():
                df = df[df["material"].isin(core6)]
        df["source_csv"] = fname
        frames.append(df)

    if frames:
        all_rd = pd.concat(frames, ignore_index=True)
        # Keep highest-resolution available (prefer 512 over 256 if multiple phases exist across CSVs)
        if phase_filter is None and "size" in all_rd.columns and (all_rd["size"] == 512).any():
            all_rd = all_rd[all_rd["size"] == 512]
        res_label = int(all_rd["size"].median()) if "size" in all_rd.columns else 512

        # Alias duplicate task1/task9 names onto canonical Phase 3 / Task 9 labels so RD plots stay clean
        alias_map = {
            "B0_Dual_1R_0.5R_6x6_6x6": "B0_Dual_6x6_6x6",
            "9.5_Dual_1R_0.5R_6x6_6x6": "B0_Dual_6x6_6x6",
            "B1_Dual_1R_0.5R_8x6_6x6": "B1_Dual_8x6_6x6",
            "9.5_Dual_1R_0.5R_8x6_6x6": "B1_Dual_8x6_6x6",
            "B4_Dual_1R_0.5R_8x5_8x6": "B4_Dual_8x5_8x6",
            "9.3_grouped_G2": "G2_Grouped_6x6",
            "9.5_D2_1.00R_6x6": "D2_FixedMod_6x6",
            "9.5_Dual_0.75R_0.5R_6x5_6x5": "B2_Dual_0.75R_0.5R_6x5_6x5",
        }
        all_rd["arch_id"] = all_rd["arch_id"].map(lambda s: alias_map.get(str(s), str(s)))

        # Deduplicate across CSVs by priority order (final_validation > task9 > task1 > task8 > task4)
        prio = {
            "final_validation.csv": 0,
            "task9_rd_frontier.csv": 1,
            "task1_dual_texture_baselines.csv": 2,
            "task8_full_ablation.csv": 3,
            "task4_lod_modulation.csv": 4,
        }
        all_rd["prio"] = all_rd["source_csv"].map(prio).fillna(9)
        agg = (
            all_rd.groupby(["source_csv", "prio", "arch_id"], as_index=False)
            .agg(
                bpp=("bpp_full_mip_runtime", "mean"),
                bytes=("total_runtime_bytes_fp16", "mean"),
                lod0_psnr=("astc_final_lod0_psnr", "mean"),
                mean_int=("astc_final_mean_int_psnr", "mean"),
                mean_cont=("astc_final_mean_cont_psnr", "mean"),
                render_psnr=("render_mean_psnr", "mean"),
                normal_ang=("astc_final_normal_ang_mean", "mean"),
                macs=("decoder_macs", "mean"),
                offline_s=("offline_total_s", "mean"),
            )
            .sort_values("prio")
            .drop_duplicates(subset=["arch_id"], keep="first")
        )
        is_dual = agg["arch_id"].str.contains("Dual|B0|B1|B2|B3|B4|B5|A0")
        dual_agg = agg[is_dual]
        sh_agg = agg[~is_dual]

        short_labels = {
            "B0_Dual_6x6_6x6": ("B0_Dual(6x6/6x6)", (-62, -11)),
            "B1_Dual_8x6_6x6": ("B1_Dual(8x6/6x6)", (-78, -11)),
            "B2_Dual_0.75R_0.5R_6x5_6x5": ("B2(0.75R,6x5)", (-68, 5)),
            "B3_Dual_1R_0.25R_6x6_6x6": ("B3(1R+0.25R)", (5, -8)),
            "B4_Dual_8x5_8x6": ("B4(8x5/8x6)", (5, 4)),
            "B5_OrigFNTC_1R_0.5R_8x6_6x6": ("B5_Orig(8x6/6x6)", (-74, -12)),
            "B5b_OrigFNTC_1R_0.5R_6x6_6x6": ("B5b_Orig(6x6)", (-66, -12)),
            "A1_Sliding_6x6": ("A1_Sliding", (6, -9)),
            "D1_FixedRole_6x6": ("D1_Fixed", (6, 2)),
            "D1_Bias_6x6": ("D1_Bias", (6, 4)),
            "D2_FixedMod_6x6": ("D2_Mod", (6, -6)),
            "G2_Grouped_6x6": ("G2_Grouped(6x6)", (-84, 5)),
            "D3_Fixed4x4_6x6": ("D3_4x4", (6, -4)),
            "9.5_G2_1.00R_8x5": ("G2(8x5)", (5, 4)),
            "9.5_G2_1.00R_8x6": ("G2(8x6)", (5, 4)),
            "9.5_G2_1.00R_8x8": ("G2(8x8)", (5, 4)),
            "9.5_Dual_1R_0.5R_8x8_8x8": ("Dual(8x8/8x8)", (5, 3)),
            "9.5_Dual_1R_0.5R_8x8_6x6": ("Dual(8x8/6x6)", (5, -8)),
            "9.5_D2_0.75R_6x6": ("D2(0.75R,6x6)", (5, 3)),
            "9.5_D2_0.875R_6x6": ("D2(0.875R)", (5, -8)),
        }

        # Fig 1: 4-Panel RD Frontier (PSNR / Render PSNR / Normal Error / Cont LOD vs Full Runtime bpp)
        fig, axes = plt.subplots(2, 2, figsize=(14.4, 10.6), dpi=150)
        panels = [
            (axes[0, 0], "lod0_psnr", "Final ASTC LOD 0 PSNR (dB)", "PSNR vs Full Runtime bpp", False),
            (axes[0, 1], "render_psnr", "Shaded PBR Render PSNR (dB)", "Render PSNR vs Full Runtime bpp", False),
            (axes[1, 0], "normal_ang", "Normal Mean Angular Error (deg)", "Normal Angular Error vs Full Runtime bpp", True),
            (axes[1, 1], "mean_cont", "Mean Continuous LOD PSNR (dB)", "Continuous LOD PSNR vs Full Runtime bpp", False),
        ]
        for ax, col, ylabel, title, min_y in panels:
            if not dual_agg.empty:
                ax.scatter(dual_agg["bpp"], dual_agg[col], marker="s", s=72, color="#1f77b4", alpha=0.88, label="Dual-Texture FNTC")
                px, py = _pareto_frontier(dual_agg["bpp"].to_numpy(), dual_agg[col].to_numpy(), minimize_y=min_y)
                if len(px) >= 2:
                    ax.plot(px, py, "--", color="#1f77b4", alpha=0.65, linewidth=1.6)
            if not sh_agg.empty:
                ax.scatter(sh_agg["bpp"], sh_agg[col], marker="o", s=72, color="#d62728", alpha=0.88, label="Single-Texture Shared-Mip")
                px, py = _pareto_frontier(sh_agg["bpp"].to_numpy(), sh_agg[col].to_numpy(), minimize_y=min_y)
                if len(px) >= 2:
                    ax.plot(px, py, "-", color="#d62728", alpha=0.72, linewidth=1.8)
            for _, row in agg.iterrows():
                aid = str(row["arch_id"])
                if aid in short_labels:
                    txt, (dx, dy) = short_labels[aid]
                    if min_y:
                        dy = -dy
                    ax.annotate(txt, (row["bpp"], row[col]), xytext=(dx, dy), textcoords="offset points", fontsize=6.6, alpha=0.88)
            ax.set_xlabel("Full Mip-Chain Runtime bpp (down to 1x1)")
            ax.set_ylabel(ylabel)
            ax.set_title(title)
            ax.grid(True, alpha=0.3)
        axes[0, 0].legend(fontsize=8.5, loc="lower right")
        fig.suptitle(f"EXP-008 Rate-Distortion Frontier ({res_label}x{res_label}, Common 6 Core Materials, Seed 0, Full GPU Mip Chain)", fontsize=12.5)
        fig.tight_layout()
        p1 = fig_dir / "fig1_rd_frontier_4panel.png"
        fig.savefig(p1, dpi=150)
        plt.close(fig)
        generated.append(p1)

        # Fig 2: Quality vs Decoder Cost & Offline Optimization Time
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.8, 5.5), dpi=150)
        for lbl, grp, mk, clr in (("Dual-Texture", dual_agg, "s", "#1f77b4"), ("Single-Texture", sh_agg, "o", "#d62728")):
            if grp.empty:
                continue
            ax1.scatter(grp["macs"], grp["lod0_psnr"], marker=mk, s=72, color=clr, alpha=0.88, label=lbl)
            ax2.scatter(grp["offline_s"], grp["lod0_psnr"], marker=mk, s=72, color=clr, alpha=0.88, label=lbl)
        key_c2 = {
            "G2_Grouped_6x6": ("G2_Grouped(6x6)", (5, 3)),
            "D1_Bias_6x6": ("D1_Bias(6x6)", (5, -8)),
            "D1_FixedRole_6x6": ("D1_Fixed", (5, 2)),
            "D2_FixedMod_6x6": ("D2_Mod", (5, -7)),
            "A1_Sliding_6x6": ("A1_Sliding", (5, -4)),
            "D3_Fixed4x4_6x6": ("D3_4x4", (-44, 4)),
            "B0_Dual_6x6_6x6": ("B0_Dual(6x6/6x6)", (5, 3)),
            "B1_Dual_8x6_6x6": ("B1_Dual(8x6/6x6)", (5, -7)),
            "9.5_G2_1.00R_8x5": ("G2(8x5)", (5, 3)),
            "9.5_G2_1.00R_8x6": ("G2(8x6)", (5, -7)),
            "9.5_G2_1.00R_8x8": ("G2(8x8)", (5, 3)),
            "9.5_D2_0.75R_6x6": ("D2(0.75R)", (5, -5)),
        }
        for _, row in agg.iterrows():
            aid = str(row["arch_id"])
            if aid in key_c2:
                txt, (dx, dy) = key_c2[aid]
                ax1.annotate(txt, (row["macs"], row["lod0_psnr"]), xytext=(dx, dy), textcoords="offset points", fontsize=7.0, alpha=0.86)
                ax2.annotate(txt, (row["offline_s"], row["lod0_psnr"]), xytext=(dx, dy), textcoords="offset points", fontsize=7.0, alpha=0.86)
        ax1.set_xlim(69, 108)
        ax1.set_xlabel("Decoder MACs / pixel")
        ax1.set_ylabel("Final ASTC LOD 0 PSNR (dB)")
        ax1.set_title(f"Quality vs Decoder Compute Cost ({res_label}x{res_label}, 6 Core)")
        ax1.grid(True, alpha=0.3)
        ax2.set_xlabel("Total Offline Train + ASTC Optimization Time (s)")
        ax2.set_ylabel("Final ASTC LOD 0 PSNR (dB)")
        ax2.set_title(f"Quality vs Offline Optimization Time ({res_label}x{res_label}, 6 Core)")
        ax2.grid(True, alpha=0.3)
        ax1.legend(fontsize=8.5, loc="lower left")
        fig.tight_layout()
        p2 = fig_dir / "fig2_quality_vs_costs.png"
        fig.savefig(p2, dpi=150)
        plt.close(fig)
        generated.append(p2)

    # Fig 3: Task 8 Ablation Matrix
    df_t8 = _read_csv_safe("task8_full_ablation.csv")
    if not df_t8.empty:
        df_t8 = _select_target_phase(df_t8, phase_filter)
        g8 = df_t8.groupby("arch_id", as_index=False)[
            ["fp32_lod0_psnr", "astc_std_lod0_psnr", "astc_final_lod0_psnr", "astc_final_mean_cont_psnr"]
        ].mean()
        fig, ax = plt.subplots(figsize=(13.5, 5.6), dpi=150)
        x = np.arange(len(g8))
        w = 0.21
        ax.bar(x - 1.5 * w, g8["fp32_lod0_psnr"], w, label="FP32 LOD 0")
        ax.bar(x - 0.5 * w, g8["astc_std_lod0_psnr"], w, label="Std ASTC LOD 0")
        ax.bar(x + 0.5 * w, g8["astc_final_lod0_psnr"], w, label="Final Joint ASTC LOD 0")
        ax.bar(x + 1.5 * w, g8["astc_final_mean_cont_psnr"], w, label="Final Mean Cont LOD")
        ax.set_xticks(x)
        ax.set_xticklabels(g8["arch_id"], rotation=32, ha="right", fontsize=8)
        ax.set_ylabel("PSNR (dB)")
        sz8 = int(df_t8["size"].median()) if "size" in df_t8.columns else 512
        ax.set_title(f"EXP-008 Task 8 Full Joint Ablation ({sz8}x{sz8})")
        ax.grid(True, axis="y", alpha=0.3)
        ax.legend()
        fig.tight_layout()
        p3 = fig_dir / "fig3_task8_ablation.png"
        fig.savefig(p3, dpi=150)
        plt.close(fig)
        generated.append(p3)

    # Fig 4: Task 5 Gradient Conflict Dynamics
    df_c = _read_csv_safe("task5_gradient_conflict.csv")
    if not df_c.empty and "cos_global" in df_c.columns:
        df_c = _select_target_phase(df_c, phase_filter).copy()
        stage_order = {"early_10pct": 10.0, "mid_50pct": 50.0, "late_90pct": 90.0}
        df_c["stage_pct"] = df_c["stage"].map(stage_order).fillna(50.0)
        gc = df_c.groupby(["arch_id", "stage_pct"], as_index=False)[
            ["cos_global", "cos_output_space", "cos_whitened", "blk_neg_frac"]
        ].mean()
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.0, 5.2), dpi=150)
        for aid, grp in gc.groupby("arch_id"):
            grp = grp.sort_values("stage_pct")
            ax1.plot(grp["stage_pct"], grp["cos_global"], marker="o", linewidth=1.8, label=f"{aid} (raw)")
            ax1.plot(grp["stage_pct"], grp["cos_whitened"], marker="^", linestyle="--", alpha=0.7, label=f"{aid} (M^-1)")
            ax2.plot(grp["stage_pct"], grp["blk_neg_frac"] * 100.0, marker="s", linewidth=1.8, label=aid)
        ax1.axhline(0.0, color="k", linestyle="--", alpha=0.4)
        ax1.set_xlabel("Training Progress (%)")
        ax1.set_ylabel("Mean Gradient Cosine on Shared Mips")
        ax1.set_title("Cross-LOD Gradient Cosine Similarity")
        ax1.grid(True, alpha=0.3)
        ax1.legend(fontsize=6.8, ncol=2)
        ax2.set_xlabel("Training Progress (%)")
        ax2.set_ylabel("ASTC Blocks with Negative Cosine (%)")
        ax2.set_title("Block-Level Gradient Conflict Fraction")
        ax2.grid(True, alpha=0.3)
        ax2.legend(fontsize=7.5)
        fig.tight_layout()
        p4 = fig_dir / "fig4_task5_gradient_conflict.png"
        fig.savefig(p4, dpi=150)
        plt.close(fig)
        generated.append(p4)

    # Fig 5: Task 6 Continuous LOD Sweep (keep latest config per (arch_id, cont_train) to avoid duplicate legends)
    df_t6 = _read_csv_safe("task6_continuous_lod.csv")
    if not df_t6.empty and "eval_kind" in df_t6.columns:
        df_t6 = _select_target_phase(df_t6, phase_filter)
        sweep = df_t6[df_t6["eval_kind"] == "lod_sweep"].copy()
        if not sweep.empty:
            sweep["ct_int"] = sweep["cont_train"].map(lambda v: int(str(v).strip().lower() in ("1", "true")))
            # Deduplicate repeated (material, arch_id, ct_int, eval_lod) rows keeping latest canonical run
            sweep = sweep.drop_duplicates(subset=["material", "arch_id", "ct_int", "eval_lod"], keep="last")
            g6 = sweep.groupby(["arch_id", "ct_int", "eval_lod"], as_index=False)["psnr_channel"].mean()
            fig, ax = plt.subplots(figsize=(12.2, 5.6), dpi=150)
            for (aid, ct), grp in g6.groupby(["arch_id", "ct_int"]):
                grp = grp.sort_values("eval_lod")
                lbl = f"{aid} ({'cont' if ct else 'int'})"
                ls = "--" if ct else "-"
                lw = 2.0 if aid in ("G2_Grouped", "B0_Dual_6x6_6x6", "D2_FixedMod") else 1.5
                ax.plot(grp["eval_lod"], grp["psnr_channel"], marker=".", linestyle=ls, linewidth=lw, label=lbl)
            for int_l in (0, 1, 2, 3, 4):
                ax.axvline(int_l, color="gray", linestyle=":", alpha=0.5)
            ax.set_xlabel("Continuous LOD")
            ax.set_ylabel("ASTC Reconstruction PSNR (dB)")
            ax.set_title("EXP-008 Task 6 Continuous LOD Quality & Boundary Smoothness (256x256, 4 Core)")
            ax.grid(True, alpha=0.3)
            ax.legend(fontsize=7.2, ncol=2, loc="lower right")
            fig.tight_layout()
            p5 = fig_dir / "fig5_task6_continuous_lod.png"
            fig.savefig(p5, dpi=150)
            plt.close(fig)
            generated.append(p5)

    # Fig 6: Tasks 2 + 3 + 4 Capacity Isolation & Architecture Progression
    df_t2 = _read_csv_safe("task2_capacity_isolation.csv")
    df_t3 = _read_csv_safe("task3_fixed_role.csv")
    df_t4 = _read_csv_safe("task4_lod_modulation.csv")
    if not df_t2.empty and not df_t3.empty:
        t2s = _select_target_phase(df_t2, phase_filter)
        t3s = _select_target_phase(df_t3, phase_filter)
        t4s = _select_target_phase(df_t4, phase_filter) if not df_t4.empty else pd.DataFrame()
        # Keep matching size across T2/T3/T4
        sz_ref = int(t2s["size"].median())
        parts = [t2s[t2s["size"] == sz_ref][["arch_id", "fp32_lod0_psnr", "astc_std_lod0_psnr", "astc_final_lod0_psnr", "astc_final_mean_int_psnr"]]]
        parts.append(t3s[t3s["size"] == sz_ref][["arch_id", "fp32_lod0_psnr", "astc_std_lod0_psnr", "astc_final_lod0_psnr", "astc_final_mean_int_psnr"]])
        if not t4s.empty and (t4s["size"] == sz_ref).any():
            parts.append(t4s[t4s["size"] == sz_ref][["arch_id", "fp32_lod0_psnr", "astc_std_lod0_psnr", "astc_final_lod0_psnr", "astc_final_mean_int_psnr"]])
        prog = pd.concat(parts, ignore_index=True).groupby("arch_id", as_index=False).mean()
        order = [
            "A0_Dual_1R_0.5R", "A0.5_Staggered_Decoupled", "A1_Sliding_SharedDec", "A3_3Mip_SharedDec",
            "D1_FixedRole_zero", "D1_FixedRole_clamp", "D1_Bias", "D1_Scalar",
            "D2_direct_reg1e-3", "D3_4x4_full", "A2_Sliding_IndepDec", "A4_3Mip_IndepDec",
        ]
        prog = prog[prog["arch_id"].isin(order)].copy()
        prog["ord"] = prog["arch_id"].map({k: i for i, k in enumerate(order)})
        prog = prog.sort_values("ord")
        if not prog.empty:
            fig, ax = plt.subplots(figsize=(13.5, 5.6), dpi=150)
            x = np.arange(len(prog))
            w = 0.21
            ax.bar(x - 1.5 * w, prog["fp32_lod0_psnr"], w, label="FP32 LOD 0")
            ax.bar(x - 0.5 * w, prog["astc_std_lod0_psnr"], w, label="Std ASTC LOD 0")
            ax.bar(x + 0.5 * w, prog["astc_final_lod0_psnr"], w, label="Final Joint ASTC LOD 0")
            ax.bar(x + 1.5 * w, prog["astc_final_mean_int_psnr"], w, label="Final Mean Int LOD 0-4")
            ax.set_xticks(x)
            ax.set_xticklabels(prog["arch_id"], rotation=28, ha="right", fontsize=8)
            ax.set_ylabel("PSNR (dB)")
            ax.set_ylim(0.0, float(prog["fp32_lod0_psnr"].max()) + 6.5)
            ax.set_title(f"Capacity Isolation & Fixed-Role / Modulation Progression ({sz_ref}x{sz_ref})")
            ax.grid(True, axis="y", alpha=0.3)
            ax.legend(ncol=2, loc="upper right", fontsize=8.5)
            fig.tight_layout()
            p6 = fig_dir / "fig6_capacity_isolation_progression.png"
            fig.savefig(p6, dpi=150)
            plt.close(fig)
            generated.append(p6)

    # Fig 7: Phase 3 Final Validation Per-Material Paired Delta vs B1 (8x6 / 6x6)
    df_fin = _read_csv_safe("final_validation.csv")
    if not df_fin.empty and "phase" in df_fin.columns and (df_fin["phase"] == "phase3").any():
        f3 = df_fin[df_fin["phase"] == "phase3"]
        b1 = f3[f3["arch_id"] == "B1_Dual_8x6_6x6"].groupby("material")["astc_final_lod0_psnr"].mean()
        if not b1.empty:
            fig, ax = plt.subplots(figsize=(13.0, 5.4), dpi=150)
            mats = list(b1.index)
            x = np.arange(len(mats))
            cands = [c for c in ("A1_Sliding_6x6", "D1_FixedRole_6x6", "D1_Bias_6x6", "D2_FixedMod_6x6", "G2_Grouped_6x6", "D3_Fixed4x4_6x6", "B0_Dual_6x6_6x6") if c in set(f3["arch_id"])]
            w = 0.8 / max(1, len(cands))
            for idx_c, cid in enumerate(cands):
                sub = f3[f3["arch_id"] == cid].groupby("material")["astc_final_lod0_psnr"].agg(["mean", "std"]).reindex(mats)
                delta = sub["mean"] - b1
                ax.bar(x + (idx_c - 0.5 * (len(cands) - 1)) * w, delta.to_numpy(), w, yerr=sub["std"].fillna(0.0).to_numpy(), capsize=2.5, label=cid)
            ax.axhline(0.0, color="k", linestyle="--", linewidth=1.1)
            ax.set_xticks(x)
            ax.set_xticklabels(mats, rotation=24, ha="right", fontsize=8.5)
            ax.set_ylabel("LOD 0 Final ASTC Delta vs B1 (8x6 / 6x6) [dB]")
            ax.set_title("Phase 3 (512x512, 9 Materials x 3 Seeds): Per-Material Paired Gain vs Equal-Budget Dual B1")
            ax.grid(True, axis="y", alpha=0.3)
            ax.legend(fontsize=8)
            fig.tight_layout()
            p7 = fig_dir / "fig7_phase3_per_material_delta_vs_B1.png"
            fig.savefig(p7, dpi=150)
            plt.close(fig)
            generated.append(p7)

    # Fig 8: Task 9 Extended Multi-Scale Explorations (9.1 - 9.4; evaluated in phase1 256x256)
    df_t9 = _read_csv_safe("task9_rd_frontier.csv")
    if not df_t9.empty and "explore_group" in df_t9.columns:
        df_t9s = df_t9[df_t9["phase"] == "phase1"] if (phase_filter is None and (df_t9["phase"] == "phase1").any()) else _select_target_phase(df_t9, phase_filter)
        sub_m = df_t9s[df_t9s["explore_group"].isin(["9.1_scales", "9.2_uv_phase", "9.3_grouped", "9.4_aux"])]
        if not sub_m.empty:
            gm = sub_m.groupby(["explore_group", "arch_id"], as_index=False)[
                ["bpp_full_mip_runtime", "astc_final_lod0_psnr", "astc_final_mean_int_psnr", "render_mean_psnr"]
            ].mean()
            sz_m = int(df_t9s["size"].median()) if "size" in df_t9s.columns else 256
            fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.0, 5.6), dpi=150)
            g91 = gm[gm["explore_group"] == "9.1_scales"].sort_values("astc_final_lod0_psnr")
            if not g91.empty:
                x1 = np.arange(len(g91))
                w = 0.27
                ax1.bar(x1 - w, g91["astc_final_lod0_psnr"], w, label="LOD 0")
                ax1.bar(x1, g91["astc_final_mean_int_psnr"], w, label="Mean Int LOD")
                ax1.bar(x1 + w, g91["render_mean_psnr"], w, label="Render Mean")
                ax1.set_xticks(x1)
                ax1.set_xticklabels(g91["arch_id"], rotation=28, ha="right", fontsize=7.5)
                ax1.set_ylim(25.0, 35.5)
                ax1.set_ylabel("PSNR (dB)")
                ax1.set_title(f"Task 9.1 Sampling Scales ({sz_m}x{sz_m}, Piecewise Trilinear)")
                ax1.grid(True, axis="y", alpha=0.3)
                ax1.legend(fontsize=8)
            g_other = gm[gm["explore_group"] != "9.1_scales"].sort_values(["explore_group", "bpp_full_mip_runtime"])
            if not g_other.empty:
                x2 = np.arange(len(g_other))
                w = 0.27
                ax2.bar(x2 - w, g_other["astc_final_lod0_psnr"], w, label="LOD 0")
                ax2.bar(x2, g_other["astc_final_mean_int_psnr"], w, label="Mean Int LOD")
                ax2.bar(x2 + w, g_other["render_mean_psnr"], w, label="Render Mean")
                ax2.set_xticks(x2)
                ax2.set_xticklabels([f"{r.arch_id}\n({r.bpp_full_mip_runtime:.2f}bpp)" for _, r in g_other.iterrows()], rotation=28, ha="right", fontsize=7.2)
                ax2.set_ylim(25.0, 35.5)
                ax2.set_ylabel("PSNR (dB)")
                ax2.set_title(f"Tasks 9.2 (UV Phase), 9.3 (G2 Grouped), 9.4 (Aux Grid/Chain) ({sz_m}x{sz_m})")
                ax2.grid(True, axis="y", alpha=0.3)
                ax2.legend(fontsize=8)
            fig.tight_layout()
            p8 = fig_dir / "fig8_task9_mechanisms.png"
            fig.savefig(p8, dpi=150)
            plt.close(fig)
            generated.append(p8)

    # Fig 9: Phase 4 Resolution Scaling (512x512 vs 1024x1024 on common 3 materials, seed=0)
    if not df_fin.empty and "phase" in df_fin.columns and (df_fin["phase"] == "phase4").any():
        f4 = df_fin[df_fin["phase"] == "phase4"]
        p4_mats = set(f4["material"].unique())
        f3_sub = df_fin[(df_fin["phase"] == "phase3") & (df_fin["material"].isin(p4_mats)) & (df_fin["seed"] == 0)]
        archs_4 = ["B0_Dual_6x6_6x6", "B1_Dual_8x6_6x6", "D1_FixedRole_6x6", "D1_Bias_6x6", "D2_FixedMod_6x6", "G2_Grouped_6x6"]
        archs_4 = [a for a in archs_4 if a in set(f4["arch_id"])]
        if archs_4 and not f3_sub.empty:
            m512 = f3_sub.groupby("arch_id")[["astc_final_lod0_psnr", "astc_final_mean_int_psnr", "render_mean_psnr"]].mean().reindex(archs_4)
            m1024 = f4.groupby("arch_id")[["astc_final_lod0_psnr", "astc_final_mean_int_psnr", "render_mean_psnr"]].mean().reindex(archs_4)
            fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.6, 5.2), dpi=150)
            x4 = np.arange(len(archs_4))
            w = 0.27
            ax1.bar(x4 - w, m512["astc_final_lod0_psnr"], w, label="LOD 0")
            ax1.bar(x4, m512["astc_final_mean_int_psnr"], w, label="Mean Int LOD")
            ax1.bar(x4 + w, m512["render_mean_psnr"], w, label="Render Mean")
            ax1.set_xticks(x4); ax1.set_xticklabels(archs_4, rotation=24, ha="right", fontsize=8)
            ax1.set_ylim(25.0, 35.0); ax1.set_ylabel("PSNR (dB)"); ax1.set_title("512x512 (3 Scaling Materials, Seed 0)"); ax1.grid(True, axis="y", alpha=0.3); ax1.legend(fontsize=8)
            ax2.bar(x4 - w, m1024["astc_final_lod0_psnr"], w, label="LOD 0")
            ax2.bar(x4, m1024["astc_final_mean_int_psnr"], w, label="Mean Int LOD")
            ax2.bar(x4 + w, m1024["render_mean_psnr"], w, label="Render Mean")
            ax2.set_xticks(x4); ax2.set_xticklabels(archs_4, rotation=24, ha="right", fontsize=8)
            ax2.set_ylim(25.0, 35.0); ax2.set_ylabel("PSNR (dB)"); ax2.set_title("1024x1024 (Same 3 Materials, Seed 0 — 11 Mips)"); ax2.grid(True, axis="y", alpha=0.3); ax2.legend(fontsize=8)
            fig.suptitle("Phase 4 Resolution Scaling: Lossless Fixed-Role (D1_Bias / G2_Grouped) Scale Cleanly vs D2 Drift at 11 Mips", fontsize=11.8)
            fig.tight_layout()
            p9 = fig_dir / "fig9_phase4_scaling_512_vs_1024.png"
            fig.savefig(p9, dpi=150)
            plt.close(fig)
            generated.append(p9)

    return generated
