r"""EXP-010 report assets: copy CSVs, build derived comparison tables and figures.

Run from ntc_lab:  .venv\Scripts\python.exe -m ntc_lab.exp010_report
Reads runs/exp010_csca8/ and writes reports/exp010/ artifacts.
"""

from __future__ import annotations

import glob
import json
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from .exp009_infra import ntc_lab_root

PHASES = ("frozen", "joint")
CENTERS = ("zero", "mean", "learned", "group")
COLORS = {"zero": "#4C78A8", "mean": "#F58518", "learned": "#54A24B", "group": "#B279A2", "G2": "#666666"}
METRICS = [
    "lod0_psnr", "odd_psnr", "half_psnr", "intra_half_psnr", "cross_half_psnr",
    "mean_cont_psnr", "edelta", "edelta_dc", "edelta_ac", "edelta_normal", "half_normal_deg",
]


def runs_dir() -> Path:
    return ntc_lab_root() / "runs" / "exp010_csca8"


def report_dir() -> Path:
    p = ntc_lab_root() / "reports" / "exp010"
    (p / "figures").mkdir(parents=True, exist_ok=True)
    return p


def load_results() -> pd.DataFrame:
    return pd.read_csv(runs_dir() / "results.csv")


def copy_csvs(rpt: Path) -> List[str]:
    copied = []
    for name in ("results.csv", "summary.csv", "frozen_results.csv", "joint_results.csv"):
        src = runs_dir() / name
        if src.exists():
            (rpt / name).write_bytes(src.read_bytes())
            copied.append(name)
    return copied


def build_center_table(r: pd.DataFrame) -> pd.DataFrame:
    keys = ["phase", "size", "center", "objective", "alpha", "precision"]
    cols = [c for c in METRICS + ["min_scale", "total_bytes", "bpp", "vs_g2_lod0_psnr",
                                   "vs_g2_odd_psnr", "vs_g2_half_psnr", "vs_g2_intra_half_psnr",
                                   "vs_g2_cross_half_psnr", "vs_g2_edelta", "vs_g2_edelta_dc",
                                   "vs_g2_edelta_ac", "vs_g2_edelta_normal", "vs_g2_half_normal_deg"] if c in r.columns]
    g = r.groupby(keys)
    out = g[cols].mean()
    out.insert(0, "runs", g.size())
    if "fit_ok" in r.columns:
        fail = r.assign(_fail=(r["fit_ok"] == False).astype(int)).groupby(keys)["_fail"].sum()
        out["fit_warnings"] = fail.astype(int)
    return out.reset_index()


def build_scale_table() -> pd.DataFrame:
    rows: List[Dict[str, Any]] = []
    pattern = str(runs_dir() / "*_256_s0" / "*" / "*" / "result.json")
    for f in sorted(glob.glob(pattern)):
        d = json.loads(Path(f).read_text(encoding="utf-8"))
        sp, p = d["spec"], d["params"]
        if sp["center"] == "G2":
            continue
        rec: Dict[str, Any] = {
            "phase": sp["phase"], "material": sp["material"], "size": sp["size"], "seed": sp["seed"],
            "center": sp["center"], "objective": sp["objective"], "alpha": sp["alpha"],
            "min_scale": float(p.get("scale_min", np.nan)),
        }
        for i, v in enumerate(p.get("scale_values", [])):
            rec[f"s{i}"] = float(v)
        u = p.get("u", [])
        for i, v in enumerate(u):
            rec[f"u{i}"] = float(v)
        rec["n_saturated"] = int(sum(1 for x in u if x >= 0.999))
        rows.append(rec)
    return pd.DataFrame(rows)


def build_budget_tables(r: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Pair zero/scale16 vs mean/deploy (same 16 B modulation) and zero/deploy(8B)."""
    keys = ["phase", "material", "size", "seed", "objective", "alpha"]
    pairs = {
        "mean_deploy_minus_zero_scale16": (("mean", "deploy"), ("zero", "scale16")),
        "learned_deploy_minus_zero_scale16": (("learned", "deploy"), ("zero", "scale16")),
        "mean_deploy_minus_zero_deploy": (("mean", "deploy"), ("zero", "deploy")),
    }
    out_rows: List[Dict[str, Any]] = []
    for pair_name, ((c1, p1), (c0, p0)) in pairs.items():
        a = r[(r.center == c1) & (r.precision == p1)].set_index(keys)
        b = r[(r.center == c0) & (r.precision == p0)].set_index(keys)
        common = a.index.intersection(b.index)
        for idx in common:
            ra, rb = a.loc[idx], b.loc[idx]
            rec: Dict[str, Any] = {
                "pair": pair_name, "phase": idx[0], "material": idx[1], "size": idx[2],
                "seed": idx[3], "objective": idx[4], "alpha": idx[5],
                "bytes_right": float(ra["total_bytes"]), "bytes_left": float(rb["total_bytes"]),
                "bpp_right": float(ra["bpp"]), "bpp_left": float(rb["bpp"]),
            }
            for m in METRICS:
                rec[f"d_{m}"] = float(ra[m] - rb[m])
            out_rows.append(rec)
    case = pd.DataFrame(out_rows)
    case.to_csv(report_dir() / "budget_pairs_per_case.csv", index=False)

    def _summ(df: pd.DataFrame) -> pd.DataFrame:
        g = df.groupby(["pair", "phase", "objective", "alpha"])
        out = g[[f"d_{m}" for m in METRICS] + ["bytes_right", "bytes_left"]].mean()
        out.insert(0, "n_pairs", g.size())
        return out.reset_index()

    summary = _summ(case) if not case.empty else pd.DataFrame()
    summary.to_csv(report_dir() / "budget16b_comparison.csv", index=False)
    return case, summary


def build_quantization_table(r: pd.DataFrame) -> pd.DataFrame:
    keys = ["phase", "material", "size", "seed", "center", "objective", "alpha"]
    sub = r[r.precision.isin(["fp32", "u8", "direct_u8", "deploy"])].copy()
    piv_odd = sub.pivot_table(index=keys, columns="precision", values="odd_psnr", aggfunc="mean")
    piv_ed = sub.pivot_table(index=keys, columns="precision", values="edelta", aggfunc="mean")
    piv_l0 = sub.pivot_table(index=keys, columns="precision", values="lod0_psnr", aggfunc="mean")
    rows: List[Dict[str, Any]] = []
    for idx in piv_odd.index:
        rec: Dict[str, Any] = dict(zip(keys, idx))
        for tag, piv in (("odd", piv_odd), ("edelta", piv_ed), ("lod0", piv_l0)):
            if {"fp32", "u8", "direct_u8", "deploy"}.issubset(piv.columns):
                rec[f"d_u8_{tag}"] = float(piv.loc[idx, "u8"] - piv.loc[idx, "fp32"])
                rec[f"d_direct_u8_{tag}"] = float(piv.loc[idx, "direct_u8"] - piv.loc[idx, "u8"])
                rec[f"d_deploy_{tag}"] = float(piv.loc[idx, "deploy"] - piv.loc[idx, "fp32"])
        if np.isfinite(rec.get("d_u8_odd", np.nan)):
            rows.append(rec)
    case = pd.DataFrame(rows)
    case.to_csv(report_dir() / "quantization_pairs_per_case.csv", index=False)
    if case.empty:
        return pd.DataFrame()
    g = case.groupby(["phase", "center"])
    out = g.size().to_frame("n_cases")
    for col in ["d_u8_odd", "d_direct_u8_odd", "d_deploy_odd", "d_deploy_lod0", "d_deploy_edelta"]:
        if col in case.columns:
            out[f"mean_{col}"] = g[col].mean()
            out[f"min_{col}"] = g[col].min()
            out[f"max_{col}"] = g[col].max()
    out = out.reset_index()
    out.to_csv(report_dir() / "quantization_comparison.csv", index=False)
    return out


def _plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    return plt


def fig_edelta(r: pd.DataFrame, fdir: Path) -> None:
    plt = _plt()
    frozen = r[(r.phase == "frozen") & (r.precision == "fp32")]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.4), dpi=140)
    order = ["zero", "mean", "learned", "group"]
    for ax, loss in zip(axes[:2], ("delta", "balanced")):
        sub = frozen[(frozen.objective == loss) & (frozen.alpha == 0.4)]
        agg = sub.groupby("center")[["edelta_dc", "edelta_ac", "edelta"]].mean().reindex(order)
        x = np.arange(len(order))
        ax.bar(x, agg["edelta_dc"], color="#E45756", label="E_delta_dc")
        ax.bar(x, agg["edelta_ac"], bottom=agg["edelta_dc"], color="#4C78A8", label="E_delta_ac")
        for i, v in enumerate(agg["edelta"]):
            ax.text(i, v + 0.02, f"{v:.3f}", ha="center", fontsize=8)
        ax.axhline(1.0, color="black", linestyle="--", linewidth=0.8)
        ax.set_xticks(x); ax.set_xticklabels(order)
        ax.set_ylabel("E_delta")
        ax.set_title(f"Frozen fp32 ({loss}), alpha=0.4")
        ax.set_ylim(0, 1.08)
        ax.legend(fontsize=7, loc="lower right")
    sub = frozen[frozen.objective == "delta"]
    agg = sub.groupby(["center", "alpha"])["edelta_dc"].mean().reset_index()
    for c in order:
        g = agg[agg.center == c].sort_values("alpha")
        axes[2].plot(g["alpha"], g["edelta_dc"], marker="o", label=c, color=COLORS[c])
    axes[2].set_xlabel("alpha"); axes[2].set_ylabel("E_delta_dc")
    axes[2].set_title("Frozen delta: E_delta_dc vs alpha")
    axes[2].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(fdir / "fig1_edelta_dc_ac.png", dpi=150)
    plt.close(fig)


def fig_scales(scale_df: pd.DataFrame, fdir: Path) -> None:
    plt = _plt()
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.4), dpi=140)
    order = ["zero", "mean", "learned", "group"]
    fd = scale_df[(scale_df.phase == "frozen") & (scale_df.objective == "delta") & (scale_df.alpha == 0.4)]
    xs = np.arange(8)
    w = 0.2
    for i, c in enumerate(order):
        sub = fd[fd.center == c]
        vals = sub[[f"s{k}" for k in range(8)]].mean().to_numpy()
        axes[0].bar(xs + (i - 1.5) * w, vals, width=w, label=c, color=COLORS[c])
    axes[0].axhline(1.0, color="black", linestyle="--", linewidth=0.8)
    axes[0].set_xticks(xs); axes[0].set_xticklabels([f"ch{k}" for k in range(8)])
    axes[0].set_ylabel("scale s = 1 - alpha*u"); axes[0].set_ylim(0.5, 1.05)
    axes[0].set_title("Frozen delta alpha=0.4: per-channel scale")
    axes[0].legend(fontsize=7)
    fd_all = scale_df[(scale_df.phase == "frozen") & (scale_df.objective == "delta")]
    agg = fd_all.groupby(["center", "alpha"])["min_scale"].mean().reset_index()
    for c in order:
        g = agg[agg.center == c].sort_values("alpha")
        axes[1].plot(g["alpha"], g["min_scale"], marker="o", label=c, color=COLORS[c])
    axes[1].set_xlabel("alpha"); axes[1].set_ylabel("min scale")
    axes[1].set_title("Frozen delta: min_scale vs alpha")
    axes[1].legend(fontsize=7)
    mats = sorted(fd.material.unique())
    xm = np.arange(len(mats))
    for i, c in enumerate(order):
        vals = [fd[(fd.center == c) & (fd.material == m)]["min_scale"].mean() for m in mats]
        axes[2].bar(xm + (i - 1.5) * w, vals, width=w, label=c, color=COLORS[c])
    axes[2].set_xticks(xm); axes[2].set_xticklabels(mats, rotation=15, fontsize=7)
    axes[2].set_ylabel("min scale")
    axes[2].set_title("Frozen delta alpha=0.4: min_scale per material")
    axes[2].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(fdir / "fig2_scale_values_min.png", dpi=150)
    plt.close(fig)


def fig_psnr_alpha(r: pd.DataFrame, fdir: Path, loss: str) -> None:
    plt = _plt()
    frozen = r[(r.phase == "frozen") & (r.precision == "fp32") & (r.objective == loss)]
    g2 = r[(r.phase == "frozen") & (r.precision == "fp32") & (r.center == "G2")]
    fig, axes = plt.subplots(1, 4, figsize=(17, 4.0), dpi=140)
    specs = [("odd_psnr", "G2 odd ref"), ("intra_half_psnr", "G2 intra ref"),
             ("cross_half_psnr", "G2 cross ref"), ("edelta_normal", "G2 edelta_normal ref")]
    for ax, (col, _) in zip(axes, specs):
        agg = frozen.groupby(["center", "alpha"])[col].mean().reset_index()
        for c in ["zero", "mean", "learned", "group"]:
            g = agg[agg.center == c].sort_values("alpha")
            ax.plot(g["alpha"], g[col], marker="o", label=c, color=COLORS[c])
        ax.axhline(float(g2[col].mean()), color="black", linestyle="--", linewidth=0.8)
        ax.set_xlabel("alpha"); ax.set_ylabel(col)
        ax.set_title(f"Frozen fp32 ({loss}): {col}")
        ax.legend(fontsize=6)
    fig.tight_layout()
    fig.savefig(fdir / f"fig3_psnr_vs_alpha_{loss}.png", dpi=150)
    plt.close(fig)


def fig_budget16b(r: pd.DataFrame, fdir: Path) -> None:
    plt = _plt()
    keys = ["phase", "material", "size", "seed", "objective", "alpha"]
    z = r[(r.center == "zero") & (r.precision == "scale16")].set_index(keys)
    m = r[(r.center == "mean") & (r.precision == "deploy")].set_index(keys)
    common = z.index.intersection(m.index)
    numcols = [c for c in METRICS if c in z.columns]
    d = (m.loc[common, numcols] - z.loc[common, numcols])
    d = d.reset_index()
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.6), dpi=140)
    # Panel A: odd delta vs alpha for three settings
    for ph, obj, label, color in (
        ("frozen", "delta", "frozen delta", "#4C78A8"),
        ("frozen", "balanced", "frozen balanced", "#72B7B2"),
        ("joint", "L3", "joint L3", "#F58518"),
    ):
        sub = d[(d.phase == ph) & (d.objective == obj)]
        if sub.empty:
            continue
        agg = sub.groupby("alpha")["odd_psnr"].mean().reset_index().sort_values("alpha")
        axes[0].plot(agg["alpha"], agg["odd_psnr"], marker="o", label=label, color=color)
    axes[0].axhline(0.0, color="black", linewidth=0.8)
    axes[0].set_xlabel("alpha"); axes[0].set_ylabel("odd_psnr (mean - zero, dB)")
    axes[0].set_title("16 B budget: odd PSNR gain of mean/deploy over zero/scale16")
    axes[0].legend(fontsize=7)
    # Panel B: PSNR family at alpha=0.4
    cols = ["odd_psnr", "half_psnr", "intra_half_psnr", "cross_half_psnr"]
    x = np.arange(len(cols)); w = 0.25
    for i, (ph, obj, label, color) in enumerate((
        ("frozen", "delta", "frozen delta", "#4C78A8"),
        ("frozen", "balanced", "frozen balanced", "#72B7B2"),
        ("joint", "L3", "joint L3", "#F58518"),
    )):
        sub = d[(d.phase == ph) & (d.objective == obj) & (np.isclose(d.alpha, 0.4))]
        vals = [float(sub[c].mean()) if len(sub) else np.nan for c in cols]
        axes[1].bar(x + (i - 1) * w, vals, width=w, label=label, color=color)
    axes[1].axhline(0.0, color="black", linewidth=0.8)
    axes[1].set_xticks(x); axes[1].set_xticklabels(cols, fontsize=7)
    axes[1].set_ylabel("delta PSNR (dB)")
    axes[1].set_title("alpha=0.4: mean/deploy - zero/scale16 (higher better)")
    axes[1].legend(fontsize=7)
    # Panel C: E_delta family at alpha=0.4
    ecols = ["edelta", "edelta_dc", "edelta_ac", "edelta_normal", "half_normal_deg"]
    x2 = np.arange(len(ecols))
    for i, (ph, obj, label, color) in enumerate((
        ("frozen", "delta", "frozen delta", "#4C78A8"),
        ("frozen", "balanced", "frozen balanced", "#72B7B2"),
        ("joint", "L3", "joint L3", "#F58518"),
    )):
        sub = d[(d.phase == ph) & (d.objective == obj) & (np.isclose(d.alpha, 0.4))]
        vals = [float(sub[c].mean()) if len(sub) else np.nan for c in ecols]
        axes[2].bar(x2 + (i - 1) * w, vals, width=w, label=label, color=color)
    axes[2].axhline(0.0, color="black", linewidth=0.8)
    axes[2].set_xticks(x2); axes[2].set_xticklabels(ecols, fontsize=7, rotation=15)
    axes[2].set_ylabel("delta metric (negative better for E_delta/deg)")
    axes[2].set_title("alpha=0.4: scale-response error difference")
    axes[2].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(fdir / "fig4_budget16b_comparison.png", dpi=150)
    plt.close(fig)


def fig_quantization(r: pd.DataFrame, qtab: pd.DataFrame, fdir: Path) -> None:
    plt = _plt()
    frozen = r[(r.phase == "frozen") & (r.objective == "delta")]
    sub = frozen[(frozen.alpha == 0.4) & (frozen.center != "G2") & (frozen.center != "group")]
    precs = ["fp32", "u8", "direct_u8", "deploy"]
    order = ["zero", "mean", "learned"]
    x = np.arange(len(order)); w = 0.2
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.4), dpi=140)
    for i, p in enumerate(precs):
        vals = []
        for c in order:
            s = sub[(sub.center == c) & (sub.precision == p)]
            if p == "deploy" and c == "zero":
                # zero also has scale16; display deploy (u8) here
                pass
            vals.append(float(s["odd_psnr"].mean()) if len(s) else np.nan)
        axes[0].bar(x + (i - 1.5) * w, vals, width=w, label=p)
    axes[0].set_xticks(x); axes[0].set_xticklabels(order)
    axes[0].set_ylabel("odd_psnr (dB)")
    axes[0].set_ylim(34.0, 35.6)
    axes[0].set_title("Frozen delta alpha=0.4: odd PSNR by precision")
    axes[0].legend(fontsize=7)
    # panel B: max abs quantization drop from fp32 across all cases
    if not qtab.empty:
        g = qtab.groupby("center")[["max_d_deploy_odd", "max_d_u8_odd", "max_d_direct_u8_odd"]].max().reindex(["zero", "mean", "learned", "group"])
        xb = np.arange(len(g))
        for i, col in enumerate(g.columns):
            axes[1].bar(xb + (i - 1) * 0.25, np.abs(g[col].to_numpy()), width=0.25, label=col.replace("max_d_", ""))
        axes[1].set_xticks(xb); axes[1].set_xticklabels(g.index)
        axes[1].set_ylabel("max |odd PSNR change| (dB)")
        axes[1].set_title("Max quantization / FP16 impact across all cases")
        axes[1].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(fdir / "fig5_quantization.png", dpi=150)
    plt.close(fig)


def fig_joint(r: pd.DataFrame, fdir: Path) -> None:
    plt = _plt()
    j = r[(r.phase == "joint") & (r.precision == "deploy")]
    g2 = j[j.center == "G2"]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.3), dpi=140)
    specs = [("odd_psnr", float(g2["odd_psnr"].mean())), ("edelta", 1.0), ("min_scale", np.nan)]
    for ax, (col, ref) in zip(axes, specs):
        agg = j.groupby(["center", "alpha"])[col].mean().reset_index()
        for c in ["zero", "mean", "learned", "group"]:
            g = agg[agg.center == c].sort_values("alpha")
            ax.plot(g["alpha"], g[col], marker="o", label=c, color=COLORS[c])
        if np.isfinite(ref):
            ax.axhline(ref, color="black", linestyle="--", linewidth=0.8)
        ax.set_xlabel("alpha"); ax.set_ylabel(col)
        ax.set_title(f"Joint L3 deploy: {col}")
        ax.legend(fontsize=6)
    fig.tight_layout()
    fig.savefig(fdir / "fig6_joint_results.png", dpi=150)
    plt.close(fig)


def fig_per_material(r: pd.DataFrame, fdir: Path) -> None:
    plt = _plt()
    frozen = r[(r.phase == "frozen") & (r.precision == "deploy")]
    sub = frozen[(frozen.objective == "delta") & (frozen.alpha == 0.4)]
    mats = sorted(sub.material.unique())
    x = np.arange(len(mats)); w = 0.2
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.3), dpi=140)
    for i, c in enumerate(["zero", "mean", "learned", "group"]):
        vals_odd = [float(sub[(sub.center == c) & (sub.material == m)]["vs_g2_odd_psnr"].mean()) for m in mats]
        vals_ed = [float(sub[(sub.center == c) & (sub.material == m)]["vs_g2_edelta"].mean()) for m in mats]
        axes[0].bar(x + (i - 1.5) * w, vals_odd, width=w, label=c, color=COLORS[c])
        axes[1].bar(x + (i - 1.5) * w, vals_ed, width=w, label=c, color=COLORS[c])
    axes[0].axhline(0.0, color="black", linewidth=0.8)
    axes[0].set_xticks(x); axes[0].set_xticklabels(mats, fontsize=7)
    axes[0].set_ylabel("odd_psnr - G2 (dB)")
    axes[0].set_title("Frozen delta deploy alpha=0.4: odd PSNR vs G2 (per material)")
    axes[0].legend(fontsize=7)
    axes[1].axhline(0.0, color="black", linewidth=0.8)
    axes[1].set_xticks(x); axes[1].set_xticklabels(mats, fontsize=7)
    axes[1].set_ylabel("edelta - G2")
    axes[1].set_title("Frozen delta deploy alpha=0.4: E_delta vs G2 (per material)")
    axes[1].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(fdir / "fig7_per_material.png", dpi=150)
    plt.close(fig)


def fig_frozen_vs_joint(r: pd.DataFrame, fdir: Path) -> None:
    plt = _plt()
    f = r[(r.phase == "frozen") & (r.precision == "deploy") & (r.objective == "delta") & (np.isclose(r.alpha, 0.4))]
    j = r[(r.phase == "joint") & (r.precision == "deploy") & (np.isclose(r.alpha, 0.4))]
    order = ["zero", "mean", "learned", "group"]
    x = np.arange(len(order)); w = 0.35
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.3), dpi=140)
    for i, (df, label, color) in enumerate(((f, "frozen", "#4C78A8"), (j, "joint", "#F58518"))):
        vals_odd = [float(df[df.center == c]["vs_g2_odd_psnr"].mean()) for c in order]
        vals_ed = [float(df[df.center == c]["vs_g2_edelta"].mean()) for c in order]
        axes[0].bar(x + (i - 0.5) * w, vals_odd, width=w, label=label, color=color)
        axes[1].bar(x + (i - 0.5) * w, vals_ed, width=w, label=label, color=color)
    axes[0].axhline(0.0, color="black", linewidth=0.8)
    axes[0].set_xticks(x); axes[0].set_xticklabels(order)
    axes[0].set_ylabel("odd_psnr - G2 (dB)"); axes[0].set_title("Frozen delta vs joint L3 (alpha=0.4): odd PSNR vs own G2")
    axes[0].legend(fontsize=7)
    axes[1].axhline(0.0, color="black", linewidth=0.8)
    axes[1].set_xticks(x); axes[1].set_xticklabels(order)
    axes[1].set_ylabel("edelta - G2"); axes[1].set_title("Frozen delta vs joint L3 (alpha=0.4): E_delta vs own G2")
    axes[1].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(fdir / "fig8_frozen_vs_joint.png", dpi=150)
    plt.close(fig)


def main() -> int:
    rpt = report_dir()
    r = load_results()
    copied = copy_csvs(rpt)
    center_tab = build_center_table(r)
    center_tab.to_csv(rpt / "center_effect_table.csv", index=False)
    scale_df = build_scale_table()
    scale_df.to_csv(rpt / "scale_summary.csv", index=False)
    case, bsum = build_budget_tables(r)
    qtab = build_quantization_table(r)
    fdir = rpt / "figures"
    fig_edelta(r, fdir)
    fig_scales(scale_df, fdir)
    fig_psnr_alpha(r, fdir, "delta")
    fig_psnr_alpha(r, fdir, "balanced")
    fig_budget16b(r, fdir)
    fig_quantization(r, qtab, fdir)
    fig_joint(r, fdir)
    fig_per_material(r, fdir)
    fig_frozen_vs_joint(r, fdir)
    print("copied:", copied)
    print("reports:", rpt)
    print("figures:", sorted(p.name for p in fdir.glob("*.png")))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
