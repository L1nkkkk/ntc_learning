"""FBR-007 evaluation: true hardware-order FP64 81-LOD G-buffer + Cook-Torrance GGX Relight + FP16 mobile audit."""

from common7 import (
    ARCHS, DIAG5, EVAL_LODS, HERE, L, SEED, c, eval_at_lods_np,
    head_bytes, m, np, p, require, signature, unpack7, weights,
)
import measures3 as measure
from pbr7 import relight_np
import plan4

STAGES = ("float", "fp16", "u8", "direct", "selected", "adj", "refit")
SPLITS = ("val", "holdA", "holdB")
Q35_IDX = tuple(i for i in range(41) if i % 8 != 0)


def rows7(grid, head, uv, arch, gt, layout=None, gt_relit=None, fp16_sim=False):
    """Score 81 continuous LODs in FP64 (or mobile FP16-sim): 7 standard cols + [relight_psnr, relight_mse]."""
    require(len(gt) == 81, "expected 81-LOD reference table")
    preds = eval_at_lods_np(grid, head, uv, arch, EVAL_LODS, layout, fp16_sim=fp16_sim)
    rows = []
    for idx, (pred_raw, target) in enumerate(zip(preds, gt, strict=True)):
        y = m.post(pred_raw)
        err = (y - target) ** 2
        mse = float(err.mean())
        cos = 4.0 * np.sum((y[:, 3:6] - 0.5) * (target[:, 3:6] - 0.5), axis=1)
        relit_p = relight_np(y)
        relit_t = relight_np(target) if gt_relit is None else gt_relit[idx]
        r_mse = float(((relit_p - relit_t) ** 2).mean())
        rows.append(
            [
                float(-10.0 * np.log10(max(mse, 1.0e-12))),
                mse,
                float(np.percentile(np.degrees(np.arccos(cos.clip(-1.0, 1.0))), 95)),
                *[float(np.sqrt(err[:, j].mean())) for j in (6, slice(0, 3), 7, 8)],
                float(-10.0 * np.log10(max(r_mse, 1.0e-12))),
                r_mse,
            ]
        )
    p.metrics.summarize([r[:7] for r in rows])
    return rows


def curves(phys, arch, grid, head, blobs, smoke, emit=print):
    """Evaluate all 7 stages on val, finalized refit on holdA/holdB, and mobile FP16-sim audit on holdA."""
    out = {}
    half = np.asarray(head, dtype="<f2").astype(np.float64)
    layouts = {k: unpack7(blobs[k], arch) for k in ("direct", "selected", "adj", "refit")}
    require(np.array_equal(layouts["direct"][1], half), "head rounding mismatch")
    require(blobs["adj"][: L.chain] == blobs["refit"][: L.chain], "refit changed BC7 chain")
    layouts.update(
        float=(grid, np.asarray(head, dtype=np.float64)),
        fp16=(grid, half),
        u8=((c.u8(grid).astype(np.float64) - 127.5) / 256.0, half),
    )
    fp16_audit = {}
    for key in SPLITS:
        uv = plan4.eval_uv(key, smoke)
        truth = measure.reference(phys, uv)
        truth_relit = [relight_np(t) for t in truth]
        stages = STAGES if key == "val" else ("refit",)
        out[key] = {tag: rows7(*layouts[tag], uv, arch, truth, gt_relit=truth_relit) for tag in stages}
        if key == "holdA":
            sim_rows = rows7(*layouts["refit"], uv, arch, truth, gt_relit=truth_relit, fp16_sim=True)
            ref_b = brief(out[key]["refit"])
            sim_b = brief(sim_rows)
            fp16_audit = dict(
                ref_q35=ref_b["q35"],
                fp16_sim_q35=sim_b["q35"],
                fp16_q35_drop_db=ref_b["q35"] - sim_b["q35"],
                fp16_relit_drop_db=ref_b["relit_q35"] - sim_b["relit_q35"],
            )
        emit(f"{arch} {key} {len(stages)} stages x 81 LOD, {len(uv)} UV")
        del truth, truth_relit
    out["fp16_audit"] = fp16_audit
    return out


def brief(rows):
    base = [r[:7] for r in rows]
    res = p.metrics.summarize(base)
    res["q02"] = (res["i0"] + res["i1"]) / 2.0
    res["q25"] = (res["i2"] + res["i3"] + res["i4"]) / 3.0
    arr = np.asarray(rows, dtype=np.float64)
    res["l4"] = float(arr[32, 0])
    res["q35_mse_e6"] = float(arr[list(Q35_IDX), 1].mean() * 1e6)
    res["l0_mse_e6"] = float(arr[0, 1] * 1e6)
    res["q35_normal_p95"] = float(arr[list(Q35_IDX), 2].mean())
    # Independent Cook-Torrance GGX relight metrics
    res["relit_l0"] = float(arr[0, 7])
    res["relit_q35_mse_e6"] = float(arr[list(Q35_IDX), 8].mean() * 1e6)
    res["relit_q35"] = float(-10.0 * np.log10(max(arr[list(Q35_IDX), 8].mean(), 1.0e-12)))
    return res


def verify_curves(data):
    require(set(SPLITS).issubset(data.keys()), "missing UV split")
    for split in SPLITS:
        table = data[split]
        expected = set(STAGES) if split == "val" else {"refit"}
        require(set(table) == expected, f"unexpected stages in {split}")
        for rows in table.values():
            brief(rows)


def summarize_paired(records, arms, arm_arches):
    """Pool holdA & holdB by linear MSE for both 9-ch G-buffer PSNR and GGX Relight PSNR."""
    by_material = {}
    base_arm = arms[0]
    for name, item in records.items():
        by_arm = {}
        for arm in arms:
            cv = item["arms"][arm]["curves"]
            a, b = (np.asarray(cv[k]["refit"], dtype=np.float64) for k in ("holdA", "holdB"))
            pooled = 0.5 * (a + b)
            pooled[:, 0] = -10.0 * np.log10(np.maximum(pooled[:, 1], 1.0e-12))
            pooled[:, 3:7] = np.sqrt(0.5 * (a[:, 3:7] ** 2 + b[:, 3:7] ** 2))
            pooled[:, 7] = -10.0 * np.log10(np.maximum(pooled[:, 8], 1.0e-12))
            hs = brief(pooled.tolist())
            val_s = {st: brief(cv["val"][st]) for st in STAGES}
            fa = cv.get("fp16_audit", {})
            entry = {
                k: hs[k]
                for k in ("l0", "q02", "q25", "q35", "l4", "l5", "q56", "l6", "far", "last", "relit_l0", "relit_q35")
            }
            entry.update(
                l0_normal_p95=float(pooled[0, 2]),
                q35_normal_p95=hs["q35_normal_p95"],
                l0_roughness_rmse=float(pooled[0, 3]),
                l0_color_rmse=float(pooled[0, 4]),
                l0_metallic_rmse=float(pooled[0, 5]),
                val_float_q35=val_s["float"]["q35"],
                val_u8_q35=val_s["u8"]["q35"],
                val_direct_q35=val_s["direct"]["q35"],
                val_selected_q35=val_s["selected"]["q35"],
                val_adj_q35=val_s["adj"]["q35"],
                val_refit_q35=val_s["refit"]["q35"],
                val_u8_mse_e6=val_s["u8"]["q35_mse_e6"],
                val_refit_add_mse_e6=val_s["refit"]["q35_mse_e6"] - val_s["u8"]["q35_mse_e6"],
                val_bc7_drop_db=val_s["u8"]["q35"] - val_s["refit"]["q35"],
                val_adj_gain_db=val_s["adj"]["q35"] - val_s["selected"]["q35"],
                fp16_q35_drop_db=float(fa.get("fp16_q35_drop_db", 0.0)),
            )
            by_arm[arm] = entry
        row = dict(by_arm)
        for arm in arms:
            if arm != base_arm:
                row[f"{arm}_minus_{base_arm}"] = {k: by_arm[arm][k] - by_arm[base_arm][k] for k in by_arm[base_arm]}
        by_material[name] = row

    keys = list(arms) + [f"{a}_minus_{base_arm}" for a in arms if a != base_arm]
    means = {k: p.metrics.mean_dict([r[k] for r in by_material.values()]) for k in keys}
    return dict(by_material=by_material, equal_material_mean=means, base_arm=base_arm, arm_arches=dict(arm_arches))


def format_table(summary, arms, arm_arches):
    means = summary["equal_material_mean"]
    base_arm = summary["base_arm"]
    lines = [
        f"{'arm':<12} | {'bytes':>9} | {'u8Q35':>6} {'selQ35':>6} {'adjQ35':>6} {'refQ35':>6} | "
        f"{'holdQ35':>7} {'holdL0':>6} {'n0P95':>5} {'albL0':>6} | {'relQ35':>6} {'relL0':>6} | {'bc7Add':>6} {'f16d':>5}"
    ]
    lines.append("-" * len(lines[0]))
    for arm in arms:
        s = means[arm]
        nbytes = L.chain + head_bytes(arm_arches[arm])
        lines.append(
            f"{arm:<12} | {nbytes:9d} | {s['val_u8_q35']:6.2f} {s['val_selected_q35']:6.2f} "
            f"{s['val_adj_q35']:6.2f} {s['val_refit_q35']:6.2f} | "
            f"{s['q35']:7.3f} {s['l0']:6.2f} {s['l0_normal_p95']:5.2f} {s['l0_color_rmse']:6.4f} | "
            f"{s['relit_q35']:6.2f} {s['relit_l0']:6.2f} | {s['val_refit_add_mse_e6']:6.1f} {s['fp16_q35_drop_db']:5.3f}"
        )
    if len(arms) > 1:
        lines.append("")
        lines.append(f"Delta vs {base_arm} (equal-material mean):")
        for arm in arms:
            if arm == base_arm:
                continue
            d = means[f"{arm}_minus_{base_arm}"]
            lines.append(
                f"  {arm:<11} - {base_arm}: holdQ35={d['q35']:+.3f} dB, L0={d['l0']:+.2f} dB, "
                f"relQ35={d['relit_q35']:+.3f} dB, relL0={d['relit_l0']:+.3f} dB, "
                f"n0P95={d['l0_normal_p95']:+.2f} deg, albRMSE={d['l0_color_rmse']:+.4f}, "
                f"bc7Add={d['val_refit_add_mse_e6']:+.1f}e-6"
            )
    return "\n".join(lines)


def code():
    files = [HERE / f for f in ("common7.py", "pbr7.py", "learn7.py", "deploy7.py", "score7.py", "run_fbr007.py")]
    return signature([plan4.code(), {x.name: p.normhash(x) for x in files}])
