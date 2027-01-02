"""FBR-006 evaluation: true hardware-order (feature trilinear -> decode -> post) 81-LOD scoring."""

from common6 import (
    ARMS, EVAL_LODS, HERE, L, PILOT5, SEED, SHA, c, eval_at_lods_np,
    head_bytes, m, np, p, require, signature, unpack6, weights,
)
import measures3 as measure
import plan4

STAGES = ("float", "fp16", "u8", "direct", "selected", "refit")
SPLITS = ("val", "holdA", "holdB")
Q35_IDX = tuple(i for i in range(41) if i % 8 != 0)


def rows6(grid, head, uv, arm, gt, layout=None):
    """Score 81 continuous LODs in FP64 with feature-space trilinear interpolation BEFORE decoding."""
    require(len(gt) == 81, "expected 81-LOD reference table")
    preds = eval_at_lods_np(grid, head, uv, arm, EVAL_LODS, layout)
    rows = []
    for pred_raw, target in zip(preds, gt, strict=True):
        y = m.post(pred_raw)
        err = (y - target) ** 2
        mse = float(err.mean())
        cos = 4.0 * np.sum((y[:, 3:6] - 0.5) * (target[:, 3:6] - 0.5), axis=1)
        rows.append(
            [
                float(-10.0 * np.log10(max(mse, 1.0e-12))),
                mse,
                float(np.percentile(np.degrees(np.arccos(cos.clip(-1.0, 1.0))), 95)),
                *[float(np.sqrt(err[:, j].mean())) for j in (6, slice(0, 3), 7, 8)],
            ]
        )
    p.metrics.summarize(rows)
    return rows


def curves(phys, arm, grid, head, blobs, smoke, emit=print):
    """Evaluate all 6 stages on val, and finalized refit on both independent holdout pools."""
    out = {}
    half = np.asarray(head, dtype="<f2").astype(np.float64)
    layouts = {k: unpack6(blobs[k], arm) for k in ("direct", "selected", "refit")}
    require(np.array_equal(layouts["direct"][1], half), "head rounding mismatch")
    require(blobs["selected"][: L.chain] == blobs["refit"][: L.chain], "refit changed BC7 chain")
    layouts.update(
        float=(grid, np.asarray(head, dtype=np.float64)),
        fp16=(grid, half),
        u8=((c.u8(grid).astype(np.float64) - 127.5) / 256.0, half),
    )
    for key in SPLITS:
        uv = plan4.eval_uv(key, smoke)
        truth = measure.reference(phys, uv)
        stages = STAGES if key == "val" else ("refit",)
        out[key] = {tag: rows6(*layouts[tag], uv, arm, truth) for tag in stages}
        emit(f"{arm} {key} {len(stages)} stages x 81 LOD, {len(uv)} UV")
        del truth
    return out


def brief(rows):
    res = p.metrics.summarize(rows)
    res["q02"] = (res["i0"] + res["i1"]) / 2.0
    res["q25"] = (res["i2"] + res["i3"] + res["i4"]) / 3.0
    arr = np.asarray(rows, dtype=np.float64)
    res["l4"] = float(arr[32, 0])
    res["q35_mse_e6"] = float(arr[list(Q35_IDX), 1].mean() * 1e6)
    res["l0_mse_e6"] = float(arr[0, 1] * 1e6)
    res["q35_normal_p95"] = float(arr[list(Q35_IDX), 2].mean())
    return res


def verify_curves(data):
    require(set(data) == set(SPLITS), "missing UV split")
    for split, table in data.items():
        expected = set(STAGES) if split == "val" else {"refit"}
        require(set(table) == expected, f"unexpected stages in {split}")
        for rows in table.values():
            brief(rows)


def summarize_paired(records, arms):
    """Pool holdA & holdB by linear MSE for PSNR, plus stage-by-stage val BC7 MSE additions."""
    by_material = {}
    for name, item in records.items():
        by_arm = {}
        for arm in arms:
            cv = item["arms"][arm]["curves"]
            a, b = (np.asarray(cv[k]["refit"], dtype=np.float64) for k in ("holdA", "holdB"))
            pooled = 0.5 * (a + b)
            pooled[:, 0] = -10.0 * np.log10(np.maximum(pooled[:, 1], 1.0e-12))
            pooled[:, 3:] = np.sqrt(0.5 * (a[:, 3:] ** 2 + b[:, 3:] ** 2))
            hs = brief(pooled.tolist())
            val_s = {st: brief(cv["val"][st]) for st in STAGES}
            entry = {k: hs[k] for k in ("l0", "q02", "q25", "q35", "l4", "l5", "q56", "l6", "far", "last")}
            entry.update(
                l0_normal_p95=float(pooled[0, 2]),
                q35_normal_p95=hs["q35_normal_p95"],
                l0_roughness_rmse=float(pooled[0, 3]),
                l0_color_rmse=float(pooled[0, 4]),
                val_float_q35=val_s["float"]["q35"],
                val_u8_q35=val_s["u8"]["q35"],
                val_direct_q35=val_s["direct"]["q35"],
                val_selected_q35=val_s["selected"]["q35"],
                val_refit_q35=val_s["refit"]["q35"],
                val_u8_mse_e6=val_s["u8"]["q35_mse_e6"],
                val_direct_add_mse_e6=val_s["direct"]["q35_mse_e6"] - val_s["u8"]["q35_mse_e6"],
                val_refit_add_mse_e6=val_s["refit"]["q35_mse_e6"] - val_s["u8"]["q35_mse_e6"],
                val_bc7_drop_db=val_s["u8"]["q35"] - val_s["refit"]["q35"],
            )
            by_arm[arm] = entry
        row = dict(by_arm)
        if "pure" in by_arm:
            for arm in arms:
                if arm != "pure":
                    row[f"{arm}_minus_pure"] = {k: by_arm[arm][k] - by_arm["pure"][k] for k in by_arm["pure"]}
        by_material[name] = row

    keys = list(arms) + ([f"{a}_minus_pure" for a in arms if a != "pure"] if "pure" in arms else [])
    means = {k: p.metrics.mean_dict([r[k] for r in by_material.values()]) for k in keys}
    return dict(by_material=by_material, equal_material_mean=means)


def format_table(summary, arms):
    """Readable summary table comparing arms on quality, BC7 MSE addition, and payload."""
    means = summary["equal_material_mean"]
    lines = [
        f"{'arm':<11} | {'bytes':>9} | {'fltQ35':>6} {'u8Q35':>6} {'dirQ35':>6} {'refQ35':>6} | "
        f"{'holdQ35':>7} {'holdL0':>6} {'holdQ02':>7} {'far':>6} | {'n0P95':>5} | {'bc7Add':>7} {'drop':>5}"
    ]
    lines.append("-" * len(lines[0]))
    for arm in arms:
        s = means[arm]
        nbytes = L.chain + head_bytes(arm)
        lines.append(
            f"{arm:<11} | {nbytes:9d} | {s['val_float_q35']:6.2f} {s['val_u8_q35']:6.2f} "
            f"{s['val_direct_q35']:6.2f} {s['val_refit_q35']:6.2f} | "
            f"{s['q35']:7.3f} {s['l0']:6.2f} {s['q02']:7.2f} {s['far']:6.2f} | "
            f"{s['l0_normal_p95']:5.2f} | {s['val_refit_add_mse_e6']:7.1f} {s['val_bc7_drop_db']:5.2f}"
        )
    if "pure" in arms and len(arms) > 1:
        lines.append("")
        lines.append("Delta vs pure (equal-material mean):")
        for arm in arms:
            if arm == "pure":
                continue
            d = means[f"{arm}_minus_pure"]
            lines.append(
                f"  {arm:<10} - pure: hold_Q35={d['q35']:+.3f} dB, hold_L0={d['l0']:+.3f} dB, "
                f"hold_Q02={d['q02']:+.3f} dB, far={d['far']:+.3f} dB, "
                f"n0_P95={d['l0_normal_p95']:+.2f} deg, flt_Q35={d['val_float_q35']:+.3f} dB"
            )
    return "\n".join(lines)


def code():
    files = [HERE / f for f in ("common6.py", "learn6.py", "deploy6.py", "score6.py", "run_fbr006.py")]
    return signature([plan4.code(), {x.name: p.normhash(x) for x in files}])


def protocol(materials, arms, loss_mode, codec, nl_reg, block_reg):
    return dict(
        experiment="FBR-006",
        code=code(),
        seed=SEED,
        materials=list(materials),
        arms=list(arms),
        loss_mode=loss_mode,
        codec=codec,
        nl_reg=float(nl_reg),
        block_reg=float(block_reg),
        layout=L.describe(),
        steps=9000,
        phases=[1024, 1024, 2048, 4904],
        batch=L.batch,
        weights=weights().tolist(),
        columns=p.COLS,
        stages=list(STAGES),
        pilot5=list(PILOT5),
    )
