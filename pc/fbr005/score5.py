"""One evaluation path for both learned layouts. No scores feed back into training."""
from functools import lru_cache

from common5 import (
    HERE, PC, BASE, ARMS, SEED, SHA, L, p, m, c, np, signature, read, require,
    endpoints5, unpack5, weights, width,
)
import plan4
import measures3 as measure

PRIOR = "2fe936361566b5426015d4a6115eb372564175142e1726966ab96907bbc1b1d5"
STAGES = ("float", "fp16", "u8", "direct", "selected", "refit")
SPLITS = ("val", "holdA", "holdB")
ABLATIONS = ("remove_near", "tie_projections", "main_only")


@lru_cache(None)
def history():
    old = read(PC / "fbr004/data/quality/manifest.json")
    require(old.pop("receipt") == PRIOR == signature(old), "FBR-004 quality manifest changed")
    require(old["code"] == plan4.code(), "unexpected FBR-004 dependencies")
    return old["spec"]


@lru_cache(None)
def code():
    files = [HERE / f for f in ("learn5.py", "common5.py", "deploy5.py", "score5.py", "pipeline5.py")]
    return signature([plan4.code(), {x.name: p.normhash(x) for x in files}])


def native_code():
    return signature([code(), p.normhash(HERE / "native5.py")])


def matrix():
    rows = ["material,slot,arm,seed,steps,batch,lod_targets,deployed_bytes"]
    for i, (name, slot) in enumerate(p.TARGETS.items()):
        for arm in order(i):
            rows.append(f"{name},{slot},{arm},{SEED},9000,4096,21,{L.chain+18*(width(arm)+1)}")
    return ("\n".join(rows) + "\n").encode()


def order(i):
    return ARMS if i % 2 == 0 else ARMS[::-1]


@lru_cache(None)
def protocol():
    uv = {key: plan4.eval_uv(key) for key in SPLITS}
    uv.update(pick=m.points(512, 53101), refit=p.pool("refit"), probe=m.points(64, 53501))
    p.prev.old.disjoint(uv)
    require(len(p.TARGETS) == 21 and p.normhash(HERE / "matrix.csv") == SHA(matrix()), "matrix")
    return dict(
        experiment="FBR-005", parent=BASE, prior=PRIOR, code=code(), matrix=SHA(matrix()),
        seed=SEED, arms=list(ARMS), materials=p.TARGETS, layout=L.describe(), steps=9000,
        phases=[1024, 1024, 2048, 4904], batch=L.batch, weights=weights().tolist(),
        train_lods=(np.arange(21) / 2).tolist(), eval_lods=(np.arange(81) / 8).tolist(),
        columns=p.COLS, stages=list(STAGES), frozen_diagnostics=list(ABLATIONS),
        uv={k: dict(count=len(v), sha=SHA(v.tobytes())) for k, v in uv.items()},
        candidate_count=5, refit_steps=128, refit_batch=4096, deploy="refit",
    )


def frozen_variants(g, w, uv):
    """Cancel contributions in one frozen decoder only. These are not new fits."""
    z = np.stack([m.sample(f, uv) for f in m.split(g, L)])
    r, b = w[:, :4], w[:, 4:8]
    lam = np.arange(11)
    low = z[np.maximum(lam, np.clip(lam + 1, 4, 6))]
    q = np.clip((3 - lam) / 2, 0, 1)[:, None, None]
    main = z @ r.T + w[:, 8]
    near = q * (low @ r.T)
    separate = low @ (b - r).T
    standard = endpoints5(g, w, uv, "ramp05")
    require(np.max(np.abs(main + near + separate - standard)) < 1e-10, "ramp decomposition")
    return dict(remove_near=standard - near, tie_projections=main + near, main_only=main)


def curves(phys, arm, grid, head, blobs, smoke, emit):
    """Score the frozen refit endpoint on two old holdouts. No winner chosen on either."""
    out = {}
    half = head.astype("<f2").astype(float)
    layouts = {k: unpack5(blobs[k], arm) for k in STAGES[-3:]}
    require(np.array_equal(layouts["direct"][1], half), "head rounding")
    require(blobs["selected"][:L.chain] == blobs["refit"][:L.chain], "refit changed texture")
    layouts.update(
        float=(grid, head), fp16=(grid, half),
        u8=((c.u8(grid).astype(float) - 127.5) / 256, half),
    )
    for key in SPLITS:
        uv = plan4.eval_uv(key, smoke)
        truth = measure.reference(phys, uv)
        stages = STAGES if key == "val" else ("refit",)
        table = {tag: measure.rows(endpoints5(*layouts[tag], uv, arm), truth) for tag in stages}
        if arm == "ramp05" and key == "val":
            for variant, pred in frozen_variants(*layouts["refit"], uv).items():
                table[variant] = measure.rows(pred, truth)
        out[key] = table
        emit(f"{arm} {key} {len(table)} curves x 81 LOD, {len(uv)} independent UV")
        del truth
    return out


def brief(rows):
    result = p.metrics.summarize(rows)
    result["q02"] = (result["i0"] + result["i1"]) / 2
    result["q25"] = (result["i2"] + result["i3"] + result["i4"]) / 3
    return result


def verify_curves(arm, data):
    require(set(data) == set(SPLITS), "missing UV pool")
    for split, values in data.items():
        expected = {"refit"}
        if split == "val":
            expected = set(STAGES)
            if arm == "ramp05":
                expected.update(ABLATIONS)
        require(set(values) == expected, "unexpected stage")
        for rows in values.values():
            brief(rows)
    if arm == "ramp05":
        x = data["val"]
        require(np.allclose(x["refit"][24:], x["remove_near"][24:], atol=1e-7, rtol=1e-7),
                "near-only ablation changed LOD >= 3")


def paired(records):
    """Pool both held-out UV sets by linear MSE for PSNR. Keep P95 separate by pool."""
    by_material = {}
    for name, item in records.items():
        by_arm = {}
        for arm in ARMS:
            curves = item["arms"][arm]["curves"]
            a, b = (np.array(curves[key]["refit"]) for key in SPLITS[1:])
            # Average pool-specific P95; never label this as P95 of all UVs.
            rows = (a + b) / 2
            rows[:, 0] = -10 * np.log10(np.maximum(rows[:, 1], 1e-12))
            rows[:, 3:] = np.sqrt((a[:, 3:] ** 2 + b[:, 3:] ** 2) / 2)
            s = brief(rows.tolist())
            by_arm[arm] = {k: s[k] for k in ("l0", "q02", "q25", "q35", "l5", "q56", "l6", "far", "last")}
            by_arm[arm].update(l0_normal_pool_p95_mean=float(rows[0, 2]),
                               l0_roughness_rmse=float(rows[0, 3]), l0_color_rmse=float(rows[0, 4]))
        delta = {k: v - by_arm["pure"][k] for k, v in by_arm["ramp05"].items()}
        by_material[name] = {**by_arm, "ramp_minus_pure": delta}
    means = {arm: p.metrics.mean_dict([r[arm] for r in by_material.values()])
             for arm in (*ARMS, "ramp_minus_pure")}
    return dict(by_material=by_material, equal_material_mean=means)
