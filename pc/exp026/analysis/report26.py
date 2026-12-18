"""Rebuild the EXP-026 quantitative report. Requires NumPy and the pinned JSONs only."""
import argparse
import csv
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
RECEIPT = "deaaf8dd505f6bb5b204205492d5d6b765d4c640e4f08a5cb8d78cd4627f3f72"
MATS = ("floor", "weave", "column", "crest")  # mask ID order, not JSON key order
STILLS = ("atrium", "weave", "fabric", "crest", "floor")
ROUTES = ("walk", "holdout")
BINS = ("0-1", "1-2", "2-3", "3-4", "4-5", "5-6", "6+")
B, G, X = "b0_full", "g2_full", "shift_xr2"
RGB = 3 * 255**2
J = np.arange(41)
INSIDE = J % 8 != 0
GROUPS = {"lod0": J == 0, "endpoints": ~INSIDE, "q35": INSIDE, "all41": J >= 0,
          "even_left21": INSIDE & (J//8 % 2 == 0), "odd_left14": INSIDE & (J//8 % 2 == 1),
          **{label: INSIDE & (J//8 == i) for i, label in enumerate(BINS[:5])}}


def archive(folder):
    def read(name, expected):
        body = (folder/name).read_bytes().replace(b"\r\n", b"\n")
        if sha256(body).hexdigest() != expected:
            raise ValueError("Wrong checksum for " + name)
        return json.loads(body)
    meta = read("manifest.json", RECEIPT)
    return meta["run"]["recipe"], read("raw.json", meta["raw"])


def db(x):
    with np.errstate(divide="ignore"):
        return -10*np.log10(x)


def write(folder, name, rows):
    rows = list(rows)
    def cell(v):
        if isinstance(v, (float, np.floating)):
            return format(v, ".10g") if np.isfinite(v) else ""
        return v
    with (folder/(name+".csv")).open("w", encoding="utf8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows({k: cell(v) for k, v in row.items()} for row in rows)
    print(name, len(rows))


def texture(p, raw, dest):
    metrics = ("psnr_channel", "psnr8", "mse_channel", "mse8", "normal_ang_mean",
               "normal_ang_p95", "normal_psnr", "albedo_linear_psnr", "roughness_psnr",
               "albedo_mse", "normal_mse", "roughness_mse", "metalness_mse", "ao_mse")
    pairs = [(i, name) for i in p["seeds"] for name in MATS]
    arms = p["arms"]
    # Dimensions are method, paired (seed, material), LOD, metric.
    v = np.array([[[[row[t] for t in metrics] for row in raw["rd"][f"{i}/{n}"]["arms"][a]["quality"]]
                   for i, n in pairs] for a in arms])
    uv, summary, stages, costs = [], [], [], []
    for ai, arm in enumerate(arms):
        for label, idx in GROUPS.items():
            values = v[ai][:, idx].mean(1)
            for (seed, mat), row in zip([*pairs, ("mean", "mean")], [*values, values.mean(0)], strict=True):
                uv.append(dict(arm=arm, seed=seed, material=mat, subset=label, **dict(zip(metrics, row))))
        q = v[ai][:, INSIDE, 0].mean(1)
        gain = q - v[arms.index(G)][:, INSIDE, 0].mean(1)
        b0 = q - v[arms.index(B)][:, INSIDE, 0].mean(1)
        model = raw["models"][f"0/floor/{arm}"]
        baseline = raw["models"][f"0/floor/{B}"]
        tag = raw["rd"]["0/floor"]["arms"][arm]
        summary.append(dict(arm=arm, grid=model["grid"], bc7=model["bc7"], tail=model["tail"], fp16=model["fp16"],
                            uniform=tag["uniform_bytes"], total=model["total"], bpp=8*model["total"]/p["side"]**2,
                            saving_vs_b0_pct=100*(1-model["total"]/baseline["total"]),
                            texture_saving_pct=100*(1-(model["total"]-model["fp16"]) /
                                                    (baseline["total"]-baseline["fp16"])),
                            lod0=v[ai, :, 0, 0].mean(), q35=q.mean(), q35_d_b0=b0.mean(),
                            q35_d_b0_seed0=b0[:4].mean(), q35_d_b0_seed1=b0[4:].mean(),
                            q35_d_g2=gain.mean(), q35_wins_vs_g2=(gain>0).sum(),
                            q35_d_g2_seed0=gain[:4].mean(), q35_d_g2_seed1=gain[4:].mean(),
                            psnr_of_pooled_mse=db(v[ai][:, INSIDE, 2].mean())))
        for i, n in pairs:
            k = f"{i}/{n}/{arm}"
            stat = raw["models"][k]["stats"]
            origin = stat["origin"]
            costs.append(dict(arm=arm, seed=i, material=n, float_origin=origin,
                              train_excluding_reuse_s=stat["train_s"] if k == origin else 0,
                              codec_and_probes_s=stat["codec_and_probes_s"],
                              **{t+"_s": stat["seconds"].get(t, 0.) for t in
                                 ("basis", "encode", "qat", "select", "focus", "refit")}))
            for stage, mse in stat["stage_mse"].items():
                curve = db(np.array(mse))
                stages.append(dict(arm=arm, seed=i, material=n, stage=stage,
                                   **{name:curve[ix].mean() for name, ix in GROUPS.items()}))
    write(dest, "uv", uv)
    write(dest, "models", summary)
    write(dest, "costs", costs)
    write(dest, "stages", stages)
    lod = v[:, :, :, 0].mean(1)
    write(dest, "lod", (dict(lod=i/8, **dict(zip(arms, lod[:, i]))) for i in J))
    return dict(zip(arms, lod))


def frame_data(raw, track, arms):
    pix = np.asarray(raw["pixels"][track], dtype=np.int64)
    rows = raw["errors"][track]
    sse = np.asarray([[f[a]["sse"] for a in arms] for f in rows], dtype=np.int64)
    if sse[:, :, 0].any():
        raise ValueError("Background changed")
    n = pix[:, 1:].sum(1)
    mse = sse.sum(-1) / RGB
    scores = {"target": mse/n[:, None], "full_frame": mse/pix.sum(1)[:, None]}
    if track in ROUTES:
        scores["temporal"] = np.asarray([[f[a]["temporal_sse"]/(RGB*f[a]["temporal_pixels"])
                                         for a in arms] for f in rows[1:]])
    return n/pix.sum(1), scores, pix[:, 1:], sse[:, :, 1:]


def pool(arms, group, counts, sse):
    """Each cell reports pooled RGB PSNR and signed contributions to whole-track differences."""
    n = counts.sum(0)
    e = sse.sum(0)
    b, g, x = [arms.index(a) for a in (B, G, X)]
    names, bins = np.repeat(MATS, 7), np.tile(BINS, 4)
    rows = [("all", "all", n>0)]
    rows += [("material", a, names==a) for a in MATS]
    rows += [("lod", t, bins==t) for t in BINS]
    rows += [("range", f"{lo}-{hi}", np.isin(bins, BINS[lo:hi])) for lo, hi in ((1, 3), (3, 5))]
    rows += [("cell", f"{m}/{t}", (names==m) & (bins==t)) for m in MATS for t in BINS]
    def share(a, c, idx):
        gap = e[a]-e[c]
        return 100*gap[idx].sum()/gap.sum() if gap.sum() else np.nan
    for kind, label, idx in rows:
        pixels = n[idx].sum()
        if not pixels:
            continue
        totals = e[:, idx].sum(1)
        yield dict(track=group, kind=kind, key=label, pixels=pixels, pixel_pct=100*pixels/n.sum(),
                   **dict(zip(arms, db(totals/(pixels*RGB)))),
                   **{a+"_sse": s for a, s in zip(arms, totals)},
                   x_vs_b0_extra_share_pct=share(x, b, idx), g2_vs_b0_extra_share_pct=share(g, b, idx),
                   savings_g2_to_x_share_pct=share(g, x, idx))


def screens(p, raw, dest):
    arms = p["modes"][1:]
    views, frames, pooled = [], [], []
    static = {"target": [], "full_frame": []}
    for label, tracks in [("stills", STILLS), *((t, [t]) for t in ROUTES)]:
        pixels, errors = [], []
        for t in tracks:
            coverage, scores, counts, sse = frame_data(raw, t, arms)
            pixels.append(counts)
            errors.append(sse)
            for scope, mse in scores.items():
                value = db(mse.mean(0))
                views.append(dict(track=t, scope=scope, samples=len(mse),
                                  target_pct=coverage.mean()*100 if scope!="temporal" else "",
                                  **dict(zip(arms, value))))
                if t in STILLS:
                    static[scope].append(value)
                else:
                    frames.extend(dict(track=t, frame=j, scope=scope, **dict(zip(arms, row)))
                                  for j, row in enumerate(db(mse), start=int(scope=="temporal")))
        pooled.extend(pool(arms, label, np.concatenate(pixels), np.concatenate(errors)))
    for scope, values in static.items():
        views.append(dict(track="stills_mean_db", scope=scope, samples=5, target_pct="",
                          **dict(zip(arms, np.mean(values, 0)))))
    write(dest, "views", views)
    write(dest, "frames", frames)
    write(dest, "pooled", pooled)
    return pooled


def paired(x, b, g):
    """All inputs in ms, with matching indices. Never subtract independent medians."""
    out = dict(n=x.size, p25_ms=np.quantile(x, .25), median_ms=np.median(x),
               p75_ms=np.quantile(x, .75), mean_ms=x.mean())
    for name, base in (("b0", b), ("g2", g)):
        delta = (x-base)*1000
        out.update({name+"_paired_us":np.median(delta), name+"_paired_pct":np.median(100*(x/base-1)),
                    name+"_wins":np.sum(delta<0), name+"_min_us":delta.min(), name+"_max_us":delta.max()})
    return out


def timing(p, raw, dest):
    patterns = p["bench"]["patterns"]
    programs = sorted(raw["rd"]["0/column"]["arms"])
    rd = {tag:np.full((len(patterns), len(MATS), p["bench"]["rounds"]), np.nan) for tag in programs}
    for i, mat in enumerate(MATS):
        for c, k, tag, ns in raw["rd"]["0/"+mat]["timings"]:
            rd[tag][k-1, i, c] = ns/1e6
    if not all((arr>0).all() for arr in rd.values()):
        raise ValueError("Missing RD timestamps")
    rows = []
    for j, label in enumerate(patterns):
        for a in programs:
            base = a.removesuffix("_math").removesuffix("_fetch")
            part = a[len(base)+1:] or "full"
            suffix = a[len(base):]
            rows.append(dict(pattern=label, arm=base, path=part,
                             **paired(rd[a][j], rd[B+suffix][j], rd[G+suffix][j])))
    write(dest, "compute", rows)
    write(dest, "programs", (dict(program=a, uniform_bytes=v["uniform_bytes"], **v["static"],
                                  max_abs_error=max(raw["rd"]["0/"+n]["arms"][a].get("max_vs_model", 0)
                                                    for n in MATS) if "max_vs_model" in v else "")
                             for a, v in raw["rd"]["0/column"]["arms"].items()))
    rounds, results = [], []
    for track in ROUTES:
        samples = sorted(raw["viewport"], key=lambda x:x["cycle"])
        methods = p["viewport"]["arms"]
        times = {a:np.array([row["tracks"][track]["times"] for row in samples if row["mode"]==a])
                 for a in methods}
        for i, key in enumerate(("wall", "gpu", "cpu")):
            for agg, func in (("p50", np.median), ("mean", np.mean),
                              ("p95", lambda t: np.quantile(t, .95)), ("p99", lambda t: np.quantile(t, .99))):
                per = {a:np.array([func(run[:, i]) for run in times[a]]) for a in methods}
                for a in methods:
                    results.append(dict(track=track, timer=key, per_run=agg, arm=a,
                                        **paired(per[a], per[B], per[G])))
                if key=="gpu":
                    rounds.extend(dict(track=track, cycle=j, per_run=agg, **{a:per[a][j] for a in methods})
                                  for j in range(p["viewport"]["rounds"]))
    write(dest, "viewport", results)
    write(dest, "gpu_rounds", rounds)


def plot(dest, curves, pooled):
    """Align UV curves with the share of actual pixels in each logical LOD bin."""
    out = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1060 602" width="1060" height="602">',
           '<title>EXP-026　相对完整 B0 的画质差和两条路线的目标像素分布</title>',
           '<rect width="1060" height="602" fill="#f9fbfc"/>',
           '<g font-family="Noto Sans CJK SC, Microsoft YaHei, sans-serif" fill="#19354a">']
    def text(x, y, s, size=16, color="#19354a", weight=400, anchor="start"):
        out.append(f'<text x="{x}" y="{y}" font-size="{size}" fill="{color}" '
                   f'font-weight="{weight}" text-anchor="{anchor}">{s}</text>')
    def line(x, y, u, v, color, w=1):
        out.append(f'<path d="M{x},{y} L{u},{v}" stroke="{color}" stroke-width="{w}"/>')
    def x(i):
        return 90+i*184
    def y(v):
        return 148-57*v
    text(32, 40, "Shift XR2 在 LOD 4 附近超过 B0，在像素集中的 LOD 1 到 3 仍落后", 24, weight=700)
    text(34, 73, "相对 B0 1024 的九通道 PSNR 差值  ·  dB", 16)
    out.append('<rect x="274" y="85" width="368" height="244" fill="#e9eff4"/>')
    for j in range(6):
        line(x(j), 85, x(j), 329, "#d8e0e5")
        text(x(j), 354, str(j), anchor="middle")
    text(34, 354, "LOD", 15)
    for z in range(-3, 2):
        line(x(0), y(z), x(5), y(z), "#52687a" if z==0 else "#d8e0e5", 1.4 if z==0 else 1)
        text(73, y(z)+6, f"{z:+d}" if z else "0", anchor="end")
    for tag, label, color, pos in [(G, "G2", "#627c9b", 493), ("shift952", "Shift XR2 952", "#bf580c", 610),
                                   (X, "Shift XR2 1024", "#008078", 815)]:
        delta = curves[tag]-curves[B]
        line(pos, 67, pos+29, 67, color, 4)
        text(pos+38, 73, label, 16, color, 600)
        points = " ".join(f"{x(j/8):.1f},{y(v):.2f}" for j, v in enumerate(delta))
        dash = ' stroke-dasharray="7 4"' if tag=="shift952" else ""
        out.append(f'<polyline fill="none" points="{points}" stroke="{color}" stroke-width="3.2"{dash}/>')
        for j in range(6):
            out.append(f'<circle cx="{x(j)}" cy="{y(delta[8*j]):.2f}" r="4" fill="{color}"/>')
    text(34, 398, "各 LOD 区间占全部目标像素的比例", 17, weight=600)
    for track, name, color, off in [("walk","漫游","#386a9a",-32), ("holdout","留出","#008078",32)]:
        pos = 800 if track=="walk" else 908
        line(pos, 392, pos+23, 392, color, 8)
        text(pos+32, 398, name, 16, color, 600)
        for j in range(5):
            pct = next(r["pixel_pct"] for r in pooled
                       if r["track"]==track and r["kind"]=="lod" and r["key"]==BINS[j])
            xx = x(j+.5)+off
            top = 539-pct*2.22
            out.append(f'<rect x="{xx-26}" y="{top:.2f}" width="52" height="{539-top:.2f}" fill="{color}"/>')
            text(xx, round(top-7), f"{pct:.1f}%", 15, color, 600, "middle")
    line(90, 539, 1010, 539, "#a0b0bc")
    for j in range(5):
        text(x(j+.5), 561, f"{j} → {j+1}", 15, anchor="middle")
    text(33, 589, "上图等权平均四种材质、两个种子。下图按目标像素计数，含左端点，未展示 LOD ≥ 5 的区间。",
         14, "#52687a")
    out.append("</g></svg>")
    (dest/"lod.svg").write_text("\n".join(out)+"\n", encoding="utf8")


def build(data, dest):
    p, raw = archive(data)
    dest.mkdir(exist_ok=True, parents=True)
    curves = texture(p, raw, dest)
    pooled = screens(p, raw, dest)
    timing(p, raw, dest)
    plot(dest, curves, pooled)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=HERE.parent/"data")
    parser.add_argument("--out", type=Path, default=HERE)
    opts = parser.parse_args()
    build(opts.data, opts.out)
