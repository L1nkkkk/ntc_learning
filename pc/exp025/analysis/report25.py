"""Rebuild EXP-025 tables from the two pinned JSON files, without loading models or PNGs."""
import argparse
import csv
from hashlib import sha256
import json
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
RECEIPT = "3d3c30597542e6013e26f9256f804590e848cc91c0589ad398a34f8c0481d567"
MATERIALS = ("floor", "weave", "column", "crest")
BINS = ("0-1", "1-2", "2-3", "3-4", "4-5", "5-6", "6+")
STILLS = ("atrium", "weave", "fabric", "crest", "floor")
METHODS = ("bc7", "b0_full", "g2_full", "b0_matched")
CHANNELS = 3 * 255**2


def read_archive(path):
    def load(name, receipt):
        blob = (path / name).read_bytes().replace(b"\r\n", b"\n")
        if sha256(blob).hexdigest() != receipt:
            raise ValueError(f"Unexpected {name} hash, expected {receipt}")
        return json.loads(blob)

    meta = load("manifest.json", RECEIPT)
    return load("raw.json", meta["raw"])


def db(mse):
    # Zero SSE is an exact match. No synthetic finite PSNR for exact matches.
    with np.errstate(divide="ignore"):
        return -10 * np.log10(mse)


def scores(values):
    _, full, g2, match = values
    return dict(zip(METHODS, values, strict=True),
                g2_minus_full=g2-full if np.isfinite(g2) or np.isfinite(full) else "",
                g2_minus_matched=g2-match if np.isfinite(g2) or np.isfinite(match) else "")


def frames(raw, track):
    counts = np.array(raw["pixels"][track], dtype=np.int64)
    records = raw["errors"][track]
    sse = np.array([[r[a]["sse"] for a in METHODS] for r in records], dtype=np.int64)
    if np.any(sse[:, :, 0]):
        raise ValueError("Nonzero background error")
    n = counts[:, 1:].sum(axis=1)
    total = counts.sum(axis=1)
    error = sse.sum(axis=-1) / CHANNELS
    mse = dict(target=error / n[:, None], full_frame=error / total[:, None])
    if track == "walk":
        # There are 59 adjacent pairs, no implicit zero for frame 0.
        mse["temporal"] = np.array([
            [r[a]["temporal_sse"] / (CHANNELS * r[a]["temporal_pixels"]) for a in METHODS]
            for r in records[1:]
        ])
    return n/total, mse, counts[:, 1:], sse[:, :, 1:]


def views(raw):
    summary, walk = [], []
    static = {"target": [], "full_frame": []}
    for k in (*STILLS, "walk"):
        coverage, metrics, _, _ = frames(raw, k)
        for scope, mse in metrics.items():
            # One PSNR per track, from equal-frame normalized MSE.
            value = db(mse.mean(0))
            summary.append(dict(track=k, scope=scope, count=len(mse),
                                target_pct=100*coverage.mean() if scope != "temporal" else "",
                                **scores(value)))
            if k in STILLS:
                static[scope].append(value)
            else:
                for j, row in enumerate(db(mse), start=int(scope == "temporal")):
                    walk.append(dict(frame=j, scope=scope, **scores(row)))
    for scope, rows in static.items():
        summary.append(dict(track="five_stills_mean_db", scope=scope, count=len(rows),
                            target_pct="", **scores(np.mean(rows, axis=0))))
    return summary, walk


def breakdown(raw, group, tracks):
    # Pool *pixels*, not per-camera dB. Each contribution is signed.
    packed = [frames(raw, k) for k in tracks]
    pixels = np.concatenate([p[2] for p in packed]).sum(0)
    sse = np.concatenate([p[3] for p in packed]).sum(0)
    mat = np.repeat(MATERIALS, len(BINS))
    lod = np.tile(BINS, len(MATERIALS))
    subsets = [("all", "all", pixels > 0)]
    subsets.extend(("material", m, mat == m) for m in MATERIALS)
    subsets.extend(("lod", b, lod == b) for b in BINS)
    subsets.extend(("without", m, mat != m) for m in MATERIALS)
    subsets.extend(("material_lod", m+"/"+b, (mat == m) & (lod == b))
                   for m in MATERIALS for b in BINS)
    extra = sse[2] - sse[1]
    saved = sse[3] - sse[2]
    for kind, key, ix in subsets:
        n = pixels[ix].sum()
        if not n:
            continue
        errors = sse[:, ix].sum(1)
        yield dict(group=group, kind=kind, key=key, pixels=n,
                   pixel_pct=100*n/pixels.sum(), **scores(db(errors / (n * CHANNELS))),
                   **{a+"_sse": s for a, s in zip(METHODS, errors, strict=True)},
                   saved_vs_matched_pct=100*saved[ix].sum()/saved.sum() if saved.sum() else "",
                   extra_vs_full_pct=100*extra[ix].sum()/extra.sum() if extra.sum() else "")


def uv_scores(raw):
    j = np.arange(41)
    interior = j % 8 != 0
    axes = {"lod0": j == 0, "endpoints": ~interior, "q35": interior,
            "within21": interior & (j//8 % 2 == 0),
            "across14": interior & (j//8 % 2 == 1)}
    axes.update({b: interior & (j//8 == k) for k, b in enumerate(BINS[:5])})
    metrics = ("psnr_channel", "psnr8", "mse_channel", "mse8", "albedo_linear_psnr",
               "normal_ang_mean", "normal_ang_p95", "normal_psnr", "roughness_psnr",
               "roughness_mse", "metalness_psnr")
    for a in METHODS[1:]:
        rows = [raw["models"][m+"/"+a]["quality"] for m in MATERIALS]
        data = np.array([[[r[k] for k in metrics] for r in material] for material in rows])
        for axis, ix in axes.items():
            values = data[:, ix].mean(1)
            for m, val in zip((*MATERIALS, "mean"), [*values, values.mean(0)], strict=True):
                yield dict(material=m, method=a, lod_set=axis, n_lod=ix.sum(),
                           **dict(zip(metrics, val, strict=True)))


def lod_curve(raw):
    for j in range(41):
        means = {a: np.mean([raw["models"][m+"/"+a]["quality"][j]["psnr_channel"]
                             for m in MATERIALS]) for a in METHODS[1:]}
        yield dict(lod=j/8, **means, g2_minus_full=means["g2_full"]-means["b0_full"],
                   g2_minus_matched=means["g2_full"]-means["b0_matched"])


def svg(rows):
    # Display the paired differences at each sampled LOD, without smoothing.
    out = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 940 456" width="940" height="456">',
           '<title>EXP-025 · 四材质等权的逐 LOD 差值</title>',
           '<rect width="940" height="456" fill="#f8fafc" rx="14"/>',
           '<g font-family="system-ui, Microsoft YaHei, sans-serif" font-size="15" fill="#263a4a">',
           '<text x="30" y="40" font-size="23" font-weight="bold">单链 G2 相对两种双链的 PSNR 差值</text>',
           '<text x="30" y="67" fill="#516375">Sponza　/　四材质等权　/　每 1⁄8 LOD 取一点　/　九通道 UV 评测</text>']
    for level in range(-3, 4):
        y = 242-44*level
        color = "#64748b" if level == 0 else "#dce4ec"
        out.append(f'<path d="M77 {y}h810" stroke="{color}"/>')
        out.append(f'<text x="64" y="{y+5}" text-anchor="end">{f"{level:+d}" if level else "0"}</text>')
    for tick in range(6):
        x = 77+162*tick
        out.append(f'<path d="M{x} 95v297" stroke="#dce4ec"/>')
        out.append(f'<text x="{x}" y="412" text-anchor="middle">{tick}</text>')
    for ref, key, color, x in [("B0 913", "g2_minus_matched", "#047869", 602),
                               ("B0 1024", "g2_minus_full", "#b04319", 754)]:
        out.append(f'<text x="{x}" y="54" fill="{color}" font-weight="bold">G2 − {ref}</text>')
        pts = [(77+162*r["lod"], 242-44*r[key]) for r in rows]
        line = " ".join(f"{x:g},{y:.2f}" for x, y in pts)
        out.append(f'<polyline points="{line}" stroke="{color}" stroke-width="3" fill="none"/>')
        for x, y in pts:
            out.append(f'<circle cx="{x:g}" cy="{y:.2f}" r="2.7" fill="{color}"/>')
    out.extend(['<text x="30" y="93">dB</text>',
                '<text x="482" y="441" text-anchor="middle">源 LOD</text>', '</g></svg>'])
    return "\n".join(out)+"\n"


def costs(raw):
    for m in MATERIALS:
        control = raw["controls"][m]
        for a in ("reference", *METHODS):
            row = dict(material=m, method=a)
            if a in ("reference", "bc7"):
                size = sum(l["size"] for l in control[a])
                yield dict(**row, total=size, bpp=size*8/1024**2, fp16_head=0, tail=0,
                           train_s="", codec_s="", max_mae="", max_p99="")
                continue
            item = raw["models"][m+"/"+a]
            model, q = item["model"], item["quality"]
            size = sum(l["size"] for l in model["levels"]) + model["fp16"]
            tail = sum(l["size"] for l in control["tail"])
            if size+tail != model["total"] or tail != model["tail"]:
                raise ValueError("Deployment layout mismatch")
            yield dict(**row, total=size+tail, bpp=(size+tail)*8/1024**2,
                       fp16_head=model["fp16"], tail=tail, train_s=model["stats"]["train_s"],
                       codec_s=model["stats"]["codec_s"], max_mae=max(r["mae"] for r in q),
                       max_p99=max(r["p99"] for r in q))


def write_csv(path, rows):
    with path.open("w", encoding="utf8", newline="") as f:
        out = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        out.writeheader()
        for row in rows:
            out.writerow({k: format(v, ".10g") if isinstance(v, (float, np.floating)) else v
                          for k, v in row.items()})
    print(f"{path.name}   {len(rows)} rows")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=HERE)
    folder = parser.parse_args().out
    folder.mkdir(parents=True, exist_ok=True)
    raw = read_archive(HERE.parent/"data")
    summary, walk = views(raw)
    write_csv(folder/"views.csv", summary)
    write_csv(folder/"walk.csv", walk)
    write_csv(folder/"pooled.csv", [*breakdown(raw, "stills", STILLS),
                                    *breakdown(raw, "walk", ["walk"])])
    write_csv(folder/"uv.csv", list(uv_scores(raw)))
    write_csv(folder/"costs.csv", list(costs(raw)))
    curve = list(lod_curve(raw))
    write_csv(folder/"lod.csv", curve)
    (folder/"lod.svg").write_bytes(svg(curve).encode("utf-8"))


if __name__ == "__main__":
    main()
