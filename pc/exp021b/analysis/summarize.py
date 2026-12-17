"""Recompute the EXP-021B4 tables and offline viewer with Python 3.10+, no GPU."""
import argparse
import csv
import hashlib
import json
import math
import statistics as st
from pathlib import Path

HERE = Path(__file__).resolve().parent
EXP = HERE.parent
RECEIPT = "b64b340511ba4a7c6ff475305f9d970bb37c67e04c8a4f0acf48e0aa9c713128"
TRACKS = ("pan", "pull", "ground", "glint")
TIMED = ("stock", "B0", "G2")
PAIRS = (
    ("256", "B0_226", "G2_256"),
    ("256", "B0_256", "G2_256"),
    ("256", "B0_197", "G2_224"),
    ("256", "B0_256", "G2_224"),
    ("native", "B0", "G2"),
)


def digest(obj):
    canonical = json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256((canonical + "\n").encode()).hexdigest()


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def read_archive():
    """Pin the four data receipts. Use replay/run_b4.py verify for the source check."""
    parent = None
    data = {}
    for stage in ("b1", "b2", "b3", "b4"):
        folder = EXP / "data" / stage
        manifest = json.loads((folder / "manifest.json").read_bytes())
        data[stage] = json.loads((folder / "raw.json").read_bytes())
        require(manifest["parent"] == parent and manifest["raw"] == digest(data[stage]), stage)
        parent = digest(manifest)
    require(parent == RECEIPT, "Unexpected replay receipt")
    return data


def db(mse):
    return -10 * math.log10(max(mse, 1e-12))


def quality(row, ref, weights):
    frames = row["frames"]
    mse = [f["target_mse"] for f in frames]
    require(len(mse) == len(ref) == len(weights) == 120 and min(weights) > 0, "Coverage")
    require([f["reference"] for f in frames] == [f["sha256"] for f in ref], "Reference")
    shift = [f["target_rgb_mean_u8"] - g["target_rgb_mean_u8"] for f, g in zip(frames, ref)]
    # A single scalar per frame, over all target pixels AND all RGB channels.
    dc = st.mean((v / 255) ** 2 for v in shift)
    avg = st.mean(mse)
    require(0 <= dc <= avg + 1e-12, "Impossible mean error")
    return dict(target_mse=avg, target_db=db(avg), pixel_weighted_db=db(sum(e * w for e, w in zip(mse, weights)) / sum(weights)),
                full_db=db(st.mean(f["mse"] for f in frames)), jod=row["jod"],
                identical=sum(f["sha256"] == f["reference"] for f in frames),
                duplicates=row["duplicate_neighbors"], shift_u8=st.mean(shift),
                dc_pct=100 * dc / avg if avg else None, centered_db=db(avg - dc))


def clips_table(clips):
    rows, coverage = {}, []
    names = [x["name"] for x in json.loads((EXP / "materials.json").read_bytes())]
    for key, clip in clips.items():
        cov = clip["coverage"]
        weights = [sum(x["material_pixels"][1:]) for x in cov]
        pixels = sum(weights)
        bins = [sum(b) for b in zip(*(x["lod_bins"] for x in cov))]
        require(sum(bins) == pixels, "Mask bins")
        def pct(n):
            return 100 * n / pixels

        coverage.append(dict(clip=key, screen_pct=pixels * 100 / (len(cov) * 2560 * 1440),
                             bin0_pct=pct(bins[0]), bins1_3_pct=pct(bins[1] + bins[3]),
                             bin2_up_pct=pct(sum(bins[2:])), above5_pct=pct(sum(x["above5"] for x in cov)),
                             **{n + "_pct": pct(sum(x["material_pixels"][j] for x in cov))
                                for j, n in enumerate(names, 1)}))
        for arm, r in clip["arms"].items():
            base = r["against"]
            if arm == base:
                continue
            ref = clip["arms"][base]["frames"]
            rows[key, arm] = dict(clip=key, arm=arm, against=base, **quality(r, ref, weights))
    return rows, coverage


def pair_table(clips, rows, costs):
    pairs, summary, curves = [], [], []
    for tier, a, b in PAIRS:
        main = []
        # AF4 is an extra filter control on ground, never a fifth independent view.
        for scene in [*(f"{k}-af1" for k in TRACKS), "ground-af4"]:
            key = tier + "-" + scene
            base, test = rows[key, a], rows[key, b]
            arms = clips[key]["arms"]
            require(base["against"] == test["against"] == "reference", "Incompatible references")
            delta = [db(g["target_mse"]) - db(f["target_mse"])
                     for f, g in zip(arms[a]["frames"], arms[b]["frames"])]
            rec = dict(clip=key, base=a, test=b, wins=sum(x > 0 for x in delta),
                       **{"delta_" + k: test[k] - base[k]
                          for k in ("target_db", "pixel_weighted_db", "full_db", "jod")})
            pairs.append(rec)
            curves.append(dict(**rec, frames=delta))
            if scene.endswith("af1"):
                main.append(rec)
        pooled = [db(st.mean(rows[r["clip"], arm]["target_mse"] for r in main)) for arm in (a, b)]
        summary.append(dict(tier=tier, base=a, test=b, payload_pct=100 * (costs[b] / costs[a] - 1),
                            wins=sum(r["wins"] for r in main), pooled_delta_db=pooled[1] - pooled[0],
                            **{k: st.mean(r[k] for r in main) for k in main[0] if k.startswith("delta_")}))
    return pairs, summary, curves


def timing_table(timings):
    """Take percentiles inside each 300-frame process/track before pairing rounds."""
    rounds = range(12)
    by_key = {(t["round"], t["arm"]): t["info"] for t in timings}
    require(len(by_key) == len(timings) == 36, "Timing runs")
    rows, distribution = [], {}
    for k in TRACKS:
        blocks = {idx: info["tracks"][k] for idx, info in by_key.items()}
        require(len({b["view_hash"] for b in blocks.values()}) == 1, "Timing camera")
        require(all(len(b["times"]) == b["effective_count"] == 300 for b in blocks.values()), "Frames")
        for col, clock in enumerate(("wall", "gpu", "cpu")):
            stats = {idx: st.quantiles([t[col] for t in b["times"]], n=100, method="inclusive")
                     for idx, b in blocks.items()}
            for p in (50, 95, 99):
                per_arm = {a: [stats[i, a][p-1] for i in rounds] for a in TIMED}
                base, test = per_arm["B0"], per_arm["G2"]
                diff = [y - x for x, y in zip(base, test)]
                q1, med, q3 = st.quantiles(diff, n=4, method="inclusive")
                rows.append(dict(track=k, clock=clock, percentile=p,
                                 **{a + "_ms": st.median(v) for a, v in per_arm.items()},
                                 q1_delta_ms=q1, median_delta_ms=med, q3_delta_ms=q3,
                                 median_delta_pct=st.median(100 * d / x for d, x in zip(diff, base)),
                                 slower=sum(d > 0 for d in diff)))
                if clock == "gpu" and p == 50:
                    distribution[k] = diff
    return rows, distribution


def imported_bytes(descriptor):
    w, h, levels, fmt = descriptor
    # Godot 4.7.2 RenderingDevice.DataFormat BC1 (130) and BC5 (140).
    block = {130: 8, 140: 16}[fmt]
    return sum(((max(1, w >> i) + 3) // 4) * ((max(1, h >> i) + 3) // 4) * block
               for i in range(levels))


def accounting(data, clips):
    models = {r["model"]["id"]: r["model"] for stage in ("b2", "b3") for r in data[stage]["models"]}
    rows, costs = [], {}
    for arm in [*TIMED, "B0_256", "G2_256", "B0_226", "G2_224", "B0_197"]:
        tier = "native" if arm in TIMED else "256"
        info = clips[tier + "-pan-af1"]["arms"][arm]["info"]
        mats = info["materials"]
        selected = [] if arm == "stock" else [models[info["ids"][k]] for k in mats]
        for model in selected:
            require(model["stage"] == ("b3" if tier == "native" else "b2"), "Wrong stage")
            require(model["bc7"] == sum(v["size"] for v in model["levels"]), "BC7 bytes")
        counters = {}
        for k in ("texture_bytes", "video_bytes"):
            samples = [t["info"][k] for t in data["b4"]["timings"] if t["arm"] == arm]
            if arm in TIMED:
                require(len(samples) == 12 and len(set(samples)) == 1, "Non-constant counter")
            counters[k] = samples[0] if samples else None
        raw = sum(imported_bytes(d) for m in mats.values() for d in m["stock"]) if arm == "stock" else 0
        parts = {k: sum(m[k] for m in selected) for k in ("bc7", "fp16", "tail")}
        costs[arm] = raw + sum(parts.values())
        rows.append(dict(tier=tier, arm=arm, stock_blocks=raw, **parts, total=costs[arm],
                         neural_uniform_bytes=sum(m.get("uniform_bytes", 0) for m in mats.values()),
                         **counters))
    return rows, costs


def analyze():
    data = read_archive()
    clips = {c["key"]: c for c in data["b4"]["clips"]}
    memory, costs = accounting(data, clips)
    quality_rows, coverage = clips_table(clips)
    pairs, summary, curves = pair_table(clips, quality_rows, costs)
    timing, rounds = timing_table(data["b4"]["timings"])
    tables = dict(quality=list(quality_rows.values()), coverage=coverage, pairs=pairs,
                  summary=summary, timing=timing, memory=memory)
    return tables, dict(**tables, curves=curves, rounds=rounds)


def main():
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("--out", type=Path, default=HERE, help="Folder for six CSVs")
    args.add_argument("--html", type=Path, help="Optional offline report")
    opts = args.parse_args()
    tables, view = analyze()
    opts.out.mkdir(parents=True, exist_ok=True)
    for name, rows in tables.items():
        with (opts.out / (name + ".csv")).open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
            writer.writeheader()
            for r in rows:
                writer.writerow({k: f"{v:.6f}" if isinstance(v, float) else v for k, v in r.items()})
        print(name, len(rows))
    if opts.html:
        template = (HERE / "viewer.html").read_text("utf8")
        content = json.dumps(view, separators=(",", ":"), allow_nan=False).replace("<", r"\u003c")
        opts.html.parent.mkdir(parents=True, exist_ok=True)
        opts.html.write_text(template.replace("/*DATA*/null", content), encoding="utf8")
        print(opts.html)


if __name__ == "__main__":
    main()
