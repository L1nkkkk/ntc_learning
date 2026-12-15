"""Rebuild EXP-013 report tables and figures without rerunning the simulation."""

from collections import defaultdict
import csv
import hashlib
import json
from math import isclose
from pathlib import Path
from statistics import median
import sys

import numpy as np

ROOT = Path(__file__).resolve().parent
DATA, OUT = ROOT / "data", ROOT / "analysis"
ASTC = "astc6x6"
MIB = 1 << 20


def read_inputs():
    manifest = json.loads((DATA / "manifest.json").read_text(encoding="utf-8"))
    for name, expected in manifest["sha256"].items():
        contents = (DATA / name).read_text(encoding="utf-8")
        if hashlib.sha256(contents.encode()).hexdigest() != expected:
            raise ValueError(f"Input checksum mismatch: {name}")
    datasets = {}
    for name, size in manifest["rows"].items():
        with (DATA / f"{name}.csv").open(encoding="utf-8", newline="") as f:
            datasets[name] = list(csv.DictReader(f))
        if len(datasets[name]) != size:
            raise ValueError(f"Row count mismatch: {name}")
    protocol = json.loads((DATA / "run.json").read_text(encoding="utf-8"))["protocol"]
    return protocol, datasets


def save(name, rows):
    with (OUT / f"{name}.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow({k: round(v, 6) if isinstance(v, float) else v for k, v in row.items()})
    print(name, len(rows))


def change(b, g):
    # Both 0/0 and nonzero/0 are undefined. Retain the signed byte difference.
    return 100 * (g / b - 1) if b else None


def compare(traffic, profiles):
    pairs = defaultdict(dict)
    for row in traffic:
        if row["height"] != "1080":
            continue
        side, fmt, scene, profile = int(row["side"]), row["format"], row["scene"], row["profile"]
        if fmt != ASTC and not (side == 4096 and scene == "ramp"):
            continue
        if side != 4096 and profile != "ref":
            continue
        pairs[side, fmt, scene, profile][row["arch"]] = row
    result = []
    for (side, fmt, scene, profile), pair in pairs.items():
        b, g = pair["B0"], pair["G2"]
        line = profiles[profile]["line"]
        row = dict(side=side, format=fmt, scene=scene, profile=profile)
        for key in ("payload_bytes", "bilinear", "group_blocks", "unique_blocks", "group_lines",
                    "warm_l1_miss", "warm_l2_miss", "cold_dram_read_bytes", "warm_dram_read_bytes"):
            left, right = int(b[key]), int(g[key])
            row[f"b0_{key}"], row[f"g2_{key}"] = left, right
            row[f"{key}_pct"] = change(left, right)
        for name, r in (("b0", b), ("g2", g)):
            row[name + "_blocks_per_group"] = int(r["group_blocks"]) / int(r["groups"])
            row[name + "_warm_l2_input_bytes"] = int(r["warm_l1_miss"]) * line
            row[name + "_warm_mib"] = int(r["warm_dram_read_bytes"]) / MIB
        row["delta_warm_mib"] = row["g2_warm_mib"] - row["b0_warm_mib"]
        result.append(row)
    return result


def axis_count(n, length, block, pixels):
    """Union of the two bilinear taps along one axis. Integer pixel-center arithmetic."""
    touched = set()
    for pixel in pixels:
        lo = ((2 * pixel + 1) * length - n) // (2 * n)
        touched.update(((lo + tap) % length) // block for tap in (0, 1))
    return len(touched)


def ramp_levels(pairs, formats):
    """Independent count for the 0..5 horizontal ramp, using rectangular support per mip.

    Each unit of LOD spans 384 columns. Pixel centers never land at an integer LOD.
    B0 has two separate resources at each physical level after the top one.
    """
    rows = []
    for pair in pairs:
        if pair["side"] != 4096 or pair["scene"] != "ramp" or pair["profile"] != "ref":
            continue
        fmt = pair["format"]
        bw, bh, _ = formats[fmt]
        levels = []
        for i in range(6):
            length = 4096 >> i
            y = axis_count(1080, length, bh, range(1080))
            level = dict(format=fmt, level=i, length=length)
            for arch, start, end, copies in (
                ("b0", i - 1, i + 1, 1 if i == 0 else 2),
                ("g2", (i // 2) * 2 - 1, (i // 2) * 2 + 2, 1),
            ):
                left, right = max(start, 0) * 384, min(end, 5) * 384
                x = axis_count(1920, length, bw, range(left, right))
                level[arch + "_columns_per_chain"] = right - left
                level[arch + "_chains"] = copies
                level[arch + "_unique_blocks"] = x * y * copies
            level["delta_blocks"] = level["g2_unique_blocks"] - level["b0_unique_blocks"]
            levels.append(level)
        for arch in ("b0", "g2"):
            key = arch + "_unique_blocks"
            if sum(level[key] for level in levels) != pair[key]:
                raise ValueError(f"Ramp support mismatch for {fmt}/{arch}")
        rows.extend(levels)
    return rows


def validation(rows):
    groups = defaultdict(list)
    for row in rows:
        key = row["profile"], row["variant"], row["split"]
        if key[0] != "ref" and key[1] != "G2":
            continue
        groups[key + ("all",)].append(row)
        if key[:2] == ("ref", "G2"):
            if key[2] == "family":
                groups[key + (row["held_out"],)].append(row)
            if key[2] == "format":
                uv = "random" if row["scene"] == "random_uv" else "continuous"
                groups[key + (uv,)].append(row)
    result = []
    for (profile, variant, split, subset), group in groups.items():
        out = dict(profile=profile, variant=variant, split=split, subset=subset, n=len(group))
        measured = [float(r["measured_pct"]) for r in group]
        out["measured_faster"] = sum(m < 0 for m in measured)
        for model in ("branch", "traffic"):
            predicted = [float(r[model + "_pct"]) for r in group]
            err = [abs(m - p) for m, p in zip(measured, predicted)]
            for r, e in zip(group, err):
                if not isclose(e, abs(float(r[model + "_error_pp"])), abs_tol=1e-9):
                    raise ValueError(f"Prediction error mismatch for {model}/{split}")
            out[model + "_mae_pp"] = sum(err) / len(group)
            out[model + "_p90_pp"] = float(np.quantile(err, .9))
            out[model + "_max_pp"] = max(err)
            out[model + "_sign_correct"] = sum(m * p > 0 for m, p in zip(measured, predicted))
            out[model + "_faster_correct"] = sum(m < 0 and p < 0 for m, p in zip(measured, predicted))
        result.append(out)
    return result


def proxies(rows):
    groups = defaultdict(list)
    for row in rows:
        if row["profile"] != "ref":
            continue
        uv = "random" if row["scene"] == "random_uv" else "continuous"
        groups[int(row["side"]), row["format"], row["variant"], uv].append(row)
    result = []
    for (side, fmt, variant, uv), group in groups.items():
        out = dict(side=side, format=fmt, variant=variant, uv=uv, n=len(group),
                   outside=sum(r["outside_range"] != "none" for r in group),
                   unmodeled_dram=sum(int(r["unmodeled_dram"]) for r in group),
                   extrapolated_size=sum(int(r["extrapolated_size"]) for r in group))
        # A support flag is a reason to withhold the numerical summary, not to drop rows.
        values = [float(r["proxy_vs_b0_pct"]) for r in group]
        usable = not (out["outside"] or out["unmodeled_dram"] or out["extrapolated_size"])
        for stat in (min, median, max):
            out["proxy_" + stat.__name__ + "_pct"] = stat(values) if usable else None
        result.append(out)
    return result


def figures(pairs, levels):
    # Reuse the local SVG writer and typography from the preceding report.
    sys.path.insert(0, str(ROOT.parent / "exp012"))
    from figures import Chart, FAST, INK, SLOW, SUB

    def signed_bar(chart, x0, y, dx, label):
        color = SLOW if dx > 0 else FAST
        chart.bar(x0, y - 10, x0 + dx, y + 10, color)
        chart.text(x0 + dx + (9 if dx > 0 else -9), y + 6, label, 17, color,
                   "start" if dx > 0 else "end", bold=True)

    chart = Chart("G2 在不同 LOD 下的外部读取变化", 523)
    chart.text(30, 75, "4096² 纹理   /   ASTC 6×6   /   1080p   /   参考缓存第二遍重放   /   相对 B0", 17, SUB)
    chart.text(30, 124, "访问模式", 17, SUB)
    chart.text(267, 124, "双线性次数", 17, SUB, "end")
    chart.text(590, 124, "模拟外部读取量", 17, SUB, "middle")
    chart.line(30, 141, 929, 141)
    chart.line(483, 141, 483, 457)
    labels = {"lod_0.5": "LOD 0.5", "lod_1.5": "LOD 1.5", "lod_2.5": "LOD 2.5",
              "ramp": "LOD 0 → 5", "tiled_50": "整组切换 50%", "mixed_50": "组内混合 50%",
              "random_uv": "随机 UV，LOD 0.5"}
    main = {r["scene"]: r for r in pairs
            if r["format"] == ASTC and r["side"] == 4096 and r["profile"] == "ref"}
    for i, (scene, label) in enumerate(labels.items()):
        row = main[scene]
        y = 168 + i * 45
        chart.text(30, y + 6, label, 17)
        bilinear = row["bilinear_pct"]
        chart.text(267, y + 6, f"{bilinear:+.1f}%" if bilinear else "0.0%", 17, INK, "end")
        delta = row["warm_dram_read_bytes_pct"]
        if delta is None:
            chart.text(496, y + 6, "两者均为 0 B", 17, SUB)
        else:
            signed_bar(chart, 483, y, delta * 3.14, f"{delta:+.1f}%")
    chart.line(30, 468, 929, 468)
    chart.text(30, 501, "横条表示外部读取量的变化。负值表示减少，正值表示增加。这里没有测量 ASTC 解码耗时。", 16, SUB)
    chart.save(OUT / "traffic.svg")

    chart = Chart("LOD 斜坡上，最高分辨率层多触及的块超过其余层的节省", 508)
    chart.text(30, 75, "ASTC 6×6   /   4096² → 1080p   /   各物理分辨率整屏去重，B0 的两条链分别计数", 17, SUB)
    chart.text(30, 123, "分辨率", 17, SUB)
    for x, label in ((205, "B0 块数"), (311, "G2 块数")):
        chart.text(x, 123, label, 17, SUB, "end")
    chart.text(636, 123, "不同块数之差（G2 − B0）", 17, SUB, "middle")
    chart.line(30, 141, 929, 141)
    chart.line(565, 141, 565, 459)
    selected = [r for r in levels if r["format"] == ASTC]
    total = {k: sum(r[k] for r in selected) for k in ("b0_unique_blocks", "g2_unique_blocks", "delta_blocks")}
    for i, row in enumerate(selected + [total]):
        is_sum = row is total
        y = 168 + i * 43 + 12 * is_sum
        if is_sum:
            chart.line(30, y - 29, 929, y - 29)
        chart.text(30, y + 6, "整屏合计" if is_sum else f"{row['length']}²", 17, bold=is_sum)
        for x, key in ((205, "b0_unique_blocks"), (311, "g2_unique_blocks")):
            chart.text(x, y + 6, f"{row[key]:,}", 17, INK, "end", bold=is_sum)
        delta = row["delta_blocks"]
        signed_bar(chart, 565, y, delta * .00285, f"{delta:+,}")
    chart.text(30, 486, "每个块只计一次。重复请求能否命中缓存，还取决于访问顺序、布局和缓存容量。", 16, SUB)
    chart.save(OUT / "levels.svg")


def main():
    protocol, inputs = read_inputs()
    pairs = compare(inputs["traffic"], protocol["profiles"])
    levels = ramp_levels(pairs, protocol["formats"])
    scores = validation(inputs["validation"])
    estimates = proxies(inputs["astc_proxy"])
    OUT.mkdir(exist_ok=True)
    save("traffic_pairs", pairs)
    save("ramp_levels", levels)
    save("validation_summary", scores)
    save("proxy_summary", estimates)
    figures(pairs, levels)


if __name__ == "__main__":
    main()
