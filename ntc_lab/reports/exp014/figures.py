"""Static scientific figures using the same SVG writer as EXP-012 and EXP-013."""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from exp012.figures import Chart, FAST, SLOW, INK, SUB, GRID, RGBA, BC7


def timings(path, work):
    chart = Chart("D1 相对双纹理 B0 的完整解码耗时变化", 526)
    chart.text(30, 75, "4096² 合成纹理  /  1080p  /  RTX 5060 Ti  /  每个条件 12 轮同轮配对", 17, SUB)
    chart.text(30, 125, "场景", 16, SUB)
    chart.text(151, 125, "格式", 16, SUB)
    chart.text(806, 125, "中位数", 16, SUB, "end")
    chart.text(927, 125, "D1 更快", 16, SUB, "end")
    chart.line(30, 143, 930, 143)

    def x(value):
        return 245 + (value + 70)*5.18

    for tick in (-60, -40, -20, 0, 20):
        chart.text(x(tick), 125, f"{tick:+d}%" if tick else "0", 15, SUB, "middle")
        chart.line(x(tick), 144, x(tick), 442, SUB if tick == 0 else GRID, 1.5 if tick == 0 else 1)
    rows = work.query("side == 4096 and height == 1080 and mode == 'full'").set_index(["scene", "format"])
    for i, (scene, label) in enumerate([("ramp", "LOD 0 → 5"), ("lod_1.5", "LOD 1.5"), ("lod_0.5", "LOD 0.5")]):
        top = 174 + 99*i
        chart.text(30, top+26, label, 18, bold=True)
        for j, (fmt, name) in enumerate([("bc7_reencoded", "BC7"), ("rgba8", "RGBA8")]):
            row = rows.loc[scene, fmt]
            y = top + 41*j
            d = row.D1_vs_B0_pct
            color = FAST if d < 0 else SLOW
            lo, hi = x(row.D1_vs_B0_q25_pct), x(row.D1_vs_B0_q75_pct)
            chart.text(151, y+6, name, 17, INK)
            chart.line(lo, y, hi, y, SUB, 3)
            for end in (lo, hi):
                chart.line(end, y-6, end, y+6, SUB, 1.7)
            chart.lines.append(f'<circle cx="{x(d):.2f}" cy="{y}" r="7" fill="{color}"/>')
            chart.text(806, y+6, f"{d:+.1f}%", 18, color, "end", True)
            chart.text(927, y+6, f"{int(row.D1_vs_B0_wins)} / {int(row.n)}", 17, INK, "end")
        chart.line(30, top+69, 930, top+69)
    chart.text(30, 477, "圆点为配对耗时变化的中位数，线段为第 25 至 75 百分位。负值表示 D1 更快。", 16, SUB)
    chart.text(30, 504, "同一台显卡、同一次采集的波动范围，不能用作跨设备置信区间。", 16, SUB)
    chart.save(path)


def quality(path, lod):
    chart = Chart("BC7 各 LOD 的 PSNR 与 B0 相差多少", 512)
    chart.text(30, 75, "256² 真实材质  /  三个材质等权  /  41 个 LOD  /  越接近 0 dB，越接近 B0", 17, SUB)
    series = [("G2_beta", "G2 + β", RGBA), ("D1_bias", "D1 + 逐级偏置", BC7), ("D1", "D1", SUB)]
    for (key, label, color), pos in zip(series, (92, 312, 593)):
        chart.line(pos, 114, pos+32, 114, color, 4)
        chart.text(pos+43, 120, label, 18, color, bold=True)

    def x(t):
        return 93 + t * 164

    def y(d):
        return 153 - d * 77

    for value in [0, -1, -2, -3]:
        chart.text(73, y(value)+6, f"{value} dB", 16, SUB, "end")
        chart.line(x(0), y(value), x(5), y(value), SUB if value == 0 else GRID)
    for i in range(6):
        chart.line(x(i), y(0), x(i), 429)
        chart.text(x(i), 450, f"LOD {i}", 17, INK, "middle")
    for key, label, color in reversed(series):
        values = lod[key] - lod.B0
        coords = " ".join(f"{x(t):.2f},{y(d):.2f}" for t, d in values.items())
        chart.lines.append(f'<polyline points="{coords}" fill="none" stroke="{color}" '
                           'stroke-width="3.2" stroke-linejoin="round"/>')
        for i in range(6):
            chart.lines.append(f'<circle cx="{x(i)}" cy="{y(values.loc[i]):.2f}" r="4.8" fill="{color}"/>')
    chart.line(30, 467, 930, 467)
    chart.text(30, 494, "逐级偏置提高了 D1 的近景画质。与 G2 + β 相比，优势集中在 LOD 0 和 2 附近。", 16, SUB)
    chart.save(path)


def draw(out, work, lod):
    timings(out / "timing.svg", work)
    quality(out / "quality.svg", lod)
