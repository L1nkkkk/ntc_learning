"""Static figures for the PC report. Reuse the repository's UTF-8 SVG writer."""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "ntc_lab/reports"))
from exp012.figures import Chart, GRID, INK, SUB, PAPER

BLUE = "#175d91"
TEAL = "#097963"
OCHRE = "#a15318"


def endpoints(path, frame):
    c = Chart("G2 的端点误差中，有多少来自共享输出？", 478)
    c.text(30, 76, "三材质 × 三组端点等权  /  均方误差 × 1,000,000  /  越低越好", 17, SUB)
    for x, s, color in [(30, "共享输出下界", BLUE), (212, "偏离目标均值的误差", "#cae5f1")]:
        c.bar(x, 101, x+25, 116, color)
        c.text(x+36, 115, s, 17, INK)
    c.line(492, 98, 492, 120, OCHRE, 4)
    c.text(508, 115, "同阶段 B0 总误差", 17, OCHRE)
    start = 182
    for tick in range(0, 401, 100):
        x = start + 1.28*tick
        c.line(x, 159, x, 397, GRID)
        c.text(x, 151, tick, 15, SUB, "middle")
    for x, s in [(792, "G2 合计"), (921, "B0 合计")]:
        c.text(x, 151, s, 16, SUB, "end")
    for i, (stage, label) in enumerate([("float", "浮点特征"), ("u8", "U8 映射"),
                                         ("bc7", "直接 BC7"), ("bc7_refit", "BC7 回拟合")]):
        v = frame.loc[stage]
        y = 186 + 60*i
        split = start + v.floor_mse*1.28e6
        end = start + v.g2_mse*1.28e6
        marker = start + v.b0_mse*1.28e6
        c.text(30, y+6, label, 18, bold=stage == "bc7_refit")
        c.bar(start, y-16, split, y+16, BLUE)
        c.bar(split, y-16, end, y+16, "#cae5f1")
        c.text((start+split)/2, y+6, f"{v.floor_mse*1e6:.1f}", 17, PAPER, "middle", True)
        c.text(end-20, y+6, f"{v.extra_mse*1e6:.1f}", 17, INK, "end", True)
        c.line(marker, y-22, marker, y+22, OCHRE, 3.5)
        c.text(792, y+6, f"{v.g2_mse*1e6:.1f}", 18, INK, "end", True)
        c.text(921, y+6, f"{v.b0_mse*1e6:.1f}", 18, OCHRE, "end", True)
    c.line(30, 406, 930, 406)
    final = frame.loc["bc7_refit"]
    c.text(30, 434, f"共享下界由真值决定，四个阶段保持不变。回拟合后，它占 G2 端点总误差的 {final.floor_pct:.2f}%。", 16, SUB)
    c.text(30, 459, "浅色部分包含网格、解码器、训练及量化等因素，当前实验只能分离其中一部分。", 16, SUB)
    c.save(path)


def lod_gap(path, lod):
    c = Chart("G2 与双链 B0 的 PSNR 差距", 492)
    c.text(30, 75, "三材质等权  /  41 个 LOD  /  同阶段 B0 减 G2，越接近零越好", 17, SUB)
    specs = [("gap_float", "浮点特征", SUB), ("gap_bc7_refit", "直接 BC7 回拟合", TEAL)]
    for (key, label, color), left in zip(specs, (93, 292)):
        c.line(left, 110, left+30, 110, color, 3.5)
        c.text(left+42, 116, label, 17, color, bold=True)

    def x(t):
        return 89 + t*164

    def y(d):
        return 402 - d*35

    for t in range(6):
        c.line(x(t), 143, x(t), 402)
        c.text(x(t), 427, f"LOD {t}", 16, SUB, "middle")
    for tick in (0, 2, 4, 6):
        c.line(x(0), y(tick), x(5), y(tick), GRID if tick else SUB)
        c.text(72, y(tick)+5, f"{tick} dB", 15, SUB, "end")
    for key, label, color in specs:
        values = lod[key]
        xy = " ".join(f"{x(t):.1f},{y(v):.1f}" for t, v in values.items())
        c.lines.append(f'<polyline points="{xy}" fill="none" stroke="{color}" stroke-width="3.5" stroke-linejoin="round"/>')
        for t in range(6):
            c.lines.append(f'<circle cx="{x(t)}" cy="{y(values.loc[t])}" r="4.5" fill="{color}"/>')
        peak = values.idxmax()
        c.text(x(peak)+16, y(values.max())-9, f"{values.max():.2f} dB", 17, color, bold=True)
    c.line(30, 448, 930, 448)
    c.text(30, 475, "两条曲线都在 LOD 2 达到最大差距。压缩后差距缩小，B0 自身的 PSNR 也下降了。", 16, SUB)
    c.save(path)


def gaps(path, attrs):
    c = Chart("哪些属性贡献了最多的额外误差？", 440)
    c.text(30, 75, "BC7 回拟合  /  41 个 LOD  /  各属性在 G2 相对 B0 新增 MSE 中的占比", 17, SUB)
    names = [("mean", "三材质平均"), ("stone_paving070", "Stone"), ("ground_068", "Ground"),
             ("metal_plates013", "Metal")]
    labels = {"ao":"环境光遮蔽", "height":"高度", "albedo":"基础色", "roughness":"粗糙度",
              "metalness":"金属度", "normal":"法线"}
    for i, (material, label) in enumerate(names):
        left = 223+193*i
        c.text(left+61, 117, label, 17, INK, "middle", True)
    c.line(30, 132, 930, 132)
    for j, (key, label) in enumerate(labels.items()):
        y = 156+j*38
        c.text(30, y+6, label, 17, INK)
        for i, (mat, _) in enumerate(names):
            group = attrs[attrs.material == mat]
            left = 192+i*193
            v = group[group.attribute == key]
            if v.empty:
                c.text(left+92, y+6, "无此属性", 15, SUB, "middle")
                continue
            d = v.gap_pct.item()
            best = d == group.gap_pct.max()
            c.bar(left, y-8, left+2.25*d, y+8, TEAL if best else "#b2cfe2")
            c.text(left+162, y+6, f"{d:.1f}%", 16, TEAL if best else INK, "end", best)
    c.line(30, 370, 930, 370)
    c.text(30, 397, "每列合计 100%。绿色表示本列最大贡献，所有条形使用同一比例。", 16, SUB)
    c.text(30, 423, "先按各材质实际通道数计入误差，再跨材质平均。该比例不衡量人眼敏感度。", 16, SUB)
    c.save(path)


def draw(folder, overall, lod, attrs):
    endpoints(folder / "endpoints.svg", overall)
    lod_gap(folder / "lod.svg", lod)
    gaps(folder / "attributes.svg", attrs)
