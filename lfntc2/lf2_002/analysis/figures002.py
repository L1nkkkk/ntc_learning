"""Static SVG figures. The two curves use different UV sets and are never overlaid."""
from pathlib import Path
from statistics import mean
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]/'lf2_001/analysis'))
from figures_lf2 import Plot, BLUE, INK, MUTED, ORANGE, TEAL, GRID

LINES = (('xr2', 'XR2 续训', BLUE), ('base', 'T-Base', TEAL), ('large', 'T-Large', ORANGE))


def axes(chart, left, right, low, high, xticks, yticks, xlabel, ylabel):
    x = lambda t: 86 + (t-left)*820/(right-left)
    y = lambda v: 430 - (v-low)*276/(high-low)
    for value in yticks:
        chart.line([(86, y(value)), (906, y(value))], GRID)
        chart.text(71, y(value)+5, str(value), anchor='end')
    for t in xticks:
        chart.line([(x(t), 154), (x(t), 430)], GRID, 1, '3 4')
        chart.text(x(t), 455, str(t), anchor='middle')
    for pos, (_, label, color) in zip([414, 610, 787], LINES):
        chart.legend(pos, 121, label, color)
    chart.text(38, 121, ylabel, 17, INK, 600)
    chart.text(496, 491, xlabel, 17, MUTED, 400, 'middle')
    return x, y


def training(path, rows):
    g = Plot(513, '追加训练约 47 秒时，T-Base 的验证分数更高',
             '验证集  ·  四材质等权  ·  共用预训练平均 51.01 秒，横轴只计之后的训练时间')
    x, y = axes(g, 0, 100, 40, 65, range(0, 101, 10), range(40, 66, 5),
                '每套 1K 材质的平均追加训练时间（秒）', '验证 Q35（dB）')
    ref = mean(r['q35'] for r in rows if r['arm'] == 'warm')
    for arm, _, color in LINES:
        points = [(x(0), y(ref))]
        for step in (1500, 3000, 6000):
            chosen = [r for r in rows if r['arm'] == arm and r['step'] == step]
            ts, v = [mean(r[k] for r in chosen) for k in ('extra_s', 'q35')]
            points.append((x(ts), y(v)))
        g.line(points, color, 3)
        for u, h in points[1:]:
            g.dot(u, h, color, 5)
        g.text(x(ts), y(v)-13, f'{v:.2f}', 17, color, 700, 'middle')
    g.dot(x(0), y(ref), INK, 5)
    g.text(x(0)+11, y(ref)+21, f'起点 {ref:.2f}', 16, INK)
    g.text(x(48)+9, y(59.48)+22, '3,000 步', 15, ORANGE, 600)
    g.text(x(62), y(48), '圆点依次为追加 1,500、3,000、6,000 步', 16)
    g.save(path)


def lods(path, rows):
    g = Plot(513, '两套教师在中段 LOD 都拉开了差距',
             '独立留出 UV  ·  每个 LOD 先算各材质 PSNR，再取四材质平均  ·  着色区覆盖 1 到 3')
    g.rect(250, 154, 328, 276, '#eff6fa')
    x, y = axes(g, 0, 5, 40, 75, range(6), range(40, 76, 5),
                '源纹理 LOD，步长为 1/8', '留出集 PSNR（dB）')
    for arm, _, color in LINES:
        pts = []
        for i in range(41):
            v = mean(r['psnr'] for r in rows if r['arm'] == arm and r['lod'] == i/8)
            pts.append((x(i/8), y(v)))
        g.line(pts, color, 2.7)
        for u, v in pts[::8]:
            g.dot(u, v, color, 4)
    g.text(x(2), y(69), 'LOD 2', 16, INK, 600, 'middle')
    g.text(x(2), y(66), 'T-Large 领先 XR2 13.78 dB', 16, INK, 600, 'middle')
    g.save(path)


def render(out, tables):
    training(out/'train.svg', tables['validation'])
    lods(out/'lod.svg', tables['lods'])
