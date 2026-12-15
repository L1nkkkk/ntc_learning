"""Small stand-alone SVG figures for REPORT.md. All plotted values come from analyze.py."""

from html import escape

INK, SUB, GRID, PAPER = "#122d42", "#466073", "#d9e2e9", "#ffffff"
FAST, SLOW = "#087b63", "#b44230"
RGBA, BC7 = "#14619c", "#a54578"


class Chart:
    def __init__(self, title, h):
        self.lines = [f'<svg xmlns="http://www.w3.org/2000/svg" width="960" height="{h}" '
                      f'viewBox="0 0 960 {h}" role="img"><title>{escape(title)}</title>',
                      f'<rect width="960" height="{h}" fill="{PAPER}"/>',
                      '<g font-family="Noto Sans CJK SC, Microsoft YaHei, PingFang SC, sans-serif">']
        self.text(30, 42, title, 26, bold=True)

    def text(self, x, y, s, size=17, color=INK, align="start", bold=False):
        self.lines.append(f'<text x="{x:.2f}" y="{y:.2f}" font-size="{size}" fill="{color}" '
                          f'text-anchor="{align}" font-weight="{700 if bold else 400}">{escape(str(s))}</text>')

    def line(self, x, y, x2, y2, color=GRID, width=1):
        self.lines.append(f'<path d="M{x:.2f} {y:.2f}L{x2:.2f} {y2:.2f}" stroke="{color}" stroke-width="{width}"/>')

    def bar(self, x1, y1, x2, y2, color):
        self.lines.append(f'<rect x="{min(x1,x2):.2f}" y="{min(y1,y2):.2f}" '
                          f'width="{abs(x1-x2):.2f}" height="{abs(y1-y2):.2f}" fill="{color}"/>')

    def save(self, path):
        path.write_text("\n".join(self.lines+["</g></svg>", ""]), encoding="utf-8", newline="\n")


def timing(path, main, work):
    chart = Chart("G2 相对 B0 的解码耗时变化", 666)
    chart.text(30, 75, "RTX 5060 Ti   /   同轮配对后取中位数   /   负值表示 G2 更快", 17, SUB)
    pct = main["G2_vs_B0_pct"]
    intra = pct[pct.index.get_level_values("scene").isin(["lod_0.5", "lod_2.5", "lod_4.5"])]
    cross = pct[pct.index.get_level_values("scene").isin(["lod_1.5", "lod_3.5"])]
    rand = pct.xs("random_uv", level="scene")
    rows = [("组内小数 LOD", intra.median()), ("跨组小数 LOD", cross.median()),
            ("25% 跨组，按工作组分布", pct.xs("tiled_25", level="scene").median()),
            ("25% 跨组，组内混合", pct.xs("mixed_25", level="scene").median()),
            ("随机 UV，RGBA8", rand.loc["rgba8"].median()),
            ("随机 UV，BC7", rand.loc["bc7_reencoded"].median())]
    rows.extend((f"{n}²，{label}", work.loc[(n,scene,"full"), "G2_vs_B0_pct"])
                for n in (256,4096) for scene, label in (("lod_0.5","连续 UV"),("random_uv","随机 UV")))
    pos = lambda value: 625 + value*9.5
    for x in range(-30, 21, 10):
        col = SUB if x == 0 else GRID
        for y, end in ((149, 401), (451, 618)):
            chart.line(pos(x), y, pos(x), end, col)
        chart.text(pos(x), 113, f"{x}%", 16, SUB, "middle")
    chart.text(30, 137, "三材质实测  ·  256²", 18, INK, bold=True)
    chart.line(30, 414, 926, 414)
    chart.text(30, 441, "合成纹理  ·  RGBA8  ·  LOD 0.5  ·  1080p", 18, INK, bold=True)
    for i, (label, value) in enumerate(rows):
        cy = 171 + 42*i + (50 if i >= 6 else 0)
        col = FAST if value < 0 else SLOW
        chart.text(30, cy+6, label, 18)
        chart.bar(pos(0), cy-10, pos(value), cy+10, col)
        chart.text(928, cy+6, f"{value:+.1f}%", 19, col, "end", True)
    chart.text(30, 648, "合成纹理只改变工作集和访问方式，4096² 数据不能直接外推到实际游戏。", 16, SUB)
    chart.save(path)


def quality(path, lod, beta):
    chart = Chart("G2 + β 的画质差距集中在 LOD 2 和 4", 734)
    chart.text(30, 79, "上图与 B0 比较，下图只看给 G2 加上 β 的变化。两图均为三材质平均 PSNR 差值。", 16, SUB)
    chart.text(30, 123, "G2 + β  相对  B0    /    dB", 20, bold=True)
    series = (("rgba8", RGBA, "RGBA8"), ("bc7_reencoded", BC7, "BC7"))
    for j, (_, col, label) in enumerate(series):
        x = 663 + j*157
        chart.bar(x, 109, x+21, 123, col)
        chart.text(x+29, 123, label, 17, col, bold=True)
    x = lambda l: 98 + l*163
    y = lambda v: 153 - 80*v
    for v in (0,-.5,-1,-1.5,-2,-2.5):
        chart.line(x(0), y(v), x(5), y(v), SUB if v == 0 else GRID)
        chart.text(82, y(v)+6, f"{v:g}", 16, SUB, "end")
    for l in range(6):
        chart.text(x(l), 382, f"LOD {l}", 16, SUB, "middle")
    for j, (fmt, col, _) in enumerate(series):
        data = lod.loc[fmt]
        points = [(x(l), y(v)) for l, v in (data.G2_beta-data.B0).items()]
        for (u,v),(u1,v1) in zip(points, points[1:]):
            chart.line(u,v,u1,v1,col,3)
        for u,v in points:
            if j == 0:
                chart.lines.append(f'<circle cx="{u:.2f}" cy="{v:.2f}" r="4" fill="{col}"/>')
            else:
                chart.bar(u-3.3,v-3.3,u+3.3,v+3.3,col)
    chart.line(30, 407, 930, 407)
    chart.text(30, 446, "G2 + β  相对  G2    /    dB", 20, bold=True)
    chart.text(922, 446, "跨组区间 1→2 和 3→4 等权", 16, SUB, "end")
    y = lambda v: 604 - 262*v
    for v in (-.2,0,.2,.4):
        chart.line(98, y(v), 913, y(v), SUB if v == 0 else GRID)
        chart.text(82, y(v)+6, f"{v:g}", 16, SUB, "end")
    for i in range(1,8):
        t = i/8
        u = 156 + (i-1)*116
        for j,(fmt,col,_) in enumerate(series):
            a = u - 31 + 33*j
            chart.bar(a, y(0), a+29, y(beta.loc[fmt,t]), col)
        chart.text(u, 684, f"{t:g}", 16, SUB, "middle")
    chart.text(500, 717, "跨组插值位置 t", 17, SUB, "middle")
    chart.save(path)


def draw(out, main, work, lod, beta):
    timing(out / "timing.svg", main, work)
    quality(out / "quality.svg", lod, beta)
