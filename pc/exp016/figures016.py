"""Report drawings. The chart primitives are shared with EXP-012 and EXP-015."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "ntc_lab/reports"))
from exp012.figures import Chart, GRID, INK, SUB, PAPER

TEAL, BLUE, RUST, FAINT = "#00755e", "#225998", "#ad481a", "#eaf1f8"


def dot(c, x, y, r, color):
    c.lines.append(f'<circle cx="{x:.3f}" cy="{y:.3f}" r="{r}" fill="{color}"/>')


def lod_plot(path, d):
    c = Chart("秩 2 改善了近景，最大差距仍在 LOD 2 附近", 582)
    c.text(30, 76, "联合训练  /  相对本轮 B0 共享解码器的 PSNR 差值  /  三材质等权，越高越好", 17, SUB)
    for x, name, color in [(32,"G2 共享",BLUE), (202,"G2 秩 2",TEAL), (362,"目标下限 −0.5 dB",RUST)]:
        c.line(x,108,x+32,108,color,3)
        c.text(x+42,114,name,17,color,bold=True)
    x = lambda l: 94+163*l
    y = lambda a: 150-81*a
    c.bar(x(1),y(0),x(3),y(-3.5),FAINT)
    for v in [0,-.5,-1,-1.5,-2,-2.5,-3,-3.5]:
        col = RUST if v == -.5 else SUB if not v else GRID
        c.line(x(0),y(v),x(5),y(v),col,1.5 if v==-.5 else 1)
        c.text(78,y(v)+6,f"{v:g}",16,RUST if v==-.5 else SUB,"end")
    for i in range(6):
        c.text(x(i),460,f"LOD {i}",16,SUB,"middle")
    for v, color in [("G2/shared", BLUE),("G2/rank2", TEAL)]:
        points = [(x(l),y(a)) for l,a in d[v].items()]
        for a, b in zip(points,points[1:]):
            c.line(*a,*b,color,3)
        for u, w in points[::8]:
            dot(c,u,w,4.3,color)
    l = d['G2/rank2'].idxmin()
    v = d.loc[l,'G2/rank2']
    dot(c,x(l),y(v),6,RUST)
    c.line(x(l),y(v),x(l)+30,y(v)+26,RUST,1.5)
    c.text(x(l)+38,y(v)+32,f"LOD {l:g}   {v:.3f} dB",17,RUST,bold=True)
    c.line(30,478,930,478)
    c.text(30,505,"秩 2 在各区间的内点平均差值，每段 7 个位置",16,SUB)
    for i in range(5):
        mean = d.loc[(d.index>i)&(d.index<i+1),'G2/rank2'].mean()
        color = RUST if i in [1,2] else INK
        c.text(x(i+.5),549,f"{mean:.3f} dB",19,color,"middle",True)
    c.save(path)


def decomposition(path, a):
    c = Chart("秩 2 缩小了组内差分误差，平均外观仍有差距", 575)
    c.text(30, 76, "联合训练  /  三个材质、每材质三组端点等权  /  端点 MSE × 1,000,000，越低越好", 17, SUB)
    for x, label, col in [(30,"均值误差",BLUE),(201,"差分误差 ÷ 4",TEAL)]:
        c.bar(x,99,x+25,115,col)
        c.text(x+35,114,label,17,col,bold=True)
    x = lambda v: 209+1.8*v
    for tick in [0,100,200,300]:
        c.line(x(tick),152,x(tick),492,GRID)
        c.text(x(tick),144,tick,15,SUB,"middle")
    c.text(918,145,"合计",16,SUB,"end")
    names = ['B0/shared','B0/direct6','G2/shared','G2/group_mean','G2/rank1','G2/rank2','G2/direct6']
    for i, name in enumerate(names):
        yy = 176+48*i
        v = a.loc[name]
        m, d = v.M*1e6, v.D_quarter*1e6
        c.text(30,yy+6,name,17,INK,bold=name in ['B0/shared','G2/rank2'])
        c.bar(x(0), yy-15, x(m), yy+15, BLUE)
        c.bar(x(m), yy-15, x(m+d), yy+15, TEAL)
        c.text(x(m/2), yy+6, f"{m:.1f}", 17, PAPER, "middle", True)
        c.text(x(m+d/2), yy+6, f"{d:.1f}", 17, PAPER, "middle", True)
        c.text(918,yy+6,f"{m+d:.1f}",18,INK,"end",True)
    c.line(30,501,930,501)
    gap = a.loc['G2/rank2']-a.loc['B0/shared']
    c.text(30,529,f"秩 2 相对 B0 共享多出的 {gap.endpoint_mse*1e6:.2f} 中，均值项贡献 {100*gap.M/gap.endpoint_mse:.1f}%，差分项贡献 {100*gap.D_quarter/gap.endpoint_mse:.1f}%。",17,INK)
    c.text(30,554,"分解仅针对整数端点的均方误差，不能直接套用到全尺度 PSNR 上。",16,SUB)
    c.save(path)


def cost(path, a):
    c = Chart("连续 LOD 下，秩 2 的解码开销高于六套独立矩阵", 628)
    c.text(30, 76, "RTX 5060  /  冻结特征  /  1440p  /  横线为配对差值的第 25 至 75 百分位，点为中位数", 17, SUB)
    x = lambda v: 215+505*v
    for v in [0,.1,.25,.5,.75,1]:
        col = RUST if v==.1 else GRID
        c.line(x(v),131,x(v),545,col,1.5 if v==.1 else 1)
        c.text(x(v),120,f"{v:g}",15,RUST if v==.1 else SUB,"middle")
    for xx, title in [(30,"解码器"), (835,"配对差值"),(931,"独立耗时")]:
        c.text(xx,120,title,16,SUB,"start" if xx==30 else "end")
    variants = ["B0/shared","G2/shared","G2/global_delta","G2/group_mean","G2/mlp16_lod",
                "G2/direct6","B0/direct6","G2/rank1","G2/mlp32_lod","G2/rank2"]
    for i, k in enumerate(variants):
        v = a.loc[k]
        y = 154+i*41
        col = TEAL if v.delta_ms_vs_B0_median < .1 else BLUE
        if k in ('G2/rank2','G2/direct6'):
            col = RUST
        c.text(30,y+6,k,17,INK,bold=col==RUST)
        c.line(x(v.delta_ms_vs_B0_q25),y,x(v.delta_ms_vs_B0_q75),y,col,4)
        dot(c,x(v.delta_ms_vs_B0_median),y,5,col)
        c.text(835,y+6,f"{v.delta_ms_vs_B0_median:+.3f}",17,col,"end",True)
        c.text(931,y+6,f"{v.ms_median:.3f}",17,INK,"end")
    c.line(30,552,930,552)
    c.text(30,580,"单位 ms，竖线标出 +0.1 ms 预算。对每个材质、每轮先减 B0 共享耗时，再取 33 个差值的中位数。",16,SUB)
    c.text(30,606,"最右列单独取中位数。两列中位数的差与配对差值的中位数可能不同。",16,SUB)
    c.save(path)


def draw(folder, scores, curve, timing):
    lod_plot(folder/'joint_lod.svg', curve)
    decomposition(folder/'endpoints.svg', scores.loc['joint'])
    cost(folder/'gpu_ramp.svg', timing[timing.scene.eq('ramp')].set_index('variant'))
