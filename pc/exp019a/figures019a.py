"""Static UTF-8 charts using the PC branch's dependency-free SVG writer."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'ntc_lab/reports'))
from exp012.figures import Chart, GRID, INK, SUB, PAPER

BLUE, TEAL, RUST = '#23598c', '#007461', '#b24517'
PALE, SAND, STEEL = '#e8f5f1', '#fff0e6', '#48657b'


def dot(c, x, y, color):
    c.lines.append(f'<circle cx="{x:.2f}" cy="{y:.2f}" r="5.3" fill="{color}"/>')


def ramp(path, data):
    c = Chart('同一份 Rank2 权重，改变端点选择方式能省多少时间？', 532)
    c.text(30, 77, 'RTX 5060   /   1440p   /   连续 LOD 0–5   /   每行 48 组计时，单位 ms', 17, SUB)
    items = [('rank2', '原始 Rank2', RUST), ('fold_scalar', '预合并 · 标量', BLUE),
             ('fold_vec4', '预合并 · vec4', BLUE), ('switch_scalar', 'switch · 标量', TEAL),
             ('switch_vec4', 'switch · vec4', TEAL), ('G2_shared', 'G2 共享', STEEL),
             ('B0_shared', 'B0 共享', STEEL)]
    x = lambda v: 219 + v*425
    c.bar(22, 278, 938, 370, PALE)
    for v in (0,.2,.4,.6,.8,1):
        c.line(x(v), 135, x(v), 463)
        c.text(x(v), 121, f'{v:g}', 16, SUB, 'middle')
    c.text(30,121,'解码实现',16,SUB)
    c.text(774,121,'耗时中位数',16,SUB,'end')
    c.text(926,121,'较 B0 多用',16,SUB,'end')
    for i,(name,label,color) in enumerate(items):
        r = data.loc[name]
        y = 156+48*i
        c.text(30, y+6, label, 18, color, bold=color==TEAL)
        c.bar(x(0), y-10, x(r.ms_median), y+10, color)
        c.text(774, y+6, f'{r.ms_median:.4f}', 18, INK, 'end', True)
        delta = '基准' if name == 'B0_shared' else f'{r.diff_ms_median:+.4f}'
        c.text(926, y+6, delta, 18, color, 'end', True)
    c.line(30,476,930,476)
    c.text(30,507,'前五行使用相同的 BC7 块。最右列先在同材质、同轮内与 B0 相减，再取中位数。',17,SUB)
    c.save(path)


def budget(path, data):
    scenes = [('lod_0.0','固定 LOD 0'),('lod_0.5','固定 LOD 0.5'),('lod_1.5','固定 LOD 1.5'),
              ('lod_2.5','固定 LOD 2.5'),('ramp','连续 0–5'),('random_uv','随机 UV · 0.5'),
              ('tiled_01','0 / 1 · 分块'),('mixed_01','0 / 1 · 交错'),
              ('tiled_50','0.5 / 1.5 · 分块'),('mixed_50','0.5 / 1.5 · 交错')]
    c = Chart('交错的 0.5 和 1.5 是唯一中位差超出预算的场景', 646)
    c.text(30,76,'switch_vec4 减 B0 共享，单位 ms   /   点为配对中位差，线为第 25 至 75 百分位',17,SUB)
    x = lambda v: 222 + v*2370
    c.bar(22,303,938,345,PALE)
    c.bar(22,518,938,560,SAND)
    for v in (0,.05,.10,.15,.2):
        col = RUST if v == .1 else SUB
        c.text(x(v),117, f'{v:.2f}',16,col,'middle', v==.1)
        c.line(x(v),132,x(v),565,RUST if v==.1 else GRID,2 if v==.1 else 1)
    c.text(30,117,'LOD 与排列',16,SUB)
    c.text(806,117,'中位差',16,SUB,'end')
    c.text(928,117,'预算内轮次',16,SUB,'end')
    for i,(scene,title) in enumerate(scenes):
        r = data.loc[scene]
        y = 152 + 43*i
        color = RUST if r.diff_ms_median >= .1 else TEAL
        c.text(30,y+6,title,17,INK,bold=i in (4,9))
        c.line(x(r.diff_ms_q25),y,x(r.diff_ms_q75),y,color,5)
        dot(c,x(r.diff_ms_median),y,color)
        c.text(806,y+6,f'{r.diff_ms_median:+.4f}',17,color,'end',True)
        c.text(928,y+6,f'{int(r.below_budget)} / {int(r.n)}',17,INK,'end')
    c.line(30,575,930,575)
    c.text(30,604,'预算线为 +0.10 ms。每场景包含 3 份材质各 16 轮，所有轮次均计入。',17,SUB)
    c.text(30,630,'分块每 8 列切换一次 LOD，交错每 2 列切换一次。两种排列中两档 LOD 各占一半。',16,SUB)
    c.save(path)


def layouts(path, frame):
    c = Chart('同样的 LOD 比例，交错排列要多花多少时间？', 566)
    c.text(30,76,'深色为低 LOD，浅色为高 LOD。每格代表 1 列像素，竖线分隔两个 8 列宽的工作组。',17,SUB)
    for left, name, span in [(30,'分块',8),(499,'交错',2)]:
        c.text(left,136,name,17,INK,bold=True)
        for j in range(16):
            x = left+65+j*21
            c.bar(x,105,x+19,154,BLUE if (j//span)%2==int(span==2) else '#9bc7e8')
        c.line(left+232,99,left+232,160,INK,1.5)
    c.text(30,193,'每份材质先比较交错与分块各自的耗时中位数，再列出三份材质的百分比变化范围。',16,SUB)
    keys = [('B0_shared','B0 共享'),('G2_shared','G2 共享'),('rank2','原始 Rank2'),
            ('fold_scalar','预合并 · 标量'),('fold_vec4','预合并 · vec4'),('switch_vec4','switch · vec4')]
    c.bar(23,451,938,492,PALE)
    for x, title, low, high in [(232,'LOD 0 和 1', 'tiled_01','mixed_01'),
                                (602,'LOD 0.5 和 1.5', 'tiled_50','mixed_50')]:
        c.text(x,235,title,18,INK,bold=True)
        c.line(x,250,x,494,GRID)
        c.line(x+170,250,x+170,494,GRID)
        for j,(key,label) in enumerate(keys):
            v = frame.xs(key,level='variant').ms_median
            pct = 100*(v.loc[high]/v.loc[low]-1)
            lo, mid, hi = pct.min(),pct.median(),pct.max()
            y = 267+41*j
            color = TEAL if j==5 else BLUE if j in (3,4) else STEEL
            if x==232:
                c.text(30,y+6,label,17,color,bold=j==5)
            c.bar(x,y-8,x+1.7*mid,y+8,color)
            c.text(x+327,y+6,f'{lo:+.1f} 至 {hi:+.1f}%',16,color,'end',j==5)
    c.line(30,505,930,505)
    c.text(30,538,'条长代表三份材质的变化率中位数。左列两档使用同组特征，右列还改变了跨组采样路径。',16,SUB)
    c.save(path)


def draw(folder, cost):
    main = cost[cost.suite.eq('main')]
    all_rows = main[main.material.eq('all')]
    ramp(folder/'ramp.svg', all_rows[all_rows.scene.eq('ramp')].set_index('variant'))
    budget(folder/'budget.svg', all_rows[all_rows.variant.eq('switch_vec4')].set_index('scene'))
    layouts(folder/'layouts.svg', main[~main.material.eq('all')].set_index(['scene','variant','material']))
