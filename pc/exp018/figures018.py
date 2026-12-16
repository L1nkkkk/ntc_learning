"""Standalone figures for the EXP-018 report. No display or plotting package needed."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]/'ntc_lab/reports'))
from exp012.figures import Chart, GRID, INK, SUB

TEAL, BLUE, ORANGE = '#006b5c', '#376499', '#aa4515'
PALE, PEACH = '#e7f5f1', '#fff3e9'


def dot(c,x,y,color,r=5):
    c.lines.append(f'<circle cx="{x:.2f}" cy="{y:.2f}" r="{r}" fill="{color}" stroke="white" stroke-width="1.4"/>')


def gap(path, lod):
    c = Chart('同样优化两种架构后，单链在近景更接近双链，在中段落后更多',458)
    c.text(30,78,'双链 B0 减单链 G2 的 PSNR，单位 dB   /   三材质等权   /   正值越大，双链领先越多',16,SUB)
    x = lambda t: 70+163.4*t
    y = lambda v: 377-79*v
    c.bar(x(1),y(3.1),x(3),y(0),PALE)
    for i in range(6):
        c.line(x(i),y(0),x(i),y(3.1))
        c.text(x(i),404,i,16,SUB,'middle')
    for v in (0,.5,1,1.5,2,2.5,3):
        if v==.5:
            c.lines.append(f'<path d="M70 {y(v)}H887" stroke="{ORANGE}" stroke-dasharray="6 5" stroke-width="1.6"/>')
        else:
            c.line(x(0),y(v),x(5),y(v))
        c.text(53,y(v)+6,v,15,ORANGE if v==.5 else SUB,'end')
    c.text(939,404,'LOD',15,SUB,'end')
    for stage,color,label,pos in [('refit',BLUE,'历史回拟合',34),('fit_pick',TEAL,'选块并回拟合',234)]:
        d = lod[lod.stage==stage]
        c.line(pos,111,pos+28,111,color,3.5)
        c.text(pos+39,117,label,17,color,bold=True)
        pts = ' '.join(f'{x(a):.2f},{y(b):.2f}' for a,b in zip(d.lod,d.gap_db))
        c.lines.append(f'<polyline fill="none" stroke="{color}" stroke-width="3.6" stroke-linejoin="round" points="{pts}"/>')
        for row in d[d.lod%1==0].itertuples():
            dot(c,x(row.lod),y(row.gap_db),color,4.5)
        peak = d.loc[d.gap_db.idxmax()]
        a,b = x(peak.lod),y(peak.gap_db)
        dot(c,a,b,color,6)
        end = a+55 if stage=='fit_pick' else a-75
        c.line(a,b-5,end,b-19,color,1.3)
        c.text(end+(6 if end>a else -6),b-14,f'LOD {peak.lod:g}  ·  {peak.gap_db:.3f} dB',16,color,
               'start' if end>a else 'end',True)
    c.text(925,117,'虚线为 0.5 dB 参考值',16,ORANGE,'end')
    c.text(30,438,'浅绿区域内含 14 个非整数采样点。曲线连接实测值，采样间隔为 1/8 LOD。',16,SUB)
    c.save(path)


def decomposition(path, extra):
    c = Chart('LOD 2 / 3 的端点误差在压缩前后呈现不同结构',383)
    c.text(30,76,'单链 G2 减双链 B0 的超额端点 MSE × 10⁶   /   每条为两端平均   /   三材质等权',16,SUB)
    for x,label,color in [(31,'均值误差项',TEAL),(211,'差分误差项 ÷ 4',BLUE)]:
        c.bar(x,101,x+22,116,color)
        c.text(x+31,116,label,16,color,bold=True)
    c.text(827,116,'合计',16,SUB,'end')
    c.text(927,116,'均值占比',16,SUB,'end')
    for i,(stage,label) in enumerate([('float','浮点网格'),('direct','直接 BC7'),('refit','历史回拟合'),
                                      ('qat_mid','局部 QAT'),('fit_pick','选块并回拟合')]):
        r = extra.loc[(stage,2)]
        a,b = r.mean_mse*1e6,r.quarter_delta*1e6
        y = 150+42*i
        if stage=='fit_pick':
            c.bar(23,y-19,937,y+19,PALE)
        c.text(31,y+6,label,17,INK,bold=i==4)
        x = 188
        for value,col in [(a,TEAL),(b,BLUE)]:
            w = value*7.25
            c.bar(x,y-14,x+w,y+14,col)
            c.text(x+.5*w,y+5,f'{value:.1f}',15,'#ffffff','middle',True)
            x += w
        c.text(827,y+6,f'{a+b:.2f}',17,INK,'end',True)
        c.text(927,y+6,f'{r.mean_share*100:.1f}%',17,TEAL,'end',True)
    c.line(30,345,930,345)
    c.text(30,370,'占比取两种架构各项误差之差后再计算，不能当作单链自身误差的构成。',16,SUB)
    c.save(path)


def gain(path, avg, blocks):
    c = Chart('单链 BC7 的近景最优方案和连续内点最优方案不同',446)
    c.text(30,76,'G2 相对自身历史回拟合结果的 PSNR 增益，单位 dB   /   原尺寸、相同 Rank2 解码器结构',16,SUB)
    c.bar(31,101,50,115,BLUE)
    c.text(61,115,'LOD 0',16,BLUE,bold=True)
    c.bar(176,101,195,115,TEAL)
    c.text(205,115,'35 个连续内点',16,TEAL,bold=True)
    c.text(925,115,'选中 QAT 块占比',16,SUB,'end')
    base = avg.loc[('refit','G2')]
    stages = [('qat_mid','局部 QAT'),('qat_all','全链 QAT'),('pick_feature','按特征选块'),
              ('pick_int','按整数选块'),('pick_cont','按连续目标选块'),('fit_pick','选块并回拟合')]
    for i,(stage,label) in enumerate(stages):
        y = 151+45*i
        if stage in ('qat_all','fit_pick'):
            c.bar(22,y-21,936,y+21,PALE)
        c.text(30,y+6,label,17,INK,bold=stage in ('qat_all','fit_pick'))
        for k,dy,col in [('lod0',-9,BLUE),('inner35',9,TEAL)]:
            val = avg.loc[(stage,'G2'),k]-base[k]
            c.bar(186,y+dy-6,186+val*515,y+dy+6,col)
            c.text(195+val*515,y+dy+5,f'{val:+.3f}' if val else '0.000',15,col,bold=True)
        ratio = '—'
        if stage.startswith('pick') or stage=='fit_pick':
            row = blocks.loc[('pick_cont' if stage=='fit_pick' else stage,'G2')]
            ratio = f'{100*row.from_qat_all/row.blocks:.2f}%'
        c.text(920,y+6,ratio,17,SUB,'end')
    c.line(30,406,930,406)
    c.text(30,431,'三种选块评分共用同一候选池。最后一行沿用连续目标选出的块，只更新解码参数。',16,SUB)
    c.save(path)


def draw(folder, avg, lod, extra, blocks):
    gap(folder/'gap.svg',lod)
    decomposition(folder/'pair23.svg',extra)
    gain(folder/'gain.svg',avg,blocks)
