"""Charts for the matched-step experiment. Only Python and the LF2-001 SVG writer."""
from pathlib import Path
from statistics import mean
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'lf2_001/analysis'))
from figures_lf2 import Plot, BLUE, TEAL, ORANGE, GRID, INK, MUTED


def trajectory(path,summary):
    q = {(r['arch'],r['product']):r['q35'] for r in summary}
    g = Plot(536,'同样追加 6,000 步，完整 B0 仍领先单链',
             '四套 1K 材质的平均 Q35，单位 dB。各列都用分层选块，最后两列共用同一浮点模型。')
    for x,label,col in [(80,'双链 B0 1024',BLUE),(345,'单链 XR2 1024',TEAL),(634,'双链 B0 913',ORANGE)]:
        g.legend(x,119,label,col)
    x = [125,296,467,638,844]
    y = lambda v: 450-(v-40)*53
    g.rect(743,141,180,322,'#edf3f8')
    for tick in range(40,46):
        g.text(62,y(tick)+6,str(tick),16,MUTED,400,'end')
        g.line([(75,y(tick)),(922,y(tick))])
    for arm,color,dy in [('full',BLUE,-13),('xr2',TEAL,26),('match',ORANGE,-13)]:
        pts = [q[arm,k+'-alc'] for k in ('s0','s1500','s3000','s6000','joint')]
        xy = list(zip(x,map(y,pts)))
        g.line(xy[:4],color,3)
        g.line(xy[3:],color,2.5,'5 5')
        for (xx,yy),v in zip(xy,pts):
            g.dot(xx,yy,color,5)
            g.text(xx,yy+dy,f'{v:.3f}',17,color,700,'middle')
    for xx,txt in zip(x,['起点','+1,500 步','+3,000 步','+6,000 步','+6,000 步']):
        g.text(xx,486,txt,17,INK,600,'middle')
    g.text(380,515,'Base 量化，固定解码头',16,MUTED,400,'middle')
    g.text(844,515,'Joint 联合量化',16,INK,600,'middle')
    g.save(path)


def lod(path,rows):
    g = Plot(543,'完整 B0 和单链的画质差距集中在 LOD 1 到 3',
             '每点取四套材质的平均 PSNR 差值，单位 dB。高于零代表双链领先，低于零代表单链领先。')
    g.legend(78,119,'B0 1024 减 XR2',BLUE)
    g.legend(340,119,'B0 913 减 XR2',ORANGE)
    g.text(915,119,'各方案均用 Joint + ALC',16,MUTED,500,'end')
    x = lambda v: 83+158*v
    y = lambda v: 230-44*v
    g.rect(x(1),142,316,330,'#edf3f8')
    for t in range(-5,3):
        g.text(66,y(t)+6,f'{t:+}' if t else '0',16,MUTED,500,'end')
        g.line([(x(0),y(t)),(x(5),y(t))],GRID if t else '#627d93',1 if t else 1.8)
    for i in range(6):
        g.line([(x(i),142),(x(i),472)],GRID,1,'4 4')
        g.text(x(i),500,'LOD '+str(i),16,INK,600,'middle')
    for key,col in [('full_minus_xr2',BLUE),('match_minus_xr2',ORANGE)]:
        pts = [mean(r[key] for r in rows if r['lod']==i/8) for i in range(41)]
        g.line([(x(i/8),y(v)) for i,v in enumerate(pts)],col,3)
        for i,v in enumerate(pts):
            dx = 10 if i==0 else -10 if i==40 else 0
            if i%8:
                g.dot(x(i/8),y(v),col,2)
            else:
                g.dot(x(i/8),y(v),col,5)
                dy = (-14 if i not in (0,24,40) else 26) if key.startswith('full') else (25 if i!=40 else -14)
                if key.startswith('match') and i==40:
                    dx,dy = 16,-23
                g.text(x(i/8)+dx,y(v)+dy,f'{v:+.2f}',16,col,700,'middle')
    g.text(478,529,'大点为整数端点。Q35 只计入每两个端点之间的 7 个小点。',16,MUTED,400,'middle')
    g.save(path)


def render(out,tables):
    trajectory(out/'trajectory.svg',tables['summary'])
    lod(out/'lod.svg',tables['lods'])
