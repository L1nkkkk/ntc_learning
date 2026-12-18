"""Generate two standalone SVGs from the CSV tables. Python standard library only."""
import csv
from pathlib import Path
from statistics import mean
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parents[1]/'train001/analysis'))
from charts001 import BLUE, GRAY, GREEN, GRID, INK, Chart

ORANGE = '#ba4a1c'
MUTED = '#657989'
SERIES = [('random-base','Base',MUTED),('random-lite','Lite',BLUE),('random-alc','ALC',GREEN)]


def read(stem):
    with (HERE/(stem+'.csv')).open(encoding='utf8') as f:
        return list(csv.DictReader(f))


def signed(value):
    return f'{value:+.3f}'.replace('-','−')


def intervals():
    c = Chart('同为 1,500 步，ALC 补回了 Q35，近景仍有差距',
              'Godot Vulkan  /  相对 3,000 步的 PSNR 变化（dB）  /  四材质 × 两种子  /  右侧较好',345)
    d = {(r['candidate'],r['metric']):r for r in read('paired')
         if r['reference']=='long' and r['material']=='all'}
    for i,(metric,title,low,high,step,limit) in enumerate([
        ('q35','Q35  ·  35 个非整数 LOD',-.26,.14,.1,-.044),
        ('lod0','LOD 0  ·  近景',-.56,.04,.1,-.1)]):
        x0=110+i*458
        x=lambda v:x0+337*(v-low)/(high-low)
        c.txt(x0-72,106,title,17,INK,'start',700)
        c.txt(x0+337,106,f'容差下限 {signed(limit)}',14,ORANGE,'end',600)
        c.box(x(limit),121,x(high)-x(limit),140,'#edf8f3')
        for j in range(-6,3):
            tick = j*step
            if low<=tick<=high:
                c.line(x(tick),121,x(tick),261,GRID if j else GRAY)
                c.txt(x(tick),282,'0' if j==0 else f'{tick:.1f}'.replace('-','−'),13)
        c.line(x(limit),121,x(limit),261,ORANGE,1.5)
        for r,(tag,label,color) in enumerate(SERIES):
            row=d[tag,metric]
            l,m,h = [float(row[k]) for k in ('low','native','high')]
            y=151+47*r
            c.txt(x0-72,y+5,label,16,color,'start',700)
            c.line(x(l),y,x(h),y,color,2.6)
            for pos in (l,h):
                c.line(x(pos),y-5,x(pos),y+5,color,1.6)
            c.dot(x(m),y,color,5.2)
            c.txt(x(m),y-10,f'{m:+.4f}'.replace('-', '−'),14,color,weight=700)
            c.lines[-1] = c.lines[-1].replace('<text ', '<text stroke="white" stroke-width="2.5" paint-order="stroke" ')
    c.txt(28,323,'横线为配对空间重采样的 95% 区间。橙线为容差下限。图中为事后诊断，正式筛选在独立验证集进行。',14,GRAY,'start')
    c.write(HERE/'intervals.svg')


def lod_curve():
    data = read('lods')
    c = Chart('ALC 的最低点在 LOD 2，远处的提升拉高了均值',
              'Godot Vulkan  /  每个点为八组配对的平均 PSNR 差值（dB）  /  参考为 3,000 步',438)
    by = {}
    for r in data:
        by.setdefault((r['tag'],float(r['lod'])),[]).append(float(r['native']))
    x=lambda v:78+168*v
    y=lambda v:227-315*v
    c.box(x(2),y(.3),168,y(-.5)-y(.3),'#fcf3ec')
    for j in range(-5,4):
        h=j/10
        c.line(78,y(h),918,y(h),GRAY if j==0 else GRID,1.4 if j==0 else 1)
        c.txt(62,y(h)+5,f'{h:.1f}'.replace('-','−') if j else '0',13,GRAY,'end')
    for j in range(6):
        c.line(x(j),y(.3),x(j),y(-.5),GRID)
        c.txt(x(j),410,str(j),14,INK)
    c.txt(28,410,'LOD',14,INK,'start',600)
    for i,(tag,label,color) in enumerate(SERIES):
        c.line(78+i*114,96,105+i*114,96,color,3)
        c.txt(112+i*114,101,label,15,color,'start',700)
        pts=[]
        for j in range(41):
            v = j/8
            h = mean(by[tag,v])-mean(by['long',v])
            assert -.5<h<.3
            pts.append((x(v),y(h)))
        xy = ' '.join(f'{a:.2f},{b:.2f}' for a,b in pts)
        c.lines.append(f'<polyline points="{xy}" fill="none" stroke="{color}" stroke-width="2.6" stroke-linejoin="round"/>')
        for a,b in pts[::8]:
            c.dot(a,b,color,4.2)
        if label=='ALC':
            c.txt(916,101,'ALC 在 LOD 2 处 '+signed(mean(by[tag,2])-mean(by['long',2]))+' dB',15,ORANGE,'end',600)
    c.write(HERE/'lod.svg')


if __name__=='__main__':
    intervals()
    lod_curve()
