"""Regenerate the static report figures from the CSV tables using the TRAIN-001 SVG helpers."""
import csv
from pathlib import Path
from statistics import mean
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]/'train001/analysis'))
from charts001 import Chart, INK, GRAY, BLUE, GREEN, GRID

ORANGE = '#b74b1c'
NAMES = dict(floor='石板路', weave='红布', column='立柱', crest='石雕')


def records(table):
    with (HERE/(table+'.csv')).open(encoding='utf8') as stream:
        return list(csv.DictReader(stream))


def costs():
    c = Chart('保留 3,000 步，每组 1K 材质平均节省约 115 秒',
              'RTX 5060 Ti   /   四材质 × 两种子   /   每组从读取源图到 Vulkan 验收，单位为秒', 380)
    data = records('timings')
    for x, name, color in [(172, '联合训练', BLUE), (299, '编码及验证', GREEN), (450, '输入、写出与读回', '#97aebb')]:
        c.box(x, 88, 14, 14, color)
        c.txt(x+21, 101, name, 14, INK, 'start')
    scale = 2.67
    left = 172
    for s in (0, 60, 120, 180, 240):
        x = left+s*scale
        c.line(x, 125, x, 308, GRID)
        c.txt(x, 328, s, 14)
    c.txt(882, 101, 'Q35 / dB', 14, GRAY)
    for i,(tag, name) in enumerate([('ref','原版 3,000 步'), ('impl','合批 3,000 步'), ('short','合批 1,500 步')]):
        subset = [x for x in data if x['arm']==tag]
        def avg(label):
            return mean(float(x[label]) for x in subset)
        train, deploy, total = [avg(key) for key in ('joint', 'codec_validation', 'through_accept')]
        y = 150+i*65
        c.txt(28, y+5, name, 16, INK, 'start', 600)
        x = left
        for value,color in [(train,BLUE), (deploy,GREEN), (total-train-deploy,'#97aebb')]:
            c.box(x, y-16, scale*value, 32, color)
            if value*scale>40:
                c.txt(x+scale*value/2, y+5, f'{value:.1f}', 14, 'white', weight=600)
            x += scale*value
        c.txt(x+10, y+6, f'{total:.1f}', 17, INK, 'start', 700)
        c.txt(882, y+6, f'{avg("q35"):.3f}', 17, ORANGE if tag=='short' else INK, weight=700)
    c.txt(28, 361, '1,500 步另启用按需并行编码和特征缓存。该组接近时间目标，但未通过同质量筛选。', 15, GRAY, 'start')
    c.write(HERE/'costs.svg')


def intervals():
    c = Chart('平均值接近，石板路的变化值得单独看',
              '合批 3,000 步相对原版的 Q35 差值（dB）   /   横线为 2,000 次空间配对重采样的 95% 区间', 476)
    selected = {r['scope']:r for r in records('paired') if r['arm']=='impl' and
                r['base']=='ref' and r['metric']=='q35'}
    x = lambda v: 170 + (v+.20)*1710
    c.box(x(-.20), 108, x(-.044)-x(-.20), 295, '#fff3ed')
    c.txt(x(-.044)-8, 97, '容差下限 −0.044', 14, ORANGE, 'end', 600)
    c.txt(880, 97, '差值', 14)
    for value in (-.2,-.15,-.1,-.05,0,.05,.10,.15):
        c.line(x(value),108,x(value),403,GRAY if value==0 else GRID)
        c.txt(x(value),425,f'{value:.2f}',14)
    c.line(x(-.044),108,x(-.044),403,ORANGE,1.5)
    c.line(24,364,932,364)
    names = [(f'{s}/{name}', f'{zh}  ·  种子 {s}') for name,zh in NAMES.items() for s in (0,1)]
    for i,(key,label) in enumerate(names+[('overall','八组均值')]):
        a = selected[key]
        low,mid,high = (float(a[k]) for k in ('lo95','delta','hi95'))
        color = INK if i==8 else ORANGE if mid<-.044 else GREEN
        y = 126+31*i+(9 if i==8 else 0)
        c.txt(27,y+5,label,15,INK,'start',700 if i==8 else 400)
        c.line(x(low),y,x(high),y,color,2)
        for v in (low,high):
            c.line(x(v),y-4,x(v),y+4,color,1.5)
        c.dot(x(mid),y,color,5.3)
        c.txt(880,y+5,f'{mid:+.4f}',16,color,weight=600)
    c.txt(28,458,'区间只描述这批纹理内部的空间采样波动。浅橙色为超过预设容差的区域。',14,GRAY,'start')
    c.write(HERE/'paired.svg')


if __name__=='__main__':
    costs()
    intervals()
