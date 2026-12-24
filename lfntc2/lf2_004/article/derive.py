"""Recompute the blog figures and four-material examples from signed LF2-003/004 outputs."""
import csv
from itertools import combinations
from pathlib import Path
from statistics import mean
import sys

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent/'analysis'), str(HERE.parents[1]/'lf2_001/analysis')]
from report004 import EXP, MATERIALS, RECEIPT, BUDGET, ref
from figures_lf2 import Plot, INK, MUTED, GRID, TEAL, BLUE, ORANGE


def emit(file, rows):
    with file.open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows({k:round(float(x),9) if isinstance(x, float) else x
                          for k,x in row.items()} for row in rows)


def compute():
    _, now = ref.archive(EXP, RECEIPT)
    _, old = ref.archive(ref.EXP, ref.RECEIPT)
    profiles = {'full':'full-s6000-alc', 'joint':'full-joint-alc',
                'match':'match-joint-alc', 'xr2':'joint-alc'}
    values, costs = {}, {}
    curves = []
    for n in MATERIALS:
        native = {k:(old if k=='xr2' else now)['native'][n][key] for k,key in profiles.items()}
        for k in native:
            values[n,k] = ref.values(native[k])
            a = old['training'][n]['joint'] if k=='xr2' else now['training'][n][
                'b0_matched' if k=='match' else 'b0_full']['enc']['s6000' if k=='full' else 'joint']
            out = a['outputs']['alc']
            assert out['model']['id']==native[k]['model']
            assert out['model']['total']==BUDGET['full' if k=='joint' else k]
            costs[n,k] = out['final']['q35']
        for i in range(41):
            row = {k:r['lods'][i]['psnr_channel'] for k,r in native.items()}
            assert all(r['lods'][i]['lod']==i/8 for r in native.values())
            curves.append(dict(material=n,lod=i/8,**row))
    # Order using software validation scores only. Native scores are used for reporting.
    # The rule itself was introduced after the experiment, not preregistered.
    order = sorted(MATERIALS,key=lambda n:costs[n,'full']-costs[n,'xr2'])
    assert order==['crest','weave','column','floor']
    assert all(costs[n,'full']>costs[n,'xr2'] for n in order)
    baseline = mean(values[n,'full']['q35'] for n in order)
    mixes = []
    for count in range(5):
        for subset in combinations(order,count):
            used = [(n, 'xr2' if n in subset else 'full') for n in order]
            total = sum(BUDGET[k] for _,k in used)
            stats = {metric:mean(float(values[key][metric]) for key in used) for metric in ref.KEYS}
            mixes.append(dict(xr2_materials='+'.join(subset) or 'none',count=count,
                              by_validation=int(subset==tuple(order[:count])),bytes=total,
                              saved_pct=100*(1-total/(4*BUDGET['full'])),
                              validation_q35=mean(costs[key] for key in used),
                              delta_q35=stats['q35']-baseline, **stats))
    for item in mixes:
        if item['by_validation']:
            assert item['validation_q35']==max(x['validation_q35'] for x in mixes if x['count']==item['count'])
    return curves,mixes


def draw_lod(path, curves):
    diffs = [mean(o['xr2']-o['full'] for o in curves if o['lod']==i/8) for i in range(41)]
    g = Plot(448,'近看略占优势，退到中距离后单链落后',
             '四套材质等权，XR2 Joint 减完整 B0 Base，均用 ALC。纵轴为 PSNR 差值，单位 dB。')
    x = lambda t: 88+158*t
    y = lambda d: 161-d*121
    g.rect(x(1),100,316,288,'#eff4fa')
    for tick in (.5,0,-.5,-1,-1.5):
        g.line([(x(0),y(tick)),(x(5),y(tick))],GRID if tick else '#7293a0',1 if tick else 1.6)
        g.text(70,y(tick)+5,f'{tick:+.1f}' if tick else '0',16,MUTED,500,'end')
    for i in range(6):
        g.line([(x(i),101),(x(i),388)],GRID,1,'3 4')
        g.text(x(i),420,'LOD '+str(i),16,INK,500,'middle')
    pts = [(x(i/8),y(d)) for i,d in enumerate(diffs)]
    g.line(pts,BLUE,3)
    for i,(u,v) in enumerate(pts):
        g.dot(u,v,TEAL if diffs[i]>0 else BLUE,5 if i%8==0 else 2.4)
    for i,dx,dy in [(0,17,-15),(8,-13,28),(24,0,-16),(32,0,31),(40,-8,-17)]:
        g.text(pts[i][0]+dx,pts[i][1]+dy,f'{diffs[i]:+.2f}',17,
               TEAL if diffs[i]>0 else BLUE,700,'middle')
    low = diffs.index(min(diffs))
    g.text(pts[low][0]+16,pts[low][1]+32,f'LOD {low/8:g}   {diffs[low]:+.3f} dB',17,BLUE,700,'middle')
    g.text(x(2),130,'LOD 1 到 3',16,BLUE,600,'middle')
    g.save(path)


def draw_layers(path):
    g = Plot(414,'同一个 LOD 2，八个输入特征来自哪里？',
             '每个色块是一层四通道特征。数字为网格边长，方格大小不代表存储量。')
    g.rect(431,96,114,267,'#f8f2de')
    for i in range(6):
        g.text(248+i*120,122,'LOD '+str(i),17,INK,600,'middle')
    g.text(38,169,'双链 B0',20,BLUE,700)
    g.text(38,194,'主链 A · 辅链 B',15,MUTED)
    g.text(38,305,'单链 XR2',20,TEAL,700)
    g.text(38,330,'特征链 F',15,MUTED)
    g.line([(38,241),(923,241)])
    def cell(x,y,tag,side,color):
        g.rect(x-51,y,102,37,color)
        g.text(x,y+25,f'{tag}  {side}',17,'#ffffff',600,'middle')
    for i,(u,v) in enumerate(((0,1),(0,1),(2,1),(2,3),(4,3),(4,5))):
        x = 248+i*120
        j = max(0,i-1)
        cell(x,138,'A'+str(i),1024>>i,BLUE)
        cell(x,180,'B'+str(j),512>>j,'#54627b')
        cell(x,263,'F'+str(u),1024>>u,TEAL)
        cell(x,305,'F'+str(v),1024>>v,TEAL)
    g.text(38,389,'B0 在 LOD 2 读两张独立的 256² 网格。XR2 取 F2 和 F1，并在相邻 LOD 复用它们。',17,INK)
    g.save(path)



def draw_route(path):
    # Pool squared errors before normalizing, never average per-frame dB here.
    with (HERE.parents[1]/'lf2_004r/analysis/buckets.csv').open(encoding='utf-8') as f:
        table = {(r['material'],r['lod']):float(r['net_pct'])
                 for r in csv.DictReader(f) if r['track']=='holdout'}
    assert len(table)==28 and abs(sum(table.values())-100)<1e-6
    g = Plot(427,'留出路线里，单链多出的误差来自哪里？',
             '每格为单链与完整双链的平方误差之差，占整条路线净差额的百分比。负值表示单链更准。')
    for j,label in enumerate(('0-1','1-2','2-3','3-4','4-5','5-6','6+')):
        x = 140+112*j
        g.text(x+54,123,'LOD '+label.replace('-','–'),17,MUTED,600,'middle')
        for i,(mat,title) in enumerate((('floor','石板路'),('weave','红布'),('column','立柱'),('crest','石雕'))):
            y = 140+i*56
            if not j:
                g.text(39,y+32,title,19,INK,600)
            value = table[mat,label]
            color = ('#9a3d1a' if value>30 else '#eea26d' if value>10 else '#f6d5b5' if value>3
                     else '#fbebd9' if value>0 else '#d6eae3' if value<0 else '#f1f4f3')
            g.rect(x,y,108,52,color)
            number = ('≈ 0' if abs(value)<.05 else f'{value:.1f}'.replace('-','−'))
            g.text(x+54,y+33,number,19,'#ffffff' if value>30 else INK,700 if value>10 else 500,'middle')
    g.text(38,402,'60 帧合并统计。石板路的 LOD 1–2 占目标像素的 34.5%，贡献了 51.7% 的净差额。',17,INK)
    g.save(path)


if __name__=='__main__':
    curves,mixes = compute()
    emit(HERE/'curves.csv',curves)
    emit(HERE/'mixes.csv',mixes)
    draw_lod(HERE/'scales.svg',curves)
    draw_layers(HERE/'layers.svg')
    draw_route(HERE/'route.svg')
    print('Verified 164 paired LOD records and 16 allocations')
