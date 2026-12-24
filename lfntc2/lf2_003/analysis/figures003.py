"""Static figures from formal readbacks. Uses the repository's LF2-001 SVG writer."""
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'lf2_001/analysis'))
from figures_lf2 import Plot, BLUE, TEAL, ORANGE, GRID, INK, MUTED


def gains(path,rows):
    g = Plot(552,'单链在追加 1,500 步时已超过本轮 B0 的平均 Q35',
             'Godot Vulkan  ·  四套 1K 材质等权  ·  同一列都减去 B0，单位 dB  ·  正值表示单链更高')
    by = {r['model']:r for r in rows}
    base = by['b0']
    entries = [('s0','预训练结束'),('s1500','再训 1,500 步'),('s3000','再训 3,000 步'),
               ('s6000','再训 6,000 步'),('joint','联合训练 Joint'),('delta','原图差分 Delta'),
               ('self','同结构教师'),('base_t','T-Base 教师'),('large_t','T-Large 教师')]
    x = lambda v: 322+213*v
    g.text(36,119,'单链方案，均用 ALC',17,INK,600)
    for pos,txt in [(656,'Δ Q35'),(781,'Δ LOD 0'),(916,'Δ LOD 2')]:
        g.text(pos,119,txt,17,INK,600,'end')
    g.rect(22,302,916,40,'#e5f5ef')
    g.line([(28,131),(932,131)])
    g.line([(28,298),(932,298)])
    g.line([(x(0),132),(x(0),507)],'#8399aa',1.6)
    g.text(x(0),119,'B0',15,MUTED,600,'middle')
    for i,(a,label) in enumerate(entries):
        y = 155+41*i
        g.text(36,y+5,label,17,INK,700 if i==4 else 400)
        ds = [by[a+'-alc'][k]-base[k] for k in ('q35','lod0','lod2')]
        color = TEAL if i==4 else ORANGE if ds[0]<0 else BLUE if i<4 else '#7691a7'
        g.rect(min(x(0),x(ds[0])),y-8,abs(x(ds[0])-x(0)),16,color)
        for v,xp in zip(ds,(656,781,916)):
            g.text(xp,y+6,f'{v:+.3f}',17,ORANGE if v<0 else INK,700 if i==4 else 400,'end')
    g.text(36,533,'后五行都从追加 6,000 步的同一快照开始。各分支重新量化，训练步数不累加。',16)
    g.save(path)


def details(path,rows):
    g = Plot(594,'红布和石板路在 LOD 2 附近仍有损失',
             'Joint + ALC 减 B0，单位 dB  ·  各图横轴为源纹理 LOD  ·  橙色点表示低于 B0')
    for j,(name,label) in enumerate([('weave','红布'),('column','立柱'),('floor','石板路'),('crest','石雕')]):
        a = [v for v in rows if v['material']==name]
        left,top = 72+459*(j%2),146+242*(j//2)
        X = lambda v: left+76*v
        Y = lambda v: top+115-23*v
        g.text(left-34,top-20,label,20,INK,700)
        change = a[16]['change']
        g.text(left+380,top-20,f'LOD 2    {change:+.3f} dB',17,ORANGE if change<0 else TEAL,600,'end')
        g.rect(X(1.75),Y(5),38,161,'#eff5f9')
        for tick in (-2,0,2,4):
            g.line([(left,Y(tick)),(X(5),Y(tick))],GRID if tick else '#7990a2',1 if tick else 1.5)
            g.text(left-12,Y(tick)+5,str(tick),15,MUTED,400,'end')
        for k in range(6):
            g.text(X(k),Y(-2)+24,str(k),15,MUTED,400,'middle')
        g.line([(X(t['lod']),Y(t['change'])) for t in a],BLUE,2.8)
        for t in a:
            v = t['change']
            if v<0 or t['lod']==2:
                g.dot(X(t['lod']),Y(v),ORANGE if v<0 else TEAL,5 if t['lod']==2 else 3.1)
    g.save(path)


def teachers(path,rows):
    g = Plot(425,'加入大教师后，Q35 与原图差分组接近',
             '配对 Q35 差值，单位 dB  ·  点为四材质均值，线段为 95% 空间重采样区间')
    pairs = [('delta','joint','原图差分 − Joint'),('self','delta','同结构教师 − 原图差分'),
             ('base_t','delta','T-Base − 原图差分'),('large_t','delta','T-Large − 原图差分'),
             ('base_t','joint','T-Base − Joint'),('large_t','joint','T-Large − Joint')]
    x = lambda val: 656+1610*val
    for v in (-.2,-.1,0,.05):
        g.line([(x(v),119),(x(v),359)],GRID if v else MUTED,1 if v else 1.6)
        g.text(x(v),111,'0' if not v else f'{v:+.2f}',15,MUTED,400,'middle')
    g.text(36,111,'对照，两边均用 ALC',16,INK,600)
    g.text(918,111,'平均差值',16,INK,600,'end')
    for i,(a,b,txt) in enumerate(pairs):
        row, = [r for r in rows if r['material']=='mean' and r['metric']=='q35'
                and r['arm']==a+'-alc' and r['reference']==b+'-alc']
        color = ORANGE if row['hi']<0 else BLUE
        y = 143+39*i
        g.text(36,y+6,txt,17,INK)
        g.line([(x(row['lo']),y),(x(row['hi']),y)],color,3)
        for v in (row['lo'],row['hi']):
            g.line([(x(v),y-5),(x(v),y+5)],color,1.6)
        g.dot(x(row['change']),y,color,5.8)
        g.text(918,y+6,f"{row['change']:+.4f}",17,color,600,'end')
    g.text(36,400,'每种材质训练一个种子。区间只描述本批材质内的空间采样波动。',16)
    g.save(path)


def render(out,tables):
    gains(out/'gains.svg',tables['summary'])
    details(out/'lod.svg',tables['lods'])
    teachers(out/'teachers.svg',tables['paired'])
