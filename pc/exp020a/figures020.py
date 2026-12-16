"""Deterministic SVG charts and a self-contained reader for the uploaded RGB8 frames."""
import json
from pathlib import Path

INK, MUTED, GRID = '#152d3f', '#496278', '#dbe4ed'
TEAL, RUST, BLUE = '#007867', '#aa432a', '#315cac'


def start(title, sub, h):
    return [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 960 {h}" width="960" height="{h}">',
            f'<title>{title}</title><desc>{sub}</desc>',
            f'<rect width="960" height="{h}" fill="#f9fbfd" rx="14"/>',
            '<g font-family="Arial, Noto Sans CJK SC, Microsoft Yahei, sans-serif">',
            text(34,43,title,24,INK,'start',700), text(34,74,sub,15,MUTED)]


def text(x,y,s,size=15,color=INK,align='start',weight=400):
    return (f'<text x="{x:.2f}" y="{y:.2f}" font-size="{size}" font-weight="{weight}" '
            f'text-anchor="{align}" fill="{color}">{s}</text>')


def line(x,y,w,h,stroke=GRID):
    return (f'<path d="M{x:.2f} {y:.2f} L{w:.2f} {h:.2f}" stroke="{stroke}" '
            'fill="none" stroke-width="1.2"/>')


def finish(folder, name, body):
    (folder/name).write_text('\n'.join([*body,'</g></svg>','']),encoding='utf8',newline='\n')


def figures(folder,mats,push,models):
    sizes = models.groupby('arm').feature_bytes.mean()
    a = start('相近纹理预算下，三份材质的判断并不相同',
              '整段视频评分差值  ·  G2 − B0  ·  每格取 5 个镜头 × 2 种抗锯齿设置的均值',432)
    for x,label in [(34,'G2 / B0'), (180,'G2 纹理节省'), (410,'石板路'),(620,'砂砾地面'),(830,'金属板')]:
        a.append(text(x,117,label,16,MUTED,'start' if x==34 else 'middle',600))
    for j,i in enumerate(range(6,10)):
        rows = mats[mats.pair==i].set_index('material')
        y = 155+62*j
        b,g = rows.iloc[0][['base','candidate']]
        savings = 100*(1-sizes[g]/sizes['B0_256'])
        a += [text(34,y+6,g[-3:]+' / '+b[-3:],17,INK,'start',600),
              text(180,y+6,f'{savings:.2f}%',17,INK,'middle')]
        for col,mat in enumerate(['stone_paving070','ground_068','metal_plates013']):
            x = 410+210*col
            v = rows.at[mat,'jod']
            fill,color = ('#d6eee8',TEAL) if v>0 else ('#f8e3dc',RUST)
            a.append(f'<rect x="{x-98}" y="{y-24}" rx="6" width="196" height="50" fill="{fill}"/>')
            a += [text(x-80,y+7,f'{v:+.3f}',21,color,'start',700),
                  text(x+80,y+6,str(rows.at[mat,'jod_wins'])+'/10',15,color,'end')]
    a += [text(34,405,'绿色表示单链 JOD 更高，橙色表示双链更高。右侧数字为单链胜出的条件数。节省相对 B0 256。',15,MUTED)]
    finish(folder,'materials.svg',a)
    b = start('镜头拉远时，单链的渲染 PSNR 优势消失',
              '逐帧渲染 PSNR 差值  ·  G2 − B0（dB）  ·  3 份材质和 2 种抗锯齿设置等权平均',460)
    def x(lod):
        return 86+(lod-.75)/1.75*836
    def y(db):
        return 299-72*db
    for tag in [.75,1,1.5,2,2.5]:
        b += [line(x(tag),132,x(tag),387),text(x(tag),410,str(tag),15,MUTED,'middle')]
    for val in [-1,0,1,2]:
        b += [line(86,y(val),922,y(val),GRID if val else MUTED),
              text(66,y(val)+5,str(val),15,MUTED,'end')]
    for label,color,i,l in [('历史  G2 / B0',MUTED,1,86),('重训  G2 256 / B0 256',BLUE,2,317),
                            ('相近预算  G2 224 / B0 197',TEAL,8,605)]:
        pts = ' '.join(f'{x(lod):.2f},{y(db):.2f}' for lod,db in zip(push.lod,push[f'pair{i}']))
        b += [f'<polyline points="{pts}" stroke="{color}" stroke-width="3" fill="none" stroke-linejoin="round"/>',
              f'<rect x="{l}" y="103" width="26" height="4" fill="{color}"/>',
              text(l+35,110,label,16,color,'start',600)]
    b.append(text(500,442,'源纹理 LOD    /    从近到远，共 49 帧',15,MUTED,'middle'))
    finish(folder,'push.svg',b)


def viewer(path,o,d,clips,gpu):
    images = {'|'.join([s.material,s.arm,s.scene,str(s.frame)]):s.rgb8
              for s in d['samples'].itertuples()}
    scores = {'|'.join(key):[round(v,5) for v in r.iloc[:3]] for key,r in clips.iterrows()}
    static = d['models'].groupby('arm')[['feature_bytes','bpp']].mean().to_dict('index')
    timing = {str(int(i)):dict(zip(sub.scene,sub.delta_ms)) for i,sub in
              gpu[gpu.suite=='single'].groupby('pair')}
    payload = dict(rgb=images,pairs=o['pairs'],names=o['names'],clips=scores,
                   static=static,ms=timing)
    root = Path(__file__).resolve().parent
    template = (root/'viewer020.html').read_text(encoding='utf-8')
    for key in ['materials','push']:
        template = template.replace('<!--'+key+'-->',(root/'analysis'/(key+'.svg')).read_text(encoding='utf8'))
    page = template.replace('/*DATA*/',json.dumps(payload,separators=(',',':'),allow_nan=False))
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(page,encoding='utf8',newline='\n')
    print('Viewer:',path)
