"""Small SVG figures, with labels as selectable text. No fitted trend or speed estimate."""
from html import escape

INK,GRAY,GRID = '#183445','#4a6577','#dbe5e9'
GREEN,BLUE = '#007864','#3459a6'
R,S = '#135b9a','#b74b1c'


class Chart:
    def __init__(self,title,subtitle,height=407):
        self.lines = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 960 {height}" '
                      f'width="960" height="{height}" role="img" aria-label="{escape(title)}">',
                      f'<title>{escape(title)}</title><rect width="960" height="{height}" fill="#fff"/>',
                      '<g font-family="Inter,Arial,Noto Sans CJK SC,Microsoft YaHei,sans-serif">']
        self.txt(28,37,title,23,INK,'start',700)
        self.txt(28,64,subtitle,15,GRAY,'start')

    def txt(self,x,y,t,size=15,color=GRAY,align='middle',weight=400):
        self.lines.append(f'<text x="{x:.1f}" y="{y:.1f}" text-anchor="{align}" fill="{color}" '
                          f'font-size="{size}" font-weight="{weight}">{escape(str(t))}</text>')

    def line(self,a,b,c,d,color=GRID,width=1):
        self.lines.append(f'<path d="M{a:.1f} {b:.1f} L{c:.1f} {d:.1f}" stroke="{color}" stroke-width="{width}"/>')

    def box(self,x,y,w,h,color):
        self.lines.append(f'<rect x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" fill="{color}" rx="2"/>')

    def dot(self,x,y,color,r=5):
        self.lines.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{r}" fill="{color}" stroke="white" stroke-width="1.4"/>')

    def write(self,path):
        path.write_text('\n'.join(self.lines+['</g></svg>','']),encoding='utf8',newline='\n')


def direction(out,rows):
    c = Chart('同一批 R2 网格，首次反转出现在 QAT 候选','验证集 Q35 差值（dB）  ·  正值为 G2 领先，负值为 B0 领先')
    d = {(x['tag'],x['stage']):x['q35'] for x in rows}
    y = lambda v:238-52*v
    for v in [-1,0,1,2]:
        c.line(66,y(v),932,y(v),GRAY if not v else GRID,1.3 if not v else 1)
        c.txt(48,y(v)+5,v,14)
    for i,(key,name) in enumerate(zip(('float','fp16','u8','fast','qat','selected','refit','vulkan'),
                                      ('浮点','FP16 头','U8 网格','BC7 fast','全用 QAT','逐块选择','回拟合','Vulkan'))):
        x = 121+i*107
        v = d['G2R2',key]-d['B0R2',key]
        color = BLUE if v<0 else GREEN
        c.box(x-30,min(y(0),y(v)),60,abs(v)*52,color)
        c.txt(x,y(v)+(-9 if v>0 else 20),f'{v:+.3f}',16,color,weight=700)
        c.txt(x,351,name,15,INK)
    c.txt(28,388,'逐块选择使用 128² 个 UV，从 fast 出发比较全部候选。全用 QAT 是独立对照。',14,GRAY,'start')
    c.write(out/'stages.svg')


def by_lod(out,rows):
    c = Chart('近景 G2 领先，较粗的尺度 B0 领先','最终留出集  ·  R2  ·  九通道 PSNR 差值（G2 − B0，dB）')
    x = lambda a:75+167*a
    y = lambda a:200-33*a
    rows = [v for v in rows if v['domain']=='held' and v['recipe']=='R2']
    c.box(x(0),y(3),835,99,'#f0f9f6')
    c.box(x(0),y(0),835,132,'#f3f6fd')
    for i in range(-4,4):
        c.line(x(0),y(i),x(5),y(i),GRAY if i==0 else GRID)
        c.txt(51,y(i)+5,i,14)
    for i in range(6):
        c.line(x(i),y(3),x(i),y(-4))
        c.txt(x(i),355,i,15,INK)
    for a,b in zip(rows,rows[1:]):
        c.line(x(a['lod']),y(a['gap']),x(b['lod']),y(b['gap']),INK,2.1)
    for a in rows:
        c.dot(x(a['lod']),y(a['gap']),GREEN if a['gap']>0 else BLUE,5 if a['lod']%1==0 else 3.7)
    for a,dx,dy in [(max(rows,key=lambda v:v['gap']),0,-11),(min(rows,key=lambda v:v['gap']),0,22)]:
        c.txt(x(a['lod'])+dx,y(a['gap'])+dy,f"{a['gap']:+.3f}",16,GREEN if dy<0 else BLUE,weight=700)
    c.txt(28,388,'横轴为源 LOD。大点为 6 个整数端点，小点为计入 Q35 的 35 个内点。',14,GRAY,'start')
    c.write(out/'lod.svg')


def timeplots(out,arch,curves):
    c = Chart(f'{arch}  ·  质量与记录用时','验证 Q35（dB）  ·  两幅图使用独立纵轴。右图为各部署点实际记录的阶段耗时之和。',430)
    for i,(color,t) in enumerate([(R,'R 随机'),(S,'S 排列')]):
        c.dot(728+i*112,28,color,6)
        c.txt(741+i*112,34,t,15,color,'start',700)
    for j in [0,1]:
        ox = 80+462*j
        points = [(r['path'][2:],int(r['step']),float(r['measured_phase_sum_s' if j else 'float_s']),
                   float(r['vulkan_db' if j else 'float_db'])) for r in curves
                  if r['path'].startswith(arch) and (not j or r['vulkan_db'])]
        a,b = (100,225) if j else (0,205)
        lo,hi = ((42.4,42.7) if arch=='G2' else (43.4,43.6)) if j else ((38,44) if arch=='G2' else (38,41))
        ticks = (3 if arch=='G2' else 4) if j else 3
        x = lambda sec:ox+374*(sec-a)/(b-a)
        y = lambda db:330-193*(db-lo)/(hi-lo)
        c.txt(ox,105,'浮点训练 + 编码与验收' if j else '浮点训练',18,INK,'start',700)
        for i in range(ticks+1):
            value = lo+(hi-lo)*i/ticks
            c.line(ox,y(value),ox+374,y(value))
            c.txt(ox-10,y(value)+5,f'{value:.2f}' if j else f'{value:g}',14,GRAY,'end')
        for tick in ([100,125,150,175,200,225] if j else [0,50,100,150,200]):
            c.txt(x(tick),356,tick,14)
        for order,step,sec,db in points:
            color = R if order=='R' else S
            c.dot(x(sec),y(db),color,6 if j else (7.8 if order=='R' else 4.5))
            if j:
                offset = 1 if sec<150 else -1
                c.txt(x(sec)+14*offset,y(db)+5,f'{order}{step//1500}  {db:.3f}',14,color,
                      'start' if offset>0 else 'end',700)
            elif order=='R':
                top = min(y(val) for _,k,_,val in points if k==step)
                c.txt(x(sec),top-13,step,13,GRAY)
        c.txt(ox+187,380,'秒',14)
    c.txt(28,410,'左图标注训练步数。记录含诊断，未计入全部读写和初始化开销，不用于认定同质量加速。',14,GRAY,'start')
    c.write(out/(arch+'.svg'))


def draw(out,tables,curves):
    direction(out,tables['codec'])
    by_lod(out,tables['lod'])
    for arch in ('B0','G2'):
        timeplots(out,arch,curves)
