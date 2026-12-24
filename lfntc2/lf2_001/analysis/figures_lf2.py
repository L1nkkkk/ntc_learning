"""Static, deterministic scientific plots for the Markdown report."""
from math import log2
from statistics import mean
from xml.sax.saxutils import escape

INK,MUTED,GRID = '#122b42','#4e6474','#dce6ec'
BLUE,TEAL,ORANGE = '#2757a1','#00796c','#ab4b18'
FONT = "Arial, Noto Sans CJK SC, Microsoft YaHei, PingFang SC, sans-serif"


class Plot:
    def __init__(self,height,title,description):
        self.data = [
            f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 960 {height}" width="960" height="{height}">',
            f'<title>{escape(title)}</title><desc>{escape(description)}</desc>',
            f'<rect width="960" height="{height}" fill="#fff"/>',
            f'<g font-family="{FONT}">',
        ]
        self.text(36,44,title,26,INK,700)
        self.text(36,76,description,17,MUTED)

    def text(self,x,y,label,size=16,color=MUTED,bold=400,anchor='start'):
        self.data.append(f'<text x="{x:.2f}" y="{y:.2f}" font-size="{size}" fill="{color}" '
                         f'font-weight="{bold}" text-anchor="{anchor}">{escape(label)}</text>')

    def rect(self,x,y,w,h,fill):
        self.data.append(f'<rect x="{x:.2f}" y="{y:.2f}" width="{w:.2f}" height="{h:.2f}" fill="{fill}"/>')

    def line(self,points,color=GRID,width=1,dash='none'):
        coords = ' '.join(f'{x:.2f},{y:.2f}' for x,y in points)
        self.data.append(f'<polyline fill="none" stroke="{color}" stroke-width="{width}" '
                         f'stroke-dasharray="{dash}" stroke-linejoin="round" points="{coords}"/>')

    def dot(self,x,y,color,r=4):
        self.data.append(f'<circle cx="{x:.2f}" cy="{y:.2f}" r="{r}" fill="{color}"/>')

    def legend(self,x,y,label,color,dash='none'):
        self.line([(x,y-6),(x+35,y-6)],color,3.5,dash)
        self.text(x+45,y,label,17,INK,600)

    def save(self,path):
        path.write_bytes(('\n'.join(self.data+['</g>','</svg>'])+'\n').encode('utf8'))


def timeplot(path,rows):
    chart = Plot(332,'同为 3,000 步，主要节省来自浮点训练',
                 '每套 1K 材质的平均用时（秒）  ·  石板路与立柱各三轮  ·  计至 Godot 读回验收')
    colors = (BLUE,TEAL,'#98aeba')
    for x,title,color in zip((38,220,453),('联合训练','BC7 编码与验证','读入、导出与读回'),colors):
        chart.rect(x,103,16,16,color)
        chart.text(x+24,118,title,17,INK)
    X = lambda s: 170+7.35*s
    for tick in (0,20,40,60,80,100):
        color = ORANGE if tick==60 else GRID
        x = X(tick)
        chart.line([(x,146),(x,282)],color,1.5,'4 5' if tick==60 else 'none')
        chart.text(x,308,str(tick)+(' 秒目标' if tick==60 else ''),16,
                   ORANGE if tick==60 else MUTED,500,'middle')
    for tag,text,y in (('reference-base','旧版 Base',160),('main-base','Graph + Base',224)):
        rec = [r for r in rows if r['tag']==tag]
        total = mean(z['through_accept'] for z in rec)
        train,codec = [mean(z[k] for z in rec) for k in ('joint','codec_validation')]
        chart.text(36,y+30,text,18,INK,600)
        start = 0
        for dur,color in zip((train,codec,total-train-codec),colors):
            chart.rect(X(start),y,X(dur)-X(0),46,color)
            if dur>9:
                chart.text(X(start+dur/2),y+30,f'{dur:.2f}',18,'#ffffff',700,'middle')
            start += dur
        chart.text(X(total)+12,y+30,f'{total:.2f}',21,INK,700)
    chart.save(path)


def lodplot(path,rows):
    chart = Plot(463,'单链在近景领先，最大差距出现在 LOD 2',
                 '相对双链 B0 的九通道 PSNR 差值（dB）  ·  4 套材质 × 2 个种子  ·  Godot Vulkan 留出集')
    chart.legend(38,115,'Graph + Base',BLUE,'9 5')
    chart.legend(255,115,'Graph + ALC',TEAL)
    chart.text(908,115,'正值表示单链更好',16,MUTED,400,'end')
    X,Y = lambda v: 78+163*v,lambda v: 246-69*v
    chart.rect(X(1),141,X(3)-X(1),290,'#fef4e9')
    for i in (-2,-1,0,1):
        chart.line([(X(0),Y(i)),(X(5),Y(i))],MUTED if i==0 else GRID,1.4)
        chart.text(60,Y(i)+6,f'{i:+d}' if i else '0',17,INK,400,'end')
    for i in range(6):
        chart.line([(X(i),142),(X(i),431)],GRID,1)
        chart.text(X(i),450,str(i),17,MUTED,500,'middle')
    chart.text(917,450,'LOD',16)
    table = {(z['tag'],z['lod']):z['psnr'] for z in rows if z['material']=='all'}
    for tag,color,dash in [('main-base',BLUE,'9 5'),('main-alc',TEAL,'none')]:
        diff = [table[tag,i/8]-table['b0',i/8] for i in range(41)]
        points = [(X(i/8),Y(v)) for i,v in enumerate(diff)]
        chart.line(points,color,3.5,dash)
        for x,y in points[::8]:
            chart.dot(x,y,color,4)
        is_base = tag=='main-base'
        chart.text(X(0)+2,Y(diff[0])+(40 if is_base else -14),f'{diff[0]:+.2f}',17,color,600)
        chart.text(X(5)-3,Y(diff[-1])+(26 if is_base else -14),f'{diff[-1]:+.2f}',17,color,600,'end')
        chart.text(X(2)+(-11 if is_base else 11),Y(diff[16])+(30 if is_base else 22),
                   f'{diff[16]:+.2f}',17,color,700,'end' if is_base else 'start')
    chart.save(path)


def longplot(path,rows):
    chart = Plot(430,'石板路从 3,000 步延长到 24,000 步，部署质量未提升',
                 '同一验证集的 Q35（dB）  ·  种子 0  ·  同一条轨迹的七个检查点  ·  横轴为对数刻度')
    X,Y = lambda v: 78+746*log2(v/500)/log2(48),lambda v: 384-35*(v-43)
    steps = [500,1000,1500,3000,6000,12000,24000]
    tags = ['fast1','fast2','short','main','long1','long2','long3']
    for i in (44,46,48,50):
        chart.line([(X(500),Y(i)),(X(24000),Y(i))])
        chart.text(58,Y(i)+6,str(i),17,INK,400,'end')
    for step in steps:
        chart.line([(X(step),121),(X(step),388)],GRID,1,'4 5')
        chart.text(X(step),411,f'{step:,}',16,MUTED,400,'middle')
    chart.text(921,411,'步',16,MUTED,400,'end')
    d = {(r['tag'],r['stage']):r['q35'] for r in rows if r['material']=='floor' and r['seed']=='0'}
    for stage,label,color,dash in [('fp32','FP32 浮点',BLUE,'none'),('final','ALC 部署',TEAL,'none'),
                                     ('fast','直接 fast',ORANGE,'6 5')]:
        vals = [d[tag+'-alc',stage] for tag in tags]
        pts = [(X(a),Y(b)) for a,b in zip(steps,vals)]
        chart.line(pts,color,3,dash)
        for xx,yy in pts:
            chart.dot(xx,yy,color)
        y = Y(vals[-1]) + {'final':-8,'fast':10}.get(stage,0)
        chart.text(840,y-4,label,16,color,600)
        chart.text(840,y+17,f'{vals[-1]:.2f}',17,color,700)
        if stage=='final':
            chart.text(pts[-2][0],pts[-2][1]-13,f'{vals[-2]:.2f}',17,color,600,'middle')
    chart.save(path)


def render(folder,tables):
    timeplot(folder/'time.svg',tables['timing'])
    lodplot(folder/'lod.svg',tables['lods'])
    longplot(folder/'long.svg',tables['stages'])
