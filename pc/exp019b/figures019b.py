"""Generate report figures using the same SVG writer as earlier PC experiments."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'ntc_lab/reports'))
from exp012.figures import Chart, GRID, INK, SUB, PAPER

BLUE, TEAL, RUST = '#225c97', '#007460', '#aa431b'
PALE, SAND = '#e8f5f1', '#fff0e6'
G, S, L, T = 'group_rank2', 'switch_vec4', 'level_rank2', 'group_twice'
SCENES = [('ramp','连续 0–5'),('lod_0.0','固定 0'),('lod_0.5','固定 0.5'),
          ('lod_1.5','固定 1.5'),('lod_2.5','固定 2.5'),('random_uv','随机 UV · 0.5'),
          ('tiled_01','0 / 1 分块'),('mixed_01','0 / 1 交错'),
          ('tiled_50','0.5 / 1.5 分块'),('mixed_50','0.5 / 1.5 交错')]


def dot(c,x,y,col,r=5.3):
    c.lines.append(f'<circle cx="{x:.2f}" cy="{y:.2f}" r="{r}" fill="{col}"/>')


def square(c,x,y,col):
    c.bar(x-4.8,y-4.8,x+4.8,y+4.8,col)


def budget(path, frame):
    c = Chart('三路版在 8 个场景进入预算，六端点版在 9 个场景进入预算',632)
    c.text(30,77,'RTX 5060   /   1440p   /   相对 B0 的配对耗时中位差，单位 ms   /   每个场景 144 对，越低越好',16,SUB)
    dot(c,37,111,TEAL)
    c.text(52,117,'三路 Rank2',17,TEAL,bold=True)
    square(c,225,111,BLUE)
    c.text(241,117,'六端点预合并',17,BLUE,bold=True)
    c.line(439,100,439,121,RUST,2)
    c.text(451,117,'预算 +0.10 ms',16,RUST)
    x = lambda v: 199+3030*v
    c.bar(22,167,938,206,PALE)
    for i in (3,9):
        c.bar(22,167+41*i,938,206+41*i,SAND)
    for v in (0,.05,.10,.15):
        col = RUST if v==.1 else SUB
        c.line(x(v),164,x(v),578,RUST if v==.1 else GRID,2 if v==.1 else 1)
        c.text(x(v),151,f'{v:.2f}',16,col,'middle')
    c.text(30,151,'LOD 与排列',16,SUB)
    c.text(810,151,'三路',16,TEAL,'end',True)
    c.text(923,151,'六端点',16,BLUE,'end',True)
    for i,(name,label) in enumerate(SCENES):
        a,b = (frame.loc[(name,k),'diff_ms_median'] for k in [G,S])
        y = 186+41*i
        c.text(30,y+6,label,17,INK,bold=i in (0,3,9))
        c.line(x(a),y-4,x(b),y+4,'#95aebd',2.2)
        square(c,x(b),y+4,BLUE)
        dot(c,x(a),y-4,TEAL)
        for xx,val,color in [(810,a,TEAL),(923,b,BLUE)]:
            c.text(xx,y+6,f'{val:+.4f}',17,color,'end',True)
    c.line(30,588,930,588)
    c.text(30,615,'浅橙色标出三路版超预算的场景。固定 1.5 时六端点版更快，0.5 与 1.5 交错时三路版更快。',16,SUB)
    c.save(path)


def paired_blocks(path, frame):
    c = Chart('连续 LOD 的差距不到 2 微秒，交错场景的收益约为 29 微秒',518)
    c.text(30,77,'三路 Rank2 减六端点预合并   /   每个点为单份材质、单批 16 个配对差的中位数   /   单位 μs',16,SUB)
    for x,name,col in [(39,'Stone',BLUE),(180,'Ground',TEAL),(335,'Metal',RUST)]:
        dot(c,x,111,col,4.7)
        c.text(x+13,117,name,16,col,bold=True)
    c.text(928,117,'各列独立刻度，负值表示三路更快',16,SUB,'end')
    cols = [('ramp','连续 0–5',0,1.5),('mixed_50','交错 0.5 / 1.5',-30,-28),
            ('lod_1.5','固定 1.5',50,65)]
    for i,(scene,label,start,end) in enumerate(cols):
        left = 136+i*272
        x = lambda v: left + 218*(v-start)/(end-start)
        c.text(left+109,164,label,17,INK,'middle',True)
        for tick in (start,(start+end)/2,end):
            c.text(x(tick),196,f'{tick:g}',15,SUB,'middle')
            c.line(x(tick),207,x(tick),450)
        cell = frame.loc[frame.scene.eq(scene)].set_index(['material','suite'])
        for j,(mat,col) in enumerate([('stone_paving070',BLUE),('ground_068',TEAL),('metal_plates013',RUST)]):
            for k in range(3):
                y = 218+26*(j*3+k)
                v = cell.loc[(mat,f'block_{k+1}'),'group_rank2_vs_switch_vec4_ms']*1000
                if i==0:
                    c.text(30,y+5,f'{["Stone","Ground","Metal"][j]}  /  {k+1}',15,col)
                c.line(left,y,left+218,y,'#eaf0f4')
                dot(c,x(v),y,col,5.0)
    c.line(30,462,930,462)
    c.text(30,493,'三个场景中，九个材质与批次组合各自的差值方向一致。每列表示同一次 GPU 会话内的重复测量。',16,SUB)
    c.save(path)


def layout(path, data):
    c = Chart('LOD 比例相同，交错访问的代价取决于怎样选择权重',502)
    c.text(30,77,'分块每 8 列切换，交错每 2 列切换。每个色块代表 1 列，深浅区分两档 LOD。',16,SUB)
    for left, name, span in [(30,'分块',8),(505,'交错',2)]:
        c.text(left,129,name,17,INK,bold=True)
        for j in range(16):
            x = left+63+j*21
            c.bar(x,101,x+19,143,BLUE if (j//span)%2==int(span==2) else '#a2c9ea')
        c.line(left+230,97,left+230,148,INK,1.5)
    c.text(30,184,'相对分块排列的耗时增幅   /   先按材质和批次比较两个场景的中位数，再对 9 个增幅取中位数',16,SUB)
    c.bar(22,241,938,285,PALE)
    for left,title,key in [(238,'0 与 1 · 同组','pair_01'),(608,'0.5 与 1.5 · 组内与跨组','pair_50')]:
        c.text(left,226,title,17,INK,bold=True)
        for k in (0,30,60):
            c.line(left+3.5*k,242,left+3.5*k,417,GRID)
        for i,(v,label,col) in enumerate([(G,'三路 Rank2',TEAL),(L,'六路 Rank2',INK),
                                          (S,'六端点预合并',BLUE),(T,'三路强制双解码',INK)]):
            delta = data.loc[(key,v)]
            y = 263+i*44
            if left==238:
                c.text(30,y+6,label,17,col,bold=i==0)
            c.bar(left,y-8,left+delta*3.5,y+8,col)
            c.text(left+314,y+6,f'{delta:+.2f}%',17,col,'end',i==0)
    c.line(30,430,930,430)
    c.text(30,459,'0 与 1 共享一组权重。选择三路后，两种排列耗时几乎相同。',16,SUB)
    c.text(30,483,'交错 0.5 与 1.5 时，部分像素还需要第二组特征，三路版仍然存在额外开销。',16,SUB)
    c.save(path)


def draw(folder,costs,blocks,layouts):
    main = costs[costs.material.eq('all')].set_index(['scene','variant'])
    budget(folder/'budget.svg',main)
    paired_blocks(folder/'paired_blocks.svg',blocks)
    layout(folder/'layout.svg',layouts.groupby(['pattern','variant']).change_pct.median())
