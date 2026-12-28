"""Recompute EXP-028 from the sealed data. Needs NumPy. --figures adds matplotlib."""
from hashlib import sha256
from pathlib import Path
import argparse
import csv
import json

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
PIN = 'de92292609aa1d400b4e370eaf90fbfb841b7e29d6b492c2bb6ee1bd629f5ff0'
BC, B, X, F, D = ARMS = ('bc7','b0_full','shift_xr2','FR0','FR3')
LABEL = {BC:'3×BC7', B:'B0', X:'Shift XR2', F:'FR0', D:'FR3'}
ROUTES = ('walk','holdout')
med = np.median


def load():
    def checked(name,h):
        bits = (ROOT/'data'/name).read_bytes().replace(b'\r\n',b'\n')
        if sha256(bits).hexdigest()!=h:
            raise ValueError('Wrong EXP-028 receipt for '+name)
        return json.loads(bits)
    manifest = checked('manifest.json',PIN)
    return manifest['run']['recipe'],checked('raw.json',manifest['raw'])


def write(path,rows):
    with path.open('w',encoding='utf-8',newline='') as f:
        out = csv.DictWriter(f,fieldnames=rows[0].keys(),lineterminator='\n')
        out.writeheader()
        for r in rows:
            out.writerow({k:round(float(x),6) if isinstance(x,(np.floating,float)) else x for k,x in r.items()})


def label(a,n=21):
    return a if a==BC else f'{a}-{n}'


def psnr(sse,pixels):
    return -10*np.log10(np.maximum(1.e-12,sse/(pixels*3.*255**2)))


def compute(data,names,out):
    rd = data['compute']
    tags = rd[names[0]]['labels']
    patterns = rd[names[0]]['patterns']
    us = np.zeros((len(names),9,len(patterns),len(tags)))
    for n,name in enumerate(names):
        for i,p,arm,t in rd[name]['timings']:
            us[n,i,p-1,tags.index(arm)] = t/1000.
        np.testing.assert_allclose(med(us[n],axis=0),rd[name]['median_us'])
    if np.any(us<=0):
        raise ValueError('Missing Vulkan timings')
    rows = []
    for j,mode in enumerate(patterns):
        t = us[:,:,j,:]
        for i,a in enumerate(tags):
            cost = t[:,:,i]
            ratio = med((cost/t[:,:,tags.index(B)]-1)*100,axis=1)
            rows.append(dict(mode=mode,shader=a,median_us=med(med(cost,axis=1)),
                paired_vs_B0_pct=med(ratio),materials_within_30pct=int((ratio<=30).sum()),
                paired_vs_FR3_us=med(med(cost-t[:,:,tags.index(D)],axis=1))))
    write(out/'kernels.csv',rows)
    ramp = us[:,:,patterns.index('ramp'),:]
    for a,b in [('FR1',D),('FR3_AF6','FR3_dual')]:
        x,y = (ramp[:,:,tags.index(k)] for k in (a,b))
        print(a,b,'paired %',med(med((x/y-1)*100,axis=1)),'wins',int((x<y).sum()),'/',x.size)
    rows = []
    for name in names:
        item = data['materials'][name]
        for a in ARMS:
            info = rd[name]['arms'][a]
            db = -10*np.log10(np.maximum(info['mse'],1.e-12))
            q = db[np.arange(41)%8!=0].mean()
            np.testing.assert_allclose(q,info['q35'])
            model = item['models'][a]
            rows.append(dict(name=name,slot=item['slot'],arm=a,origin=model.get('origin','direct'),
                lod0=db[0],q35=q,normal95=info['normal95'],
                **{f'inner_{i}_{i+1}':db[8*i+1:8*i+8].mean() for i in range(5)},
                fp32_q35=model.get('codec',{}).get('fp32',{}).get('q35',''),
                last_attempt_s=model.get('seconds_this_attempt','')))
    write(out/'materials.csv',rows)
    return rows


def scenes(data,cfg,out):
    rows,paired = [],[]
    for width,height in cfg['sizes']:
        rounds = data['viewport'][str(width)]
        for path in ROUTES:
            pix = np.array(data['coverage'][str(width)]['pixels'][path])
            def times(a,n):
                return np.stack([np.percentile(np.array(x['runs'][label(a,n)][path]['samples'])[:,1],
                                               [50,95])*1000 for x in rounds])
            ref = times(BC,0)
            for a in ARMS:
                for n in ([0] if a==BC else cfg['stages']):
                    z = times(a,n)
                    diff,pct = z-ref,(z/ref-1)*100
                    counts = pix[:,:n,:].sum(2)
                    rows.append(dict(width=width,route=path,arm=a,slots=n,
                        visible=(counts>0).sum(1).mean(),
                        decoded_pct=pix[:,:n,:6].sum((1,2)).mean()*100/(width*height),
                        p50_us=med(z[:,0]),p95_us=med(z[:,1]),delta_p50_us=med(diff[:,0]),
                        delta_p95_us=med(diff[:,1]),delta_p50_pct=med(pct[:,0]),
                        delta_p95_pct=med(pct[:,1]),min_p50_pct=pct[:,0].min(),max_p50_pct=pct[:,0].max(),
                        rounds_within_3pct=(pct[:,0]<=3).sum()))
                if a!=BC:
                    before,after = times(a,18),times(a,21)
                    for i,run in enumerate(rounds):
                        paired.append(dict(width=width,route=path,arm=a,round=i+1,
                            extra_pixels=int(pix[:,18:,:].sum()),order18=run['order'].index(label(a,18))+1,
                            order21=run['order'].index(label(a,21))+1,p50_18_us=before[i,0],
                            p50_21_us=after[i,0],delta_p50_us=after[i,0]-before[i,0],
                            delta_p95_us=after[i,1]-before[i,1]))
    write(out/'viewport.csv',rows)
    write(out/'paired18_21.csv',paired)
    return rows


def attribution(data,names,out):
    """Pixel-domain substitution only. Do not infer mixed-material timing."""
    cap = data['quality']
    def error(k,a):
        return np.array([f[label(a)]['target'] for f in cap['frames'][k]],dtype=np.float64)
    def pixels(k):
        return np.array(cap['mask']['pixels'][k]).sum(2)
    # Freeze the largest recoverable SSE on walk. Test the same slot on all other views.
    slot = int(np.argmax((error('walk',X)-error('walk',BC)).sum(0)))
    chosen = names[slot]
    print('Exploratory direct BC7 slot selected on walk:',chosen)
    stats,screen,storage = [],[],[]
    for track in (*ROUTES,'atrium','fabric','weave','crest','floor'):
        p = pixels(track)
        base = error(track,B)
        direct = error(track,BC)
        for a in ARMS:
            e = error(track,a)
            proxy = e.copy()
            proxy[:,slot] = direct[:,slot]
            screen.append(dict(view=track,arm=a,measured_psnr=psnr(e.sum(),p.sum()),
                bc7_slot=chosen,slot_pixel_pct=p[:,slot].sum()*100/p.sum(),
                estimated_mix_psnr=psnr(proxy.sum(),p.sum()),
                estimated_frames_over_B0=(proxy.sum(1)<base.sum(1)).sum(),frames=len(p)))
            if track in ROUTES:
                delta = e-base
                for i,name in enumerate(names):
                    stats.append(dict(view=track,name=name,arm=a,pixels=p[:,i].sum(),
                        target_pct=p[:,i].sum()*100/p.sum(),sse=int(e[:,i].sum()),
                        psnr=psnr(e[:,i].sum(),p[:,i].sum()) if p[:,i].sum() else '',
                        extra_sse_vs_B0=int(delta[:,i].sum()),net_extra_share_pct=(
                        delta[:,i].sum()*100/delta.sum() if a not in (B,BC) else '')))
    for a in ARMS:
        for use_bc in ([False] if a==BC else [False,True]):
            models = [data['materials'][k]['models'][BC if use_bc and k==chosen else a] for k in names]
            storage.append(dict(arm=a,bc7_override=chosen if use_bc else '',
                bytes=sum(r['storage']['bytes'] for r in models),
                **{f'zstd_{z}_bytes':sum(r['storage']['zstd'][z]['bytes'] for r in models)
                   for z in ('3','9','19')}))
    write(out/'attribution.csv',stats)
    write(out/'views.csv',screen)
    write(out/'storage_mix.csv',storage)
    return stats,screen


def figure(out,view,materials):
    import matplotlib as mpl
    mpl.use('Agg')
    mpl.set_loglevel('error')
    from matplotlib import pyplot as plt
    mpl.rcParams.update({'svg.fonttype':'none','svg.hashsalt':'exp028',
        'font.family':['DejaVu Sans','Noto Sans CJK JP','Microsoft YaHei','PingFang SC','sans-serif'],
        'text.color':'#142e42','axes.edgecolor':'#c2cfd7','axes.labelcolor':'#3d5367',
        'xtick.color':'#415869','ytick.color':'#415869','font.size':11})
    fig,axs = plt.subplots(1,2,figsize=(13,4.9))
    fig.subplots_adjust(left=.065,right=.98,top=.76,bottom=.24,wspace=.21)
    colors = {B:'#264965',X:'#c05219',F:'#007f75',D:'#8055bd'}
    markers = {B:'o',X:'s',F:'^',D:'D'}
    for ax in axs:
        ax.spines[['right','top','left']].set_visible(False)
        ax.tick_params(length=0,pad=8)
        ax.grid(axis='y',color='#dee5eb',linewidth=.8)
        ax.set_axisbelow(True)
        ax.set_xlim(-.22,4.22)
    left,right = axs
    left.set_title('1440p 漫游  /  GPU P50 相对 3×BC7 的增幅',loc='left',pad=14,weight='bold')
    right.set_title('连续 LOD  /  区间内点 PSNR 相对 B0 的差值',loc='left',pad=14,weight='bold')
    x = np.arange(5)
    left.axhline(3,color='#71858e',ls='--',lw=1.2)
    left.set_ylim(-.25,8.9)
    left.set_yticks([0,2,3,4,6,8],['0%','2%','3%','4%','6%','8%'])
    take = lambda a:[r for r in view if r['width']==2560 and r['route']=='walk' and r['arm']==a]
    left.set_xticks(x,[f"{r['slots']} 套\n{r['decoded_pct']:.1f}%" for r in take(B)])
    left.set_xlabel('替换套数 / LOD < 6 的屏幕覆盖率',labelpad=8)
    right.axhline(0,color=colors[B],lw=1.7)
    right.set_xticks(x,[f'{j} → {j+1}' for j in x])
    right.set_yticks([-4,-3,-2,-1,0],['−4 dB','−3 dB','−2 dB','−1 dB','0 dB'])
    right.set_ylim(-4,.9)
    right.set_xlabel('每个区间 7 个内点，21 套材质等权',labelpad=10)
    def mean(a):
        return np.mean([[r[f'inner_{i}_{i+1}'] for i in x] for r in materials if r['arm']==a],axis=0)
    for a in (B,X,F,D):
        params = dict(color=colors[a],marker=markers[a],lw=2.1,ms=6,label=LABEL[a])
        left.plot(x,[r['delta_p50_pct'] for r in take(a)],**params)
        if a!=B:
            right.plot(x,mean(a)-mean(B),**params)
    left.text(3.97,8.19,'+7.79%',ha='right',color=colors[X],weight='bold')
    fig.legend(*left.get_legend_handles_labels(),ncol=4,loc='upper center',frameon=False)
    fig.text(.065,.026,'EXP-028    /    Sponza    •    GeForce RTX 5060 Ti    •    Godot 4.7.2 Vulkan Forward+    •    AF1',
             color='#4b6275',fontsize=10)
    fig.savefig(out/'overview.svg',metadata={'Date':None})
    svg = out/'overview.svg'
    lines = svg.read_text('utf-8').splitlines()
    svg.write_text('\n'.join(line.rstrip() for line in lines)+'\n',encoding='utf-8')
    if out.resolve()!=(ROOT/'analysis').resolve():
        fig.savefig(out/'overview.png',dpi=125)
    plt.close(fig)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,default=ROOT/'analysis')
    parser.add_argument('--figures',action='store_true')
    opts = parser.parse_args()
    opts.out.mkdir(parents=True,exist_ok=True)
    cfg,raw = load()
    names = sorted(raw['materials'],key=lambda n:cfg['slot_order'].index(raw['materials'][n]['slot']))
    materials = compute(raw,names,opts.out)
    scene = scenes(raw,cfg,opts.out)
    attribution(raw,names,opts.out)
    if opts.figures:
        figure(opts.out,scene,materials)
