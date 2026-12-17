"""All 41 scales stay together in the paired spatial bootstrap."""
import numpy as np
import torch

from pilot001 import ARCHS, digest, ref, require
from optimize018 import endpoints

CHECKS = ('R1','R2','S1','S2')
GROUPS = {'q35':[i for i in range(41) if i%8], 'lod0':[0],
          'intra':[i for i in range(41) if i%8 and i//8%2==0],
          'cross':[i for i in range(41) if i%8 and i//8%2==1],
          'ends':list(range(0,41,8)),
          **{f'{j}-{j+1}':list(range(j*8+1,j*8+8)) for j in range(5)}}


def means(db):
    return {k:float(np.mean([db[i] for i in ids])) for k,ids in GROUPS.items()}


def measured(row):
    q = row['quality']
    return dict(**means([x['psnr_channel'] for x in q]),p95=q[0]['normal_ang_p95'])


@torch.no_grad()
def score(data, arch, grids, head):
    uv,target = data['validation']
    raw = endpoints(arch,grids,head,uv)
    pred = torch.stack([ref.apply_decoder_postprocess(
        torch.lerp(raw[j//8], raw[min(5,j//8+1)], j%8/8),data['mat']) for j in range(41)])
    mse = (pred-target).square().mean((1,2)).cpu().double().numpy()
    return dict(mse=mse.tolist(),**means(-10*np.log10(np.maximum(mse,1e-12))))


@torch.no_grad()
def spatial(pred, data, p):
    """Index by actual UV cells so row order has no effect on region identity."""
    uv,target = data['validation']
    g = p['regions']
    x,y = (uv*g).long().unbind(-1)
    ids = x+y*g
    per = len(ids)//(g*g)
    require(torch.all(torch.bincount(ids,minlength=g*g)==per),'Unequal spatial strata')
    index = torch.argsort(ids,stable=True)
    err = (pred.clamp(0,1)-target).square().mean(-1)
    tiled = err[:,index].reshape(41,g*g,per).double().mean(-1)

    def normals(z):
        v = z[0,:,3:6]*2-1
        return v/torch.linalg.norm(v,dim=-1,keepdim=True).clamp_min(1e-6)
    angle = torch.rad2deg(torch.acos((normals(pred)*normals(target)).sum(-1).clamp(-1,1)))
    return dict(mse=tiled.tolist(), degrees=angle[index].reshape(g*g,per).tolist())


def p95_boot(degrees, counts):
    """Exact linear sample quantile of repeated regions without a huge 3D gather."""
    x = degrees.ravel()
    idx = np.argsort(x)
    values = x[idx]
    origin = idx//degrees.shape[1]
    at = .95*(len(x)-1)
    out = []
    for start in range(0,len(counts),32):
        end = counts[start:start+32,origin].cumsum(1,dtype=np.int32)
        lo = values[(end<=int(at)).sum(1)]
        hi = values[(end<=int(np.ceil(at))).sum(1)]
        out.extend(lo+(at-int(at))*(hi-lo))
    return np.array(out)


def bootstrap(row, counts, p):
    grid = p['regions']**2
    mse,angles = np.asarray(row['mse']),np.asarray(row['degrees'])
    require(mse.shape==(41,grid) and angles.shape==(grid,p['validation_side']**2//grid)
            and np.all((0<=mse)&(mse<=1)) and np.all((0<=angles)&(angles<=180)), 'Spatial table')
    db = -10*np.log10(np.maximum((counts @ mse.T)/grid,1e-12))
    return dict(**{k:db[:,ids].mean(1) for k,ids in GROUPS.items()},
                p95=p95_boot(angles,counts))


def interval(diff):
    return [round(float(x),7) for x in np.quantile(diff,[.025,.975])]


def lock(rows, tiles, p):
    """Select discrete budgets on validation only. An ambiguous interval cannot pass."""
    g = p['regions']**2
    counts = np.random.default_rng(p['bootstrap_seed']).multinomial(
        g,np.full(g,1/g),p['bootstrap_reps']).astype(np.int32)
    res = {k:bootstrap(tiles[k],counts,p) for k in sorted(tiles)}
    ci, screening, earliest = {},{},{}
    for k in CHECKS:
        ci[k+'_G2-B0'] = interval(res['G2'+k]['q35']-res['B0'+k]['q35'])
    for arch in ARCHS:
        for x,y in [('R2','R1'),('S2','S1'),('S1','R1'),('S2','R2')]:
            ci[arch+'_'+x+'-'+y] = interval(res[arch+x]['q35']-res[arch+y]['q35'])
        for k in CHECKS:
            tag = arch+k
            diffs = {m:interval((res[arch+'R2'][m]-res[tag][m])*(-1 if m=='p95' else 1))
                     for m in p['margins']}
            passed = all(diffs[m][1]<=v for m,v in p['margins'].items())
            screening[tag] = dict(degradation=diffs, eligible=passed)
        for order in ('R','S'):
            earliest[arch+order] = next((arch+order+k for k in '12'
                                         if screening[arch+order+k]['eligible']),None)
    return dict(models={k:rows[k]['model']['id'] for k in sorted(tiles)}, spatial=digest(tiles),
                paired_q35=ci,screen=screening,earliest=earliest)
