"""Small CPU control for the archived 256x256 LF2-002 XR2 pilot.
Run from the ntc_learning repository root. Does not modify tracked source files.
"""
import argparse
import csv
import math
from pathlib import Path
from types import SimpleNamespace
import sys
import time

import torch

sys.path.insert(0, str(Path('lfntc2/lf2_002/analysis/pilot').resolve()))
from probe import metrics, p, f
from protocol008 import B0


def probe_b0(name, assets):
    torch.set_num_threads(1)
    p.ASSETS.ASSETS = Path(assets).resolve()
    s = SimpleNamespace(device='cpu', smoke=False, key='cpu_recheck', cfg=p.recipe(False))
    x = p.source(s, 'screen', name)
    args, cfg = x.args, s.cfg['screen']
    args.p['codec']['side'] = args.p['grids'][B0] = cfg['side']
    j = p.old.fit.trajectory(args, x.mat, B0, 0, p.digest([s.key,'diagnostic',name]))
    p.k.advance(j, cfg['warm'], 'original')
    print('B0',name,'warm',j.step, 'active', [k for k in j.dims if p.codec.active(k)],flush=True)
    data = p.old.enc.datasets(args, x.mat, p.old.source(args, name)[1])
    uv, truth = x.reserve, f.targets(x, x.reserve)
    p.codec.distinct(uv, *[a[0] for a in data[:3]])
    stop = cfg['knots'][-1]
    # The LF2-002 helper here supplies only the ground-truth grid's periodic sampling taps.
    sampler = p.net.Teacher('xr2',cfg['side'])
    grid = dict(zip(j.dims,j.model.grids,strict=True))
    active = [v for key,v in grid.items() if p.codec.active(key)]
    head = j.model.head
    assert len(active)==11 and j.dims[0,0]==256 and j.dims[1,0]==128
    lr = (s.cfg['lr_grid'],s.cfg['lr_head'])
    opt = torch.optim.Adam([dict(params=active,lr=lr[0]),dict(params=head.parameters(),lr=lr[1])],
                           eps=s.cfg['eps'], fused=False)
    rng = torch.Generator().manual_seed(s.cfg['stream'])
    for step in [0, stop]:
        for i in range(step):
            points = torch.rand((cfg['batch'],2),generator=rng)
            ratio = s.cfg['lr_end']+(1-s.cfg['lr_end'])*.5*(1+math.cos(math.pi*i/max(1,stop-1)))
            for group, rate in zip(opt.param_groups,lr):
                group['lr'] = rate*ratio
            opt.zero_grad(set_to_none=True)
            phys = p.net.sample(x.bank,sampler.taps(points))
            mids = .5*(phys[1:]+phys[:-1])
            interleaved = torch.stack((phys[:-1],mids),1).flatten(0,1)
            target = f.physical_to_raw_tensor(torch.cat((interleaved,phys[-1:])),x.mat)
            raw = p.codec.endpoints(B0,grid,head,points)
            loss = f.l11(raw,target,x.mat,0.)
            if i in (0,stop-1):
                with torch.no_grad():
                    direct = f.targets(x,points)[::4]
                    torch.testing.assert_close(direct,target,atol=2e-6,rtol=1e-5)
                    z = torch.stack([j.model.decode_integer_lod_raw(points,k,eff_grids=j.model._effective_grids()) for k in range(6)])
                    torch.testing.assert_close(z,raw,atol=2e-6,rtol=1e-5)
                    torch.testing.assert_close(loss,p.codec.loss(B0,grid,head,x.mat,(points,direct)).mean(),atol=2e-7,rtol=1e-5)
            loss.backward()
            if i==0:
                assert all(v.grad is not None and v.grad.abs().max()>0 for v in [*active,*head.parameters()])
            opt.step()
            with torch.no_grad():
                for g in active:
                    g.clamp_(-f.LIMIT,f.LIMIT)
        saved = [v.detach().clone() for v in j.model.parameters()]
        payload,h,rec = p.old.enc.deploy(args,j,B0,data,'serial',True)
        assert all(torch.equal(v,u) for v,u in zip(j.model.parameters(),saved,strict=True))
        dec = p.codec.unpack(payload,j.dims,'cpu')
        ev = p.codec.profile(B0,x.mat,dec,h,uv,truth)
        for phase,values in [*rec['mse'].items(),('final_reserved',ev)]:
            yield [name,step,phase,*metrics(values)]


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('assets',type=Path)
    parser.add_argument('output',type=Path)
    parser.add_argument('names',nargs='+')
    opt = parser.parse_args()
    start = time.perf_counter()
    with opt.output.open('x',newline='',encoding='utf8') as out:
        wr = csv.writer(out,lineterminator='\n')
        wr.writerow(['material','added_steps','phase','q35','mid14','lod0','lod2'])
        for n in opt.names:
            for row in probe_b0(n,opt.assets):
                wr.writerow(row)
                out.flush()
                if row[2]=='final_reserved':
                    print(round(time.perf_counter()-start,2),row,flush=True)
