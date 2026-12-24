"""Real BC7 candidates, full-coverage Gram proxy and paired frozen-teacher controls."""
import math
import copy
import numpy as np
import torch
from protocol import ARM, codec as c, codec009 as c9, enc, alc009, grids, require, progress, sha, k
from engine import PAIRS, affine

ABLATIONS = ('fresh','joint','delta','kd')
F0 = (0,0)


def l11(mse):
    require(len(mse)==41,'Expected 41 LODs')
    return float(.2*mse[0]+.4*np.mean(mse[::8])+.4*np.mean(mse[4::8]))


def summary(mse):
    psnr = -10*np.log10(np.maximum(1e-12,mse))
    spans = [float(psnr[i+1:i+8].mean()) for i in range(0,40,8)]
    return dict(l11=l11(mse),q35=float(np.mean(spans)),spans=spans,endpoints=psnr[::8].tolist())


@torch.no_grad()
def measurement(j,g,h,data):
    pool,_,val,_ = data
    row = c9.measure(j.mat,g,h,val)
    return dict(**row,**summary(row['mse']),pool_l11=float(c.loss(ARM,g,h,j.mat,pool).mean()))


@torch.no_grad()
def metrics(h):
    """Diagonal physical-layer blocks of the linear, pre-clamp L11 Gram matrix."""
    w,_ = affine(h)
    per_layer = []
    for i in range(6):
        rows = []
        for r,pair in enumerate(PAIRS):
            if i in pair:
                a = 4*pair.index(i)
                rows.append(w[r,:,a:a+4])
            else:
                rows.append(torch.zeros_like(w[r,:,:4]))
        m = torch.stack(rows)
        mid = .5*(m[:-1]+m[1:])
        g = .2*(m[0].T@m[0])+.4*(m.mT@m).mean(0)+.4*(mid.mT@mid).mean(0)
        per_layer.append(g)
    return per_layer


@torch.no_grad()
def gram(j,g,h,fast,rotate):
    # This proxy ignores bilinear inter-texel covariance, cross-layer residuals and postprocessing.
    payload,rows = fast.copy(),[]
    for i,G in enumerate(metrics(h)):
        key = (0,i)
        a,b = fast[key],rotate[key]
        def diff(blob):
            return alc009.blocks(c.unpack({key:blob},j.dims,j.device)[key]-g[key])
        e = torch.stack((diff(a),diff(b)),dim=1)
        score = ((e@G)*e).sum((2,3))
        select = score.argmin(1)
        raw = np.stack([np.frombuffer(x,'u1').reshape(-1,16) for x in (a,b)])
        payload[key] = raw[select.cpu().numpy(),np.arange(len(e))].tobytes()
        before,after = float(score[:,0].double().sum()),float(score.min(1).values.double().sum())
        require(after<=before+1e-8 and len(payload[key])==len(a),'Gram assembly')
        rows.append(dict(mip=i,blocks=len(e),rotate=int(select.sum()),before=before,after=after))
    return payload,rows


def loss(raw,truth,mat,scale,teacher=None,mix=0.):
    # GT always supervises endpoints and midpoints. Only the adjacent-scale term can use KD.
    out = c.ref.apply_decoder_postprocess(raw,mat)
    mid = c.ref.apply_decoder_postprocess(.5*(raw[1:]+raw[:-1]),mat)
    base = (out-truth[::2]).square().mean(-1)
    middle = (mid-truth[1::2]).square()
    fit = (.2*base[0]+.8*(.5*(base.mean(0)+middle.mean((0,2))))).mean()
    if not scale:
        return fit
    delta = torch.diff(out,dim=0)
    target = torch.diff(truth[::2],dim=0)
    auxiliary = (delta-target).square().mean()
    if teacher is not None:
        taught = torch.diff(c.ref.apply_decoder_postprocess(teacher.detach(),mat),dim=0)
        auxiliary = (1-mix)*auxiliary+mix*(delta-taught).square().mean()
    return fit+scale*auxiliary


def refreshed(s,j,levels,base,initial,method):
    """Match fixed QAT cell IDs, batch and Adam schedule, jitter inside each selected cell."""
    require(method in ABLATIONS,'Unknown QAT arm')
    opts = s.p['codec']
    codes = {key:c.Codes(blob,j.device) for key,blob in base.items() if c.active(key)}
    decoded = c.unpack(base,j.dims,j.device)
    for key,m in codes.items():
        require(m.pack()==base[key] and torch.equal(c.crop(m,j.dims[key]),decoded[key]),'BC7 round trip')
    head = copy.deepcopy(initial)
    groups = [dict(params=[m.codes for m in codes.values()],lr=opts['lr_codes'],eps=opts['qat_eps'])]
    if method!='fresh':
        head.requires_grad_(True)
        groups.append(dict(params=list(head.parameters()),lr=opts['lr_head'],eps=opts['refit_eps']))
    opt = torch.optim.Adam(groups)
    cells = torch.Generator(device=j.device).manual_seed(opts['batch_seed'])
    rng = torch.Generator(device=j.device).manual_seed(s.cfg['refresh'])
    side,batch = opts['train_side'],opts['batch']
    # Reuse exactly the same physical Pyramid as enc.datasets, including floating-point rounding.
    phys = [c.ref.raw_to_physical_tensor(x,j.mat).to(j.device) for x in levels[:6]]
    teacher = grids(j)
    curve = []
    for i in range(opts['steps']):
        opt.zero_grad(set_to_none=True)
        ratio = .55+.45*math.cos(math.pi*i/(opts['steps']-1))
        for group,lr in zip(opt.param_groups,(opts['lr_codes'],opts['lr_head'])):
            group['lr'] = lr*ratio
        ids = torch.randint(side**2,(batch,),generator=cells,device=j.device)
        offset = torch.rand((batch,2),generator=rng,device=j.device)
        uv = (torch.stack((ids%side,ids//side),dim=-1)+offset)/side
        with torch.no_grad():
            target = torch.stack([c.ref.sample_gt_lod(phys,uv,r/2,j.mat) for r in range(11)])
            soft = c.endpoints(ARM,teacher,j.model.head,uv) if method=='kd' else None
        decoded.update({key:c.crop(m,j.dims[key]) for key,m in codes.items()})
        raw = c.endpoints(ARM,decoded,head,uv)
        error = loss(raw,target,j.mat,s.cfg['delta'] if method in ('delta','kd') else 0.,
                     soft,s.cfg['teacher'])
        error.backward()
        opt.step()
        for m in codes.values():
            m.project()
        if (i+1)%32==0 or i+1==opts['steps']:
            curve.append([i+1,float(error.detach())])
            progress(f'{method} BC7 QAT {i+1}/{opts["steps"]}')
    streams = [sha(x.get_state().cpu().numpy().tobytes()) for x in (cells,rng)]
    return {**base,**{key:m.pack() for key,m in codes.items()}},head.deployed(),dict(curve=curve,rng=streams)


def panel(s,j,levels,data,methods,diagnose=True):
    """Share immutable upstream inputs. Isolated timing requests a single method."""
    methods = tuple(methods)
    require(set(methods)<=set(('base','alc','gram',*ABLATIONS)),'Unknown codec')
    pool,sel,_,hashes = data
    opts = s.p['codec']
    times,diag,results = {},{},{}
    def run(label,fn):
        progress('BC7 '+label)
        start = k.start(j.device)
        out = fn()
        times[label] = k.start(j.device)-start
        return out
    g,h = grids(j),j.model.head.deployed()
    arrays = run('uint8',lambda:enc.arrays_of(g))
    if diagnose:
        diag['fp32'] = measurement(j,g,j.model.head,data)
        diag['fp16'] = measurement(j,g,h,data)
    def examine(blob,head):
        return measurement(j,c.unpack(blob,j.dims,j.device),head,data)
    def finish(name,blob,head):
        final,err = run('refit_'+name,lambda:enc.cached_refit(ARM,j.mat,head,blob,j.dims,pool,opts))
        row = dict(refit=err,validation=examine(blob,final))
        if diagnose:
            row['selected'] = examine(blob,head)
        results[name] = blob,final,row
    if set(methods)-{'gram'}:
        bank = run('candidates',lambda:enc.candidates(arrays,j.dims,sel,'parallel'))
        fast = bank['fast']
    else:
        fast = run('fast',lambda:{key:c.encode(arr,'fast') for key,arr in arrays.items()})
    if diagnose:
        diag['fast'] = examine(fast,h)
    if 'gram' in methods:
        rotate = run('rotate6',lambda:{key:c.encode(x,'rotate') for key,x in arrays.items() if c.active(key)})
        blob,diag['gram'] = run('gram',lambda:gram(j,g,h,fast,rotate))
        finish('gram',blob,h)
    def pick(name,qat,head):
        candidates = dict(bank,qat_all=qat)
        blob,a,b = run('pick_'+name,lambda:c.select(ARM,j.mat,head,candidates,j.dims,sel))
        row = dict(selection=[a,b])
        if diagnose:
            row['direct'] = examine(qat,head)
            row['layers'] = c9.layers(qat)
        diag[name] = row
        if name in methods:
            finish(name,blob,head)
        return blob
    if 'base' in methods or 'alc' in methods:
        fixed = run('fixed',lambda:c.qat(ARM,j.mat,h,fast,j.dims,pool,opts))
        chosen = pick('base',fixed,h)
        if 'alc' in methods:
            rot = rotate[F0] if 'gram' in methods else run('rotate0',lambda:c.encode(arrays[F0],'rotate'))
            tile,diag['dense'] = run('dense',lambda:alc009.dense_f0(j,h,g[F0],fast[F0],rot))
            cal = run('calibration',lambda:alc009.calibration(s.p,j.mat,levels,s.device,data))
            options = dict(P=chosen,Q=fixed,F=fast,T={F0:tile})
            blob,diag['alc'] = run('alc',lambda:alc009.select(s.p,j,h,cal,options))
            finish('alc',blob,h)
    for name in ABLATIONS:
        if name in methods:
            alt,head,trace = run('qat_'+name,lambda:refreshed(s,j,levels,fast,h,name))
            pick(name,alt,head)
            diag[name].update(trace)
    require(set(results)==set(methods),'Missing product')
    return results,dict(seconds=times,diagnostics=diag,pools=hashes)
