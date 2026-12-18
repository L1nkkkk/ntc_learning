"""TRAIN-009 byte-exact arms. The slim arm never calls the full search."""
import math
import numpy as np
import torch
from protocol009 import ARM, METHODS, codec as c, grids, progress, require, sha
import alc009
import encode008 as enc
import kernel008 as k

F0 = (0,0)


def layers(payload):
    return [sha(payload[d]) for d in sorted(payload)]


def restricted(j, h, base, pool, opts):
    """codec26.qat with fixed F0/F1. All layers participate in the original output loss."""
    uv,target = pool
    decoded = c.unpack(base,j.dims,uv.device)
    codes = {key:c.Codes(blob,uv.device) for key,blob in base.items() if c.active(key) and key[1]>=2}
    require(set(codes)=={(0,i) for i in range(2,6)},'QAT layer drift')
    for key,m in codes.items():
        require(m.pack()==base[key] and torch.equal(c.crop(m,j.dims[key]),decoded[key]),'BC7 round trip')
    opt = torch.optim.Adam([m.codes for m in codes.values()],lr=opts['lr_codes'],eps=opts['qat_eps'])
    gen = torch.Generator(device=uv.device).manual_seed(opts['batch_seed'])
    for i in range(opts['steps']):
        opt.zero_grad(set_to_none=True)
        opt.param_groups[0]['lr'] = opts['lr_codes']*(.55+.45*math.cos(math.pi*i/(opts['steps']-1)))
        decoded.update({key:c.crop(m,j.dims[key]) for key,m in codes.items()})
        ids = torch.randint(len(uv),(opts['batch'],),generator=gen,device=uv.device)
        error = c.loss(ARM,decoded,h,j.mat,(uv[ids],target[:,ids])).mean()
        error.backward()
        opt.step()
        for m in codes.values():
            m.project()
        if (i+1)%32==0 or i+1==opts['steps']:
            progress(f'F2-F5 QAT {i+1}/{opts["steps"]} loss {error.item():.6g}')
    return {**base,**{key:m.pack() for key,m in codes.items()}}


@torch.no_grad()
def measure(mat, decoded, head, val):
    uv,truth = val
    mse = c.profile(ARM,mat,decoded,head,uv,truth)
    pred = c.ref.apply_decoder_postprocess(c.endpoints(ARM,decoded,head,uv)[0],mat)
    z = c.ref.metrics_from_preds(pred,truth[0],mat,c.ref.get_property_slices(mat))
    return dict(mse=mse,normal=z['normal_ang_p95'])


def modes(blob):
    data = np.frombuffer(blob,'u1').reshape(-1,16)
    require((data[:,0]>0).all(),'Illegal BC7 header')
    mode = np.unpackbits(data[:,0,None],axis=1,bitorder='little').argmax(1)
    rotation = (data[:,0].astype('i4')>>(mode+1))&3
    return dict(modes=np.bincount(mode,minlength=8).tolist(),
                argb=np.bincount(rotation[(mode==4)|(mode==5)],minlength=4).tolist())


def diagnostics(j, h, pool, sel, val, fast, pick, rotate):
    n = len(rotate)//16
    def reached(uv):
        counts = np.zeros(n,dtype='i8')
        for _,owner in c.owners(uv,j.dims[F0]):
            counts += np.bincount(owner[owner>=0].cpu().numpy(),minlength=n)
        return counts
    a,b = reached(pool[0]),reached(sel[0])
    seen = b>0
    p,f,r = [np.frombuffer(x,'u1').reshape(n,16) for x in (pick[F0],fast[F0],rotate)]
    require(np.array_equal(p[~seen],f[~seen]),'Unvisited F0 changed')
    measurements = {}
    for key,mask in [('seen',seen),('miss',~seen)]:
        blob = np.where(mask[:,None],r,p).tobytes()
        measurements[key] = measure(j.mat,c.unpack({**pick,F0:blob},j.dims,j.device),h,val)
    return dict(total=n,touched=int(seen.sum()),once=int((b==1).sum()),fit=int((a>0).sum()),
                changed=int(np.any(f!=r,1).sum()),fast=modes(fast[F0]),rotate=modes(rotate),
                pick=modes(pick[F0]),curves=measurements)


def keys_for(methods):
    stages = set()
    if set(methods)-{'lite'}:
        stages.update(['candidates','qat','pick'])
    if 'rotate' in methods or 'alc' in methods:
        stages.add('rotate')
    if 'alc' in methods:
        stages.update(['dense','calibration','layers'])
    if 'lite' in methods:
        stages.update(['lite_encode','lite_qat'])
    return stages|{'refit_'+m for m in methods}


def deploy(s, j, levels, data, methods, audit=True):
    """A matched study shares a bank. An isolated timing run requests exactly one method."""
    require(methods and set(methods)<=set(METHODS),'Unknown codec')
    pool,sel,val,_ = data
    g,h,opts = grids(j),j.model.head.deployed(),s.p['codec']
    payloads,times,details = {},{},{}
    def timed(name,fn):
        progress('BC7 '+name)
        begin = k.start(s.device)
        result = fn()
        times[name] = k.start(s.device)-begin
        return result
    def score(payload):
        return measure(j.mat,c.unpack(payload,j.dims,s.device),h,val)
    if set(methods)-{'lite'}:
        bank = timed('candidates',lambda:enc.candidates(enc.arrays_of(g),j.dims,sel,'parallel'))
        fast = bank['fast']
        qat = bank['qat_all'] = timed('qat',lambda:c.qat(ARM,j.mat,h,fast,j.dims,pool,opts))
        pick,old,new = timed('pick',lambda:c.select(ARM,j.mat,h,bank,j.dims,sel))
        payloads['base'] = pick
        details.update(selection=[old,new],options=dict(P=layers(pick),Q=layers(qat),F=layers(fast)))
        if audit:
            details['curves'] = dict(fast=score(fast),qat=score(qat))
        if 'rotate' in methods or 'alc' in methods:
            # Compact TRAIN-008 candidates leave untouched blocks at fast. Rebuild all of F0.
            rotate = timed('rotate',lambda:c.encode(enc.arrays_of({F0:g[F0]})[F0],'rotate'))
            payloads['rotate'] = {**pick,F0:rotate}
            details['rotate'] = sha(rotate)
            if audit:
                details['coverage'] = diagnostics(j,h,pool,sel,val,fast,pick,rotate)
        if 'alc' in methods:
            tile,details['dense'] = timed('dense',lambda:alc009.dense_f0(j,h,g[F0],fast[F0],rotate))
            options = dict(P=pick,Q=qat,F=fast,T={F0:tile})
            details['options']['T'] = [sha(tile)]
            cal = timed('calibration',lambda:alc009.calibration(s.p,j.mat,levels,s.device,data))
            payloads['alc'],details['alc'] = timed('layers',lambda:alc009.select(s.p,j,h,cal,options))
    if 'lite' in methods:
        def generate():
            return {key:c.encode(x,'rotate' if key==F0 else 'fast') for key,x in enc.arrays_of(g).items()}
        start = timed('lite_encode',generate)
        payloads['lite'] = timed('lite_qat',lambda:restricted(j,h,start,pool,opts))
        details['lite_start'] = layers(start)
        if 'base' in payloads:
            require(start[F0]==rotate and all(start[d]==fast[d] for d in start if d!=F0),
                    'Lite candidate is not a matched full-coverage encoder')
    products = {}
    for m in methods:
        b = payloads[m]
        head,err = timed('refit_'+m,lambda:enc.cached_refit(ARM,j.mat,h,b,j.dims,pool,opts))
        decoded = c.unpack(b,j.dims,s.device)
        fit = dict(loss=err,validation=measure(j.mat,decoded,head,val))
        if audit:
            fit['before'] = measure(j.mat,decoded,h,val)
        products[m] = b,head,fit
    require(set(times)==keys_for(methods),'Missing codec stage')
    return products,dict(seconds=times,**details)
