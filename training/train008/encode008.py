"""BC7 candidate tests and locked-block head fitting, independent of held-out evaluation."""
from concurrent.futures import ThreadPoolExecutor
import copy
import math
import numpy as np
import torch

from protocol008 import ARM, fit, pc, sha, require, grids, codec as c
from kernel008 import start, warm

KINDS = ('serial','compact','parallel')


def datasets(s,mat,levels):
    """Generate the same fit and selection pools as models21. Never read test targets here."""
    opts = s.p['codec']
    phys = [c.ref.raw_to_physical_tensor(x,mat).to(s.device) for x in levels[:6]]

    def build(uv,n):
        x = uv.to(s.device)
        return x,torch.stack([c.ref.sample_gt_lod(phys,x,i*5/(n-1),mat) for i in range(n)])

    def pool(key):
        seed = c.ref.protocol_uv_seed(mat.name,opts[key+'_seed'],'exp018-'+key)
        return build(c.stratified(opts[key+'_side'],seed),11)
    train,selection = pool('train'),pool('select')
    validation = build(c.stratified(s.p['validate'],47029),41)
    sets = [train[0],selection[0],validation[0],c.stratified(s.p['pca_side'],47028),
            fit.m.points(opts['probes'])]
    for i,x in enumerate(sets):
        c.distinct(x,*sets[i+1:])
    return train,selection,validation,[sha(x.cpu().numpy().tobytes()) for x in sets]


def arrays_of(g):
    return {k:c.feature_to_uint8_np(v.detach().cpu().numpy()) for k,v in g.items()}


def reached(dims,uv):
    out = {}
    for k,n in dims.items():
        if c.active(k):
            require(n%4==0,'Compact search requires whole BC7 tiles')
            out[k] = torch.unique(torch.cat([v[v>=0] for _,v in c.owners(uv,n)])).cpu().numpy()
            require(len(out[k])>0,'Empty selection')
    return out


def sparse(x,ids,baseline,preset):
    n = len(x)//4
    if len(ids)==n*n:
        return c.encode(x,preset)
    tiles = x.reshape(n,4,n,4,4).transpose(0,2,1,3,4)[ids//n,ids%n]
    side = math.ceil(math.sqrt(len(ids)))
    padded = np.zeros((side*side,4,4,4),np.uint8)
    padded[:len(ids)] = tiles
    packed = padded.reshape(side,side,4,4,4).transpose(0,2,1,3,4).reshape(side*4,side*4,4)
    blob = c.encode(np.ascontiguousarray(packed),preset)
    all_blocks = np.frombuffer(baseline,'u1').reshape(-1,16).copy()
    all_blocks[ids] = np.frombuffer(blob,'u1').reshape(-1,16)[:len(ids)]
    return all_blocks.tobytes()


def candidates(arrays,dims,selection,kind):
    # Keep fast on the full chain, including inactive mips and all QAT initial blocks.
    require(kind in KINDS,'Unknown codec')
    fast = {k:c.encode(x,'fast') for k,x in arrays.items()}
    used = reached(dims,selection[0]) if kind!='serial' else {}

    def encode_profile(p):
        if kind=='serial':
            return {k:c.encode(x,p) for k,x in arrays.items()}
        return {**fast,**{k:sparse(arrays[k],ids,fast[k],p) for k,ids in used.items()}}
    if kind=='parallel':
        with ThreadPoolExecutor(max_workers=3) as workers:
            extra = list(workers.map(encode_profile,c.PROFILES[1:]))
    else:
        extra = [encode_profile(p) for p in c.PROFILES[1:]]
    return dict(zip(c.PROFILES,[fast,*extra],strict=True))


def cached_refit(arm,mat,h,payload,dims,pool,opts):
    uv,y = pool
    g = c.unpack(payload,dims,uv.device)
    fixed = {k:c.sample(grid,uv) for k,grid in g.items() if c.active(k)}
    head = copy.deepcopy(h).requires_grad_(True)
    opt = torch.optim.Adam(head.parameters(),lr=opts['lr_head'],eps=opts['refit_eps'])
    gen = torch.Generator(device=uv.device).manual_seed(opts['batch_seed'])
    with torch.no_grad():
        before = c.loss(arm,g,h,mat,pool).mean().item()
    for i in range(opts['steps']):
        opt.zero_grad(set_to_none=True)
        opt.param_groups[0]['lr'] = opts['lr_head']*(.55+.45*math.cos(math.pi*i/(opts['steps']-1)))
        ids = torch.randint(len(uv),(opts['batch'],),generator=gen,device=uv.device)
        x = {k:v[ids] for k,v in fixed.items()}
        raw = torch.stack([head(torch.cat([x[k] for k in pc.pair(arm,r)],-1),r) for r in range(6)])
        target = y[:,ids]
        base = (c.ref.apply_decoder_postprocess(raw,mat)-target[::2]).square().mean(-1)
        mid = (c.ref.apply_decoder_postprocess(.5*(raw[1:]+raw[:-1]),mat)-target[1::2]).square()
        err = (.2*base[0]+.8*(.5*(base.mean(0)+mid.mean((0,2))))).mean()
        err.backward()
        opt.step()
    head = head.deployed()
    after = c.loss(arm,g,head,mat,pool).mean().item()
    return head,[before,after]


def trial(s,mat,data,round_id):
    """Hold one QAT candidate fixed. Prove coverage and check actual selected and FP16 bytes."""
    pool,sel,_,_ = data
    j = fit.trajectory(s,mat,ARM,0,'codec')
    warm(j,s.p['pca_side'])
    h,opts = j.model.head.deployed(),s.p['codec']
    arrays = arrays_of(grids(j))
    ids = reached(j.dims,sel[0])
    counts = {str(k[1]):[len(t),(j.dims[k]//4)**2] for k,t in ids.items()}
    order = list(KINDS)
    if round_id%2:
        order.reverse()
    banks,times = {},{}
    for tag in order:
        t = start(s.device)
        banks[tag] = candidates(arrays,j.dims,sel,tag)
        times[tag] = start(s.device)-t
    ref = banks['serial']
    qat = c.qat(ARM,mat,h,ref['fast'],j.dims,pool,opts)
    rows = {}
    for tag,bank in banks.items():
        same = bank['fast']==ref['fast']
        for k,ix in ids.items():
            for p in c.PROFILES[1:]:
                def tiles(b):
                    return np.frombuffer(b[p][k],'u1').reshape(-1,16)[ix]
                same &= np.array_equal(tiles(bank),tiles(ref))
        picked,_,_ = c.select(ARM,mat,h,{**bank,'qat_all':qat},j.dims,sel)
        rows[tag] = dict(reached_equal=bool(same),selected=sha(b''.join(picked[k] for k in j.dims)))
        if tag=='serial':
            baseline = picked
    refit = {}
    for tag in (('cache','original') if round_id%2 else ('original','cache')):
        t = start(s.device)
        fn = cached_refit if tag=='cache' else c.refit
        v,_ = fn(ARM,mat,h,baseline,j.dims,pool,opts)
        times[tag] = start(s.device)-t
        refit[tag] = sha(v.packed().numpy().tobytes())
    return dict(order=order,times=times,blocks=counts,variants=rows,refit=refit)


def lock_codec(runs):
    valid = [k for k in KINDS if all(r['variants'][k]['reached_equal'] and
             r['variants'][k]['selected']==r['variants']['serial']['selected'] for r in runs)]
    kind = min(valid,key=lambda k:np.median([r['times'][k] for r in runs]))
    cache = all(r['refit']['original']==r['refit']['cache'] for r in runs)
    return dict(kind=kind,cache=bool(cache and np.median([r['times']['cache']/r['times']['original'] for r in runs])<1))


def deploy(s,j,arm,data,kind,cache,direct=False):
    pool,sel,val,_ = data
    h,g,opts = j.model.head.deployed(),grids(j),s.p['codec']
    d,mat = j.dims,j.mat
    times,curves = {},{}

    def measure(tag,features,head):
        curves[tag] = c.profile(arm,mat,features,head,*val)

    measure('float',g,j.model.head)
    t = start(s.device)
    bank = candidates(arrays_of(g),d,sel,kind)
    times['encode'] = start(s.device)-t
    measure('fast',c.unpack(bank['fast'],d,s.device),h)
    if direct:
        t = start(s.device)
        fitted,_ = c.refit(arm,mat,h,bank['fast'],d,pool,opts)
        times['direct_refit'] = start(s.device)-t
        measure('direct_refit',c.unpack(bank['fast'],d,s.device),fitted)
    t = start(s.device)
    bank['qat_all'] = c.qat(arm,mat,h,bank['fast'],d,pool,opts)
    times['qat'] = start(s.device)-t
    measure('qat',c.unpack(bank['qat_all'],d,s.device),h)
    t = start(s.device)
    selected,before,after = c.select(arm,mat,h,bank,d,sel)
    times['select'] = start(s.device)-t
    measure('pick',c.unpack(selected,d,s.device),h)
    t = start(s.device)
    fn = cached_refit if cache else c.refit
    head,errors = fn(arm,mat,h,selected,d,pool,opts)
    times['refit'] = start(s.device)-t
    features = c.unpack(selected,d,s.device)
    measure('final',features,head)
    with torch.no_grad():
        z = c.endpoints(arm,features,head,val[0])[0]
        stats = c.ref.metrics_from_preds(c.ref.apply_decoder_postprocess(z,mat),val[1][0],mat,
                                          c.ref.get_property_slices(mat))
    return selected,head,dict(seconds=times,mse=curves,normal=stats['normal_ang_p95'],
                              selection=[before,after],refit=errors,kind=kind,cache=cache)
