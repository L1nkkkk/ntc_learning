"""Two complete F0 encodings, then whole-layer choices on a disjoint calibration pool."""
from functools import lru_cache
from itertools import product
import math
import numpy as np
import torch
from protocol009 import ARM, codec as c, fit, pc, require, sha

MENU = ('PT', 'PF', 'PQ', 'PQ', 'PQ', 'PQ')


def blocks(x):
    n = len(x)//4
    return x.reshape(n,4,n,4,-1).transpose(1,2).reshape(n*n,16,-1)


def image(x):
    n = math.isqrt(len(x))
    return x.reshape(n,n,4,4,-1).transpose(1,2).reshape(4*n,4*n,-1)


def blur(x):
    for d in (0,1):
        x = (4*x + x.roll(1,d) + x.roll(-1,d))/6
    return x


def energy(x, metric):
    return float((x*blur(x@metric)).double().sum()/len(x)**2)


@torch.no_grad()
def sweep(x, metric):
    """One four-color sweep. Keep boundary terms from the current periodic neighbors."""
    n = math.isqrt(len(x))
    require(n*n == len(x) and n%2 == 0 and x.shape[1:] == (2,16,4), 'Expected even BC7 tile grid')
    off = torch.diag(x.new_ones(3),diagonal=1)
    f = (4*torch.eye(4,device=x.device,dtype=x.dtype)+off+off.T)/6
    gram = torch.kron(f,f)
    ids = torch.arange(len(x),device=x.device)
    z = x@metric
    cost = (x*(gram@z)).sum((2,3))
    win = torch.zeros_like(ids)
    start = energy(image(x[:,0]),metric)
    for color in range(4):
        ix = ids[ids%2+2*(ids//n%2)==color]
        cur = z[ids,win]
        boundary = blocks(blur(image(cur)))[ix]-gram@cur[ix]
        win[ix] = (cost[ix]+2*(boundary[:,None]*x[ix]).sum((2,3))).argmin(1)
    final = energy(image(x[ids,win]),metric)
    require(final <= start+1e-8, 'F0 integrated error increased')
    return win, dict(before=start,after=final,rotate=int(win.sum()),total=len(x))


@torch.no_grad()
def dense_f0(j, h, source, fast, rotate):
    eye = torch.eye(8,device=source.device)
    zero = eye.new_zeros((1,8))
    m = [(h(eye,r)-h(zero,r))[:4].T for r in (0,1)]
    metric = sum(a.T@a for a in m)/2
    def decode(b):
        return c.unpack({(0,0):b},j.dims,source.device)[0,0]
    options = [fast,rotate]
    x = torch.stack([blocks(decode(b)-source) for b in options],1)
    win, log = sweep(x,metric)
    raw = np.stack([np.frombuffer(b,'u1').reshape(-1,16) for b in options])
    blob = raw[win.cpu().numpy(),np.arange(len(win))].tobytes()
    expected = image(x[torch.arange(len(win),device=x.device),win])+source
    require(torch.allclose(decode(blob),expected,rtol=0,atol=2e-7),'F0 byte assembly')
    return blob,log


def calibration(p, mat, levels, device, data):
    uv = c.stratified(p['calibration'],p['cal_seed'])
    c.distinct(uv,*(pool[0] for pool in data[:3]),c.stratified(p['pca_side'],47028),
               fit.m.points(p['codec']['probes']))
    x = uv.to(device)
    phys = [c.ref.raw_to_physical_tensor(v,mat).to(device) for v in levels[:6]]
    y = torch.stack([c.ref.sample_gt_lod(phys,x,i/8,mat) for i in range(41)])
    return x,y,sha(uv.numpy().tobytes())


def choose(p, terms, near):
    """A state remembers only its last two choices. Audit against all 64 paths."""
    keys = [[''.join(t) for t in product(*MENU[max(0,i-1):i+2])] for i in range(5)]
    require(len(terms)==5 and all(set(t)==set(k) for t,k in zip(terms,keys))
            and set(near)==set(keys[0]),'Incomplete local score table')
    require(all(math.isfinite(v) and 0<=v<=121 for t in terms for v in t.values())
            and all(0<=q<=121 and 0<=a<=180 for q,a in near.values()),'Invalid calibration')
    def allowed(w):
        q,a = near[w[:2]]
        b,n = near['PP']
        return b-q <= p['cal_guard'][0] and a-n <= p['cal_guard'][1]
    def value(i,sub):
        return terms[i][sub]/5+(p['cal_near']*near[sub][0] if i==0 else 0)
    def score(word):
        return sum(value(i,word[max(0,i-1):i+2]) for i in range(5))
    dp = {w:(value(0,w),w) for w in keys[0] if allowed(w)}
    for i in range(1,5):
        nxt = {}
        for state,(v,w) in dp.items():
            for a in MENU[i+1]:
                end = state+a
                item = (v+value(i,end),w+a)
                if end[-2:] not in nxt or item[0]>nxt[end[-2:]][0]:
                    nxt[end[-2:]] = item
        dp = nxt
    best,choice = max(dp.values(),key=lambda r:r[0])
    feasible = [''.join(w) for w in product(*MENU) if allowed(''.join(w))]
    require(abs(best-max(map(score,feasible)))<1e-8,'Dynamic program disagrees with enumeration')
    greedy = 'PPPPPP'
    for i,menu in enumerate(MENU):
        trials = [greedy[:i]+a+greedy[i+1:] for a in menu]
        greedy = max(filter(allowed,trials),key=score)
    return dict(choice=choice,best=best,baseline=score('PPPPPP'),greedy=greedy,
                greedy_score=score(greedy),allowed=len(feasible))


@torch.no_grad()
def select(p,j,h,cal,options):
    uv,y,pool_hash = cal
    @lru_cache(None)
    def sampled(level,letter):
        k = (0,level)
        g = c.unpack({k:options[letter][k]},j.dims,uv.device)[k]
        return c.sample(g,uv)
    @lru_cache(None)
    def raw(level,word):
        a,b = pc.pair(ARM,level)
        start = min(a[1],b[1])
        require(abs(a[1]-b[1])==1 and start==max(0,level-1),'Shift layout changed')
        return h(torch.cat([sampled(k,word[k-start]) for _,k in (a,b)],-1),level)

    t = torch.arange(1,8,device=uv.device,dtype=uv.dtype)[:,None,None]/8
    near,terms = {},[]
    for i in range(5):
        row = {}
        for letters in product(*MENU[max(0,i-1):i+2]):
            key = ''.join(letters)
            a,b = raw(i,key[:2]),raw(i+1,key[-2:])
            pred = c.ref.apply_decoder_postprocess(torch.lerp(a,b,t),j.mat)
            mse = (pred-y[8*i+1:8*i+8]).square().mean((1,2))
            row[key] = float((-10*mse.clamp_min(1e-12).log10()).double().mean())
            if i==0:
                stats = c.ref.metrics_from_preds(c.ref.apply_decoder_postprocess(a,j.mat),y[0],j.mat,
                                                 c.ref.get_property_slices(j.mat))
                near[key] = [stats['psnr_channel'],stats['normal_ang_p95']]
        terms.append(row)
    policy = choose(p,terms,near)
    chosen = options['F'].copy()
    for i,a in enumerate(policy['choice']):
        chosen[0,i] = options[a][0,i]
    # Independent decode from the six selected byte strings, including raw interpolation.
    curve = c.profile(ARM,j.mat,c.unpack(chosen,j.dims,j.device),h,uv,y)
    psnr = -10*np.log10(np.maximum(curve,1e-12))
    full = float(psnr[np.arange(41)%8!=0].mean()+p['cal_near']*psnr[0])
    require(abs(full-policy['best'])<1e-4,'Selected layers differ from predicted score')
    raw.cache_clear()
    sampled.cache_clear()
    return chosen,dict(policy=policy,near=near,terms=terms,full=full,pool=pool_hash)
