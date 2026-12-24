"""ALC for two feature chains. Six resolution groups, two choices per group."""
from functools import lru_cache
from itertools import product
import numpy as np
import torch
from torch.nn.functional import pad

from plan004 import alc, c, pc, require
from resize017 import color_ids


def group(key):
    return sum(key)


def sweep(x0,x1,metric):
    """Exact quadratic change on real texels for each color of the periodic block grid.

    The self term uses a zero-padded 4x4 block. Neighbor interactions are computed
    on the original, unpadded texture so that texel n-1 really borders texel zero.
    """
    n = len(x0)
    require(n>4 and x0.shape==x1.shape==(n,n,4),'Unexpected F0 shape')
    side = (n+3)//4
    colors,count = color_ids(side,x0.device)
    def pack(a):
        return alc.blocks(pad(a,(0,0,0,side*4-n,0,side*4-n)))
    off = torch.diag(x0.new_ones(3),diagonal=1)
    kernel = (4*torch.eye(4,device=x0.device,dtype=x0.dtype)+off+off.T)/6
    d = pack(x1-x0)
    self_cost = (d*(torch.kron(kernel,kernel)@(d@metric))).sum((1,2))
    current = x0
    win = torch.zeros_like(colors)
    start = alc.energy(x0,metric)
    for color in range(count):
        grad = pack(alc.blur(current@metric))
        delta = self_cost+2*(grad*d).sum((1,2))
        win[(colors==color)&(delta<0)] = 1
        tile = win.view(side,side).repeat_interleave(4,0).repeat_interleave(4,1)
        current = torch.where(tile[:n,:n,None].bool(),x1,x0)
    final = alc.energy(current,metric)
    require(final<=start+1e-8,'F0 proxy increased')
    return win,dict(before=start,after=final,rotate=int(win.sum()),total=side*side,colors=count)


@torch.no_grad()
def dense(j,h,source,fast,rotate):
    # Only endpoint 0 reads the main F0. B0 shares the same matrix at all endpoints.
    eye = torch.eye(8,device=source.device)
    w = (h(eye,0)-h(eye.new_zeros(1,8),0))[:4].T
    def decode(blob):
        return c.unpack({(0,0):blob},j.dims,j.device)[0,0]
    a,b = decode(fast),decode(rotate)
    win,stats = sweep(a-source,b-source,w.T@w)
    raw = np.stack([np.frombuffer(v,'u1').reshape(-1,16) for v in (fast,rotate)])
    blob = raw[win.cpu().numpy(),np.arange(len(win))].tobytes()
    n = len(source)
    mask = win.view((n+3)//4,-1).repeat_interleave(4,0).repeat_interleave(4,1)
    require(torch.equal(decode(blob),torch.where(mask[:n,:n,None].bool(),b,a)),'F0 assembly failed')
    return blob,stats


@torch.no_grad()
def select(p,arm,j,h,cal,options):
    uv,y,pool = cal
    @lru_cache(None)
    def sample(k,letter):
        g = c.unpack({k:options[letter][k]},j.dims,uv.device)[k]
        return c.sample(g,uv)

    @lru_cache(None)
    def raw(level,letters):
        keys = pc.pair(arm,level)
        return h(torch.cat([sample(k,a) for k,a in zip(keys,letters,strict=True)],-1),level)

    # LOD 0 uses groups (0,1), and every other endpoint i uses (i,i).
    # Retain the LF2-003 choice lattice, including the redundant previous letter.
    terms,near = [],{}
    t = torch.arange(1,8,device=uv.device,dtype=uv.dtype)[:,None,None]/8
    for i in range(5):
        row = {}
        offset = max(0,i-1)
        for letters in product(*alc.MENU[offset:i+2]):
            word = ''.join(letters)
            def endpoint(r):
                return raw(r,''.join(word[group(k)-offset] for k in pc.pair(arm,r)))
            a,b = endpoint(i),endpoint(i+1)
            out = c.ref.apply_decoder_postprocess(torch.lerp(a,b,t),j.mat)
            mse = (out-y[8*i+1:8*i+8]).square().mean((1,2))
            row[word] = float((-10*mse.clamp_min(1e-12).log10()).double().mean())
            if i==0:
                stats = c.ref.metrics_from_preds(c.ref.apply_decoder_postprocess(a,j.mat),y[0],
                                                 j.mat,c.ref.get_property_slices(j.mat))
                near[word] = [stats['psnr_channel'],stats['normal_ang_p95']]
        terms.append(row)
    policy = alc.choose(p,terms,near)
    chosen = {k:options[policy['choice'][group(k)]][k] if c.active(k) else options['F'][k] for k in j.dims}
    curve = c.profile(arm,j.mat,c.unpack(chosen,j.dims,j.device),h,uv,y)
    db = -10*np.log10(np.maximum(curve,1.e-12))
    full = float(db[np.arange(41)%8!=0].mean()+p['cal_near']*db[0])
    require(abs(full-policy['best'])<1.e-4,'ALC assembled score mismatch')
    raw.cache_clear()
    sample.cache_clear()
    return chosen,dict(policy=policy,terms=terms,near=near,full=full,pool=pool)
