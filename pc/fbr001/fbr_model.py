"""FBR-001: disjoint feature grids, raw affine arithmetic, physical target filtering."""
from pathlib import Path
from dataclasses import dataclass
from functools import cached_property
import hashlib
import json
import sys
import numpy as np
import os
os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
import torch

HERE = Path(__file__).resolve().parent
PC = HERE.parent
NAMES = ('weave', 'column', 'floor', 'crest')
SEEDS = (1701, 1702)
ARMS = ('J', 'A', 'R', 'G', 'P', 'F')

@dataclass(frozen=True)
class Layout:
    side: int
    k: int

    def __post_init__(self):
        if (self.side,self.k) not in ((512,5),(1024,6),(1024,5)):
            raise ValueError('unsupported FBR layout')

    @cached_property
    def dims(self):
        return tuple(self.side >> i for i in range(self.side.bit_length()))

    @cached_property
    def off(self):
        return np.cumsum([0]+[n*n for n in self.dims])

    @cached_property
    def sizes(self):
        return tuple(16*((n+3)//4)**2 for n in self.dims)

    @property
    def chain(self): return sum(self.sizes)

    @property
    def blocks(self): return (self.dims[self.k]//4)**2

    @property
    def batch(self): return self.side**2//256

    @property
    def last(self): return len(self.dims)-1

    @property
    def rows(self): return 8*self.last+1

    def describe(self):
        return dict(resolution=self.side,K=self.k,batch=self.batch,levels=len(self.dims),
                    block_bytes=list(self.sizes),base_blocks=self.blocks)


SMALL,MAIN,ALT = Layout(512,5),Layout(1024,6),Layout(1024,5)
REFS = json.loads((HERE/'references.json').read_bytes())
LIMIT = 127.5/256
SHA = lambda b: hashlib.sha256(b).hexdigest()


def require(cond, why):
    if not cond:
        raise ValueError(why)


def material(name, assets, layout):
    """Use only pinned Sponza textures. No downloads, training worktree or TPS installation."""
    sys.path.insert(0, str(PC/'exp025'))
    import plan25
    import encode25
    pkg = plan25.assets25
    pkg.ASSETS = Path(assets).resolve()
    hashes = {n:(s,h) for n,s,h in json.loads((PC/'exp025/assets.json').read_text('utf8'))}

    def valid(n):
        size, digest = hashes[n]
        p = pkg.ASSETS/n
        require(p.is_file() and p.stat().st_size == size and SHA(p.read_bytes()) == digest,
                f'Bad/missing pinned source {p}. Use --assets or check --prepare-missing.')

    valid('Sponza.gltf')
    gltf = json.loads((pkg.ASSETS/'Sponza.gltf').read_text('utf8'))
    spec = gltf['materials'][plan25.TARGETS[name]]
    pbr = spec['pbrMetallicRoughness']
    for t in (spec['normalTexture'], pbr['baseColorTexture'], pbr['metallicRoughnessTexture']):
        valid(gltf['images'][gltf['textures'][t['index']]['source']]['uri'])
    mat,levels = encode25.source(name,layout.side)
    if layout.side==1024:
        ref = REFS['materials'][name]
        require(plan25.TARGETS[name]==ref['slot'],'wrong Sponza slot')
        if SHA(mat.tensor.tobytes())!=ref['source']:
            # Some CPU vector backends use a different summation order for 3D normals.
            # Reconstruct using explicit float32 component sums, then insist on the old hash.
            from PIL import Image
            uri = gltf['images'][gltf['textures'][spec['normalTexture']['index']]['source']]['uri']
            with Image.open(pkg.ASSETS/uri) as im:
                normal = (np.array(im.convert('RGB'),dtype='f4')/255)*2-1
            mat.tensor[...,3:6] = .5+.5*(normal/np.sqrt(np.sum(normal*normal,-1,keepdims=True)).clip(1e-6))
            levels = [torch.from_numpy(mat.tensor)]
            while len(levels[-1])>1:
                levels.append(encode25.m.down(levels[-1],mat))
        require(SHA(mat.tensor.tobytes())==ref['source'],'EXP-028 input mismatch: '+name)
    require(tuple(len(t) for t in levels)==layout.dims,'source chain size')
    return mat,[encode25.m.ref.raw_to_physical_tensor(v,mat).numpy() for v in levels]


def source(name,assets,layout=SMALL):
    return material(name,assets,layout)[1]


def sample(g, uv):
    """Independent double precision bilinear, wrap and half-texel centres."""
    n = len(g)
    xy = uv.astype('f8')*n - .5
    a = np.floor(xy).astype('i8')
    x,y = a.T
    dx,dy = (xy-a).T[:,:,None]
    return ((1-dy)*((1-dx)*g[y%n,x%n] + dx*g[y%n,(x+1)%n]) +
            dy*((1-dx)*g[(y+1)%n,x%n] + dx*g[(y+1)%n,(x+1)%n]))


def encode(x):
    out = x.copy()
    c,n = x[...,:3],x[...,3:6]
    out[...,:3] = np.where(c<=.0031308,12.92*c,1.055*np.maximum(0,c)**(1/2.4)-.055)
    out[...,3:6] = .5+.5*n/np.maximum(1e-6,np.linalg.norm(n,axis=-1,keepdims=True))
    return out


def post(x):
    out = x.clip(0,1)
    n = out[...,3:6]-.5
    out[...,3:6] = .5+.5*n/np.maximum(5e-7,np.linalg.norm(n,axis=-1,keepdims=True))
    return out


def split(g,layout=SMALL):
    OFF,DIMS = layout.off,layout.dims
    require(g.shape==(OFF[-1],4),"wrong grid layout")
    return [g[l:r].reshape(n,n,4) for l,r,n in zip(OFF[:-1],OFF[1:],DIMS)]


def init(seed,layout=SMALL):
    OFF = layout.off
    rng = np.random.default_rng(seed)
    w = np.empty((9,9),'f4')
    w[:,:8] = rng.normal(0,.15,(9,8))
    w[:,8] = [.5,.5,.5,.5,.5,.93,.5,.5,.5]
    rng.normal(0,.07,(2,2,8))  # Preserve the original S8_4 initialization stream.
    rng.normal(0,.04,36)
    g = rng.standard_normal((OFF[7],4),dtype='f4')*.015
    tail = np.random.default_rng(seed+233).normal(0,.015,(OFF[-1]-OFF[7],4)).astype('f4')
    return np.vstack((g,tail)), w


def pca_start(phys, g, w, layout=SMALL):
    """Centred, equal per-level PCA, followed by old-head least-squares transport."""
    K,OFF,DIMS = layout.k,layout.off,layout.dims
    x = [encode(p).reshape(-1,9) for p in phys[K:]]
    mu = np.mean([m.mean(0) for m in x],axis=0)
    x = [m-mu for m in x]
    _,v = np.linalg.eigh(np.mean([m.T@m/len(m) for m in x],axis=0))
    v = v[:,::-1][:,:4].copy()
    v *= np.where(v[np.abs(v).argmax(0),np.arange(4)] < 0,-1,1)
    z = np.vstack([m@v for m in x])
    scale = np.maximum(np.abs(z).max(0),1.e-7)/.45
    u = g.astype(float)
    a = w.astype(float)
    u[OFF[K]:] = z/scale
    a[:,4:8],a[:,8] = v*scale,mu
    sl = slice(OFF[K],OFF[K+1])
    delta = (g[sl].astype(float)@w[:,4:8].T + w[:,8] - (u[sl]@a[:,4:8].T + mu))
    step = (delta@np.linalg.pinv(a[:,:4],rcond=1.e-8).T).reshape(DIMS[K],DIMS[K],4)
    for i,n in enumerate(DIMS[:K]):
        axis = (np.arange(n)+.5)/n
        uv = np.stack(np.meshgrid(axis,axis),axis=-1).reshape(-1,2)
        u[OFF[i]:OFF[i+1]] += sample(step,uv)
    rate = float((np.abs(u[:OFF[K]])>LIMIT).mean())
    return u.clip(-LIMIT,LIMIT).astype('f4'),a.astype('f4'),rate


def points(side,seed):
    i = np.arange(side*side)
    p = (np.column_stack([i%side,i//side])+np.random.default_rng(seed).random((len(i),2)))/side
    return p.astype('<f4')


def stream(seed, warm, steps, layout=SMALL):
    SIDE = layout.side
    rng = np.random.default_rng(seed+(99 if warm else 11099))
    uv = []
    for _ in range((steps+255)//256):
        ids = rng.permutation(SIDE**2)
        x = np.stack([ids%SIDE,ids//SIDE],1).astype('f4')
        uv.append((x+rng.random(x.shape,dtype='f4'))/SIDE)
    return np.concatenate(uv)[:steps*layout.batch].reshape(steps,layout.batch,2)


def tensor(a,device):
    return torch.as_tensor(a,device=device,dtype=torch.float32)


def constants(device,layout=SMALL):
    OFF,DIMS = layout.off,layout.dims
    return (torch.tensor(DIMS,device=device)[:,None],
            torch.tensor(OFF[:-1],device=device)[:,None])


def stencils(uv,const):
    n,start = const
    xy = uv[None]*n[...,None]-.5
    floor = xy.floor()
    dx,dy = (xy-floor).unbind(-1)
    x,y = floor.long().unbind(-1)
    a,b = x % n,(x+1) % n
    c,d = start+(y % n)*n,start+((y+1) % n)*n
    return (torch.stack((c+a,c+b,d+a,d+b),-1),
            torch.stack(((1-dx)*(1-dy),dx*(1-dy),(1-dx)*dy,dx*dy),-1))


def lookup(flat, st):
    index, weights = st
    values = torch.index_select(flat,0,index.reshape(-1))
    return (values.reshape(*index.shape,-1)*weights[...,None]).sum(-2)


def interleave(values):
    pairs = torch.stack((values[:-1],.5*(values[:-1]+values[1:])),1).flatten(0,1)
    return torch.cat((pairs,values[-1:]))


def target(physical, st):
    x = interleave(lookup(physical,st))
    a = x[...,:3]
    c = torch.where(a<=.0031308,12.92*a,1.055*a.clamp_min(0).pow(1/2.4)-.055)
    n = .5+.5*torch.nn.functional.normalize(x[...,3:6],dim=-1,eps=1.e-6)
    return torch.cat((c,n,x[...,6:]),-1)


class Model(torch.nn.Module):
    def __init__(self,g,w,device,frozen=False,layout=SMALL):
        super().__init__()
        def param(a,learn=True):
            return torch.nn.Parameter(tensor(a,device).clone().contiguous(),requires_grad=learn)
        self.layout = layout
        OFF,K = layout.off,layout.k
        require(len(g)==OFF[-1],"wrong model grid")
        self.detail = param(g[:OFF[K]])
        self.base = param(g[OFF[K]:],not frozen)
        self.wr = param(w[:,:4])
        self.wb = param(w[:,4:8],not frozen)
        self.bias = param(w[:,8],not frozen)

    def arrays(self):
        g = torch.cat((self.detail,self.base))
        w = torch.cat((self.wr,self.wb,self.bias[:,None]),1)
        return tuple(t.detach().cpu().numpy().copy() for t in (g,w))

    def forward(self,st,stop=False):
        x = lookup(torch.cat((self.detail,self.base)),st)
        K = self.layout.k
        h = x[:K] @ self.wr.T
        b = x[K:] @ self.wb.T + self.bias
        # Route by the requested LOD, not by the endpoint that produced a term.
        # The complete near interval incl. K-0.5 uses a detached base in arm G.
        anchor = b[0].detach() if stop else b[0]
        near = interleave(torch.cat((h,torch.zeros_like(h[:1]))))[:-1]+anchor
        return torch.cat((near,interleave(b))),h


def losses(y,h,x,arm):
    K = len(h)
    e = (y-x).square().mean((1,2))
    if arm=='warm':
        return .2*e[0]+.4*e[:11:2].mean()+.4*e[1:11:2].mean()+.1*e[11:].mean()
    loss = .2*e[0]+.4*e[::2].mean()+.4*e[1::2].mean()
    if arm!='J':
        loss = loss+.1*e[2*K]
    if arm=='R':
        loss = loss+.1*(h-(x[:2*K:2]-x[2*K])).square().mean()
    return loss


def diagnostic(model, st, x, arm):
    """Undetached counterfactual on a fixed probe, never used to update Adam."""
    y,h = model(st,False)
    e = y-x
    K = model.layout.k
    eb = e[2*K]
    er = h-(x[:2*K:2]-x[2*K])
    def scalar(t): return float(t.detach().cpu())
    result = dict(anchor=scalar(eb.square().mean()),detail=scalar(er.square().mean()),
                  cross=scalar(2*(er*eb).mean()),near=scalar(e[:2*K:2].square().mean()),
                  post_free=scalar(e.square().mean()))
    if arm=='F':
        return result
    # Scale the two gradients with the actual reconstruction coefficients.
    m = e.square().mean((1,2))
    weights = m.new_empty(m.shape)
    if arm=='warm':
        weights[:11:2],weights[1:11:2],weights[11:] = .4/6,.4/5,.1/len(m[11:])
    else:
        weights[::2],weights[1::2] = .4/len(m[::2]),.4/len(m[1::2])
        if arm!='J':
            weights[2*K] += .1
    weights[0] += .2
    a,b = (weights*m)[:2*K].sum(),(weights*m)[2*K:].sum()
    dst = (model.base,model.wb,model.bias)
    ga = torch.autograd.grad(a,dst,retain_graph=True)
    gb = torch.autograd.grad(b,dst)
    for field,p,q in zip(('F5','WB','bias'),ga,gb):
        if field=='F5':
            n = model.layout.dims[K]**2
            p,q = p[:n],q[:n]
        u,v = scalar(p.norm()),scalar(q.norm())
        result[field] = [u,v,scalar((p*q).sum())/(u*v) if u*v>1e-20 else None]
    return result
