"""GPU-indexed dynamic LOD, with a separate Adam clock for every physical grid."""
import math
from types import SimpleNamespace
import torch
from protocol import k, pc, ARM, require

MODES = ('pack','fused','flat','graph')
PAIRS = tuple(tuple(x[1] for x in pc.pair(ARM,i)) for i in range(6))


class ImplicitCaptureError(RuntimeError):
    """CUDA 906 during stream capture. The caller must discard the CUDA process."""


def implicit_capture_error(exc):
    # capture_end can mask the original error with cudaErrorStreamCaptureInvalidated.
    seen = set()
    while exc is not None and id(exc) not in seen:
        seen.add(id(exc))
        if isinstance(exc,RuntimeError):
            msg = str(exc).lower()
            if (getattr(exc,'error_code',None)==906 or 'cudaerrorstreamcaptureimplicit' in msg
                    or 'would make the legacy stream depend on a capturing blocking stream' in msg):
                return True
        exc = exc.__cause__ or exc.__context__
    return False


def active(levels):
    return {m for i in levels for m in PAIRS[i]}


def affine(h):
    """Materialize six matrices from the *trainable* four bases and two rank-2 deltas."""
    delta = torch.bmm(h.B,h.A)*.5
    w = torch.stack((h.W[0],h.W[1]-delta[0],h.W[1]+delta[0],
                     h.W[2]-delta[1],h.W[2]+delta[1],h.W[3]))
    d = .5*h.c
    b = torch.stack((h.b[0],h.b[1]-d[0],h.b[1]+d[0],h.b[2]-d[1],h.b[2]+d[1],h.b[3]))
    return w,b


def gather(bank,uv,layout):
    # layout [lane, query, 2, (offset, side)] comes from a GPU lookup, never from capture-time LOD.
    off,side = layout.unbind(-1)
    xy = uv.remainder(1.).unsqueeze(-2)*side.unsqueeze(-1).float()-.5
    lo = xy.floor()
    a,b = (xy-lo).unbind(-1)
    x,y = lo.long().unbind(-1)
    # All six Shift XR2 levels are powers of two. Bit masks also wrap -1 at the seam.
    mask = side-1
    x1,y1 = (x+1)&mask,(y+1)&mask
    x,y = x&mask,y&mask
    idx = torch.stack((off+y*side+x,off+y*side+x1,off+y1*side+x,off+y1*side+x1))
    tl,tr,bl,br = bank.index_select(0,idx.flatten()).view(*idx.shape,4).unbind(0)
    a,b = a[...,None],b[...,None]
    return (tl*(1-a)*(1-b)+tr*a*(1-b)+bl*(1-a)*b+br*a*b).flatten(-2)


class Packed:
    """One differentiable read bank. Original leaf parameters share its storage, not its steps."""
    def __init__(self,jobs,graph):
        self.jobs = jobs
        self.graph = graph
        self.device = jobs[0].device
        self.n = jobs[0].settings['samples_per_step']
        require(not graph or self.device=='cuda','Graph requires CUDA')
        require(all(j.settings['samples_per_step']==self.n for j in jobs),'Unequal lane shapes')
        self.lanes = len(jobs)
        self.heads = [j.model.head for j in jobs]
        self.params = [p for h in self.heads for p in h.parameters()]
        grids = [p for j in jobs for p in list(j.model.grids)[:6]]
        self.bank = torch.cat([p.detach().view(-1,4) for p in grids]).requires_grad_()
        self.slices,table = [],[]
        pos = 0
        with torch.no_grad():
            for j in jobs:
                meta = []
                for p in list(j.model.grids)[:6]:
                    side = len(p)
                    require(side>0 and side==p.shape[1] and side&(side-1)==0,'Power-of-two grid required')
                    meta.append([pos,side])
                    self.slices.append(slice(pos,pos+side**2))
                    p.set_(self.bank.detach()[self.slices[-1]].view_as(p))
                    pos += side**2
                table.extend([[meta[a],meta[b]] for a,b in PAIRS])
        self.table = torch.tensor(table,device=self.device)
        self.channel = torch.stack([j.lw for j in jobs])
        self.offset = torch.arange(self.lanes,device=self.device)[:,None]*6
        self.buffers = self.capture = None

    def feed(self,batches):
        queries,ys,idx = [],[],[]
        self.touched = []
        for j,b in zip(self.jobs,batches,strict=True):
            rq,truth = k.inputs(j,b)
            levels = [r for _,r in rq]
            self.touched.append(active(levels))
            queries.append(torch.cat([u for u,_ in rq]))
            ys.append(torch.cat(truth))
            idx.append([*levels,b[1]-int(b[1])])
        inputs = torch.stack(queries),torch.stack(ys),torch.tensor(idx,dtype=torch.float32,device=self.device)
        if self.buffers is None:
            self.lengths = [len(u) for u,_ in rq]
            self.segment = torch.cat([torch.full((n,),i,device=self.device,dtype=torch.long)
                                      for i,n in enumerate(self.lengths)])
            self.buffers = inputs
        else:
            for dst,src in zip(self.buffers,inputs):
                dst.copy_(src)

    def forward(self):
        uv,y,meta = self.buffers
        ids = (meta[:,:6].long()+self.offset).flatten()
        table = self.table.index_select(0,ids).view(self.lanes,6,2,2).index_select(1,self.segment)
        x = gather(self.bank,uv,table)
        mats,bias = zip(*(affine(h) for h in self.heads))
        w,b = (torch.cat(v).index_select(0,ids).unflatten(0,(self.lanes,6)) for v in (mats,bias))
        return [torch.bmm(u,w[:,i].transpose(1,2))+b[:,i,None]
                for i,u in enumerate(x.split(self.lengths,1))]

    def objective(self):
        _,truth,meta = self.buffers
        z = self.forward()
        pred = torch.cat((z[0],z[1],torch.lerp(z[2],z[3],meta[:,6,None,None]),z[4],z[5]),1)
        out = k.joint.l3.apply_decoder_postprocess(pred,self.jobs[0].mat,ste_clamp=True)
        residual = (out-truth).split(self.lengths[:3]+self.lengths[4:],1)
        def mse(x):
            return (x.square()*self.channel).mean((1,2))
        a,b,c,d,e = residual
        t = round(self.n*.35)/self.n
        return ((1-t)*(.55*mse(a)+.45*mse(b))+t*mse(c)+.125*(mse(d)+mse(e))
                +self.jobs[0].settings['lambda_delta']*mse(d-e))

    def differentiate(self):
        losses = self.objective()
        return losses.detach(),torch.autograd.grad(losses.sum(),[self.bank,*self.params])

    def bind_capture_leaves(self):
        # The eager reference may still own default-stream AccumulateGrad nodes.
        # Fresh leaves share weights with Adam, but never the old autograd edges.
        self.bank = self.bank.detach().requires_grad_()
        self.heads = [SimpleNamespace(**{name:p.detach().requires_grad_()
                      for name,p in j.model.head.named_parameters()}) for j in self.jobs]
        aliases = [v for h in self.heads for v in vars(h).values()]
        require(all(a.data_ptr()==p.data_ptr() for a,p in zip(aliases,self.params,strict=True)),
                'Capture parameter order changed')
        self.capture_leaves = (self.bank,*aliases)

    def capture_backward(self):
        # Capture first-write gradients. The captured kernels overwrite the same
        # buffers on every replay, with no accumulation into the optimizer leaves.
        for p in self.capture_leaves:
            p.grad = None
        losses = self.objective()
        losses.sum().backward()
        return losses.detach(),tuple(p.grad for p in self.capture_leaves)

    def record(self):
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            self.bind_capture_leaves()
            for _ in range(4):
                self.capture_backward()
            # Release warm-up allocations before entering the graph's private pool.
            for p in self.capture_leaves:
                p.grad = None
        torch.cuda.current_stream().wait_stream(stream)
        capture = torch.cuda.CUDAGraph()
        try:
            with torch.cuda.graph(capture,stream=stream):
                self.result = self.capture_backward()
        except RuntimeError as exc:
            if implicit_capture_error(exc):
                raise ImplicitCaptureError('cudaErrorStreamCaptureImplicit (906)') from exc
            raise
        self.capture = capture

    def backward(self,batches):
        self.feed(batches)
        if self.graph:
            if self.capture is None:
                self.record()
            self.capture.replay()
            losses,grads = self.result
        else:
            losses,grads = self.differentiate()
        for i,j in enumerate(self.jobs):
            for r,p in enumerate(list(j.model.grids)[:6]):
                p.grad = grads[0][self.slices[i*6+r]].view_as(p) if r in self.touched[i] else None
        for p,g in zip(self.params,grads[1:],strict=True):
            p.grad = g
        return losses


@torch.no_grad()
def constrain(j):
    spec = j.model.quant_spec
    params = list(j.model.grids)
    torch._foreach_clamp_min_(params,spec.quant_min)
    torch._foreach_clamp_max_(params,spec.quant_max)
    if j.step%16==0:
        for p in params:
            if p.shape[0]>=4:
                k.joint.l3.enforce_wrap_boundary_inplace(p,strength=1.)


def rate(j):
    t = j.settings
    prog = min(1.,(j.step-1)/max(1,t['steps']-1))
    ratio = t['lr_min_ratio']
    return ratio+.5*(1.-ratio)*(1.+math.cos(math.pi*prog))


class Engine:
    def __init__(self,jobs,mode):
        require(mode in MODES and (len(jobs)==1 or mode in ('flat','graph')),'Bad engine')
        self.mode,self.jobs = mode,jobs
        for j in jobs:
            if mode!='pack':
                for group in j.opt.param_groups:
                    group.update(foreach=False,fused=True)
        self.packed = Packed(jobs,mode=='graph') if mode in ('flat','graph') else None

    def backward(self,batches):
        for j in self.jobs:
            j.opt.zero_grad(set_to_none=True)
        if self.packed:
            return self.packed.backward(batches)
        j = self.jobs[0]
        loss = k.loss(j,batches[0],'pack')
        loss.backward()
        return loss.detach().view(1)

    def step(self):
        losses = self.backward([k.draw(j) for j in self.jobs])
        for j in self.jobs:
            j.step += 1
            mult = rate(j)
            for group in j.opt.param_groups:
                group['lr'] = group['base_lr']*mult
            j.opt.step()
            constrain(j)
        return losses
