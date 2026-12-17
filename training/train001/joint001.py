"""L3 baseline for the pilot. Preserve the 021B RNG call order including S's discarded draws."""
import hashlib
import math
import random
import time
import numpy as np
import torch

from pilot001 import phase, progress, require, tensor_hash
from ntc_lab import exp009_engine as l3
from ntc_lab.exp010 import _save
from plan018 import sizes
from resize017 import initial


class Decks:
    """One independent, resumable permutation per source mip."""
    def __init__(self, seed):
        self.seed, self.streams = seed, {}

    def draw(self, level, n, count):
        if level not in self.streams:
            self.streams[level] = (torch.Generator().manual_seed(self.seed+level),
                                   torch.empty(0, dtype=torch.long), 0)
        gen, ids, cursor = self.streams[level]
        parts = []
        while count:
            if cursor == len(ids):
                ids, cursor = torch.randperm(n, generator=gen), 0
            take = min(count, n-cursor)
            parts.append(ids[cursor:cursor+take])
            cursor += take
            count -= take
        self.streams[level] = (gen, ids, cursor)
        return torch.cat(parts)

    def state(self):
        return {k: (gen.get_state(), ids, pos) for k,(gen,ids,pos) in self.streams.items()}

    def restore(self, state):
        self.streams = {k: (torch.Generator().set_state(g), ids, pos)
                        for k,(g,ids,pos) in state.items()}


def sample_step(gen, rng, probs, counts, device, decks, n_total):
    """Generate the same jitter, LOD, continuous UVs and pair UVs for both orderings."""
    extra = 1 + int(rng.choice(5, p=probs))
    nc = round(n_total*.35)
    integer = []
    for level, w in ((0, .55), (extra, .45)):
        n = max(256, round((n_total-nc)*w))
        idx = torch.randint(0, counts[level], (n,), generator=gen, device=device)
        if decks is not None:
            idx = decks.draw(level, counts[level], n).to(device)
        jitter = (torch.rand((round(n*.5), 2), generator=gen, device=device)*2-1)*.5
        integer.append((level, w, idx, jitter))
    lod = float(rng.uniform(0., 5.))
    cont = torch.rand((max(256,nc),2), generator=gen, device=device)
    pair = int(rng.integers(0, 5))
    paired = torch.rand((max(1024,round(n_total*.25)),2), generator=gen, device=device)
    return integer, lod, cont, pair, paired


def distribution(v):
    x = v.detach().float().flatten()
    q = torch.quantile(x, x.new_tensor([.1,.5,.9])).tolist()
    return dict(zero=float((x==0).float().mean()), p10=q[0], p50=q[1], p90=q[2],
                total=float(x.double().sum()))


class Exposure:
    """Per physical texel, not per channel. Count each executed endpoint lookup."""
    def __init__(self, model, dims):
        self.arch = model.arch
        self.layers = {k: torch.zeros((4,n*n), device=model.grids[0].device)
                       for k,n in dims.items() if sum(k)<=5}
        self.params = {k:p for k,p in zip(dims,model.grids,strict=True) if sum(k)<=5}
        self.counts = torch.zeros(6, dtype=torch.long)

    @torch.no_grad()
    def observe(self, uv, level):
        keys = ((0,level), (1,max(0,level-1))) if self.arch=='B0' else (
            (0,level & ~1), (0,level | 1))
        for key in keys:
            n = self.params[key].shape[0]
            p = uv*n-.5
            low = p.floor()
            x,y = low.long().unbind(-1)
            a,b = (p-low).unbind(-1)
            offsets = torch.stack([(y+v)%n*n+(x+u)%n for v in (0,1) for u in (0,1)])
            weights = torch.stack([(1-a)*(1-b), a*(1-b), (1-a)*b, a*b]).flatten()
            layer = self.layers[key]
            layer[0].scatter_add_(0, offsets.flatten(), (weights>0).float())
            layer[1].scatter_add_(0, offsets.flatten(), weights)

    @torch.no_grad()
    def gradients(self):
        for k, p in self.params.items():
            if p.grad is not None:
                self.layers[k][2].add_(p.grad.ne(0).any(-1).flatten())
        return {k:p.clone() for k,p in self.params.items()}

    @torch.no_grad()
    def changes(self, old):
        for k, before in old.items():
            self.layers[k][3].add_((self.params[k]-before).abs().sum(-1).flatten())

    def report(self):
        return [dict(chain=k[0], mip=k[1], texels=v.shape[1], **{
                    key:distribution(row) for key,row in zip(
                        ('taps','weight','gradient_steps','l1_path'), v)}) for k,v in self.layers.items()]


def stream_hash(prev, *values):
    h = hashlib.sha256(prev.encode())
    for value in values:
        if isinstance(value, torch.Tensor):
            h.update(value.detach().contiguous().cpu().numpy().tobytes())
        else:
            h.update(repr(value).encode())
    return h.hexdigest()


class Joint:
    """Mutable training state for one architecture and one R/S trajectory."""
    def __init__(self, s, data, arch, order):
        self.device, self.mat = s.device, data['mat']
        self.settings = t = s.p['training']
        self.knots = s.p['knots']
        self.tag = f'{arch}/{order}'
        self.identity = [s.key,arch,order]
        self.grid = s.p['grids'][arch]
        self.model = initial(arch,self.grid,9,s.p['init_seed']).to(s.device)
        self.initial = tensor_hash(*self.model.parameters())
        self.dims = sizes(arch,self.grid)
        self.audit = Exposure(self.model, self.dims)
        self.raw = l3.build_physical_gt_mip_chain(self.mat, device=s.device)
        self.phys = l3.build_physical_gt_mip_chain_phys(self.mat, device=s.device)
        self.centers = [l3.make_texel_center_uvs(*g.shape[:2], device=s.device) for g in self.raw[:6]]
        self.counts = [len(x) for x in self.centers]
        self.hits = [torch.zeros(n,device=s.device,dtype=torch.int32) for n in self.counts]
        probs = l3.default_lod_weights(6, decay=.68)
        self.extra = probs[1:]/max(float(probs[1:].sum()),1e-8)
        lw = l3.build_channel_weights(self.mat,'fntc_source').to(s.device)
        self.lw = (lw/lw.mean()).view(1,9)
        self.opt = torch.optim.Adam([
            dict(params=list(self.model.grids),lr=t['lr_grid'],base_lr=t['lr_grid']),
            dict(params=list(self.model.head.parameters()),lr=t['lr_decoder'],base_lr=t['lr_decoder'])],
            betas=(.9,.999))
        l3.seed_everything(t['seed'])
        self.gen = torch.Generator(device=s.device).manual_seed(t['seed']+4242)
        self.rng = np.random.default_rng(t['seed']+4242)
        self.decks = Decks(s.p['permutation_seed']) if order == 'S' else None
        self.step, self.trace, self.timings = 0, [], []
        self.common_hash = self.index_hash = ''
        self.times = dict(forward=0., backward=0., adam=0., constraints=0.)
        self.events = []

    def save(self, path):
        np_state = np.random.get_state()
        _save(path,dict(python=random.getstate(),numpy=(np_state[0],np_state[1].tolist(),*np_state[2:]),
                        hits=self.hits,identity=self.identity, step=self.step, model=self.model.state_dict(),
                        optimizer=self.opt.state_dict(), rng=self.rng.bit_generator.state,
                        gen=self.gen.get_state(), cpu=torch.get_rng_state(),
                        gpu=torch.cuda.get_rng_state() if self.device=='cuda' else None,
                        decks=self.decks.state() if self.decks else None, common=self.common_hash,
                        indices=self.index_hash, trace=self.trace, timings=self.timings, times=self.times,
                        counters=self.audit.layers, counts=self.audit.counts))

    def load(self, path):
        d = torch.load(path,map_location='cpu',weights_only=True)
        require(d['identity']==self.identity, 'Unrelated checkpoint')
        self.model.load_state_dict(d['model'])
        self.opt.load_state_dict(d['optimizer'])
        self.rng.bit_generator.state = d['rng']
        self.gen.set_state(d['gen'])
        random.setstate(d['python'])
        np.random.set_state(d['numpy'])
        self.hits = [x.to(self.device) for x in d['hits']]
        torch.set_rng_state(d['cpu'])
        if self.device=='cuda':
            torch.cuda.set_rng_state(d['gpu'])
        if self.decks:
            self.decks.restore(d['decks'])
        self.common_hash, self.index_hash = d['common'],d['indices']
        self.step,self.trace,self.timings,self.times = d['step'],d['trace'],d['timings'],d['times']
        self.audit.layers = {k:v.to(self.device) for k,v in d['counters'].items()}
        self.audit.counts = d['counts']
        return self

    def loss(self, batch):
        integer, lod, cont, pair, paired = batch
        self.common_hash = stream_hash(self.common_hash, integer[1][0], integer[0][3],
                                       integer[1][3], lod, cont, pair, paired)
        self.index_hash = stream_hash(self.index_hash, integer[0][2], integer[1][2])
        grids = self.model._effective_grids()

        def post(y):
            return l3.apply_decoder_postprocess(y,self.mat,ste_clamp=True)

        def decode(uv, j):
            self.audit.observe(uv,j)
            return self.model.decode_integer_lod_raw(uv,j,eff_grids=grids)

        def gt(uv, level):
            return l3.sample_physical_gt_trilinear(self.phys,uv,level,self.mat)

        def mse(y, z):
            return torch.mean(((y-z)**2)*self.lw)

        total = torch.zeros((),device=self.device)
        n = self.settings['samples_per_step']
        nc = round(n*.35)
        for j, weight, idx, jitter in integer:
            self.audit.counts[j] += len(idx)
            self.hits[j].scatter_add_(0,idx,torch.ones_like(idx,dtype=torch.int32))
            height,width = self.raw[j].shape[:2]
            uv = self.centers[j].index_select(0,idx)
            nj = len(jitter)
            uv[:nj] = uv[:nj]+torch.stack([jitter[:,0]/width,jitter[:,1]/height],dim=-1)
            sampled = l3.physical_to_raw_tensor(l3.sample_bilinear_repeat_fast(
                self.phys[j],uv[:nj]),self.mat)
            target = torch.cat([sampled,self.raw[j].reshape(-1,9).index_select(0,idx[nj:])])
            total = total+float(weight*((n-nc)/n))*mse(post(decode(uv,j)),target)
        i = int(lod)
        approx = torch.lerp(decode(cont,i),decode(cont,i+1),lod-i)
        total = total+(nc/n)*mse(post(approx),gt(cont,lod))
        a,b = post(decode(paired,pair)),post(decode(paired,pair+1))
        x,y = gt(paired,float(pair)),gt(paired,float(pair+1))
        total = total+.25*(.5*(mse(a,x)+mse(b,y)))
        return total+self.settings['lambda_delta']*mse(a-b,x-y)

    def tick(self):
        self.step += 1
        t = self.settings
        prog = min(1.,(self.step-1)/max(1,t['steps']-1))
        mult = t['lr_min_ratio']+.5*(1.-t['lr_min_ratio'])*(1.+math.cos(math.pi*prog))
        for pg in self.opt.param_groups:
            pg['lr'] = pg['base_lr']*mult
        self.opt.zero_grad(set_to_none=True)
        def mark():
            if self.device=='cuda':
                event = torch.cuda.Event(enable_timing=True)
                event.record()
                return event
            return time.perf_counter()
        batch = sample_step(self.gen,self.rng,self.extra,self.counts,
                            self.device,self.decks,t['samples_per_step'])
        stamps = [mark()]
        loss = self.loss(batch)
        stamps.append(mark())
        loss.backward()
        stamps.append(mark())
        before = self.audit.gradients()
        stamps.append(mark())
        self.opt.step()
        stamps.append(mark())
        with torch.no_grad():
            spec = self.model.quant_spec
            params = list(self.model.grids)
            torch._foreach_clamp_min_(params,spec.quant_min)
            torch._foreach_clamp_max_(params,spec.quant_max)
            if self.step%16==0:
                for p in params:
                    if p.shape[0]>=4:
                        l3.enforce_wrap_boundary_inplace(p,strength=1.)
        stamps.append(mark())
        self.audit.changes(before)
        self.events.append(stamps)
        return loss.detach()

    def flush(self):
        if self.device=='cuda':
            torch.cuda.synchronize()
        for marks in self.events:
            for key,i in zip(self.times,(0,1,3,4)):
                a,b = marks[i:i+2]
                self.times[key] += a.elapsed_time(b)/1000 if self.device=='cuda' else b-a
        self.events.clear()

    def advance(self, folder, stop, measure):
        folder.mkdir(parents=True,exist_ok=True)
        while self.step<stop:
            target = min(stop,self.step+100, next(k for k in self.knots if k>self.step))
            with phase(self.timings, f'joint_{self.step+1}_{target}', self.device, folder):
                while self.step<target:
                    loss = self.tick()
                self.flush()
            if self.step in self.knots:
                with torch.no_grad():
                    entry = dict(step=self.step, loss=float(loss), shared=self.common_hash,
                                 indices=self.index_hash, samples=self.audit.counts.tolist(),
                                 lr=[g['lr'] for g in self.opt.param_groups],
                                 centers=[distribution(x) for x in self.hits],
                                 update=self.audit.report(), times=self.times.copy(),
                                 seconds=sum(p['seconds'] for p in self.timings),
                                 quality=measure(self.model))
                self.trace.append(entry)
            slot = 'mid' if self.step==self.knots[2] else 'end' if self.step==self.knots[3] else 'latest'
            self.save(folder/(slot+'.pt'))
            progress(f'{self.tag} L3 {self.step}/{self.knots[-1]}, loss={float(loss):.7g}')
        return self

    def check_resume(self, folder):
        """Smoke only. Compare a live step with one restored from the exact same boundary."""
        def post():
            self.tick()
            self.flush()
            state = self.opt.state_dict()['state']
            tensors = [p.detach().cpu().clone() for p in self.model.parameters()]
            moments = [values[name].detach().cpu().clone() for _,values in sorted(state.items())
                       for name in ('step','exp_avg','exp_avg_sq')]
            return (self.common_hash,self.index_hash),tensors+moments
        a,one = post()
        self.load(folder/'mid.pt')
        b,two = post()
        err = max(float((x-y).abs().max()) for x,y in zip(one,two,strict=True))
        require(a==b and err<=1e-6,'Resumed batch or Adam state mismatch')
        return dict(max_abs=err,shared=a[0],indices=a[1])

    def train_to(self, folder, stop, measure):
        # Never let an earlier periodic save replace the terminal continuation state.
        if stop==self.knots[-1] and (folder/'end.pt').exists():
            return self.load(folder/'end.pt')
        if stop==self.knots[2] and (folder/'mid.pt').exists():
            return self.load(folder/'mid.pt')
        if (folder/'latest.pt').exists():
            self.load(folder/'latest.pt')
        if self.step<self.knots[2] and (folder/'mid.pt').exists():
            self.load(folder/'mid.pt')
        require(self.step<=stop,'Cannot rewind missing checkpoint')
        return self.advance(folder,stop,measure)
