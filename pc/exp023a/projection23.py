"""Offline EXP-023A. All optimization is in the original B2 feature coordinates.
The 4K solver streams circular bands. No Jacobian, test UV or renderer is needed here.
"""
from copy import deepcopy
import math

import numpy as np
import torch

from bc7_018 import encode
from models21 import ridge
from ntc_lab.models.fntc import feature_to_uint8_np
from plan018 import sizes

LIMIT = 127.5 / 256
RIDGE = .0005
BAND = 128
STEPS = 24
QUANTILE = .001
SAMPLES = 65536


def blocks(x):
    h, w, c = x.shape
    return x.reshape(h//2, 2, w//2, 2, c).transpose(1, 2).reshape(h//2, w//2, 4*c)


def unblock(x):
    h, w = x.shape[:2]
    return x.reshape(h, w, 2, 2, -1).transpose(1, 2).reshape(2*h, 2*w, -1)


def spec(arch):
    """Physical keys consumed by one independent inverse problem."""
    if arch == 'G2':
        for j in (0, 2, 4):
            yield j, ((0, j), (0, j+1))
    elif arch == 'B0':
        yield 0, ((0, 0), (1, 0), (0, 1))
        for j in range(2, 6):
            yield j, ((0, j), (1, j-1))
    else:
        raise ValueError(arch)


@torch.no_grad()
def local(arch, h, levels):
    """Float version of 021B project, including the original chunk order and factors of two."""
    device = h.W.device
    out = {}
    for j, keys in spec(arch):
        if arch == 'B0' and j >= 2:
            z = (levels[j].to(device)-h.b[0]) @ ridge(h.W[0].T)
            out[keys[0]], out[keys[1]] = z.cpu().chunk(2, -1)
            continue
        width = 20 if arch == 'G2' else 24

        def observe(z):
            hi, lo = z[:, :16].reshape(-1, 4, 4), z[:, 16:20]
            a = h(torch.cat((hi, lo[:, None].expand(-1, 4, 4)), -1), j).flatten(1)
            b = h(torch.cat((hi.mean(1) if width == 20 else z[:, 20:], lo), -1), j+1)
            return torch.cat((a, 2*b), 1)

        b = observe(torch.zeros(1, width, device=device))
        pinv = ridge(observe(torch.eye(width, device=device))-b)
        n = len(levels[j+1])
        z = torch.empty(n, n, width)
        for start in range(0, n, 64):
            end = min(start+64, n)
            a = blocks(levels[j][2*start:2*end]).reshape(-1, 36)
            y = torch.cat((a, 2*levels[j+1][start:end].reshape(-1, 9)), 1)
            z[start:end] = ((y.to(device)-b) @ pinv).cpu().view(-1, n, width)
        out[keys[0]] = unblock(z[..., :16])
        out[keys[1]] = z[..., 16:20]
        if width == 24:
            out[keys[2]] = z[..., 20:]
    return out


def group_slice(arch, key):
    chain, j = key
    return (j//2, j % 2) if arch == 'G2' else (0, chain)


def calibration(arch, source):
    """Share a transform everywhere a head reads the same four channels."""
    groups = 3 if arch == 'G2' else 1
    pools = {(g, k): [] for g in range(groups) for k in range(2)}
    rng = torch.Generator().manual_seed(2301)
    for key, field in sorted(source.items()):
        values = field.reshape(-1, 4)
        if len(values) > SAMPLES:
            values = values[torch.randint(len(values), (SAMPLES,), generator=rng)]
        pools[group_slice(arch, key)].append(values)
    qs = torch.tensor([QUANTILE, 1-QUANTILE])
    ranges = [torch.quantile(torch.cat(pools[key]), qs, dim=0) for key in sorted(pools)]
    low, high = torch.cat(ranges, dim=1).reshape(2, groups, 8)
    return (low+high)*.5, ((high-low)/(2*LIMIT)).clamp_min(.125)


@torch.no_grad()
def fold(h, offset, scale):
    """h(offset + scale*u, j) = result(u, j), before clipping/rounding."""
    if not (torch.isfinite(offset).all() and torch.isfinite(scale).all() and (scale > 0).all()):
        raise ValueError('Invalid calibration')
    out = deepcopy(h)
    offset, scale = offset.to(h.W), scale.to(h.W)
    out.b.add_((h.W @ offset.unsqueeze(-1)).squeeze(-1))
    out.W.mul_(scale[:, None])
    if h.rank:
        out.c.add_((h.B @ (h.A @ offset.unsqueeze(-1))).squeeze(-1))
        out.A.mul_(scale[:, None])
    return out


def transform(arch, key, mapping):
    g, k = group_slice(arch, key)
    return tuple(z[g, k*4:k*4+4] for z in mapping)


def up(x):
    """Periodic, pixel-centered bilinear interpolation, 2x spatial, returned in 2x2 order."""
    def pair(z, axis):
        return torch.stack([.75*z+.25*torch.roll(z, shift, axis) for shift in (1, -1)], axis+2)
    # H W 2(y) 2(x) C
    return pair(pair(x, 0), 1).flatten(2, 3)


def predict(z, coupled, single):
    """Return an eight-channel vector per observed texel, before the affine readout."""
    if single:
        return (z,)
    hi, lo = z[..., :16].unflatten(-1, (4, 4)), z[..., 16:20]
    high = torch.cat((hi, up(lo) if coupled else lo.unsqueeze(-2).expand_as(hi)), -1)
    low = torch.cat((hi.mean(-2) if z.shape[-1] == 20 else z[..., 20:], lo), -1)
    return high, low


def matrices(h, j, single):
    if not h.rank:
        return [(h.W[0], h.b[0])] * (1 if single else 2)
    g = j//2
    return [(h.W[g]+s*(h.B[g] @ h.A[g]), h.b[g]+s*h.c[g]) for s in (-.5, .5)]


def energy(z, targets, heads, coupled):
    """Half squared error, 2x amplitude for the second observation, original B3 ridge."""
    value = RIDGE * z.square().sum()
    for k, (x, y, (w, b)) in enumerate(zip(predict(z, coupled, len(heads)==1), targets, heads)):
        value = value + (4 if k else 1) * (torch.nn.functional.linear(x, w, b)-y).square().sum()
    return value*.5


def iterate(z, lo, hi, targets, heads, coupled, steps, lipschitz):
    """Accelerated projected gradient. Work in p=D*z with D=2 for coarse unknowns."""
    d = torch.ones(z.shape[-1], device=z.device)
    d[16:] = 2
    low, high = lo*d, hi*d
    x = torch.clamp(z*d, low, high)
    y, t = x, 1.
    for _ in range(steps):
        with torch.enable_grad():
            v = y.detach().requires_grad_(True)
            grad, = torch.autograd.grad(energy(v/d, targets, heads, coupled), v)
        nxt = torch.clamp(y-grad/lipschitz, low, high)
        t1 = (1+math.sqrt(1+4*t*t))/2
        y = nxt + ((t-1)/t1)*(nxt-x)
        t, x = t1, nxt
    return x/d


@torch.no_grad()
def solve(arch, h, levels, original, mapping, coupled, steps=STEPS, band=BAND):
    """A step touches adjacent coarse rows at most once. Discard a full dependency halo."""
    if steps <= 0 or band <= 0:
        raise ValueError('Expected positive step and band counts')
    device = h.W.device
    grids = {key: torch.empty_like(v, memory_format=torch.contiguous_format)
             for key, v in original.items()}
    for j, keys in spec(arch):
        single = arch == 'B0' and j >= 2
        heads = matrices(h, j, single)
        # Both preconditioned observation maps (including the 2x factor) have norm <= 1.
        lipschitz = RIDGE + sum(torch.linalg.matrix_norm(w.cpu().double(), 2).item()**2 for w, _ in heads)
        aff = [transform(arch, key, mapping) for key in keys]
        mid, scale = [torch.cat((row[0] if single else row[0].repeat(4), *row[1:])).to(device)
                      for row in zip(*aff)]
        lower, upper = mid-LIMIT*scale, mid+LIMIT*scale
        n = len(levels[j if single else j+1])
        halo = steps if coupled and not single and n > band else 0
        for start in range(0, n, band):
            end = min(n, start+band)
            ids = torch.arange(start-halo, end+halo) % n
            if single:
                z = torch.cat([original[k][ids] for k in keys], -1)
                targets = [levels[j][ids].to(device)]
            else:
                idx = torch.stack([2*ids, 2*ids+1], 1).flatten()
                z = torch.cat([blocks(original[keys[0]][idx]), *[original[k][ids] for k in keys[1:]]], -1)
                targets = [blocks(levels[j][idx]).unflatten(-1, (4, 9)).to(device),
                           levels[j+1][ids].to(device)]
            result = iterate(z.to(device), lower, upper, targets, heads, coupled,
                             steps, lipschitz)[halo:halo+end-start].cpu()
            if not single:
                grids[keys[0]][2*start:2*end] = unblock(result[..., :16])
            for key, v in zip(keys if single else keys[1:], (result if single else result[..., 16:]).split(4, -1)):
                grids[key][start:end] = v
    return grids


def encode_grids(arch, side, grids, mapping):
    """Keep every mip and the alpha_fast codec identical to B3."""
    payload, stats = {}, []
    for key, n in sizes(arch, side).items():
        if key in grids:
            mid, scale = transform(arch, key, mapping)
            x = (grids[key]-mid)/scale
            if not torch.isfinite(x).all():
                raise ValueError('Non-finite latent grid')
            stats.append(dict(key=list(key), count=x.numel(), outside=int((x.abs()>LIMIT+1e-5).sum()),
                              peak=float(x.abs().max())))
            pixels = np.empty(x.shape, np.uint8)
            for i in range(0, n, 128):
                pixels[i:i+128] = feature_to_uint8_np(x[i:i+128].numpy())
        else:
            if sum(key) <= 5:
                raise ValueError('Missing active mip')
            pixels = np.full((n, n, 4), 128, 'u1')
        payload[key] = encode(pixels, 'fast')
    return payload, stats
