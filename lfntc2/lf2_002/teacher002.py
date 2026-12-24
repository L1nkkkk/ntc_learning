"""PyTorch-only LFNTC-T inference, feature taps and checkpoint reader (no trainer/Godot)."""
import hashlib
import math
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

FORMAT = 'lfntc-t/1'
PAIRS = ((0, 1), (0, 1), (2, 1), (2, 3), (4, 3), (4, 5))
CHANNELS = 'R G B NX NY NZ Rough Metal AO'
# Grid width per physical level, hidden width per endpoint, number of hidden layers.
SPECS = {
    'xr2': (4, 0, 0), 'a4': (4, 0, 0), 'a8': (8, 0, 0),
    'a16': (16, 0, 0), 'a32': (32, 0, 0),
    'm4h32': (4, 32, 1), 'm8h32': (8, 32, 1), 'm16h32': (16, 32, 1),
    'm16h64': (16, 64, 1), 'm16h128': (16, 128, 1), 'm16h256': (16, 256, 1),
    'base': (16, 128, 3), 'm32h128d3': (32, 128, 3), 'large': (32, 256, 4),
}


def file_sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def post(raw):
    x = raw.clamp(0, 1)
    n = F.normalize(x[..., 3:6] * 2 - 1, dim=-1, eps=1e-6)
    return torch.cat((x[..., :3], (n + 1) * .5, x[..., 6:]), -1)


def mix(z, lod):
    """Six raw endpoints [6,N,9]. Interpolate BEFORE clamping and normalizing."""
    if not isinstance(lod, torch.Tensor) or lod.ndim == 0:
        value = float(lod)
        if not 0 <= value <= 5:
            raise ValueError('Expected LOD in [0,5]')
        i = min(int(value), 4)
        return post(torch.lerp(z[i], z[i+1], value-i))
    if lod.shape != (z.shape[1],) or not bool(((lod >= 0) & (lod <= 5)).all()):
        raise ValueError('Expected one finite LOD in [0,5] per UV')
    lod = lod.to(z)
    i = lod.long().clamp_max(4)
    row = torch.arange(len(lod), device=z.device)
    return post(torch.lerp(z[i, row], z[i+1, row], (lod-i)[:, None]))


def sample(bank, taps):
    indices, weights = taps
    v = bank.index_select(0, indices.flatten()).view(*indices.shape, bank.shape[-1])
    return (v * weights).sum(-2)


def xr2_affine(p):
    diff = .5 * torch.bmm(p['B'], p['A'])
    def expand(a, d):
        return torch.stack([a[0], a[1]-d[0], a[1]+d[0], a[2]-d[1], a[2]+d[1], a[3]])
    return expand(p['W'], diff).mT, expand(p['b'], .5 * p['c'])[:, None, :]


class Teacher(nn.Module):
    """One material, six periodic feature maps and endpoint-specific residual heads."""
    def __init__(self, arch, side):
        super().__init__()
        if arch not in SPECS or side not in (64, 128, 256, 1024):
            raise ValueError('Invalid LF2-002 architecture or resolution')
        self.arch, self.side = arch, side
        self.info = {}
        ch, width, depth = SPECS[arch]
        sizes = (side >> torch.arange(6))[:, None]
        self.register_buffer('sizes', sizes, persistent=False)
        self.register_buffer('offsets', sizes.square().cumsum(0)-sizes.square(), persistent=False)
        self.register_buffer('order', torch.tensor(PAIRS).T.contiguous(), persistent=False)
        self.bank = nn.Parameter(torch.zeros(int(sizes.square().sum()), ch))
        if arch == 'xr2':
            layout = dict(W=(4, 9, 8), b=(4, 9), A=(2, 2, 8), B=(2, 9, 2), c=(2, 9))
            self.head = nn.ParameterDict({k: nn.Parameter(torch.zeros(v)) for k,v in layout.items()})
        else:
            self.w = nn.Parameter(torch.zeros(6, ch*2, 9))
            self.b = nn.Parameter(torch.zeros(6, 1, 9))
        self.layers = nn.ParameterList()
        if depth:
            dims = [2*ch] + [width]*depth + [9]
            for a, b in zip(dims, dims[1:]):
                self.layers.extend([nn.Parameter(torch.zeros(6, a, b)), nn.Parameter(torch.zeros(6, 1, b))])

    @torch.no_grad()
    def initialize(self, bank, head, seed):
        """Embed a warmed XR2 exactly. New inputs and the residual output have zero readout."""
        if bank.shape != (len(self.bank), 4):
            raise ValueError('Wrong XR2 bank')
        self.bank[:, :4].copy_(bank)
        if self.arch == 'xr2':
            self.head.load_state_dict(head)
            return
        gen = torch.Generator(device=self.bank.device).manual_seed(seed)
        ch = self.bank.shape[1]
        if ch > 4:
            self.bank[:, 4:].uniform_(-.05, .05, generator=gen)
        w, b = xr2_affine(head)
        self.w.zero_()
        self.w[:, :4].copy_(w[:, :4])
        self.w[:, ch:ch+4].copy_(w[:, 4:])
        self.b.copy_(b)
        for i in range(0, len(self.layers), 2):
            a, d = self.layers[i], self.layers[i+1]
            if i == len(self.layers)-2:
                a.zero_()
                d.zero_()
            else:
                a.normal_(0., math.sqrt(2/a.shape[1]), generator=gen)
                d.normal_(0., .03, generator=gen)

    def taps(self, uv):
        if uv.ndim != 2 or uv.shape[1] != 2:
            raise ValueError('UV must be [N,2]')
        xy = uv.to(self.bank).remainder(1)[None] * self.sizes[..., None] - .5
        lo = xy.floor()
        x, y = lo.long().unbind(-1)
        a, b = (xy-lo).unbind(-1)
        mask = self.sizes-1
        x0, x1 = x & mask, (x+1) & mask
        y0, y1 = self.offsets+(y & mask)*self.sizes, self.offsets+((y+1) & mask)*self.sizes
        idx = torch.stack((y0+x0, y0+x1, y1+x0, y1+x1), -1)
        return idx, torch.stack(((1-a)*(1-b), a*(1-b), (1-a)*b, a*b), -1)[..., None]

    def grids(self):
        return tuple(p.view(self.side >> i, self.side >> i, -1) for i,p in
                     enumerate(self.bank.split([(self.side >> i)**2 for i in range(6)])))

    def features(self, uv):
        return sample(self.bank, self.taps(uv))

    def decode(self, f):
        x = torch.cat([f.index_select(0, j) for j in self.order.unbind()], dim=-1)
        w, b = xr2_affine(self.head) if self.arch == 'xr2' else (self.w, self.b)
        z = torch.bmm(x, w) + b
        if self.layers:
            r = x
            for i in range(0, len(self.layers), 2):
                r = torch.bmm(r, self.layers[i]) + self.layers[i+1]
                if i+2 < len(self.layers):
                    r = F.relu(r)
            z = z + r
        return z

    def endpoints(self, uv):
        return self.decode(self.features(uv))

    def forward(self, uv, lod):
        return mix(self.endpoints(uv), lod)


def load_teacher(path, device='cpu', expected_sha=None):
    """Load a frozen teacher. Model parameters stay frozen while UV gradients are supported."""
    if expected_sha is not None and file_sha(path) != expected_sha:
        raise ValueError('Wrong teacher file digest')
    data = torch.load(path, map_location='cpu', weights_only=True)
    info = data['info']
    if (info['format'] != FORMAT or info['channels'] != CHANNELS or
            info['pairs'] != [list(p) for p in PAIRS] or info['spec'] != list(SPECS[info['arch']])):
        raise ValueError('Incompatible teacher metadata')
    model = Teacher(info['arch'], info['side'])
    if any(v.dtype != torch.float32 or not torch.isfinite(v).all() for v in data['state'].values()):
        raise ValueError('Non-finite or non-FP32 teacher')
    model.load_state_dict(data['state'], strict=True)
    model.info = info
    return model.to(device).eval().requires_grad_(False)
