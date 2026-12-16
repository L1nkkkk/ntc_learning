"""PC EXP-016. Six integer readouts. Interpolate *raw* outputs before postprocessing."""
from __future__ import annotations

import copy
import math
from pathlib import Path

import torch
from torch import nn
import torch.nn.functional as F

from ntc_lab.exp008_infra import sample_bilinear_repeat_fast
from ntc_lab.exp010 import _save
from ntc_lab.exp011b_inputs import progress

G2_HEADS = ("shared", "lod_bias", "six_bias", "global_delta", "group_mean",
            "rank1", "rank2", "rank4", "direct6") + tuple(
    f"mlp{w}{suffix}" for w in (8, 16, 32) for suffix in ("", "_const", "_lod"))
HEADS = {"B0": ("shared", "direct6"), "G2": G2_HEADS}
# Predeclared. Neither the test scores nor the fitting loss select a candidate.
PAIRED = {"B0": HEADS["B0"], "G2": ("shared", "group_mean", "rank1", "rank2",
                                      "direct6", "mlp16_const", "mlp16_lod")}
SVD_MIN_RMS = 1 / 512


def variants():
    for arch, heads in HEADS.items():
        for name in heads:
            yield arch, name, "frozen"
            if name in PAIRED[arch]:
                yield arch, name, "locked"
                yield arch, name, "joint"


def features(arch, grids, uv, level):
    """Tuple of BC7 chains, same physical LODs as EXP-015. Only LOD 0..5 is fitted."""
    if not 0 <= level <= 5:
        raise ValueError(level)
    if arch == "B0":
        first, second = grids[0][level], grids[1][max(0, level - 1)]
    else:
        even = level & ~1
        first, second = grids[0][even:even+2]
    return torch.cat([sample_bilinear_repeat_fast(g, uv) for g in (first, second)], -1)


def chains(m, arch):
    return (m.pyr0, m.pyr1) if arch == "B0" else (m.grids,)


class Head(nn.Module):
    """Parameters are row-major, in the same order used by decoder016.comp."""
    def __init__(self, name, channels):
        super().__init__()
        if name not in G2_HEADS:
            raise ValueError(name)
        self.name = name
        self.channels = c = channels
        self.rank = int(name[-1]) if name.startswith("rank") else 0
        self.hidden = int(name.split("_")[0][3:]) if name.startswith("mlp") else 0
        self.input_dim = 8 + int(self.hidden > 0 and "_" in name)
        self.groups = 3 if self.rank or name == "group_mean" else 6 if name == "direct6" else 1
        param = lambda *s: nn.Parameter(torch.zeros(*s))
        if self.hidden:
            self.first = param(self.hidden, self.input_dim)
            self.shift = param(self.hidden)
            self.second = param(c, self.hidden)
            self.out = param(c)
        else:
            self.W = param(self.groups, c, 8)
            self.b = param(6 if name == "six_bias" else self.groups, c)
            if self.rank:
                self.A = param(3, self.rank, 8)
                self.B = param(3, c, self.rank)
                self.c = param(3, c)
            elif name == "global_delta":
                self.U = param(c, 8)
                self.c = param(c)
            elif name == "lod_bias":
                self.c = param(c)

    def mlp(self, z, s):
        if self.input_dim == 9:
            z = torch.cat((z, s if self.name.endswith("_lod") else torch.zeros_like(s)), -1)
        hidden = F.leaky_relu(F.linear(z, self.first, self.shift), negative_slope=.1)
        return F.linear(hidden, self.second, self.out)

    def forward(self, z, level):
        parity = (level & 1) - .5
        if self.hidden:
            return self.mlp(z, z.new_full((*z.shape[:-1], 1), parity))
        g = level // 2 if self.groups == 3 else level if self.groups == 6 else 0
        y = F.linear(z, self.W[g], self.b[level if self.name == "six_bias" else g])
        if self.rank:
            y = y + parity * F.linear(F.linear(z, self.A[g]), self.B[g], self.c[g])
        elif self.name == "global_delta":
            y = y + parity * F.linear(z, self.U, self.c)
        elif self.name == "lod_bias":
            y = y + parity * self.c
        return y

    def packed(self):
        return torch.cat([p.detach().flatten() for p in self.parameters()]).half().cpu()

    def deployed(self):
        return copy.deepcopy(self).eval().requires_grad_(False).half().float()


def expected_params(name, c):
    """Independent FP16 scalar count, before GL uniform expansion."""
    if name.startswith("mlp"):
        width = int(name.split("_")[0][3:])
        return (9 + int("_" in name) + c) * width + c
    if name.startswith("rank"):
        return 3 * (10*c + int(name[-1])*(8+c))
    return c * dict(shared=9, six_bias=14, lod_bias=10, global_delta=18,
                    group_mean=27, direct6=54)[name]


def ols(x, y, rank=0):
    """Intercept is unconstrained. Reduce the rank of predicted changes, not GT PCA."""
    x, y = (a.reshape(-1, a.shape[-1]).cpu().double() for a in (x, y))
    mx, my = x.mean(0), y.mean(0)
    x = x - mx
    # FP32 bilinear filtering leaves roundoff in exact null directions of tiny mips.
    # Use a truncated pseudoinverse instead of fitting this noise in double precision.
    u, s, vt_x = torch.linalg.svd(x, full_matrices=False)
    # Half a U8 step RMS in the feature domain. Same cutoff for both backbones.
    keep = s > math.sqrt(len(x)) * SVD_MIN_RMS
    w = (vt_x[keep].T / s[keep]) @ (u[:,keep].T @ (y-my))
    if not rank:
        return w.T, my - mx @ w
    _, _, vt = torch.linalg.svd(x @ w, full_matrices=False)
    v = vt[:rank]
    a = w @ v.T
    return a.T, v.T, my - mx @ a @ v


@torch.no_grad()
def linear_fit(name, x, y):
    """x and y have shape [6, UV, channels]. Fit with an equal weight per endpoint."""
    x, y = x.cpu().double(), y.cpu().double()
    h = Head(name, y.shape[-1])
    if name == "six_bias":
        mx, my = x.mean(1), y.mean(1)
        w, _ = ols(x-mx[:, None], y-my[:, None])
        h.W[0].copy_(w)
        h.b.copy_(my-mx @ w.T)
    elif name == "direct6":
        for i in range(6):
            w, b = ols(x[i], y[i])
            h.W[i].copy_(w)
            h.b[i].copy_(b)
    elif h.groups == 3:
        for g in range(3):
            j = 2*g
            w, b = ols(x[j], .5*(y[j]+y[j+1]))
            h.W[g].copy_(w)
            h.b[g].copy_(b)
            if h.rank:
                a, v, c = ols(x[j], y[j+1]-y[j], h.rank)
                h.A[g].copy_(a)
                h.B[g].copy_(v)
                h.c[g].copy_(c)
    else:
        w, b = ols(x, y)
        h.W[0].copy_(w)
        h.b[0].copy_(b)
        diff = y[1::2] - y[::2]
        if name == "global_delta":
            u, c = ols(x[::2], diff)
            h.U.copy_(u)
            h.c.copy_(c)
        elif name == "lod_bias":
            h.c.copy_(diff.mean((0, 1)))
    return h


def fit_head(name, x, y, opts, path: Path, key):
    """Cache MLP weights, optimizer and sample RNG every 100 steps and at completion."""
    if not name.startswith("mlp"):
        return linear_fit(name, x, y).to(x.device)
    h = Head(name, y.shape[-1]).to(x.device)
    # Start all three input ablations of one width with identical predictions.
    init = linear_fit("shared", x, y)
    with torch.no_grad():
        h.first[:8, :8].copy_(torch.eye(8))
        h.shift[:8].fill_(.16)
        h.second[:, :8].copy_(init.W[0])
        h.out.copy_(init.b[0] - .16*init.W[0].sum(1))
        gen = torch.Generator().manual_seed(opts["seed"])
        h.first[8:, :8].copy_(torch.randn(h.hidden-8, 8, generator=gen)*.4)
    adam = torch.optim.Adam(h.parameters(), lr=opts["lr"])
    rng = torch.Generator(device=x.device).manual_seed(opts["seed"])
    start = 0
    if path.exists():
        saved = torch.load(path, map_location="cpu", weights_only=True)
        if saved["key"] != key:
            raise ValueError(f"Incompatible MLP cache {path}")
        h.load_state_dict(saved["weights"])
        start = saved["step"]
        adam.load_state_dict(saved["adam"])
        rng.set_state(saved["rng"])
    s = (torch.arange(6, device=x.device)%2-.5)[:, None, None].expand(6, x.shape[1], 1)
    x, s, y = (t.flatten(0, 1) for t in (x, s, y))
    for i in range(start, opts["steps"]):
        idx = torch.randint(len(x), (opts["batch"],), generator=rng, device=x.device)
        adam.param_groups[0]["lr"] = opts["lr"]*(.55+.45*math.cos(math.pi*i/opts["steps"]))
        adam.zero_grad(set_to_none=True)
        loss = F.mse_loss(h.mlp(x[idx], s[idx]), y[idx])
        loss.backward()
        adam.step()
        if (i+1)%100 == 0 or i+1 == opts["steps"]:
            if not torch.isfinite(loss):
                raise FloatingPointError(name)
            path.parent.mkdir(parents=True, exist_ok=True)
            _save(path, dict(key=key, step=i+1, weights=h.state_dict(),
                             adam=adam.state_dict(), rng=rng.get_state()))
            progress(f"{name} frozen fit {i+1}/{opts['steps']}, raw MSE {loss.item():.6g}")
    return h.eval()


class Trainable(nn.Module):
    """Adapter for the repository's L3 engine. Grid names activate its projection and LR."""
    def __init__(self, base, arch, head, joint):
        super().__init__()
        self.arch, self.quant_spec = arch, base.quant_spec
        self.head = copy.deepcopy(head).requires_grad_(True)
        self.grids = nn.ParameterList(nn.Parameter(p.detach().clone(), requires_grad=joint)
                                      for chain in chains(base, arch) for p in chain)
        self.cut = len(chains(base, arch)[0])

    def _effective_grids(self):
        if self.arch == "B0":
            grids = list(self.grids)
            return grids[:self.cut], grids[self.cut:]
        return (self.grids,)

    def decode_integer_lod_raw(self, uv, lod_int, *, eff_grids):
        return self.head(features(self.arch, eff_grids, uv, lod_int), lod_int)

    def decode_continuous_lod_raw(self, uv, lod, *, eff_grids):
        i = int(lod)
        raw = self.decode_integer_lod_raw(uv, i, eff_grids=eff_grids)
        if lod == i:
            return raw
        other = self.decode_integer_lod_raw(uv, i+1, eff_grids=eff_grids)
        return torch.lerp(raw, other, lod-i)

    @torch.no_grad()
    def copy_into(self, base):
        result = copy.deepcopy(base)
        for dest, source in zip(chains(result, self.arch), self._effective_grids(), strict=True):
            for dst, src in zip(dest, source, strict=True):
                dst.copy_(src)
        return result
