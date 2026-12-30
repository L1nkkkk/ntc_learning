"""Exact sampled BC7 blocks and graph replay for the FBR-004 training loop.

Graph capture owns neither the Adam step nor its learning-rate clock. There is
one replay object per phase and quantization setting, never per UV batch.
"""

from types import SimpleNamespace
from plan3 import L, m, require, torch
import timing4 as t

CANDIDATES = ("tiles", "graph", "graph_tiles", "fused_tiles", "graph_fused_tiles")
ENGINES = ("eager", *CANDIDATES)
NAMES = ("detail", "base", "wr", "wb", "bias")


def optimizer(model, engine):
    require(engine in ENGINES, "unknown training engine")
    return torch.optim.Adam(
        [{"params": [model.detail, model.base]}, {"params": [model.wr, model.wb, model.bias]}],
        eps=1e-8,
        foreach=False,
        **({"fused": True} if "fused" in engine else {}),
    )


class Tiles:
    """Four F0 blocks per UV, including duplicates. F1..F10 remain dense.

    The tile order and inside-tile order exactly match timing4._maps. Routing
    uses wrapped texel indices, including at seams. No nonzero/unique or dynamic
    device allocations dependent on the values of the indices are needed.
    """

    def __init__(self, maps):
        take, restore, self.weights = maps
        require(L.side == 1024 and L.batch == 4096, "tile layout changed")
        n = L.side**2
        self.blocks = take[:n].reshape(-1, 16)
        self.suffix = take[n:]
        self.taps = torch.arange(4 * L.batch, device=take.device, dtype=torch.long) * 16
        self.tail = restore[n:] - n + len(self.taps) * 16

    def decode(self, grid, indices):
        a = indices[0].reshape(-1)
        # F0 linear index is yyyyyyyyyyxxxxxxxxxx, tile index yyyyyyyyxxxxxxxx.
        tile = ((a >> 12) << 8) | ((a >> 2) & 255)
        local = ((a >> 8) & 12) | (a & 3)
        take = torch.cat((self.blocks.index_select(0, tile).flatten(), self.suffix))
        tail = self.tail.index_select(0, indices[1:].reshape(-1) - L.side**2)
        restore = torch.cat((self.taps + local, tail))
        decoded, _ = t._mode6(grid, (take, restore, self.weights))
        return decoded


def samples(grid, st, maps, tiles):
    if maps is None:
        return m.lookup(grid, st)
    if tiles is None:
        decoded, _ = t._mode6(grid, maps)
        return m.lookup(t._ste(grid, decoded), st)
    # Apply the identity STE at the gathered values. Keep the original
    # index_select backward: repeated taps still accumulate into the same texel.
    ids, weights = st
    hard = tiles.decode(grid, ids)
    v = torch.index_select(grid, 0, ids.reshape(-1))
    values = t._ste(v, hard)
    return (values.reshape(*ids.shape, -1) * weights[..., None]).sum(-2)


def backward(model, points, dims, physical, phase, sbr, maps, tiles):
    st = m.stencils(points, dims)
    grid = torch.cat((model.detail, model.base))
    x = samples(grid, st, maps, tiles)
    y, h = t._forward(x, model, phase, sbr)
    loss = m.losses(y, h, m.target(physical, st), "warm" if phase == 0 else "P")
    loss.backward()
    return loss.detach()


class Replay:
    """Bind new autograd leaves on a side stream, as in LF2-001.

    Inputs are overwritten before *every* replay. Warmups never advance Adam,
    clamp parameters or consume the training stream. Graph gradients live in
    graph-owned storage and are overwritten rather than accumulated.
    """

    def __init__(self, model, points, args):
        self.params = tuple(getattr(model, n) for n in NAMES)
        self.uv = points.detach().clone()
        stream = torch.cuda.Stream(device=points.device)
        origin = torch.cuda.current_stream(points.device)
        stream.wait_stream(origin)
        with torch.cuda.stream(stream):
            leaves = tuple(p.detach().requires_grad_() for p in self.params)
            view = SimpleNamespace(**dict(zip(NAMES, leaves, strict=True)))
            for _ in range(4):
                for p in leaves:
                    p.grad = None
                backward(view, self.uv, *args)
            for p in leaves:
                p.grad = None
        origin.wait_stream(stream)
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph, stream=stream):
            self.loss = backward(view, self.uv, *args)
        self.leaves = leaves
        self.grads = tuple(p.grad for p in leaves)
        require(all(g is not None for g in self.grads), "missing graph gradient")

    def __call__(self, points):
        self.uv.copy_(points)
        self.graph.replay()
        for p, g in zip(self.params, self.grads, strict=True):
            p.grad = g
        return self.loss


class Stepper:
    def __init__(self, model, optim, dims, physical, phase, sbr, maps, engine):
        require(engine in ENGINES, "bad engine")
        self.model, self.optim = model, optim
        self.phase = phase
        self.args = (dims, physical, phase, sbr)
        self.maps = maps
        self.tiles = Tiles(maps) if maps is not None and "tiles" in engine else None
        self.record = "graph" in engine
        self.graphs = {}
        require(not self.record or physical.is_cuda, "CUDA Graph requires CUDA")

    def step(self, points, quantized, i, n):
        self.optim.zero_grad(set_to_none=True)
        if quantized and self.maps is None:
            raise ValueError("missing BC7 layout")
        args = (*self.args, self.maps if quantized else None, self.tiles if quantized else None)
        if self.record:
            if quantized not in self.graphs:
                self.graphs[quantized] = Replay(self.model, points, args)
            loss = self.graphs[quantized](points)
        else:
            loss = backward(self.model, points, *args)
        for group, lr in zip(self.optim.param_groups, t._rates(self.phase, i, n), strict=True):
            group["lr"] = lr
        self.optim.step()
        with torch.no_grad():
            self.model.detail.clamp_(-m.LIMIT, m.LIMIT)
            self.model.base.clamp_(-m.LIMIT, m.LIMIT)
        return loss

    @torch.no_grad()
    def proof(self, points, folder, step):
        # The archive proof still covers the full chain, even on the tile path.
        grid = torch.cat((self.model.detail, self.model.base))
        decoded, fields = t._mode6(grid, self.maps)
        if self.tiles is not None:
            ids, _ = m.stencils(points, self.args[0])
            require(
                torch.equal(self.tiles.decode(grid, ids), decoded.index_select(0, ids.flatten())),
                "tiled Mode 6 proof",
            )
        return t._proof(folder, step, decoded, fields)
