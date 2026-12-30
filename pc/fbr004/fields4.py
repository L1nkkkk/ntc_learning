"""Legal BC7 code-field ablations from one frozen, deployed F6 parent.

The only persistent output of an arm is another complete BC7 + FP16 payload.
An observation for the local Adam clock means a nonzero gradient of that field.
"""

from copy import deepcopy
from functools import lru_cache
from time import perf_counter
import math

from plan3 import L, SHA, c, coverage, d, fit, m, np, require, torch
from training3 import post_torch

FIELDS = (
    "f0_cover",
    "f0_block",
    "f0_block35",
    "f0_active",
    "f0_dense",
    "f0_index",
    "f0_endpoint",
    "f0_wrap",
    "f15_active",
    "f05_active",
    "f05_wr",
    "f3_ste",
    "f3_softmax",
)
DEEP = ("f0_dense", "f0_index", "f0_endpoint", "f0_wrap")
GLOBAL = ("f0_cover", "f0_block", "f0_block35", "f3_ste", "f3_softmax")
BATCH = 4096
START = np.cumsum([0, *L.sizes])
# All four phases appear four times. The first two cycles exactly reuse cover.
PHASES = [(0, 0)] * 2 + [(1, 0), (0, 1), (1, 1)] * 2 + [(0, 0), (1, 0), (0, 1), (1, 1)] * 2


def _sampler(arm):
    if arm == "f0_cover":
        return "cover"
    if arm == "f0_wrap":
        return "wrap16"
    return "block16" if arm in DEEP else "block2"


@lru_cache(6)
def _stream(sampler, smoke=False):
    """Reorder cover by 4x4 blocks. Separate blocks by 8 in a batch so that
    even a shifted 4x4 stencil never aliases another patch's neighbour block.
    """
    if sampler == "cover":
        return coverage(smoke).reshape(-1, BATCH, 2), ()
    require(sampler in ("block2", "block16", "wrap16"), "field sampler")
    n = 2 if sampler == "block2" else 16
    nb = 2 if smoke else 64
    uvs = np.empty((n, nb, BATCH, 2), dtype="<f4")
    groups = np.arange(65536).reshape(32, 8, 32, 8).transpose(1, 3, 0, 2).reshape(64, -1)
    rng, order = np.random.default_rng(33106), np.random.default_rng(33107)
    records = []
    for r in range(n):
        ids = rng.permutation(512**2)
        xy = np.stack((ids % 512, ids // 512), 1).astype("f4")
        q = (2 * xy + 1 + (rng.random(xy.shape, dtype="f4") - 0.5) * 0.75) / 1024
        if r < 2:
            require(np.array_equal(q, coverage()[r * len(q) : (r + 1) * len(q)]), "cover UV drift")
        grid = np.empty_like(q)
        grid[ids] = q
        grid = grid.reshape(256, 2, 256, 2, 2).transpose(0, 2, 1, 3, 4).reshape(65536, 4, 2)
        pick = order.permutation(64)
        # Smoke revisits the same 2048 blocks, so it exercises local clocks.
        base = groups[[0, 63] if smoke else pick]
        uvs[r] = grid[base].reshape(nb, BATCH, 2)
        sx, sy = PHASES[r] if sampler == "wrap16" else (0, 0)
        if sx or sy:
            uvs[r] = (uvs[r] + np.array([sx, sy], "f4") / 1024) % 1
        span = [base]
        if sx:
            span.append(base // 256 * 256 + (base + 1) % 256)
        if sy:
            span += [(row + 256) % 65536 for row in span]
        records.append(np.concatenate(span, axis=1))
    return uvs.reshape(-1, BATCH, 2), tuple(records)


@lru_cache(32)
def _spec(arm, smoke):
    require(arm in FIELDS, "unknown field experiment")
    sampler = _sampler(arm)
    uv, _ = _stream(sampler, smoke)
    levels = [3] if arm.startswith("f3_") else [0]
    if arm in ("f05_active", "f05_wr", "f15_active"):
        levels = list(range(int(arm == "f15_active"), 6))
    indices = arm != "f0_endpoint"
    endpoints = arm not in ("f0_index", "f3_ste", "f3_softmax")
    rates, schedules = [], []
    for lev in levels:
        if arm == "f3_softmax":
            lr = 0.045
        elif arm in DEEP:
            lr = 0.12
        elif lev == 0 and arm not in ("f0_cover", "f0_block"):
            lr = 0.35
        else:
            lr = 0.18
        rates.append(lr)
        schedules.append("constant" if lr == 0.35 else "cosine_1_to_0.1")
    cycles = 16 if arm in DEEP else 1 if smoke and sampler == "cover" else 2
    return dict(
        arm=arm,
        smoke=bool(smoke),
        steps=len(uv),
        batch=BATCH,
        samples=uv.size // 2,
        sampler=sampler,
        pool=SHA(uv.tobytes()),
        cycles=cycles,
        batches_per_cycle=len(uv) // cycles,
        shifts=[list(x) for x in PHASES] if sampler == "wrap16" else [[0, 0]] * cycles,
        weights=d.WEIGHTS[:12].tolist(),
        normal_weight=2,
        levels=levels,
        indices=indices,
        endpoints=endpoints,
        lr=rates,
        schedule=schedules,
        clock="global" if arm in GLOBAL else "nonzero",
        eps=1e-10,
        betas=[0.9, 0.999],
        wr_lr=0.0006 if arm == "f05_wr" else 0.0,
        categorical=dict(initial_margin=0.25, tau=[1.0, 0.25]) if arm == "f3_softmax" else None,
    )


def describe(smoke=False):
    return {arm: deepcopy(_spec(arm, smoke)) for arm in FIELDS}


def _diagnostic(original, final, hits, jumps, idle, mask):
    n = int(mask.sum())
    change = (final[mask] - original[mask]).abs()
    counts = hits[mask].long().cpu().numpy()
    changed = int((change != 0).sum())
    return dict(
        count=n,
        nonzero_steps=int(counts.sum()),
        hit_hist=np.bincount(counts).tolist(),
        events=int(jumps[mask].sum(dtype=torch.int64)),
        zero_grad_events=int(idle[mask].sum(dtype=torch.int64)),
        changed=changed,
        rate=changed / n,
        abs_sum=int(change.sum(dtype=torch.int64)),
        max_abs=int(change.max()),
    )


def _decoded(before, after, side):
    a, b = (d.bc.decode(x, side).astype("i2") for x in (before, after))
    delta = np.abs(a - b)
    changed = int(delta.any(2).sum())
    total = int(np.square(delta, dtype=np.int32).sum())
    return dict(
        texels=side**2,
        changed=changed,
        rate=changed / side**2,
        abs_sum=int(delta.sum()),
        max_abs=int(delta.max()),
        sse=total,
        rms=math.sqrt(total / delta.size),
    )


class _Field:
    """One mip. The global clock uses all slots. For local F0 only slots of
    the touched blocks are materialized. Padding never enters the loss.
    """

    def __init__(self, source, level, spec, device):
        self.source, self.level, self.spec = source, level, spec
        f = self.f = d.bc.Codes(source, device)
        require(f.side == L.dims[level] and f.pack() == source, "field start readback")
        self.lookup = f.lookup.view(-1, 4, 3)
        self.opaque = f.opaque.view(-1, 4)
        self.orig = f.codes.detach().clone()
        self.n = len(self.orig)
        self.index = f.offset < 3 * 256
        self.local = spec["clock"] == "nonzero"
        self.sparse = self.local and level == 0
        self.cat = spec["categorical"] is not None
        # At most 4 neighbouring blocks per patch, at most 40 fields per block.
        pad = 4 * (BATCH // 4) * 40 if self.sparse else 0
        self.shadow = torch.cat((self.orig, self.orig.new_zeros(pad)))
        self.hits, self.jumps, self.idle = [torch.zeros_like(self.shadow) for _ in range(3)]
        if self.sparse:
            raw = f.lookup.reshape(-1, 16 * 4 * 3)
            self.starts = raw.amin(1)
            self.ends = raw.amax(1)
            require(int((self.ends - self.starts).max()) < 40, "unexpected slot width")
            self.rebase = torch.zeros_like(self.starts)
            self.arange = torch.arange(pad, device=device)
        self.train = torch.where(self.index, spec["indices"], spec["endpoints"])
        if self.cat:
            self._init_categories()
        else:
            self.mom, self.rms = torch.zeros_like(self.shadow), torch.zeros_like(self.shadow)

    def _init_categories(self):
        """Use the legal integer BC7 palette for each texel/channel, including
        rotations, the index selector and anchor-dependent half-sized alphabets.
        """
        f = self.f
        self.slots = torch.where(self.index)[0]
        classes = torch.arange(16, device=self.orig.device)[None, :]
        self.legal = classes <= f.limit[self.slots, None]
        q = self.orig[self.slots, None]
        self.logits = torch.nn.Parameter(
            (classes == q).float() * self.spec["categorical"]["initial_margin"]
        )
        self.adam = torch.optim.Adam([self.logits], eps=self.spec["eps"], foreach=False)
        a, b, idx = self.lookup.unbind(2)
        reverse = torch.full_like(f.offset, -1)
        reverse[self.slots] = torch.arange(len(self.slots), device=q.device)
        self.plane = reverse[idx]
        values = f.lut[f.offset + self.orig.long() * f.factor + f.low]
        weight = f.lut[f.offset[self.slots, None] + classes][self.plane]
        y = (values[a, None] * (64 - weight) + values[b, None] * weight + 32) / 64
        self.palette = y.floor().masked_fill(self.opaque[..., None], 255)
        self.centered = self.palette - self.palette[..., :1]

    def _categories(self, pos, t):
        self.adam.zero_grad(set_to_none=True)
        scores = self.logits.masked_fill(~self.legal, -torch.inf)
        hard = scores.detach().argmax(1)[self.plane]
        out = self.palette.gather(2, hard[..., None]).squeeze(-1)
        tau = self.spec["categorical"]["tau"][1] ** t
        probs = (scores / tau).softmax(1)
        soft = (probs[self.plane] * self.centered).sum(2)
        return (out + (soft - soft.detach())).index_select(0, pos)

    def _prepare(self, blocks):
        if not self.sparse:
            self.param = self.shadow.detach().requires_grad_()
            return
        begin = self.starts.index_select(0, blocks)
        end = self.ends.index_select(0, blocks)
        lane = self.arange[: len(blocks) * 40].view(-1, 40)
        rows = begin[:, None] + lane[:1]
        self.ids = torch.where(rows <= end[:, None], rows, self.n + lane).reshape(-1)
        self.rebase.index_copy_(0, blocks, lane[:, 0] - begin)
        self.param = self.shadow.index_select(0, self.ids).requires_grad_()

    def sample(self, st, blocks=None, t=0.0):
        """Decode only requested taps. Table lookup, integer forward and STE
        slopes are exactly those of exp018 Codes.forward().
        """
        f = self.f
        idx, weight = st
        tex = idx.flatten() - int(L.off[self.level])
        row, col = tex // f.side, tex % f.side
        block = row // 4 * (f.side // 4) + col // 4
        pos = block * 16 + (row % 4) * 4 + col % 4
        if self.cat:
            y = self._categories(pos, t)
        else:
            self._prepare(blocks)
            raw = self.lookup.index_select(0, pos)
            local = raw
            if self.sparse:
                local = raw + self.rebase.index_select(0, block)[:, None, None]
            z = self.param.index_select(0, local.reshape(-1))
            slot = raw.reshape(-1)
            q = z.detach().round().long()
            exact = f.lut[f.offset[slot] + q * f.factor[slot] + f.low[slot]]
            v = exact + (z - z.detach()) * f.slope[slot]
            a, b, w = v.view(-1, 4, 3).unbind(2)
            u = (a * (64 - w) + b * w) / 64
            y = ((u.detach() + 0.5).floor() + (u - u.detach())).masked_fill(
                self.opaque.index_select(0, pos), 255
            )
        return (((y.view(-1, 4, 4) - 127.5) / 256) * weight[..., None]).sum(1)

    @torch.no_grad()
    def step(self, lr, step):
        if self.cat:
            g = self.logits.grad.ne(0).any(1)
            self.adam.param_groups[0]["lr"] = lr
            self.adam.step()
            self.logits.sub_(
                (self.logits * self.legal).sum(1, keepdim=True) / self.legal.sum(1, keepdim=True)
            )
            self.logits.clamp_(-12, 12)
            new = self.logits.masked_fill(~self.legal, -torch.inf).argmax(1).float()
            ids = self.slots
            event = new != self.shadow[ids]
            for state, delta in ((self.jumps, event), (self.idle, event & ~g), (self.hits, g)):
                state.index_copy_(0, ids, state[ids] + delta)
            self.shadow.index_copy_(0, ids, new)
            return

        def get(x):
            return x.index_select(0, self.ids) if self.sparse else x

        def put(x, updated):
            if self.sparse:
                x.index_copy_(0, self.ids, updated)
            else:
                x.copy_(updated)

        selected = self.ids.clamp_max(self.n - 1) if self.sparse else slice(None)
        grad = self.param.grad.masked_fill(~self.train[selected], 0)
        observed = grad.ne(0)
        hits = get(self.hits) + observed
        put(self.hits, hits)
        b1, b2 = self.spec["betas"]
        mom, rms = get(self.mom), get(self.rms)
        v = mom.lerp(grad, 1 - b1)
        r = rms.mul(b2).addcmul_(grad, grad, value=1 - b2)
        if self.local:
            v, r = torch.where(observed, v, mom), torch.where(observed, r, rms)
            n = hits.clamp_min(1)
            c1, c2 = 1 - b1**n, (1 - b2**n).sqrt()
        else:
            c1, c2 = 1 - b1**step, math.sqrt(1 - b2**step)
        put(self.mom, v)
        put(self.rms, r)
        denom = r.sqrt() / c2 + self.spec["eps"]
        if self.local:
            update = ((lr / c1) * v / denom).masked_fill_(~observed, 0)
            new = self.param - update
        else:
            new = self.param.addcdiv(v, denom, value=-lr / c1)
        new = new.clamp_min_(0).minimum(self.f.limit[selected])
        event = self.param.round() != new.round()
        put(self.jumps, get(self.jumps) + event)
        put(self.idle, get(self.idle) + (event & ~observed))
        put(self.shadow, new)

    @torch.no_grad()
    def pack(self):
        if self.cat:
            require(bool(torch.isfinite(self.logits).all()), "nonfinite field logits")
        self.f.codes.copy_(self.shadow[: self.n])
        out = self.f.pack()
        stats = dict(level=self.level, decoded=_decoded(self.source, out, self.f.side))
        for key, mask in (("indices", self.index), ("endpoints", ~self.index)):
            stats[key] = _diagnostic(
                self.orig,
                self.f.codes.round(),
                self.hits[: self.n],
                self.jumps[: self.n],
                self.idle[: self.n],
                mask,
            )
        return out, stats


def _loss(features, wr, wb, bias, truth, weight):
    h = torch.stack(features[:6])
    detail = m.interleave(torch.cat((h, torch.zeros_like(h[:1]))))[:-1]
    base = features[6] @ wb.T + bias
    err = (post_torch(detail @ wr.T + base) - truth[:12]).square()
    return weight @ (err.sum(2) + err[:, :, 3:6].sum(2)).mean(1) / 12


def optimize(blob, phys, device, emit, arm, smoke=False):
    """Paired parent, physical target, FBR-003 post-normalization and weights."""
    start = perf_counter()
    spec = deepcopy(_spec(arm, smoke))
    cuda = torch.device(device).type == "cuda"
    if cuda:
        torch.cuda.reset_peak_memory_stats(device)
    uv, block_groups = _stream(spec["sampler"], smoke)
    batch = m.tensor(uv.copy() if not uv.flags.writeable else uv, device)
    groups = [torch.as_tensor(v, device=device) for v in block_groups]
    g, w = c.from_payload(blob, L)
    grid = m.tensor(g, device)
    physical = fit.data_device(phys, device)
    head = m.tensor(w, device)
    wr = head[:, :4].clone().contiguous()
    wr_adam = None
    if spec["wr_lr"]:
        wr.requires_grad_(True)
        wr_adam = torch.optim.Adam([wr], eps=1e-8, foreach=False)
    constants = m.constants(device, L)
    weight = m.tensor(d.WEIGHTS[:12], device)
    blocks = [blob[a:b] for a, b in zip(START[:-1], START[1:])]
    fields = {lev: _Field(blocks[lev], lev, spec, device) for lev in spec["levels"]}
    trace, steps = [], spec["steps"]
    for i, point in enumerate(batch):
        t = i / (steps - 1)
        cosine = 0.55 + 0.45 * math.cos(math.pi * t)
        if wr_adam:
            wr_adam.zero_grad(set_to_none=True)
        selected = None
        if groups:
            cycle, j = divmod(i, len(groups[0]))
            selected = groups[cycle][j]
        a, b = m.stencils(point, constants)
        st = (a[:7], b[:7])
        truth = m.target(physical, st)
        features = list(m.lookup(grid, st).unbind(0))
        for lev, field in fields.items():
            features[lev] = field.sample((a[lev], b[lev]), selected, t)
        loss = _loss(features, wr, head[:, 4:8], head[:, 8], truth, weight)
        loss.backward()
        for field, rate, sched in zip(fields.values(), spec["lr"], spec["schedule"]):
            field.step(rate * (1 if sched == "constant" else cosine), i + 1)
        if wr_adam:
            wr_adam.param_groups[0]["lr"] = spec["wr_lr"] * cosine
            wr_adam.step()
        if i == 0 or (i + 1) % 64 == 0 or i + 1 == steps:
            trace.append([i + 1, float(loss.detach())])
            require(math.isfinite(trace[-1][1]), "nonfinite field loss")
            emit(f"{arm} {i+1}/{steps} loss={trace[-1][1]:.6g}")
    stats = []
    for lev, field in fields.items():
        blocks[lev], diag = field.pack()
        stats.append(diag)
    wout = w.astype("<f2")
    wout[:, :4] = wr.detach().cpu().numpy()
    require(np.isfinite(wout).all(), "nonfinite field head")
    out = b"".join(blocks) + wout.tobytes()
    require(len(out) == d.BYTES and out[d.CUT : L.chain] == blob[d.CUT : L.chain], "field tail changed")
    require(np.array_equal(wout[:, 4:], w[:, 4:]), "frozen WB or bias changed")
    fit.sync(device)
    log = dict(
        **spec,
        trace=trace,
        fields=stats,
        parent=SHA(blob),
        payload=SHA(out),
        wr_changed=int((wout[:, :4].view("<u2") != w.astype("<f2")[:, :4].view("<u2")).sum()),
        seconds=perf_counter() - start,
        peak_allocated=torch.cuda.max_memory_allocated(device) if cuda else 0,
    )
    check(arm, log, smoke)
    return out, log


def check(arm, log, smoke=False):
    """Pure-record checks. No weights, bitstreams, device or source required."""
    spec = _spec(arm, smoke)
    require(all(log[k] == v for k, v in spec.items()), "field parameters or UV digest")
    require(
        math.isfinite(log["seconds"]) and log["seconds"] > 0 and log["peak_allocated"] >= 0,
        "field cost",
    )
    require(0 <= log["wr_changed"] <= (36 if spec["wr_lr"] else 0), "WR changed")
    for k in ("parent", "payload"):
        require(len(log[k]) == 64 and int(log[k], 16) >= 0, "field digest")
    steps = spec["steps"]
    marks = sorted({1, *range(64, steps + 1, 64), steps})
    require([j for j, _ in log["trace"]] == marks, "field trace")
    require(all(math.isfinite(v) and v >= 0 for _, v in log["trace"]), "field trace loss")
    require([v["level"] for v in log["fields"]] == spec["levels"], "field levels")
    deployed_changes = log["wr_changed"]
    for row in log["fields"]:
        n = L.dims[row["level"]] ** 2
        for k in ("indices", "endpoints"):
            r = row[k]
            count, changed, events = r["count"], r["changed"], r["events"]
            require(
                n <= count <= 2 * n if k == "indices" else 6 * n // 16 <= count <= 18 * n // 16,
                "slot count",
            )
            hist = r["hit_hist"]
            require(
                1 <= len(hist) <= steps + 1 and all(isinstance(x, int) and x >= 0 for x in hist),
                "clock histogram",
            )
            if row["level"] == 0:
                limit = spec["cycles"]
                if k == "endpoints":
                    limit = (
                        4 * limit
                        if spec["sampler"] == "cover"
                        else sum((1 + dx) * (1 + dy) for dx, dy in spec["shifts"])
                    )
                require(len(hist) <= limit + 1, "F0 observations exceed the UV support")
            require(
                sum(hist) == count and sum(i * x for i, x in enumerate(hist)) == r["nonzero_steps"],
                "clock totals",
            )
            require(
                0 <= changed <= min(count - hist[0], events) and events <= count * steps,
                "field changed",
            )
            require(
                changed / count == r["rate"] and 0 <= r["zero_grad_events"] <= events, "field rates"
            )
            require(0 <= r["max_abs"] <= (15 if k == "indices" else 255), "invalid displacement")
            require(
                changed <= r["abs_sum"] <= changed * r["max_abs"] and r["max_abs"] <= r["abs_sum"],
                "field delta",
            )
            require(spec[k] or r["nonzero_steps"] == events == 0, "frozen field moved")
            if spec["clock"] == "nonzero":
                require(r["zero_grad_events"] == 0 and events <= r["nonzero_steps"], "idle local move")
            deployed_changes += changed
        dec = row["decoded"]
        changed = dec["changed"]
        require(
            dec["texels"] == n and 0 <= changed <= n and dec["rate"] == changed / n, "decoded change"
        )
        require(
            0 <= dec["max_abs"] <= 255 and changed <= dec["abs_sum"] <= 4 * changed * dec["max_abs"],
            "decoded abs",
        )
        require(dec["abs_sum"] <= dec["sse"] <= dec["max_abs"] * dec["abs_sum"], "decoded square")
        require(math.isclose(dec["rms"], math.sqrt(dec["sse"] / (4 * n)), abs_tol=1e-12), "decoded RMS")
        if not (row["indices"]["changed"] or row["endpoints"]["changed"]):
            require(changed == 0, "decoded without code change")
    require(
        (log["payload"] != log["parent"]) == bool(deployed_changes), "payload and field edits disagree"
    )
    return True
