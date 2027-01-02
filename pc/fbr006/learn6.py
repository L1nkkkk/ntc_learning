"""FBR-006 training: 9,000-step joint fit on 11 integer + 10 half LODs with CUDA Graph & resume.

Matches FBR-005's exact deterministic UV stream, phase schedule, checkpoint format and seals,
while supporting:
- 4 branchless 1-fetch arms (pure, pure_quad, pure_res4, pure_lod)
- True hardware-order trilinear feature interpolation BEFORE decoding
- Optional late-stage post_torch alignment (clamp + normal unit normalization + 2x normal weight)
- Gentle nonlinear residual L2 regularization (nl_reg) to prevent BC7 noise amplification
- Optional smooth 4x4 block 3+1 low-rank regularization (block_reg) aligned with BC7 Mode 4/5
"""

import io
import math
from functools import lru_cache
from pathlib import Path
from statistics import median
from time import perf_counter

from common6 import (
    ARMS, L, SEED, SHA, atomic, forward6, head_size, m, np, p, put, read, require,
    signature, split_head_torch, torch, weights,
)
import timing4 as old
from training3 import post_torch

COUNTS = (1024, 1024, 2048, 4904)
SMOKE = (2, 2, 2, 2)
LOSS_MODES = ("raw", "post")


def _counts(smoke):
    return SMOKE if smoke else COUNTS


@lru_cache(maxsize=2)
def _batches(smoke):
    """Exact FBR-004/005 deterministic UV permutation & jitter stream."""
    require(old._counts(False) == COUNTS and L.batch == 4096 and SEED == 1701, "UV protocol changed")
    data = old._template(SEED, smoke)
    if smoke:
        starts = np.cumsum([0, *old._counts(True)[:-1]])
        data = np.concatenate([data[i : i + n] for i, n in zip(starts, SMOKE, strict=True)])
    data.setflags(write=False)
    return data


@lru_cache(None)
def _uv_identity(smoke):
    data = _batches(smoke)
    return SHA(data), tuple(SHA(x) for x in np.split(data, np.cumsum(_counts(smoke))[:-1]))


def initialize(phys, arm):
    """Equal-mass PCA init over levels 0..5. All arms start functionally identical to pure."""
    require(arm in ARMS, f"unknown FBR-006 arm: {arm}")
    encoded = [m.encode(x).reshape(-1, 9) for x in phys]
    mean = np.mean([x.mean(0, dtype=np.float64) for x in encoded[:6]], axis=0)
    centered = [x - mean for x in encoded]
    covariance = sum(x.T @ x / len(x) for x in centered[:6]) / 6.0
    basis = np.linalg.eigh(covariance)[1][:, ::-1][:, :4].copy()
    basis *= np.where(basis[np.abs(basis).argmax(0), np.arange(4)] > 0, 1.0, -1.0)
    projected = np.vstack([x @ basis for x in centered])
    scale = np.maximum(np.abs(projected).max(0) / 0.445, 1e-4)
    grid = (projected / scale).astype("f4")
    w_pca = (basis * scale).astype("f4")
    b_pca = mean.astype("f4")

    if arm == "pure":
        head = np.concatenate([w_pca.ravel(), b_pca])
    elif arm == "pure_quad":
        head = np.concatenate([w_pca.ravel(), np.zeros(36, dtype="f4"), b_pca])
    elif arm == "pure_res4":
        # Deterministic orthogonal U with small scale, V = 0 so step 0 == exact pure.
        rng = np.random.default_rng(SEED + 604)
        q, _ = np.linalg.qr(rng.standard_normal((4, 4)))
        u_init = (q * 1.2).astype("f4")
        c_init = np.array([-0.15, -0.05, 0.05, 0.15], dtype="f4")
        head = np.concatenate([w_pca.ravel(), np.zeros(36, dtype="f4"), u_init.ravel(), c_init, b_pca])
    else:
        head = np.concatenate([w_pca.ravel(), b_pca, w_pca.ravel(), b_pca])

    require(head.shape == (head_size(arm),), "init head size mismatch")
    clip = float((np.abs(grid) > m.LIMIT).mean())
    return grid.clip(-m.LIMIT, m.LIMIT), head.astype("f4"), clip


def _context(phys, device):
    train_lods = torch.arange(21, device=device, dtype=torch.float32).mul_(0.5)[:, None]
    return m.constants(device, L), p.fit.data_device(phys, device), m.tensor(weights(), device), train_lods


def _nonlinear_reg(head, arm, nl_reg):
    """Gentle L2 penalty on residual/nonlinear head parameters to control BC7 noise gain."""
    if nl_reg <= 0.0 or arm == "pure":
        return head.new_zeros(())
    if arm == "pure_quad":
        _, w2, _ = split_head_torch(head, arm)
        return nl_reg * w2.square().mean()
    if arm == "pure_res4":
        _, v, u, _, _ = split_head_torch(head, arm)
        return nl_reg * (v.square().mean() + 0.1 * u.square().mean())
    w0, b0, w1, b1 = split_head_torch(head, arm)
    return nl_reg * ((w1 - w0).square().mean() + (b1 - b0).square().mean())


def _block_lowrank_reg(grid, uv, block_reg):
    """Smooth BC7 Mode 4/5 (3+1) local block rank regularizer on F0..F3.

    For each sampled 4x4 block, encourages 3 channels to lie close to a 1D line while
    leaving the 4th channel completely free (matching BC7 dual-plane geometry without
    collapsing 4D rank as Mode 6 STE did).
    """
    if block_reg <= 0.0:
        return grid.new_zeros(())
    total = grid.new_zeros(())
    # Sample 256 deterministic blocks per step from UV coordinates across F0..F3.
    pts = uv[:256]
    for f in range(4):
        n = L.dims[f]
        side = n // 4
        bx = (pts[:, 0] * side).long().clamp(0, side - 1)
        by = (pts[:, 1] * side).long().clamp(0, side - 1)
        off = int(L.off[f])
        # Gather 16 texels of each 4x4 block -> [B, 16, 4].
        dy = torch.arange(4, device=grid.device).repeat_interleave(4)
        dx = torch.arange(4, device=grid.device).repeat(4)
        idx = off + (by[:, None] * 4 + dy[None, :]) * n + (bx[:, None] * 4 + dx[None, :])
        blk = grid.index_select(0, idx.reshape(-1)).view(-1, 16, 4)
        blk = blk - blk.mean(dim=1, keepdim=True)
        # 4x4 covariance per block -> [B, 4, 4]; test dropping each channel k as independent plane.
        cov = torch.bmm(blk.transpose(1, 2), blk) / 16.0
        # For each 3-channel subset (dropping k), residual off the 1D line = tr(C_3) - lambda_max(C_3).
        # Smooth upper bound via tr(C_3) - ||C_3||_F (exact 0 iff rank <= 1, fully differentiable, no eigh!).
        res = []
        for k in range(4):
            keep = [j for j in range(4) if j != k]
            c3 = cov[:, keep][:, :, keep]
            tr = c3[:, 0, 0] + c3[:, 1, 1] + c3[:, 2, 2]
            frob = torch.sqrt(c3.square().sum(dim=(1, 2)) + 1e-12)
            res.append((tr - frob).clamp_min(0.0))
        best = torch.stack(res, dim=1).amin(dim=1)
        total = total + best.mean()
    return block_reg * (total / 4.0)


def _lod_errors(samples, head, arm, target, train_lods, use_post):
    pred = forward6(samples, head, arm, train_lods)
    if use_post:
        sq = (post_torch(pred) - target).square()
        return (sq.sum(-1) + sq[..., 3:6].sum(-1)).mean(1) / 12.0
    return (pred - target).square().mean((1, 2))


def _backward(params, uv, context, arm, use_post, nl_reg, block_reg):
    dims, physical, coef, train_lods = context
    stencil = m.stencils(uv, dims)
    errors = _lod_errors(
        m.lookup(params[0], stencil), params[1], arm, m.target(physical, stencil), train_lods, use_post
    )
    loss = (coef * errors).sum()
    if nl_reg > 0.0:
        loss = loss + _nonlinear_reg(params[1], arm, nl_reg)
    if block_reg > 0.0:
        loss = loss + _block_lowrank_reg(params[0], uv, block_reg)
    loss.backward()
    return loss.detach()


class _Replay:
    """CUDA Graph owns forward/backward only; Adam and phase schedule stay outside."""

    def __init__(self, params, uv, context, arm, use_post, nl_reg, block_reg):
        self.params = params
        self.uv = uv.detach().clone()
        stream = torch.cuda.Stream(device=uv.device)
        origin = torch.cuda.current_stream(uv.device)
        stream.wait_stream(origin)
        with torch.cuda.stream(stream):
            self.inputs = [q.detach().requires_grad_() for q in params]
            for _ in range(4):
                for q in self.inputs:
                    q.grad = None
                _backward(self.inputs, self.uv, context, arm, use_post, nl_reg, block_reg)
            for q in self.inputs:
                q.grad = None
        origin.wait_stream(stream)
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph, stream=stream):
            self.loss = _backward(self.inputs, self.uv, context, arm, use_post, nl_reg, block_reg)
        require(all(q.grad is not None for q in self.inputs), "missing graph gradient")

    def __call__(self, uv):
        self.uv.copy_(uv)
        self.graph.replay()
        for dst, src in zip(self.params, self.inputs, strict=True):
            dst.grad = src.grad
        return self.loss


def _rates(phase, i, n):
    factor = 0.525 + 0.475 * math.cos(math.pi * i / (n - 1))
    start = 0.004 if phase == 0 else 0.002
    return start * factor, start * 0.5 * factor


def _use_post(phase, loss_mode):
    require(loss_mode in LOSS_MODES, f"unknown loss_mode: {loss_mode}")
    return loss_mode == "post" and phase >= 2


class _Stepper:
    def __init__(self, params, arm, context, engine, loss_mode="post", nl_reg=1e-4, block_reg=0.0):
        self.params, self.arm, self.context = params, arm, context
        self.loss_mode, self.nl_reg, self.block_reg = loss_mode, float(nl_reg), float(block_reg)
        require(engine in ("eager", "graph"), "unknown training engine")
        require(engine == "eager" or params[0].is_cuda, "CUDA Graph requires CUDA")
        self.capture = engine == "graph"
        self.replays = {}
        self.restart()

    def restart(self):
        self.optim = torch.optim.Adam([{"params": [q]} for q in self.params], foreach=False)

    def step(self, uv, phase, i, n):
        use_post = _use_post(phase, self.loss_mode)
        self.optim.zero_grad(set_to_none=True)
        if self.capture:
            if use_post not in self.replays:
                self.replays[use_post] = _Replay(
                    self.params, uv, self.context, self.arm, use_post, self.nl_reg, self.block_reg
                )
            loss = self.replays[use_post](uv)
        else:
            loss = _backward(self.params, uv, self.context, self.arm, use_post, self.nl_reg, self.block_reg)
        for group, rate in zip(self.optim.param_groups, _rates(phase, i, n), strict=True):
            group["lr"] = rate
        self.optim.step()
        with torch.no_grad():
            self.params[0].clamp_(-m.LIMIT, m.LIMIT)
        return loss


def _parameters(arrays, device):
    return [m.tensor(x, device).clone().requires_grad_() for x in arrays]


def _arrays(params):
    return tuple(q.detach().cpu().numpy().copy() for q in params)


def _same(left, right):
    return torch.equal(
        left.detach().contiguous().view(-1).view(torch.uint8),
        right.detach().contiguous().view(-1).view(torch.uint8),
    )


def qualify(phys, device, arms=ARMS, loss_mode="post", nl_reg=1e-4, block_reg=0.0):
    """Run in a disposable process to check bitwise CUDA Graph parity vs eager."""
    if torch.device(device).type == "cpu":
        return {"engine": "eager"}
    p.fit.configure(device)
    context = _context(phys, device)
    uv = m.tensor(m.stream(SEED, True, 100, L), device)
    pairs = {}
    for a, arm in enumerate(arms):
        init = initialize(phys, arm)[:2]
        modes = {
            name: _Stepper(_parameters(init, device), arm, context, name, loss_mode, nl_reg, block_reg)
            for name in ("eager", "graph")
        }
        x, y = modes.values()
        for i in range(4):
            phase = 0 if i < 2 else 2  # exercise both raw and post graphs
            losses = [s.step(uv[i], phase, i, COUNTS[0]) for s in (x, y)]
            require(_same(*losses), f"graph loss mismatch on {arm}")
            for u, v in zip(x.params, y.params, strict=True):
                require(_same(u, v) and _same(u.grad, v.grad), f"graph update mismatch on {arm}")
                for key in ("step", "exp_avg", "exp_avg_sq"):
                    require(_same(x.optim.state[u][key], y.optim.state[v][key]), f"graph Adam mismatch on {arm}")
        rounds = []
        for j in range(3):
            row = {}
            for name in list(modes)[:: (-1 if (a + j) % 2 else 1)]:
                p.fit.sync(device)
                start = perf_counter()
                for i in range(4 + 32 * j, 36 + 32 * j):
                    loss = modes[name].step(uv[i], 2, i, COUNTS[2])
                p.fit.sync(device)
                row[name] = perf_counter() - start
                require(math.isfinite(float(loss)), "nonfinite graph qualification")
            require(all(_same(u, v) for u, v in zip(x.params, y.params, strict=True)), "graph window mismatch")
            rounds.append(row)
        pairs[arm] = rounds
        del modes, x, y
    speed = median(
        sum(rows[i]["eager"] for rows in pairs.values())
        / sum(rows[i]["graph"] for rows in pairs.values())
        for i in range(3)
    )
    return dict(
        engine="graph" if speed > 1 else "eager",
        ratio=speed,
        exact_steps=4,
        window_steps=32,
        pairs=pairs,
    )


def _identity(arm, smoke, engine, source, runtime, loss_mode, nl_reg, block_reg):
    files = [
        Path(__file__),
        Path(__file__).with_name("common6.py"),
        Path(old.__file__),
        Path(m.__file__),
        Path(p.fit.__file__),
    ]
    return signature(
        [
            "FBR-006",
            arm,
            _counts(smoke),
            SEED,
            L.batch,
            _uv_identity(smoke),
            weights().tolist(),
            loss_mode,
            float(nl_reg),
            float(block_reg),
            engine,
            source,
            runtime,
            [p.normhash(path) for path in files],
        ]
    )


def _digest(item):
    return isinstance(item, str) and len(item) == 64 and all(ch in "0123456789abcdef" for ch in item)


def verify_log(log, arm, smoke):
    """Archive-only consistency check."""
    require(log["seal"] == signature({k: v for k, v in log.items() if k != "seal"}), "bad training seal")
    require(arm in ARMS and log["arm"] == arm and log["engine"] in ("eager", "graph"), "training arm")
    counts = _counts(smoke)
    stream, phases = _uv_identity(smoke)
    source = log["source"]
    require(len(source) == 11 and all(map(_digest, source)), "training source")
    require(
        log["identity"]
        == _identity(
            arm, smoke, log["engine"], source, log["runtime"],
            log["loss_mode"], log["nl_reg"], log["block_reg"],
        ),
        "training configuration changed",
    )
    require(
        log["seed"] == SEED
        and log["uv"] == stream
        and log["steps"] == sum(counts)
        and log["weights"] == weights().tolist()
        and log["batch"] == L.batch,
        "training budget",
    )
    require(_digest(log["initial"]) and 0 <= log["clip"] <= 1 and _digest(log["end_file"]), "training artifacts")
    require(type(log["peak_allocated"]) is int and log["peak_allocated"] >= 0, "training memory")
    require(len(log["stages"]) == 4, "training stages")
    last = log["initial"]
    for row, n, ph in zip(log["stages"], counts, phases, strict=True):
        require(row["steps"] == n and row["uv"] == ph and row["initial"] == last and _digest(row["final"]), "stage continuity")
        last = row["final"]
        require(
            [v[0] for v in row["trace"]] == [*range(256, n, 256), n]
            and all(v[1] >= 0 and math.isfinite(v[1]) for v in row["trace"]),
            "training trace",
        )
        require(math.isfinite(row["seconds"]) and row["seconds"] >= 0, "stage time")
    require(last == log["final"] and math.isclose(log["seconds"], sum(r["seconds"] for r in log["stages"]), abs_tol=1e-9), "training endpoint")


def _cached(folder, arm, smoke, identity):
    log = read(folder / "fit.json")
    verify_log(log, arm, smoke)
    require(log["identity"] == identity, "incompatible completed fit")
    raw = (folder / "end.npz").read_bytes()
    require(SHA(raw) == log["end_file"], "changed local endpoint")
    with np.load(io.BytesIO(raw), allow_pickle=False) as data:
        grid, head = data["g"], data["w"]
    require(
        grid.shape == (L.off[-1], 4)
        and head.shape == (head_size(arm),)
        and grid.dtype == head.dtype == np.float32
        and np.isfinite(head).all()
        and np.max(np.abs(grid)) <= m.LIMIT
        and p.fit.fingerprint(grid, head) == log["final"],
        "damaged model",
    )
    return grid, head, log


def train(
    folder,
    arm,
    phys,
    device,
    engine,
    smoke,
    emit=print,
    *,
    loss_mode="post",
    nl_reg=1e-4,
    block_reg=0.0,
):
    """Full 1K fit with resumable checkpoints and exact UV stream replay."""
    require(arm in ARMS and engine in ("eager", "graph") and loss_mode in LOSS_MODES, "training settings")
    require(
        len(phys) == 11 and all(a.shape == (n, n, 9) and np.isfinite(a).all() for a, n in zip(phys, L.dims)),
        "physical chain",
    )
    p.fit.configure(device)
    is_cuda = torch.device(device).type == "cuda"
    require(engine != "graph" or is_cuda, "CUDA Graph requires CUDA")
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    checkpoint, meta = folder / "resume.pt", folder / "fit.json"
    counts = _counts(smoke)
    data = _batches(smoke)
    stream, streams = _uv_identity(smoke)
    runtime = [
        str(torch.__version__),
        torch.version.cuda,
        str(np.__version__),
        str(device),
        torch.cuda.get_device_name(device) if is_cuda else None,
    ]
    source = p.material_hash(phys)
    identity = _identity(arm, smoke, engine, source, runtime, loss_mode, nl_reg, block_reg)
    if meta.exists():
        return _cached(folder, arm, smoke, identity)
    if is_cuda:
        torch.cuda.reset_peak_memory_stats(device)
    if checkpoint.exists():
        state = old._load(checkpoint, identity)
        log, phase0, begin = state["log"], state["phase"], state["step"]
        require(
            0 <= phase0 < 4
            and 0 < begin <= counts[phase0]
            and begin == old._saved(begin, counts[phase0])
            and log["identity"] == identity
            and len(log["stages"]) == phase0 + 1
            and log["stages"][-1]["trace"][-1][0] == begin,
            "resume cursor",
        )
        params = [v.to(device).requires_grad_() for v in state["params"]]
        emit(f"{arm} resume {sum(counts[:phase0]) + begin}/{sum(counts)}")
    else:
        grid, head, clip = initialize(phys, arm)
        params = _parameters((grid, head), device)
        log = dict(
            identity=identity,
            engine=engine,
            arm=arm,
            loss_mode=loss_mode,
            nl_reg=float(nl_reg),
            block_reg=float(block_reg),
            seed=SEED,
            steps=sum(counts),
            batch=L.batch,
            uv=stream,
            source=source,
            runtime=runtime,
            weights=weights().tolist(),
            initial=p.fit.fingerprint(grid, head),
            clip=clip,
            stages=[],
            peak_allocated=0,
        )
        state, phase0, begin = None, 0, 0
        del grid, head

    context = _context(phys, device)
    trainer = _Stepper(params, arm, context, engine, loss_mode, nl_reg, block_reg)
    if state is not None:
        trainer.optim.load_state_dict(state["adam"])
        require(all(int(trainer.optim.state[q]["step"]) == begin for q in params), "Adam cursor")
        del state

    for phase in range(phase0, 4):
        n, start = counts[phase], sum(counts[:phase])
        if begin == 0:
            initial = log["stages"][-1]["final"] if phase else log["initial"]
            if phase:
                trainer.restart()
            log["stages"].append(dict(steps=n, initial=initial, uv=streams[phase], trace=[], seconds=0.0))
        row = log["stages"][-1]
        for first in range(begin, n, 256):
            p.fit.sync(device)
            tick = perf_counter()
            chunk = data[start + first : start + min(n, first + 256)].copy()
            for j, uv in enumerate(m.tensor(chunk, device)):
                loss = trainer.step(uv, phase, first + j, n)
            value = float(loss)
            require(math.isfinite(value), "nonfinite training loss")
            step = first + len(chunk)
            row["trace"].append([step, value])
            p.fit.sync(device)
            row["seconds"] += perf_counter() - tick
            if is_cuda:
                log["peak_allocated"] = max(log["peak_allocated"], torch.cuda.max_memory_allocated(device))
            saved = old._saved(step, n)
            if step == saved:
                old._save(
                    checkpoint,
                    dict(
                        identity=identity,
                        phase=phase,
                        step=step,
                        log=log,
                        params=[v.detach() for v in params],
                        adam=trainer.optim.state_dict(),
                    ),
                )
            emit(f"{arm} current={start + step}/{sum(counts)} saved={start + saved} loss={value:.6g}")
        arrays = _arrays(params)
        require(all(np.isfinite(a).all() for a in arrays), "nonfinite model")
        row["final"] = p.fit.fingerprint(*arrays)
        begin = 0

    output = io.BytesIO()
    np.savez(output, g=arrays[0], w=arrays[1])
    raw = output.getvalue()
    atomic(folder / "end.npz", raw)
    log.update(final=row["final"], seconds=sum(r["seconds"] for r in log["stages"]), end_file=SHA(raw))
    log["seal"] = signature(log)
    verify_log(log, arm, smoke)
    put(meta, log)
    result = _cached(folder, arm, smoke, identity)
    checkpoint.unlink(missing_ok=True)
    return result
