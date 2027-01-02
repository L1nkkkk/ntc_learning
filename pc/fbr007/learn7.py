"""FBR-007 training: base 9,000-step PBR-aware fit + Real-BC7 Proximal ADMM refinement.

Design highlights:
1. Matches FBR-004/005/006 exact deterministic UV stream, phase schedule, checkpointing & CUDA Graph
   bitwise parity verification.
2. Identity-preserving PCA init: ALL architectures (pure, pure_res4, casc4, casc8) start at step 0
   functionally identical to linear `pure` (V_an = 0, V_m = 0), ensuring smooth monotonic training.
3. Phases 0-1 (steps 0..2048) use clean raw MSE to form a well-conditioned latent space;
   Phases 2-3 (steps 2048..9000) switch on the chosen physical objective (`post2n` or `pbr`).
4. Real-BC7 Proximal ADMM (`admm_refine`): alternates exact multi-mode Shading-Aware BC7 projection
   `q = BC7(grid + u)` with smooth per-LOD filtered proximal Adam updates:
       min_{grid, head}  L_PBR(grid, head) + 0.5 * rho * sum_l coef[l] * E[||z_l - (q - u)_l||^2]
   eliminating both Mode-6 rank collapse and discontinuous multi-mode STE instability.
"""

import io
import math
from functools import lru_cache
from pathlib import Path
from statistics import median
from time import perf_counter

from common7 import (
    ARCHS, L, SEED, SHA, atomic, forward7, head_size, m, np, p, put, read, require,
    signature, split_head_torch, torch, weights,
)
from pbr7 import LOSS_MODES, per_sample_loss_torch
import timing4 as old

COUNTS = (1024, 1024, 2048, 4904)
SMOKE = (2, 2, 2, 2)
ADMM_DEFAULT = (
    dict(rho=0.25, steps=1536, lr_grid=0.0015, lr_head=0.0007),
    dict(rho=0.60, steps=1536, lr_grid=0.0010, lr_head=0.0004),
)
ADMM_SMOKE = (
    dict(rho=0.15, steps=4, lr_grid=0.0012, lr_head=0.0006),
    dict(rho=0.40, steps=4, lr_grid=0.0008, lr_head=0.0004),
)


def _counts(smoke):
    return SMOKE if smoke else COUNTS


@lru_cache(maxsize=2)
def _batches(smoke):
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


def initialize(phys, arch):
    """Equal-mass PCA init over levels 0..5. All arches start functionally identical to pure."""
    require(arch in ARCHS, f"unknown FBR-007 arch: {arch}")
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

    if arch == "pure":
        head = np.concatenate([w_pca.ravel(), b_pca])
    elif arch == "pure_res4":
        rng = np.random.default_rng(SEED + 604)
        q, _ = np.linalg.qr(rng.standard_normal((4, 4)))
        u_init = (q * 1.2).astype("f4")
        c_init = np.array([-0.15, -0.05, 0.05, 0.15], dtype="f4")
        head = np.concatenate([w_pca.ravel(), np.zeros(36, dtype="f4"), u_init.ravel(), c_init, b_pca])
    elif arch == "casc4":
        rng = np.random.default_rng(SEED + 704)
        q1, _ = np.linalg.qr(rng.standard_normal((4, 4)))
        qm, _ = np.linalg.qr(rng.standard_normal((4, 4)))
        u1 = (q1 * 1.2).astype("f4")
        c1 = np.array([-0.15, -0.05, 0.05, 0.15], dtype="f4")
        # Um receives [a_hat in [0,1]^3, z.w in [-0.5,0.5]]: center bias around typical albedo mean.
        um = (qm * 1.0).astype("f4")
        q_center = np.array([mean[0], mean[1], mean[2], 0.0], dtype=np.float64)
        cm = (-(um.astype(np.float64) @ q_center) + np.array([-0.12, -0.04, 0.04, 0.12])).astype("f4")
        head = np.concatenate([
            w_pca.ravel(),
            np.zeros(24, dtype="f4"),  # V_an = 0 -> exact step-0 pure identity
            np.zeros(12, dtype="f4"),  # V_m  = 0 -> exact step-0 pure identity
            u1.ravel(), c1,
            um.ravel(), cm,
            b_pca,
        ])
    elif arch == "casc8":
        rng = np.random.default_rng(SEED + 708)
        q1a, _ = np.linalg.qr(rng.standard_normal((4, 4)))
        q1b, _ = np.linalg.qr(rng.standard_normal((4, 4)))
        qm, _ = np.linalg.qr(rng.standard_normal((4, 4)))
        u1a, u1b = (q1a * 1.2).astype("f4"), (q1b * 1.2).astype("f4")
        c1a = np.array([-0.20, -0.07, 0.07, 0.20], dtype="f4")
        c1b = np.array([-0.12, -0.04, 0.04, 0.12], dtype="f4")
        um = (qm * 1.0).astype("f4")
        q_center = np.array([mean[0], mean[1], mean[2], 0.0], dtype=np.float64)
        cm = (-(um.astype(np.float64) @ q_center) + np.array([-0.12, -0.04, 0.04, 0.12])).astype("f4")
        head = np.concatenate([
            w_pca.ravel(),
            np.zeros(24, dtype="f4"),  # V_an_a = 0
            np.zeros(24, dtype="f4"),  # V_an_b = 0
            np.zeros(12, dtype="f4"),  # V_m    = 0
            u1a.ravel(), c1a,
            u1b.ravel(), c1b,
            um.ravel(), cm,
            b_pca,
        ])
    elif arch == "gated_mix2":
        # Align gate along PC1 with active interior s1 in (0, 1); W1 = 0, b1 = 0 -> step 0 == exact pure.
        g1 = np.array([1.2, 0.0, 0.0, 0.0], dtype="f4")
        c1 = np.array([0.5], dtype="f4")
        head = np.concatenate([
            w_pca.ravel(),
            np.zeros(36, dtype="f4"),
            g1, c1,
            b_pca,
            np.zeros(9, dtype="f4"),
        ])
    else:  # gated_mix3
        # Orthogonal PC1 & PC2 gates with active interiors; W1 = W2 = 0, b1 = b2 = 0 -> step 0 == exact pure.
        g1 = np.array([1.2, 0.0, 0.0, 0.0], dtype="f4")
        g2 = np.array([0.0, 1.2, 0.0, 0.0], dtype="f4")
        cb = np.array([0.5, 0.5], dtype="f4")
        head = np.concatenate([
            w_pca.ravel(),
            np.zeros(36, dtype="f4"),
            np.zeros(36, dtype="f4"),
            g1, g2, cb,
            b_pca,
            np.zeros(9, dtype="f4"),
            np.zeros(9, dtype="f4"),
        ])

    require(head.shape == (head_size(arch),), "init head size mismatch")
    clip = float((np.abs(grid) > m.LIMIT).mean())
    return grid.clip(-m.LIMIT, m.LIMIT), head.astype("f4"), clip


def _context(phys, device):
    return m.constants(device, L), p.fit.data_device(phys, device), m.tensor(weights(), device)


def _nonlinear_reg(head, arch, nl_reg):
    """Gentle L2 penalty on residual/nonlinear head parameters to control BC7 noise gain."""
    if nl_reg <= 0.0 or arch == "pure":
        return head.new_zeros(())
    if arch == "pure_res4":
        _, v, u, _, _ = split_head_torch(head, arch)
        return nl_reg * (v.square().mean() + 0.1 * u.square().mean())
    if arch == "casc4":
        _, v_an, v_m, u1, _, um, _, _ = split_head_torch(head, arch)
        v_pen = (v_an.square().sum() + v_m.square().sum()) / 36.0
        u_pen = (u1.square().mean() + um.square().mean()) * 0.5
        return nl_reg * (v_pen + 0.1 * u_pen)
    if arch == "casc8":
        _, v_ana, v_anb, v_m, u1a, _, u1b, _, um, _, _ = split_head_torch(head, arch)
        v_pen = (v_ana.square().sum() + v_anb.square().sum() + v_m.square().sum()) / 60.0
        u_pen = (u1a.square().mean() + u1b.square().mean() + um.square().mean()) / 3.0
        return nl_reg * (v_pen + 0.1 * u_pen)
    if arch == "gated_mix2":
        _, w1, g1, _, _, b1 = split_head_torch(head, arch)
        return nl_reg * (w1.square().mean() + 0.1 * b1.square().mean() + 0.1 * g1.square().mean())
    _, w1, w2, g1, g2, _, _, b1, b2 = split_head_torch(head, arch)
    w_pen = 0.5 * (w1.square().mean() + w2.square().mean())
    b_pen = 0.5 * (b1.square().mean() + b2.square().mean())
    g_pen = 0.5 * (g1.square().mean() + g2.square().mean())
    return nl_reg * (w_pen + 0.1 * b_pen + 0.1 * g_pen)


def _lod_errors(samples, head, arch, target, use_phys, loss_mode, pbr_weight):
    pred = forward7(samples, head, arch)
    if use_phys:
        return per_sample_loss_torch(pred, target, mode=loss_mode, pbr_weight=pbr_weight).mean(1)
    return (pred - target).square().mean((1, 2))


def _backward(params, uv, context, arch, use_phys, loss_mode, pbr_weight, nl_reg, prox_target=None, rho=0.0):
    dims, physical, coef = context
    stencil = m.stencils(uv, dims)
    z11 = m.lookup(params[0], stencil)
    errors = _lod_errors(z11, params[1], arch, m.target(physical, stencil), use_phys, loss_mode, pbr_weight)
    loss = (coef * errors).sum()
    if nl_reg > 0.0:
        loss = loss + _nonlinear_reg(params[1], arch, nl_reg)
    if prox_target is not None and rho > 0.0:
        # Per-LOD filtered proximal penalty: scale-invariant across F0 (1M texels) .. F10 (1 texel).
        z21 = m.interleave(z11)
        v21 = m.interleave(m.lookup(prox_target, stencil))
        prox_lod = (z21 - v21).square().mean((1, 2))
        loss = loss + (0.5 * rho) * (coef * prox_lod).sum()
    loss.backward()
    return loss.detach()


class _Replay:
    """CUDA Graph owns forward/backward only; Adam and phase schedule stay outside."""

    def __init__(self, params, uv, context, arch, use_phys, loss_mode, pbr_weight, nl_reg, prox_target=None, rho=0.0):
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
                _backward(self.inputs, self.uv, context, arch, use_phys, loss_mode, pbr_weight, nl_reg, prox_target, rho)
            for q in self.inputs:
                q.grad = None
        origin.wait_stream(stream)
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph, stream=stream):
            self.loss = _backward(
                self.inputs, self.uv, context, arch, use_phys, loss_mode, pbr_weight, nl_reg, prox_target, rho
            )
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


class _Stepper:
    def __init__(self, params, arch, context, engine, loss_mode="pbr", pbr_weight=1.5, nl_reg=1e-4):
        require(loss_mode in LOSS_MODES, f"unknown loss_mode: {loss_mode}")
        self.params, self.arch, self.context = params, arch, context
        self.loss_mode, self.pbr_weight, self.nl_reg = loss_mode, float(pbr_weight), float(nl_reg)
        require(engine in ("eager", "graph"), "unknown training engine")
        require(engine == "eager" or params[0].is_cuda, "CUDA Graph requires CUDA")
        self.capture = engine == "graph"
        self.replays = {}
        self.restart()

    def restart(self):
        self.optim = torch.optim.Adam([{"params": [q]} for q in self.params], foreach=False)

    def step(self, uv, phase, i, n):
        use_phys = phase >= 2
        self.optim.zero_grad(set_to_none=True)
        if self.capture:
            if use_phys not in self.replays:
                self.replays[use_phys] = _Replay(
                    self.params, uv, self.context, self.arch, use_phys, self.loss_mode, self.pbr_weight, self.nl_reg
                )
            loss = self.replays[use_phys](uv)
        else:
            loss = _backward(
                self.params, uv, self.context, self.arch, use_phys, self.loss_mode, self.pbr_weight, self.nl_reg
            )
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


def _fingerprint(grid, head):
    return SHA(np.ascontiguousarray(grid, "f4").tobytes() + np.ascontiguousarray(head, "f4").tobytes())


def qualify(phys, device, arches=("pure_res4", "casc4"), loss_mode="pbr", pbr_weight=1.5, nl_reg=1e-4):
    """Run in a disposable process to verify bitwise CUDA Graph parity vs eager."""
    if torch.device(device).type == "cpu":
        return {"engine": "eager"}
    p.fit.configure(device)
    context = _context(phys, device)
    uv = m.tensor(m.stream(SEED, True, 100, L), device)
    pairs = {}
    for a, arch in enumerate(arches):
        init = initialize(phys, arch)[:2]
        modes = {
            name: _Stepper(_parameters(init, device), arch, context, name, loss_mode, pbr_weight, nl_reg)
            for name in ("eager", "graph")
        }
        x, y = modes.values()
        for i in range(4):
            phase = 0 if i < 2 else 2
            losses = [s.step(uv[i], phase, i, COUNTS[0]) for s in (x, y)]
            require(_same(*losses), f"graph loss mismatch on {arch}")
            for u, v in zip(x.params, y.params, strict=True):
                require(_same(u, v) and _same(u.grad, v.grad), f"graph update mismatch on {arch}")
                for key in ("step", "exp_avg", "exp_avg_sq"):
                    require(_same(x.optim.state[u][key], y.optim.state[v][key]), f"graph Adam mismatch on {arch}")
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
        pairs[arch] = rounds
        del modes, x, y
    speed = median(
        sum(rows[i]["eager"] for rows in pairs.values())
        / sum(rows[i]["graph"] for rows in pairs.values())
        for i in range(3)
    )
    return dict(
        engine="graph" if speed > 1.0 else "eager",
        ratio=speed,
        arches=list(arches),
        rounds=pairs,
    )


def _save_end(path, grid, head):
    buf = io.BytesIO()
    np.savez(buf, g=np.ascontiguousarray(grid, "f4"), h=np.ascontiguousarray(head, "f4"))
    raw = buf.getvalue()
    atomic(path, raw)
    return SHA(raw)


def _load_end(path):
    with np.load(path, allow_pickle=False) as z:
        return z["g"].copy(), z["h"].copy()


def _save_ckpt(path, payload):
    tmp = path.with_suffix(".writing")
    torch.save(payload, tmp)
    tmp.replace(path)


def train(folder, arch, phys, device, engine, smoke, emit, *, loss_mode="pbr", pbr_weight=1.5, nl_reg=1e-4):
    """Run deterministic 9,000-step 4-phase base training with 1,024-step resume checkpoints."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    require(arch in ARCHS and loss_mode in LOSS_MODES, "invalid FBR-007 training config")
    counts = _counts(smoke)
    total = sum(counts)
    uv_hash, phase_hashes = _uv_identity(smoke)
    init_g, init_h, clip = initialize(phys, arch)
    init_fp = _fingerprint(init_g, init_h)
    ident = signature([
        "fbr007_train", arch, SEED, counts, L.batch, uv_hash, init_fp,
        loss_mode, float(pbr_weight), float(nl_reg),
    ])

    meta, end, ckpt = folder / "fit.json", folder / "end.npz", folder / "resume.pt"
    if meta.is_file():
        info = read(meta)
        g, h = _load_end(end)
        require(info["identity"] == ident and _fingerprint(g, h) == info["final"], f"stale fit in {folder}")
        return g, h, info

    p.fit.configure(device)
    context = _context(phys, device)
    params = _parameters((init_g, init_h), device)
    stepper = _Stepper(params, arch, context, engine, loss_mode, pbr_weight, nl_reg)

    start_step, elapsed, trace = 0, 0.0, []
    if ckpt.is_file():
        state = torch.load(ckpt, map_location="cpu", weights_only=True)
        require(state["identity"] == ident, f"incompatible checkpoint in {folder}")
        start_step, elapsed, trace = int(state["step"]), float(state["elapsed"]), list(state["trace"])
        with torch.no_grad():
            for dst, src in zip(params, state["params"], strict=True):
                dst.copy_(src.to(device))
        stepper.optim.load_state_dict(state["optim"])
        emit(f"{arch} resumed base training at step {start_step}/{total}")
        del state

    stream_np = _batches(smoke)
    phase_starts = [int(x) for x in np.cumsum([0, *counts[:-1]])]
    phase_ends = [int(x) for x in np.cumsum(counts)]
    is_cuda = torch.device(device).type == "cuda"
    if is_cuda:
        torch.cuda.reset_peak_memory_stats(device)

    p.fit.sync(device)
    tick = perf_counter()
    for ph, (p_start, p_len, p_end) in enumerate(zip(phase_starts, counts, phase_ends, strict=True)):
        if start_step >= p_end:
            continue
        local_begin = max(0, start_step - p_start)
        if local_begin == 0 and ph > 0:
            stepper.restart()
        for local_i in range(local_begin, p_len):
            g_step = p_start + local_i
            uv = m.tensor(stream_np[g_step], device)
            loss = stepper.step(uv, ph, local_i, p_len)
            done = g_step + 1
            if done % 512 == 0 or done == p_end:
                val = float(loss)
                require(math.isfinite(val), f"nonfinite loss at step {done} ({arch})")
                trace.append(dict(step=done, phase=ph, loss=val))
                if done % 1024 == 0 or done == p_end:
                    emit(f"{arch} base {done}/{total} (ph={ph}) loss={val:.6g}")
            if (done % 1024 == 0 and done < total) or (done == p_end and done < total):
                p.fit.sync(device)
                elapsed += perf_counter() - tick
                _save_ckpt(
                    ckpt,
                    dict(
                        identity=ident,
                        step=done,
                        elapsed=elapsed,
                        trace=trace,
                        params=[q.detach().cpu() for q in params],
                        optim=stepper.optim.state_dict(),
                    ),
                )
                tick = perf_counter()

    p.fit.sync(device)
    elapsed += perf_counter() - tick
    out_g, out_h = _arrays(params)
    require(np.isfinite(out_g).all() and np.isfinite(out_h).all(), "nonfinite final parameters")
    end_sha = _save_end(end, out_g, out_h)
    info = dict(
        identity=ident,
        arch=arch,
        seed=SEED,
        steps=total,
        phases=list(counts),
        batch=L.batch,
        loss_mode=loss_mode,
        pbr_weight=float(pbr_weight),
        nl_reg=float(nl_reg),
        engine=engine,
        uv=uv_hash,
        phase_uv=list(phase_hashes),
        clip=clip,
        initial=init_fp,
        final=_fingerprint(out_g, out_h),
        end_file=end_sha,
        seconds=elapsed,
        peak_allocated=int(torch.cuda.max_memory_allocated(device)) if is_cuda else 0,
        trace=trace,
    )
    info["seal"] = signature(info)
    put(meta, info)
    if ckpt.is_file():
        ckpt.unlink()
    return out_g, out_h, info


def admm_refine(
    folder,
    arch,
    init_grid,
    init_head,
    phys,
    device,
    engine,
    smoke,
    project_fn,
    emit,
    *,
    loss_mode="pbr",
    pbr_weight=1.5,
    nl_reg=1e-4,
    schedule=None,
    dual_damp=0.6,
    dual_clip=0.04,
):
    """Real-BC7 Proximal ADMM outer loop alternating real multi-mode BC7 projection with smooth Adam.

    project_fn(grid, head, round_idx) -> (q_grid, proj_log):
        Projects `grid` onto real multi-mode BC7 (e.g., Shading-Aware 18-cand plane + selection)
        and returns the decoded float grid `q_grid` [N_texels, 4] + diagnostic dict.
    """
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    sched = list(ADMM_SMOKE if smoke else ADMM_DEFAULT) if schedule is None else list(schedule)
    init_fp = _fingerprint(init_grid, init_head)
    ident = signature([
        "fbr007_admm", arch, SEED, init_fp, loss_mode, float(pbr_weight),
        float(nl_reg), sched, float(dual_damp), float(dual_clip), bool(smoke),
    ])
    meta, end = folder / "admm.json", folder / "admm_end.npz"
    if meta.is_file():
        info = read(meta)
        g, h = _load_end(end)
        require(info["identity"] == ident and _fingerprint(g, h) == info["final"], f"stale ADMM in {folder}")
        return g, h, info

    p.fit.configure(device)
    context = _context(phys, device)
    cur_g = np.array(init_grid, dtype=np.float32, copy=True)
    cur_h = np.array(init_head, dtype=np.float32, copy=True)
    dual_u = np.zeros_like(cur_g, dtype=np.float32)

    is_cuda = torch.device(device).type == "cuda"
    if is_cuda:
        torch.cuda.reset_peak_memory_stats(device)

    rounds_log = []
    t_total = perf_counter()
    for r_idx, cfg in enumerate(sched):
        rho = float(cfg["rho"])
        n_steps = int(cfg["steps"])
        lr_g = float(cfg["lr_grid"])
        lr_h = float(cfg["lr_head"])

        # Step 1: Real multi-mode BC7 projection of (z + u)
        t_proj = perf_counter()
        z_plus_u = np.clip(cur_g + dual_u, -m.LIMIT, m.LIMIT)
        q_grid, proj_info = project_fn(z_plus_u, cur_h, r_idx)
        q_grid = np.asarray(q_grid, dtype=np.float32)
        proj_s = perf_counter() - t_proj
        gap_before = float(np.sqrt(np.mean((cur_g - q_grid) ** 2)))
        emit(f"{arch} ADMM r={r_idx+1}/{len(sched)} proj={proj_s:.1f}s rms(z-q)={gap_before:.5f} rho={rho}")

        # Step 2: Smooth per-LOD filtered proximal update of (grid, head) toward v = q - u
        t_opt = perf_counter()
        v_target = m.tensor(np.clip(q_grid - dual_u, -m.LIMIT, m.LIMIT), device)
        params = _parameters((cur_g, cur_h), device)
        optim = torch.optim.Adam([{"params": [q]} for q in params], foreach=False)
        uv_stream = m.stream(SEED + 9000 + 100 * r_idx, smoke, n_steps, L)
        replay = None
        trace = []
        for i in range(n_steps):
            uv = m.tensor(uv_stream[i], device)
            optim.zero_grad(set_to_none=True)
            if engine == "graph":
                if replay is None:
                    replay = _Replay(
                        params, uv, context, arch, True, loss_mode, pbr_weight, nl_reg,
                        prox_target=v_target, rho=rho,
                    )
                loss = replay(uv)
            else:
                loss = _backward(
                    params, uv, context, arch, True, loss_mode, pbr_weight, nl_reg,
                    prox_target=v_target, rho=rho,
                )
            fac = 0.525 + 0.475 * math.cos(math.pi * i / max(1, n_steps - 1))
            optim.param_groups[0]["lr"] = lr_g * fac
            optim.param_groups[1]["lr"] = lr_h * fac
            optim.step()
            with torch.no_grad():
                params[0].clamp_(-m.LIMIT, m.LIMIT)
            if (i + 1) % 256 == 0 or i + 1 == n_steps:
                val = float(loss)
                require(math.isfinite(val), f"nonfinite ADMM loss round {r_idx+1} step {i+1}")
                trace.append(dict(step=i + 1, loss=val))
        p.fit.sync(device)
        opt_s = perf_counter() - t_opt
        cur_g, cur_h = _arrays(params)
        gap_after = float(np.sqrt(np.mean((cur_g - q_grid) ** 2)))

        # Step 3: Damped bounded dual update u <- clip(damp * u + 0.5 * (z - q), -clip, clip)
        dual_u = np.clip(float(dual_damp) * dual_u + 0.5 * (cur_g - q_grid), -float(dual_clip), float(dual_clip)).astype("f4")
        u_rms = float(np.sqrt(np.mean(dual_u ** 2)))
        emit(
            f"{arch} ADMM r={r_idx+1}/{len(sched)} opt={opt_s:.1f}s "
            f"rms(z-q): {gap_before:.5f}->{gap_after:.5f} u_rms={u_rms:.5f}"
        )
        rounds_log.append(dict(
            round=r_idx + 1,
            rho=rho,
            steps=n_steps,
            proj_seconds=proj_s,
            opt_seconds=opt_s,
            rms_z_minus_q_before=gap_before,
            rms_z_minus_q_after=gap_after,
            dual_rms=u_rms,
            proj=proj_info,
            trace=trace,
        ))
        del params, optim, replay, v_target

    elapsed = perf_counter() - t_total
    end_sha = _save_end(end, cur_g, cur_h)
    info = dict(
        identity=ident,
        arch=arch,
        initial=init_fp,
        final=_fingerprint(cur_g, cur_h),
        end_file=end_sha,
        loss_mode=loss_mode,
        pbr_weight=float(pbr_weight),
        nl_reg=float(nl_reg),
        dual_damp=float(dual_damp),
        dual_clip=float(dual_clip),
        seconds=elapsed,
        peak_allocated=int(torch.cuda.max_memory_allocated(device)) if is_cuda else 0,
        rounds=rounds_log,
    )
    info["seal"] = signature(info)
    put(meta, info)
    return cur_g, cur_h, info
