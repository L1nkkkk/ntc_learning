"""FBR-005. Joint fit on all integer and half LODs, with replayable input streams."""

import io
import math
from functools import lru_cache
from pathlib import Path
from statistics import median
from time import perf_counter

from common5 import (
    ARMS, L, SEED, SHA, atomic, forward5, m, np, p, put, read, require, signature, torch, weights,
)
import timing4 as old
from codec3 import centers

PROBE_SEED = 53501
COUNTS = (1024, 1024, 2048, 4904)
SMOKE = (2, 2, 2, 2)


def _counts(smoke):
    return SMOKE if smoke else COUNTS


@lru_cache(maxsize=1)
def _batches(smoke):
    # Keep the FBR-004 phase offsets and repeated 256-batch permutations.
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
    """Equal mass per source level 0..5. Deterministic sign convention as in the pilot."""
    require(arm in ARMS, "unknown FBR-005 arm")
    encoded = [m.encode(x).reshape(-1, 9) for x in phys]
    mean = np.mean([x.mean(0, dtype=np.float64) for x in encoded[:6]], axis=0)
    centered = [x - mean for x in encoded]
    covariance = sum(x.T @ x / len(x) for x in centered[:6]) / 6
    basis = np.linalg.eigh(covariance)[1][:, ::-1][:, :4].copy()
    basis *= np.where(basis[np.abs(basis).argmax(0), np.arange(4)] > 0, 1.0, -1.0)
    projected = np.vstack([x @ basis for x in centered])
    scale = np.maximum(np.abs(projected).max(0) / 0.445, 1e-4)
    grid = (projected / scale).astype("f4")
    matrix = basis * scale
    if arm == "ramp05":
        # With R=B initially, the additional contribution is (1-a) F4 below LOD 3.
        # Cancel it at source texel centres, then measure any clipping.
        layers = m.split(grid, L)
        for j, factor in enumerate((1.0, 1.0, 0.5)):
            for sl, uv in centers(L.dims[j]):
                dst = layers[j][sl]
                dst -= factor * m.sample(layers[4], uv).reshape(dst.shape)
        matrix = np.hstack((matrix, matrix))
    head = np.column_stack((matrix, mean)).astype("f4")
    clip = float((np.abs(grid) > m.LIMIT).mean())
    return grid.clip(-m.LIMIT, m.LIMIT), head, clip


def _context(phys, device):
    return m.constants(device, L), p.fit.data_device(phys, device), m.tensor(weights(), device)


def _mse(samples, head, arm, target):
    # On each interval the two routes are affine in LOD. Interpolate before postprocess.
    pred = m.interleave(forward5(samples, head, arm))
    return (pred - target).square().mean((1, 2))


def _backward(params, uv, context, arm):
    dims, physical, coef = context
    stencil = m.stencils(uv, dims)
    errors = _mse(m.lookup(params[0], stencil), params[1], arm, m.target(physical, stencil))
    loss = (coef * errors).sum()
    loss.backward()
    return loss.detach()


class _Replay:
    """The graph owns the forward/backward pass only. Adam and its clock stay outside."""

    def __init__(self, params, uv, context, arm):
        self.params = params
        self.uv = uv.detach().clone()
        stream = torch.cuda.Stream(device=uv.device)
        origin = torch.cuda.current_stream(uv.device)
        stream.wait_stream(origin)
        # Side-stream leaves avoid the legacy-stream dependency observed in LF2.
        with torch.cuda.stream(stream):
            self.inputs = [q.detach().requires_grad_() for q in params]
            for _ in range(4):
                for q in self.inputs:
                    q.grad = None
                _backward(self.inputs, self.uv, context, arm)
            for q in self.inputs:
                q.grad = None
        origin.wait_stream(stream)
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph, stream=stream):
            self.loss = _backward(self.inputs, self.uv, context, arm)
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
    def __init__(self, params, arm, context, engine):
        self.params, self.arm, self.context = params, arm, context
        require(engine in ("eager", "graph"), "unknown training engine")
        require(engine == "eager" or params[0].is_cuda, "CUDA Graph requires CUDA")
        self.capture = engine == "graph"
        self.replay = None
        self.restart()

    def restart(self):
        self.optim = torch.optim.Adam([{"params": [q]} for q in self.params], foreach=False)

    def step(self, uv, phase, i, n):
        self.optim.zero_grad(set_to_none=True)
        if self.capture:
            if self.replay is None:
                self.replay = _Replay(self.params, uv, self.context, self.arm)
            loss = self.replay(uv)
        else:
            loss = _backward(self.params, uv, self.context, self.arm)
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
    return torch.equal(left.detach().contiguous().view(-1).view(torch.uint8),
                       right.detach().contiguous().view(-1).view(torch.uint8))


def qualify(phys, device):
    """Run in a disposable process. Parent falls back to eager even on a driver abort."""
    if torch.device(device).type == "cpu":
        return {"engine": "eager"}
    p.fit.configure(device)
    context = _context(phys, device)
    # Compare the two arms on real input, including new UVs and live parameters.
    uv = m.tensor(m.stream(SEED, True, 100, L), device)
    pairs = {}
    for a, arm in enumerate(ARMS):
        init = initialize(phys, arm)[:2]
        modes = {name: _Stepper(_parameters(init, device), arm, context, name)
                 for name in ("eager", "graph")}
        x, y = modes.values()
        for i in range(4):
            losses = [s.step(uv[i], 0, i, COUNTS[0]) for s in (x, y)]
            require(_same(*losses), "graph loss mismatch")
            for u, v in zip(x.params, y.params, strict=True):
                require(_same(u, v) and _same(u.grad, v.grad), "graph update mismatch")
                for key in ("step", "exp_avg", "exp_avg_sq"):
                    require(_same(x.optim.state[u][key], y.optim.state[v][key]), "graph Adam mismatch")
        rounds = []
        for j in range(3):
            row = {}
            for name in list(modes)[::(-1 if (a + j) % 2 else 1)]:
                p.fit.sync(device)
                start = perf_counter()
                for i in range(4 + 32*j, 36 + 32*j):
                    loss = modes[name].step(uv[i], 0, i, COUNTS[0])
                p.fit.sync(device)
                row[name] = perf_counter() - start
                require(math.isfinite(float(loss)), "nonfinite graph qualification")
            require(all(_same(u, v) for u, v in zip(x.params, y.params, strict=True)),
                    "graph window mismatch")
            rounds.append(row)
        pairs[arm] = rounds
        del modes, x, y
    speed = median(sum(rows[i]["eager"] for rows in pairs.values()) /
                   sum(rows[i]["graph"] for rows in pairs.values()) for i in range(3))
    return dict(engine="graph" if speed > 1 else "eager", ratio=speed,
                exact_steps=4, window_steps=32, pairs=pairs)


def _probe(params, context, arm, step):
    """Actual texel gradients per LOD. Merge repeated taps, including the 1x1 tail."""
    grid, head = (q.detach() for q in params)
    dims, physical, coef = context
    uv = m.tensor(m.points(64, PROBE_SEED), grid.device)
    st = m.stencils(uv, dims)
    # Untouched rows have zero gradients. Compact them out of all dot products.
    ids, inverse = torch.unique(st[0], sorted=True, return_inverse=True)
    compact = grid.index_select(0, ids).requires_grad_()
    sampled = m.lookup(compact, (inverse, st[1]))
    errors = _mse(sampled, head, arm, m.target(physical, st))
    parts = (errors * coef).unbind()
    grads = torch.stack([torch.autograd.grad(v, compact, retain_graph=i+1 < len(parts))[0]
                         for i, v in enumerate(parts)]).cpu().numpy()
    layers = []
    cuts = np.searchsorted(ids.cpu().numpy(), L.off)
    for start, stop in zip(cuts[:-1], cuts[1:], strict=True):
        values = grads[:, start:stop].reshape(len(parts), -1).astype(np.float64)
        gram = values @ values.T
        norms = np.sqrt(np.diag(gram))
        cosines = []
        for i, j in zip(*np.triu_indices(len(parts), 1), strict=True):
            if norms[i] > 0 and norms[j] > 0:
                cosine = float(gram[i, j] / (norms[i] * norms[j]))
                cosines.append([int(i) / 2, int(j) / 2, min(1.0, max(-1.0, cosine))])
        layers.append(dict(l2=float(np.linalg.norm(values.sum(0))),
                           by_lod=norms.tolist(), cosine=cosines))
    return dict(step=step, mse=errors.detach().cpu().tolist(), layers=layers)


def _identity(arm, smoke, engine, source, runtime):
    files = [Path(__file__), Path(__file__).with_name("common5.py"), Path(old.__file__),
             Path(m.__file__), Path(p.fit.__file__), Path(p.PC / "fbr003/codec3.py")]
    return signature(["FBR-005", arm, _counts(smoke), SEED, L.batch, _uv_identity(smoke),
                      weights().tolist(), PROBE_SEED, engine, source, runtime,
                      [p.normhash(path) for path in files]])


def _digest(item):
    return isinstance(item, str) and len(item) == 64 and all(c in "0123456789abcdef" for c in item)


def _check_probe(row, step):
    require(row["step"] == step and len(row["mse"]) == 21 and len(row["layers"]) == 11,
            "diagnostic dimensions")
    require(all(v >= 0 and math.isfinite(v) for v in row["mse"]), "diagnostic MSE")
    for record in row["layers"]:
        norms = record["by_lod"]
        require(len(norms) == 21 and all(v >= 0 and math.isfinite(v) for v in [record["l2"], *norms]),
                "diagnostic gradients")
        pairs = [[i/2, j/2] for i in range(21) for j in range(i+1, 21) if norms[i] and norms[j]]
        require([v[:2] for v in record["cosine"]] == pairs and
                all(-1 <= v[2] <= 1 for v in record["cosine"]), "diagnostic cosines")


def verify_log(log, arm, smoke):
    """Archive-only consistency check. No CUDA, source image, local model or optimizer required."""
    require(log["seal"] == signature({k: v for k, v in log.items() if k != "seal"}), "bad training seal")
    require(arm in ARMS and log["arm"] == arm and log["engine"] in ("eager", "graph"), "training arm")
    counts = _counts(smoke)
    stream, phases = _uv_identity(smoke)
    source = log["source"]
    require(len(source) == 11 and all(map(_digest, source)), "training source")
    require(log["identity"] == _identity(arm, smoke, log["engine"], source, log["runtime"]),
            "training configuration changed")
    require(log["seed"] == SEED and log["uv"] == stream and log["steps"] == sum(counts)
            and log["weights"] == weights().tolist() and log["batch"] == L.batch, "training budget")
    require(_digest(log["initial"]) and 0 <= log["clip"] <= 1 and _digest(log["end_file"]),
            "training artifacts")
    require(type(log["peak_allocated"]) is int and log["peak_allocated"] >= 0
            and log["probe_seed"] == PROBE_SEED, "training diagnostics")
    require(len(log["stages"]) == 4 and len(log["probes"]) == 4, "training stages")
    last = log["initial"]
    for i, (row, n) in enumerate(zip(log["stages"], counts, strict=True)):
        require(row["steps"] == n and row["uv"] == phases[i] and row["initial"] == last and
                _digest(row["final"]), "stage continuity")
        last = row["final"]
        require([v[0] for v in row["trace"]] == [*range(256, n, 256), n]
                and all(v[1] >= 0 and math.isfinite(v[1]) for v in row["trace"]), "training trace")
        require(math.isfinite(row["seconds"]) and row["seconds"] >= 0, "stage time")
        _check_probe(log["probes"][i], sum(counts[:i+1]))
    require(last == log["final"] and log["seconds"] == sum(r["seconds"] for r in log["stages"]),
            "training endpoint")


def _cached(folder, arm, smoke, identity):
    log = read(folder / "fit.json")
    verify_log(log, arm, smoke)
    require(log["identity"] == identity, "incompatible completed fit")
    raw = (folder / "end.npz").read_bytes()
    require(SHA(raw) == log["end_file"], "changed local endpoint")
    with np.load(io.BytesIO(raw), allow_pickle=False) as data:
        grid, head = data["g"], data["w"]
    cols = 5 if arm == "pure" else 9
    require(grid.shape == (L.off[-1], 4) and head.shape == (9, cols)
            and grid.dtype == head.dtype == np.float32 and np.isfinite(head).all()
            and np.max(np.abs(grid)) <= m.LIMIT and p.fit.fingerprint(grid, head) == log["final"],
            "damaged model")
    return grid, head, log


def train(folder, arm, phys, device, engine, smoke, emit=print):
    """A full 1K fit. Cursors select immutable UV batches, including after mid-phase restore."""
    require(arm in ARMS and engine in ("eager", "graph"), "training settings")
    require(len(phys) == 11 and all(a.shape == (n, n, 9) and np.isfinite(a).all()
                                    for a, n in zip(phys, L.dims)), "physical chain")
    p.fit.configure(device)
    is_cuda = torch.device(device).type == "cuda"
    require(engine != "graph" or is_cuda, "CUDA Graph requires CUDA")
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    checkpoint, meta = folder / "resume.pt", folder / "fit.json"
    counts = _counts(smoke)
    data = _batches(smoke)
    stream, streams = _uv_identity(smoke)
    runtime = [str(torch.__version__), torch.version.cuda, str(np.__version__), str(device),
               torch.cuda.get_device_name(device) if is_cuda else None]
    source = p.material_hash(phys)
    identity = _identity(arm, smoke, engine, source, runtime)
    if meta.exists():
        return _cached(folder, arm, smoke, identity)
    if is_cuda:
        torch.cuda.reset_peak_memory_stats(device)
    if checkpoint.exists():
        state = old._load(checkpoint, identity)
        log, phase0, begin = state["log"], state["phase"], state["step"]
        require(0 <= phase0 < 4 and 0 < begin <= counts[phase0]
                and begin == old._saved(begin, counts[phase0])
                and log["identity"] == identity and len(log["stages"]) == phase0 + 1
                and log["stages"][-1]["trace"][-1][0] == begin, "resume cursor")
        params = [v.to(device).requires_grad_() for v in state["params"]]
        emit(f"{arm} resume {sum(counts[:phase0]) + begin}/{sum(counts)}")
    else:
        grid, head, clip = initialize(phys, arm)
        params = _parameters((grid, head), device)
        log = dict(identity=identity, engine=engine, arm=arm, seed=SEED, steps=sum(counts),
                   batch=L.batch, uv=stream, source=source, runtime=runtime, weights=weights().tolist(),
                   initial=p.fit.fingerprint(grid, head), clip=clip, stages=[], peak_allocated=0,
                   probes=[], probe_seed=PROBE_SEED)
        state, phase0, begin = None, 0, 0
        del grid, head
    context = _context(phys, device)
    trainer = _Stepper(params, arm, context, engine)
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
                old._save(checkpoint, dict(identity=identity, phase=phase, step=step, log=log,
                                          params=[v.detach() for v in params], adam=trainer.optim.state_dict()))
            emit(f"{arm} current={start + step}/{sum(counts)} saved={start + saved} loss={value:.6g}")
        arrays = _arrays(params)
        require(all(np.isfinite(a).all() for a in arrays), "nonfinite model")
        row["final"] = p.fit.fingerprint(*arrays)
        log["probes"].append(_probe(params, context, arm, start + n))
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
