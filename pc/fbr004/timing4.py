"""FBR-004 timing experiment. Hard BC7 mode 6 during training, independent of the ISPC export."""

import hashlib
import io
import math
from functools import lru_cache
from pathlib import Path
from time import perf_counter

from plan3 import (
    L,
    CASES,
    SHA,
    c,
    fit,
    m,
    material_hash,
    normhash,
    np,
    put,
    read,
    require,
    signature,
    torch,
)
import training3

TIMING = ("float", "float_swap", "late", "spread", "full")
SBR_TIMING = ("sbr_float", "sbr_full")
_PHASES = ("warm", "P", "4096", "9000")
_SEED_OFFSETS = (99, 11099, 420000, 970000)
_WEIGHTS = (0, 4, 9, 13, 17, 21, 26, 30, 34, 38, 43, 47, 51, 55, 60, 64)


def _counts(smoke):
    return (4, 4, 4, 4) if smoke else (1024, 1024, 2048, 4904)


def _saved(step, n):
    """Latest durable phase-local cursor. Trace every 256, persist every 1024 and at the end."""
    return step if step == n else (step // 1024) * 1024


def schedule(arm, smoke=False):
    """Zero-based pre-update steps. The first full step precedes the PCA reset."""
    require(arm in TIMING + SBR_TIMING, "unknown training arm")
    n = sum(_counts(smoke))
    k = 4 if smoke else 128
    if arm == "late":
        return tuple(range(n - k, n))
    if arm == "spread":
        return tuple((2 * i + 1) * n // (2 * k) for i in range(k))
    if arm in ("full", "sbr_full"):
        return tuple(range(n))
    return ()


def _order(arm, smoke):
    order = np.arange(sum(_counts(smoke)))
    if arm in ("float_swap", "spread"):
        # S and T overlap near the end. Move T into S in order and fill only T \ S.
        s, t = (np.array(schedule(a, smoke)) for a in ("spread", "late"))
        order[s] = t
        order[np.setdiff1d(t, s)] = np.setdiff1d(s, t)
        require(np.array_equal(np.sort(order), np.arange(len(order))), "lost UV batch")
    return order


@lru_cache(maxsize=1)
def _template(seed, smoke):
    """The exact FBR-003 permutation and jitter stream, including the final 40 batches."""
    data = np.empty((sum(_counts(smoke)), L.batch, 2), dtype="<f4")
    start = 0
    for steps, offset in zip(_counts(smoke), _SEED_OFFSETS):
        rng = np.random.default_rng(seed + offset)
        for i in range(0, steps, 256):
            ids = rng.permutation(L.side**2)
            xy = np.stack([ids % L.side, ids // L.side], 1).astype("f4")
            uv = (xy + rng.random(xy.shape, dtype="f4")) / L.side
            count = min(256, steps - i)
            data[start : start + count] = uv.reshape(256, L.batch, 2)[:count]
            start += count
    data.setflags(write=False)
    return data


@lru_cache(None)
def _streams(seed, arm, smoke):
    data = _template(seed, smoke)
    order = _order(arm, smoke)
    mask = np.zeros(len(order), bool)
    mask[list(schedule(arm, smoke))] = True
    all_uv, bc_uv = hashlib.sha256(), hashlib.sha256()
    start, stages = 0, []
    for steps in _counts(smoke):
        part = hashlib.sha256()
        for i in range(start, start + steps, 256):
            sl = slice(i, min(i + 256, start + steps))
            chunk = data[order[sl]]
            all_uv.update(chunk)
            part.update(chunk)
            bc_uv.update(chunk[mask[sl]])
        stages.append(part.hexdigest())
        start += steps
    return all_uv.hexdigest(), bc_uv.hexdigest(), tuple(stages)


def _maps(device):
    """Tiles in BC7 file order, with edge replication for 2x2 and 1x1 mips."""
    take, restore = [], []
    cursor = 0
    for n, off in zip(L.dims, L.off):
        side = max(n, 4)
        pixels = np.arange(n * n).reshape(n, n) + off
        padded = np.pad(pixels, (0, side - n), mode="edge")
        blocks = padded.reshape(side // 4, 4, side // 4, 4).transpose(0, 2, 1, 3)
        take.append(blocks.reshape(-1))
        inverse = np.arange(side**2).reshape(blocks.shape).transpose(0, 2, 1, 3)
        restore.append(inverse.reshape(side, side)[:n, :n].reshape(-1) + cursor)
        cursor += side**2
    indices = [
        torch.as_tensor(np.concatenate(v), device=device, dtype=torch.long) for v in (take, restore)
    ]
    return *indices, m.tensor(_WEIGHTS, device)


def _parity(x):
    """7-bit RGBA endpoints, one shared low bit per endpoint, even on ties."""
    even = (x * 0.5).round_().clamp_(0, 127).mul_(2)
    odd = ((x - 1) * 0.5).round_().clamp_(0, 127).mul_(2).add_(1)
    use_odd = (odd - x).square().sum(-1, keepdim=True) < (even - x).square().sum(-1, keepdim=True)
    return torch.where(use_odd, odd, even)


@torch.no_grad()
def _mode6(grid, maps):
    """Select actual texels on the widest RGBA axis, then project to one 4-bit index.

    All decode operands are small integers exactly represented in FP32. Interpolation
    uses BC7 weights and rounds half up. Avoid a 16-color tensor or host synchronization.
    """
    take, restore, weights = maps
    x = grid.index_select(0, take).reshape(-1, 16, 4)
    x.mul_(256).add_(127.5).clamp_(0, 255).round_()
    lo, i = x.min(1)
    hi, j = x.max(1)
    axis = (hi - lo).argmax(1, keepdim=True)
    ends = torch.cat((i.gather(1, axis), j.gather(1, axis)), 1)
    a, b = _parity(x.gather(1, ends[..., None].expand(-1, -1, 4))).split(1, 1)
    direction = b - a
    dot = x.sub_(a).mul_(direction).sum(-1)
    scale = direction.square().sum(-1).clamp_min_(1)
    index = dot.mul_(15).div_(scale).round_().clamp_(0, 15).long()
    reverse = index[:, :1] >= 8
    index = torch.where(reverse, 15 - index, index)
    a, b = torch.where(reverse[..., None], b, a), torch.where(reverse[..., None], a, b)
    w = weights[index]
    rgba = torch.addcmul(a * 64 + 32, w[..., None], b - a).mul_(1 / 64).floor_()
    decoded = rgba.sub_(127.5).mul_(1 / 256).reshape(-1, 4).index_select(0, restore)
    return decoded, (a[:, 0], b[:, 0], index)


def _pack(fields):
    """Materialize the same fields sent to the hard decoder, little endian."""
    a, b, k = (v.cpu().numpy().astype("<u8") for v in fields)
    endpoints = np.stack([a, b], -1).reshape(-1, 8)
    require(np.all(endpoints <= 255) and np.all(k <= 15) and np.all(k[:, 0] < 8), "mode 6 fields")
    require(np.all((endpoints & 1) == (np.tile(endpoints[:, :2], (1, 4)) & 1)), "mode 6 p bits")
    words = np.zeros((len(a), 2), dtype="<u8")
    words[:, 0] = 64 | ((a[:, 0] & 1) << 63)
    words[:, 1] = (b[:, 0] & 1) | (k[:, 0] << 1)
    for i in range(8):
        words[:, 0] |= (endpoints[:, i] >> 1) << (7 + i * 7)
    for i in range(1, 16):
        words[:, 1] |= k[:, i] << (i * 4)
    return words.tobytes()


def _decode(blob):
    require(len(blob) == L.chain and all((v & 127) == 64 for v in blob[::16]), "mode 6 chain")
    offsets = np.cumsum([0, *L.sizes])
    levels = [c.decompress(blob[l:r], n) for l, r, n in zip(offsets, offsets[1:], L.dims)]
    return np.vstack([v.reshape(-1, 4) for v in levels])


def _proof(folder, step, decoded, fields):
    blob = _pack(fields)
    expected = _decode(blob)
    require(np.array_equal(decoded.cpu().numpy() * 256 + 127.5, expected), "independent BC7 decode")
    fit.atomic(folder / "proof.bc7", blob)
    return dict(step=step, packed=SHA(blob), rgba=SHA(expected.tobytes()))


def _ste(grid, decoded):
    # Keep forward values bit exact even if subtracting the two grids would round.
    return decoded.detach() + (grid - grid.detach())


def _forward(x, model, phase, sbr):
    if phase and sbr:
        from sbr4 import forward

        return forward(x, model.wr, model.wb, model.bias)
    if phase >= 2:
        return training3.route(x, model.wr, model.wb, model.bias, 6)
    # Same operation order as fbr_model.Model.forward for the original warm/P stages.
    h = x[:6] @ model.wr.T
    b = x[6:] @ model.wb.T + model.bias
    near = m.interleave(torch.cat((h, torch.zeros_like(h[:1]))))[:-1] + b[0]
    return torch.cat((near, m.interleave(b))), h


def _rates(phase, i, n):
    if phase < 2:
        ratio = 0.5 + 0.5 * math.cos(math.pi * i / (n if phase == 0 else n - 1))
        factor = 0.07 + 0.93 * ratio if phase == 0 else 0.05 + 0.95 * ratio
    else:
        factor = 0.525 + 0.475 * math.cos(math.pi * i / (n - 1))
    return tuple(v * factor for v in ((0.014, 0.009) if phase == 0 else (0.002, 0.001)))


def _save(cp, state):
    stream = io.BytesIO()
    torch.save(state, stream)
    body = stream.getbuffer()
    tmp = cp.with_suffix(".writing")
    with tmp.open("wb") as f:
        f.write(hashlib.sha256(body).digest())
        f.write(body)
    tmp.replace(cp)


def _load(cp, identity):
    with cp.open("rb") as f:
        digest = f.read(32)
        require(digest == hashlib.sha256(f.read()).digest(), "damaged training checkpoint")
        f.seek(32)
        state = torch.load(f, map_location="cpu", weights_only=True)
    require(state["identity"] == identity, "incompatible training checkpoint")
    return state


@lru_cache(None)
def _initial(seed):
    return fit.fingerprint(*m.init(seed, L))


def _identity(key, arm, smoke, source, runtime):
    seed = int(key.rsplit("-", 1)[1])
    files = [Path(__file__), Path(m.__file__), Path(fit.__file__), Path(training3.__file__)]
    if arm in SBR_TIMING:
        files.append(Path(__file__).with_name("sbr4.py"))
    return signature(
        [
            key,
            arm,
            smoke,
            L.describe(),
            _initial(seed),
            source,
            runtime,
            _counts(smoke),
            schedule(arm, smoke),
            _streams(seed, arm, smoke),
            [normhash(f) for f in files],
        ]
    )


def _digest(x):
    return isinstance(x, str) and len(x) == 64 and all(v in "0123456789abcdef" for v in x)


def _valid_time(x):
    return type(x) in (float, int) and math.isfinite(x) and x >= 0


def check(log, key, arm, smoke=False):
    """Archive-only replay of the schedule and UV stream. No optimizer or GPU required."""
    require(key in CASES and log["key"] == key and log["arm"] == arm, "training key")
    require(
        log["seal"] == signature({k: v for k, v in log.items() if k != "seal"}), "training log seal"
    )
    seed = int(key.rsplit("-", 1)[1])
    counts, bc = _counts(smoke), schedule(arm, smoke)
    uv, bc_uv, streams = _streams(seed, arm, smoke)
    require(
        len(log["source"]) == len(L.dims) and all(map(_digest, log["source"])), "physical mip hashes"
    )
    identity = _identity(key, arm, smoke, log["source"], log["runtime"])
    require(log["identity"] == identity and log["initial"] == _initial(seed), "timing identity")
    require(log["steps"] == sum(counts) and log["bc_steps"] == len(bc), "timing budget")
    require(log["uv"] == uv and log["bc_uv"] == bc_uv and log["schedule"] == signature(bc), "UV replay")
    require(_digest(log["pca_initial"]) and 0 <= log["clip"] <= 1, "PCA transport")
    require(len(log["stages"]) == 4 and _digest(log["end_file"]), "training stages")
    require(type(log["peak_allocated"]) is int and log["peak_allocated"] >= 0, "training memory")
    proof = log["proof"]
    if bc:
        require(
            proof["step"] == bc[0] and all(_digest(proof[k]) for k in ("packed", "rgba")), "BC proof"
        )
    else:
        require(proof is None, "BC proof for a float control")
    start, prev, elapsed = 0, log["initial"], 0.0
    for i, row in enumerate(log["stages"]):
        n = counts[i]
        require(row["phase"] == _PHASES[i] and row["steps"] == n and row["uv"] == streams[i], "stage")
        require(row["bc_steps"] == sum(start <= t < start + n for t in bc), "stage BC count")
        require(
            _digest(row["initial"]) and _digest(row["final"]) and _valid_time(row["seconds"]),
            "stage data",
        )
        if i != 1:
            require(row["initial"] == prev, "broken training chain")
        elif arm not in SBR_TIMING:
            require(row["initial"] == log["pca_initial"], "broken PCA chain")
        trace = row["trace"]
        require([r[0] for r in trace] == list(range(256, n, 256)) + [n], "training trace")
        require(all(_valid_time(r[1]) for r in trace), "invalid loss")
        start, prev, elapsed = start + n, row["final"], elapsed + row["seconds"]
    require(
        log["final"] == prev and _valid_time(elapsed) and log["seconds"] == elapsed, "training endpoint"
    )


def validate(folder, key, phys, arm, smoke=False):
    """Read the exact local artifact files and match them to the supplied physical chain."""
    folder = Path(folder)
    info = read(folder / "fit.json")
    check(info, key, arm, smoke)
    require(info["source"] == material_hash(phys), "stale physical chain")
    raw = (folder / "end.npz").read_bytes()
    require(info["end_file"] == SHA(raw), "changed local endpoint")
    with np.load(io.BytesIO(raw), allow_pickle=False) as z:
        g, w = z["g"], z["w"]
    require(
        g.shape == (L.off[-1], 4) and w.shape == (9, 9) and g.dtype == w.dtype == np.float32,
        "fit arrays",
    )
    require(np.max(np.abs(g)) <= m.LIMIT and np.isfinite(w).all(), "fit range")
    require(fit.fingerprint(g, w) == info["final"], "model fingerprint")
    if info["proof"]:
        blob = (folder / "proof.bc7").read_bytes()
        require(SHA(blob) == info["proof"]["packed"], "changed BC7 proof")
        require(SHA(_decode(blob).tobytes()) == info["proof"]["rgba"], "changed BC7 decode")
    return info


def train(folder: Path, key: str, phys, device, emit, arm: str, smoke: bool = False):
    """One complete training trajectory. Restart Adam at each phase, never at a BC toggle."""
    require(key in CASES and device in ("cpu", "cuda"), "case or device")
    require(
        len(phys) == len(L.dims)
        and all(a.shape == (n, n, 9) and np.isfinite(a).all() for n, a in zip(L.dims, phys)),
        "physical chain",
    )
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    fit.configure(device)
    seed = int(key.rsplit("-", 1)[1])
    counts, bc = _counts(smoke), schedule(arm, smoke)
    active = set(bc)
    uv, bc_uv, streams = _streams(seed, arm, smoke)
    source = material_hash(phys)
    runtime = [
        str(torch.__version__),
        torch.version.cuda,
        np.__version__,
        device,
        torch.cuda.get_device_name() if device == "cuda" else None,
    ]
    identity = _identity(key, arm, smoke, source, runtime)
    meta, end, cp = (folder / name for name in ("fit.json", "end.npz", "resume.pt"))
    if meta.is_file():
        info = validate(folder, key, phys, arm, smoke)
        require(info["identity"] == identity, "incompatible training environment")
        with np.load(end, allow_pickle=False) as z:
            return (z["g"], z["w"]), info

    state = _load(cp, identity) if cp.exists() else None
    if state:
        log = state["log"]
        phase0, begin = state["phase"], state["step"]
        n = counts[phase0]
        require(0 < begin <= n and begin == _saved(begin, n), "resume cursor")
        require(
            len(log["stages"]) == phase0 + 1 and log["stages"][-1]["trace"][-1][0] == begin,
            "resume trace",
        )
        emit(f"{key} {arm} resuming {_PHASES[phase0]} at {begin}/{n}")
    else:
        log = dict(
            identity=identity,
            key=key,
            arm=arm,
            steps=sum(counts),
            bc_steps=len(bc),
            schedule=signature(bc),
            initial=_initial(seed),
            uv=uv,
            bc_uv=bc_uv,
            source=source,
            runtime=runtime,
            stages=[],
            peak_allocated=0,
            proof=None,
        )
        phase0, begin = 0, 0
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    data = _template(seed, smoke)
    order = _order(arm, smoke)
    physical = fit.data_device(phys, device)
    dims = m.constants(device, L)
    maps = _maps(device) if bc else None
    pair = m.init(seed, L)
    for phase in range(phase0, 4):
        n, start = counts[phase], sum(counts[:phase])
        tag = _PHASES[phase]
        if not state:
            if phase == 1:
                a, b, log["clip"] = m.pca_start(phys, *pair, L)
                log["pca_initial"] = fit.fingerprint(a, b)
                if arm in SBR_TIMING:
                    from sbr4 import reset_low

                    a, b = reset_low(a, b, phys)
                pair = a, b
            row = dict(
                phase=tag,
                steps=n,
                initial=fit.fingerprint(*pair),
                uv=streams[phase],
                bc_steps=sum(start <= t < start + n for t in bc),
                trace=[],
                seconds=0.0,
            )
            log["stages"].append(row)
        model = m.Model(*pair, device, False, L)
        optim = torch.optim.Adam(
            [{"params": [model.detail, model.base]}, {"params": [model.wr, model.wb, model.bias]}],
            eps=1e-8,
            foreach=False,
        )
        if state:
            row = log["stages"][-1]
            model.load_state_dict(state["model"])
            optim.load_state_dict(state["adam"])
            state = None
        for first in range(begin, n, 256):
            fit.sync(device)
            tick = perf_counter()
            ids = order[start + first : start + min(first + 256, n)]
            batches = m.tensor(data[ids], device)
            for j, points in enumerate(batches):
                i = first + j
                t = start + i
                optim.zero_grad(set_to_none=True)
                st = m.stencils(points, dims)
                grid = torch.cat((model.detail, model.base))
                if t in active:
                    decoded, fields = _mode6(grid, maps)
                    if t == bc[0]:
                        log["proof"] = _proof(folder, t, decoded, fields)
                    grid = _ste(grid, decoded)
                    del decoded, fields
                y, h = _forward(m.lookup(grid, st), model, phase, arm in SBR_TIMING)
                loss = m.losses(y, h, m.target(physical, st), "warm" if phase == 0 else "P")
                loss.backward()
                for group, lr in zip(optim.param_groups, _rates(phase, i, n)):
                    group["lr"] = lr
                optim.step()
                with torch.no_grad():
                    model.detail.clamp_(-m.LIMIT, m.LIMIT)
                    model.base.clamp_(-m.LIMIT, m.LIMIT)
            val = float(loss.detach())
            require(math.isfinite(val), "nonfinite objective")
            step = first + len(ids)
            row["trace"].append([step, val])
            fit.sync(device)
            row["seconds"] += perf_counter() - tick
            if device == "cuda":
                log["peak_allocated"] = max(log["peak_allocated"], torch.cuda.max_memory_allocated())
            saved = _saved(step, n)
            if step == saved:
                _save(
                    cp,
                    dict(
                        identity=identity,
                        phase=phase,
                        step=step,
                        log=log,
                        model=model.state_dict(),
                        adam=optim.state_dict(),
                    ),
                )
            emit(
                f"{key} {arm} {tag} {step}/{n} loss={val:.6g} "
                f"current={start + step}/{sum(counts)} saved={start + saved}"
            )
        pair = model.arrays()
        require(all(np.isfinite(a).all() for a in pair), "nonfinite model")
        row["final"] = fit.fingerprint(*pair)
        begin = 0
        del model, optim

    raw = io.BytesIO()
    np.savez(raw, g=pair[0], w=pair[1])
    fit.atomic(end, raw.getvalue())
    log.update(
        final=row["final"],
        seconds=sum(r["seconds"] for r in log["stages"]),
        end_file=SHA(raw.getvalue()),
    )
    log["seal"] = signature(log)
    check(log, key, arm, smoke)
    put(meta, log)
    validated = validate(folder, key, phys, arm, smoke)
    cp.unlink(missing_ok=True)
    return pair, validated
