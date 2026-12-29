"""P at 2,048, paired restarts to 4,096 and 9,000, and frozen-block head fits."""

from plan3 import (
    np,
    torch,
    L,
    fit,
    m,
    c,
    d,
    archives,
    BUDGET,
    signature,
    read,
    put,
    require,
    prior,
    REUSE,
    REFIT,
    pool,
    SHA,
    coverage,
)
from pathlib import Path
from time import perf_counter
import math
import io


def first(loc, key, phys, source, device, emit, smoke=False):
    name, s = key.split("-")
    seed = int(s)
    if key in REUSE:
        g, w = prior(source, key)
        r = archives()[1]["runs"][key]
        log = dict(reused=True, warm=r["warm"], P=r["arms"]["P"]["fit"])
        require(fit.fingerprint(g, w) == log["P"]["final"], "stale P")
        return (g, w), log
    steps = 4 if smoke else 1024
    src = fit.data_device(phys, device)
    start, warm = fit.fit(loc / "warm", key, src, device, "warm", seed, m.init(seed, L), steps, emit, L)
    a, b, clip = m.pca_start(phys, *start, L)
    final, info = fit.fit(loc / "P", key, src, device, "P", seed, (a, b), steps, emit, L)
    return final, dict(reused=False, warm=warm, P=info, clip=clip, pca_initial=fit.fingerprint(a, b))


def origin(role, distance):
    return min(role + distance, L.k)


def route(x, wr, wb, bias, distance):
    """Integer endpoints. Use a constant base from 6-d through 6, then the actual coarse mips."""
    coarse = x[6:] @ wb.T + bias
    if distance == 6:
        base = coarse[:1].expand(6, -1, -1)
    else:
        base = torch.cat((x[distance:6] @ wb.T + bias, coarse[:1].expand(distance, -1, -1)))
    h = x[:6] @ wr.T
    return m.interleave(torch.cat((h + base, coarse))), h


def roles(model, st, target, distance):
    # Trace each role separately, in the same texture coordinate system.
    g = torch.cat((model.detail, model.base)).detach()
    x = m.lookup(g, st).detach()
    r = x[:6].clone().requires_grad_()
    u = x[distance:7].clone().requires_grad_()
    base = torch.cat((u[:-1], u[-1:].expand(distance, -1, -1)))
    h = r @ model.wr.detach().T
    y = h + base @ model.wb.detach().T + model.bias.detach()
    tail = x[6:] @ model.wb.detach().T + model.bias.detach()
    err = m.losses(m.interleave(torch.cat((y, tail))), h, target, "P")
    a, b = torch.autograd.grad(err, (r, u))

    def scatter(v, i):
        indices, weights = st
        q = torch.zeros((L.dims[i] ** 2, 4), device=x.device)
        return q.index_add_(
            0, (indices[i] - int(L.off[i])).flatten(), (v[:, None] * weights[i, ..., None]).reshape(-1, 4)
        )

    diag = []
    for i in range(distance, 6):
        va, vb = scatter(a[i], i), scatter(b[i - distance], i)
        na, nb = float(va.norm()), float(vb.norm())
        diag.append([i, na, nb, float((va * vb).sum()) / (na * nb) if na * nb > 1e-18 else None])
    return diag


def extend(folder, key, start, physical, device, total, distance, emit, smoke=False):
    """Reset Adam only at marked stage boundaries. RNG pool is independent of earlier segments."""
    folder.mkdir(parents=True, exist_ok=True)
    seed = int(key.split("-")[1])
    nstep = 4 if smoke else BUDGET[total]
    uvseed = seed + (420000 if total == 4096 else 970000)
    init = fit.fingerprint(*start)
    ident = signature([key, total, distance, nstep, uvseed, init])
    meta, end, cp = folder / "fit.json", folder / "end.npz", folder / "resume.pt"
    if meta.is_file():
        info = read(meta)
        with np.load(end, allow_pickle=False) as z:
            v = z["g"], z["w"]
        require(
            info["identity"] == ident and fit.fingerprint(*v) == info["final"], "restart endpoint mismatch"
        )
        return v, info
    model = m.Model(*start, device, False, L)
    optim = torch.optim.Adam(
        [{"params": [model.detail, model.base]}, {"params": [model.wr, model.wb, model.bias]}],
        foreach=False,
        eps=1e-8,
    )
    rng = np.random.default_rng(uvseed)
    dims = m.constants(device, L)
    obs = m.stencils(m.tensor(m.points(32, 5304), device), dims)
    obs_x = m.target(physical, obs)
    begin, elapsed, trace, hashes = 0, 0.0, [], []
    if cp.exists():
        z = torch.load(cp, map_location="cpu", weights_only=True)
        require(z["id"] == ident, "incompatible optimizer snapshot")
        begin, elapsed, trace, hashes = z["step"], z["elapsed"], z["trace"], z["streams"]
        require(begin == nstep or begin % 256 == 0, "intra-epoch cursor")
        require(
            len(hashes) == len(trace) == (begin + 255) // 256 and trace[-1]["step"] == begin,
            "incomplete trace",
        )
        model.load_state_dict(z["model"])
        optim.load_state_dict(z["adam"])
        rng.bit_generator.state = z["rng"]
        del z
        emit(f"resuming d={distance} total={total} segment {begin}/{nstep}")
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    for first_i in range(begin, nstep, 256):
        fit.sync(device)
        tick = perf_counter()
        ids = rng.permutation(L.side**2)
        xy = np.stack([ids % L.side, ids // L.side], 1).astype("f4")
        pts = ((xy + rng.random(xy.shape, dtype="f4")) / L.side).reshape(256, L.batch, 2)
        pts = pts[: min(256, nstep - first_i)]
        hashes.append(SHA(pts.tobytes()))
        batch = m.tensor(pts, device)
        for j, uv in enumerate(batch):
            i = first_i + j
            optim.zero_grad(set_to_none=True)
            st = m.stencils(uv, dims)
            x = m.lookup(torch.cat((model.detail, model.base)), st)
            y, h = route(x, model.wr, model.wb, model.bias, distance)
            loss = m.losses(y, h, m.target(physical, st), "P")
            loss.backward()
            for group, lr in zip(optim.param_groups, (0.002, 0.001)):
                group["lr"] = lr * (0.525 + 0.475 * math.cos(math.pi * i / (nstep - 1)))
            optim.step()
            with torch.no_grad():
                model.detail.clamp_(-m.LIMIT, m.LIMIT)
                model.base.clamp_(-m.LIMIT, m.LIMIT)
            if (i + 1) % 128 == 0 or i + 1 == nstep:
                val = float(loss.detach())
                require(math.isfinite(val), "nonfinite training objective")
                emit(f"d={distance} total={total} segment {i+1}/{nstep} loss={val:.6g}")
        diagnostic = roles(model, obs, obs_x, distance)
        clip = [
            float((u.abs() >= m.LIMIT).float().mean())
            for u in torch.split(torch.cat((model.detail, model.base)).detach(), [t * t for t in L.dims])
        ]
        trace.append(dict(step=i + 1, loss=val, roles=diagnostic, clip=clip))
        fit.sync(device)
        elapsed += perf_counter() - tick
        tmp = folder / "resume.writing"
        torch.save(
            dict(
                id=ident,
                step=i + 1,
                model=model.state_dict(),
                adam=optim.state_dict(),
                elapsed=elapsed,
                rng=rng.bit_generator.state,
                streams=hashes,
                trace=trace,
            ),
            tmp,
        )
        tmp.replace(cp)
    out = model.arrays()
    require(all(np.isfinite(x).all() for x in out), "nonfinite extended model")
    info = dict(
        identity=ident,
        initial=init,
        final=fit.fingerprint(*out),
        steps=nstep,
        total=total,
        distance=distance,
        seed=uvseed,
        streams=hashes,
        trace=trace,
        seconds=elapsed,
        peak_allocated=torch.cuda.max_memory_allocated() if device == "cuda" else 0,
    )
    stream = io.BytesIO()
    np.savez(stream, g=out[0], w=out[1])
    fit.atomic(end, stream.getvalue())
    put(meta, info)
    cp.unlink(missing_ok=True)
    return out, info


def post_torch(y):
    u = y.clamp(0, 1)
    norm = torch.nn.functional.normalize(u[..., 3:6] - 0.5, dim=-1, eps=5.0e-7)
    return torch.cat((u[..., :3], 0.5 + 0.5 * norm, u[..., 6:]), -1)


def optimize(blob, phys, device, emit, qat=False, smoke=False, cover=False):
    """QAT on legal F0..5 fields or 36-parameter ridge + post refit. WB and bias never move."""
    start = perf_counter()
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    g, w = c.from_payload(blob, L)
    require(not cover or qat, "coverage only applies to QAT")
    uv = pool("refit", smoke)
    physical = fit.data_device(phys, device)
    cov = coverage(smoke) if cover else None
    coords = m.tensor(uv, device)
    gt = m.target(physical, m.stencils(coords, m.constants(device, L)))
    v = m.lookup(m.tensor(g, device), m.stencils(coords, m.constants(device, L)))
    wr = m.tensor(w[:, :4], device)
    base = v[6] @ m.tensor(w[:, 4:8], device).T + m.tensor(w[:, 8], device)
    fields = []

    def headed(ww):
        ww = np.asarray(ww, dtype="<f2")
        head = w.astype("<f2")
        head[:, :4] = ww
        require(np.isfinite(head).all(), "head overflow")
        return blob[: L.chain] + head.tobytes()

    def detail(z):
        return m.interleave(torch.cat((z, torch.zeros_like(z[:1]))))[:-1]

    if qat:
        k = 0
        for size in L.sizes[:6]:
            f = d.bc.Codes(blob[k : k + size], device)
            require(f.pack() == blob[k : k + size], "QAT start bytes")
            fields.append(f)
            k += size
        params = [f.codes for f in fields]
        ridge = None
    else:
        x = detail(v[:6])
        weights = m.tensor(d.WEIGHTS[:12], device).sqrt()[:, None, None]
        a = (weights * x).reshape(-1, 4).double()
        b = (weights * (gt[:12] - base)).reshape(-1, 9).double()
        gram = a.T @ a
        reg = torch.eye(4, dtype=a.dtype, device=device) * (1.0e-5 * gram.trace() / 4 + 1.0e-9)
        initial = torch.linalg.solve(gram + reg, a.T @ b + reg @ wr.T.double()).T
        ridge = headed(initial.cpu().numpy())
        wr = torch.nn.Parameter(initial.float().contiguous())
        params = [wr]
    opt = torch.optim.Adam(params, eps=1e-10 if qat else 1e-8, foreach=False)
    steps = 4 if smoke else REFIT
    generator = np.random.default_rng(1803)
    values = []
    weight = m.tensor(d.WEIGHTS[:12], device)
    for i in range(steps):
        ids = torch.as_tensor(generator.integers(len(uv), size=4096), device=device)
        opt.zero_grad(set_to_none=True)
        opt.param_groups[0]["lr"] = (0.18 if qat else 0.0006) * (
            0.55 + 0.45 * math.cos(math.pi * i / (steps - 1))
        )
        if qat:
            flat = torch.cat([((f().reshape(-1, 4) - 127.5) / 256) for f in fields])
            if cover:
                uv_cur = m.tensor(cov[i * 4096 : (i + 1) * 4096].copy(), device)
                st = m.stencils(uv_cur, m.constants(device, L))
                truth = m.target(physical, st)[:12]
                f6 = m.lookup(
                    m.tensor(m.split(g, L)[6].reshape(-1, 4), device),
                    (st[0][6:7] - int(L.off[6]), st[1][6:7]),
                )[0]
                bcur = f6 @ m.tensor(w[:, 4:8], device).T + m.tensor(w[:, 8], device)
            else:
                st = m.stencils(coords[ids], m.constants(device, L))
            z = detail(m.lookup(flat, (st[0][:6], st[1][:6])))
        else:
            z = x[:, ids]
        if not cover:
            bcur, truth = base[ids], gt[:12, ids]
        raw = z @ wr.T + bcur
        err = (post_torch(raw) - truth).square()
        loss = weight @ (err.sum(2) + err[:, :, 3:6].sum(2)).mean(1) / 12
        loss.backward()
        opt.step()
        for f in fields:
            f.project()
        if i == 0 or (i + 1) % 32 == 0 or i + 1 == steps:
            values.append([i + 1, float(loss.detach())])
            require(math.isfinite(values[-1][1]), "QAT/refit loss")
            emit(f'{"QAT" if qat else "refit"} {i+1}/{steps}')
    if qat:
        result = b"".join(f.pack() for f in fields) + blob[d.CUT :]
    else:
        result = headed(wr.detach().cpu().numpy())
    fit.sync(device)
    return (
        result,
        ridge,
        dict(
            steps=steps,
            batch=4096,
            trace=values,
            sampler="full_cover" if cover else "fixed",
            pool=SHA((cov if cover else uv).tobytes()),
            seconds=perf_counter() - start,
            peak_allocated=torch.cuda.max_memory_allocated() if device == "cuda" else 0,
        ),
    )
