"""SBR-P. Disjoint F0..3 detail and F4..10 base, with two FP16 readback gains.

This diagnostic track has its own head size and shader. Never feed these bytes
to an F6 benchmark or assume a change to F5 cannot change a near endpoint.
"""

from time import perf_counter
from plan3 import m, c, np, L, torch, require, SHA, d
import codec3
import measures3

TRAIN_GAIN = (0.5, 0.2)
SBR = ("raw", "cal", "f3", "f5", "independent", "joint", "guard", "guard56", "mode6")
LIMIT = float(np.float16(2 / 3))
SIZE = L.chain + 166
CAL_SEED = 43401
PICK_SEED = 43402
ORDER = (3, 5, 5, 3)


def reset_low(g, w, phys):
    """Keep the PCA basis. Transport the F6 warm reconstruction into the new near route."""
    a = g.copy()
    layers = m.split(a, L)
    proj = np.linalg.pinv(w[:, 4:8].astype(float), rcond=1e-8).T
    for i in (4, 5):
        z = (m.encode(phys[i]).astype(float) - w[:, 8]) @ proj
        layers[i][:] = z.clip(-m.LIMIT, m.LIMIT)
    inv = w[:, 4:8].astype(float).T @ np.linalg.pinv(w[:, :4].astype(float), rcond=1e-8).T
    for i in range(4):
        for sl, uv in codec3.centers(L.dims[i]):
            before = m.sample(layers[6], uv)
            after = (1 - i / 8) * m.sample(layers[4], uv) + (i / 8) * m.sample(layers[5], uv)
            f = layers[i][sl]
            f[:] = (f + ((before - after) @ inv).reshape(f.shape)).clip(-m.LIMIT, m.LIMIT)
    return a, w.copy()


def forward(x, wr, wb, bias):
    """Integer endpoints. Every interval is affine in LOD before the postprocess."""
    h = x[:4] @ wr.T
    a, b = TRAIN_GAIN
    detail = torch.cat((h, h[3:4] * a, h[3:4] * b))
    base = x[4:] @ wb.T + bias
    z = base[1] - base[0]
    near = torch.stack(
        (
            base[0],
            base[0] + 0.125 * z,
            base[0] + 0.25 * z,
            base[0] + 0.375 * z,
            base[0] + 0.375 * z,
            base[1],
        )
    )
    return m.interleave(torch.cat((detail + near, base[2:]))), detail


def matrix(gains):
    a, b = gains
    require(0 <= b <= a <= LIMIT, "unordered SBR gains")
    route = np.eye(11)
    for i in range(4):
        route[i, 4:6] = (1 - i / 8, i / 8)
    route[4, 3:6] = [a, 0.625, 0.375]
    route[5, 3] = b
    return route


def features(g, w, uv):
    return np.stack(
        [m.sample(f, uv) @ (w[:, :4] if i < 4 else w[:, 4:8]).T for i, f in enumerate(m.split(g, L))]
    )


def values(x, bias, gains):
    return np.einsum("ij,jsc->isc", matrix(gains), x) + bias


def calibrate(x, bias, t4, t5):
    """Constrained least squares on physical references, followed by FP16 rounding."""
    h = x[3]
    energy = (h * h).sum()
    if energy < 1e-16:
        return (0.0, 0.0)
    a = (h * (t4 - bias - 0.625 * x[4] - 0.375 * x[5])).sum() / energy
    b = (h * (t5 - bias - x[5])).sum() / energy
    if b > a:
        a = b = 0.5 * (a + b)
    return tuple(map(float, np.clip([a, b], 0, LIMIT).astype("<f2")))


def decode(blob):
    require(len(blob) == SIZE, "SBR size")
    g, w = c.from_payload(blob[:-4], L)
    gains = tuple(map(float, np.frombuffer(blob[-4:], "<f2")))
    matrix(gains)
    return g, w, gains


def endpoints(blob, uv):
    g, w, gains = decode(blob)
    return values(features(g, w, uv), w[:, 8], gains)


def _tables(n, uv, color):
    xy = uv.astype(float) * n - 0.5
    base = np.floor(xy).astype(int)
    t = xy - base
    owner = np.full(len(uv), -1, int)
    taps = []
    for dx, dy in ((0, 0), (1, 0), (0, 1), (1, 1)):
        x, y = ((base + [dx, dy]) % n).T
        weight = (t[:, 0] if dx else 1 - t[:, 0]) * (t[:, 1] if dy else 1 - t[:, 1])
        active = (x // 4 % 2 + 2 * (y // 4 % 2) == color) & (weight > 0)
        b = (y // 4) * (n // 4) + x // 4
        require(((owner[active] < 0) | (owner[active] == b[active])).all(), "color collision")
        owner[active] = b[active]
        taps.append((active, x, y, weight))
    return owner, taps


def pick(i, loc, raw, delta, route, uv, targets, scales, guard):
    """One four-color coordinate sweep. Slot 0 is always the incumbent block."""
    n = L.dims[i]
    initial = loc.copy()
    for color in (0, 3, 1, 2):
        owner, taps = _tables(n, uv, color)
        mask = owner >= 0
        ids = owner[mask]
        dv = np.zeros((len(uv), delta.shape[0], 9))
        for active, x, y, weight in taps:
            dv[active] += delta[:, y[active], x[active]].transpose(1, 0, 2) * weight[active, None, None]
        change = dv[mask]
        current = loc[ids]
        change -= change[np.arange(len(ids)), current][:, None]
        change = np.concatenate([np.zeros_like(change[:, :1]), change], axis=1)
        cost = np.zeros((len(loc), change.shape[1]))
        valid = np.ones_like(cost, bool)
        for j, truth in enumerate(targets):
            coeff = route[j, i]
            if coeff == 0:
                continue
            e = (m.post(raw[j, mask, None] + coeff * change) - truth[mask, None]) ** 2
            sq = e.sum(-1)

            def reduce_blocks(z):
                return np.stack([np.bincount(ids, u, minlength=len(loc)) for u in z.T], 1)

            err = reduce_blocks(sq)
            cost += err * scales[j]
            if j in guard:
                valid &= err <= err[:, :1] + 1e-15
                if j in (6, 10):
                    normal = reduce_blocks(e[:, :, 3:6].sum(2))
                    valid &= normal <= normal[:, :1] + 1e-15
        cost[~valid] = np.inf
        ans = cost.argmin(1)
        take = ans[ids]
        update = change[np.arange(len(ids)), take]
        raw[:, mask] += route[:, i, None, None] * update
        loc[ids] = np.where(take, take - 1, current)
    return int(np.sum(loc != initial))


def simple(g, w):
    return b"".join(c.compress(c.u8(x)) for x in m.split(g, L)) + w.astype("<f2").tobytes()


def build(g, w, phys, emit, smoke=False):
    """Two independent pools. Hold deployment gains fixed throughout all word comparisons."""
    tick = perf_counter()
    blob = simple(g, w)
    q, head = c.from_payload(blob, L)
    side = 16 if smoke else 128
    uv = m.points(side, CAL_SEED)
    cal = features(q, head, uv)
    gains = calibrate(cal, head[:, 8], *(m.encode(m.sample(phys[i], uv)) for i in (4, 5)))
    old = blob + np.asarray(gains, "<f2").tobytes()
    result = dict(raw=blob + np.asarray(TRAIN_GAIN, "<f2").tobytes(), cal=old)
    uv = m.points(side, PICK_SEED)
    targets = m.encode(c.interpolate(c.reference(phys, uv), np.arange(13) / 2))
    route = c.interpolate(matrix(gains)[:, :, None], np.arange(13) / 2)[:, :, 0]

    def readback(obj):
        return c.interpolate(endpoints(obj, uv), np.arange(13) / 2)

    original = readback(old)
    scales = 1 / np.maximum(((m.post(original) - targets) ** 2).sum((1, 2)), 1e-12)

    def loss(raw):
        return float(scales @ ((m.post(raw) - targets) ** 2).sum((1, 2)))

    banks, changes, offsets = {}, {}, {}
    for i in (3, 5):
        x = m.split(g, L)[i]
        n = L.dims[i]
        b = codec3.block_bank(c.u8(x), 5)
        a, z = sum(L.sizes[:i]), sum(L.sizes[: i + 1])
        require(b[0].tobytes() == blob[a:z], "F3/F5 anchor mismatch")
        fields = np.stack([c.decompress(t.tobytes(), n).astype(float) for t in b])
        changes[i] = (fields - fields[:1]) @ (head[:, :4] if i == 3 else head[:, 4:8]).T / 256
        banks[i], offsets[i] = b, (a, z)

    def collect(loc):
        obj = old
        for i, v in loc.items():
            a, z = offsets[i]
            obj = obj[:a] + banks[i][v, np.arange(len(v))].tobytes() + obj[z:]
        return obj

    def zeros():
        return {i: np.zeros(b.shape[1], dtype=int) for i, b in banks.items()}

    stats = {}
    separate = {}
    for label, order in (
        ("f3", (3, 3)),
        ("f5", (5, 5)),
        ("joint", ORDER),
        ("guard", ORDER),
        ("guard56", ORDER),
    ):
        emit("SBR-P F3/F5 " + label)
        protect = {"guard": (6, 7), "guard56": (6, 7, 10, 11)}.get(label, ())
        raw = original.copy()
        loc = zeros()
        visits = []
        for i in order:
            visits.append(pick(i, loc[i], raw, changes[i], route, uv, targets, scales, protect))
        obj = collect(loc)
        exact = readback(obj)
        require(
            np.max(abs(raw - exact)) < 1e-10 and loss(exact) <= loss(original) + 1e-7,
            "SBR search readback",
        )
        if len(set(order)) == 1:
            separate[i] = loc[i]
        guards = []
        for j in protect:
            for mask in ([slice(None), slice(3, 6)] if j in (6, 10) else [slice(None)]):
                a, b = [
                    float(((m.post(v[j]) - targets[j])[:, mask] ** 2).sum()) for v in (original, exact)
                ]
                require(b <= a + 1e-8, "SBR protected loss")
                guards.append([j / 2, "all" if mask.start is None else "normal", a, b])
        result[label] = obj
        stats[label] = dict(steps=visits, loss=loss(exact), guards=guards)
    result["independent"] = collect(separate)
    stats["independent"] = dict(loss=loss(readback(result["independent"])))
    log = dict(
        seconds=perf_counter() - tick,
        gains=list(gains),
        scores=stats,
        initial=loss(original),
        side=side,
    )
    return result, log
