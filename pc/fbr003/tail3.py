"""Exact chain DP on legal F7..10 BC7 words. F6 stays fixed, including the 6.5 edge."""

from plan3 import np, m, c, d, L, require, pool
import itertools as it


def unpack(buf, n):
    return (c.decompress(buf, n).astype("f8") - 127.5) / 256


def build(src, raw):
    bank = [[raw[0]]]
    for s, r in zip(src[1:], raw[1:]):
        n = len(s)
        a = np.pad(c.u8(s), ((0, 16 - n), (0, 16 - n), (0, 0)), mode="edge")
        streams = d.bank(a, c.compress(a))
        ids = [0, 1, 4, 5] if n == 8 else [0]
        words = [[d.block(b, i) for b in streams] for i in ids]
        sets = []
        for choices in words:
            seen = {}
            sets.append(seen)
            for w in choices:
                seen.setdefault(c.decompress(w, 4).tobytes(), w)
        states = [b"".join(t) for t in it.product(*[v.values() for v in sets])]
        assert states[0] == r
        bank.append(states)
    return bank


def costs(bank, uv, phys, wb, bias):
    gt = c.reference(phys, uv)

    def decode(i, blobs):
        return np.stack([m.sample(unpack(r, len(phys[i])), uv) @ wb.T + bias for r in blobs])

    def mse(y, target):
        return np.mean((m.post(y) - target) ** 2, axis=(-1, -2))

    # The level-6 image is fixed. The first edge accounts for LOD 6.5.
    unary, edge = [np.zeros(1)], [None]
    fixed = decode(0, bank[0])
    for i in range(1, 5):
        us, es = [], []
        ti = m.encode(gt[i])
        if i < 4:
            tm = m.encode((gt[i] + gt[i + 1]) / 2)
            right = decode(i + 1, bank[i + 1])
        for j in range(0, len(bank[i]), 48):
            y = decode(i, bank[i][j : j + 48])
            us.append(mse(y, ti) * (0.4 / 11))
            if i == 1:
                es6 = mse((fixed + y) / 2, m.encode((gt[0] + gt[1]) / 2)) * 0.04
                if j == 0:
                    edge[0] = np.zeros((1, len(bank[1])))
                edge[0][0, j : j + len(y)] = es6
            if i < 4:
                es.append(np.stack([mse((y + z) / 2, tm) * 0.04 for z in right], axis=1))
        unary.append(np.concatenate(us))
        if i < 4:
            edge.append(np.concatenate(es))
    return unary, edge


def choose_controls(bank, unary, edge):
    def score(path):
        return sum(unary[i][path[i]] for i in range(1, 5)) + sum(
            edge[i][path[i], path[i + 1]] for i in range(4)
        )

    def dp(lock10):
        value = unary[4].copy()
        if lock10:
            value[1:] = np.inf
        nxt = {}
        for i in (3, 2, 1, 0):
            costs = edge[i] + value
            nxt[i] = costs.argmin(1)
            value = unary[i] + costs.min(1)
        p = [0]
        for i in range(4):
            p.append(nxt[i][p[i]])
        assert abs(score(p) - value[0]) < 1e-12
        return p

    def greedy():
        path = [0] * 5
        for i in range(1, 5):
            index = {buf: k for k, buf in enumerate(bank[i])}
            assert len(index) == len(bank[i])
            for j in range(0, len(bank[i][0]), 16):
                before = bank[i][path[i]]
                blocks = list(dict.fromkeys(buf[j : j + 16] for buf in bank[i]))
                best, best_score = path[i], score(path)
                for word in blocks:
                    trial = before[:j] + word + before[j + 16 :]
                    path[i] = index[trial]
                    e = score(path)
                    if e < best_score - 1e-16:
                        best, best_score = path[i], e
                path[i] = best
        return path

    paths = {
        "F.D0": [0] * 5,
        "integer": [u.argmin() for u in unary],
        "greedy": greedy(),
        "DP": dp(False),
        "lock10": dp(True),
    }
    scores = {key: score(path) for key, path in paths.items()}
    assert scores["DP"] <= min(scores.values()) + 1e-12
    return paths, scores


def refine(g, blob, phys, smoke=False):
    raw = []
    offset = d.CUT
    for size in L.sizes[6:]:
        raw.append(blob[offset : offset + size])
        offset += size
    w = np.frombuffer(blob[L.chain :], "<f2").astype(float).reshape(9, 9)
    bank = build(m.split(g, L)[6:], raw)
    uv = pool("tail", smoke)
    unary, edge = costs(bank, uv, phys[6:], w[:, 4:8], w[:, 8])
    paths, values = choose_controls(bank, unary, edge)
    paths = {a: list(map(int, q)) for a, q in paths.items()}
    # At each integer level prohibit degradation in either MSE or normal p95.
    # Apply the mask BEFORE DP so the edge costs still match the selected neighbors.
    targets = m.encode(c.reference(phys[6:], uv))
    safe = [q.copy() for q in unary]
    eligible = []
    for i in range(1, 5):
        n = len(phys[6 + i])

        def p95(buf):
            out = m.post(m.sample(unpack(buf, n), uv) @ w[:, 4:8].T + w[:, 8])
            dot = np.sum(4 * (out[:, 3:6] - 0.5) * (targets[i, :, 3:6] - 0.5), axis=-1)
            return np.percentile(np.degrees(np.arccos(dot.clip(-1, 1))), 95)

        ref = p95(bank[i][0])
        for k, buf in enumerate(bank[i][1:], 1):
            if i == 4 or unary[i][k] > unary[i][0] or p95(buf) > ref:
                safe[i][k] = np.inf
        eligible.append(int(np.isfinite(safe[i]).sum()))
    value = safe[4]
    nxt = {}
    for i in range(3, -1, -1):
        costs_i = edge[i] + value
        nxt[i] = costs_i.argmin(1)
        value = safe[i] + costs_i.min(1)
    path = [0]
    for i in range(4):
        path.append(int(nxt[i][path[-1]]))
    require(
        path[-1] == 0 and value[0] <= values["F.D0"] + 1.0e-12, "tail guard changed F10 or worsened score"
    )
    paths["safe"] = path
    values["safe"] = float(value[0])
    out = {}
    for name, key in [("tail_open", "DP"), ("tail_lock", "lock10"), ("tail_safe", "safe")]:
        ans = b"".join(cases[k] for cases, k in zip(bank, paths[key]))
        out[name] = blob[: d.CUT] + ans + blob[L.chain :]
        require(out[name][: d.END] == blob[: d.END] and len(out[name]) == d.BYTES, "changed base")
    return out, dict(states=[len(z) for z in bank], eligible=eligible, paths=paths, scores=values)
