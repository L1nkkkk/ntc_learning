"""Fixed-endpoint index search for actual 4-7 BC7 payloads. Only indices can change."""

import numpy as np
from plan3 import d

bc = d.bc
import texture2ddecoder as td


def grid(b, n):
    return np.frombuffer(td.decode_bc7(b, n, n), np.uint8).reshape(n, n, 4)[..., [2, 1, 0, 3]].copy()


def blocks(x):
    n = len(x) // 4
    return x.reshape(n, 4, n, 4, -1).transpose(0, 2, 1, 3, 4).reshape(n * n, 16, -1)


def image(x):
    n = int(np.sqrt(len(x)))
    return x.reshape(n, n, 4, 4, -1).transpose(0, 2, 1, 3, 4).reshape(n * 4, n * 4, -1)


def blur(e):
    for ax in (0, 1):
        e = (np.roll(e, 1, ax) + np.roll(e, -1, ax) + 4 * e) / 6
    return e


def E(z, x, M):
    d = z - x
    return (d * (blur(d) @ M)).sum()


def argmin_idx(blob, x, M, passes=2):
    """x contains floating feature targets * 256 + 127.5. M is W_R.T @ W_R.
    The surrogate sums squared differences of bilinear reconstructions before postprocessing.
    Unhandled modes 0 to 3 remain unchanged.
    """
    n = len(x)
    assert x.shape == (n, n, 4) and n % 4 == 0 and len(blob) == n * n and passes > 0
    b = bc.bits_of(blob).copy()
    mode = bc.modes(b)
    u = grid(blob, n)
    base = u.copy()
    start = err = E(base, x, M)
    data = []
    for t in [4, 5, 6, 7]:
        ids = np.flatnonzero(mode == t)
        if not len(ids):
            continue
        a = b[ids]
        nb = len(ids)
        _, p, _, _, _, f, s = bc.LAYOUT[t]
        anchor = bc.partition_table(t)[1][bc.read(a, t + 1, p)]
        width = (np.array([f, s] if s else [f])[None, :, None] - anchor[:, None, :]).reshape(nb, -1)
        off = bc.layout(t)[2] + width.cumsum(1) - width
        assert np.all(off[:, -1] + width[:, -1] == 128)
        # Set every texel to the same candidate index pair. At each anchor,
        # omit the high bit as the specification requires. This repeats some entries.
        K = 2 ** (f + s)
        fields = []
        for g, r in enumerate([f, s] if s else [f]):
            for i in range(r):
                rows, slots = np.where(width[:, 16 * g : 16 * g + 16] > i)
                fields.append((rows, off[rows, 16 * g + slots] + i, g * f + i))
        opts = np.empty((nb, 16, K, 4), np.uint8)
        for k in range(K):
            q = a.copy()
            for rows, pos, shift in fields:
                q[rows, pos] = (k >> shift) & 1
            raw = np.packbits(q, axis=1, bitorder="little").tobytes()
            opts[:, :, k] = np.frombuffer(td.decode_bc7(raw, 4, nb * 4), np.uint8).reshape(nb, 16, 4)[
                ..., [2, 1, 0, 3]
            ]
        del fields
        data.append((ids, opts, width, off, f, s))
    gains = []
    # The separable mass matrix has diagonal 4/9. Texels of equal parity in
    # both axes have disjoint sampling support except at weight-zero boundaries.
    for _ in range(passes):
        for color in [0, 3, 1, 2]:
            y = blocks(u - 2.25 * blur(u - x))
            ub = blocks(u).copy()
            j = np.where(np.arange(16) % 2 + np.arange(16) // 4 % 2 * 2 == color)[0]
            for ids, pal, width, off, f, s in data:
                for ii in range(0, len(ids), 1024):
                    rows = np.arange(ii, min(ii + 1024, len(ids)))[:, None]
                    block = ids[rows]
                    options = pal[rows, j]
                    d = options - y[block, j, None, :]
                    costs = ((d @ M) * d).sum(-1)
                    z = costs.argmin(-1)
                    ub[block, j] = pal[rows, j, z]
                    for g, r in enumerate([f, s] if s else [f]):
                        for i in range(r):
                            valid = i < width[rows, 16 * g + j]
                            pos = off[rows, 16 * g + j] + i
                            b[np.broadcast_to(block, pos.shape)[valid], pos[valid]] = (
                                z[valid] >> (g * f + i)
                            ) & 1
            u = image(ub)
        encoded = np.packbits(b, axis=1, bitorder="little").tobytes()
        assert np.array_equal(grid(encoded, n), u)
        new = E(u, x, M)
        assert new <= err + max(1.0e-8, err * 1.0e-10)
        gains.append(round(float((1 - new / start) * 100), 3) if start > 0 else 0.0)
        err = new
    return encoded, gains, np.mean((base != u).any(-1))
