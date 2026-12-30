"""Offline, hard BC7 candidates for FBR-004. All words are little-endian UNORM."""

from plan3 import d, np, require
import texture2ddecoder as td

bc = d.bc
# Tensor product mass matrix of the wrapped bilinear basis within one block.
_T = (4 * np.eye(4) + np.eye(4, k=1) + np.eye(4, k=-1)) / 6
_H = np.kron(_T, _T)
PLANES = tuple((slot, mode, sel) for slot in range(4) for mode, sel in ((4, 0), (4, 1), (5, 0)))


def decode(words):
    """Read independent complete 128-bit blocks, arbitrary leading dimensions."""
    require(words.dtype == np.uint8 and words.shape[-1] == 16 and words.size > 0, "BC7 words")
    rgba = td.decode_bc7(words.tobytes(), 4, words.size // 4)
    return np.frombuffer(rgba, "u1").reshape(*words.shape[:-1], 16, 4)[..., [2, 1, 0, 3]]


def _bits(v, width):
    return ((np.asarray(v, dtype=np.int64)[..., None] >> np.arange(width)) & 1).astype("u1")


def _fields(bits, mode):
    """Positions and widths relative to each block, short at anchor texels."""
    count, part, rgb, alpha, pp, f, s = bc.LAYOUT[mode]
    first, widths, index = bc.layout(mode)
    groups, anchors = bc.partition_table(mode)
    label = bc.read(bits, mode + 1, part)
    flags = anchors[label]
    width = np.stack([f - flags, s - flags if s else np.zeros_like(flags)], 1)
    offset = index + np.cumsum(width.reshape(len(bits), -1), 1).reshape(width.shape) - width
    require(np.all(offset[:, -1, -1] + width[:, -1, -1] == 128), "BC7 index span")
    code = np.zeros_like(width)
    for k in range(max(f, s)):
        b, plane, texel = np.where(width > k)
        code[b, plane, texel] |= bits[b, offset[b, plane, texel] + k].astype(int) << k
    return code, width, offset, groups[label]


def indices(words, full=False):
    """Bank of simultaneous per-texel proposals. High nibble is the second stream.

    Slot zero is the current word. Invalid slots map to the current legal pair.
    The returned counts exclude duplicate/invalid slots. Search evaluates each
    texel separately, so proposals at other texels never enter its score.
    """
    bits = bc.bits_of(words.tobytes())
    modes = bc.modes(bits)
    size = 33 if full else 9
    proposal = np.empty((len(bits), size, 16), "u1")
    legal = np.empty((len(bits), 16), "u1")
    first = np.empty_like(legal)
    second = np.empty_like(legal)
    # Use one chunk of bits at a time. No B x K x 128 bank survives this call.
    result = np.empty((len(bits), 16, size, 4), "u1")
    for mode in np.unique(modes):
        mode = int(mode)
        take = np.flatnonzero(modes == mode)
        a = bits[take]
        q, width, offset, _ = _fields(a, mode)
        n, m = (1 << width[:, 0]), (1 << width[:, 1])
        old = q[:, 0] + (q[:, 1] << 4)
        first[take], second[take] = q[:, 0], q[:, 1]
        k = np.arange(size)[None, :, None]
        if full:
            # Enumerate the Cartesian product exactly once, plus a tie-winning old slot.
            u, v = (k - 1) % n[:, None], (k - 1) // n[:, None]
            legal[take] = n * m
        else:
            dz = np.array([0, -1, 1])
            u = q[:, 0, None] + dz[k % 3]
            v = q[:, 1, None] + dz[k // 3]
        ok = (u >= 0) & (u < n[:, None]) & (v >= 0) & (v < m[:, None])
        if not full:
            legal[take] = ok.sum(1)
        p = np.where(ok, u + v * 16, old[:, None]).astype("u1")
        proposal[take] = p
        raw = np.broadcast_to(a[:, None], (len(a), size, 128)).copy()
        for plane, w in enumerate(bc.LAYOUT[mode][-2:]):
            for j in range(w):
                b, t = np.where(width[:, plane] > j)
                raw[b, :, offset[b, plane, t] + j] = (p[b, :, t] >> (4 * plane + j)) & 1
        encoded = np.packbits(raw, -1, bitorder="little")
        require(np.array_equal(encoded[:, 0], words[take]), "index slot zero")
        result[take] = decode(encoded).swapaxes(1, 2)
    require(np.array_equal(proposal[:, 0], first + 16 * second), "index origin")
    return result, proposal.swapaxes(1, 2), legal


def write_indices(words, picked):
    """Repack the two selected fields independently, including short anchors."""
    bits = bc.bits_of(words.tobytes())
    modes = bc.modes(bits)
    for mode in np.unique(modes):
        mode = int(mode)
        take = np.flatnonzero(modes == mode)
        _, width, offset, _ = _fields(bits[take], mode)
        for plane, w in enumerate(bc.LAYOUT[mode][-2:]):
            q = (picked[take] >> (plane * 4)) & 15
            require(np.all(q < (1 << width[:, plane])), "illegal index at BC7 anchor")
            for j in range(w):
                b, t = np.where(width[:, plane] > j)
                bits[take[b], offset[b, plane, t] + j] = (q[b, t] >> j) & 1
    return np.packbits(bits, 1, bitorder="little")


def same(words, x):
    """Refit each original line at fixed indices by ridge least squares.

    The intercept is the independently decoded current value. Solve for an
    endpoint correction in U8 space. Preserve partition, rotation, selector,
    all P bits and the entire index section, including implicit anchor bits.
    """
    bits = bc.bits_of(words.tobytes())
    modes = bc.modes(bits)
    error = x - decode(words).astype(float)
    for mode in np.unique(modes):
        mode = int(mode)
        take = np.flatnonzero(modes == mode)
        a = bits[take]
        subset, _, rgb, alpha, p, f, s = bc.LAYOUT[mode]
        start, widths, index = bc.layout(mode)
        code, _, _, group = _fields(a, mode)
        u = np.asarray(bc.WEIGHTS[f])[code[:, 0]] / 64.0
        v = np.asarray(bc.WEIGHTS[s])[code[:, 1]] / 64.0 if s else u
        # Map BC7 stored channels back to latent channels before computing residuals.
        residual = error[take].copy()
        if s:
            slot = (bc.read(a, mode + 1, 2) - 1) % 4
            row = np.arange(len(a))
            residual[row, :, 3], residual[row, :, slot] = residual[row, :, slot], residual[row, :, 3]
            if mode == 4:
                swap = a[:, 7] == 1
                u[swap], v[swap] = v[swap], u[swap]
        low = a[:, index - p : index] if p else np.zeros((len(a), 2 * subset), int)
        if p == subset:
            low = low.repeat(2, axis=1)
        pos = start
        for ch, width in enumerate((rgb, rgb, rgb, alpha)):
            if width == 0:
                continue
            w = v if ch == 3 else u
            for j in range(subset):
                h = np.stack([1 - w, w], -1) * (group == j)[..., None]
                ht = h.swapaxes(1, 2) @ _H
                cov = ht @ h + np.eye(2) * 1.0e-4
                rhs = ht @ residual[:, :, ch, None]
                change = np.linalg.solve(cov, rhs)[..., 0]
                q = np.stack([bc.read(a, pos + i * width, width) for i in range(2)], 1)
                prec = width + int(bool(p))
                lo = low[:, 2 * j : 2 * j + 2]
                z = (q * (2 if p else 1) + lo) << (8 - prec)
                new = (z | (z >> prec)) + change
                value = (new * ((1 << prec) - 1) / 255 - lo) / (2 if p else 1)
                q = np.rint(value).clip(0, (1 << width) - 1)
                bits[take, pos : pos + 2 * width] = _bits(q, width).reshape(len(a), -1)
                pos += 2 * width
        require(pos == index - p, "endpoint span")
    return np.packbits(bits, 1, bitorder="little")


def _line(x, metric):
    """RGB line in the Schur metric after eliminating the free scalar plane."""
    root = np.linalg.cholesky(metric[:3, :3] - np.outer(metric[:3, 3], metric[3, :3]) / metric[3, 3])
    u = x[..., :3]
    mu = u.mean(1, keepdims=True)
    du = (u - mu) @ root
    v = np.linalg.eigh(du.swapaxes(1, 2) @ du)[1][:, :, -1]
    t = (du * v[:, None]).sum(2)
    axis = v @ np.linalg.inv(root)
    z = mu + axis[:, None] * np.stack([t.min(1), t.max(1)], 1)[..., None]
    a = x[..., 3] + (u - mu - t[..., None] * axis[:, None]) @ metric[:3, 3] / metric[3, 3]
    return np.concatenate([z, np.stack([a.min(1), a.max(1)], 1)[..., None]], 2)


def _dual(x, metric, init, slot, mode, selector):
    """Fit a legal dual plane. Score every pair of quantized indices jointly."""
    rgb, alpha = bc.LAYOUT[mode][2:4]
    first, second = bc.LAYOUT[mode][-2:]
    c, a = (second, first) if selector else (first, second)
    ic, ia = np.divmod(np.arange(1 << (c + a)), 1 << a)
    w = np.stack([np.array(bc.WEIGHTS[c])[ic]] * 3 + [np.array(bc.WEIGHTS[a])[ia]], 1)
    prec = np.array([rgb] * 3 + [alpha])
    q = np.rint(init.clip(0, 255) * ((1 << prec) - 1) / 255).astype(int)
    ep = q << (8 - prec)
    ep |= ep >> prec
    pal = ((64 - w) * ep[:, 0, None] + w * ep[:, 1, None] + 32) >> 6
    pm = pal @ metric
    score = (pal * pm).sum(2)[:, None, :] - 2 * (x @ pm.swapaxes(1, 2))
    idx = score.argmin(2)
    seq = []
    for code, width, channels in ((ic[idx], c, slice(0, 3)), (ia[idx], a, slice(3, 4))):
        flip = code[:, 0] >= (1 << (width - 1))
        q[flip, :, channels] = q[flip, ::-1, channels]
        code[flip] = (1 << width) - 1 - code[flip]
        seq.append(_bits(code, width).reshape(len(x), -1)[:, np.arange(16 * width) != width - 1])
    if selector:
        seq.reverse()
    prefix = (1 << mode) | (((slot + 1) % 4) << (mode + 1)) | (selector << 7)
    fields = [
        np.tile(_bits(prefix, 8), (len(x), 1)),
        _bits(q[:, :, :3].swapaxes(1, 2), rgb).reshape(len(x), -1),
        _bits(q[:, :, 3], alpha).reshape(len(x), -1),
        *seq,
    ]
    word = np.packbits(np.concatenate(fields, 1), 1, bitorder="little")
    perm = np.arange(4)
    perm[slot], perm[3] = 3, slot
    require(
        np.array_equal(decode(word)[..., perm], pal[np.arange(len(x))[:, None], idx]),
        "dual-plane readback",
    )
    return word


def planes(x, wr):
    """Twelve proposals from four scalar channels and all mode 4/5 selectors."""
    metric = wr.T @ wr
    metric += np.eye(4) * max(1.0e-10, np.trace(metric) * 1.0e-8)
    words = []
    for slot in range(4):
        perm = np.arange(4)
        perm[slot], perm[3] = 3, slot
        u = x[..., perm]
        mat = metric[perm][:, perm]
        init = _line(u, mat)
        for mode, selector in ((4, 0), (4, 1), (5, 0)):
            words.append(_dual(u, mat, init, slot, mode, selector))
    return np.stack(words, 1)
