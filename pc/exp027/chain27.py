"""Build deployable posterior bridges and expand them only when loading a shader."""
import numpy as np
import rank_edges as edges
from rank_edges import require


def parts(h, i, rank):
    q = h[i+1] - h[i]
    u, sv, vt = np.linalg.svd(q[:, :8], full_matrices=False)
    # Split scale between factors before FP16 storage.
    s = np.sqrt(sv[:rank])
    a, b = vt[:rank]*s[:, None], u[:, :rank]*s
    require(np.max(abs(b@a-q[:, :8])) < 1.e-5, 'bridge is not low rank')
    return a, b, q[:, 8]


def encode(h, r):
    require(r in (2, 3), 'middle rank')
    chunks = [h[0], h[1], h[5]]
    for i in (1, 2, 3):
        chunks.extend(parts(h, i, r if i == 2 else 2))
    blob = np.concatenate([a.ravel() for a in chunks]).astype('<f2')
    require(np.isfinite(blob).all() and blob.size == 372+17*(r-2), 'bad Chain head')
    return blob.tobytes()


def restore(blob, r):
    v = np.frombuffer(blob, '<f2').astype('f4')
    require(len(v) == 372+17*(r-2) and np.isfinite(v).all(), 'bad Chain bytes')
    h = np.zeros((6, 9, 9), 'f4')
    h[[0, 1, 5]] = v[:243].reshape(3, 9, 9)
    factors = []
    pos = 243
    for i in (1, 2, 3):
        k = r if i == 2 else 2
        a = v[pos:pos+8*k].reshape(k, 8)
        b = v[pos+8*k:pos+17*k].reshape(9, k)
        c = v[pos+17*k:pos+17*k+9]
        pos += 17*k+9
        factors.append((a, b, c))
        # Keep one canonical endpoint on BOTH sides of every shared boundary.
        d = sum(b[:, j:j+1]*a[j] for j in range(k))
        h[i+1] = h[i] + np.column_stack((d, c))
    require(pos == v.size, 'unused weights')
    return h, factors


def pack(h, factors):
    """Central interval i consumes [Fi,F(i-1)] and [Fi,F(i+1)]."""
    chunks = []
    for i, e in enumerate(h):
        w = e[:, :8]
        if i in (1, 3):
            w = np.roll(w, 4, axis=1)
        chunks += [w.ravel(), np.pad(e[:, 8], (0, 3))]
    for i, (a, b, c) in enumerate(factors, 1):
        if i % 2:
            a = np.roll(a, 4, axis=1)
        chunks += [a.ravel(), np.pad(np.column_stack((b, c)), ((0, 0), (0, 3-len(a)))).ravel()]
    return np.concatenate(chunks).astype('<f4')


def project(h, G, rank):
    candidate, _, _ = edges.approx(h, 2, rank, 'fit_both', G)
    blob = encode(candidate, rank)
    restored, factors = restore(blob, rank)
    return blob, restored, pack(restored, factors)


def reorder(v):
    """Unmodified XR2 model, expanded V2 weights, no rank approximation."""
    p = v.copy().reshape(-1, 4)
    for start, n in ((21, 18), (63, 18), (126, 4), (139, 4)):
        w = p[start:start+n]
        w[:] = w.reshape(-1, 2, 4)[:, ::-1].copy().reshape(n, 4)
    return p.ravel()
