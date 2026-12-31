"""FBR-005. Filters operate on the unmodified features at identical UVs (AF1)."""

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
PC = HERE.parent
sys.path[:0] = [str(PC / d) for d in ("fbr004", "fbr003")]
import plan3 as p
from plan3 import m, c, L, np, torch, require, SHA, signature, read, put, atomic

ARMS = ("pure", "ramp05")
SEED = 1701
BASE = "c4862b597c379f7538fe90a54a9790a149482db3"
BRANCH = "codex/fbr-005-pure-ramp-5060ti"


def weights():
    # The FBR-004 post-warm objective, same scaling for every phase and both arms.
    v = np.empty(21)
    v[::2], v[1::2] = 0.4 / 11, 0.4 / 10
    v[0] += 0.2
    v[12] += 0.1
    return v


def width(arm):
    require(arm in ARMS, "unknown decoder")
    return 4 if arm == "pure" else 8


def coefficients(arm, lods):
    """[request, input channel, physical level]. Channel j uses feature j % 4."""
    lam = np.asarray(lods, dtype=np.float64)
    require(lam.ndim == 1 and ((lam >= 0) & (lam <= 10)).all(), "LOD outside 0..10")
    levels = np.arange(11)

    def read_at(x):
        return np.maximum(1.0 - np.abs(x[:, None] - levels), 0.0)

    if width(arm) == 4:
        return np.repeat(read_at(lam)[:, None, :], 4, axis=1)
    low = read_at(np.maximum(lam, np.clip(lam + 1, 4, 6)))
    a = np.clip((lam - 1) * 0.5, 0, 1)[:, None]
    d = np.clip(6 - lam, 0, 1)[:, None]
    high = d * (read_at(np.minimum(lam, 5)) - a * low)
    return np.repeat(np.stack((high, low), axis=1), 4, axis=1)


def forward5(z, w, arm):
    """Torch training kernel, unnormalized endpoints [11,batch,9]. No LOD dispatch."""
    if arm == "pure":
        return z @ w[:, :4].T + w[:, 4]
    require(arm == "ramp05", "bad arm")
    # F4 for 0..3, F5 at 4, F6 at 5 and 6. Reuse each base projection.
    b = z[4:] @ w[:, 4:8].T + w[:, 8]
    low = torch.cat((b[:1].expand(4, -1, -1), b[1:3]))
    high = torch.cat((z[:2], z[2:3] - 0.5 * z[4:5], z[3:6] - z[4:7]))
    return torch.cat((high @ w[:, :4].T + low, b[2:]))


def endpoints5(grid, head, uv, arm):
    """Independent FP64 evaluator. Decode before clipping or normal normalization."""
    require(head.shape == (9, width(arm) + 1), "bad affine layout")
    z = np.stack([m.sample(g, uv) for g in m.split(grid, L)])
    if arm == "pure":
        return z @ head[:, :4].T + head[:, 4]
    out = []
    for i in range(11):
        low = z[max(i, min(max(i + 1, 4), 6))]
        high = z[i] - min(1, max(0, (i - 1) * 0.5)) * low if i <= 5 else 0 * low
        out.append(high @ head[:, :4].T + low @ head[:, 4:8].T + head[:, 8])
    return np.stack(out)


def unpack5(blob, arm):
    """Standard BC7 levels followed by the row-major, bias-last half precision head."""
    cols = width(arm) + 1
    require(len(blob) == L.chain + 18 * cols, "deployment length")
    ends = np.cumsum((0, *L.sizes))
    require(np.all(np.frombuffer(blob[:L.chain], "u1")[::16] != 0), "reserved BC7 mode")
    g = c.unpack([blob[a:b] for a, b in zip(ends, ends[1:])], L)
    w = np.frombuffer(blob[L.chain:], "<f2").reshape(9, cols).astype(float)
    require(np.isfinite(w).all(), "non-finite deployment head")
    return g, w
