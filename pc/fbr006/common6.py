"""FBR-006: 1-fetch, 0-branch single-chain architectures (linear, quadratic, residual MLP, LOD affine)."""

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
PC = HERE.parent
sys.path[:0] = [str(PC / d) for d in ("fbr005", "fbr004", "fbr003")]
import plan3 as p
from plan3 import L, SHA, atomic, c, m, np, put, read, require, signature, torch

ARMS = ("pure", "pure_quad", "pure_res4", "pure_lod")
PILOT5 = ("slot23", "crest", "column", "floor", "slot01")
SEED = 1701
BASE = "dbcd62c10ad5e9b49fd58ac3ada9ca72d11c2cb7"
BRANCH = "fbr-006-pure-nl"

# Exact flat parameter counts (stored as FP16 after the 1,398,128 B BC7 chain).
HEAD_PARAMS = {
    "pure": 45,       # W(9x4) + b(9) -> 90 B FP16, 192 B FP32 UBO
    "pure_quad": 81,  # W1(9x4) + W2(9x4) + b(9) -> 162 B FP16, 336 B FP32 UBO
    "pure_res4": 101, # W(9x4) + V(9x4) + U(4x4) + c(4) + b(9) -> 202 B FP16, 416 B FP32 UBO
    "pure_lod": 90,   # W0(9x4) + b0(9) + W1(9x4) + b1(9) -> 180 B FP16, 384 B FP32 UBO
}

UBO_BYTES = {
    "pure": 192,      # 12 vec4: W[9] + b[3]
    "pure_quad": 336, # 21 vec4: W1[9] + W2[9] + b[3]
    "pure_res4": 416, # 26 vec4: W[9] + V[9] + U[4] + c[1] + b[3]
    "pure_lod": 384,  # 24 vec4: W0[9] + b0[3] + W1[9] + b1[3]
}

TRAIN_LODS = np.arange(21, dtype=np.float32) / 2.0
EVAL_LODS = np.arange(81, dtype=np.float64) / 8.0


def weights():
    """FBR-004/005 objective weights over 21 LODs (11 integer + 10 half)."""
    v = np.empty(21, dtype=np.float64)
    v[::2], v[1::2] = 0.4 / 11, 0.4 / 10
    v[0] += 0.2
    v[12] += 0.1
    return v


def head_size(arm):
    require(arm in ARMS, f"unknown FBR-006 arm: {arm}")
    return HEAD_PARAMS[arm]


def head_bytes(arm):
    return 2 * head_size(arm)


def split_head_torch(head, arm):
    """Unpack flat 1D head tensor into named weight/bias views without copies."""
    require(head.ndim == 1 and head.numel() == head_size(arm), f"bad {arm} head shape")
    if arm == "pure":
        return head[:36].view(9, 4), head[36:45]
    if arm == "pure_quad":
        return head[:36].view(9, 4), head[36:72].view(9, 4), head[72:81]
    if arm == "pure_res4":
        return (
            head[:36].view(9, 4),
            head[36:72].view(9, 4),
            head[72:88].view(4, 4),
            head[88:92],
            head[92:101],
        )
    return (
        head[:36].view(9, 4),
        head[36:45],
        head[45:81].view(9, 4),
        head[81:90],
    )


def split_head_np(head, arm):
    """Unpack flat 1D numpy head into FP64 views."""
    h = np.asarray(head, dtype=np.float64).reshape(-1)
    require(h.size == head_size(arm), f"bad {arm} head shape")
    if arm == "pure":
        return h[:36].reshape(9, 4), h[36:45]
    if arm == "pure_quad":
        return h[:36].reshape(9, 4), h[36:72].reshape(9, 4), h[72:81]
    if arm == "pure_res4":
        return (
            h[:36].reshape(9, 4),
            h[36:72].reshape(9, 4),
            h[72:88].reshape(4, 4),
            h[88:92],
            h[92:101],
        )
    return (
        h[:36].reshape(9, 4),
        h[36:45],
        h[45:81].reshape(9, 4),
        h[81:90],
    )


def decode_torch(z, head, arm, lods=None):
    """Apply 1-fetch decoder AFTER hardware feature-space trilinear interpolation.

    z: [..., 4]. For pure_lod, lods must broadcast to z.shape[:-1] (or be a float/1D tensor).
    Returns unnormalized 9-channel output [..., 9].
    """
    if arm == "pure":
        w, b = split_head_torch(head, arm)
        return z @ w.T + b
    if arm == "pure_quad":
        w1, w2, b = split_head_torch(head, arm)
        return z @ w1.T + (z * z) @ w2.T + b
    if arm == "pure_res4":
        w, v, u, c_bias, b = split_head_torch(head, arm)
        h = torch.relu(z @ u.T + c_bias)
        return z @ w.T + h @ v.T + b
    require(lods is not None, "pure_lod requires lods")
    w0, b0, w1, b1 = split_head_torch(head, arm)
    t = torch.as_tensor(lods, device=z.device, dtype=z.dtype).clamp(0.0, 6.0) / 6.0
    while t.ndim < z.ndim:
        t = t.unsqueeze(-1)
    y0 = z @ w0.T + b0
    y1 = z @ w1.T + b1
    return y0 + t * (y1 - y0)


def decode_np(z, head, arm, lods=None):
    """Independent FP64 evaluator matching exact GPU execution order (trilinear -> decode)."""
    x = np.asarray(z, dtype=np.float64)
    if arm == "pure":
        w, b = split_head_np(head, arm)
        return x @ w.T + b
    if arm == "pure_quad":
        w1, w2, b = split_head_np(head, arm)
        return x @ w1.T + (x * x) @ w2.T + b
    if arm == "pure_res4":
        w, v, u, c_bias, b = split_head_np(head, arm)
        h = np.maximum(x @ u.T + c_bias, 0.0)
        return x @ w.T + h @ v.T + b
    require(lods is not None, "pure_lod requires lods")
    w0, b0, w1, b1 = split_head_np(head, arm)
    t = np.clip(np.asarray(lods, dtype=np.float64) / 6.0, 0.0, 1.0)
    while t.ndim < x.ndim:
        t = t[..., None]
    y0 = x @ w0.T + b0
    y1 = x @ w1.T + b1
    return y0 + t * (y1 - y0)


def forward6(z11, head, arm, train_lods=None):
    """Training kernel: trilinearly interleave features [11, B, 4] -> [21, B, 4], then decode."""
    z21 = m.interleave(z11)
    if arm == "pure_lod":
        if train_lods is None:
            train_lods = torch.arange(21, device=z11.device, dtype=z11.dtype).mul_(0.5)[:, None]
        return decode_torch(z21, head, arm, train_lods)
    return decode_torch(z21, head, arm)


def trilinear_features_np(grid, uv, layout=None):
    """Sample all 11 physical mips at uv in FP64 -> [11, N, 4]."""
    lay = L if layout is None else layout
    return np.stack([m.sample(g, uv) for g in m.split(grid, lay)])


def eval_at_lods_np(grid, head, uv, arm, lods=EVAL_LODS, layout=None):
    """Exact hardware-order FP64 prediction at arbitrary continuous lods -> [len(lods), N, 9]."""
    z11 = trilinear_features_np(grid, uv, layout)
    lam = np.asarray(lods, dtype=np.float64)
    lo = np.floor(lam).astype(np.int64).clip(0, 10)
    hi = np.minimum(lo + 1, 10)
    frac = (lam - lo)[:, None, None]
    z_lod = (1.0 - frac) * z11[lo] + frac * z11[hi]
    return decode_np(z_lod, head, arm, lam[:, None])


def jacobian_metric_root(layer_z, head, arm, lod):
    """4x4 matrix R such that R.T @ R = E[J(z)^T D J(z)], with 2x weight on normals (ch 3..5).

    Used by plane4.planes() to generate metric-aware BC7 dual-plane proposals for every arm.
    """
    d_sqrt = np.array([1.0, 1.0, 1.0, np.sqrt(2.0), np.sqrt(2.0), np.sqrt(2.0), 1.0, 1.0, 1.0])
    pts = np.asarray(layer_z, dtype=np.float64).reshape(-1, 4)
    if len(pts) > 16384:
        step = max(1, len(pts) // 16384)
        pts = pts[::step]
    if arm == "pure":
        w, _ = split_head_np(head, arm)
        dw = d_sqrt[:, None] * w
        metric = dw.T @ dw
    elif arm == "pure_lod":
        w0, _, w1, _ = split_head_np(head, arm)
        t = float(np.clip(lod / 6.0, 0.0, 1.0))
        dw = d_sqrt[:, None] * ((1.0 - t) * w0 + t * w1)
        metric = dw.T @ dw
    elif arm == "pure_quad":
        w1, w2, _ = split_head_np(head, arm)
        dw1 = d_sqrt[:, None] * w1
        dw2 = d_sqrt[:, None] * (2.0 * w2)
        # J(z) = W1 + 2 W2 diag(z); E[J^T D J] computed in closed form from E[z] and E[z z^T].
        mu = pts.mean(0)
        sec = (pts.T @ pts) / len(pts)
        a = dw1.T @ dw1
        b = dw1.T @ dw2
        c_mat = dw2.T @ dw2
        metric = a + b * mu[None, :] + (b * mu[None, :]).T + c_mat * sec
    else:
        w, v, u, c_bias, _ = split_head_np(head, arm)
        dw = d_sqrt[:, None] * w
        dv = d_sqrt[:, None] * v
        active = (pts @ u.T + c_bias) > 0.0
        # Exact sample average of J(z)^T D J(z) over ReLU activation patterns.
        p_act = active.mean(0)
        p_pair = (active.astype(np.float64).T @ active.astype(np.float64)) / len(pts)
        a = dw.T @ dw
        bv = (dw.T @ dv) * p_act[None, :] @ u
        vv = (dv.T @ dv) * p_pair
        metric = a + bv + bv.T + u.T @ vv @ u
    metric = 0.5 * (metric + metric.T)
    vals, vecs = np.linalg.eigh(metric)
    floor = max(1e-10, float(vals.max()) * 1e-8)
    root = np.sqrt(np.maximum(vals, floor))[:, None] * vecs.T
    return root


def pack6(bc7_chain, head, arm, layout=None):
    """Standard BC7 chain followed by little-endian FP16 head vector."""
    lay = L if layout is None else layout
    require(len(bc7_chain) == lay.chain, "BC7 chain length mismatch")
    half = np.asarray(head, dtype="<f2").reshape(-1)
    require(half.size == head_size(arm) and np.isfinite(half).all(), "invalid FP16 head")
    return bc7_chain + half.tobytes()


def unpack6(blob, arm, layout=None):
    """Unpack standard BC7 chain + FP16 head; verifies no reserved BC7 mode 0 blocks."""
    lay = L if layout is None else layout
    nbytes = head_bytes(arm)
    require(len(blob) == lay.chain + nbytes, "FBR-006 deployment length")
    ends = np.cumsum((0, *lay.sizes))
    require(np.all(np.frombuffer(blob[:lay.chain], "u1")[::16] != 0), "reserved BC7 mode")
    grid = c.unpack([blob[a:b] for a, b in zip(ends, ends[1:])], lay)
    head = np.frombuffer(blob[lay.chain:], "<f2").astype(np.float64)
    require(np.isfinite(head).all(), "non-finite deployment head")
    return grid, head


def pack_ubo(blob, arm, layout=None):
    """Pack FP16 disk head into std140 FP32 vec4 UBO for Godot Vulkan shaders."""
    lay = L if layout is None else layout
    require(len(blob) == lay.chain + head_bytes(arm), "wrong FBR-006 payload")
    h = np.frombuffer(blob[lay.chain:], "<f2").astype("<f4")
    require(np.isfinite(h).all(), "non-finite UBO")
    if arm == "pure":
        out = h[:36].tobytes() + np.pad(h[36:45], (0, 3)).tobytes()
    elif arm == "pure_quad":
        out = h[:72].tobytes() + np.pad(h[72:81], (0, 3)).tobytes()
    elif arm == "pure_res4":
        out = h[:92].tobytes() + np.pad(h[92:101], (0, 3)).tobytes()
    else:
        out = (
            h[:36].tobytes()
            + np.pad(h[36:45], (0, 3)).tobytes()
            + h[45:81].tobytes()
            + np.pad(h[81:90], (0, 3)).tobytes()
        )
    require(len(out) == UBO_BYTES[arm], "UBO size mismatch")
    return out


def shader_core(arm):
    """Drop-in GLSL read_head() for Godot Vulkan (1 textureLod, 0 branches)."""
    require(arm in ARMS, f"unknown arm: {arm}")
    if arm == "pure":
        body = """    vec4 z = (textureLod(atlas, p, l) - 0.5) * (255.0 / 256.0);
    for (int j = 0; j < 9; j++) {
        y[j] = dot(weights[j], z) + weights[9 + j / 4][j % 4];
    }"""
    elif arm == "pure_quad":
        body = """    vec4 z = (textureLod(atlas, p, l) - 0.5) * (255.0 / 256.0);
    vec4 z2 = z * z;
    for (int j = 0; j < 9; j++) {
        y[j] = dot(weights[j], z) + dot(weights[9 + j], z2) + weights[18 + j / 4][j % 4];
    }"""
    elif arm == "pure_res4":
        body = """    vec4 z = (textureLod(atlas, p, l) - 0.5) * (255.0 / 256.0);
    vec4 h = max(vec4(
        dot(weights[18], z), dot(weights[19], z), dot(weights[20], z), dot(weights[21], z)
    ) + weights[22], vec4(0.0));
    for (int j = 0; j < 9; j++) {
        y[j] = dot(weights[j], z) + dot(weights[9 + j], h) + weights[23 + j / 4][j % 4];
    }"""
    else:
        body = """    vec4 z = (textureLod(atlas, p, l) - 0.5) * (255.0 / 256.0);
    float t = clamp(l * (1.0 / 6.0), 0.0, 1.0);
    for (int j = 0; j < 9; j++) {
        float y0 = dot(weights[j], z) + weights[9 + j / 4][j % 4];
        float y1 = dot(weights[12 + j], z) + weights[21 + j / 4][j % 4];
        y[j] = mix(y0, y1, t);
    }"""
    return f"""// uniform vec4 weights[{UBO_BYTES[arm] // 16}];
void read_head(vec2 p, float lod, out vec3 a, out vec3 b, out vec3 c) {{
    float l = clamp(lod, 0.0, 10.0);
    float y[9];
{body}
    a = clamp(vec3(y[0], y[1], y[2]), 0.0, 1.0);
    vec3 n = 2.0 * clamp(vec3(y[3], y[4], y[5]), 0.0, 1.0) - 1.0;
    b = 0.5 + 0.5 * n / max(length(n), 0.000001);
    c = clamp(vec3(y[6], y[7], y[8]), 0.0, 1.0);
}}
"""
