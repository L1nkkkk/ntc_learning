"""FBR-007: 1-fetch, 0-branch, mobile-FP16-friendly cascaded PBR decoders.

Supported decoder architectures (all strictly 1 texture fetch, 0 branches, hardware trilinear
interpolation in 4D latent space BEFORE nonlinear decoding):
- pure      : 4 -> 9 linear (45 FP16 params = 90 B, 12 vec4 UBO = 192 B)
- pure_res4 : 4 -> (4 ReLU) -> 9 residual MLP (101 FP16 params = 202 B, 26 vec4 UBO = 416 B)
- casc4     : Color-Conditioned Cascaded PBR decoder (121 FP16 params = 242 B, 31 vec4 UBO = 496 B)
              Stage 1: h1 = ReLU(U1 z + c1) [4] -> Albedo(3) + Normal(3) via W_an z + V_an h1 + b_an
              Stage 2: a_hat = clamp(Albedo, 0, 1); q = [a_hat, z.w]
                       hm = ReLU(Um q + cm) [4] -> ORM(3) via W_m z + V_m hm + b_m
- casc8     : Wide Mobile-FP16 Cascaded PBR decoder (165 FP16 params = 330 B, 42 vec4 UBO = 672 B)
              Stage 1: h1 = ReLU(U1 z + c1) [8] (two f16vec4) -> Albedo(3) + Normal(3)
              Stage 2: hm = ReLU(Um [a_hat, z.w] + cm) [4] -> ORM(3)
"""

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
PC = HERE.parent
sys.path[:0] = [str(PC / d) for d in ("fbr006", "fbr005", "fbr004", "fbr003")]
import plan3 as p
from plan3 import L, SHA, atomic, c, m, np, put, read, require, signature, torch

ARCHS = ("pure", "pure_res4", "casc4", "casc8", "gated_mix2", "gated_mix3")
DIAG5 = ("weave", "slot17", "slot23", "slot13", "floor")
PILOT5 = ("slot23", "crest", "column", "floor", "slot01")
SEED = 1701
BASE = "dbcd62c10ad5e9b49fd58ac3ada9ca72d11c2cb7"
BRANCH = "fbr-006-pure-nl"

# Exact flat parameter counts (stored as little-endian FP16 after the 1,398,128 B BC7 chain).
HEAD_PARAMS = {
    "pure": 45,        # W(36) + b(9)
    "pure_res4": 101,  # W(36) + V(36) + U(16) + c(4) + b(9)
    "casc4": 121,      # W(36) + V_an(24) + V_m(12) + U1(16) + c1(4) + Um(16) + cm(4) + b(9)
    "casc8": 165,      # W(36) + V_ana(24) + V_anb(24) + V_m(12) + U1a(16)+c1a(4) + U1b(16)+c1b(4) + Um(16)+cm(4) + b(9)
    "gated_mix2": 95,  # W0(36) + W1(36) + g1(4) + c1(1) + b0(9) + b1(9)
    "gated_mix3": 145, # W0(36) + W1(36) + W2(36) + g1(4) + g2(4) + c(2) + b0(9) + b1(9) + b2(9)
}

UBO_BYTES = {
    "pure": 192,       # 12 vec4: W[9] + b[3]
    "pure_res4": 416,  # 26 vec4: W[9] + V[9] + U[4] + c[1] + b[3]
    "casc4": 496,      # 31 vec4: W[9] + V_an[6] + V_m[3] + U1[4] + c1[1] + Um[4] + cm[1] + b[3]
    "casc8": 672,      # 42 vec4: W[9] + V_ana[6] + V_anb[6] + V_m[3] + U1a[4]+c1a[1] + U1b[4]+c1b[1] + Um[4]+cm[1] + b[3]
    "gated_mix2": 416, # 26 vec4: W0[9] + W1[9] + g1[1] + c1[1] + b0[3] + b1[3]
    "gated_mix3": 624, # 39 vec4: W0[9] + W1[9] + W2[9] + g1[1] + g2[1] + c[1] + b0[3] + b1[3] + b2[3]
}

TRAIN_LODS = np.arange(21, dtype=np.float32) / 2.0
EVAL_LODS = np.arange(81, dtype=np.float64) / 8.0


def weights():
    """FBR-004/005/006 objective weights over 21 LODs (11 integer + 10 half)."""
    v = np.empty(21, dtype=np.float64)
    v[::2], v[1::2] = 0.4 / 11, 0.4 / 10
    v[0] += 0.2
    v[12] += 0.1
    return v


def head_size(arch):
    require(arch in ARCHS, f"unknown FBR-007 arch: {arch}")
    return HEAD_PARAMS[arch]


def head_bytes(arch):
    return 2 * head_size(arch)


def split_head_torch(head, arch):
    """Unpack flat 1D head tensor into named weight/bias views without copies."""
    require(head.ndim == 1 and head.numel() == head_size(arch), f"bad {arch} head shape")
    if arch == "pure":
        return head[:36].view(9, 4), head[36:45]
    if arch == "pure_res4":
        return (
            head[:36].view(9, 4),
            head[36:72].view(9, 4),
            head[72:88].view(4, 4),
            head[88:92],
            head[92:101],
        )
    if arch == "casc4":
        return (
            head[0:36].view(9, 4),    # W (9x4)
            head[36:60].view(6, 4),   # V_an (6x4)
            head[60:72].view(3, 4),   # V_m (3x4)
            head[72:88].view(4, 4),   # U1 (4x4)
            head[88:92],              # c1 (4)
            head[92:108].view(4, 4),  # Um (4x4)
            head[108:112],            # cm (4)
            head[112:121],            # b (9)
        )
    if arch == "casc8":
        return (
            head[0:36].view(9, 4),     # W (9x4)
            head[36:60].view(6, 4),    # V_an_a (6x4)
            head[60:84].view(6, 4),    # V_an_b (6x4)
            head[84:96].view(3, 4),    # V_m (3x4)
            head[96:112].view(4, 4),   # U1a (4x4)
            head[112:116],             # c1a (4)
            head[116:132].view(4, 4),  # U1b (4x4)
            head[132:136],             # c1b (4)
            head[136:152].view(4, 4),  # Um (4x4)
            head[152:156],             # cm (4)
            head[156:165],             # b (9)
        )
    if arch == "gated_mix2":
        return (
            head[0:36].view(9, 4),     # W0 (9x4)
            head[36:72].view(9, 4),    # W1 (9x4)
            head[72:76],               # g1 (4)
            head[76:77],               # c1 (1)
            head[77:86],               # b0 (9)
            head[86:95],               # b1 (9)
        )
    return (
        head[0:36].view(9, 4),         # W0 (9x4)
        head[36:72].view(9, 4),        # W1 (9x4)
        head[72:108].view(9, 4),       # W2 (9x4)
        head[108:112],                 # g1 (4)
        head[112:116],                 # g2 (4)
        head[116:118],                 # c (2)
        head[118:127],                 # b0 (9)
        head[127:136],                 # b1 (9)
        head[136:145],                 # b2 (9)
    )


def split_head_np(head, arch):
    """Unpack flat 1D numpy head into FP64 views."""
    h = np.asarray(head, dtype=np.float64).reshape(-1)
    require(h.size == head_size(arch), f"bad {arch} head shape")
    if arch == "pure":
        return h[:36].reshape(9, 4), h[36:45]
    if arch == "pure_res4":
        return (
            h[:36].reshape(9, 4),
            h[36:72].reshape(9, 4),
            h[72:88].reshape(4, 4),
            h[88:92],
            h[92:101],
        )
    if arch == "casc4":
        return (
            h[0:36].reshape(9, 4),
            h[36:60].reshape(6, 4),
            h[60:72].reshape(3, 4),
            h[72:88].reshape(4, 4),
            h[88:92],
            h[92:108].reshape(4, 4),
            h[108:112],
            h[112:121],
        )
    if arch == "casc8":
        return (
            h[0:36].reshape(9, 4),
            h[36:60].reshape(6, 4),
            h[60:84].reshape(6, 4),
            h[84:96].reshape(3, 4),
            h[96:112].reshape(4, 4),
            h[112:116],
            h[116:132].reshape(4, 4),
            h[132:136],
            h[136:152].reshape(4, 4),
            h[152:156],
            h[156:165],
        )
    if arch == "gated_mix2":
        return (
            h[0:36].reshape(9, 4),
            h[36:72].reshape(9, 4),
            h[72:76],
            h[76:77],
            h[77:86],
            h[86:95],
        )
    return (
        h[0:36].reshape(9, 4),
        h[36:72].reshape(9, 4),
        h[72:108].reshape(9, 4),
        h[108:112],
        h[112:116],
        h[116:118],
        h[118:127],
        h[127:136],
        h[136:145],
    )


def decode_torch(z, head, arch):
    """Apply 1-fetch decoder AFTER hardware feature-space trilinear interpolation.

    z: [..., 4]. Returns unnormalized 9-channel output [..., 9].
    """
    if arch == "pure":
        w, b = split_head_torch(head, arch)
        return z @ w.T + b
    if arch == "pure_res4":
        w, v, u, c_bias, b = split_head_torch(head, arch)
        h = torch.relu(z @ u.T + c_bias)
        return z @ w.T + h @ v.T + b
    if arch == "casc4":
        w, v_an, v_m, u1, c1, um, cm, b = split_head_torch(head, arch)
        h1 = torch.relu(z @ u1.T + c1)
        y_an = z @ w[:6].T + h1 @ v_an.T + b[:6]
        a_hat = y_an[..., :3].clamp(0.0, 1.0)
        q = torch.cat((a_hat, z[..., 3:4]), dim=-1)
        hm = torch.relu(q @ um.T + cm)
        y_orm = z @ w[6:].T + hm @ v_m.T + b[6:]
        return torch.cat((y_an, y_orm), dim=-1)
    if arch == "casc8":
        w, v_ana, v_anb, v_m, u1a, c1a, u1b, c1b, um, cm, b = split_head_torch(head, arch)
        h1a = torch.relu(z @ u1a.T + c1a)
        h1b = torch.relu(z @ u1b.T + c1b)
        y_an = z @ w[:6].T + h1a @ v_ana.T + h1b @ v_anb.T + b[:6]
        a_hat = y_an[..., :3].clamp(0.0, 1.0)
        q = torch.cat((a_hat, z[..., 3:4]), dim=-1)
        hm = torch.relu(q @ um.T + cm)
        y_orm = z @ w[6:].T + hm @ v_m.T + b[6:]
        return torch.cat((y_an, y_orm), dim=-1)
    if arch == "gated_mix2":
        w0, w1, g1, c1, b0, b1 = split_head_torch(head, arch)
        s1 = (z @ g1 + c1[0]).clamp(0.0, 1.0).unsqueeze(-1)
        return (z @ w0.T + b0) + s1 * (z @ w1.T + b1)
    w0, w1, w2, g1, g2, cb, b0, b1, b2 = split_head_torch(head, arch)
    s1 = (z @ g1 + cb[0]).clamp(0.0, 1.0).unsqueeze(-1)
    s2 = (z @ g2 + cb[1]).clamp(0.0, 1.0).unsqueeze(-1)
    return (z @ w0.T + b0) + s1 * (z @ w1.T + b1) + s2 * (z @ w2.T + b2)


def decode_np(z, head, arch):
    """Independent FP64 evaluator matching exact GPU execution order (trilinear -> decode)."""
    x = np.asarray(z, dtype=np.float64)
    if arch == "pure":
        w, b = split_head_np(head, arch)
        return x @ w.T + b
    if arch == "pure_res4":
        w, v, u, c_bias, b = split_head_np(head, arch)
        h = np.maximum(x @ u.T + c_bias, 0.0)
        return x @ w.T + h @ v.T + b
    if arch == "casc4":
        w, v_an, v_m, u1, c1, um, cm, b = split_head_np(head, arch)
        h1 = np.maximum(x @ u1.T + c1, 0.0)
        y_an = x @ w[:6].T + h1 @ v_an.T + b[:6]
        a_hat = np.clip(y_an[..., :3], 0.0, 1.0)
        q = np.concatenate((a_hat, x[..., 3:4]), axis=-1)
        hm = np.maximum(q @ um.T + cm, 0.0)
        y_orm = x @ w[6:].T + hm @ v_m.T + b[6:]
        return np.concatenate((y_an, y_orm), axis=-1)
    if arch == "casc8":
        w, v_ana, v_anb, v_m, u1a, c1a, u1b, c1b, um, cm, b = split_head_np(head, arch)
        h1a = np.maximum(x @ u1a.T + c1a, 0.0)
        h1b = np.maximum(x @ u1b.T + c1b, 0.0)
        y_an = x @ w[:6].T + h1a @ v_ana.T + h1b @ v_anb.T + b[:6]
        a_hat = np.clip(y_an[..., :3], 0.0, 1.0)
        q = np.concatenate((a_hat, x[..., 3:4]), axis=-1)
        hm = np.maximum(q @ um.T + cm, 0.0)
        y_orm = x @ w[6:].T + hm @ v_m.T + b[6:]
        return np.concatenate((y_an, y_orm), axis=-1)
    if arch == "gated_mix2":
        w0, w1, g1, c1, b0, b1 = split_head_np(head, arch)
        s1 = np.clip(x @ g1 + c1[0], 0.0, 1.0)[..., None]
        return (x @ w0.T + b0) + s1 * (x @ w1.T + b1)
    w0, w1, w2, g1, g2, cb, b0, b1, b2 = split_head_np(head, arch)
    s1 = np.clip(x @ g1 + cb[0], 0.0, 1.0)[..., None]
    s2 = np.clip(x @ g2 + cb[1], 0.0, 1.0)[..., None]
    return (x @ w0.T + b0) + s1 * (x @ w1.T + b1) + s2 * (x @ w2.T + b2)


def decode_fp16_sim_np(z, head, arch):
    """Simulate mobile mediump / IEEE FP16 arithmetic end-to-end to audit quantization safety."""
    x = np.asarray(z, dtype=np.float16)
    h_f16 = np.asarray(head, dtype=np.float16)
    if arch == "pure":
        w, b = h_f16[:36].reshape(9, 4), h_f16[36:45]
        return (x @ w.T + b).astype(np.float64)
    if arch == "pure_res4":
        w, v, u, cb, b = (
            h_f16[:36].reshape(9, 4), h_f16[36:72].reshape(9, 4),
            h_f16[72:88].reshape(4, 4), h_f16[88:92], h_f16[92:101],
        )
        h = np.maximum((x @ u.T + cb).astype(np.float16), np.float16(0.0))
        return ((x @ w.T).astype(np.float16) + (h @ v.T).astype(np.float16) + b).astype(np.float64)
    if arch == "casc4":
        w = h_f16[0:36].reshape(9, 4)
        v_an = h_f16[36:60].reshape(6, 4)
        v_m = h_f16[60:72].reshape(3, 4)
        u1, c1 = h_f16[72:88].reshape(4, 4), h_f16[88:92]
        um, cm = h_f16[92:108].reshape(4, 4), h_f16[108:112]
        b = h_f16[112:121]
        h1 = np.maximum((x @ u1.T + c1).astype(np.float16), np.float16(0.0))
        y_an = ((x @ w[:6].T).astype(np.float16) + (h1 @ v_an.T).astype(np.float16) + b[:6]).astype(np.float16)
        a_hat = np.clip(y_an[..., :3], np.float16(0.0), np.float16(1.0))
        q = np.concatenate((a_hat, x[..., 3:4]), axis=-1)
        hm = np.maximum((q @ um.T + cm).astype(np.float16), np.float16(0.0))
        y_orm = ((x @ w[6:].T).astype(np.float16) + (hm @ v_m.T).astype(np.float16) + b[6:]).astype(np.float16)
        return np.concatenate((y_an, y_orm), axis=-1).astype(np.float64)
    if arch == "casc8":
        w = h_f16[0:36].reshape(9, 4)
        v_ana, v_anb = h_f16[36:60].reshape(6, 4), h_f16[60:84].reshape(6, 4)
        v_m = h_f16[84:96].reshape(3, 4)
        u1a, c1a = h_f16[96:112].reshape(4, 4), h_f16[112:116]
        u1b, c1b = h_f16[116:132].reshape(4, 4), h_f16[132:136]
        um, cm = h_f16[136:152].reshape(4, 4), h_f16[152:156]
        b = h_f16[156:165]
        h1a = np.maximum((x @ u1a.T + c1a).astype(np.float16), np.float16(0.0))
        h1b = np.maximum((x @ u1b.T + c1b).astype(np.float16), np.float16(0.0))
        y_an = (
            (x @ w[:6].T).astype(np.float16)
            + (h1a @ v_ana.T).astype(np.float16)
            + (h1b @ v_anb.T).astype(np.float16)
            + b[:6]
        ).astype(np.float16)
        a_hat = np.clip(y_an[..., :3], np.float16(0.0), np.float16(1.0))
        q = np.concatenate((a_hat, x[..., 3:4]), axis=-1)
        hm = np.maximum((q @ um.T + cm).astype(np.float16), np.float16(0.0))
        y_orm = ((x @ w[6:].T).astype(np.float16) + (hm @ v_m.T).astype(np.float16) + b[6:]).astype(np.float16)
        return np.concatenate((y_an, y_orm), axis=-1).astype(np.float64)
    if arch == "gated_mix2":
        w0, w1 = h_f16[0:36].reshape(9, 4), h_f16[36:72].reshape(9, 4)
        g1, c1 = h_f16[72:76], h_f16[76]
        b0, b1 = h_f16[77:86], h_f16[86:95]
        s1 = np.clip((x @ g1 + c1).astype(np.float16), np.float16(0.0), np.float16(1.0))[..., None]
        y0 = (x @ w0.T + b0).astype(np.float16)
        y1 = (x @ w1.T + b1).astype(np.float16)
        return (y0 + (s1 * y1).astype(np.float16)).astype(np.float64)
    w0, w1, w2 = h_f16[0:36].reshape(9, 4), h_f16[36:72].reshape(9, 4), h_f16[72:108].reshape(9, 4)
    g1, g2, cb = h_f16[108:112], h_f16[112:116], h_f16[116:118]
    b0, b1, b2 = h_f16[118:127], h_f16[127:136], h_f16[136:145]
    s1 = np.clip((x @ g1 + cb[0]).astype(np.float16), np.float16(0.0), np.float16(1.0))[..., None]
    s2 = np.clip((x @ g2 + cb[1]).astype(np.float16), np.float16(0.0), np.float16(1.0))[..., None]
    y0 = (x @ w0.T + b0).astype(np.float16)
    y1 = (x @ w1.T + b1).astype(np.float16)
    y2 = (x @ w2.T + b2).astype(np.float16)
    return (y0 + (s1 * y1).astype(np.float16) + (s2 * y2).astype(np.float16)).astype(np.float64)


def forward7(z11, head, arch):
    """Training kernel: trilinearly interleave features [11, B, 4] -> [21, B, 4], then decode."""
    z21 = m.interleave(z11)
    return decode_torch(z21, head, arch)


def trilinear_features_np(grid, uv, layout=None):
    """Sample all 11 physical mips at uv in FP64 -> [11, N, 4]."""
    lay = L if layout is None else layout
    return np.stack([m.sample(g, uv) for g in m.split(grid, lay)])


def eval_at_lods_np(grid, head, uv, arch, lods=EVAL_LODS, layout=None, fp16_sim=False):
    """Exact hardware-order FP64 (or FP16-sim) prediction at arbitrary continuous lods -> [len(lods), N, 9]."""
    z11 = trilinear_features_np(grid, uv, layout)
    lam = np.asarray(lods, dtype=np.float64)
    lo = np.floor(lam).astype(np.int64).clip(0, 10)
    hi = np.minimum(lo + 1, 10)
    frac = (lam - lo)[:, None, None]
    z_lod = (1.0 - frac) * z11[lo] + frac * z11[hi]
    fn = decode_fp16_sim_np if fp16_sim else decode_np
    return fn(z_lod, head, arch)


def pack7(bc7_chain, head, arch, layout=None):
    """Standard BC7 chain followed by little-endian FP16 head vector."""
    lay = L if layout is None else layout
    require(len(bc7_chain) == lay.chain, "BC7 chain length mismatch")
    half = np.asarray(head, dtype="<f2").reshape(-1)
    require(half.size == head_size(arch) and np.isfinite(half).all(), "invalid FP16 head")
    return bc7_chain + half.tobytes()


def unpack7(blob, arch, layout=None):
    """Unpack standard BC7 chain + FP16 head; verifies no reserved BC7 mode 0 blocks."""
    lay = L if layout is None else layout
    nbytes = head_bytes(arch)
    require(len(blob) == lay.chain + nbytes, "FBR-007 deployment length")
    ends = np.cumsum((0, *lay.sizes))
    require(np.all(np.frombuffer(blob[:lay.chain], "u1")[::16] != 0), "reserved BC7 mode")
    grid = c.unpack([blob[a:b] for a, b in zip(ends, ends[1:])], lay)
    head = np.frombuffer(blob[lay.chain:], "<f2").astype(np.float64)
    require(np.isfinite(head).all(), "non-finite deployment head")
    return grid, head


def pack_ubo(blob, arch, layout=None):
    """Pack FP16 disk head into std140 FP32 vec4 UBO for Godot Vulkan shaders."""
    lay = L if layout is None else layout
    require(len(blob) == lay.chain + head_bytes(arch), "wrong FBR-007 payload")
    h = np.frombuffer(blob[lay.chain:], "<f2").astype("<f4")
    require(np.isfinite(h).all(), "non-finite UBO")
    if arch == "gated_mix2":
        # W0[9] + W1[9] + g1[1] + c1[1](pad3) + b0[3](pad3) + b1[3](pad3)
        out = (
            h[0:76].tobytes()
            + np.pad(h[76:77], (0, 3)).tobytes()
            + np.pad(h[77:86], (0, 3)).tobytes()
            + np.pad(h[86:95], (0, 3)).tobytes()
        )
    elif arch == "gated_mix3":
        # W0[9] + W1[9] + W2[9] + g1[1] + g2[1] + c[1](pad2) + b0[3] + b1[3] + b2[3]
        out = (
            h[0:116].tobytes()
            + np.pad(h[116:118], (0, 2)).tobytes()
            + np.pad(h[118:127], (0, 3)).tobytes()
            + np.pad(h[127:136], (0, 3)).tobytes()
            + np.pad(h[136:145], (0, 3)).tobytes()
        )
    else:
        n_vec = head_size(arch) - 9
        require(n_vec % 4 == 0, "vec4 alignment invariant")
        out = h[:n_vec].tobytes() + np.pad(h[n_vec:], (0, 3)).tobytes()
    require(len(out) == UBO_BYTES[arch], "UBO size mismatch")
    return out


def shader_body(arch, fetch="textureLod(atlas, p, l)"):
    """GLSL decode body for any FBR-007 architecture (1 fetch, 0 branches)."""
    require(arch in ARCHS, f"unknown arch: {arch}")
    if arch == "pure":
        return f"""    vec4 z = ({fetch} - 0.5) * (255.0 / 256.0);
    for (int j = 0; j < 9; j++) {{
        y[j] = dot(weights[j], z) + weights[9 + j / 4][j % 4];
    }}"""
    if arch == "pure_res4":
        return f"""    vec4 z = ({fetch} - 0.5) * (255.0 / 256.0);
    vec4 h = max(vec4(
        dot(weights[18], z), dot(weights[19], z), dot(weights[20], z), dot(weights[21], z)
    ) + weights[22], vec4(0.0));
    for (int j = 0; j < 9; j++) {{
        y[j] = dot(weights[j], z) + dot(weights[9 + j], h) + weights[23 + j / 4][j % 4];
    }}"""
    if arch == "casc4":
        return f"""    vec4 z = ({fetch} - 0.5) * (255.0 / 256.0);
    vec4 h1 = max(vec4(
        dot(weights[18], z), dot(weights[19], z), dot(weights[20], z), dot(weights[21], z)
    ) + weights[22], vec4(0.0));
    for (int j = 0; j < 6; j++) {{
        y[j] = dot(weights[j], z) + dot(weights[9 + j], h1) + weights[28 + j / 4][j % 4];
    }}
    vec3 a_hat = clamp(vec3(y[0], y[1], y[2]), 0.0, 1.0);
    vec4 q = vec4(a_hat, z.w);
    vec4 hm = max(vec4(
        dot(weights[23], q), dot(weights[24], q), dot(weights[25], q), dot(weights[26], q)
    ) + weights[27], vec4(0.0));
    for (int j = 6; j < 9; j++) {{
        y[j] = dot(weights[j], z) + dot(weights[9 + j], hm) + weights[28 + j / 4][j % 4];
    }}"""
    if arch == "casc8":
        return f"""    vec4 z = ({fetch} - 0.5) * (255.0 / 256.0);
    vec4 h1a = max(vec4(
        dot(weights[24], z), dot(weights[25], z), dot(weights[26], z), dot(weights[27], z)
    ) + weights[28], vec4(0.0));
    vec4 h1b = max(vec4(
        dot(weights[29], z), dot(weights[30], z), dot(weights[31], z), dot(weights[32], z)
    ) + weights[33], vec4(0.0));
    for (int j = 0; j < 6; j++) {{
        y[j] = dot(weights[j], z) + dot(weights[9 + j], h1a) + dot(weights[15 + j], h1b) + weights[39 + j / 4][j % 4];
    }}
    vec3 a_hat = clamp(vec3(y[0], y[1], y[2]), 0.0, 1.0);
    vec4 q = vec4(a_hat, z.w);
    vec4 hm = max(vec4(
        dot(weights[34], q), dot(weights[35], q), dot(weights[36], q), dot(weights[37], q)
    ) + weights[38], vec4(0.0));
    for (int j = 6; j < 9; j++) {{
        y[j] = dot(weights[j], z) + dot(weights[15 + j], hm) + weights[39 + j / 4][j % 4];
    }}"""
    if arch == "gated_mix2":
        return f"""    vec4 z = ({fetch} - 0.5) * (255.0 / 256.0);
    float s1 = clamp(dot(weights[18], z) + weights[19].x, 0.0, 1.0);
    for (int j = 0; j < 9; j++) {{
        float y0 = dot(weights[j], z) + weights[20 + j / 4][j % 4];
        float y1 = dot(weights[9 + j], z) + weights[23 + j / 4][j % 4];
        y[j] = y0 + s1 * y1;
    }}"""
    return f"""    vec4 z = ({fetch} - 0.5) * (255.0 / 256.0);
    float s1 = clamp(dot(weights[27], z) + weights[29].x, 0.0, 1.0);
    float s2 = clamp(dot(weights[28], z) + weights[29].y, 0.0, 1.0);
    for (int j = 0; j < 9; j++) {{
        float y0 = dot(weights[j], z) + weights[30 + j / 4][j % 4];
        float y1 = dot(weights[9 + j], z) + weights[33 + j / 4][j % 4];
        float y2 = dot(weights[18 + j], z) + weights[36 + j / 4][j % 4];
        y[j] = y0 + s1 * y1 + s2 * y2;
    }}"""


def shader_core(arch):
    """Drop-in GLSL read_head() for Godot Vulkan (1 textureLod, 0 branches)."""
    body = shader_body(arch)
    return f"""// uniform vec4 weights[{UBO_BYTES[arch] // 16}];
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
