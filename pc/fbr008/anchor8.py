"""FBR-008: Rescued Single-Chain High/Low Split (Fixed Anchor F3=128^2 + Lock-Base BC7 Compensation + 8D Nonlinear ADMM).

Fixes ALL THREE root causes that broke FBR-003 d=1/2 and FBR-005 Ramp05 while staying strictly inside
ONE standard 11-mip 1024^2 BC7 mip chain (1,398,128 B + 580 B FP16 head = 1,398,708 B, exact 3.0x compression):
1. Single-hop fixed anchor at F3 (128x128 = 16 KB BC7, 64x finer than Fixed F6 16^2, zero cascade blowup).
2. Unified base semantics: F3..F10 always decode through the SAME `BaseHead(z_lo)` at ALL LODs 0..10,
   eliminating cross-LOD gradient/role conflict.
3. Two-stage Lock-Base Real-BC7 Compensation + ADMM:
   - Stage 1: Train & deploy F3..F10 + BaseHead to REAL multi-mode BC7 + adj + refit, then FREEZE BC7(F3..F10).
   - Stage 2: Initialize F0..F2 via PCA of the exact physical residual `target - BaseHead(BC7(F3))`,
     train F0..F2 + 8D cross-conditioned DetailHead(z_hi, z_lo) ON TOP OF real decoded BC7(F3) with
     calibrated GGX PBR relighting loss + 2-round Real-BC7 Proximal ADMM + Shading-Aware plane + adj!
"""

import argparse
import gc
import gzip
import json
import math
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
from PIL import Image, ImageDraw
import torch

HERE = Path(__file__).resolve().parent
PC = HERE.parent
REPO = PC.parent
sys.path[:0] = [str(PC / d) for d in ("fbr007", "fbr006", "fbr005", "fbr004", "fbr003")]

import common7 as k7
from common7 import L, SHA, atomic, c, m, p, put, read, require, signature
from codec3 import block_bank
import deploy7
import measures3 as measure
import pbr7
import plan4
import plane4
import score7 as sc
import stress7
from training3 import post_torch

ANCHOR_MIP = 3  # F3 = 128x128 (16 KB BC7)
SEED = 1701
BASE_PARAMS = 101    # pure_res4: W(36) + V(36) + U(16) + c(4) + b(9)
DETAIL_PARAMS = 189  # 8D->8->9:  W_hi(36) + V_a(36) + V_b(36) + Uh_a(16) + Ul_a(16) + ca(4) + Uh_b(16) + Ul_b(16) + cb(4) + b_hi(9)
TOTAL_PARAMS = BASE_PARAMS + DETAIL_PARAMS  # 290 FP16 params = 580 B
UBO_BYTES = (26 + 48) * 16  # 74 vec4 = 1,184 B std140 UBO

VARIANTS = {
    "full":   dict(base_arch="pure_res4", base_params=101, detail_params=189, ubo_vec4=74),
    "lite":   dict(base_arch="pure_res4", base_params=101, detail_params=45,  ubo_vec4=38),
    "linear": dict(base_arch="pure",      base_params=45,  detail_params=45,  ubo_vec4=24),
}


def variant_spec(variant="full"):
    require(variant in VARIANTS, f"unknown FBR-008 variant: {variant}")
    return VARIANTS[variant]


def variant_total_params(variant="full"):
    sp = variant_spec(variant)
    return sp["base_params"] + sp["detail_params"]


def variant_ubo_bytes(variant="full"):
    return variant_spec(variant)["ubo_vec4"] * 16


COUNTS_S1 = (512, 512, 1024, 2048)   # 4,096 steps for coarse F3..F10
COUNTS_S2 = (1024, 1024, 2048, 4904) # 9,000 steps for fine F0..F2 on locked BC7(F3)
SMOKE_S1 = (2, 2, 2, 2)
SMOKE_S2 = (2, 2, 2, 2)

# Indices in the 21-LOD training table (0.0, 0.5, ..., 10.0)
COARSE_LOD_IDX = np.arange(2 * ANCHOR_MIP, 21, dtype=np.int64)  # LOD 3.0 .. 10.0 (15 LODs)
FINE_LOD_IDX = np.arange(0, 2 * ANCHOR_MIP, dtype=np.int64)     # LOD 0.0 .. 2.5  (6 LODs)


def split_detail_torch(dh):
    require(dh.ndim == 1 and dh.numel() == DETAIL_PARAMS, "bad detail head shape")
    return (
        dh[0:36].view(9, 4),      # W_hi (9x4)
        dh[36:72].view(9, 4),     # V_a  (9x4)
        dh[72:108].view(9, 4),    # V_b  (9x4)
        dh[108:124].view(4, 4),   # Uh_a (4x4)
        dh[124:140].view(4, 4),   # Ul_a (4x4)
        dh[140:144],              # ca   (4)
        dh[144:160].view(4, 4),   # Uh_b (4x4)
        dh[160:176].view(4, 4),   # Ul_b (4x4)
        dh[176:180],              # cb   (4)
        dh[180:189],              # b_hi (9)
    )


def split_detail_np(dh):
    h = np.asarray(dh, dtype=np.float64).reshape(-1)
    require(h.size == DETAIL_PARAMS, "bad detail head shape")
    return (
        h[0:36].reshape(9, 4),
        h[36:72].reshape(9, 4),
        h[72:108].reshape(9, 4),
        h[108:124].reshape(4, 4),
        h[124:140].reshape(4, 4),
        h[140:144],
        h[144:160].reshape(4, 4),
        h[160:176].reshape(4, 4),
        h[176:180],
        h[180:189],
    )


def decode_anchor_torch(z_hi, z_lo, base_h, detail_h, lods, variant="full"):
    """Exact hardware-order 8D single-chain anchor decoder (trilinear already applied to z_hi, z_lo).

    z_hi, z_lo: [..., 4]; lods broadcasts to z_hi.shape[:-1].
    """
    sp = variant_spec(variant)
    y_base = k7.decode_torch(z_lo, base_h, sp["base_arch"])
    if variant == "full":
        w_hi, va, vb, uha, ula, ca, uhb, ulb, cb, b_hi = split_detail_torch(detail_h)
        ha = torch.relu(z_hi @ uha.T + z_lo @ ula.T + ca)
        hb = torch.relu(z_hi @ uhb.T + z_lo @ ulb.T + cb)
        delta = z_hi @ w_hi.T + ha @ va.T + hb @ vb.T + b_hi
    else:
        require(detail_h.ndim == 1 and detail_h.numel() == 45, "bad linear detail head shape")
        delta = z_hi @ detail_h[0:36].view(9, 4).T + detail_h[36:45]
    w = (float(ANCHOR_MIP) - torch.as_tensor(lods, device=z_hi.device, dtype=z_hi.dtype)).clamp(0.0, 1.0)
    while w.ndim < y_base.ndim:
        w = w.unsqueeze(-1)
    return y_base + w * delta


def decode_anchor_np(z_hi, z_lo, base_h, detail_h, lods, fp16_sim=False, variant="full"):
    """Independent FP64 (or FP16-sim) evaluator matching exact GPU execution order."""
    sp = variant_spec(variant)
    if fp16_sim:
        xh = np.asarray(z_hi, dtype=np.float16)
        xl = np.asarray(z_lo, dtype=np.float16)
        yb = k7.decode_fp16_sim_np(xl, base_h, sp["base_arch"]).astype(np.float16)
        dh = np.asarray(detail_h, dtype=np.float16)
        if variant == "full":
            w_hi = dh[0:36].reshape(9, 4)
            va, vb = dh[36:72].reshape(9, 4), dh[72:108].reshape(9, 4)
            uha, ula, ca = dh[108:124].reshape(4, 4), dh[124:140].reshape(4, 4), dh[140:144]
            uhb, ulb, cb = dh[144:160].reshape(4, 4), dh[160:176].reshape(4, 4), dh[176:180]
            b_hi = dh[180:189]
            ha = np.maximum(((xh @ uha.T).astype(np.float16) + (xl @ ula.T).astype(np.float16) + ca).astype(np.float16), np.float16(0.0))
            hb = np.maximum(((xh @ uhb.T).astype(np.float16) + (xl @ ulb.T).astype(np.float16) + cb).astype(np.float16), np.float16(0.0))
            delta = ((xh @ w_hi.T).astype(np.float16) + (ha @ va.T).astype(np.float16) + (hb @ vb.T).astype(np.float16) + b_hi).astype(np.float16)
        else:
            w_hi = dh[0:36].reshape(9, 4)
            b_hi = dh[36:45]
            delta = ((xh @ w_hi.T).astype(np.float16) + b_hi).astype(np.float16)
        w = np.clip(float(ANCHOR_MIP) - np.asarray(lods, dtype=np.float64), 0.0, 1.0).astype(np.float16)
        while w.ndim < yb.ndim:
            w = w[..., None]
        return (yb + (w * delta).astype(np.float16)).astype(np.float64)

    xh = np.asarray(z_hi, dtype=np.float64)
    xl = np.asarray(z_lo, dtype=np.float64)
    yb = k7.decode_np(xl, base_h, sp["base_arch"])
    if variant == "full":
        w_hi, va, vb, uha, ula, ca, uhb, ulb, cb, b_hi = split_detail_np(detail_h)
        ha = np.maximum(xh @ uha.T + xl @ ula.T + ca, 0.0)
        hb = np.maximum(xh @ uhb.T + xl @ ulb.T + cb, 0.0)
        delta = xh @ w_hi.T + ha @ va.T + hb @ vb.T + b_hi
    else:
        dh = np.asarray(detail_h, dtype=np.float64).reshape(-1)
        require(dh.size == 45, "bad linear detail head shape")
        delta = xh @ dh[0:36].reshape(9, 4).T + dh[36:45]
    w = np.clip(float(ANCHOR_MIP) - np.asarray(lods, dtype=np.float64), 0.0, 1.0)
    while w.ndim < yb.ndim:
        w = w[..., None]
    return yb + w * delta


def eval_at_lods_anchor_np(grid, base_h, detail_h, uv, lods=k7.EVAL_LODS, fp16_sim=False, variant="full"):
    """Exact hardware-order 81-LOD prediction on a single 11-mip BC7 chain."""
    z11 = k7.trilinear_features_np(grid, uv)
    lam = np.asarray(lods, dtype=np.float64)
    lo_hi = np.floor(lam).astype(np.int64).clip(0, 10)
    hi_hi = np.minimum(lo_hi + 1, 10)
    frac_hi = (lam - lo_hi)[:, None, None]
    z_hi = (1.0 - frac_hi) * z11[lo_hi] + frac_hi * z11[hi_hi]

    lam_lo = np.maximum(lam, float(ANCHOR_MIP))
    lo_lo = np.floor(lam_lo).astype(np.int64).clip(0, 10)
    hi_lo = np.minimum(lo_lo + 1, 10)
    frac_lo = (lam_lo - lo_lo)[:, None, None]
    z_lo = (1.0 - frac_lo) * z11[lo_lo] + frac_lo * z11[hi_lo]
    return decode_anchor_np(z_hi, z_lo, base_h, detail_h, lam[:, None], fp16_sim=fp16_sim, variant=variant)


def pack_anchor(bc7_chain, base_h, detail_h, variant="full"):
    sp = variant_spec(variant)
    require(len(bc7_chain) == L.chain, "BC7 chain length mismatch")
    bh = np.asarray(base_h, dtype="<f2").reshape(-1)
    dh = np.asarray(detail_h, dtype="<f2").reshape(-1)
    require(bh.size == sp["base_params"] and dh.size == sp["detail_params"], f"head size mismatch for {variant}")
    require(np.isfinite(bh).all() and np.isfinite(dh).all(), "nonfinite anchor head")
    return bc7_chain + bh.tobytes() + dh.tobytes()


def unpack_anchor(blob, variant="full"):
    sp = variant_spec(variant)
    nbytes = 2 * (sp["base_params"] + sp["detail_params"])
    require(len(blob) == L.chain + nbytes, f"anchor blob length mismatch for {variant}: {len(blob)} != {L.chain + nbytes}")
    ends = np.cumsum((0, *L.sizes))
    require(np.all(np.frombuffer(blob[:L.chain], "u1")[::16] != 0), "reserved BC7 mode")
    grid = c.unpack([blob[a:b] for a, b in zip(ends, ends[1:])], L)
    b_end = L.chain + 2 * sp["base_params"]
    bh = np.frombuffer(blob[L.chain : b_end], "<f2").astype(np.float64)
    dh = np.frombuffer(blob[b_end:], "<f2").astype(np.float64)
    return grid, bh, dh


def shader_core_anchor(variant="full"):
    """Drop-in GLSL read_head() for FBR-008 Single-Chain Anchor F3 (2 fetches into SAME BC7 mip chain, 0 branches)."""
    sp = variant_spec(variant)
    nv = sp["ubo_vec4"]
    if variant == "full":
        return f"""// uniform vec4 weights[{nv}];
// Base pure_res4: weights[0..25] | Detail 8D->8->9: weights[26..73]
void read_head(vec2 p, float lod, out vec3 a, out vec3 b, out vec3 c) {{
    float l = clamp(lod, 0.0, 10.0);
    vec4 zh = (textureLod(atlas, p, l) - 0.5) * (255.0 / 256.0);
    vec4 zl = (textureLod(atlas, p, max(l, {float(ANCHOR_MIP):.1f})) - 0.5) * (255.0 / 256.0);
    vec4 h0 = max(vec4(
        dot(weights[18], zl), dot(weights[19], zl), dot(weights[20], zl), dot(weights[21], zl)
    ) + weights[22], vec4(0.0));
    vec4 ha = max(vec4(
        dot(weights[53], zh) + dot(weights[57], zl),
        dot(weights[54], zh) + dot(weights[58], zl),
        dot(weights[55], zh) + dot(weights[59], zl),
        dot(weights[56], zh) + dot(weights[60], zl)
    ) + weights[61], vec4(0.0));
    vec4 hb = max(vec4(
        dot(weights[62], zh) + dot(weights[66], zl),
        dot(weights[63], zh) + dot(weights[67], zl),
        dot(weights[64], zh) + dot(weights[68], zl),
        dot(weights[65], zh) + dot(weights[69], zl)
    ) + weights[70], vec4(0.0));
    float w = clamp({float(ANCHOR_MIP):.1f} - l, 0.0, 1.0);
    float y[9];
    for (int j = 0; j < 9; j++) {{
        float yb = dot(weights[j], zl) + dot(weights[9 + j], h0) + weights[23 + j / 4][j % 4];
        float yd = dot(weights[26 + j], zh) + dot(weights[35 + j], ha) + dot(weights[44 + j], hb) + weights[71 + j / 4][j % 4];
        y[j] = yb + w * yd;
    }}
    a = clamp(vec3(y[0], y[1], y[2]), 0.0, 1.0);
    vec3 n = 2.0 * clamp(vec3(y[3], y[4], y[5]), 0.0, 1.0) - 1.0;
    b = 0.5 + 0.5 * n / max(length(n), 0.000001);
    c = clamp(vec3(y[6], y[7], y[8]), 0.0, 1.0);
}}
"""
    if variant == "lite":
        return f"""// uniform vec4 weights[{nv}];
// Base pure_res4: weights[0..25] | Detail linear 4->9: weights[26..37] (31 dot4, 608 B UBO)
void read_head(vec2 p, float lod, out vec3 a, out vec3 b, out vec3 c) {{
    float l = clamp(lod, 0.0, 10.0);
    vec4 zh = (textureLod(atlas, p, l) - 0.5) * (255.0 / 256.0);
    vec4 zl = (textureLod(atlas, p, max(l, {float(ANCHOR_MIP):.1f})) - 0.5) * (255.0 / 256.0);
    vec4 h0 = max(vec4(
        dot(weights[18], zl), dot(weights[19], zl), dot(weights[20], zl), dot(weights[21], zl)
    ) + weights[22], vec4(0.0));
    float w = clamp({float(ANCHOR_MIP):.1f} - l, 0.0, 1.0);
    float y[9];
    for (int j = 0; j < 9; j++) {{
        float yb = dot(weights[j], zl) + dot(weights[9 + j], h0) + weights[23 + j / 4][j % 4];
        float yd = dot(weights[26 + j], zh) + weights[35 + j / 4][j % 4];
        y[j] = yb + w * yd;
    }}
    a = clamp(vec3(y[0], y[1], y[2]), 0.0, 1.0);
    vec3 n = 2.0 * clamp(vec3(y[3], y[4], y[5]), 0.0, 1.0) - 1.0;
    b = 0.5 + 0.5 * n / max(length(n), 0.000001);
    c = clamp(vec3(y[6], y[7], y[8]), 0.0, 1.0);
}}
"""
    return f"""// uniform vec4 weights[{nv}];
// Base linear 4->9: weights[0..11] | Detail linear 4->9: weights[12..23] (18 dot4, 384 B UBO)
void read_head(vec2 p, float lod, out vec3 a, out vec3 b, out vec3 c) {{
    float l = clamp(lod, 0.0, 10.0);
    vec4 zh = (textureLod(atlas, p, l) - 0.5) * (255.0 / 256.0);
    vec4 zl = (textureLod(atlas, p, max(l, {float(ANCHOR_MIP):.1f})) - 0.5) * (255.0 / 256.0);
    float w = clamp({float(ANCHOR_MIP):.1f} - l, 0.0, 1.0);
    float y[9];
    for (int j = 0; j < 9; j++) {{
        float yb = dot(weights[j], zl) + weights[9 + j / 4][j % 4];
        float yd = dot(weights[12 + j], zh) + weights[21 + j / 4][j % 4];
        y[j] = yb + w * yd;
    }}
    a = clamp(vec3(y[0], y[1], y[2]), 0.0, 1.0);
    vec3 n = 2.0 * clamp(vec3(y[3], y[4], y[5]), 0.0, 1.0) - 1.0;
    b = 0.5 + 0.5 * n / max(length(n), 0.000001);
    c = clamp(vec3(y[6], y[7], y[8]), 0.0, 1.0);
}}
"""


def _coarse_weights():
    w = np.ones(len(COARSE_LOD_IDX), dtype=np.float64)
    w[0] += 3.0  # Strong emphasis on F3 (128^2 anchor!)
    w[1] += 1.5  # LOD 3.5
    w[2] += 1.0  # LOD 4.0
    return w / w.sum()


def _fine_weights():
    # Matches FBR-006/007 LOD 0..2.5 relative emphasis (LOD0 heavy + half-LODs 0.5, 1.5, 2.5!)
    full_w = k7.weights()
    w = full_w[FINE_LOD_IDX].copy()
    w[-1] += 0.06  # Protect LOD 2.5 smooth handoff to locked F3!
    return w / w.sum()


def _init_coarse(phys, variant="full"):
    """Equal-mass PCA over F3..F6 (128^2 .. 16^2) for BaseHead (`pure_res4` or `pure`) + coarse grid."""
    sp = variant_spec(variant)
    encoded = [m.encode(x).reshape(-1, 9) for x in phys]
    mean = np.mean([x.mean(0, dtype=np.float64) for x in encoded[ANCHOR_MIP : ANCHOR_MIP + 4]], axis=0)
    centered = [x - mean for x in encoded]
    cov = sum(x.T @ x / len(x) for x in centered[ANCHOR_MIP : ANCHOR_MIP + 4]) / 4.0
    basis = np.linalg.eigh(cov)[1][:, ::-1][:, :4].copy()
    basis *= np.where(basis[np.abs(basis).argmax(0), np.arange(4)] > 0, 1.0, -1.0)
    proj = np.vstack([x @ basis for x in centered])
    scale = np.maximum(np.abs(proj).max(0) / 0.445, 1e-4)
    grid = (proj / scale).clip(-m.LIMIT, m.LIMIT).astype("f4")
    w_pca = (basis * scale).astype("f4")
    b_pca = mean.astype("f4")
    if sp["base_arch"] == "pure":
        base_h = np.concatenate([w_pca.ravel(), b_pca])
    else:
        rng = np.random.default_rng(SEED + 801)
        q, _ = np.linalg.qr(rng.standard_normal((4, 4)))
        u_init = (q * 1.2).astype("f4")
        c_init = np.array([-0.15, -0.05, 0.05, 0.15], dtype="f4")
        base_h = np.concatenate([w_pca.ravel(), np.zeros(36, dtype="f4"), u_init.ravel(), c_init, b_pca])
    require(base_h.size == sp["base_params"], f"bad init base_h for {variant}")
    return grid, base_h.astype("f4")


def _sample_2d_np(img, uv):
    return m.sample(img, uv)


def _init_fine_residual(phys, locked_f3_grid, base_h_fp16, variant="full"):
    """PCA of exact physical residual `m.encode(phys[f]) - BaseHead(BC7(F3))` on F0..F2!"""
    sp = variant_spec(variant)
    f3_layer = m.split(locked_f3_grid, L)[ANCHOR_MIP]
    res_layers = []
    for f in range(ANCHOR_MIP):
        n = L.dims[f]
        yy, xx = np.mgrid[0:n, 0:n].astype(np.float64)
        uv = np.stack([(xx + 0.5) / n, (yy + 0.5) / n], axis=-1).reshape(-1, 2)
        z_f3 = m.sample(f3_layer, uv)
        y_base = k7.decode_np(z_f3, base_h_fp16, sp["base_arch"])
        gt = m.encode(phys[f]).reshape(-1, 9)
        res_layers.append((gt - y_base).astype(np.float64))

    mean = np.mean([r.mean(0) for r in res_layers], axis=0)
    centered = [r - mean for r in res_layers]
    cov = sum(r.T @ r / len(r) for r in centered) / float(len(centered))
    basis = np.linalg.eigh(cov)[1][:, ::-1][:, :4].copy()
    basis *= np.where(basis[np.abs(basis).argmax(0), np.arange(4)] > 0, 1.0, -1.0)
    proj_list = [r @ basis for r in centered]
    max_abs = np.maximum(np.max([np.abs(pr).max(0) for pr in proj_list], axis=0), 1e-4)
    scale = max_abs / 0.445
    fine_flat = np.vstack([(pr / scale).clip(-m.LIMIT, m.LIMIT) for pr in proj_list]).astype("f4")

    w_hi = (basis * scale).astype("f4")
    b_hi = mean.astype("f4")
    if variant == "full":
        rng = np.random.default_rng(SEED + 802)
        qha, _ = np.linalg.qr(rng.standard_normal((4, 4)))
        qla, _ = np.linalg.qr(rng.standard_normal((4, 4)))
        qhb, _ = np.linalg.qr(rng.standard_normal((4, 4)))
        qlb, _ = np.linalg.qr(rng.standard_normal((4, 4)))
        uha, ula = (qha * 0.9).astype("f4"), (qla * 0.5).astype("f4")
        uhb, ulb = (qhb * 0.9).astype("f4"), (qlb * 0.5).astype("f4")
        ca = np.array([-0.15, -0.05, 0.05, 0.15], dtype="f4")
        cb = np.array([-0.12, -0.04, 0.04, 0.12], dtype="f4")
        detail_h = np.concatenate([
            w_hi.ravel(),
            np.zeros(36, dtype="f4"),  # V_a = 0 -> step 0 == exact residual PCA!
            np.zeros(36, dtype="f4"),  # V_b = 0
            uha.ravel(), ula.ravel(), ca,
            uhb.ravel(), ulb.ravel(), cb,
            b_hi,
        ])
    else:
        detail_h = np.concatenate([w_hi.ravel(), b_hi])
    require(detail_h.size == sp["detail_params"], f"bad init detail_h for {variant}")
    return fine_flat, detail_h.astype("f4")


def _stage1_coarse(phys, device, smoke, codec, pbr_weight, emit, variant="full"):
    """Stage 1: Train F3..F10 + BaseHead -> deploy real BC7(F3..F10) + FP16 refit -> LOCK!"""
    sp = variant_spec(variant)
    base_arch = sp["base_arch"]
    counts = SMOKE_S1 if smoke else COUNTS_S1
    total = sum(counts)
    init_g, init_bh = _init_coarse(phys, variant=variant)
    coarse_off = int(L.off[ANCHOR_MIP])

    # Optimize ONLY the coarse tail [coarse_off:] + BaseHead
    coarse_param = torch.nn.Parameter(m.tensor(init_g[coarse_off:].copy(), device))
    base_h_param = torch.nn.Parameter(m.tensor(init_bh.copy(), device))
    fine_dummy = torch.zeros((coarse_off, 4), device=device, dtype=torch.float32)

    dims = m.constants(device, L)
    source = p.fit.data_device(phys, device)
    coef = m.tensor(_coarse_weights(), device)
    c_idx = torch.as_tensor(COARSE_LOD_IDX, device=device)
    uv_stream = m.stream(SEED + 8100, smoke, total, L)

    step = 0
    for ph, p_len in enumerate(counts):
        opt = torch.optim.Adam([{"params": [coarse_param]}, {"params": [base_h_param]}], foreach=False)
        use_pbr = ph >= 2
        for i in range(p_len):
            uv = m.tensor(uv_stream[step], device)
            opt.zero_grad(set_to_none=True)
            full_g = torch.cat((fine_dummy, coarse_param), dim=0)
            st = m.stencils(uv, dims)
            z21 = m.interleave(m.lookup(full_g, st))[c_idx]
            tgt = m.target(source, st)[c_idx]
            pred = k7.decode_torch(z21, base_h_param, base_arch)
            if use_pbr:
                errs = pbr7.per_sample_loss_torch(pred, tgt, mode="pbr", pbr_weight=pbr_weight).mean(1)
            else:
                errs = (pred - tgt).square().mean((1, 2))
            if base_arch == "pure_res4":
                _, v, u, _, _ = k7.split_head_torch(base_h_param, "pure_res4")
                reg = 1e-4 * (v.square().mean() + 0.1 * u.square().mean())
            else:
                reg = 0.0
            loss = (coef * errs).sum() + reg
            loss.backward()
            fac = 0.525 + 0.475 * math.cos(math.pi * i / max(1, p_len - 1))
            lr0 = 0.004 if ph == 0 else 0.002
            opt.param_groups[0]["lr"] = lr0 * fac
            opt.param_groups[1]["lr"] = 0.5 * lr0 * fac
            opt.step()
            with torch.no_grad():
                coarse_param.clamp_(-m.LIMIT, m.LIMIT)
            step += 1
        emit(f"  Stage1 coarse ({base_arch}) ph={ph} ({step}/{total}) loss={float(loss.detach()):.6g}")

    # Deploy F3..F10 to REAL Shading-Aware BC7 (plane + 4-color selection + BaseHead refit)!
    full_np = np.zeros_like(init_g, dtype=np.float32)
    full_np[coarse_off:] = coarse_param.detach().cpu().numpy()
    bh_fp16 = base_h_param.detach().cpu().numpy().astype("<f2")
    layers = m.split(full_np, L)

    banks = []
    for f, layer in enumerate(layers):
        if f < ANCHOR_MIP:
            banks.append(deploy7._bank(layer, bh_fp16.astype(np.float64), base_arch, device, "fast5", "pbr", pbr_weight))
        else:
            banks.append(deploy7._bank(layer, bh_fp16.astype(np.float64), base_arch, device, codec, "pbr", pbr_weight))

    direct_words = [b[0].tobytes() for b in banks]
    direct_blob = k7.pack7(b"".join(direct_words), bh_fp16, base_arch)
    grid_cur, _ = k7.unpack7(direct_blob, base_arch)
    uv_sel = m.points(32 if smoke else 256, 53101)
    feat = torch.empty((len(uv_sel), 21, 4), device=device, dtype=torch.float32)
    truth = torch.empty((len(uv_sel), 21, 9), device=device, dtype=torch.float32)
    g_t = m.tensor(grid_cur, device)
    for i in range(0, len(uv_sel), 8192):
        sl = slice(i, i + 8192)
        st = m.stencils(m.tensor(uv_sel[sl], device), dims)
        truth[sl] = m.target(source, st).transpose(0, 1)
        feat[sl] = m.interleave(m.lookup(g_t, st)).transpose(0, 1)

    imp21 = torch.zeros(21, device=device, dtype=torch.float32)
    imp21[c_idx] = coef
    bh_t = m.tensor(bh_fp16.astype(np.float32), device)
    sel_words = list(direct_words)
    with torch.no_grad():
        for f in range(10, ANCHOR_MIP - 1, -1):
            sel_words[f], _ = deploy7._one_level(
                base_arch, f, banks[f], uv_sel, feat, truth, bh_t, imp21, "pbr", pbr_weight
            )
    sel_blob = k7.pack7(b"".join(sel_words), bh_fp16, base_arch)

    # Refit BaseHead FP16 on locked BC7(F3..F10)
    grid_lock, _ = k7.unpack7(sel_blob, base_arch)
    uv_ref = p.pool("refit", smoke)
    st_r = m.stencils(m.tensor(uv_ref, device), dims)
    tr_r = m.target(source, st_r).transpose(0, 1)[:, c_idx].contiguous()
    ft_r = m.interleave(m.lookup(m.tensor(grid_lock, device), st_r)).transpose(0, 1)[:, c_idx].contiguous()
    p_bh = torch.nn.Parameter(m.tensor(bh_fp16.astype(np.float32), device))
    opt_r = torch.optim.Adam([p_bh], lr=0.0006, foreach=False)
    rng_r = np.random.default_rng(1803)
    n_ref = 4 if smoke else 128
    with torch.no_grad():
        b0 = float((pbr7.per_sample_loss_torch(k7.decode_torch(ft_r, p_bh, base_arch), tr_r, "pbr", pbr_weight) * coef).sum(-1).mean())
    for i in range(n_ref):
        ids = torch.as_tensor(rng_r.integers(len(ft_r), size=4096, dtype=np.int64), device=device)
        opt_r.zero_grad(set_to_none=True)
        loss_r = (pbr7.per_sample_loss_torch(k7.decode_torch(ft_r[ids], p_bh, base_arch), tr_r[ids], "pbr", pbr_weight) * coef).sum(-1).mean()
        loss_r.backward()
        opt_r.step()
    cand_bh = p_bh.detach().cpu().numpy().astype("<f2")
    with torch.no_grad():
        b1 = float((pbr7.per_sample_loss_torch(k7.decode_torch(ft_r, m.tensor(cand_bh.astype(np.float32), device), base_arch), tr_r, "pbr", pbr_weight) * coef).sum(-1).mean())
    final_bh = cand_bh if b1 < b0 else bh_fp16
    emit(f"  Stage1 locked BC7(F3..F10) + BaseHead({base_arch}) FP16 (refit {b0:.6g} -> {min(b0, b1):.6g})")
    return sel_words[ANCHOR_MIP:], grid_lock, final_bh


def _fine_shading_metric(layer_z, f3_layer, base_h_fp16, detail_h, device, pbr_weight, max_samples=2048, variant="full"):
    """Exact 4x4 Gauss-Newton shading metric w.r.t. z_hi on F0..F2 conditioned on real BC7(F3)!"""
    n = len(layer_z)
    rng = np.random.default_rng(7700 + n)
    pts_n = min(max_samples, n * n)
    iy = rng.integers(0, n, size=pts_n)
    ix = rng.integers(0, n, size=pts_n)
    uv = np.stack([(ix + 0.5) / n, (iy + 0.5) / n], axis=-1)
    zh_np = layer_z[iy, ix].astype(np.float32)
    zl_np = m.sample(f3_layer, uv).astype(np.float32)

    dev = torch.device(device)
    with torch.enable_grad():
        zh = torch.as_tensor(zh_np, device=dev, dtype=torch.float32).detach().requires_grad_(True)
        zl = torch.as_tensor(zl_np, device=dev, dtype=torch.float32)
        bh = torch.as_tensor(base_h_fp16.astype(np.float32), device=dev)
        dh = torch.as_tensor(np.asarray(detail_h, dtype=np.float32), device=dev)

        y_raw = decode_anchor_torch(zh, zl, bh, dh, 0.0, variant=variant)
        y_post = post_torch(y_raw)
        rad = pbr7.relight_torch(y_post).reshape(len(zh), -1)
        metric = torch.zeros((4, 4), device=dev, dtype=torch.float64)
        nf = float(len(zh))
        for j in range(9):
            g = torch.autograd.grad(y_post[:, j].sum(), zh, retain_graph=True)[0]
            metric += ((1.0 / 9.0) / nf) * (g.double().T @ g.double())
        n_rad = rad.shape[1]
        for j in range(n_rad):
            g = torch.autograd.grad(rad[:, j].sum(), zh, retain_graph=(j < n_rad - 1))[0]
            metric += (float(pbr_weight) / (float(n_rad) * nf)) * (g.double().T @ g.double())
    mat = metric.detach().cpu().numpy()
    mat = 0.5 * (mat + mat.T)
    vals, vecs = np.linalg.eigh(mat)
    floor = max(1e-10, float(vals.max()) * 1e-8)
    return np.sqrt(np.maximum(vals, floor))[:, None] * vecs.T


@torch.no_grad()
def _deploy_fine_levels(fine_flat, locked_coarse_words, locked_grid, base_h_fp16, detail_h, phys, device, smoke, codec, pbr_weight, use_adj=True, variant="full"):
    """Deploy F0..F2 on top of frozen BC7(F3..F10) using Shading-Aware plane + nonlinear 4-color select + adj."""
    coarse_off = int(L.off[ANCHOR_MIP])
    full_g = locked_grid.astype(np.float32).copy()
    full_g[:coarse_off] = fine_flat
    layers = m.split(full_g, L)
    f3_layer = layers[ANCHOR_MIP]
    dh_fp16 = np.asarray(detail_h, dtype=np.float32).astype("<f2")

    banks = []
    for f in range(ANCHOR_MIP):
        u8_img = deploy7._pad4(c.u8(layers[f]))
        base5 = block_bank(u8_img, 5)
        if codec == "fast5":
            banks.append(base5)
        else:
            raw_blk = deploy7._blocks_rgba(layers[f])
            mroot = _fine_shading_metric(layers[f], f3_layer, base_h_fp16, dh_fp16.astype(np.float32), device, pbr_weight, variant=variant)
            nblk = len(raw_blk)
            extra = np.empty((13, nblk, 16), dtype=np.uint8)
            for s0 in range(0, nblk, 8192):
                sl = slice(s0, s0 + 8192)
                extra[0, sl] = plane4.same(base5[0, sl], raw_blk[sl])
                extra[1:, sl] = plane4.planes(raw_blk[sl], mroot).swapaxes(0, 1)
            banks.append(np.concatenate([base5, extra], axis=0))

    fine_words = [b[0].tobytes() for b in banks]
    direct_blob = pack_anchor(b"".join(fine_words + locked_coarse_words), base_h_fp16, dh_fp16, variant=variant)

    g_cur, bh_arr, dh_arr = unpack_anchor(direct_blob, variant=variant)
    uv = deploy7._uv(smoke)
    dims = m.constants(device, L)
    source = p.fit.data_device(phys, device)
    bh_t = m.tensor(bh_arr, device)
    dh_t = m.tensor(dh_arr, device)
    imp_fine = m.tensor(_fine_weights(), device)
    f_idx = torch.as_tensor(FINE_LOD_IDX, device=device)

    feat_hi = torch.empty((len(uv), 6, 4), device=device, dtype=torch.float32)
    feat_lo = torch.empty((len(uv), 4), device=device, dtype=torch.float32)
    truth = torch.empty((len(uv), 6, 9), device=device, dtype=torch.float32)
    g_t = m.tensor(g_cur, device)
    for i in range(0, len(uv), 8192):
        sl = slice(i, i + 8192)
        st = m.stencils(m.tensor(uv[sl], device), dims)
        truth[sl] = m.target(source, st)[f_idx].transpose(0, 1)
        z11 = m.lookup(g_t, st)
        feat_hi[sl] = m.interleave(z11)[f_idx].transpose(0, 1)
        feat_lo[sl] = z11[ANCHOR_MIP]

    sel_words = list(fine_words)
    lod_arr = np.arange(6, dtype=np.float64) / 2.0
    for f in (2, 1, 0):
        n = L.dims[f]
        bank = banks[f]
        k_cand, count = bank.shape[0], bank.shape[1]
        act_ids = [idx for idx, lam in enumerate(lod_arr) if max(0.0, 1.0 - abs(lam - f)) > 0.0]
        act_w = [max(0.0, 1.0 - abs(lod_arr[idx] - f)) for idx in act_ids]
        lods_idx = torch.as_tensor(act_ids, device=device)
        lod_vals = torch.as_tensor([lod_arr[idx] for idx in act_ids], device=device, dtype=torch.float32)[None, None, :]
        trilin_w = torch.as_tensor(act_w, device=device, dtype=torch.float32)[None, None, :, None]
        scale = imp_fine[lods_idx]

        vals_t = m.tensor(np.stack([c.decompress(b.tobytes(), n).reshape(-1, 4) for b in bank], axis=1), device)
        shifts = (vals_t - vals_t[:, :1]) / 256.0
        winners = np.zeros(count, dtype=np.int64)
        chunk = max(256, 24576 // k_cand)

        for rows, blocks, taps, wt in deploy7._groups(uv, n):
            r = torch.as_tensor(rows, device=device)
            stencil = torch.as_tensor(taps, device=device)
            delta_z = (shifts[stencil] * m.tensor(wt, device)[..., None, None]).sum(1)
            costs = []
            for s0 in range(0, len(rows), chunk):
                sl = slice(s0, s0 + chunk)
                pt = r[sl]
                bg = feat_hi[pt[:, None], lods_idx][:, None]
                zl = feat_lo[pt][:, None, None, :].expand(-1, k_cand, len(act_ids), -1)
                cand_zh = bg + delta_z[sl, :, None, :] * trilin_w
                pred = decode_anchor_torch(cand_zh, zl, bh_t, dh_t, lod_vals, variant=variant)
                tgt = truth[pt[:, None], lods_idx]
                tgt_rel = pbr7.relight_torch(tgt)[:, None]
                per = pbr7.per_sample_loss_torch(pred, tgt[:, None], "pbr", pbr_weight, target_relit=tgt_rel)
                costs.append((per * scale).sum(-1))
            cost = torch.cat(costs).cpu().numpy()
            totals = np.stack([np.bincount(blocks, v, minlength=count) for v in cost.T])
            win = totals.argmin(0)
            local = win[blocks]
            winners[blocks] = local
            chosen_dz = delta_z[torch.arange(len(rows), device=device), torch.as_tensor(local, device=device)]
            feat_hi[r[:, None], lods_idx] += chosen_dz[:, None, :] * trilin_w[0]
        sel_words[f] = bank[winners, np.arange(count)].tobytes()

    sel_blob = pack_anchor(b"".join(sel_words + locked_coarse_words), base_h_fp16, dh_fp16, variant=variant)

    if use_adj:
        g_adj, _, _ = unpack_anchor(sel_blob, variant=variant)
        z_layers = [torch.as_tensor(arr, device=device, dtype=torch.float32) for arr in m.split(g_adj, L)]
        phys_layers = [torch.as_tensor(arr, device=device, dtype=torch.float32) for arr in phys]
        w_fine_np = _fine_weights()
        raw_fine = [bytearray(w) for w in sel_words]
        for f in (2, 1, 0):
            n = L.dims[f]
            side = n // 4
            active = deploy7._active_blocks(f, smoke)
            words = np.frombuffer(raw_fine[f], dtype=np.uint8).reshape(-1, 16).copy()
            old = words[active]
            base_xy = np.stack([active % side, active // side], 1) * 4
            sites = (base_xy[:, None] + deploy7._LOCAL[None]).reshape(-1, 2)
            colors = (sites[:, 0] % 2) + 2 * (sites[:, 1] % 2)

            nblk = len(old)
            bank_i = np.empty((nblk, 16, 9, 4), dtype=np.uint8)
            recs_i = np.empty((nblk, 16, 9), dtype=np.uint8)
            for s0 in range(0, nblk, 4096):
                sl = slice(s0, s0 + 4096)
                bank_i[sl], recs_i[sl], _ = plane4.indices(old[sl], full=False)

            offsets_np, coeff_np, slices = deploy7._texel_window(f > 0)
            offsets_t = torch.as_tensor(offsets_np, dtype=torch.float64, device=device)
            coeff_t = torch.as_tensor(coeff_np, dtype=torch.float32, device=device)
            points_t = torch.as_tensor(sites, dtype=torch.long, device=device)
            pal_t = torch.as_tensor(bank_i.reshape(-1, 9, 4), device=device)
            wins = torch.zeros(len(sites), dtype=torch.long, device=device)

            node_lods = np.empty(len(offsets_np), dtype=np.float32)
            node_lods[slices[0]] = float(f)
            node_lods[slices[1]] = float(f) + 0.5
            if f > 0:
                node_lods[slices[2]] = float(f) - 0.5
            node_lods_t = torch.as_tensor(node_lods, device=device)[None, None, :]

            lod_scales = [float(w_fine_np[2 * f]) / 5.0, float(w_fine_np[2 * f + 1]) / 4.0]
            if f > 0:
                lod_scales.append(float(w_fine_np[2 * f - 1]) / 16.0)
            batch = max(16, 262144 // (len(offsets_np) * 9))

            for col in deploy7._COLORS:
                sel_ids = torch.as_tensor(np.flatnonzero(colors == col), device=device)
                for ids in sel_ids.split(batch):
                    if len(ids) == 0:
                        continue
                    pos = points_t[ids]
                    pix = pal_t[ids].to(torch.float32)
                    dz = (pix - pix[:, :1]) / 256.0
                    uv_q = (pos[:, None, :].to(torch.float64) + offsets_t) / float(n)
                    bg_zh = deploy7._sample_2d(z_layers[f], uv_q)
                    zl_q = deploy7._sample_2d(z_layers[ANCHOR_MIP], uv_q)
                    t_phys = deploy7._sample_2d(phys_layers[f], uv_q)
                    sl_hi = slices[1]
                    bg_zh[:, sl_hi] = 0.5 * (bg_zh[:, sl_hi] + deploy7._sample_2d(z_layers[f + 1], uv_q[:, sl_hi]))
                    t_phys[:, sl_hi] = 0.5 * (t_phys[:, sl_hi] + deploy7._sample_2d(phys_layers[f + 1], uv_q[:, sl_hi]))
                    if f > 0:
                        sl_lo = slices[2]
                        bg_zh[:, sl_lo] = 0.5 * (bg_zh[:, sl_lo] + deploy7._sample_2d(z_layers[f - 1], uv_q[:, sl_lo]))
                        t_phys[:, sl_lo] = 0.5 * (t_phys[:, sl_lo] + deploy7._sample_2d(phys_layers[f - 1], uv_q[:, sl_lo]))
                    tr = deploy7._encode_phys(t_phys)
                    tr_rel = pbr7.relight_torch(tr)[:, None]
                    cand_zh = bg_zh[:, None] + dz[:, :, None, :] * coeff_t[None, None, :, None]
                    pred = decode_anchor_torch(cand_zh, zl_q[:, None].expand(-1, 9, -1, -1), bh_t, dh_t, node_lods_t, variant=variant)
                    per = pbr7.per_sample_loss_torch(pred, tr[:, None], "pbr", pbr_weight, target_relit=tr_rel)
                    cost = per.new_zeros((len(ids), 9))
                    for sl_p, sc_p in zip(slices, lod_scales, strict=True):
                        cost = cost + sc_p * per[:, :, sl_p].sum(-1)
                    win = (cost - cost[:, :1]).argmin(-1)
                    wins[ids] = win
                    chosen_u8 = pix[torch.arange(len(ids), device=device), win]
                    z_layers[f][pos[:, 1], pos[:, 0]] = (chosen_u8 - 127.5) / 256.0

            winner = wins.cpu().numpy()
            picked = np.take_along_axis(recs_i, winner.reshape(-1, 16, 1), -1)[..., 0]
            new_w = plane4.write_indices(old, picked)
            words[active] = new_w
            raw_fine[f] = bytearray(words.tobytes())
        adj_blob = pack_anchor(b"".join([bytes(b) for b in raw_fine] + locked_coarse_words), base_h_fp16, dh_fp16, variant=variant)
    else:
        adj_blob = sel_blob

    return direct_blob, sel_blob, adj_blob


def _refit_detail_head(adj_blob, phys, device, smoke, pbr_weight, variant="full"):
    sp = variant_spec(variant)
    grid, bh, dh = unpack_anchor(adj_blob, variant=variant)
    uv = p.pool("refit", smoke)
    dims = m.constants(device, L)
    st = m.stencils(m.tensor(uv, device), dims)
    f_idx = torch.as_tensor(FINE_LOD_IDX, device=device)
    truth = m.target(p.fit.data_device(phys, device), st)[f_idx].transpose(0, 1).contiguous()
    z11 = m.lookup(m.tensor(grid, device), st)
    ft_hi = m.interleave(z11)[f_idx].transpose(0, 1).contiguous()
    ft_lo = z11[ANCHOR_MIP].contiguous()
    bh_t = m.tensor(bh, device)
    imp = m.tensor(_fine_weights(), device)
    lods_t = torch.as_tensor(FINE_LOD_IDX.astype(np.float32) / 2.0, device=device)[None, :]

    p_dh = torch.nn.Parameter(m.tensor(dh, device))
    opt = torch.optim.Adam([p_dh], lr=0.0006, foreach=False)
    rng = np.random.default_rng(1803)
    steps = 4 if smoke else 128

    @torch.no_grad()
    def assess(h_t):
        pred = decode_anchor_torch(ft_hi, ft_lo[:, None, :].expand(-1, 6, -1), bh_t, h_t, lods_t, variant=variant)
        return float((pbr7.per_sample_loss_torch(pred, truth, "pbr", pbr_weight) * imp).sum(-1).mean())

    before = assess(p_dh)
    for i in range(steps):
        ids = torch.as_tensor(rng.integers(len(ft_hi), size=4096, dtype=np.int64), device=device)
        opt.zero_grad(set_to_none=True)
        opt.param_groups[0]["lr"] = 0.0006 * (0.55 + 0.45 * math.cos(math.pi * i / max(1, steps - 1)))
        pred = decode_anchor_torch(ft_hi[ids], ft_lo[ids, None, :].expand(-1, 6, -1), bh_t, p_dh, lods_t, variant=variant)
        loss = (pbr7.per_sample_loss_torch(pred, truth[ids], "pbr", pbr_weight) * imp).sum(-1).mean()
        loss.backward()
        opt.step()
    cand = p_dh.detach().cpu().numpy().astype("<f2")
    after = assess(m.tensor(cand.astype(np.float32), device))
    if after < before:
        return adj_blob[: L.chain + 2 * sp["base_params"]] + cand.tobytes()
    return adj_blob


def train_and_deploy_anchor(folder, phys, device, smoke, codec, pbr_weight, emit, variant="full"):
    """Full FBR-008 pipeline: Stage 1 Lock BC7(F3..F10) -> Stage 2 Residual Train + 2-Round ADMM -> Deploy + Adj + Refit."""
    sp = variant_spec(variant)
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    t0 = perf_counter()

    # Stage 1: Coarse F3..F10 + BaseHead -> REAL locked BC7!
    coarse_words, locked_grid, base_h_fp16 = _stage1_coarse(phys, device, smoke, codec, pbr_weight, emit, variant=variant)
    coarse_off = int(L.off[ANCHOR_MIP])
    coarse_tail_t = m.tensor(locked_grid[coarse_off:].copy(), device)  # FROZEN real BC7(F3..F10)!
    bh_t = m.tensor(base_h_fp16.astype(np.float32), device)

    # Stage 2: Initialize F0..F2 from exact physical residual PCA on top of locked BC7(F3)
    fine_init, dh_init = _init_fine_residual(phys, locked_grid, base_h_fp16, variant=variant)
    fine_param = torch.nn.Parameter(m.tensor(fine_init, device))
    dh_param = torch.nn.Parameter(m.tensor(dh_init, device))

    dims = m.constants(device, L)
    source = p.fit.data_device(phys, device)
    coef_f = m.tensor(_fine_weights(), device)
    f_idx = torch.as_tensor(FINE_LOD_IDX, device=device)
    lods_f = torch.as_tensor(FINE_LOD_IDX.astype(np.float32) / 2.0, device=device)[:, None]

    def _fine_reg(h_t):
        if variant != "full":
            return 0.0
        _, va, vb, uha, ula, _, uhb, ulb, _, _ = split_detail_torch(h_t)
        v_p = 0.5 * (va.square().mean() + vb.square().mean())
        u_p = 0.25 * (uha.square().mean() + ula.square().mean() + uhb.square().mean() + ulb.square().mean())
        return 1e-4 * (v_p + 0.1 * u_p)

    counts = SMOKE_S2 if smoke else COUNTS_S2
    total = sum(counts)
    uv_stream = m.stream(SEED + 8200, smoke, total, L)
    step = 0
    for ph, p_len in enumerate(counts):
        opt = torch.optim.Adam([{"params": [fine_param]}, {"params": [dh_param]}], foreach=False)
        use_pbr = ph >= 2
        for i in range(p_len):
            uv = m.tensor(uv_stream[step], device)
            opt.zero_grad(set_to_none=True)
            full_g = torch.cat((fine_param, coarse_tail_t), dim=0)
            st = m.stencils(uv, dims)
            z11 = m.lookup(full_g, st)
            z_hi = m.interleave(z11)[f_idx]
            z_lo = z11[ANCHOR_MIP].unsqueeze(0).expand(6, -1, -1)
            tgt = m.target(source, st)[f_idx]
            pred = decode_anchor_torch(z_hi, z_lo, bh_t, dh_param, lods_f, variant=variant)
            if use_pbr:
                errs = pbr7.per_sample_loss_torch(pred, tgt, mode="pbr", pbr_weight=pbr_weight).mean(1)
            else:
                errs = (pred - tgt).square().mean((1, 2))
            loss = (coef_f * errs).sum() + _fine_reg(dh_param)
            loss.backward()
            fac = 0.525 + 0.475 * math.cos(math.pi * i / max(1, p_len - 1))
            lr0 = 0.004 if ph == 0 else 0.002
            opt.param_groups[0]["lr"] = lr0 * fac
            opt.param_groups[1]["lr"] = 0.5 * lr0 * fac
            opt.step()
            with torch.no_grad():
                fine_param.clamp_(-m.LIMIT, m.LIMIT)
            step += 1
        emit(f"  Stage2 fine ({variant}) ph={ph} ({step}/{total}) loss={float(loss.detach()):.6g}")

    # Stage 2B: 2-Round Real-BC7 Proximal ADMM on F0..F2 (with F3..F10 locked!)
    cur_fine = fine_param.detach().cpu().numpy().copy()
    cur_dh = dh_param.detach().cpu().numpy().copy()
    dual_u = np.zeros_like(cur_fine, dtype=np.float32)
    admm_sched = (
        (dict(rho=0.25, steps=4 if smoke else 1536, lr_g=0.0015, lr_h=0.0007)),
        (dict(rho=0.60, steps=4 if smoke else 1536, lr_g=0.0010, lr_h=0.0004)),
    )
    for r_idx, cfg in enumerate(admm_sched):
        t_p = perf_counter()
        z_in = np.clip(cur_fine + dual_u, -m.LIMIT, m.LIMIT)
        _, sel_b, _ = _deploy_fine_levels(
            z_in, coarse_words, locked_grid, base_h_fp16, cur_dh, phys, device, smoke, codec, pbr_weight, use_adj=False, variant=variant
        )
        q_full, _, _ = unpack_anchor(sel_b, variant=variant)
        q_fine = q_full[:coarse_off].astype(np.float32)
        gap0 = float(np.sqrt(np.mean((cur_fine - q_fine) ** 2)))
        v_t = m.tensor(np.clip(q_fine - dual_u, -m.LIMIT, m.LIMIT), device)
        v_full = torch.cat((v_t, coarse_tail_t), dim=0)

        pf = torch.nn.Parameter(m.tensor(cur_fine, device))
        pd = torch.nn.Parameter(m.tensor(cur_dh, device))
        opt = torch.optim.Adam([{"params": [pf]}, {"params": [pd]}], foreach=False)
        uv_a = m.stream(SEED + 9300 + 100 * r_idx, smoke, cfg["steps"], L)
        for i in range(cfg["steps"]):
            uv = m.tensor(uv_a[i], device)
            opt.zero_grad(set_to_none=True)
            full_g = torch.cat((pf, coarse_tail_t), dim=0)
            st = m.stencils(uv, dims)
            z11 = m.lookup(full_g, st)
            z_hi = m.interleave(z11)[f_idx]
            z_lo = z11[ANCHOR_MIP].unsqueeze(0).expand(6, -1, -1)
            v_hi = m.interleave(m.lookup(v_full, st))[f_idx]
            pred = decode_anchor_torch(z_hi, z_lo, bh_t, pd, lods_f, variant=variant)
            errs = pbr7.per_sample_loss_torch(pred, m.target(source, st)[f_idx], "pbr", pbr_weight).mean(1)
            prox = (z_hi - v_hi).square().mean((1, 2))
            loss = (coef_f * (errs + 0.5 * cfg["rho"] * prox)).sum() + _fine_reg(pd)
            loss.backward()
            fac = 0.525 + 0.475 * math.cos(math.pi * i / max(1, cfg["steps"] - 1))
            opt.param_groups[0]["lr"] = cfg["lr_g"] * fac
            opt.param_groups[1]["lr"] = cfg["lr_h"] * fac
            opt.step()
            with torch.no_grad():
                pf.clamp_(-m.LIMIT, m.LIMIT)
        cur_fine = pf.detach().cpu().numpy().copy()
        cur_dh = pd.detach().cpu().numpy().copy()
        gap1 = float(np.sqrt(np.mean((cur_fine - q_fine) ** 2)))
        dual_u = np.clip(0.6 * dual_u + 0.5 * (cur_fine - q_fine), -0.04, 0.04).astype("f4")
        emit(f"  Stage2 ADMM ({variant}) r={r_idx+1}/2 ({perf_counter()-t_p:.1f}s) rms(z-q): {gap0:.5f}->{gap1:.5f}")

    # Stage 3: Final Deploy (Shading-Aware plane + adj + FP16 DetailHead refit)
    emit(f"  Stage3 final deploy ({variant}: plane + adj + FP16 refit)")
    dir_b, sel_b, adj_b = _deploy_fine_levels(
        cur_fine, coarse_words, locked_grid, base_h_fp16, cur_dh, phys, device, smoke, codec, pbr_weight, use_adj=True, variant=variant
    )
    refit_b = _refit_detail_head(adj_b, phys, device, smoke, pbr_weight, variant=variant)

    full_float = locked_grid.astype(np.float32).copy()
    full_float[:coarse_off] = cur_fine
    for tag, blob in (("direct", dir_b), ("selected", sel_b), ("adj", adj_b), ("refit", refit_b)):
        atomic(folder / f"{tag}.bin", blob)

    # Evaluate true hardware-order 81-LOD metrics on holdA + holdB + FP16 audit!
    g_ref, bh_ref, dh_ref = unpack_anchor(refit_b, variant=variant)
    g_u8 = (c.u8(full_float).astype(np.float64) - 127.5) / 256.0
    bh_f64 = base_h_fp16.astype(np.float64)
    dh_f64 = cur_dh.astype("<f2").astype(np.float64)

    def _score_split(grid_a, b_a, d_a, uv_s, gt_s, gt_rel_s, fp16_sim=False):
        preds = eval_at_lods_anchor_np(grid_a, b_a, d_a, uv_s, k7.EVAL_LODS, fp16_sim=fp16_sim, variant=variant)
        rows = []
        for idx_l, (pr, tg) in enumerate(zip(preds, gt_s, strict=True)):
            y = m.post(pr)
            err = (y - tg) ** 2
            mse = float(err.mean())
            cos = 4.0 * np.sum((y[:, 3:6] - 0.5) * (tg[:, 3:6] - 0.5), axis=1)
            r_mse = float(((pbr7.relight_np(y) - gt_rel_s[idx_l]) ** 2).mean())
            rows.append([
                float(-10.0 * np.log10(max(mse, 1e-12))),
                mse,
                float(np.percentile(np.degrees(np.arccos(cos.clip(-1.0, 1.0))), 95)),
                *[float(np.sqrt(err[:, j].mean())) for j in (6, slice(0, 3), 7, 8)],
                float(-10.0 * np.log10(max(r_mse, 1e-12))),
                r_mse,
            ])
        return rows

    split_rows = {}
    for key in ("holdA", "holdB"):
        uv_s = plan4.eval_uv(key, smoke)
        gt_s = measure.reference(phys, uv_s)
        gt_rel_s = [pbr7.relight_np(t) for t in gt_s]
        split_rows[key] = _score_split(g_ref, bh_ref, dh_ref, uv_s, gt_s, gt_rel_s)
        if key == "holdA":
            u8_rows = _score_split(g_u8, bh_f64, dh_f64, uv_s, gt_s, gt_rel_s)
            f16_rows = _score_split(g_ref, bh_ref, dh_ref, uv_s, gt_s, gt_rel_s, fp16_sim=True)
            u8_b, ref_b, f16_b = sc.brief(u8_rows), sc.brief(split_rows[key]), sc.brief(f16_rows)
            fp16_drop = ref_b["q35"] - f16_b["q35"]
            u8_q35 = u8_b["q35"]
            bc7_add = ref_b["q35_mse_e6"] - u8_b["q35_mse_e6"]

    a, b = np.asarray(split_rows["holdA"]), np.asarray(split_rows["holdB"])
    pooled = 0.5 * (a + b)
    pooled[:, 0] = -10.0 * np.log10(np.maximum(pooled[:, 1], 1e-12))
    pooled[:, 3:7] = np.sqrt(0.5 * (a[:, 3:7] ** 2 + b[:, 3:7] ** 2))
    pooled[:, 7] = -10.0 * np.log10(np.maximum(pooled[:, 8], 1e-12))
    hs = sc.brief(pooled.tolist())
    seam = dict(l2=float(pooled[16, 0]), l25=float(pooled[20, 0]), l3=float(pooled[24, 0]))
    metrics = dict(
        variant=variant,
        ubo_bytes=sp["ubo_vec4"] * 16,
        q35=hs["q35"], l0=hs["l0"], q02=hs["q02"], far=hs["far"],
        relit_q35=hs["relit_q35"], relit_l0=hs["relit_l0"],
        l0_normal_p95=float(pooled[0, 2]),
        l0_roughness_rmse=float(pooled[0, 3]),
        l0_color_rmse=float(pooled[0, 4]),
        l0_metallic_rmse=float(pooled[0, 5]),
        l0_ao_rmse=float(pooled[0, 6]),
        u8_q35=u8_q35,
        bc7_add_e6=bc7_add,
        fp16_drop_db=fp16_drop,
        seam=seam,
        bytes=len(refit_b),
        seconds=perf_counter() - t0,
    )
    put(folder / "metrics.json", metrics)
    return refit_b, metrics


def decode_anchor_lod0(blob, variant="full"):
    grid, bh, dh = unpack_anchor(blob, variant=variant)
    layers = m.split(grid, L)
    z0 = layers[0]
    f3 = layers[ANCHOR_MIP]
    out = np.empty((1024, 1024, 9), dtype=np.float32)
    xx = (np.arange(1024, dtype=np.float64) + 0.5) / 1024.0
    for y0 in range(0, 1024, 128):
        yy = (np.arange(y0, y0 + 128, dtype=np.float64) + 0.5) / 1024.0
        gx, gy = np.meshgrid(xx, yy)
        uv = np.stack([gx, gy], axis=-1).reshape(-1, 2)
        zl = m.sample(f3, uv)
        zh = z0[y0 : y0 + 128].reshape(-1, 4)
        raw = decode_anchor_np(zh, zl, bh, dh, 0.0, variant=variant)
        out[y0 : y0 + 128] = m.post(raw).reshape(128, 1024, 9)
    return out


def save_rescue_sheet(out_path, name, gt_enc, bc7_enc, casc8_enc, anchor_enc, m_bc7, m_c8, m_anc, tag_label="SameChain F3-8D"):
    """Side-by-side 1:1 visual comparison: GT | 3xBC7 (4.19MB) | 1-Fetch casc8_admm (1.40MB) | Same-Chain Anchor-F3!"""
    if name == "uv_atlas_4in1":
        y0, x0 = 320, 320
    elif name == "ortho_decal_hell":
        y0, x0 = 155, 420
    else:
        y0, x0 = 256, 256
    sz = 384
    sl = (slice(y0, y0 + sz), slice(x0, x0 + sz))

    gt_rel = stress7._render_preview_tile(gt_enc)[sl]
    cols = [
        ("Ground Truth", gt_enc[sl], gt_rel),
        (f"3xBC7 (4.19MB | Q35 {m_bc7['q35']:.1f} n0 {m_bc7['l0_normal_p95']:.1f}d)", bc7_enc[sl], stress7._render_preview_tile(bc7_enc)[sl]),
        (f"1-Fetch casc8 (1.40MB | Q35 {m_c8['q35']:.1f} n0 {m_c8['l0_normal_p95']:.1f}d)", casc8_enc[sl], stress7._render_preview_tile(casc8_enc)[sl]),
        (f"{tag_label} (1.40MB | Q35 {m_anc['q35']:.1f} n0 {m_anc['l0_normal_p95']:.1f}d)", anchor_enc[sl], stress7._render_preview_tile(anchor_enc)[sl]),
    ]
    pad, lbl = 8, 26
    rows_labels = ["GGX Relit (1:1 crop)", "Albedo sRGB", "Normal Map", "8x Relit Error (black=0)"]
    canvas = Image.new("RGB", (len(cols) * sz + (len(cols) + 1) * pad, lbl + 4 * (sz + pad) + pad), (22, 22, 26))
    draw = ImageDraw.Draw(canvas)
    for ci, (title, enc_c, rel_c) in enumerate(cols):
        px = pad + ci * (sz + pad)
        draw.text((px + 4, 5), title, fill=(240, 240, 240))
        alb = (np.clip(enc_c[..., :3], 0, 1) * 255.0).astype(np.uint8)
        nrm = (np.clip(enc_c[..., 3:6], 0, 1) * 255.0).astype(np.uint8)
        err = np.abs(rel_c.astype(np.float32) - gt_rel.astype(np.float32)).mean(-1) * 8.0
        hm = np.stack([np.clip(err, 0, 255), np.clip(err * 0.45, 0, 255), np.clip((err - 128) * 1.5, 0, 255)], axis=-1).astype(np.uint8)
        for ri, tile in enumerate([rel_c, alb, nrm, hm]):
            py = lbl + ri * (sz + pad)
            canvas.paste(Image.fromarray(tile), (px, py))
            if ci == 0:
                draw.text((px + 4, py + 4), rows_labels[ri], fill=(255, 255, 160))
    canvas.save(out_path)


def save_variants_sheet(out_path, name, gt_enc, entries):
    """Multi-column 1:1 visual comparison across arbitrary (title, enc) entries."""
    if name == "uv_atlas_4in1":
        y0, x0 = 320, 320
    elif name == "ortho_decal_hell":
        y0, x0 = 155, 420
    else:
        y0, x0 = 256, 256
    sz = 384
    sl = (slice(y0, y0 + sz), slice(x0, x0 + sz))
    gt_rel = stress7._render_preview_tile(gt_enc)[sl]
    cols = [("Ground Truth", gt_enc[sl], gt_rel)]
    for title, enc in entries:
        cols.append((title, enc[sl], stress7._render_preview_tile(enc)[sl]))
    pad, lbl = 8, 26
    rows_labels = ["GGX Relit (1:1 crop)", "Albedo sRGB", "Normal Map", "8x Relit Error (black=0)"]
    canvas = Image.new("RGB", (len(cols) * sz + (len(cols) + 1) * pad, lbl + 4 * (sz + pad) + pad), (22, 22, 26))
    draw = ImageDraw.Draw(canvas)
    for ci, (title, enc_c, rel_c) in enumerate(cols):
        px = pad + ci * (sz + pad)
        draw.text((px + 4, 5), title, fill=(240, 240, 240))
        alb = (np.clip(enc_c[..., :3], 0, 1) * 255.0).astype(np.uint8)
        nrm = (np.clip(enc_c[..., 3:6], 0, 1) * 255.0).astype(np.uint8)
        err = np.abs(rel_c.astype(np.float32) - gt_rel.astype(np.float32)).mean(-1) * 8.0
        hm = np.stack([np.clip(err, 0, 255), np.clip(err * 0.45, 0, 255), np.clip((err - 128) * 1.5, 0, 255)], axis=-1).astype(np.uint8)
        for ri, tile in enumerate([rel_c, alb, nrm, hm]):
            py = lbl + ri * (sz + pad)
            canvas.paste(Image.fromarray(tile), (px, py))
            if ci == 0:
                draw.text((px + 4, py + 4), rows_labels[ri], fill=(255, 255, 160))
    canvas.save(out_path)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--work", type=Path, default=PC / "runs/fbr008_anchor_f3")
    ap.add_argument("--materials", default="ortho_decal_hell,uv_atlas_4in1,weave")
    ap.add_argument("--variant", default="full", choices=tuple(VARIANTS))
    ap.add_argument("--codec", default="plane", choices=deploy7.CODECS)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    emit = lambda msg: print(msg, flush=True)
    mats = [x.strip() for x in args.materials.split(",") if x.strip()]
    args.work.mkdir(parents=True, exist_ok=True)
    vis_dir = args.work / "visuals"
    vis_dir.mkdir(parents=True, exist_ok=True)
    glsl_name = "anchor_f3.glsl" if args.variant == "full" else f"anchor_f3_{args.variant}.glsl"
    atomic(args.work / glsl_name, shader_core_anchor(args.variant).encode("utf-8"))

    stress_phys = stress7.load_stress_materials(REPO / "datasets/pbr_exp003/raw", PC / "runs/exp025/assets")
    results = {}
    t_all = perf_counter()
    sub_dir = (f"smoke_{args.variant}" if args.variant != "full" else "smoke") if args.smoke else args.variant

    for idx, name in enumerate(mats, 1):
        emit(f"\n=== [{idx}/{len(mats)}] FBR-008 Same-Chain Anchor-F3 ({args.variant}): {name} ===")
        phys = stress_phys[name] if name in stress_phys else p.source(name, PC / "runs/exp025/assets")
        m_dir = args.work / sub_dir / name
        blob, mt = train_and_deploy_anchor(m_dir, phys, args.device, args.smoke, args.codec, 1.0, emit, variant=args.variant)
        results[name] = mt
        emit(
            f"  RESULT {name} ({args.variant}, UBO={mt['ubo_bytes']}B): Q35={mt['q35']:.3f} L0={mt['l0']:.2f} n0={mt['l0_normal_p95']:.2f}d "
            f"alb={mt['l0_color_rmse']:.4f} relQ35={mt['relit_q35']:.2f} relL0={mt['relit_l0']:.2f} "
            f"| seam(L2={mt['seam']['l2']:.2f}, L2.5={mt['seam']['l25']:.2f}, L3={mt['seam']['l3']:.2f}) "
            f"| u8={mt['u8_q35']:.2f} bc7Add={mt['bc7_add_e6']:.1f} f16d={mt['fp16_drop_db']:.3f}"
        )

        # Save side-by-side comparison vs existing FBR-007 1-fetch casc8 & 3xBC7 when available!
        if not args.smoke:
            bc7_m, bc7_lod0 = stress7.eval_3x_bc7(phys, True)
            c8_blob_path = PC / "runs/fbr007_stress/full/cases" / name / "casc8_admm/refit.bin"
            c8_sum_path = PC / "runs/fbr007_stress/summary.json"
            if not c8_blob_path.is_file():
                c8_blob_path = PC / "runs/fbr007_diag5/full/cases" / name / "casc8_pbr/refit.bin"
                c8_sum_path = PC / "runs/fbr007_diag5/quality/manifest.json"
            if c8_blob_path.is_file() and c8_sum_path.is_file():
                c8_enc = stress7.decode_full_lod0(c8_blob_path.read_bytes(), "casc8")
                doc = read(c8_sum_path)
                if "summary" in doc and name in doc["summary"]["by_material"]:
                    row_m = doc["summary"]["by_material"][name]
                    m_c8 = row_m.get("casc8_admm", row_m.get("casc8_pbr"))
                    if "bc7_3x" in doc and name in doc["bc7_3x"]:
                        bc7_m = doc["bc7_3x"][name]
                else:
                    m_c8 = doc["summary"]["by_material"][name]["casc8_pbr"]
                anc_enc = decode_anchor_lod0(blob, variant=args.variant)
                suffix = "rescue" if args.variant == "full" else f"rescue_{args.variant}"
                save_rescue_sheet(
                    vis_dir / f"{name}_{suffix}.png", name, m.encode(phys[0]),
                    bc7_lod0, c8_enc, anc_enc, bc7_m, m_c8, mt,
                    tag_label=f"SameChain F3-{args.variant}",
                )
                emit(f"  Saved rescue comparison -> {vis_dir / f'{name}_{suffix}.png'}")
        gc.collect()
        if torch.device(args.device).type == "cuda":
            torch.cuda.empty_cache()

    sum_name = "summary.json" if args.variant == "full" else f"summary_{args.variant}.json"
    put(args.work / sum_name, dict(variant=args.variant, seconds=perf_counter() - t_all, results=results))
    emit(f"\nDone in {(perf_counter() - t_all)/60.0:.1f} min -> {args.work / sum_name}")


if __name__ == "__main__":
    main()
