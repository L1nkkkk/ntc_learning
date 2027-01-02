"""FBR-008 Controlled A/B Experiment: 9-Channel Output vs 8-Channel Output (2-Ch Normal Nx,Ny -> Nz=sqrt(1-Nx^2-Ny^2)).

Compares 9ch vs 8ch apples-to-apples (identical seeds, PBR relighting loss, Shading-Aware plane BC7,
per-texel adj, FP16 refit, and paired Williams-balanced Godot 4.7.2 Vulkan 1440p Compute + Sponza Render):
- 1-fetch architectures: `pure_pbr`, `res4_pbr`, `casc8_pbr` (and `casc8_admm` on stress material)
- 2-fetch single-chain anchor architectures: `anchor_f3_linear`, `anchor_f3_full`
"""

import argparse
import gc
import json
import math
from pathlib import Path
import statistics
import sys
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
PC = HERE.parent
REPO = PC.parent
sys.path[:0] = [str(HERE)] + [str(PC / d) for d in ("fbr007", "fbr006", "fbr005", "fbr004", "fbr003")]

import anchor8 as a8
import common7 as k7
from common7 import L, SEED, SHA, atomic, c, m, p, put, read, require, signature
from codec3 import block_bank
import deploy7
import learn7
import measures3 as measure
import native3 as n
import native5 as n5
import native7 as n7
import native8 as n8
import pbr7
import plan4
import plane4
import score7 as sc
import stress7

# Indices of the 8 predicted channels inside the 9-channel physical representation (drops ch 5 = Nz)
CH8_IDX = (0, 1, 2, 3, 4, 6, 7, 8)
CH8_IDX_NP = np.asarray(CH8_IDX, dtype=np.int64)

SPECS_8CH = {
    "pure":             dict(kind="single", params=40,  ubo_vec4=10, dot4=8),
    "pure_res4":        dict(kind="single", params=92,  ubo_vec4=23, dot4=20),
    "casc8":            dict(kind="single", params=152, ubo_vec4=38, dot4=33),
    "anchor_f3_linear": dict(kind="anchor", base_arch="pure",      base_params=40, detail_params=40,  ubo_vec4=20, dot4=16),
    "anchor_f3_full":   dict(kind="anchor", base_arch="pure_res4", base_params=92, detail_params=176, ubo_vec4=67, dot4=59),
}


def post8_torch(u):
    """Differentiable 8ch -> 9ch physical post-processing: Nz = sqrt(max(1 - Nx^2 - Ny^2, 0))."""
    a = u[..., 0:3].clamp(0.0, 1.0)
    nxy = 2.0 * u[..., 3:5].clamp(0.0, 1.0) - 1.0
    r2 = (nxy * nxy).sum(dim=-1, keepdim=True)
    # Safe finite gradient everywhere (never differentiates sqrt(0)), exact 0 when r2 >= 1.0
    nz = torch.where(r2 < 1.0, torch.sqrt((1.0 - r2).clamp_min(1.0e-6)), torch.zeros_like(r2))
    b = torch.cat((0.5 + 0.5 * nxy, 0.5 + 0.5 * nz), dim=-1)
    orm = u[..., 5:8].clamp(0.0, 1.0)
    return torch.cat((a, b, orm), dim=-1)


def post8_np(u):
    """Independent FP64 8ch -> 9ch physical post-processing matching exact GPU shader."""
    x = np.asarray(u, dtype=np.float64)
    a = np.clip(x[..., 0:3], 0.0, 1.0)
    nxy = 2.0 * np.clip(x[..., 3:5], 0.0, 1.0) - 1.0
    r2 = np.sum(nxy * nxy, axis=-1, keepdims=True)
    nz = np.sqrt(np.maximum(1.0 - r2, 0.0))
    b = np.concatenate((0.5 + 0.5 * nxy, 0.5 + 0.5 * nz), axis=-1)
    orm = np.clip(x[..., 5:8], 0.0, 1.0)
    return np.concatenate((a, b, orm), axis=-1)


def per_sample_loss_8ch_torch(raw8, target9, pbr_weight=1.0, target_relit=None):
    """Exact same 9-channel physical MSE + Cook-Torrance GGX relighting loss as pbr7 (`mode='pbr'`)."""
    pred9 = post8_torch(raw8)
    ch_mse = (pred9 - target9).square().mean(dim=-1)
    if pbr_weight <= 0.0:
        return ch_mse
    tgt_r = pbr7.relight_torch(target9) if target_relit is None else target_relit
    rel_mse = (pbr7.relight_torch(pred9) - tgt_r).square().mean(dim=(-2, -1))
    return ch_mse + float(pbr_weight) * rel_mse


# ---------------------------------------------------------------------------
# 1-Fetch 8-Channel Decoders: pure, pure_res4, casc8
# ---------------------------------------------------------------------------

def split_single8_torch(h, arch):
    if arch == "pure":
        require(h.ndim == 1 and h.numel() == 40, "bad pure8 head")
        return h[0:32].view(8, 4), h[32:40]
    if arch == "pure_res4":
        require(h.ndim == 1 and h.numel() == 92, "bad res4_8 head")
        return h[0:32].view(8, 4), h[32:64].view(8, 4), h[64:80].view(4, 4), h[80:84], h[84:92]
    require(arch == "casc8" and h.ndim == 1 and h.numel() == 152, "bad casc8_8 head")
    return (
        h[0:32].view(8, 4),      # W
        h[32:52].view(5, 4),     # V_ana
        h[52:72].view(5, 4),     # V_anb
        h[72:84].view(3, 4),     # V_m
        h[84:100].view(4, 4),    # U1a
        h[100:104],              # c1a
        h[104:120].view(4, 4),   # U1b
        h[120:124],              # c1b
        h[124:140].view(4, 4),   # Um
        h[140:144],              # cm
        h[144:152],              # b
    )


def decode_single8_torch(z, h, arch):
    if arch == "pure":
        w, b = split_single8_torch(h, arch)
        return z @ w.T + b
    if arch == "pure_res4":
        w, v, u, cb, b = split_single8_torch(h, arch)
        hid = torch.relu(z @ u.T + cb)
        return z @ w.T + hid @ v.T + b
    w, v_ana, v_anb, v_m, u1a, c1a, u1b, c1b, um, cm, b = split_single8_torch(h, arch)
    h1a = torch.relu(z @ u1a.T + c1a)
    h1b = torch.relu(z @ u1b.T + c1b)
    y_an = z @ w[:5].T + h1a @ v_ana.T + h1b @ v_anb.T + b[:5]
    a_hat = y_an[..., :3].clamp(0.0, 1.0)
    q = torch.cat((a_hat, z[..., 3:4]), dim=-1)
    hm = torch.relu(q @ um.T + cm)
    y_orm = z @ w[5:].T + hm @ v_m.T + b[5:]
    return torch.cat((y_an, y_orm), dim=-1)


def decode_single8_np(z, h, arch, fp16_sim=False):
    if fp16_sim:
        x = np.asarray(z, dtype=np.float16)
        hf = np.asarray(h, dtype=np.float16).reshape(-1)
        if arch == "pure":
            return ((x @ hf[0:32].reshape(8, 4).T).astype(np.float16) + hf[32:40]).astype(np.float64)
        if arch == "pure_res4":
            w, v, u, cb, b = hf[0:32].reshape(8, 4), hf[32:64].reshape(8, 4), hf[64:80].reshape(4, 4), hf[80:84], hf[84:92]
            hid = np.maximum(((x @ u.T).astype(np.float16) + cb).astype(np.float16), np.float16(0.0))
            return ((x @ w.T).astype(np.float16) + (hid @ v.T).astype(np.float16) + b).astype(np.float64)
        w = hf[0:32].reshape(8, 4)
        v_ana, v_anb, v_m = hf[32:52].reshape(5, 4), hf[52:72].reshape(5, 4), hf[72:84].reshape(3, 4)
        u1a, c1a = hf[84:100].reshape(4, 4), hf[100:104]
        u1b, c1b = hf[104:120].reshape(4, 4), hf[120:124]
        um, cm, b = hf[124:140].reshape(4, 4), hf[140:144], hf[144:152]
        h1a = np.maximum(((x @ u1a.T).astype(np.float16) + c1a).astype(np.float16), np.float16(0.0))
        h1b = np.maximum(((x @ u1b.T).astype(np.float16) + c1b).astype(np.float16), np.float16(0.0))
        y_an = ((x @ w[:5].T).astype(np.float16) + (h1a @ v_ana.T).astype(np.float16) + (h1b @ v_anb.T).astype(np.float16) + b[:5]).astype(np.float16)
        a_hat = np.clip(y_an[..., :3], np.float16(0.0), np.float16(1.0))
        q = np.concatenate((a_hat, x[..., 3:4]), axis=-1)
        hm = np.maximum(((q @ um.T).astype(np.float16) + cm).astype(np.float16), np.float16(0.0))
        y_orm = ((x @ w[5:].T).astype(np.float16) + (hm @ v_m.T).astype(np.float16) + b[5:]).astype(np.float16)
        return np.concatenate((y_an, y_orm), axis=-1).astype(np.float64)

    x = np.asarray(z, dtype=np.float64)
    hf = np.asarray(h, dtype=np.float64).reshape(-1)
    if arch == "pure":
        return x @ hf[0:32].reshape(8, 4).T + hf[32:40]
    if arch == "pure_res4":
        w, v, u, cb, b = hf[0:32].reshape(8, 4), hf[32:64].reshape(8, 4), hf[64:80].reshape(4, 4), hf[80:84], hf[84:92]
        hid = np.maximum(x @ u.T + cb, 0.0)
        return x @ w.T + hid @ v.T + b
    w = hf[0:32].reshape(8, 4)
    v_ana, v_anb, v_m = hf[32:52].reshape(5, 4), hf[52:72].reshape(5, 4), hf[72:84].reshape(3, 4)
    u1a, c1a = hf[84:100].reshape(4, 4), hf[100:104]
    u1b, c1b = hf[104:120].reshape(4, 4), hf[120:124]
    um, cm, b = hf[124:140].reshape(4, 4), hf[140:144], hf[144:152]
    h1a = np.maximum(x @ u1a.T + c1a, 0.0)
    h1b = np.maximum(x @ u1b.T + c1b, 0.0)
    y_an = x @ w[:5].T + h1a @ v_ana.T + h1b @ v_anb.T + b[:5]
    a_hat = np.clip(y_an[..., :3], 0.0, 1.0)
    q = np.concatenate((a_hat, x[..., 3:4]), axis=-1)
    hm = np.maximum(q @ um.T + cm, 0.0)
    y_orm = x @ w[5:].T + hm @ v_m.T + b[5:]
    return np.concatenate((y_an, y_orm), axis=-1)


def eval_single8_np(grid, head, uv, arch, lods=k7.EVAL_LODS, fp16_sim=False):
    z11 = k7.trilinear_features_np(grid, uv)
    lam = np.asarray(lods, dtype=np.float64)
    lo = np.floor(lam).astype(np.int64).clip(0, 10)
    hi = np.minimum(lo + 1, 10)
    frac = (lam - lo)[:, None, None]
    z_lod = (1.0 - frac) * z11[lo] + frac * z11[hi]
    return decode_single8_np(z_lod, head, arch, fp16_sim=fp16_sim)


# ---------------------------------------------------------------------------
# 2-Fetch Single-Chain Anchor-F3 8-Channel Decoders: linear & full
# ---------------------------------------------------------------------------

def split_anchor_detail8_torch(dh, tag):
    if tag == "anchor_f3_linear":
        require(dh.ndim == 1 and dh.numel() == 40, "bad anchor_f3_linear 8ch detail")
        return dh[0:32].view(8, 4), dh[32:40]
    require(tag == "anchor_f3_full" and dh.ndim == 1 and dh.numel() == 176, "bad anchor_f3_full 8ch detail")
    return (
        dh[0:32].view(8, 4),      # W_hi
        dh[32:64].view(8, 4),     # V_a
        dh[64:96].view(8, 4),     # V_b
        dh[96:112].view(4, 4),    # Uh_a
        dh[112:128].view(4, 4),   # Ul_a
        dh[128:132],              # ca
        dh[132:148].view(4, 4),   # Uh_b
        dh[148:164].view(4, 4),   # Ul_b
        dh[164:168],              # cb
        dh[168:176],              # b_hi
    )


def decode_anchor8_torch(z_hi, z_lo, base_h, detail_h, lods, tag):
    sp = SPECS_8CH[tag]
    y_base = decode_single8_torch(z_lo, base_h, sp["base_arch"])
    if tag == "anchor_f3_full":
        w_hi, va, vb, uha, ula, ca, uhb, ulb, cb, b_hi = split_anchor_detail8_torch(detail_h, tag)
        ha = torch.relu(z_hi @ uha.T + z_lo @ ula.T + ca)
        hb = torch.relu(z_hi @ uhb.T + z_lo @ ulb.T + cb)
        delta = z_hi @ w_hi.T + ha @ va.T + hb @ vb.T + b_hi
    else:
        w_hi, b_hi = split_anchor_detail8_torch(detail_h, tag)
        delta = z_hi @ w_hi.T + b_hi
    w = (float(a8.ANCHOR_MIP) - torch.as_tensor(lods, device=z_hi.device, dtype=z_hi.dtype)).clamp(0.0, 1.0)
    while w.ndim < y_base.ndim:
        w = w.unsqueeze(-1)
    return y_base + w * delta


def decode_anchor8_np(z_hi, z_lo, base_h, detail_h, lods, tag, fp16_sim=False):
    sp = SPECS_8CH[tag]
    if fp16_sim:
        xh, xl = np.asarray(z_hi, dtype=np.float16), np.asarray(z_lo, dtype=np.float16)
        yb = decode_single8_np(xl, base_h, sp["base_arch"], fp16_sim=True).astype(np.float16)
        dh = np.asarray(detail_h, dtype=np.float16).reshape(-1)
        if tag == "anchor_f3_full":
            w_hi, va, vb = dh[0:32].reshape(8, 4), dh[32:64].reshape(8, 4), dh[64:96].reshape(8, 4)
            uha, ula, ca = dh[96:112].reshape(4, 4), dh[112:128].reshape(4, 4), dh[128:132]
            uhb, ulb, cb = dh[132:148].reshape(4, 4), dh[148:164].reshape(4, 4), dh[164:168]
            b_hi = dh[168:176]
            ha = np.maximum(((xh @ uha.T).astype(np.float16) + (xl @ ula.T).astype(np.float16) + ca).astype(np.float16), np.float16(0.0))
            hb = np.maximum(((xh @ uhb.T).astype(np.float16) + (xl @ ulb.T).astype(np.float16) + cb).astype(np.float16), np.float16(0.0))
            delta = ((xh @ w_hi.T).astype(np.float16) + (ha @ va.T).astype(np.float16) + (hb @ vb.T).astype(np.float16) + b_hi).astype(np.float16)
        else:
            delta = ((xh @ dh[0:32].reshape(8, 4).T).astype(np.float16) + dh[32:40]).astype(np.float16)
        w = np.clip(float(a8.ANCHOR_MIP) - np.asarray(lods, dtype=np.float64), 0.0, 1.0).astype(np.float16)
        while w.ndim < yb.ndim:
            w = w[..., None]
        return (yb + (w * delta).astype(np.float16)).astype(np.float64)

    xh, xl = np.asarray(z_hi, dtype=np.float64), np.asarray(z_lo, dtype=np.float64)
    yb = decode_single8_np(xl, base_h, sp["base_arch"], fp16_sim=False)
    dh = np.asarray(detail_h, dtype=np.float64).reshape(-1)
    if tag == "anchor_f3_full":
        w_hi, va, vb = dh[0:32].reshape(8, 4), dh[32:64].reshape(8, 4), dh[64:96].reshape(8, 4)
        uha, ula, ca = dh[96:112].reshape(4, 4), dh[112:128].reshape(4, 4), dh[128:132]
        uhb, ulb, cb = dh[132:148].reshape(4, 4), dh[148:164].reshape(4, 4), dh[164:168]
        b_hi = dh[168:176]
        ha = np.maximum(xh @ uha.T + xl @ ula.T + ca, 0.0)
        hb = np.maximum(xh @ uhb.T + xl @ ulb.T + cb, 0.0)
        delta = xh @ w_hi.T + ha @ va.T + hb @ vb.T + b_hi
    else:
        delta = xh @ dh[0:32].reshape(8, 4).T + dh[32:40]
    w = np.clip(float(a8.ANCHOR_MIP) - np.asarray(lods, dtype=np.float64), 0.0, 1.0)
    while w.ndim < yb.ndim:
        w = w[..., None]
    return yb + w * delta


def eval_anchor8_np(grid, bh, dh, uv, tag, lods=k7.EVAL_LODS, fp16_sim=False):
    z11 = k7.trilinear_features_np(grid, uv)
    lam = np.asarray(lods, dtype=np.float64)
    lo_hi = np.floor(lam).astype(np.int64).clip(0, 10)
    hi_hi = np.minimum(lo_hi + 1, 10)
    frac_hi = (lam - lo_hi)[:, None, None]
    z_hi = (1.0 - frac_hi) * z11[lo_hi] + frac_hi * z11[hi_hi]

    lam_lo = np.maximum(lam, float(a8.ANCHOR_MIP))
    lo_lo = np.floor(lam_lo).astype(np.int64).clip(0, 10)
    hi_lo = np.minimum(lo_lo + 1, 10)
    frac_lo = (lam_lo - lo_lo)[:, None, None]
    z_lo = (1.0 - frac_lo) * z11[lo_lo] + frac_lo * z11[hi_lo]
    return decode_anchor8_np(z_hi, z_lo, bh, dh, lam[:, None], tag, fp16_sim=fp16_sim)


# ---------------------------------------------------------------------------
# Pack / Unpack / UBO (ZERO wasted padding floats for all 8ch arches!)
# ---------------------------------------------------------------------------

def pack8(bc7_chain, head_arr, tag):
    sp = SPECS_8CH[tag]
    n_p = sp["params"] if sp["kind"] == "single" else sp["base_params"] + sp["detail_params"]
    require(len(bc7_chain) == L.chain, "BC7 chain len mismatch")
    half = np.asarray(head_arr, dtype="<f2").reshape(-1)
    require(half.size == n_p and np.isfinite(half).all(), f"bad 8ch head for {tag}")
    return bc7_chain + half.tobytes()


def unpack8(blob, tag):
    sp = SPECS_8CH[tag]
    n_p = sp["params"] if sp["kind"] == "single" else sp["base_params"] + sp["detail_params"]
    require(len(blob) == L.chain + 2 * n_p, f"bad 8ch blob len for {tag}")
    ends = np.cumsum((0, *L.sizes))
    require(np.all(np.frombuffer(blob[:L.chain], "u1")[::16] != 0), "reserved BC7 mode")
    grid = c.unpack([blob[a:b] for a, b in zip(ends, ends[1:])], L)
    h = np.frombuffer(blob[L.chain:], "<f2").astype(np.float64)
    if sp["kind"] == "single":
        return grid, h
    bp = sp["base_params"]
    return grid, h[:bp], h[bp:]


def pack_ubo8(blob, tag):
    sp = SPECS_8CH[tag]
    n_p = sp["params"] if sp["kind"] == "single" else sp["base_params"] + sp["detail_params"]
    require(n_p == sp["ubo_vec4"] * 4, "8ch must be exact vec4-aligned with zero padding!")
    h = np.frombuffer(blob[L.chain:], "<f2").astype("<f4")
    require(h.size == n_p and np.isfinite(h).all(), f"bad 8ch UBO for {tag}")
    return h.tobytes()


# ---------------------------------------------------------------------------
# Exact GLSL Shaders for 8-Channel Output (2-Ch Normal -> Nz = sqrt(max(1 - dot(nxy,nxy), 0)))
# ---------------------------------------------------------------------------

def decoder8_glsl(tag, raw=False, aniso=False):
    sp = SPECS_8CH[tag]
    if sp["kind"] == "single":
        fetch = "texture(atlas, p)" if aniso else "textureLod(atlas, p, l)"
        if tag == "pure":
            body = f"""    float l = clamp(lod, 0.0, 10.0);
    vec4 z = ({fetch} - 0.5) * (255.0 / 256.0);
    for (int j = 0; j < 8; j++) {{
        y[j] = dot(weights[j], z) + weights[8 + j / 4][j % 4];
    }}"""
        elif tag == "pure_res4":
            body = f"""    float l = clamp(lod, 0.0, 10.0);
    vec4 z = ({fetch} - 0.5) * (255.0 / 256.0);
    vec4 h = max(vec4(
        dot(weights[16], z), dot(weights[17], z), dot(weights[18], z), dot(weights[19], z)
    ) + weights[20], vec4(0.0));
    for (int j = 0; j < 8; j++) {{
        y[j] = dot(weights[j], z) + dot(weights[8 + j], h) + weights[21 + j / 4][j % 4];
    }}"""
        else:  # casc8
            body = f"""    float l = clamp(lod, 0.0, 10.0);
    vec4 z = ({fetch} - 0.5) * (255.0 / 256.0);
    vec4 h1a = max(vec4(
        dot(weights[21], z), dot(weights[22], z), dot(weights[23], z), dot(weights[24], z)
    ) + weights[25], vec4(0.0));
    vec4 h1b = max(vec4(
        dot(weights[26], z), dot(weights[27], z), dot(weights[28], z), dot(weights[29], z)
    ) + weights[30], vec4(0.0));
    for (int j = 0; j < 5; j++) {{
        y[j] = dot(weights[j], z) + dot(weights[8 + j], h1a) + dot(weights[13 + j], h1b) + weights[36 + j / 4][j % 4];
    }}
    vec3 a_hat = clamp(vec3(y[0], y[1], y[2]), 0.0, 1.0);
    vec4 q = vec4(a_hat, z.w);
    vec4 hm = max(vec4(
        dot(weights[31], q), dot(weights[32], q), dot(weights[33], q), dot(weights[34], q)
    ) + weights[35], vec4(0.0));
    for (int j = 5; j < 8; j++) {{
        y[j] = dot(weights[j], z) + dot(weights[13 + j], hm) + weights[36 + j / 4][j % 4];
    }}"""
    else:
        if aniso:
            fetch_block = f"""    vec2 px = dFdx(p) * source_side;
    vec2 py = dFdy(p) * source_side;
    float m00 = px.x * px.x + py.x * py.x;
    float m11 = px.y * px.y + py.y * py.y;
    float m01 = px.x * px.y + py.x * py.y;
    float tr = m00 + m11;
    float diff = m00 - m11;
    float disc = sqrt(max(diff * diff + 4.0 * m01 * m01, 0.0));
    float major = sqrt(max(0.5 * (tr + disc), 1e-10));
    float minor = sqrt(max(0.5 * (tr - disc), 1e-10));
    float l = clamp(log2(max(minor, major * 0.25)), 0.0, 10.0);
    vec2 e_maj = (disc > 1e-8)
        ? normalize((diff >= 0.0) ? vec2(0.5 * (diff + disc), m01) : vec2(m01, 0.5 * (disc - diff)))
        : vec2(1.0, 0.0);
    vec2 e_min = vec2(-e_maj.y, e_maj.x);
    vec2 dx_lo = e_maj * (max(major, {float(1 << a8.ANCHOR_MIP):.1f}) / source_side);
    vec2 dy_lo = e_min * (max(minor, {float(1 << a8.ANCHOR_MIP):.1f}) / source_side);
    vec4 zh = (texture(atlas, p) - 0.5) * (255.0 / 256.0);
    vec4 zl = (textureGrad(atlas, p, dx_lo, dy_lo) - 0.5) * (255.0 / 256.0);"""
        else:
            fetch_block = f"""    float l = clamp(lod, 0.0, 10.0);
    vec4 zh = (textureLod(atlas, p, l) - 0.5) * (255.0 / 256.0);
    vec4 zl = (textureLod(atlas, p, max(l, {float(a8.ANCHOR_MIP):.1f})) - 0.5) * (255.0 / 256.0);"""

        if tag == "anchor_f3_linear":
            math_block = f"""    float w = clamp({float(a8.ANCHOR_MIP):.1f} - l, 0.0, 1.0);
    for (int j = 0; j < 8; j++) {{
        float yb = dot(weights[j], zl) + weights[8 + j / 4][j % 4];
        float yd = dot(weights[10 + j], zh) + weights[18 + j / 4][j % 4];
        y[j] = yb + w * yd;
    }}"""
        else:  # anchor_f3_full
            math_block = f"""    vec4 h0 = max(vec4(
        dot(weights[16], zl), dot(weights[17], zl), dot(weights[18], zl), dot(weights[19], zl)
    ) + weights[20], vec4(0.0));
    vec4 ha = max(vec4(
        dot(weights[47], zh) + dot(weights[51], zl),
        dot(weights[48], zh) + dot(weights[52], zl),
        dot(weights[49], zh) + dot(weights[53], zl),
        dot(weights[50], zh) + dot(weights[54], zl)
    ) + weights[55], vec4(0.0));
    vec4 hb = max(vec4(
        dot(weights[56], zh) + dot(weights[60], zl),
        dot(weights[57], zh) + dot(weights[61], zl),
        dot(weights[58], zh) + dot(weights[62], zl),
        dot(weights[59], zh) + dot(weights[63], zl)
    ) + weights[64], vec4(0.0));
    float w = clamp({float(a8.ANCHOR_MIP):.1f} - l, 0.0, 1.0);
    for (int j = 0; j < 8; j++) {{
        float yb = dot(weights[j], zl) + dot(weights[8 + j], h0) + weights[21 + j / 4][j % 4];
        float yd = dot(weights[23 + j], zh) + dot(weights[31 + j], ha) + dot(weights[39 + j], hb) + weights[65 + j / 4][j % 4];
        y[j] = yb + w * yd;
    }}"""
        body = fetch_block + "\n" + math_block

    if raw:
        # Pack raw 8 channels into a(0..2), b(3,4,0), c(5..7) for hardware readback check
        tail = """
    a = vec3(y[0], y[1], y[2]);
    b = vec3(y[3], y[4], 0.0);
    c = vec3(y[5], y[6], y[7]);
}
"""
    else:
        # True BC5-style 2-channel normal Z reconstruction: 1 dot2 + 1 sqrt, ZERO rsqrt/normalize/mul!
        tail = """
    a = clamp(vec3(y[0], y[1], y[2]), 0.0, 1.0);
    vec2 nxy = 2.0 * clamp(vec2(y[3], y[4]), 0.0, 1.0) - 1.0;
    float nz = sqrt(max(1.0 - dot(nxy, nxy), 0.0));
    b = vec3(0.5 + 0.5 * nxy, 0.5 + 0.5 * nz);
    c = clamp(vec3(y[5], y[6], y[7]), 0.0, 1.0);
}
"""
    return """
void read_head(vec2 p,float lod,out vec3 a,out vec3 b,out vec3 c){
    float y[8];
""" + body + "\n" + tail


def shader8(tag, count=None, far=False, raw=False, aniso=False):
    sp = SPECS_8CH[tag]
    src = n.bench.spatial(n.NEW) if count is None else n.bench.kernel(n.NEW, count, far)
    require(src.count(n.bench.CORE) == src.count("weights[21]") == 1, "template drift")
    src = src.replace("weights[21]", f"weights[{sp['ubo_vec4']}]").replace(
        n.bench.CORE, decoder8_glsl(tag, raw=raw, aniso=aniso)
    )
    if aniso:
        src = src.replace(
            "uniform sampler2D atlas : filter_linear_mipmap, repeat_enable;",
            "uniform sampler2D atlas : filter_linear_mipmap_anisotropic, repeat_enable;",
        )
    return src


# ---------------------------------------------------------------------------
# Training & Shading-Aware BC7 Deployment for 1-Fetch 8ch Arches
# ---------------------------------------------------------------------------

def _init_single8(phys, arch):
    encoded = [m.encode(x).reshape(-1, 9)[:, CH8_IDX_NP] for x in phys]
    mean = np.mean([x.mean(0, dtype=np.float64) for x in encoded[:6]], axis=0)
    centered = [x - mean for x in encoded]
    cov = sum(x.T @ x / len(x) for x in centered[:6]) / 6.0
    basis = np.linalg.eigh(cov)[1][:, ::-1][:, :4].copy()
    basis *= np.where(basis[np.abs(basis).argmax(0), np.arange(4)] > 0, 1.0, -1.0)
    proj = np.vstack([x @ basis for x in centered])
    scale = np.maximum(np.abs(proj).max(0) / 0.445, 1e-4)
    grid = (proj / scale).clip(-m.LIMIT, m.LIMIT).astype("f4")
    w_pca = (basis * scale).astype("f4")  # [8, 4]
    b_pca = mean.astype("f4")             # [8]
    if arch == "pure":
        head = np.concatenate([w_pca.ravel(), b_pca])
    elif arch == "pure_res4":
        rng = np.random.default_rng(SEED + 604)
        q, _ = np.linalg.qr(rng.standard_normal((4, 4)))
        head = np.concatenate([
            w_pca.ravel(), np.zeros(32, dtype="f4"),
            (q * 1.2).astype("f4").ravel(), np.array([-0.15, -0.05, 0.05, 0.15], dtype="f4"),
            b_pca,
        ])
    else:  # casc8
        rng = np.random.default_rng(SEED + 708)
        q1a, _ = np.linalg.qr(rng.standard_normal((4, 4)))
        q1b, _ = np.linalg.qr(rng.standard_normal((4, 4)))
        qm, _ = np.linalg.qr(rng.standard_normal((4, 4)))
        um = (qm * 1.0).astype("f4")
        q_center = np.array([mean[0], mean[1], mean[2], 0.0], dtype=np.float64)
        cm = (-(um.astype(np.float64) @ q_center) + np.array([-0.12, -0.04, 0.04, 0.12])).astype("f4")
        head = np.concatenate([
            w_pca.ravel(),
            np.zeros(20, dtype="f4"), np.zeros(20, dtype="f4"), np.zeros(12, dtype="f4"),
            (q1a * 1.2).astype("f4").ravel(), np.array([-0.20, -0.07, 0.07, 0.20], dtype="f4"),
            (q1b * 1.2).astype("f4").ravel(), np.array([-0.12, -0.04, 0.04, 0.12], dtype="f4"),
            um.ravel(), cm, b_pca,
        ])
    require(head.size == SPECS_8CH[arch]["params"], f"bad single8 init for {arch}")
    return grid, head.astype("f4")


def _reg_single8(head, arch, nl_reg=1e-4):
    if arch == "pure" or nl_reg <= 0.0:
        return head.new_zeros(())
    if arch == "pure_res4":
        _, v, u, _, _ = split_single8_torch(head, arch)
        return nl_reg * (v.square().mean() + 0.1 * u.square().mean())
    _, v_ana, v_anb, v_m, u1a, _, u1b, _, um, _, _ = split_single8_torch(head, arch)
    v_pen = (v_ana.square().sum() + v_anb.square().sum() + v_m.square().sum()) / 52.0
    u_pen = (u1a.square().mean() + u1b.square().mean() + um.square().mean()) / 3.0
    return nl_reg * (v_pen + 0.1 * u_pen)


def _metric_root_single8(layer_z, head, arch, device, pbr_weight=1.0, max_samples=2048):
    z_flat = np.asarray(layer_z, dtype=np.float32).reshape(-1, 4)
    if len(z_flat) > max_samples:
        idx = np.random.default_rng(7000 + len(z_flat)).choice(len(z_flat), max_samples, replace=False)
        z_flat = z_flat[idx]
    dev = torch.device(device)
    with torch.enable_grad():
        z = torch.as_tensor(z_flat, device=dev, dtype=torch.float32).detach().requires_grad_(True)
        h = torch.as_tensor(np.asarray(head, dtype=np.float32), device=dev)
        y_post = post8_torch(decode_single8_torch(z, h, arch))
        rad = pbr7.relight_torch(y_post).reshape(len(z), -1)
        metric = torch.zeros((4, 4), device=dev, dtype=torch.float64)
        nf = float(len(z))
        for j in range(9):
            g = torch.autograd.grad(y_post[:, j].sum(), z, retain_graph=True)[0]
            metric += ((1.0 / 9.0) / nf) * (g.double().T @ g.double())
        n_rad = rad.shape[1]
        for j in range(n_rad):
            g = torch.autograd.grad(rad[:, j].sum(), z, retain_graph=(j < n_rad - 1))[0]
            metric += (float(pbr_weight) / (float(n_rad) * nf)) * (g.double().T @ g.double())
    mat = 0.5 * (metric.detach().cpu().numpy() + metric.detach().cpu().numpy().T)
    vals, vecs = np.linalg.eigh(mat)
    floor = max(1e-10, float(vals.max()) * 1e-8)
    return np.sqrt(np.maximum(vals, floor))[:, None] * vecs.T


@torch.no_grad()
def _deploy_single8(grid_float, head_fp16, arch, phys, device, smoke, codec, pbr_weight=1.0, use_adj=True):
    layers = m.split(grid_float, L)
    banks = []
    for layer in layers:
        u8_img = deploy7._pad4(c.u8(layer))
        base5 = block_bank(u8_img, 5)
        if codec == "fast5":
            banks.append(base5)
        else:
            raw_blk = deploy7._blocks_rgba(layer)
            mroot = _metric_root_single8(layer, head_fp16.astype(np.float32), arch, device, pbr_weight)
            nblk = len(raw_blk)
            extra = np.empty((13, nblk, 16), dtype=np.uint8)
            for s0 in range(0, nblk, 8192):
                sl = slice(s0, s0 + 8192)
                extra[0, sl] = plane4.same(base5[0, sl], raw_blk[sl])
                extra[1:, sl] = plane4.planes(raw_blk[sl], mroot).swapaxes(0, 1)
            banks.append(np.concatenate([base5, extra], axis=0))

    direct_words = [b[0].tobytes() for b in banks]
    direct_blob = pack8(b"".join(direct_words), head_fp16, arch)

    g_cur, h_arr = unpack8(direct_blob, arch)
    uv = deploy7._uv(smoke)
    dims = m.constants(device, L)
    source = p.fit.data_device(phys, device)
    h_t = m.tensor(h_arr, device)
    imp = m.tensor(k7.weights(), device)

    feat = torch.empty((len(uv), 21, 4), device=device, dtype=torch.float32)
    truth = torch.empty((len(uv), 21, 9), device=device, dtype=torch.float32)
    g_t = m.tensor(g_cur, device)
    for i in range(0, len(uv), 8192):
        sl = slice(i, i + 8192)
        st = m.stencils(m.tensor(uv[sl], device), dims)
        truth[sl] = m.target(source, st).transpose(0, 1)
        feat[sl] = m.interleave(m.lookup(g_t, st)).transpose(0, 1)

    sel_words = list(direct_words)
    for f in range(10, -1, -1):
        n_dim = L.dims[f]
        bank = banks[f]
        k_cand, count = bank.shape[0], bank.shape[1]
        act_ids, act_w = deploy7._active_lods(f)
        lods_idx = torch.as_tensor(act_ids, device=device)
        trilin_w = torch.as_tensor(act_w, device=device, dtype=torch.float32)[None, None, :, None]
        scale = imp[lods_idx]
        vals_t = m.tensor(np.stack([c.decompress(b.tobytes(), n_dim).reshape(-1, 4) for b in bank], axis=1), device)
        shifts = (vals_t - vals_t[:, :1]) / 256.0
        winners = np.zeros(count, dtype=np.int64)
        chunk = max(256, 24576 // k_cand)
        for rows, blocks, taps, wt in deploy7._groups(uv, n_dim):
            r = torch.as_tensor(rows, device=device)
            stencil = torch.as_tensor(taps, device=device)
            delta_z = (shifts[stencil] * m.tensor(wt, device)[..., None, None]).sum(1)
            costs = []
            for s0 in range(0, len(rows), chunk):
                sl = slice(s0, s0 + chunk)
                pt = r[sl, None]
                cand_z = feat[pt, lods_idx][:, None] + delta_z[sl, :, None, :] * trilin_w
                pred8 = decode_single8_torch(cand_z, h_t, arch)
                tgt = truth[pt, lods_idx]
                tgt_rel = pbr7.relight_torch(tgt)[:, None]
                per = per_sample_loss_8ch_torch(pred8, tgt[:, None], pbr_weight, target_relit=tgt_rel)
                costs.append((per * scale).sum(-1))
            cost = torch.cat(costs).cpu().numpy()
            totals = np.stack([np.bincount(blocks, v, minlength=count) for v in cost.T])
            win = totals.argmin(0)
            local = win[blocks]
            winners[blocks] = local
            chosen_dz = delta_z[torch.arange(len(rows), device=device), torch.as_tensor(local, device=device)]
            feat[r[:, None], lods_idx] += chosen_dz[:, None, :] * trilin_w[0]
        sel_words[f] = bank[winners, np.arange(count)].tobytes()

    sel_blob = pack8(b"".join(sel_words), head_fp16, arch)

    if use_adj:
        g_adj, _ = unpack8(sel_blob, arch)
        z_layers = [torch.as_tensor(arr, device=device, dtype=torch.float32) for arr in m.split(g_adj, L)]
        phys_layers = [torch.as_tensor(arr, device=device, dtype=torch.float32) for arr in phys]
        w_np = k7.weights()
        raw_words = [bytearray(w) for w in sel_words]
        for f in (5, 4, 3, 2, 1, 0):
            n_dim = L.dims[f]
            side = n_dim // 4
            active = deploy7._active_blocks(f, smoke)
            words = np.frombuffer(raw_words[f], dtype=np.uint8).reshape(-1, 16).copy()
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
            lod_scales = [float(w_np[2 * f]) / 5.0, float(w_np[2 * f + 1]) / 4.0]
            if f > 0:
                lod_scales.append(float(w_np[2 * f - 1]) / 16.0)
            batch = max(16, 262144 // (len(offsets_np) * 9))
            for col in deploy7._COLORS:
                sel_ids = torch.as_tensor(np.flatnonzero(colors == col), device=device)
                for ids in sel_ids.split(batch):
                    if len(ids) == 0:
                        continue
                    pos = points_t[ids]
                    pix = pal_t[ids].to(torch.float32)
                    dz = (pix - pix[:, :1]) / 256.0
                    uv_q = (pos[:, None, :].to(torch.float64) + offsets_t) / float(n_dim)
                    bg_z = deploy7._sample_2d(z_layers[f], uv_q)
                    t_phys = deploy7._sample_2d(phys_layers[f], uv_q)
                    sl_hi = slices[1]
                    bg_z[:, sl_hi] = 0.5 * (bg_z[:, sl_hi] + deploy7._sample_2d(z_layers[f + 1], uv_q[:, sl_hi]))
                    t_phys[:, sl_hi] = 0.5 * (t_phys[:, sl_hi] + deploy7._sample_2d(phys_layers[f + 1], uv_q[:, sl_hi]))
                    if f > 0:
                        sl_lo = slices[2]
                        bg_z[:, sl_lo] = 0.5 * (bg_z[:, sl_lo] + deploy7._sample_2d(z_layers[f - 1], uv_q[:, sl_lo]))
                        t_phys[:, sl_lo] = 0.5 * (t_phys[:, sl_lo] + deploy7._sample_2d(phys_layers[f - 1], uv_q[:, sl_lo]))
                    tr = deploy7._encode_phys(t_phys)
                    tr_rel = pbr7.relight_torch(tr)[:, None]
                    cand_z = bg_z[:, None] + dz[:, :, None, :] * coeff_t[None, None, :, None]
                    pred8 = decode_single8_torch(cand_z, h_t, arch)
                    per = per_sample_loss_8ch_torch(pred8, tr[:, None], pbr_weight, target_relit=tr_rel)
                    cost = per.new_zeros((len(ids), 9))
                    for sl_p, sc_p in zip(slices, lod_scales, strict=True):
                        cost = cost + sc_p * per[:, :, sl_p].sum(-1)
                    win = (cost - cost[:, :1]).argmin(-1)
                    wins[ids] = win
                    chosen_u8 = pix[torch.arange(len(ids), device=device), win]
                    z_layers[f][pos[:, 1], pos[:, 0]] = (chosen_u8 - 127.5) / 256.0
            winner = wins.cpu().numpy()
            picked = np.take_along_axis(recs_i, winner.reshape(-1, 16, 1), -1)[..., 0]
            words[active] = plane4.write_indices(old, picked)
            raw_words[f] = bytearray(words.tobytes())
        adj_blob = pack8(b"".join(bytes(b) for b in raw_words), head_fp16, arch)
    else:
        adj_blob = sel_blob

    # Refit FP16 head on locked BC7 grid
    g_ref, h_ref = unpack8(adj_blob, arch)
    uv_r = p.pool("refit", smoke)
    st_r = m.stencils(m.tensor(uv_r, device), dims)
    tr_r = m.target(source, st_r).transpose(0, 1).contiguous()
    ft_r = m.interleave(m.lookup(m.tensor(g_ref, device), st_r)).transpose(0, 1).contiguous()
    p_h = torch.nn.Parameter(m.tensor(h_ref, device))
    opt_r = torch.optim.Adam([p_h], lr=0.0006, foreach=False)
    rng_r = np.random.default_rng(1803)
    steps_r = 4 if smoke else 128

    @torch.no_grad()
    def assess(ht):
        return float((per_sample_loss_8ch_torch(decode_single8_torch(ft_r, ht, arch), tr_r, pbr_weight) * imp).sum(-1).mean())

    b0 = assess(p_h)
    with torch.enable_grad():
        for i in range(steps_r):
            ids = torch.as_tensor(rng_r.integers(len(ft_r), size=4096, dtype=np.int64), device=device)
            opt_r.zero_grad(set_to_none=True)
            opt_r.param_groups[0]["lr"] = 0.0006 * (0.55 + 0.45 * math.cos(math.pi * i / max(1, steps_r - 1)))
            loss = (per_sample_loss_8ch_torch(decode_single8_torch(ft_r[ids], p_h, arch), tr_r[ids], pbr_weight) * imp).sum(-1).mean()
            loss.backward()
            opt_r.step()
    cand = p_h.detach().cpu().numpy().astype("<f2")
    b1 = assess(m.tensor(cand.astype(np.float32), device))
    refit_blob = adj_blob[:L.chain] + cand.tobytes() if b1 < b0 else adj_blob
    return direct_blob, sel_blob, adj_blob, refit_blob


def _eval_8ch_metrics(refit_blob, float_grid, float_head, tag, phys, smoke, t_sec):
    sp = SPECS_8CH[tag]
    if sp["kind"] == "single":
        g_ref, h_ref = unpack8(refit_blob, tag)
        eval_fn = lambda g, h, uv, f16: eval_single8_np(g, h, uv, tag, k7.EVAL_LODS, fp16_sim=f16)
        u8_h = np.asarray(float_head, dtype="<f2").astype(np.float64)
        ref_h = h_ref
    else:
        g_ref, bh_ref, dh_ref = unpack8(refit_blob, tag)
        eval_fn = lambda g, h, uv, f16: eval_anchor8_np(g, h[0], h[1], uv, tag, k7.EVAL_LODS, fp16_sim=f16)
        u8_h = (np.asarray(float_head[0], dtype="<f2").astype(np.float64), np.asarray(float_head[1], dtype="<f2").astype(np.float64))
        ref_h = (bh_ref, dh_ref)
    g_u8 = (c.u8(float_grid).astype(np.float64) - 127.5) / 256.0

    def _score_split(grid_a, h_a, uv_s, gt_s, gt_rel_s, f16=False):
        preds8 = eval_fn(grid_a, h_a, uv_s, f16)
        rows = []
        for idx_l, (pr8, tg) in enumerate(zip(preds8, gt_s, strict=True)):
            y = post8_np(pr8)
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
        split_rows[key] = _score_split(g_ref, ref_h, uv_s, gt_s, gt_rel_s)
        if key == "holdA":
            u8_rows = _score_split(g_u8, u8_h, uv_s, gt_s, gt_rel_s)
            f16_rows = _score_split(g_ref, ref_h, uv_s, gt_s, gt_rel_s, f16=True)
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
    return dict(
        arch=tag, out_ch=8, ubo_bytes=sp["ubo_vec4"] * 16, dot4=sp["dot4"],
        q35=hs["q35"], l0=hs["l0"], q02=hs["q02"], far=hs["far"],
        relit_q35=hs["relit_q35"], relit_l0=hs["relit_l0"],
        l0_normal_p95=float(pooled[0, 2]),
        l0_roughness_rmse=float(pooled[0, 3]),
        l0_color_rmse=float(pooled[0, 4]),
        l0_metallic_rmse=float(pooled[0, 5]),
        l0_ao_rmse=float(pooled[0, 6]),
        u8_q35=u8_q35, bc7_add_e6=bc7_add, fp16_drop_db=fp16_drop,
        bytes=len(refit_blob), seconds=t_sec,
    )


def train_single8(folder, arch, phys, device, smoke, codec="plane", pbr_weight=1.0, emit=print):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    t0 = perf_counter()
    counts = learn7.SMOKE if smoke else learn7.COUNTS
    total = sum(counts)
    g0, h0 = _init_single8(phys, arch)
    g_param = torch.nn.Parameter(m.tensor(g0, device))
    h_param = torch.nn.Parameter(m.tensor(h0, device))
    dims = m.constants(device, L)
    source = p.fit.data_device(phys, device)
    coef = m.tensor(k7.weights(), device)
    uv_all = learn7._batches(smoke)
    ch8_t = torch.as_tensor(CH8_IDX_NP, device=device)

    step = 0
    for ph, p_len in enumerate(counts):
        opt = torch.optim.Adam([{"params": [g_param]}, {"params": [h_param]}], foreach=False)
        use_pbr = ph >= 2
        for i in range(p_len):
            uv = m.tensor(uv_all[step], device)
            opt.zero_grad(set_to_none=True)
            st = m.stencils(uv, dims)
            z21 = m.interleave(m.lookup(g_param, st))
            tgt9 = m.target(source, st)
            pred8 = decode_single8_torch(z21, h_param, arch)
            if use_pbr:
                errs = per_sample_loss_8ch_torch(pred8, tgt9, pbr_weight).mean(1)
            else:
                errs = (pred8 - tgt9[..., ch8_t]).square().mean((1, 2))
            loss = (coef * errs).sum() + _reg_single8(h_param, arch, 1e-4)
            loss.backward()
            fac = 0.525 + 0.475 * math.cos(math.pi * i / max(1, p_len - 1))
            lr0 = 0.004 if ph == 0 else 0.002
            opt.param_groups[0]["lr"] = lr0 * fac
            opt.param_groups[1]["lr"] = 0.5 * lr0 * fac
            opt.step()
            with torch.no_grad():
                g_param.clamp_(-m.LIMIT, m.LIMIT)
            step += 1
        emit(f"  [8ch {arch}] ph={ph} ({step}/{total}) loss={float(loss.detach()):.6g}")

    g_np = g_param.detach().cpu().numpy().copy()
    h_fp16 = h_param.detach().cpu().numpy().astype("<f2")
    dir_b, sel_b, adj_b, refit_b = _deploy_single8(g_np, h_fp16, arch, phys, device, smoke, codec, pbr_weight, use_adj=True)
    for k_b, blob in (("direct", dir_b), ("selected", sel_b), ("adj", adj_b), ("refit", refit_b)):
        atomic(folder / f"{k_b}.bin", blob)
    mt = _eval_8ch_metrics(refit_b, g_np, h_fp16, arch, phys, smoke, perf_counter() - t0)
    put(folder / "metrics.json", mt)
    return refit_b, mt


# ---------------------------------------------------------------------------
# Training & Shading-Aware BC7 Deployment for 2-Fetch Anchor-F3 8ch Arches
# ---------------------------------------------------------------------------

def _init_coarse8(phys, tag):
    sp = SPECS_8CH[tag]
    encoded = [m.encode(x).reshape(-1, 9)[:, CH8_IDX_NP] for x in phys]
    mean = np.mean([x.mean(0, dtype=np.float64) for x in encoded[a8.ANCHOR_MIP : a8.ANCHOR_MIP + 4]], axis=0)
    centered = [x - mean for x in encoded]
    cov = sum(x.T @ x / len(x) for x in centered[a8.ANCHOR_MIP : a8.ANCHOR_MIP + 4]) / 4.0
    basis = np.linalg.eigh(cov)[1][:, ::-1][:, :4].copy()
    basis *= np.where(basis[np.abs(basis).argmax(0), np.arange(4)] > 0, 1.0, -1.0)
    proj = np.vstack([x @ basis for x in centered])
    scale = np.maximum(np.abs(proj).max(0) / 0.445, 1e-4)
    grid = (proj / scale).clip(-m.LIMIT, m.LIMIT).astype("f4")
    w_pca = (basis * scale).astype("f4")
    b_pca = mean.astype("f4")
    if sp["base_arch"] == "pure":
        bh = np.concatenate([w_pca.ravel(), b_pca])
    else:
        rng = np.random.default_rng(SEED + 801)
        q, _ = np.linalg.qr(rng.standard_normal((4, 4)))
        bh = np.concatenate([
            w_pca.ravel(), np.zeros(32, dtype="f4"),
            (q * 1.2).astype("f4").ravel(), np.array([-0.15, -0.05, 0.05, 0.15], dtype="f4"),
            b_pca,
        ])
    require(bh.size == sp["base_params"], "bad coarse8 init")
    return grid, bh.astype("f4")


def _init_fine8(phys, locked_grid, base_h_fp16, tag):
    sp = SPECS_8CH[tag]
    f3_layer = m.split(locked_grid, L)[a8.ANCHOR_MIP]
    res_layers = []
    for f in range(a8.ANCHOR_MIP):
        n_dim = L.dims[f]
        yy, xx = np.mgrid[0:n_dim, 0:n_dim].astype(np.float64)
        uv = np.stack([(xx + 0.5) / n_dim, (yy + 0.5) / n_dim], axis=-1).reshape(-1, 2)
        z_f3 = m.sample(f3_layer, uv)
        yb8 = decode_single8_np(z_f3, base_h_fp16, sp["base_arch"])
        gt8 = m.encode(phys[f]).reshape(-1, 9)[:, CH8_IDX_NP]
        res_layers.append((gt8 - yb8).astype(np.float64))
    mean = np.mean([r.mean(0) for r in res_layers], axis=0)
    centered = [r - mean for r in res_layers]
    cov = sum(r.T @ r / len(r) for r in centered) / float(len(centered))
    basis = np.linalg.eigh(cov)[1][:, ::-1][:, :4].copy()
    basis *= np.where(basis[np.abs(basis).argmax(0), np.arange(4)] > 0, 1.0, -1.0)
    proj_list = [r @ basis for r in centered]
    scale = np.maximum(np.max([np.abs(pr).max(0) for pr in proj_list], axis=0), 1e-4) / 0.445
    fine_flat = np.vstack([(pr / scale).clip(-m.LIMIT, m.LIMIT) for pr in proj_list]).astype("f4")
    w_hi, b_hi = (basis * scale).astype("f4"), mean.astype("f4")
    if tag == "anchor_f3_linear":
        dh = np.concatenate([w_hi.ravel(), b_hi])
    else:
        rng = np.random.default_rng(SEED + 802)
        qha, _ = np.linalg.qr(rng.standard_normal((4, 4)))
        qla, _ = np.linalg.qr(rng.standard_normal((4, 4)))
        qhb, _ = np.linalg.qr(rng.standard_normal((4, 4)))
        qlb, _ = np.linalg.qr(rng.standard_normal((4, 4)))
        dh = np.concatenate([
            w_hi.ravel(), np.zeros(32, dtype="f4"), np.zeros(32, dtype="f4"),
            (qha * 0.9).astype("f4").ravel(), (qla * 0.5).astype("f4").ravel(), np.array([-0.15, -0.05, 0.05, 0.15], dtype="f4"),
            (qhb * 0.9).astype("f4").ravel(), (qlb * 0.5).astype("f4").ravel(), np.array([-0.12, -0.04, 0.04, 0.12], dtype="f4"),
            b_hi,
        ])
    require(dh.size == sp["detail_params"], "bad fine8 init")
    return fine_flat, dh.astype("f4")


def _fine_metric8(layer_z, f3_layer, bh_fp16, dh, tag, device, pbr_weight=1.0, max_samples=2048):
    n_dim = len(layer_z)
    rng = np.random.default_rng(7700 + n_dim)
    pts_n = min(max_samples, n_dim * n_dim)
    iy, ix = rng.integers(0, n_dim, size=pts_n), rng.integers(0, n_dim, size=pts_n)
    uv = np.stack([(ix + 0.5) / n_dim, (iy + 0.5) / n_dim], axis=-1)
    zh_np = layer_z[iy, ix].astype(np.float32)
    zl_np = m.sample(f3_layer, uv).astype(np.float32)
    dev = torch.device(device)
    with torch.enable_grad():
        zh = torch.as_tensor(zh_np, device=dev, dtype=torch.float32).detach().requires_grad_(True)
        zl = torch.as_tensor(zl_np, device=dev, dtype=torch.float32)
        bh_t = torch.as_tensor(bh_fp16.astype(np.float32), device=dev)
        dh_t = torch.as_tensor(np.asarray(dh, dtype=np.float32), device=dev)
        y_post = post8_torch(decode_anchor8_torch(zh, zl, bh_t, dh_t, 0.0, tag))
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
    mat = 0.5 * (metric.detach().cpu().numpy() + metric.detach().cpu().numpy().T)
    vals, vecs = np.linalg.eigh(mat)
    floor = max(1e-10, float(vals.max()) * 1e-8)
    return np.sqrt(np.maximum(vals, floor))[:, None] * vecs.T


@torch.no_grad()
def _deploy_anchor8_fine(fine_flat, coarse_words, locked_grid, bh_fp16, dh, tag, phys, device, smoke, codec, pbr_weight, use_adj):
    coarse_off = int(L.off[a8.ANCHOR_MIP])
    full_g = locked_grid.astype(np.float32).copy()
    full_g[:coarse_off] = fine_flat
    layers = m.split(full_g, L)
    f3_layer = layers[a8.ANCHOR_MIP]
    dh_fp16 = np.asarray(dh, dtype=np.float32).astype("<f2")

    banks = []
    for f in range(a8.ANCHOR_MIP):
        u8_img = deploy7._pad4(c.u8(layers[f]))
        base5 = block_bank(u8_img, 5)
        if codec == "fast5":
            banks.append(base5)
        else:
            raw_blk = deploy7._blocks_rgba(layers[f])
            mroot = _fine_metric8(layers[f], f3_layer, bh_fp16, dh_fp16.astype(np.float32), tag, device, pbr_weight)
            nblk = len(raw_blk)
            extra = np.empty((13, nblk, 16), dtype=np.uint8)
            for s0 in range(0, nblk, 8192):
                sl = slice(s0, s0 + 8192)
                extra[0, sl] = plane4.same(base5[0, sl], raw_blk[sl])
                extra[1:, sl] = plane4.planes(raw_blk[sl], mroot).swapaxes(0, 1)
            banks.append(np.concatenate([base5, extra], axis=0))

    fine_words = [b[0].tobytes() for b in banks]
    direct_blob = pack8(b"".join(fine_words + coarse_words), np.concatenate([bh_fp16, dh_fp16]), tag)
    g_cur, bh_arr, dh_arr = unpack8(direct_blob, tag)
    uv = deploy7._uv(smoke)
    dims = m.constants(device, L)
    source = p.fit.data_device(phys, device)
    bh_t, dh_t = m.tensor(bh_arr, device), m.tensor(dh_arr, device)
    imp_fine = m.tensor(a8._fine_weights(), device)
    f_idx = torch.as_tensor(a8.FINE_LOD_IDX, device=device)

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
        feat_lo[sl] = z11[a8.ANCHOR_MIP]

    sel_words = list(fine_words)
    lod_arr = np.arange(6, dtype=np.float64) / 2.0
    for f in (2, 1, 0):
        n_dim = L.dims[f]
        bank = banks[f]
        k_cand, count = bank.shape[0], bank.shape[1]
        act_ids = [idx for idx, lam in enumerate(lod_arr) if max(0.0, 1.0 - abs(lam - f)) > 0.0]
        act_w = [max(0.0, 1.0 - abs(lod_arr[idx] - f)) for idx in act_ids]
        lods_idx = torch.as_tensor(act_ids, device=device)
        lod_vals = torch.as_tensor([lod_arr[idx] for idx in act_ids], device=device, dtype=torch.float32)[None, None, :]
        trilin_w = torch.as_tensor(act_w, device=device, dtype=torch.float32)[None, None, :, None]
        scale = imp_fine[lods_idx]
        vals_t = m.tensor(np.stack([c.decompress(b.tobytes(), n_dim).reshape(-1, 4) for b in bank], axis=1), device)
        shifts = (vals_t - vals_t[:, :1]) / 256.0
        winners = np.zeros(count, dtype=np.int64)
        chunk = max(256, 24576 // k_cand)
        for rows, blocks, taps, wt in deploy7._groups(uv, n_dim):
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
                pred8 = decode_anchor8_torch(cand_zh, zl, bh_t, dh_t, lod_vals, tag)
                tgt = truth[pt[:, None], lods_idx]
                tgt_rel = pbr7.relight_torch(tgt)[:, None]
                per = per_sample_loss_8ch_torch(pred8, tgt[:, None], pbr_weight, target_relit=tgt_rel)
                costs.append((per * scale).sum(-1))
            cost = torch.cat(costs).cpu().numpy()
            totals = np.stack([np.bincount(blocks, v, minlength=count) for v in cost.T])
            win = totals.argmin(0)
            local = win[blocks]
            winners[blocks] = local
            chosen_dz = delta_z[torch.arange(len(rows), device=device), torch.as_tensor(local, device=device)]
            feat_hi[r[:, None], lods_idx] += chosen_dz[:, None, :] * trilin_w[0]
        sel_words[f] = bank[winners, np.arange(count)].tobytes()

    sel_blob = pack8(b"".join(sel_words + coarse_words), np.concatenate([bh_fp16, dh_fp16]), tag)
    if not use_adj:
        return direct_blob, sel_blob, sel_blob

    g_adj, _, _ = unpack8(sel_blob, tag)
    z_layers = [torch.as_tensor(arr, device=device, dtype=torch.float32) for arr in m.split(g_adj, L)]
    phys_layers = [torch.as_tensor(arr, device=device, dtype=torch.float32) for arr in phys]
    w_fine_np = a8._fine_weights()
    raw_fine = [bytearray(w) for w in sel_words]
    for f in (2, 1, 0):
        n_dim = L.dims[f]
        side = n_dim // 4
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
                uv_q = (pos[:, None, :].to(torch.float64) + offsets_t) / float(n_dim)
                bg_zh = deploy7._sample_2d(z_layers[f], uv_q)
                zl_q = deploy7._sample_2d(z_layers[a8.ANCHOR_MIP], uv_q)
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
                pred8 = decode_anchor8_torch(cand_zh, zl_q[:, None].expand(-1, 9, -1, -1), bh_t, dh_t, node_lods_t, tag)
                per = per_sample_loss_8ch_torch(pred8, tr[:, None], pbr_weight, target_relit=tr_rel)
                cost = per.new_zeros((len(ids), 9))
                for sl_p, sc_p in zip(slices, lod_scales, strict=True):
                    cost = cost + sc_p * per[:, :, sl_p].sum(-1)
                win = (cost - cost[:, :1]).argmin(-1)
                wins[ids] = win
                chosen_u8 = pix[torch.arange(len(ids), device=device), win]
                z_layers[f][pos[:, 1], pos[:, 0]] = (chosen_u8 - 127.5) / 256.0
        winner = wins.cpu().numpy()
        picked = np.take_along_axis(recs_i, winner.reshape(-1, 16, 1), -1)[..., 0]
        words[active] = plane4.write_indices(old, picked)
        raw_fine[f] = bytearray(words.tobytes())
    adj_blob = pack8(b"".join([bytes(b) for b in raw_fine] + coarse_words), np.concatenate([bh_fp16, dh_fp16]), tag)
    return direct_blob, sel_blob, adj_blob


def train_anchor8(folder, tag, phys, device, smoke, codec="plane", pbr_weight=1.0, emit=print):
    sp = SPECS_8CH[tag]
    base_arch = sp["base_arch"]
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    t0 = perf_counter()
    dims = m.constants(device, L)
    source = p.fit.data_device(phys, device)
    ch8_t = torch.as_tensor(CH8_IDX_NP, device=device)

    # Stage 1: Coarse F3..F10 + 8ch BaseHead -> lock real BC7
    counts1 = a8.SMOKE_S1 if smoke else a8.COUNTS_S1
    total1 = sum(counts1)
    init_g, init_bh = _init_coarse8(phys, tag)
    coarse_off = int(L.off[a8.ANCHOR_MIP])
    coarse_p = torch.nn.Parameter(m.tensor(init_g[coarse_off:].copy(), device))
    bh_p = torch.nn.Parameter(m.tensor(init_bh.copy(), device))
    fine_dummy = torch.zeros((coarse_off, 4), device=device, dtype=torch.float32)
    coef_c = m.tensor(a8._coarse_weights(), device)
    c_idx = torch.as_tensor(a8.COARSE_LOD_IDX, device=device)
    uv1 = m.stream(SEED + 8100, smoke, total1, L)

    step = 0
    for ph, p_len in enumerate(counts1):
        opt = torch.optim.Adam([{"params": [coarse_p]}, {"params": [bh_p]}], foreach=False)
        use_pbr = ph >= 2
        for i in range(p_len):
            uv = m.tensor(uv1[step], device)
            opt.zero_grad(set_to_none=True)
            st = m.stencils(uv, dims)
            z21 = m.interleave(m.lookup(torch.cat((fine_dummy, coarse_p), dim=0), st))[c_idx]
            tgt9 = m.target(source, st)[c_idx]
            pred8 = decode_single8_torch(z21, bh_p, base_arch)
            errs = per_sample_loss_8ch_torch(pred8, tgt9, pbr_weight).mean(1) if use_pbr else (pred8 - tgt9[..., ch8_t]).square().mean((1, 2))
            loss = (coef_c * errs).sum() + _reg_single8(bh_p, base_arch, 1e-4)
            loss.backward()
            fac = 0.525 + 0.475 * math.cos(math.pi * i / max(1, p_len - 1))
            lr0 = 0.004 if ph == 0 else 0.002
            opt.param_groups[0]["lr"] = lr0 * fac
            opt.param_groups[1]["lr"] = 0.5 * lr0 * fac
            opt.step()
            with torch.no_grad():
                coarse_p.clamp_(-m.LIMIT, m.LIMIT)
            step += 1
        emit(f"  [8ch {tag}] Stage1 ph={ph} ({step}/{total1}) loss={float(loss.detach()):.6g}")

    full_np = np.zeros_like(init_g, dtype=np.float32)
    full_np[coarse_off:] = coarse_p.detach().cpu().numpy()
    bh_fp16 = bh_p.detach().cpu().numpy().astype("<f2")
    layers = m.split(full_np, L)
    banks = []
    for f, layer in enumerate(layers):
        u8_img = deploy7._pad4(c.u8(layer))
        base5 = block_bank(u8_img, 5)
        if f < a8.ANCHOR_MIP or codec == "fast5":
            banks.append(base5)
        else:
            raw_blk = deploy7._blocks_rgba(layer)
            mroot = _metric_root_single8(layer, bh_fp16.astype(np.float32), base_arch, device, pbr_weight)
            nblk = len(raw_blk)
            extra = np.empty((13, nblk, 16), dtype=np.uint8)
            for s0 in range(0, nblk, 8192):
                sl = slice(s0, s0 + 8192)
                extra[0, sl] = plane4.same(base5[0, sl], raw_blk[sl])
                extra[1:, sl] = plane4.planes(raw_blk[sl], mroot).swapaxes(0, 1)
            banks.append(np.concatenate([base5, extra], axis=0))

    direct_words = [b[0].tobytes() for b in banks]
    direct_blob = pack8(b"".join(direct_words), bh_fp16, base_arch)
    grid_cur, _ = unpack8(direct_blob, base_arch)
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
    imp21[c_idx] = coef_c
    bh_t = m.tensor(bh_fp16.astype(np.float32), device)
    sel_words = list(direct_words)
    with torch.no_grad():
        for f in range(10, a8.ANCHOR_MIP - 1, -1):
            n_dim = L.dims[f]
            bank = banks[f]
            k_cand, count = bank.shape[0], bank.shape[1]
            act_ids, act_w = deploy7._active_lods(f)
            lods_idx = torch.as_tensor(act_ids, device=device)
            trilin_w = torch.as_tensor(act_w, device=device, dtype=torch.float32)[None, None, :, None]
            scale = imp21[lods_idx]
            vals_t = m.tensor(np.stack([c.decompress(b.tobytes(), n_dim).reshape(-1, 4) for b in bank], axis=1), device)
            shifts = (vals_t - vals_t[:, :1]) / 256.0
            winners = np.zeros(count, dtype=np.int64)
            chunk = max(256, 24576 // k_cand)
            for rows, blocks, taps, wt in deploy7._groups(uv_sel, n_dim):
                r = torch.as_tensor(rows, device=device)
                stencil = torch.as_tensor(taps, device=device)
                delta_z = (shifts[stencil] * m.tensor(wt, device)[..., None, None]).sum(1)
                costs = []
                for s0 in range(0, len(rows), chunk):
                    sl = slice(s0, s0 + chunk)
                    pt = r[sl, None]
                    cand_z = feat[pt, lods_idx][:, None] + delta_z[sl, :, None, :] * trilin_w
                    pred8 = decode_single8_torch(cand_z, bh_t, base_arch)
                    tgt = truth[pt, lods_idx]
                    tgt_rel = pbr7.relight_torch(tgt)[:, None]
                    per = per_sample_loss_8ch_torch(pred8, tgt[:, None], pbr_weight, target_relit=tgt_rel)
                    costs.append((per * scale).sum(-1))
                cost = torch.cat(costs).cpu().numpy()
                totals = np.stack([np.bincount(blocks, v, minlength=count) for v in cost.T])
                win = totals.argmin(0)
                local = win[blocks]
                winners[blocks] = local
                chosen_dz = delta_z[torch.arange(len(rows), device=device), torch.as_tensor(local, device=device)]
                feat[r[:, None], lods_idx] += chosen_dz[:, None, :] * trilin_w[0]
            sel_words[f] = bank[winners, np.arange(count)].tobytes()

    sel_blob = pack8(b"".join(sel_words), bh_fp16, base_arch)
    grid_lock, _ = unpack8(sel_blob, base_arch)
    uv_ref = p.pool("refit", smoke)
    st_r = m.stencils(m.tensor(uv_ref, device), dims)
    tr_r = m.target(source, st_r).transpose(0, 1)[:, c_idx].contiguous()
    ft_r = m.interleave(m.lookup(m.tensor(grid_lock, device), st_r)).transpose(0, 1)[:, c_idx].contiguous()
    p_bh = torch.nn.Parameter(m.tensor(bh_fp16.astype(np.float32), device))
    opt_r = torch.optim.Adam([p_bh], lr=0.0006, foreach=False)
    rng_r = np.random.default_rng(1803)
    with torch.no_grad():
        b0 = float((per_sample_loss_8ch_torch(decode_single8_torch(ft_r, p_bh, base_arch), tr_r, pbr_weight) * coef_c).sum(-1).mean())
    for i in range(4 if smoke else 128):
        ids = torch.as_tensor(rng_r.integers(len(ft_r), size=4096, dtype=np.int64), device=device)
        opt_r.zero_grad(set_to_none=True)
        loss_r = (per_sample_loss_8ch_torch(decode_single8_torch(ft_r[ids], p_bh, base_arch), tr_r[ids], pbr_weight) * coef_c).sum(-1).mean()
        loss_r.backward()
        opt_r.step()
    cand_bh = p_bh.detach().cpu().numpy().astype("<f2")
    with torch.no_grad():
        b1 = float((per_sample_loss_8ch_torch(decode_single8_torch(ft_r, m.tensor(cand_bh.astype(np.float32), device), base_arch), tr_r, pbr_weight) * coef_c).sum(-1).mean())
    base_h_fp16 = cand_bh if b1 < b0 else bh_fp16
    coarse_words = sel_words[a8.ANCHOR_MIP:]
    coarse_tail_t = m.tensor(grid_lock[coarse_off:].copy(), device)
    bh_t = m.tensor(base_h_fp16.astype(np.float32), device)

    # Stage 2: Fine F0..F2 residual + 2-round Real-BC7 ADMM
    fine_init, dh_init = _init_fine8(phys, grid_lock, base_h_fp16, tag)
    fine_p = torch.nn.Parameter(m.tensor(fine_init, device))
    dh_p = torch.nn.Parameter(m.tensor(dh_init, device))
    coef_f = m.tensor(a8._fine_weights(), device)
    f_idx = torch.as_tensor(a8.FINE_LOD_IDX, device=device)
    lods_f = torch.as_tensor(a8.FINE_LOD_IDX.astype(np.float32) / 2.0, device=device)[:, None]

    def _fine_reg(ht):
        if tag != "anchor_f3_full":
            return 0.0
        _, va, vb, uha, ula, _, uhb, ulb, _, _ = split_anchor_detail8_torch(ht, tag)
        return 1e-4 * (0.5 * (va.square().mean() + vb.square().mean()) + 0.025 * (uha.square().mean() + ula.square().mean() + uhb.square().mean() + ulb.square().mean()))

    counts2 = a8.SMOKE_S2 if smoke else a8.COUNTS_S2
    total2 = sum(counts2)
    uv2 = m.stream(SEED + 8200, smoke, total2, L)
    step = 0
    for ph, p_len in enumerate(counts2):
        opt = torch.optim.Adam([{"params": [fine_p]}, {"params": [dh_p]}], foreach=False)
        use_pbr = ph >= 2
        for i in range(p_len):
            uv = m.tensor(uv2[step], device)
            opt.zero_grad(set_to_none=True)
            st = m.stencils(uv, dims)
            z11 = m.lookup(torch.cat((fine_p, coarse_tail_t), dim=0), st)
            z_hi = m.interleave(z11)[f_idx]
            z_lo = z11[a8.ANCHOR_MIP].unsqueeze(0).expand(6, -1, -1)
            tgt9 = m.target(source, st)[f_idx]
            pred8 = decode_anchor8_torch(z_hi, z_lo, bh_t, dh_p, lods_f, tag)
            errs = per_sample_loss_8ch_torch(pred8, tgt9, pbr_weight).mean(1) if use_pbr else (pred8 - tgt9[..., ch8_t]).square().mean((1, 2))
            loss = (coef_f * errs).sum() + _fine_reg(dh_p)
            loss.backward()
            fac = 0.525 + 0.475 * math.cos(math.pi * i / max(1, p_len - 1))
            lr0 = 0.004 if ph == 0 else 0.002
            opt.param_groups[0]["lr"] = lr0 * fac
            opt.param_groups[1]["lr"] = 0.5 * lr0 * fac
            opt.step()
            with torch.no_grad():
                fine_p.clamp_(-m.LIMIT, m.LIMIT)
            step += 1
        emit(f"  [8ch {tag}] Stage2 ph={ph} ({step}/{total2}) loss={float(loss.detach()):.6g}")

    cur_fine = fine_p.detach().cpu().numpy().copy()
    cur_dh = dh_p.detach().cpu().numpy().copy()
    dual_u = np.zeros_like(cur_fine, dtype=np.float32)
    admm_sched = (
        dict(rho=0.25, steps=4 if smoke else 1536, lr_g=0.0015, lr_h=0.0007),
        dict(rho=0.60, steps=4 if smoke else 1536, lr_g=0.0010, lr_h=0.0004),
    )
    for r_idx, cfg in enumerate(admm_sched):
        t_p = perf_counter()
        z_in = np.clip(cur_fine + dual_u, -m.LIMIT, m.LIMIT)
        _, sel_b, _ = _deploy_anchor8_fine(z_in, coarse_words, grid_lock, base_h_fp16, cur_dh, tag, phys, device, smoke, codec, pbr_weight, use_adj=False)
        q_full, _, _ = unpack8(sel_b, tag)
        q_fine = q_full[:coarse_off].astype(np.float32)
        gap0 = float(np.sqrt(np.mean((cur_fine - q_fine) ** 2)))
        v_full = torch.cat((m.tensor(np.clip(q_fine - dual_u, -m.LIMIT, m.LIMIT), device), coarse_tail_t), dim=0)
        pf, pd = torch.nn.Parameter(m.tensor(cur_fine, device)), torch.nn.Parameter(m.tensor(cur_dh, device))
        opt = torch.optim.Adam([{"params": [pf]}, {"params": [pd]}], foreach=False)
        uv_a = m.stream(SEED + 9300 + 100 * r_idx, smoke, cfg["steps"], L)
        for i in range(cfg["steps"]):
            uv = m.tensor(uv_a[i], device)
            opt.zero_grad(set_to_none=True)
            st = m.stencils(uv, dims)
            z11 = m.lookup(torch.cat((pf, coarse_tail_t), dim=0), st)
            z_hi = m.interleave(z11)[f_idx]
            z_lo = z11[a8.ANCHOR_MIP].unsqueeze(0).expand(6, -1, -1)
            v_hi = m.interleave(m.lookup(v_full, st))[f_idx]
            pred8 = decode_anchor8_torch(z_hi, z_lo, bh_t, pd, lods_f, tag)
            errs = per_sample_loss_8ch_torch(pred8, m.target(source, st)[f_idx], pbr_weight).mean(1)
            prox = (z_hi - v_hi).square().mean((1, 2))
            loss = (coef_f * (errs + 0.5 * cfg["rho"] * prox)).sum() + _fine_reg(pd)
            loss.backward()
            fac = 0.525 + 0.475 * math.cos(math.pi * i / max(1, cfg["steps"] - 1))
            opt.param_groups[0]["lr"] = cfg["lr_g"] * fac
            opt.param_groups[1]["lr"] = cfg["lr_h"] * fac
            opt.step()
            with torch.no_grad():
                pf.clamp_(-m.LIMIT, m.LIMIT)
        cur_fine, cur_dh = pf.detach().cpu().numpy().copy(), pd.detach().cpu().numpy().copy()
        gap1 = float(np.sqrt(np.mean((cur_fine - q_fine) ** 2)))
        dual_u = np.clip(0.6 * dual_u + 0.5 * (cur_fine - q_fine), -0.04, 0.04).astype("f4")
        emit(f"  [8ch {tag}] ADMM r={r_idx+1}/2 ({perf_counter()-t_p:.1f}s) rms(z-q): {gap0:.5f}->{gap1:.5f}")

    # Stage 3: Final Deploy + DetailHead Refit
    dir_b, sel_b, adj_b = _deploy_anchor8_fine(cur_fine, coarse_words, grid_lock, base_h_fp16, cur_dh, tag, phys, device, smoke, codec, pbr_weight, use_adj=True)
    g_a, bh_a, dh_a = unpack8(adj_b, tag)
    st_r = m.stencils(m.tensor(uv_ref, device), dims)
    tr_f = m.target(source, st_r)[f_idx].transpose(0, 1).contiguous()
    z11_r = m.lookup(m.tensor(g_a, device), st_r)
    ft_hi = m.interleave(z11_r)[f_idx].transpose(0, 1).contiguous()
    ft_lo = z11_r[a8.ANCHOR_MIP].contiguous()
    lods_r = torch.as_tensor(a8.FINE_LOD_IDX.astype(np.float32) / 2.0, device=device)[None, :]
    p_dh = torch.nn.Parameter(m.tensor(dh_a, device))
    opt_f = torch.optim.Adam([p_dh], lr=0.0006, foreach=False)
    rng_f = np.random.default_rng(1803)
    with torch.no_grad():
        f0 = float((per_sample_loss_8ch_torch(decode_anchor8_torch(ft_hi, ft_lo[:, None, :].expand(-1, 6, -1), bh_t, p_dh, lods_r, tag), tr_f, pbr_weight) * coef_f).sum(-1).mean())
    steps_f = 4 if smoke else 128
    for i in range(steps_f):
        ids = torch.as_tensor(rng_f.integers(len(ft_hi), size=4096, dtype=np.int64), device=device)
        opt_f.zero_grad(set_to_none=True)
        opt_f.param_groups[0]["lr"] = 0.0006 * (0.55 + 0.45 * math.cos(math.pi * i / max(1, steps_f - 1)))
        loss = (per_sample_loss_8ch_torch(decode_anchor8_torch(ft_hi[ids], ft_lo[ids, None, :].expand(-1, 6, -1), bh_t, p_dh, lods_r, tag), tr_f[ids], pbr_weight) * coef_f).sum(-1).mean()
        loss.backward()
        opt_f.step()
    cand_dh = p_dh.detach().cpu().numpy().astype("<f2")
    with torch.no_grad():
        f1 = float((per_sample_loss_8ch_torch(decode_anchor8_torch(ft_hi, ft_lo[:, None, :].expand(-1, 6, -1), bh_t, m.tensor(cand_dh.astype(np.float32), device), lods_r, tag), tr_f, pbr_weight) * coef_f).sum(-1).mean())
    refit_b = adj_b[: L.chain + 2 * sp["base_params"]] + cand_dh.tobytes() if f1 < f0 else adj_b

    full_float = grid_lock.astype(np.float32).copy()
    full_float[:coarse_off] = cur_fine
    for k_b, blob in (("direct", dir_b), ("selected", sel_b), ("adj", adj_b), ("refit", refit_b)):
        atomic(folder / f"{k_b}.bin", blob)
    mt = _eval_8ch_metrics(refit_b, full_float, (base_h_fp16, cur_dh), tag, phys, smoke, perf_counter() - t0)
    put(folder / "metrics.json", mt)
    return refit_b, mt


# ---------------------------------------------------------------------------
# Paired 9ch vs 8ch Godot 4.7.2 Vulkan Benchmark on `weave`
# ---------------------------------------------------------------------------

def _train_pure_pbr_9ch(folder, phys, device, smoke, codec, emit):
    """Exact 9ch `pure` control with identical PBR relighting loss + plane + adj + refit."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    engine = "graph" if torch.device(device).type == "cuda" and not smoke else "eager"
    g, h, _ = learn7.train(
        folder, "pure", phys, device, engine, smoke, emit,
        loss_mode="pbr", pbr_weight=1.0, nl_reg=0.0,
    )
    exports, _ = deploy7.deploy(
        "pure", g, h, phys, device, smoke, emit,
        codec=codec, loss_mode="pbr", pbr_weight=1.0, use_adj=True,
    )
    for k_b, blob in exports.items():
        atomic(folder / f"{k_b}.bin", blob)
    return exports["refit"]


def stage8(folder, name, blob, tag):
    atomic(folder / "atlas.bc7", blob[: L.chain])
    atomic(folder / "uniform.f32", pack_ubo8(blob, tag))
    return dict(
        name=name, index=p.TARGETS[name], resolution=1024,
        normal_scale=1, roughness=1, metallic=1,
        packed=(folder / "uniform.f32").as_posix(),
        images=[],
        chains=[dict(file=(folder / "atlas.bc7").as_posix(), side=1024, mips=11)],
    )


def run_paired_vulkan(work, blobs9, blobs8, assets, godot, models28, emit):
    name = "weave"
    work = Path(work).resolve()
    assets = Path(assets).resolve()
    godot = n.fbr_gpu.executable(godot)
    gltf = n._assets(assets)
    work.mkdir(parents=True, exist_ok=True)
    root28 = n._models(models28)

    pairs = [
        ("pure9", "pure8", "pure"),
        ("res4_9", "res4_8", "pure_res4"),
        ("casc8_9", "casc8_8", "casc8"),
        ("f3lin_9", "f3lin_8", "anchor_f3_linear"),
        ("f3full_9", "f3full_8", "anchor_f3_full"),
    ]
    map9_to_n8 = {
        "pure9": "pure",
        "res4_9": "res4_pbr",
        "casc8_9": "casc8_pbr",
        "f3lin_9": "anchor_f3_linear",
        "f3full_9": "anchor_f3",
    }
    map8_to_spec = {t8: base for _, t8, base in pairs}
    tags = [t for p_ab in pairs for t in (p_ab[0], p_ab[1])]

    def _shader(label, count=None, far=False, raw=False, aniso=False):
        if label in map8_to_spec:
            return shader8(map8_to_spec[label], count=count, far=far, raw=raw, aniso=aniso)
        if label in map9_to_n8:
            return n8.shader_any(map9_to_n8[label], count=count, far=far, raw=raw, aniso=aniso)
        return n8.shader_any(label, count=count, far=far, raw=raw, aniso=aniso)

    def _ubo(label):
        if label in map8_to_spec:
            return SPECS_8CH[map8_to_spec[label]]["ubo_vec4"] * 16
        if label in map9_to_n8:
            return n8.ubo_any(map9_to_n8[label])
        return n8.ubo_any(label)

    with TemporaryDirectory(dir=work, ignore_cleanup_errors=True) as tmp:
        td = Path(tmp)
        items, _ = n5._old(name, root28 / name, td / name, assets)
        for t9, t8, base in pairs:
            if base in ("pure", "pure_res4", "casc8"):
                items[t9] = n7.staged(td / name / t9, name, map9_to_n8[t9], blobs9[base])
            else:
                v_name = "linear" if base == "anchor_f3_linear" else "full"
                items[t9] = n8.stage_anchor(td / name / t9, name, blobs9[base], variant=v_name)
            items[t8] = stage8(td / name / t8, name, blobs8[base], base)

        compute_res = {}
        for key in ("main", "far"):
            far = key == "far"
            uv, lods, mix, pts = n5.probes(far, False)
            w, h = n.MASK_SIZE
            rows = n5.orders(tags)
            seq = rows if len(tags) % 2 else rows + rows[::-1]
            emit(f"Vulkan 1440p paired compute ({key}) on weave: {' '.join(tags)}")
            rd_dir = work / f"rd_{key}"
            rd_dir.mkdir(exist_ok=True)
            pt_file = td / f"points_{key}.f32"
            rand = n._random_uv(w, h)
            atomic(pt_file, pts.tobytes() + rand)
            cfg = dict(
                count=len(pts), width=w, height=h, warm=4, orders=seq,
                points=pt_file.as_posix(),
                patterns=len(n.bench.TRANS if far else n.bench.FRAMES),
                arms={}, chains={},
            )
            for label in tags:
                item = items[label]
                cfg["chains"][label] = item["chains"]
                cfg["arms"][label] = dict(arch=label, packed=item["packed"], shader=_shader(label, len(pts), far))
            rec = n._run(rd_dir, godot, n8.RD_QUEUE, cfg, False)

            score = None if far else n5._historical(name, assets, uv[:-128])
            for label in tags:
                meta = rec["arms"][label]
                if label in map8_to_spec:
                    base = map8_to_spec[label]
                    if SPECS_8CH[base]["kind"] == "single":
                        ref_raw = eval_single8_np(*unpack8(blobs8[base], base), uv, base, lods)
                    else:
                        ref_raw = eval_anchor8_np(*unpack8(blobs8[base], base), uv, base, lods)
                    ref_post = post8_np(ref_raw)
                else:
                    n8_tag = map9_to_n8[label]
                    if n8_tag in n8.ANCHOR_TAGS:
                        v_name = n8.ANCHOR_TAGS[n8_tag]
                        base = "anchor_f3_linear" if v_name == "linear" else "anchor_f3_full"
                        ref_post = m.post(a8.eval_at_lods_anchor_np(*a8.unpack_anchor(blobs9[base], variant=v_name), uv, lods, variant=v_name))
                    else:
                        arch = n7.arm_arch(n8_tag)
                        ref_post = m.post(k7.eval_at_lods_np(*k7.unpack7(blobs9[arch], arch), uv, arch, lods))
                values = np.fromfile(rd_dir / (label + ".f32"), "<f4").reshape(len(lods) + 1, len(uv), 9)
                meta.update(n._check_readback(values, ref_post, mix))
                if score is not None:
                    meta["historical"] = score(values)
                ea = np.asarray(meta["errors"])
                wa = np.asarray(meta["wrap"])
                if label in map8_to_spec:
                    emit(f"  READBACK 8ch {label:<9} ({key}): max_mae={ea[:,0].max():.6f} max_p99={ea[:,1].max():.6f} wrap={wa[:,0].max():.6f} nlen={meta['normal']}")
                    require(ea[:, 0].max() <= 0.005 and ea[:, 1].max() <= 0.025, f"readback fail {label}")
            compute_res[key] = rec

        # Sponza AF1 6-shot Render PSNR (all 10 arms paired!)
        shots_res = {}
        for aniso in (False, True):
            mode_tag = "AF4" if aniso else "AF1"
            emit(f"Sponza {mode_tag} 6-shot 1440x810 render on weave: {' '.join(tags)}")
            sc_dir = work / f"scene_{mode_tag.lower()}"
            sc_dir.mkdir(exist_ok=True)
            w_im, h_im = n.IMAGE_SIZE
            plan, paths, fov = n._scene_plan(w_im, h_im, "images", False)
            order = [n8.REF, *tags]
            specs, jobs = {}, []
            for label in order:
                specs[label] = dict(items=[items[label]], shader=_shader(label, aniso=aniso), bytes=_ubo(label))
                jobs.append(dict(label=label, arm=label, prefix=1))
                (sc_dir / label).mkdir(exist_ok=True)
            cfg_s = dict(
                bank=specs, jobs=jobs, mode=order[0], arm=order[0],
                materials=specs[order[0]]["items"], shader=specs[order[0]]["shader"],
                gltf=gltf, timing=False, warm=plan["warm"],
                width=w_im, height=h_im, paths=paths, fov=fov,
            )
            n._run(sc_dir, godot, n8.SCENE_QUEUE, cfg_s, False)
            denom = float(w_im * h_im * 3 * (255 ** 2))
            psnr_table = {}
            for label in tags:
                vals = []
                for tr in ("walk", "holdout"):
                    _, sses = n._screens(sc_dir, label, tr, (w_im, h_im), plan["count"])
                    for sse in sses:
                        vals.append(-10.0 * math.log10(max(sse / denom, 1e-12)))
                psnr_table[label] = vals
            shots_res[mode_tag] = psnr_table

    q35_idx = [i for i in range(41) if i % 8 != 0]
    lines = ["=== 9ch vs 8ch Paired RTX 5060 Ti Vulkan 1440p Compute & Sponza Render on `weave` ==="]
    lines.append(
        f"{'arm':<10} | {'UBO':>5} | {'LOD0':>5} {'Q35':>6} {'n0P95':>6} | "
        f"{'L0_us':>6} {'Ramp':>6} {'Split':>6} {'Stripe':>6} {'RandUV':>7} {'L6_us':>6} | {'AF1':>6} {'AF4':>6}"
    )
    lines.append("-" * 116)
    rec_m, rec_f = compute_res["main"], compute_res["far"]
    rows_data = {}
    for label in tags:
        h_m = rec_m["arms"][label]["historical"]
        mses = h_m["mse"]
        l0 = -10.0 * math.log10(max(mses[0], 1e-12))
        q35 = statistics.mean(-10.0 * math.log10(max(mses[i], 1e-12)) for i in q35_idx)
        n0 = h_m["n0"]
        pats = {pat: statistics.median([r[3] / 1000.0 for r in rec_m["timings"] if r[1] == pat and r[2] == label]) for pat in (1, 2, 3, 4, 5)}
        l6 = statistics.median([r[3] / 1000.0 for r in rec_f["timings"] if r[1] == 3 and r[2] == label])
        af1 = statistics.mean(shots_res["AF1"][label])
        af4 = statistics.mean(shots_res["AF4"][label])
        rows_data[label] = dict(ubo=_ubo(label), l0=l0, q35=q35, n0=n0, pats=pats, l6=l6, af1=af1, af4=af4)
        lines.append(
            f"{label:<10} | {_ubo(label):4d}B | {l0:5.2f} {q35:6.3f} {n0:5.2f}d | "
            f"{pats[1]:6.2f} {pats[2]:6.2f} {pats[3]:6.2f} {pats[4]:6.2f} {pats[5]:7.2f} {l6:6.2f} | {af1:6.3f} {af4:6.3f}"
        )

    lines.append("")
    lines.append("=== Paired Delta (8ch - 9ch) ===")
    lines.append(f"{'arch':<17} | {'dUBO':>6} | {'dLOD0':>6} {'dQ35':>7} {'dn0':>7} | {'dL0_us':>7} {'dRamp':>13} {'dRandUV':>8} {'dL6_us':>7} | {'dAF1':>7} {'dAF4':>7}")
    lines.append("-" * 116)
    for t9, t8, base in pairs:
        a9, a8r = rows_data[t9], rows_data[t8]
        dramp = a8r["pats"][2] - a9["pats"][2]
        pct = 100.0 * dramp / a9["pats"][2]
        lines.append(
            f"{base:<17} | {a8r['ubo']-a9['ubo']:+5d}B | {a8r['l0']-a9['l0']:+6.2f} {a8r['q35']-a9['q35']:+7.3f} {a8r['n0']-a9['n0']:+6.2f}d | "
            f"{a8r['pats'][1]-a9['pats'][1]:+7.2f} {dramp:+6.2f}({pct:+5.1f}%) {a8r['pats'][5]-a9['pats'][5]:+8.2f} {a8r['l6']-a9['l6']:+7.2f} | "
            f"{a8r['af1']-a9['af1']:+7.3f} {a8r['af4']-a9['af4']:+7.3f}"
        )
    summary = "\n".join(lines)
    atomic(work / "out8_vulkan_summary.txt", (summary + "\n").encode("utf-8"))
    put(work / "out8_vulkan_data.json", dict(rows=rows_data, shots=shots_res))
    emit("\n" + summary)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--work", type=Path, default=PC / "runs/fbr008_out8")
    ap.add_argument("--assets", type=Path, default=PC / "runs/exp025/assets")
    ap.add_argument("--models28", type=Path, default=Path(r"C:\Users\Link\Dev\ntc-pc\pc\runs\exp028"))
    ap.add_argument("--godot", type=Path, default=Path(r"C:\Users\Link\AppData\Local\LFNTC\exp021a\tools\godot472\Godot_v4.7.2-stable_win64_console.exe"))
    ap.add_argument("--codec", default="plane", choices=deploy7.CODECS)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    emit = lambda msg: print(msg, flush=True)
    args.work.mkdir(parents=True, exist_ok=True)
    t_all = perf_counter()
    phys_weave = p.source("weave", args.assets)

    # 1. Assemble exact apples-to-apples 9ch controls on weave (train pure_pbr 9ch so all 5 use PBR loss!)
    pure9_path = args.work / "weave_9ch/pure/refit.bin"
    if pure9_path.is_file() and not args.smoke:
        pure9_blob = pure9_path.read_bytes()
    else:
        emit("\n=== [0/6] Training 9ch PBR baseline: pure (weave) ===")
        pure9_blob = _train_pure_pbr_9ch(args.work / "weave_9ch/pure", phys_weave, args.device, args.smoke, args.codec, emit)

    blobs9 = {
        "pure": pure9_blob,
        "pure_res4": (PC / "runs/fbr007_diag5/full/cases/weave/res4_pbr/refit.bin").read_bytes(),
        "casc8": (PC / "runs/fbr007_diag5/full/cases/weave/casc8_pbr/refit.bin").read_bytes(),
        "anchor_f3_linear": (PC / "runs/fbr008_anchor_f3/linear/weave/refit.bin").read_bytes(),
        "anchor_f3_full": (PC / "runs/fbr008_anchor_f3/full/weave/refit.bin").read_bytes(),
    }

    # 2. Train all 5 8-channel counterparts on weave with identical hyperparameters!
    blobs8 = {}
    metrics8 = {}
    for idx, arch in enumerate(("pure", "pure_res4", "casc8"), 1):
        emit(f"\n=== [{idx}/5] Training 8ch {arch} on weave ===")
        b8, mt8 = train_single8(args.work / "weave_8ch" / arch, arch, phys_weave, args.device, args.smoke, args.codec, 1.0, emit)
        blobs8[arch], metrics8[arch] = b8, mt8
        emit(f"  RESULT 8ch {arch}: Q35={mt8['q35']:.3f} L0={mt8['l0']:.2f} n0={mt8['l0_normal_p95']:.2f}d relQ35={mt8['relit_q35']:.2f} f16d={mt8['fp16_drop_db']:.3f}")
        gc.collect()
        if torch.device(args.device).type == "cuda":
            torch.cuda.empty_cache()

    for idx, tag in enumerate(("anchor_f3_linear", "anchor_f3_full"), 4):
        emit(f"\n=== [{idx}/5] Training 8ch {tag} on weave ===")
        b8, mt8 = train_anchor8(args.work / "weave_8ch" / tag, tag, phys_weave, args.device, args.smoke, args.codec, 1.0, emit)
        blobs8[tag], metrics8[tag] = b8, mt8
        emit(f"  RESULT 8ch {tag}: Q35={mt8['q35']:.3f} L0={mt8['l0']:.2f} n0={mt8['l0_normal_p95']:.2f}d relQ35={mt8['relit_q35']:.2f} f16d={mt8['fp16_drop_db']:.3f}")
        gc.collect()
        if torch.device(args.device).type == "cuda":
            torch.cuda.empty_cache()

    # 3. Also test 8ch anchor_f3_linear on steep-normal + real-AO stress material `ortho_decal_hell`!
    stress_res = {}
    if not args.smoke:
        emit("\n=== [Stress] Training 8ch anchor_f3_linear on ortho_decal_hell (steep normal + real AO) ===")
        sp_phys = stress7.load_stress_materials(REPO / "datasets/pbr_exp003/raw", args.assets)["ortho_decal_hell"]
        _, mt_st = train_anchor8(args.work / "stress_8ch/ortho_decal_hell_f3lin", "anchor_f3_linear", sp_phys, args.device, False, args.codec, 1.0, emit)
        stress_res["ortho_decal_hell_f3lin_8ch"] = mt_st
        m9_st = read(PC / "runs/fbr008_anchor_f3/linear/ortho_decal_hell/metrics.json")
        stress_res["ortho_decal_hell_f3lin_9ch"] = m9_st
        emit(
            f"  STRESS ortho_decal_hell (anchor_f3_linear): "
            f"9ch Q35={m9_st['q35']:.3f} L0={m9_st['l0']:.2f} n0={m9_st['l0_normal_p95']:.2f}d relL0={m9_st['relit_l0']:.2f} | "
            f"8ch Q35={mt_st['q35']:.3f} L0={mt_st['l0']:.2f} n0={mt_st['l0_normal_p95']:.2f}d relL0={mt_st['relit_l0']:.2f}"
        )

    put(args.work / "metrics_8ch.json", dict(weave=metrics8, stress=stress_res))

    # 4. Run paired Godot 4.7.2 Vulkan 1440p Compute + Readback + Sponza AF1 & AF4 Render!
    if not args.smoke:
        run_paired_vulkan(args.work / "vulkan", blobs9, blobs8, args.assets, args.godot, args.models28, emit)

    emit(f"\nAll 9ch vs 8ch benchmarks done in {(perf_counter() - t_all)/60.0:.1f} min -> {args.work}")


if __name__ == "__main__":
    main()
