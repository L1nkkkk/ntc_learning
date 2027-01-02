"""FBR-008 Final 21-Material Sponza Seal:
Seals the locked-in Two-Tier Single-Chain 1.40 MB (3.0x) LFNTC Architecture Suite across ALL 21 Sponza materials:
- Tier 1 (1-Fetch Ultra-Simple): `res4_pbr` (`pure_res4`, 416 B UBO, 1 fetch, 0 branches, GGX PBR + Shading-Aware plane + adj)
- Tier 2 (Flagship Single-Chain 8D): `anchor_f3_iso` (Anchor F3=128^2 + F2/F3 Semantic Isolation + Lock-Base Real-BC7 Compensation
  + 2-Round Real-BC7 Proximal ADMM + GGX PBR + Coherent `if (l < 3.0)` Skip, 384 B UBO, 18 dot4, 9ch universal for 21/21 mats!)

Full verification includes:
1. 21-material independent holdA + holdB 81-LOD quality + GGX Relighting + L2/L2.5/L3 seam + FP16 audit + materials.csv
2. Full 21-material Godot 4.7.2 Vulkan 1440p Compute timing + hardware readback verification (`main` + `far`)
3. Full 21-material Sponza 1440p Viewport GPU P50 (Williams-balanced) + 6-shot 1440x810 Render RGB8 PSNR in BOTH AF1 and Hardware AF4!
"""

import argparse
import csv
import gc
import gzip
import json
import math
from pathlib import Path
import shutil
import statistics
import sys
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
from PIL import Image, ImageDraw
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
import native6 as n6
import native7 as n7
import native8 as n8
import pbr7
import plan4
import plane4
import score7 as sc

FINE_MAX_MIP = a8.ANCHOR_MIP - 1  # 2 (F2 = 256^2) -> strict semantic isolation F0..F2 (residual) vs F3..F10 (base)
ANCHOR_ISO_UBO = 24 * 16          # 384 B std140 UBO (12 vec4 Base + 12 vec4 Detail)
ANCHOR_ISO_PARAMS = 90            # 45 Base (pure) + 45 Detail (linear 4->9) = 180 B FP16 head!


# ---------------------------------------------------------------------------
# 9ch F2/F3-Isolated Anchor-F3-Linear Evaluator & Shaders (Universal 21/21!)
# ---------------------------------------------------------------------------

def eval_anchor9_iso_np(grid, bh, dh, uv, lods=k7.EVAL_LODS, fp16_sim=False):
    """Exact hardware-order evaluator with strict F2/F3 semantic isolation: z_hi uses min(l, 2.0), z_lo uses max(l, 3.0)."""
    z11 = k7.trilinear_features_np(grid, uv)
    lam = np.asarray(lods, dtype=np.float64)

    lam_hi = np.minimum(lam, float(FINE_MAX_MIP))
    lo_hi = np.floor(lam_hi).astype(np.int64).clip(0, FINE_MAX_MIP)
    hi_hi = np.minimum(lo_hi + 1, FINE_MAX_MIP)
    frac_hi = (lam_hi - lo_hi)[:, None, None]
    z_hi = (1.0 - frac_hi) * z11[lo_hi] + frac_hi * z11[hi_hi]

    lam_lo = np.maximum(lam, float(a8.ANCHOR_MIP))
    lo_lo = np.floor(lam_lo).astype(np.int64).clip(a8.ANCHOR_MIP, 10)
    hi_lo = np.minimum(lo_lo + 1, 10)
    frac_lo = (lam_lo - lo_lo)[:, None, None]
    z_lo = (1.0 - frac_lo) * z11[lo_lo] + frac_lo * z11[hi_lo]
    return a8.decode_anchor_np(z_hi, z_lo, bh, dh, lam[:, None], fp16_sim=fp16_sim, variant="linear")


def _fine_z_iso_torch(z11):
    """[11, B, 4] -> 6 fine LODs [0.0, 0.5, 1.0, 1.5, 2.0, 2.5] strictly inside F0..F2 (LOD 2.5 == F2, zero F3 bleed!)."""
    return torch.stack((
        z11[0],
        0.5 * (z11[0] + z11[1]),
        z11[1],
        0.5 * (z11[1] + z11[2]),
        z11[2],
        z11[2],
    ), dim=0)


def decoder_anchor9_iso_glsl(raw=False, aniso=False):
    """Drop-in 9ch Universal Anchor-F3-Linear-Iso shader (`384 B` UBO, `18 dot4`, coherent `if (l < 3.0)` skip,
    exact 2x2 Jacobian AF4 isolation when `aniso=True`)."""
    if aniso:
        fetch_lo = """    vec2 dx = dFdx(p);
    vec2 dy = dFdy(p);
    vec2 px = dx * source_side;
    vec2 py = dy * source_side;
    float m00 = px.x * px.x + py.x * py.x;
    float m11 = px.y * px.y + py.y * py.y;
    float m01 = px.x * px.y + py.x * py.y;
    float tr = m00 + m11;
    float diff = m00 - m11;
    float disc = sqrt(max(diff * diff + 4.0 * m01 * m01, 0.0));
    float major = sqrt(max(0.5 * (tr + disc), 1e-10));
    float minor = sqrt(max(0.5 * (tr - disc), 1e-10));
    float eff = max(minor, major * 0.25);
    float l = clamp(log2(max(eff, 1e-5)), 0.0, 10.0);
    vec2 e_maj = (disc > 1e-8)
        ? normalize((diff >= 0.0) ? vec2(0.5 * (diff + disc), m01) : vec2(m01, 0.5 * (disc - diff)))
        : vec2(1.0, 0.0);
    vec2 e_min = vec2(-e_maj.y, e_maj.x);
    vec2 dx_lo = e_maj * (max(major, 8.0) / source_side);
    vec2 dy_lo = e_min * (max(minor, 8.0) / source_side);
    vec4 zl = (textureGrad(atlas, p, dx_lo, dy_lo) - 0.5) * (255.0 / 256.0);"""
        fetch_hi = """        float s_hi = min(1.0, 3.95 / max(eff, 1e-5));
        vec4 zh = (textureGrad(atlas, p, dx * s_hi, dy * s_hi) - 0.5) * (255.0 / 256.0);"""
    else:
        fetch_lo = """    float l = clamp(lod, 0.0, 10.0);
    vec4 zl = (textureLod(atlas, p, max(l, 3.0)) - 0.5) * (255.0 / 256.0);"""
        fetch_hi = """        vec4 zh = (textureLod(atlas, p, min(l, 2.0)) - 0.5) * (255.0 / 256.0);"""

    tail = """    a = va;
    b = vn;
    c = vc;
}
""" if raw else """    a = clamp(va, 0.0, 1.0);
    vec3 n = 2.0 * clamp(vn, 0.0, 1.0) - 1.0;
    b = 0.5 + 0.5 * n / max(length(n), 0.000001);
    c = clamp(vc, 0.0, 1.0);
}
"""
    return f"""
void read_head(vec2 p,float lod,out vec3 a,out vec3 b,out vec3 c){{
{fetch_lo}
    vec3 va = vec3(dot(weights[0], zl), dot(weights[1], zl), dot(weights[2], zl)) + weights[9].xyz;
    vec3 vn = vec3(dot(weights[3], zl) + weights[9].w, dot(weights[4], zl) + weights[10].x, dot(weights[5], zl) + weights[10].y);
    vec3 vc = vec3(dot(weights[6], zl) + weights[10].z, dot(weights[7], zl) + weights[10].w, dot(weights[8], zl) + weights[11].x);
    if (l < 3.0) {{
{fetch_hi}
        float w = clamp(3.0 - l, 0.0, 1.0);
        vec4 zhw = zh * w;
        va += vec3(dot(weights[12], zhw), dot(weights[13], zhw), dot(weights[14], zhw)) + w * weights[21].xyz;
        vn += vec3(dot(weights[15], zhw) + w * weights[21].w, dot(weights[16], zhw) + w * weights[22].x, dot(weights[17], zhw) + w * weights[22].y);
        vc += vec3(dot(weights[18], zhw) + w * weights[22].z, dot(weights[19], zhw) + w * weights[22].w, dot(weights[20], zhw) + w * weights[23].x);
    }}
{tail}"""


def shader_seal(tag, count=None, far=False, raw=False, aniso=False):
    if tag == "anchor_f3_iso":
        src = n.bench.spatial(n.NEW) if count is None else n.bench.kernel(n.NEW, count, far)
        require(src.count(n.bench.CORE) == src.count("weights[21]") == 1, "template drift")
        src = src.replace("weights[21]", "weights[24]").replace(
            n.bench.CORE, decoder_anchor9_iso_glsl(raw=raw, aniso=aniso)
        )
        if aniso:
            src = src.replace(
                "uniform sampler2D atlas : filter_linear_mipmap, repeat_enable;",
                "uniform sampler2D atlas : filter_linear_mipmap_anisotropic, repeat_enable;",
            )
        return src
    return n7.shader(tag, count=count, far=far, raw=raw, aniso=aniso)


def ubo_seal(tag):
    return ANCHOR_ISO_UBO if tag == "anchor_f3_iso" else n7.arm_ubo(tag)


# ---------------------------------------------------------------------------
# Deploy & Train 9ch F2/F3-Isolated Anchor-F3-Linear
# ---------------------------------------------------------------------------

@torch.no_grad()
def _deploy_anchor9_iso_fine(fine_flat, coarse_words, locked_grid, bh_fp16, dh, phys, device, smoke, codec, pbr_weight, use_adj):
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
            mroot = a8._fine_shading_metric(layers[f], f3_layer, bh_fp16, dh_fp16.astype(np.float32), device, pbr_weight, variant="linear")
            nblk = len(raw_blk)
            extra = np.empty((13, nblk, 16), dtype=np.uint8)
            for s0 in range(0, nblk, 8192):
                sl = slice(s0, s0 + 8192)
                extra[0, sl] = plane4.same(base5[0, sl], raw_blk[sl])
                extra[1:, sl] = plane4.planes(raw_blk[sl], mroot).swapaxes(0, 1)
            banks.append(np.concatenate([base5, extra], axis=0))

    fine_words = [b[0].tobytes() for b in banks]
    direct_blob = a8.pack_anchor(b"".join(fine_words + coarse_words), bh_fp16, dh_fp16, variant="linear")
    g_cur, bh_arr, dh_arr = a8.unpack_anchor(direct_blob, variant="linear")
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
        feat_hi[sl] = _fine_z_iso_torch(z11).transpose(0, 1)
        feat_lo[sl] = z11[a8.ANCHOR_MIP]

    sel_words = list(fine_words)
    lod_arr = np.arange(6, dtype=np.float64) / 2.0
    for f in (2, 1, 0):
        n_dim = L.dims[f]
        bank = banks[f]
        k_cand, count = bank.shape[0], bank.shape[1]
        act_ids, act_w = [], []
        for idx, lam in enumerate(lod_arr):
            w_f = max(0.0, 1.0 - abs(min(lam, float(FINE_MAX_MIP)) - f))
            if w_f > 0.0:
                act_ids.append(idx)
                act_w.append(w_f)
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
                pred = a8.decode_anchor_torch(cand_zh, zl, bh_t, dh_t, lod_vals, variant="linear")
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

    sel_blob = a8.pack_anchor(b"".join(sel_words + coarse_words), bh_fp16, dh_fp16, variant="linear")
    if not use_adj:
        return direct_blob, sel_blob, sel_blob

    g_adj, _, _ = a8.unpack_anchor(sel_blob, variant="linear")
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
        if f == FINE_MAX_MIP:
            coeff_np = coeff_np.copy()
            coeff_np[slices[1]] *= 2.0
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
                if f < FINE_MAX_MIP:
                    bg_zh[:, sl_hi] = 0.5 * (bg_zh[:, sl_hi] + deploy7._sample_2d(z_layers[f + 1], uv_q[:, sl_hi]))
                t_phys[:, sl_hi] = 0.5 * (t_phys[:, sl_hi] + deploy7._sample_2d(phys_layers[f + 1], uv_q[:, sl_hi]))
                if f > 0:
                    sl_lo = slices[2]
                    bg_zh[:, sl_lo] = 0.5 * (bg_zh[:, sl_lo] + deploy7._sample_2d(z_layers[f - 1], uv_q[:, sl_lo]))
                    t_phys[:, sl_lo] = 0.5 * (t_phys[:, sl_lo] + deploy7._sample_2d(phys_layers[f - 1], uv_q[:, sl_lo]))
                tr = deploy7._encode_phys(t_phys)
                tr_rel = pbr7.relight_torch(tr)[:, None]
                cand_zh = bg_zh[:, None] + dz[:, :, None, :] * coeff_t[None, None, :, None]
                pred = a8.decode_anchor_torch(cand_zh, zl_q[:, None].expand(-1, 9, -1, -1), bh_t, dh_t, node_lods_t, variant="linear")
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
        words[active] = plane4.write_indices(old, picked)
        raw_fine[f] = bytearray(words.tobytes())
    adj_blob = a8.pack_anchor(b"".join([bytes(b) for b in raw_fine] + coarse_words), bh_fp16, dh_fp16, variant="linear")
    return direct_blob, sel_blob, adj_blob


def _eval_blob_metrics(blob, kind, phys, smoke, float_grid=None, float_heads=None, t_sec=0.0):
    """Unified 81-LOD holdA + holdB + FP16 audit evaluator for both `res4_pbr` and `anchor_f3_iso`."""
    if kind == "res4_pbr":
        g_ref, h_ref = k7.unpack7(blob, "pure_res4")
        eval_fn = lambda g, h, uv, f16: k7.eval_at_lods_np(g, h, uv, "pure_res4", k7.EVAL_LODS, fp16_sim=f16)
        u8_h = None if float_heads is None else np.asarray(float_heads, dtype="<f2").astype(np.float64)
        ref_h = h_ref
    else:
        g_ref, bh_ref, dh_ref = a8.unpack_anchor(blob, variant="linear")
        eval_fn = lambda g, h, uv, f16: eval_anchor9_iso_np(g, h[0], h[1], uv, k7.EVAL_LODS, fp16_sim=f16)
        u8_h = None if float_heads is None else (
            np.asarray(float_heads[0], dtype="<f2").astype(np.float64),
            np.asarray(float_heads[1], dtype="<f2").astype(np.float64),
        )
        ref_h = (bh_ref, dh_ref)

    def _score_split(grid_a, h_a, uv_s, gt_s, gt_rel_s, f16=False):
        preds = eval_fn(grid_a, h_a, uv_s, f16)
        rows = []
        for idx_l, (pr, tg) in enumerate(zip(preds, gt_s, strict=True)):
            y = m.post(pr)
            err = (y - tg) ** 2
            mse = float(err.mean())
            cos = 4.0 * np.sum((y[:, 3:6] - 0.5) * (tg[:, 3:6] - 0.5), axis=1)
            r_mse = float(((pbr7.relight_np(y) - gt_rel_s[idx_l]) ** 2).mean())
            rows.append([
                float(-10.0 * np.log10(max(mse, 1e-12))), mse,
                float(np.percentile(np.degrees(np.arccos(cos.clip(-1.0, 1.0))), 95)),
                *[float(np.sqrt(err[:, j].mean())) for j in (6, slice(0, 3), 7, 8)],
                float(-10.0 * np.log10(max(r_mse, 1e-12))), r_mse,
            ])
        return rows

    split_rows = {}
    u8_q35, bc7_add, fp16_drop = None, None, 0.0
    for key in ("holdA", "holdB"):
        uv_s = plan4.eval_uv(key, smoke)
        gt_s = measure.reference(phys, uv_s)
        gt_rel_s = [pbr7.relight_np(t) for t in gt_s]
        split_rows[key] = _score_split(g_ref, ref_h, uv_s, gt_s, gt_rel_s)
        if key == "holdA":
            f16_rows = _score_split(g_ref, ref_h, uv_s, gt_s, gt_rel_s, f16=True)
            ref_b, f16_b = sc.brief(split_rows[key]), sc.brief(f16_rows)
            fp16_drop = ref_b["q35"] - f16_b["q35"]
            if float_grid is not None and u8_h is not None:
                g_u8 = (c.u8(float_grid).astype(np.float64) - 127.5) / 256.0
                u8_b = sc.brief(_score_split(g_u8, u8_h, uv_s, gt_s, gt_rel_s))
                u8_q35 = u8_b["q35"]
                bc7_add = ref_b["q35_mse_e6"] - u8_b["q35_mse_e6"]

    a_r, b_r = np.asarray(split_rows["holdA"]), np.asarray(split_rows["holdB"])
    pooled = 0.5 * (a_r + b_r)
    pooled[:, 0] = -10.0 * np.log10(np.maximum(pooled[:, 1], 1e-12))
    pooled[:, 3:7] = np.sqrt(0.5 * (a_r[:, 3:7] ** 2 + b_r[:, 3:7] ** 2))
    pooled[:, 7] = -10.0 * np.log10(np.maximum(pooled[:, 8], 1e-12))
    hs = sc.brief(pooled.tolist())
    return dict(
        arm=kind, bytes=len(blob), ubo_bytes=ubo_seal(kind),
        q35=hs["q35"], l0=hs["l0"], q02=hs["q02"], q25=hs["q25"], far=hs["far"],
        relit_q35=hs["relit_q35"], relit_l0=hs["relit_l0"],
        l0_normal_p95=float(pooled[0, 2]),
        l0_roughness_rmse=float(pooled[0, 3]),
        l0_color_rmse=float(pooled[0, 4]),
        l0_metallic_rmse=float(pooled[0, 5]),
        l0_ao_rmse=float(pooled[0, 6]),
        seam=dict(l2=float(pooled[16, 0]), l25=float(pooled[20, 0]), l3=float(pooled[24, 0])),
        u8_q35=u8_q35, bc7_add_e6=bc7_add, fp16_drop_db=fp16_drop,
        seconds=t_sec,
    )


def train_anchor9_iso(folder, phys, device, smoke, codec, pbr_weight, emit):
    folder = Path(folder)
    if (folder / "refit.bin").is_file() and (folder / "metrics.json").is_file():
        return (folder / "refit.bin").read_bytes(), read(folder / "metrics.json")
    folder.mkdir(parents=True, exist_ok=True)
    t0 = perf_counter()

    # Stage 1: Coarse F3..F10 + linear BaseHead -> lock REAL BC7(F3..F10)!
    coarse_words, locked_grid, base_h_fp16 = a8._stage1_coarse(phys, device, smoke, codec, pbr_weight, emit, variant="linear")
    coarse_off = int(L.off[a8.ANCHOR_MIP])
    coarse_tail_t = m.tensor(locked_grid[coarse_off:].copy(), device)
    bh_t = m.tensor(base_h_fp16.astype(np.float32), device)

    # Stage 2: Fine F0..F2 residual with STRICT F2/F3 semantic isolation (`_fine_z_iso_torch`)!
    fine_init, dh_init = a8._init_fine_residual(phys, locked_grid, base_h_fp16, variant="linear")
    fine_p = torch.nn.Parameter(m.tensor(fine_init, device))
    dh_p = torch.nn.Parameter(m.tensor(dh_init, device))
    dims = m.constants(device, L)
    source = p.fit.data_device(phys, device)
    coef_f = m.tensor(a8._fine_weights(), device)
    f_idx = torch.as_tensor(a8.FINE_LOD_IDX, device=device)
    lods_f = torch.as_tensor(a8.FINE_LOD_IDX.astype(np.float32) / 2.0, device=device)[:, None]

    counts2 = a8.SMOKE_S2 if smoke else a8.COUNTS_S2
    total2 = sum(counts2)
    uv2_gpu = torch.as_tensor(m.stream(SEED + 8200, smoke, total2, L).copy(), device=device, dtype=torch.float32)
    step = 0
    for ph, p_len in enumerate(counts2):
        opt = torch.optim.Adam([{"params": [fine_p]}, {"params": [dh_p]}], foreach=False)
        use_pbr = ph >= 2
        for i in range(p_len):
            uv = uv2_gpu[step]
            opt.zero_grad(set_to_none=True)
            st = m.stencils(uv, dims)
            z11 = m.lookup(torch.cat((fine_p, coarse_tail_t), dim=0), st)
            z_hi = _fine_z_iso_torch(z11)
            z_lo = z11[a8.ANCHOR_MIP].unsqueeze(0).expand(6, -1, -1)
            tgt = m.target(source, st)[f_idx]
            pred = a8.decode_anchor_torch(z_hi, z_lo, bh_t, dh_p, lods_f, variant="linear")
            errs = pbr7.per_sample_loss_torch(pred, tgt, "pbr", pbr_weight).mean(1) if use_pbr else (pred - tgt).square().mean((1, 2))
            loss = (coef_f * errs).sum()
            loss.backward()
            fac = 0.525 + 0.475 * math.cos(math.pi * i / max(1, p_len - 1))
            lr0 = 0.004 if ph == 0 else 0.002
            opt.param_groups[0]["lr"] = lr0 * fac
            opt.param_groups[1]["lr"] = 0.5 * lr0 * fac
            opt.step()
            with torch.no_grad():
                fine_p.clamp_(-m.LIMIT, m.LIMIT)
            step += 1
    del uv2_gpu

    # Stage 2B: 2-Round Real-BC7 Proximal ADMM under isolated semantics
    cur_fine = fine_p.detach().cpu().numpy().copy()
    cur_dh = dh_p.detach().cpu().numpy().copy()
    dual_u = np.zeros_like(cur_fine, dtype=np.float32)
    admm_sched = (
        dict(rho=0.25, steps=4 if smoke else 1536, lr_g=0.0015, lr_h=0.0007),
        dict(rho=0.60, steps=4 if smoke else 1536, lr_g=0.0010, lr_h=0.0004),
    )
    for r_idx, cfg in enumerate(admm_sched):
        z_in = np.clip(cur_fine + dual_u, -m.LIMIT, m.LIMIT)
        _, sel_b, _ = _deploy_anchor9_iso_fine(z_in, coarse_words, locked_grid, base_h_fp16, cur_dh, phys, device, smoke, codec, pbr_weight, use_adj=False)
        q_full, _, _ = a8.unpack_anchor(sel_b, variant="linear")
        q_fine = q_full[:coarse_off].astype(np.float32)
        v_full = torch.cat((m.tensor(np.clip(q_fine - dual_u, -m.LIMIT, m.LIMIT), device), coarse_tail_t), dim=0)
        pf, pd = torch.nn.Parameter(m.tensor(cur_fine, device)), torch.nn.Parameter(m.tensor(cur_dh, device))
        opt = torch.optim.Adam([{"params": [pf]}, {"params": [pd]}], foreach=False)
        uv_a_gpu = torch.as_tensor(m.stream(SEED + 9300 + 100 * r_idx, smoke, cfg["steps"], L).copy(), device=device, dtype=torch.float32)
        for i in range(cfg["steps"]):
            uv = uv_a_gpu[i]
            opt.zero_grad(set_to_none=True)
            st = m.stencils(uv, dims)
            z11 = m.lookup(torch.cat((pf, coarse_tail_t), dim=0), st)
            z_hi = _fine_z_iso_torch(z11)
            z_lo = z11[a8.ANCHOR_MIP].unsqueeze(0).expand(6, -1, -1)
            v_hi = _fine_z_iso_torch(m.lookup(v_full, st))
            pred = a8.decode_anchor_torch(z_hi, z_lo, bh_t, pd, lods_f, variant="linear")
            errs = pbr7.per_sample_loss_torch(pred, m.target(source, st)[f_idx], "pbr", pbr_weight).mean(1)
            prox = (z_hi - v_hi).square().mean((1, 2))
            loss = (coef_f * (errs + 0.5 * cfg["rho"] * prox)).sum()
            loss.backward()
            fac = 0.525 + 0.475 * math.cos(math.pi * i / max(1, cfg["steps"] - 1))
            opt.param_groups[0]["lr"] = cfg["lr_g"] * fac
            opt.param_groups[1]["lr"] = cfg["lr_h"] * fac
            opt.step()
            with torch.no_grad():
                pf.clamp_(-m.LIMIT, m.LIMIT)
        cur_fine, cur_dh = pf.detach().cpu().numpy().copy(), pd.detach().cpu().numpy().copy()
        dual_u = np.clip(0.6 * dual_u + 0.5 * (cur_fine - q_fine), -0.04, 0.04).astype("f4")
        del uv_a_gpu

    # Stage 3: Final Shading-Aware plane + adj + FP16 DetailHead refit
    dir_b, sel_b, adj_b = _deploy_anchor9_iso_fine(cur_fine, coarse_words, locked_grid, base_h_fp16, cur_dh, phys, device, smoke, codec, pbr_weight, use_adj=True)
    g_a, _, dh_a = a8.unpack_anchor(adj_b, variant="linear")
    uv_ref = p.pool("refit", smoke)
    st_r = m.stencils(m.tensor(uv_ref, device), dims)
    tr_f = m.target(source, st_r)[f_idx].transpose(0, 1).contiguous()
    z11_r = m.lookup(m.tensor(g_a, device), st_r)
    ft_hi = _fine_z_iso_torch(z11_r).transpose(0, 1).contiguous()
    ft_lo = z11_r[a8.ANCHOR_MIP].contiguous()
    lods_r = torch.as_tensor(a8.FINE_LOD_IDX.astype(np.float32) / 2.0, device=device)[None, :]
    p_dh = torch.nn.Parameter(m.tensor(dh_a, device))
    opt_f = torch.optim.Adam([p_dh], lr=0.0006, foreach=False)
    rng_f = np.random.default_rng(1803)
    with torch.no_grad():
        f0 = float((pbr7.per_sample_loss_torch(a8.decode_anchor_torch(ft_hi, ft_lo[:, None, :].expand(-1, 6, -1), bh_t, p_dh, lods_r, variant="linear"), tr_f, "pbr", pbr_weight) * coef_f).sum(-1).mean())
    steps_f = 4 if smoke else 128
    for i in range(steps_f):
        ids = torch.as_tensor(rng_f.integers(len(ft_hi), size=4096, dtype=np.int64), device=device)
        opt_f.zero_grad(set_to_none=True)
        opt_f.param_groups[0]["lr"] = 0.0006 * (0.55 + 0.45 * math.cos(math.pi * i / max(1, steps_f - 1)))
        loss = (pbr7.per_sample_loss_torch(a8.decode_anchor_torch(ft_hi[ids], ft_lo[ids, None, :].expand(-1, 6, -1), bh_t, p_dh, lods_r, variant="linear"), tr_f[ids], "pbr", pbr_weight) * coef_f).sum(-1).mean()
        loss.backward()
        opt_f.step()
    cand_dh = p_dh.detach().cpu().numpy().astype("<f2")
    with torch.no_grad():
        f1 = float((pbr7.per_sample_loss_torch(a8.decode_anchor_torch(ft_hi, ft_lo[:, None, :].expand(-1, 6, -1), bh_t, m.tensor(cand_dh.astype(np.float32), device), lods_r, variant="linear"), tr_f, "pbr", pbr_weight) * coef_f).sum(-1).mean())
    refit_b = adj_b[: L.chain + 2 * 45] + cand_dh.tobytes() if f1 < f0 else adj_b

    for k_b, blob in (("direct", dir_b), ("selected", sel_b), ("adj", adj_b), ("refit", refit_b)):
        atomic(folder / f"{k_b}.bin", blob)
    full_float = locked_grid.astype(np.float32).copy()
    full_float[:coarse_off] = cur_fine
    mt = _eval_blob_metrics(refit_b, "anchor_f3_iso", phys, smoke, full_float, (base_h_fp16, cur_dh), perf_counter() - t0)
    put(folder / "metrics.json", mt)
    return refit_b, mt


def train_or_reuse_res4_pbr(folder, name, phys, device, smoke, codec, pbr_weight, emit):
    folder = Path(folder)
    if (folder / "refit.bin").is_file() and (folder / "metrics.json").is_file():
        return (folder / "refit.bin").read_bytes(), read(folder / "metrics.json")
    folder.mkdir(parents=True, exist_ok=True)
    t0 = perf_counter()

    # Reuse exact sealed FBR-007 diag5 res4_pbr blobs when identical protocol applies!
    diag5_dir = PC / "runs/fbr007_diag5/full/cases" / name / "res4_pbr"
    if not smoke and (diag5_dir / "refit.bin").is_file() and (diag5_dir / "end.npz").is_file():
        refit_b = (diag5_dir / "refit.bin").read_bytes()
        for fn in ("direct.bin", "selected.bin", "adj.bin", "refit.bin"):
            if (diag5_dir / fn).is_file():
                atomic(folder / fn, (diag5_dir / fn).read_bytes())
        with np.load(diag5_dir / "end.npz", allow_pickle=False) as z:
            g_f, h_f = z["g"].copy(), z["h"].copy()
        mt = _eval_blob_metrics(refit_b, "res4_pbr", phys, smoke, g_f, h_f, perf_counter() - t0)
        put(folder / "metrics.json", mt)
        emit(f"  [res4_pbr] Reused exact sealed FBR-007 diag5 blob for {name}")
        return refit_b, mt

    engine = "graph" if torch.device(device).type == "cuda" and not smoke else "eager"
    g, h, _ = learn7.train(
        folder, "pure_res4", phys, device, engine, smoke, lambda *_: None,
        loss_mode="pbr", pbr_weight=pbr_weight, nl_reg=1e-4,
    )
    exports, _ = deploy7.deploy(
        "pure_res4", g, h, phys, device, smoke, lambda *_: None,
        codec=codec, loss_mode="pbr", pbr_weight=pbr_weight, use_adj=True,
    )
    for k_b, blob in exports.items():
        atomic(folder / f"{k_b}.bin", blob)
    refit_b = exports["refit"]
    mt = _eval_blob_metrics(refit_b, "res4_pbr", phys, smoke, g, h, perf_counter() - t0)
    put(folder / "metrics.json", mt)
    return refit_b, mt


# ---------------------------------------------------------------------------
# Full 21-Material Godot 4.7.2 Vulkan Benchmark (AF1 & Hardware AF4)
# ---------------------------------------------------------------------------

def run_full21_vulkan(work, blobs, names, assets, godot, models28, fbr4, smoke, emit):
    """Exact EXP-028/FBR-006 full 21-material Compute + Readback + Sponza 1440p Viewport P50 + 6-Shot AF1 & AF4."""
    work = Path(work).resolve()
    assets = Path(assets).resolve()
    godot = n.fbr_gpu.executable(godot)
    gltf = n._assets(assets)
    work.mkdir(parents=True, exist_ok=True)
    root28 = None if smoke else n._models(models28)
    f6_map = {} if smoke else n5.f6_files(fbr4)
    pure_root = PC / "runs/fbr006_full21/full/cases"

    arm_tags = ["res4_pbr", "anchor_f3_iso"] if smoke else [n.DIRECT, n.B, "f6", "pure", "res4_pbr", "anchor_f3_iso"]
    af4_tags = ["res4_pbr", "anchor_f3_iso"] if smoke else [n.DIRECT, "pure", "res4_pbr", "anchor_f3_iso"]

    with TemporaryDirectory(dir=work, ignore_cleanup_errors=True) as tmp:
        td = Path(tmp)
        bank = {}
        for name in names:
            dest = td / name
            items = {}
            if not smoke:
                items, _ = n5._old(name, root28 / name, dest, assets)
                f6_b = f6_map[name].read_bytes()
                items["f6"] = n7.staged(dest / "f6", name, "f6", f6_b)
                atomic(dest / "f6/weights.fp16", f6_b[L.chain:])
                pure_b = (pure_root / name / "pure/refit.bin").read_bytes()
                items["pure"] = n7.staged(dest / "pure", name, "pure", pure_b)
            items["res4_pbr"] = n7.staged(dest / "res4_pbr", name, "res4_pbr", blobs[name]["res4_pbr"])
            items["anchor_f3_iso"] = n8.stage_anchor(dest / "anchor_f3_iso", name, blobs[name]["anchor_f3_iso"], variant="linear")
            bank[name] = items

        # 1. Per-material Vulkan 1440p Compute timing + hardware readback verification (`main` + `far`)
        compute_log = {}
        for idx_m, name in enumerate(names, 1):
            emit(f"Vulkan compute {idx_m}/{len(names)} {name} ({' '.join(arm_tags)})")
            compute_log[name] = {}
            for key in ("main", "far"):
                far = key == "far"
                uv, lods, mix, pts = n5.probes(far, smoke)
                w, h = (192, 104) if smoke else n.MASK_SIZE
                active = [a for a in arm_tags if a not in (n.B, n.DIRECT) or not far]
                rows = n5.orders(active)
                seq = rows[:1] if smoke else (rows if len(active) % 2 else rows + rows[::-1])
                rd_dir = work / f"rd_{key}_{name}"
                rd_dir.mkdir(exist_ok=True)
                pt_file = td / f"pts_{key}_{name}.f32"
                rand = n._random_uv(w, h)
                atomic(pt_file, pts.tobytes() + rand)
                cfg = dict(
                    count=len(pts), width=w, height=h, warm=0 if smoke else 4, orders=seq,
                    points=pt_file.as_posix(),
                    patterns=len(n.bench.TRANS if far else n.bench.FRAMES),
                    arms={}, chains={},
                )
                for label in active:
                    item = bank[name][label]
                    cfg["chains"][label] = [dict(f, mips=11) for f in item["images"]] if label == n.DIRECT else item["chains"]
                    cfg["arms"][label] = dict(arch=label, packed=item.get("packed", ""), shader=shader_seal(label, len(pts), far))
                    if far and label == "anchor_f3_iso":
                        cfg["arms"]["anchor_f3_iso_raw"] = dict(cfg["arms"][label], shader=shader_seal(label, len(pts), far, raw=True))
                rec = n._run(rd_dir, godot, n8.RD_QUEUE, cfg, smoke)
                score = None if far or smoke else n5._historical(name, assets, uv[:-128])
                refs = {}
                for label, spec in cfg["arms"].items():
                    tag = spec["arch"]
                    meta = rec["arms"][label]
                    if tag not in refs:
                        if tag == "anchor_f3_iso":
                            refs[tag] = eval_anchor9_iso_np(*a8.unpack_anchor(blobs[name][tag], variant="linear"), uv, lods)
                        elif tag == "res4_pbr":
                            refs[tag] = k7.eval_at_lods_np(*k7.unpack7(blobs[name][tag], "pure_res4"), uv, "pure_res4", lods)
                        elif tag == "pure":
                            pb = (pure_root / name / "pure/refit.bin").read_bytes()
                            refs[tag] = k7.eval_at_lods_np(*k7.unpack7(pb, "pure"), uv, "pure", lods)
                        elif tag == "f6":
                            refs[tag] = n5.c.interpolate(n.bench.reference(n.NEW, bank[name][tag], uv), lods)
                        else:
                            refs[tag] = n5.c.interpolate(n.bench.reference(tag, bank[name][tag], uv), lods)
                    values = np.fromfile(rd_dir / (label + ".f32"), "<f4").reshape(len(lods) + 1, len(uv), 9)
                    if label.endswith("_raw"):
                        meta.update(n5._raw_errors(values, refs[tag], mix))
                    else:
                        meta.update(n._check_readback(values, m.post(refs[tag]), mix))
                        if score is not None:
                            meta["historical"] = score(values)
                    ea = np.asarray(meta["errors"])
                    require(ea[:, 0].max() <= 0.005 and ea[:, 1].max() <= 0.025, f"readback error {name} {label} max_mae={ea[:,0].max():.6f}")
                    if not label.endswith("_raw"):
                        lo_n, hi_n = meta["normal"]
                        require(0.999 < lo_n <= hi_n < 1.001, f"bad normal len {name} {label}: {meta['normal']}")
                compute_log[name][key] = rec

        # 2. Full 21-Material Sponza AF1 & AF4 Scene Render (6-Shot RGB8 PSNR + Williams-balanced 1440p Viewport GPU P50!)
        scene_logs = {}
        for aniso in (False, True):
            mode_str = "AF4" if aniso else "AF1"
            s_tags = af4_tags if aniso else arm_tags
            steps = [0] if smoke else ["images", *range(len(n5.orders(s_tags)))]
            records = []
            for step in steps:
                emit(f"Sponza {mode_str} step={step} ({len(names)} mats, {' '.join(s_tags)})")
                if smoke:
                    plan, paths, fov = n._scene_plan(256, 144, 0, True)
                    seq_s = list(s_tags)
                else:
                    is_img = step == "images"
                    w_s, h_s = n.IMAGE_SIZE if is_img else n.MASK_SIZE
                    plan, paths, fov = n._scene_plan(w_s, h_s, "images" if is_img else 0, False)
                    seq_s = [n8.REF, *s_tags] if is_img else n5.orders(s_tags)[step]
                timed = (step != "images")
                sc_dir = work / f"scene_{mode_str.lower()}_{step}"
                sc_dir.mkdir(parents=True, exist_ok=True)
                specs, jobs = {}, []
                for label in seq_s:
                    specs[label] = dict(items=[bank[k][label] for k in names], shader=shader_seal(label, aniso=aniso), bytes=ubo_seal(label))
                    jobs.append(dict(label=label, arm=label, prefix=len(names)))
                    if not timed:
                        (sc_dir / label).mkdir(exist_ok=True)
                cfg_s = dict(
                    bank=specs, jobs=jobs, mode=seq_s[0], arm=seq_s[0],
                    materials=specs[seq_s[0]]["items"], shader=specs[seq_s[0]]["shader"],
                    gltf=gltf, timing=timed, warm=plan["warm"],
                    width=plan["size"][0], height=plan["size"][1], paths=paths, fov=fov,
                )
                r = n._run(sc_dir, godot, n8.SCENE_QUEUE, cfg_s, smoke)
                require(r["size"] == plan["size"], "viewport size mismatch")
                rec_s = dict(size=plan["size"], count=plan["count"], order=seq_s, step=step, aniso=bool(aniso), samples={}, sse_rgb8={})
                for label, run_rec in r["runs"].items():
                    rec_s["samples"][label] = {}
                    if not timed:
                        rec_s["sse_rgb8"][label] = {}
                    for tr in n.TRACKS:
                        q = run_rec["tracks"][tr]
                        if timed:
                            rec_s["samples"][label][tr] = q["times"]
                        else:
                            rec_s["samples"][label][tr], rec_s["sse_rgb8"][label][tr] = n._screens(sc_dir, label, tr, plan["size"], plan["count"])
                records.append(rec_s)
            scene_logs[mode_str] = dict(tags=s_tags, records=records)

    if smoke:
        emit("SEAL21 SMOKE PASSED (1-mat training + Vulkan compute readback + AF1/AF4 spatial shaders verified!)")
        return

    # Summarize 21-Material Vulkan Compute + Viewport P50 + 6-Shot Render PSNR!
    q35_idx = [i for i in range(41) if i % 8 != 0]
    lines = ["=== 1. Full 21-Material Vulkan Hardware Readback & 1440p Compute Timing (us) ==="]
    lines.append(f"{'arm':<14} | {'UBO':>5} | {'LOD0':>6} {'Q35':>6} {'n0P95':>6} | {'L0_us':>6} {'Ramp':>6} {'Split':>6} {'Stripe':>6} {'RandUV':>7} | {'L6_us':>6}")
    lines.append("-" * 102)
    for tag in arm_tags:
        l0s, q35s, n0s, l6s = [], [], [], []
        pats = {k: [] for k in (1, 2, 3, 4, 5)}
        for m_name in names:
            rec_m = compute_log[m_name]["main"]
            hm = rec_m["arms"][tag]["historical"]
            mses = hm["mse"]
            l0s.append(-10.0 * math.log10(max(mses[0], 1e-12)))
            q35s.append(statistics.mean(-10.0 * math.log10(max(mses[i], 1e-12)) for i in q35_idx))
            n0s.append(hm["n0"])
            for pat in pats:
                ts = [r[3] / 1000.0 for r in rec_m["timings"] if r[1] == pat and r[2] == tag]
                if ts:
                    pats[pat].append(statistics.median(ts))
            rec_f = compute_log[m_name]["far"]
            ts6 = [r[3] / 1000.0 for r in rec_f["timings"] if r[1] == 3 and r[2] == tag]
            if ts6:
                l6s.append(statistics.median(ts6))
        l6_str = f"{statistics.median(l6s):6.2f}" if l6s else "     —"
        lines.append(
            f"{tag:<14} | {ubo_seal(tag):4d}B | {statistics.mean(l0s):6.2f} {statistics.mean(q35s):6.3f} {statistics.mean(n0s):5.2f}d | "
            f"{statistics.median(pats[1]):6.2f} {statistics.median(pats[2]):6.2f} {statistics.median(pats[3]):6.2f} "
            f"{statistics.median(pats[4]):6.2f} {statistics.median(pats[5]):7.2f} | {l6_str}"
        )

    for mode_str in ("AF1", "AF4"):
        s_tags = scene_logs[mode_str]["tags"]
        recs = scene_logs[mode_str]["records"]
        img = recs[0]
        w_im, h_im = img["size"]
        denom = float(w_im * h_im * 3 * (255 ** 2))
        timed_rounds = recs[1:]
        round_p50 = {t: {tr: [] for tr in n.TRACKS} for t in s_tags}
        for r in timed_rounds:
            for t in s_tags:
                for tr in n.TRACKS:
                    round_p50[t][tr].append(statistics.median([row[1] for row in r["samples"][t][tr]]))

        lines.append("")
        lines.append(f"=== 2. Full 21-Material Sponza {mode_str}: 6-Shot 1440x810 Render PSNR (dB) & 1440p Viewport GPU P50 (ms) ===")
        lines.append(f"{'arm':<14} | {'walk0':>6} {'walk1':>6} {'walk2':>6} {'hold0':>6} {'hold1':>6} {'hold2':>6} | {'6-avg':>6} | {'walkP50':>7} {'holdP50':>7} | {'dBC7_w':>7} {'dBC7_h':>7}")
        lines.append("-" * 114)
        for tag in s_tags:
            psnrs = []
            for tr in ("walk", "holdout"):
                for sse in img["sse_rgb8"][tag][tr]:
                    psnrs.append(-10.0 * math.log10(max(sse / denom, 1e-12)))
            w_p50 = statistics.median(round_p50[tag]["walk"])
            h_p50 = statistics.median(round_p50[tag]["holdout"])
            dw = statistics.median(a - b for a, b in zip(round_p50[tag]["walk"], round_p50[n.DIRECT]["walk"])) * 1000.0
            dh = statistics.median(a - b for a, b in zip(round_p50[tag]["holdout"], round_p50[n.DIRECT]["holdout"])) * 1000.0
            lines.append(
                f"{tag:<14} | " + " ".join(f"{v:6.2f}" for v in psnrs)
                + f" | {statistics.mean(psnrs):6.3f} | {w_p50:7.4f} {h_p50:7.4f} | {dw:+6.1f}u {dh:+6.1f}u"
            )

    summary = "\n".join(lines)
    atomic(work / "seal21_vulkan_summary.txt", (summary + "\n").encode("utf-8"))
    atomic(work / "seal21_vulkan_log.json.gz", gzip.compress(json.dumps(dict(compute=compute_log, scenes=scene_logs)).encode("utf-8"), compresslevel=6))
    emit("\n" + summary)

    # Save visual comparison strip on Sponza `walk-1` & `holdout-1` (AF1 + AF4)!
    for mode_str, s_tags in (("AF1", arm_tags), ("AF4", af4_tags)):
        img_dir = work / f"scene_{mode_str.lower()}_images"
        ref_rgb = np.fromfile(img_dir / "reference/walk.rgb", dtype=np.uint8).reshape(3, 810, 1440, 3)
        # Crop rich curtain+archway region in walk-1 (frame index 1) and hold-1 (frame index 1)
        for tr_name, f_idx, (y0, x0, ch, cw) in (("walk1", 1, (160, 420, 460, 460)), ("hold1", 1, (160, 460, 460, 460))):
            tr_file = "walk.rgb" if tr_name.startswith("walk") else "holdout.rgb"
            gt_tile = np.fromfile(img_dir / "reference" / tr_file, dtype=np.uint8).reshape(3, 810, 1440, 3)[f_idx, y0:y0+ch, x0:x0+cw]
            cols = [("Reference", gt_tile)]
            for tag in s_tags:
                t_tile = np.fromfile(img_dir / tag / tr_file, dtype=np.uint8).reshape(3, 810, 1440, 3)[f_idx, y0:y0+ch, x0:x0+cw]
                cols.append((tag, t_tile))
            pad, lbl = 8, 24
            canvas = Image.new("RGB", (len(cols) * cw + (len(cols) + 1) * pad, lbl + 2 * (ch + pad) + pad), (20, 20, 24))
            draw = ImageDraw.Draw(canvas)
            for ci, (title, tile) in enumerate(cols):
                px = pad + ci * (cw + pad)
                draw.text((px + 4, 4), f"{mode_str} {tr_name}: {title}", fill=(240, 240, 240))
                canvas.paste(Image.fromarray(tile), (px, lbl))
                err = np.abs(tile.astype(np.float32) - gt_tile.astype(np.float32)).mean(-1) * 10.0
                hm = np.stack([np.clip(err, 0, 255), np.clip(err * 0.45, 0, 255), np.clip((err - 128) * 1.5, 0, 255)], axis=-1).astype(np.uint8)
                canvas.paste(Image.fromarray(hm), (px, lbl + ch + pad))
            canvas.save(work / f"sponza_{mode_str.lower()}_{tr_name}_compare.png")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--work", type=Path, default=PC / "runs/fbr008_seal21")
    ap.add_argument("--assets", type=Path, default=PC / "runs/exp025/assets")
    ap.add_argument("--models28", type=Path, default=Path(r"C:\Users\Link\Dev\ntc-pc\pc\runs\exp028"))
    ap.add_argument("--fbr4", type=Path, default=Path(r"C:\Users\Link\Dev\ntc-fbr004-fast\pc\runs\fbr004-fast"))
    ap.add_argument("--godot", type=Path, default=Path(r"C:\Users\Link\AppData\Local\LFNTC\exp021a\tools\godot472\Godot_v4.7.2-stable_win64_console.exe"))
    ap.add_argument("--codec", default="plane", choices=deploy7.CODECS)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    emit = lambda msg: print(msg, flush=True)
    args.work.mkdir(parents=True, exist_ok=True)
    names = ("floor",) if args.smoke else list(n.NAMES)
    t_all = perf_counter()

    blobs = {}
    metrics = {"res4_pbr": {}, "anchor_f3_iso": {}}

    for idx, name in enumerate(names, 1):
        emit(f"\n=== [{idx}/{len(names)}] Material: {name} ===")
        phys = p.source(name, args.assets)
        blobs[name] = {}

        # Tier 1: res4_pbr (1-fetch)
        b_r4, m_r4 = train_or_reuse_res4_pbr(args.work / "models" / name / "res4_pbr", name, phys, args.device, args.smoke, args.codec, 1.0, emit)
        blobs[name]["res4_pbr"] = b_r4
        metrics["res4_pbr"][name] = m_r4
        emit(f"  [res4_pbr]      Q35={m_r4['q35']:.3f} L0={m_r4['l0']:.2f} n0={m_r4['l0_normal_p95']:.2f}d relQ35={m_r4['relit_q35']:.2f} f16d={m_r4['fp16_drop_db']:.3f}")

        # Tier 2: anchor_f3_iso (single-chain 8D isolated)
        b_a3, m_a3 = train_anchor9_iso(args.work / "models" / name / "anchor_f3_iso", phys, args.device, args.smoke, args.codec, 1.0, emit)
        blobs[name]["anchor_f3_iso"] = b_a3
        metrics["anchor_f3_iso"][name] = m_a3
        emit(
            f"  [anchor_f3_iso] Q35={m_a3['q35']:.3f} L0={m_a3['l0']:.2f} n0={m_a3['l0_normal_p95']:.2f}d relQ35={m_a3['relit_q35']:.2f} "
            f"| seam({m_a3['seam']['l2']:.2f}/{m_a3['seam']['l25']:.2f}/{m_a3['seam']['l3']:.2f}) f16d={m_a3['fp16_drop_db']:.3f}"
        )

        gc.collect()
        if torch.device(args.device).type == "cuda":
            torch.cuda.empty_cache()

    if not args.smoke:
        # Save per-material CSV + aggregate quality summary
        csv_path = args.work / "materials.csv"
        with csv_path.open("w", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh)
            w.writerow([
                "material", "res4_q35", "res4_l0", "res4_n0p95", "res4_relQ35", "res4_relL0", "res4_bc7Add",
                "f3iso_q35", "f3iso_l0", "f3iso_n0p95", "f3iso_relQ35", "f3iso_relL0", "f3iso_bc7Add",
                "f3iso_L2", "f3iso_L25", "f3iso_L3", "dQ35", "dL0", "dn0p95", "dRelQ35",
            ])
            for name in names:
                r4, a3 = metrics["res4_pbr"][name], metrics["anchor_f3_iso"][name]
                w.writerow([
                    name, f"{r4['q35']:.3f}", f"{r4['l0']:.3f}", f"{r4['l0_normal_p95']:.3f}", f"{r4['relit_q35']:.3f}", f"{r4['relit_l0']:.3f}", f"{r4['bc7_add_e6']:.2f}",
                    f"{a3['q35']:.3f}", f"{a3['l0']:.3f}", f"{a3['l0_normal_p95']:.3f}", f"{a3['relit_q35']:.3f}", f"{a3['relit_l0']:.3f}", f"{a3['bc7_add_e6']:.2f}",
                    f"{a3['seam']['l2']:.3f}", f"{a3['seam']['l25']:.3f}", f"{a3['seam']['l3']:.3f}",
                    f"{a3['q35']-r4['q35']:+.3f}", f"{a3['l0']-r4['l0']:+.3f}", f"{a3['l0_normal_p95']-r4['l0_normal_p95']:+.3f}", f"{a3['relit_q35']-r4['relit_q35']:+.3f}",
                ])
        agg = {}
        for arm in ("res4_pbr", "anchor_f3_iso"):
            rows = list(metrics[arm].values())
            agg[arm] = {
                k: float(statistics.mean(r[k] for r in rows if r[k] is not None))
                for k in ("q35", "l0", "q02", "q25", "far", "relit_q35", "relit_l0", "l0_normal_p95", "l0_color_rmse", "l0_roughness_rmse", "l0_metallic_rmse", "bc7_add_e6", "fp16_drop_db")
            }
        put(args.work / "quality_summary.json", dict(materials=names, aggregate=agg, by_arm=metrics, seconds=perf_counter() - t_all))
        emit(
            f"\n=== 21-Material Quality Summary (holdA + holdB pooled) ===\n"
            f"  res4_pbr      : Q35={agg['res4_pbr']['q35']:.3f} L0={agg['res4_pbr']['l0']:.2f} n0={agg['res4_pbr']['l0_normal_p95']:.2f}d relQ35={agg['res4_pbr']['relit_q35']:.2f} relL0={agg['res4_pbr']['relit_l0']:.2f} bc7Add={agg['res4_pbr']['bc7_add_e6']:.1f} f16d={agg['res4_pbr']['fp16_drop_db']:.4f}\n"
            f"  anchor_f3_iso : Q35={agg['anchor_f3_iso']['q35']:.3f} L0={agg['anchor_f3_iso']['l0']:.2f} n0={agg['anchor_f3_iso']['l0_normal_p95']:.2f}d relQ35={agg['anchor_f3_iso']['relit_q35']:.2f} relL0={agg['anchor_f3_iso']['relit_l0']:.2f} bc7Add={agg['anchor_f3_iso']['bc7_add_e6']:.1f} f16d={agg['anchor_f3_iso']['fp16_drop_db']:.4f}"
        )

    # Full 21-material Godot 4.7.2 Vulkan benchmark!
    run_full21_vulkan(args.work / "native", blobs, names, args.assets, args.godot, args.models28, args.fbr4, args.smoke, emit)
    emit(f"\nFBR-008 SEAL21 COMPLETE in {(perf_counter() - t_all)/60.0:.1f} min -> {args.work}")


if __name__ == "__main__":
    main()
