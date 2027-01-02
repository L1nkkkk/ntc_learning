"""FBR-008 Quick Verification (~5 min):
1. `F2/F3` Semantic Isolation (`zh` strictly clamped to `<= LOD 2.0`, never blending residual F2 with base F3)
   on `anchor_f3_linear` (8ch, 320 B UBO) — testing BOTH AF1 seam (L2/L2.5/L3) AND hardware AF4 (`walk1/hold0`)!
2. Zero-retrain unrolled `casc8_8_unroll` (eliminating `float y[8]` + odd-loop dynamic UBO indexing that caused
   the `+9.68 us` compiler regression on RTX 5060 Ti).
3. Zero-retrain coherent-skip `f3lin_8_iso_skip` (`if (l < 3.0)` skipping 2nd fetch & DetailHead on far surfaces `L6`).
"""

import argparse
import gc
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
sys.path[:0] = [str(HERE)] + [str(PC / d) for d in ("fbr007", "fbr006", "fbr005", "fbr004", "fbr003")]

import anchor8 as a8
import common7 as k7
from common7 import L, SEED, atomic, c, m, p, put, read, require
from codec3 import block_bank
import deploy7
import measures3 as measure
import native3 as n
import native5 as n5
import native7 as n7
import native8 as n8
import out8_bench as o8
import pbr7
import plan4
import plane4
import score7 as sc

FINE_MAX_MIP = a8.ANCHOR_MIP - 1  # 2 (F2 = 256^2) -> strict semantic wall between F0..F2 (residual) and F3..F10 (base)!


def eval_anchor8_iso_np(grid, bh, dh, uv, tag="anchor_f3_linear", lods=k7.EVAL_LODS, fp16_sim=False):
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
    return o8.decode_anchor8_np(z_hi, z_lo, bh, dh, lam[:, None], tag, fp16_sim=fp16_sim)


def _fine_z_iso_torch(z11):
    """Map [11, B, 4] mip features -> 6 fine LODs [0.0, 0.5, 1.0, 1.5, 2.0, 2.5] strictly within F0..F2!
    At LOD 2.5, z_hi = F2 (z11[2]) — ZERO F3 contamination!"""
    return torch.stack((
        z11[0],
        0.5 * (z11[0] + z11[1]),
        z11[1],
        0.5 * (z11[1] + z11[2]),
        z11[2],
        z11[2],  # LOD 2.5 -> min(2.5, 2.0) = 2.0 -> PURE F2!
    ), dim=0)


@torch.no_grad()
def _deploy_iso_fine(fine_flat, coarse_words, locked_grid, bh_fp16, dh, phys, device, smoke, codec, pbr_weight, use_adj):
    tag = "anchor_f3_linear"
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
            mroot = o8._fine_metric8(layers[f], f3_layer, bh_fp16, dh_fp16.astype(np.float32), tag, device, pbr_weight)
            nblk = len(raw_blk)
            extra = np.empty((13, nblk, 16), dtype=np.uint8)
            for s0 in range(0, nblk, 8192):
                sl = slice(s0, s0 + 8192)
                extra[0, sl] = plane4.same(base5[0, sl], raw_blk[sl])
                extra[1:, sl] = plane4.planes(raw_blk[sl], mroot).swapaxes(0, 1)
            banks.append(np.concatenate([base5, extra], axis=0))

    fine_words = [b[0].tobytes() for b in banks]
    direct_blob = o8.pack8(b"".join(fine_words + coarse_words), np.concatenate([bh_fp16, dh_fp16]), tag)
    g_cur, bh_arr, dh_arr = o8.unpack8(direct_blob, tag)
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
    lod_arr = np.arange(6, dtype=np.float64) / 2.0  # 0.0, 0.5, 1.0, 1.5, 2.0, 2.5
    # Exact trilinear weights of mip f in min(lam, 2.0):
    # f=0 -> [1.0, 0.5, 0, 0, 0, 0]
    # f=1 -> [0, 0.5, 1.0, 0.5, 0, 0]
    # f=2 -> [0, 0, 0, 0.5, 1.0, 1.0]  <-- LOD 2.5 has weight 1.0 on F2!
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
                pred8 = o8.decode_anchor8_torch(cand_zh, zl, bh_t, dh_t, lod_vals, tag)
                tgt = truth[pt[:, None], lods_idx]
                tgt_rel = pbr7.relight_torch(tgt)[:, None]
                per = o8.per_sample_loss_8ch_torch(pred8, tgt[:, None], pbr_weight, target_relit=tgt_rel)
                costs.append((per * scale).sum(-1))
            cost = torch.cat(costs).cpu().numpy()
            totals = np.stack([np.bincount(blocks, v, minlength=count) for v in cost.T])
            win = totals.argmin(0)
            local = win[blocks]
            winners[blocks] = local
            chosen_dz = delta_z[torch.arange(len(rows), device=device), torch.as_tensor(local, device=device)]
            feat_hi[r[:, None], lods_idx] += chosen_dz[:, None, :] * trilin_w[0]
        sel_words[f] = bank[winners, np.arange(count)].tobytes()

    sel_blob = o8.pack8(b"".join(sel_words + coarse_words), np.concatenate([bh_fp16, dh_fp16]), tag)
    if not use_adj:
        return direct_blob, sel_blob, sel_blob

    g_adj, _, _ = o8.unpack8(sel_blob, tag)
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
        # At f==2, LOD 2.5 uses 1.0 * F2 (not 0.5 * F2), so double coeff on sl_hi!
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
                # For f < 2, blend f and f+1; for f == 2, LOD 2.5 stays strictly on F2!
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
                pred8 = o8.decode_anchor8_torch(cand_zh, zl_q[:, None].expand(-1, 9, -1, -1), bh_t, dh_t, node_lods_t, tag)
                per = o8.per_sample_loss_8ch_torch(pred8, tr[:, None], pbr_weight, target_relit=tr_rel)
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
    adj_blob = o8.pack8(b"".join([bytes(b) for b in raw_fine] + coarse_words), np.concatenate([bh_fp16, dh_fp16]), tag)
    return direct_blob, sel_blob, adj_blob


def train_f3lin_8ch_iso(folder, phys, device, smoke=False, codec="plane", pbr_weight=1.0, emit=print):
    """Train 8ch `anchor_f3_linear` with strict F2/F3 semantic isolation (reusing Stage 1 locked BC7(F3..F10) cleanly)."""
    tag = "anchor_f3_linear"
    sp = o8.SPECS_8CH[tag]
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    t0 = perf_counter()
    dims = m.constants(device, L)
    source = p.fit.data_device(phys, device)
    ch8_t = torch.as_tensor(o8.CH8_IDX_NP, device=device)

    # Reuse identical Stage 1 locked coarse BC7(F3..F10) + BaseHead from existing 8ch run if present!
    prev_blob_p = PC / "runs/fbr008_out8/weave_8ch/anchor_f3_linear/refit.bin"
    coarse_off = int(L.off[a8.ANCHOR_MIP])
    if prev_blob_p.is_file() and not smoke:
        prev_b = prev_blob_p.read_bytes()
        ends = np.cumsum((0, *L.sizes))
        coarse_words = [prev_b[a:b] for a, b in zip(ends[a8.ANCHOR_MIP:], ends[a8.ANCHOR_MIP + 1:])]
        grid_lock, bh_f64, _ = o8.unpack8(prev_b, tag)
        base_h_fp16 = bh_f64.astype("<f2")
        emit("  [iso] Reused exact locked Stage1 BC7(F3..F10) + BaseHead(pure8) for 100% controlled A/B!")
    else:
        raise RuntimeError(f"Expected prior Stage1 blob at {prev_blob_p}")

    coarse_tail_t = m.tensor(grid_lock[coarse_off:].copy(), device)
    bh_t = m.tensor(base_h_fp16.astype(np.float32), device)

    # Stage 2: Fine F0..F2 residual with STRICT F2/F3 semantic isolation (`_fine_z_iso_torch`)!
    fine_init, dh_init = o8._init_fine8(phys, grid_lock, base_h_fp16, tag)
    fine_p = torch.nn.Parameter(m.tensor(fine_init, device))
    dh_p = torch.nn.Parameter(m.tensor(dh_init, device))
    coef_f = m.tensor(a8._fine_weights(), device)
    f_idx = torch.as_tensor(a8.FINE_LOD_IDX, device=device)
    lods_f = torch.as_tensor(a8.FINE_LOD_IDX.astype(np.float32) / 2.0, device=device)[:, None]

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
            z_hi = _fine_z_iso_torch(z11)
            z_lo = z11[a8.ANCHOR_MIP].unsqueeze(0).expand(6, -1, -1)
            tgt9 = m.target(source, st)[f_idx]
            pred8 = o8.decode_anchor8_torch(z_hi, z_lo, bh_t, dh_p, lods_f, tag)
            errs = o8.per_sample_loss_8ch_torch(pred8, tgt9, pbr_weight).mean(1) if use_pbr else (pred8 - tgt9[..., ch8_t]).square().mean((1, 2))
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
        emit(f"  [iso f3lin8] Stage2 ph={ph} ({step}/{total2}) loss={float(loss.detach()):.6g}")

    # 2-Round Real-BC7 ADMM under exact isolated semantics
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
        _, sel_b, _ = _deploy_iso_fine(z_in, coarse_words, grid_lock, base_h_fp16, cur_dh, phys, device, smoke, codec, pbr_weight, use_adj=False)
        q_full, _, _ = o8.unpack8(sel_b, tag)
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
            z_hi = _fine_z_iso_torch(z11)
            z_lo = z11[a8.ANCHOR_MIP].unsqueeze(0).expand(6, -1, -1)
            v_hi = _fine_z_iso_torch(m.lookup(v_full, st))
            pred8 = o8.decode_anchor8_torch(z_hi, z_lo, bh_t, pd, lods_f, tag)
            errs = o8.per_sample_loss_8ch_torch(pred8, m.target(source, st)[f_idx], pbr_weight).mean(1)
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
        gap1 = float(np.sqrt(np.mean((cur_fine - q_fine) ** 2)))
        dual_u = np.clip(0.6 * dual_u + 0.5 * (cur_fine - q_fine), -0.04, 0.04).astype("f4")
        emit(f"  [iso f3lin8] ADMM r={r_idx+1}/2 ({perf_counter()-t_p:.1f}s) rms(z-q): {gap0:.5f}->{gap1:.5f}")

    # Final deploy + DetailHead refit
    dir_b, sel_b, adj_b = _deploy_iso_fine(cur_fine, coarse_words, grid_lock, base_h_fp16, cur_dh, phys, device, smoke, codec, pbr_weight, use_adj=True)
    g_a, _, dh_a = o8.unpack8(adj_b, tag)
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
        f0 = float((o8.per_sample_loss_8ch_torch(o8.decode_anchor8_torch(ft_hi, ft_lo[:, None, :].expand(-1, 6, -1), bh_t, p_dh, lods_r, tag), tr_f, pbr_weight) * coef_f).sum(-1).mean())
    steps_f = 4 if smoke else 128
    for i in range(steps_f):
        ids = torch.as_tensor(rng_f.integers(len(ft_hi), size=4096, dtype=np.int64), device=device)
        opt_f.zero_grad(set_to_none=True)
        opt_f.param_groups[0]["lr"] = 0.0006 * (0.55 + 0.45 * math.cos(math.pi * i / max(1, steps_f - 1)))
        loss = (o8.per_sample_loss_8ch_torch(o8.decode_anchor8_torch(ft_hi[ids], ft_lo[ids, None, :].expand(-1, 6, -1), bh_t, p_dh, lods_r, tag), tr_f[ids], pbr_weight) * coef_f).sum(-1).mean()
        loss.backward()
        opt_f.step()
    cand_dh = p_dh.detach().cpu().numpy().astype("<f2")
    with torch.no_grad():
        f1 = float((o8.per_sample_loss_8ch_torch(o8.decode_anchor8_torch(ft_hi, ft_lo[:, None, :].expand(-1, 6, -1), bh_t, m.tensor(cand_dh.astype(np.float32), device), lods_r, tag), tr_f, pbr_weight) * coef_f).sum(-1).mean())
    refit_b = adj_b[: L.chain + 2 * sp["base_params"]] + cand_dh.tobytes() if f1 < f0 else adj_b
    for k_b, blob in (("direct", dir_b), ("selected", sel_b), ("adj", adj_b), ("refit", refit_b)):
        atomic(folder / f"{k_b}.bin", blob)

    # Evaluate holdA + holdB including L2 / L2.5 / L3 seam!
    g_ref, bh_ref, dh_ref = o8.unpack8(refit_b, tag)
    split_rows = {}
    for key in ("holdA", "holdB"):
        uv_s = plan4.eval_uv(key, smoke)
        gt_s = measure.reference(phys, uv_s)
        gt_rel_s = [pbr7.relight_np(t) for t in gt_s]
        preds8 = eval_anchor8_iso_np(g_ref, bh_ref, dh_ref, uv_s, tag, k7.EVAL_LODS)
        rows = []
        for idx_l, (pr8, tg) in enumerate(zip(preds8, gt_s, strict=True)):
            y = o8.post8_np(pr8)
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
        split_rows[key] = rows
    a_r, b_r = np.asarray(split_rows["holdA"]), np.asarray(split_rows["holdB"])
    pooled = 0.5 * (a_r + b_r)
    pooled[:, 0] = -10.0 * np.log10(np.maximum(pooled[:, 1], 1e-12))
    pooled[:, 7] = -10.0 * np.log10(np.maximum(pooled[:, 8], 1e-12))
    hs = sc.brief(pooled.tolist())
    mt = dict(
        q35=hs["q35"], l0=hs["l0"], relit_q35=hs["relit_q35"], relit_l0=hs["relit_l0"],
        l0_normal_p95=float(pooled[0, 2]),
        seam=dict(l2=float(pooled[16, 0]), l25=float(pooled[20, 0]), l3=float(pooled[24, 0])),
        seconds=perf_counter() - t0,
    )
    put(folder / "metrics.json", mt)
    emit(
        f"  RESULT f3lin8_iso: Q35={mt['q35']:.3f} L0={mt['l0']:.2f} n0={mt['l0_normal_p95']:.2f}d "
        f"| seam(L2={mt['seam']['l2']:.2f}, L2.5={mt['seam']['l25']:.2f}, L3={mt['seam']['l3']:.2f}) ({mt['seconds']:.0f}s)"
    )
    return refit_b, mt


# ---------------------------------------------------------------------------
# Optimized Unrolled Shaders (casc8_8_unroll, f3lin_8_iso, f3lin_8_iso_skip)
# ---------------------------------------------------------------------------

def shader_casc8_8_unroll(count=None, far=False, aniso=False):
    fetch = "texture(atlas, p)" if aniso else "textureLod(atlas, p, l)"
    core = f"""
void read_head(vec2 p,float lod,out vec3 a,out vec3 b,out vec3 c){{
    float l = clamp(lod, 0.0, 10.0);
    vec4 z = ({fetch} - 0.5) * (255.0 / 256.0);
    vec4 h1a = max(vec4(dot(weights[21], z), dot(weights[22], z), dot(weights[23], z), dot(weights[24], z)) + weights[25], vec4(0.0));
    vec4 h1b = max(vec4(dot(weights[26], z), dot(weights[27], z), dot(weights[28], z), dot(weights[29], z)) + weights[30], vec4(0.0));
    a = clamp(vec3(
        dot(weights[0], z) + dot(weights[8],  h1a) + dot(weights[13], h1b) + weights[36].x,
        dot(weights[1], z) + dot(weights[9],  h1a) + dot(weights[14], h1b) + weights[36].y,
        dot(weights[2], z) + dot(weights[10], h1a) + dot(weights[15], h1b) + weights[36].z
    ), 0.0, 1.0);
    vec2 nxy = 2.0 * clamp(vec2(
        dot(weights[3], z) + dot(weights[11], h1a) + dot(weights[16], h1b) + weights[36].w,
        dot(weights[4], z) + dot(weights[12], h1a) + dot(weights[17], h1b) + weights[37].x
    ), 0.0, 1.0) - 1.0;
    b = vec3(0.5 + 0.5 * nxy, 0.5 + 0.5 * sqrt(max(1.0 - dot(nxy, nxy), 0.0)));
    vec4 q = vec4(a, z.w);
    vec4 hm = max(vec4(dot(weights[31], q), dot(weights[32], q), dot(weights[33], q), dot(weights[34], q)) + weights[35], vec4(0.0));
    c = clamp(vec3(
        dot(weights[5], z) + dot(weights[18], hm) + weights[37].y,
        dot(weights[6], z) + dot(weights[19], hm) + weights[37].z,
        dot(weights[7], z) + dot(weights[20], hm) + weights[37].w
    ), 0.0, 1.0);
}}
"""
    src = n.bench.spatial(n.NEW) if count is None else n.bench.kernel(n.NEW, count, far)
    require(src.count(n.bench.CORE) == src.count("weights[21]") == 1, "template drift")
    src = src.replace("weights[21]", "weights[38]").replace(n.bench.CORE, core)
    if aniso:
        src = src.replace(
            "uniform sampler2D atlas : filter_linear_mipmap, repeat_enable;",
            "uniform sampler2D atlas : filter_linear_mipmap_anisotropic, repeat_enable;",
        )
    return src


def shader_f3lin_8_iso(count=None, far=False, aniso=False, use_skip=False, aniso_inv=0.25):
    """8ch Anchor-F3-Linear with STRICT F2/F3 semantic isolation (zh <= LOD 2.0, zl >= LOD 3.0) + unrolled vec3 output!"""
    if aniso:
        # Exact 2x2 Jacobian ellipse singular values & eigenvectors:
        # - zh: scale (dx, dy) by min(1, 3.95 / eff) -> hardware AF4 strictly inside F0..F2, ZERO F3 bleed!
        # - zl: clamp semi-axes to >= 8.0 texels -> hardware AF4 strictly inside F3..F10, ZERO F2 bleed!
        fetch_lo = f"""    vec2 dx = dFdx(p);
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
    float eff = max(minor, major * {aniso_inv:.4f});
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

    if use_skip:
        core = f"""
void read_head(vec2 p,float lod,out vec3 a,out vec3 b,out vec3 c){{
{fetch_lo}
    vec3 va = vec3(dot(weights[0], zl), dot(weights[1], zl), dot(weights[2], zl)) + weights[8].xyz;
    vec2 vn = vec2(dot(weights[3], zl) + weights[8].w, dot(weights[4], zl) + weights[9].x);
    vec3 vc = vec3(dot(weights[5], zl), dot(weights[6], zl), dot(weights[7], zl)) + weights[9].yzw;
    if (l < 3.0) {{
{fetch_hi}
        float w = clamp(3.0 - l, 0.0, 1.0);
        vec4 zhw = zh * w;
        va += vec3(dot(weights[10], zhw), dot(weights[11], zhw), dot(weights[12], zhw)) + w * weights[18].xyz;
        vn += vec2(dot(weights[13], zhw) + w * weights[18].w, dot(weights[14], zhw) + w * weights[19].x);
        vc += vec3(dot(weights[15], zhw), dot(weights[16], zhw), dot(weights[17], zhw)) + w * weights[19].yzw;
    }}
    a = clamp(va, 0.0, 1.0);
    vec2 nxy = 2.0 * clamp(vn, 0.0, 1.0) - 1.0;
    b = vec3(0.5 + 0.5 * nxy, 0.5 + 0.5 * sqrt(max(1.0 - dot(nxy, nxy), 0.0)));
    c = clamp(vc, 0.0, 1.0);
}}
"""
    else:
        core = f"""
void read_head(vec2 p,float lod,out vec3 a,out vec3 b,out vec3 c){{
{fetch_lo}
{fetch_hi.replace("        ", "    ")}
    float w = clamp(3.0 - l, 0.0, 1.0);
    vec4 zhw = zh * w;
    a = clamp(vec3(
        dot(weights[0], zl) + dot(weights[10], zhw) + weights[8].x + w * weights[18].x,
        dot(weights[1], zl) + dot(weights[11], zhw) + weights[8].y + w * weights[18].y,
        dot(weights[2], zl) + dot(weights[12], zhw) + weights[8].z + w * weights[18].z
    ), 0.0, 1.0);
    vec2 nxy = 2.0 * clamp(vec2(
        dot(weights[3], zl) + dot(weights[13], zhw) + weights[8].w + w * weights[18].w,
        dot(weights[4], zl) + dot(weights[14], zhw) + weights[9].x + w * weights[19].x
    ), 0.0, 1.0) - 1.0;
    b = vec3(0.5 + 0.5 * nxy, 0.5 + 0.5 * sqrt(max(1.0 - dot(nxy, nxy), 0.0)));
    c = clamp(vec3(
        dot(weights[5], zl) + dot(weights[15], zhw) + weights[9].y + w * weights[19].y,
        dot(weights[6], zl) + dot(weights[16], zhw) + weights[9].z + w * weights[19].z,
        dot(weights[7], zl) + dot(weights[17], zhw) + weights[9].w + w * weights[19].w
    ), 0.0, 1.0);
}}
"""
    src = n.bench.spatial(n.NEW) if count is None else n.bench.kernel(n.NEW, count, far)
    require(src.count(n.bench.CORE) == src.count("weights[21]") == 1, "template drift")
    src = src.replace("weights[21]", "weights[20]").replace(n.bench.CORE, core)
    if aniso:
        src = src.replace(
            "uniform sampler2D atlas : filter_linear_mipmap, repeat_enable;",
            "uniform sampler2D atlas : filter_linear_mipmap_anisotropic, repeat_enable;",
        )
    return src


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--work", type=Path, default=PC / "runs/fbr008_iso_unroll")
    ap.add_argument("--assets", type=Path, default=PC / "runs/exp025/assets")
    ap.add_argument("--models28", type=Path, default=Path(r"C:\Users\Link\Dev\ntc-pc\pc\runs\exp028"))
    ap.add_argument("--godot", type=Path, default=Path(r"C:\Users\Link\AppData\Local\LFNTC\exp021a\tools\godot472\Godot_v4.7.2-stable_win64_console.exe"))
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    emit = lambda s: print(s, flush=True)
    args.work.mkdir(parents=True, exist_ok=True)
    phys_weave = p.source("weave", args.assets)

    # 1. Train F2/F3-isolated 8ch anchor_f3_linear on weave (reusing exact locked Stage 1 BC7(F3..F10)!)
    iso_path = args.work / "f3lin8_iso/refit.bin"
    if iso_path.is_file():
        b_iso = iso_path.read_bytes()
        emit(f"Loaded cached {iso_path}")
    else:
        emit("=== [1/2] Training F2/F3-isolated 8ch `anchor_f3_linear` on weave ===")
        b_iso, _ = train_f3lin_8ch_iso(args.work / "f3lin8_iso", phys_weave, args.device, smoke=False, codec="plane", pbr_weight=1.0, emit=emit)
        gc.collect()
        if torch.device(args.device).type == "cuda":
            torch.cuda.empty_cache()

    # 2. Paired Godot 4.7.2 Vulkan 1440p Compute + Readback + Sponza AF1 & AF4 Render!
    emit("\n=== [2/2] Paired Godot 4.7.2 Vulkan Verification ===")
    b_c8_9 = (PC / "runs/fbr007_diag5/full/cases/weave/casc8_pbr/refit.bin").read_bytes()
    b_c8_8 = (PC / "runs/fbr008_out8/weave_8ch/casc8/refit.bin").read_bytes()
    b_res4_8 = (PC / "runs/fbr008_out8/weave_8ch/pure_res4/refit.bin").read_bytes()
    b_f3_old = (PC / "runs/fbr008_out8/weave_8ch/anchor_f3_linear/refit.bin").read_bytes()

    godot = n.fbr_gpu.executable(args.godot)
    gltf = n._assets(args.assets)
    root28 = n._models(args.models28)
    name = "weave"

    compute_tags = ["res4_8", "casc8_9", "casc8_8_loop", "casc8_8_unr", "f3lin8_old", "f3lin8_iso", "f3lin8_skip"]
    scene_af4_tags = [*compute_tags, "f3lin8_iso_af8"]

    def _shader(label, count=None, far=False, aniso=False):
        if label == "res4_8":
            return o8.shader8("pure_res4", count=count, far=far, aniso=aniso)
        if label == "casc8_9":
            return n7.shader("casc8_pbr", count=count, far=far, aniso=aniso)
        if label == "casc8_8_loop":
            return o8.shader8("casc8", count=count, far=far, aniso=aniso)
        if label == "casc8_8_unr":
            return shader_casc8_8_unroll(count=count, far=far, aniso=aniso)
        if label == "f3lin8_old":
            return o8.shader8("anchor_f3_linear", count=count, far=far, aniso=aniso)
        if label == "f3lin8_iso":
            return shader_f3lin_8_iso(count=count, far=far, aniso=aniso, use_skip=False, aniso_inv=0.25)
        if label == "f3lin8_skip":
            return shader_f3lin_8_iso(count=count, far=far, aniso=aniso, use_skip=True, aniso_inv=0.25)
        if label == "f3lin8_iso_af8":
            return shader_f3lin_8_iso(count=count, far=far, aniso=aniso, use_skip=False, aniso_inv=0.125)
        return n8.shader_any(label, count=count, far=far, aniso=aniso)

    def _ubo(label):
        if label == "res4_8":
            return 368
        if label == "casc8_9":
            return 672
        if label in ("casc8_8_loop", "casc8_8_unr"):
            return 608
        if label.startswith("f3lin8"):
            return 320
        return n8.ubo_any(label)

    with TemporaryDirectory(dir=args.work, ignore_cleanup_errors=True) as tmp:
        td = Path(tmp)
        items, _ = n5._old(name, root28 / name, td / name, args.assets)
        items["res4_8"] = o8.stage8(td / name / "res4_8", name, b_res4_8, "pure_res4")
        items["casc8_9"] = n7.staged(td / name / "casc8_9", name, "casc8_pbr", b_c8_9)
        items["casc8_8_loop"] = o8.stage8(td / name / "casc8_8_loop", name, b_c8_8, "casc8")
        items["casc8_8_unr"] = items["casc8_8_loop"]
        items["f3lin8_old"] = o8.stage8(td / name / "f3lin8_old", name, b_f3_old, "anchor_f3_linear")
        items["f3lin8_iso"] = o8.stage8(td / name / "f3lin8_iso", name, b_iso, "anchor_f3_linear")
        items["f3lin8_skip"] = items["f3lin8_iso"]
        items["f3lin8_iso_af8"] = items["f3lin8_iso"]

        compute_res = {}
        for key in ("main", "far"):
            far = key == "far"
            uv, lods, mix, pts = n5.probes(far, False)
            w, h = n.MASK_SIZE
            rows = n5.orders(compute_tags)
            seq = rows if len(compute_tags) % 2 else rows + rows[::-1]
            rd_dir = args.work / f"rd_{key}"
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
            for label in compute_tags:
                item = items[label]
                cfg["chains"][label] = item["chains"]
                cfg["arms"][label] = dict(arch=label, packed=item["packed"], shader=_shader(label, len(pts), far))
            rec = n._run(rd_dir, godot, n8.RD_QUEUE, cfg, False)

            score = None if far else n5._historical(name, args.assets, uv[:-128])
            for label in compute_tags:
                meta = rec["arms"][label]
                if label == "res4_8":
                    ref_post = o8.post8_np(o8.eval_single8_np(*o8.unpack8(b_res4_8, "pure_res4"), uv, "pure_res4", lods))
                elif label == "casc8_9":
                    ref_post = m.post(k7.eval_at_lods_np(*k7.unpack7(b_c8_9, "casc8"), uv, "casc8", lods))
                elif label in ("casc8_8_loop", "casc8_8_unr"):
                    ref_post = o8.post8_np(o8.eval_single8_np(*o8.unpack8(b_c8_8, "casc8"), uv, "casc8", lods))
                elif label == "f3lin8_old":
                    ref_post = o8.post8_np(o8.eval_anchor8_np(*o8.unpack8(b_f3_old, "anchor_f3_linear"), uv, "anchor_f3_linear", lods))
                else:
                    ref_post = o8.post8_np(eval_anchor8_iso_np(*o8.unpack8(b_iso, "anchor_f3_linear"), uv, "anchor_f3_linear", lods))
                values = np.fromfile(rd_dir / (label + ".f32"), "<f4").reshape(len(lods) + 1, len(uv), 9)
                meta.update(n._check_readback(values, ref_post, mix))
                if score is not None:
                    meta["historical"] = score(values)
                ea = np.asarray(meta["errors"])
                emit(f"  READBACK {label:<13} ({key}): max_mae={ea[:,0].max():.6f} max_p99={ea[:,1].max():.6f}")
                require(ea[:, 0].max() <= 0.005 and ea[:, 1].max() <= 0.025, f"readback fail {label}")
            compute_res[key] = rec

        # Sponza AF1 & AF4 6-shot Render PSNR
        shots_res = {}
        for aniso in (False, True):
            mode_tag = "AF4" if aniso else "AF1"
            s_tags = scene_af4_tags if aniso else compute_tags
            sc_dir = args.work / f"scene_{mode_tag.lower()}"
            sc_dir.mkdir(exist_ok=True)
            w_im, h_im = n.IMAGE_SIZE
            plan, paths, fov = n._scene_plan(w_im, h_im, "images", False)
            order = [n8.REF, *s_tags]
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
            for label in s_tags:
                vals = []
                for tr in ("walk", "holdout"):
                    _, sses = n._screens(sc_dir, label, tr, (w_im, h_im), plan["count"])
                    for sse in sses:
                        vals.append(-10.0 * math.log10(max(sse / denom, 1e-12)))
                psnr_table[label] = vals
            shots_res[mode_tag] = psnr_table

    q35_idx = [i for i in range(41) if i % 8 != 0]
    lines = ["=== 1. Vulkan 1440p Compute Timing (us) & Readback on `weave` ==="]
    lines.append(f"{'arm':<14} | {'UBO':>5} | {'LOD0':>5} {'Q35':>6} {'n0P95':>6} | {'L0_us':>6} {'Ramp':>6} {'Split':>6} {'Stripe':>6} {'RandUV':>7} {'L6_us':>6}")
    lines.append("-" * 102)
    rec_m, rec_f = compute_res["main"], compute_res["far"]
    for label in compute_tags:
        h_m = rec_m["arms"][label]["historical"]
        mses = h_m["mse"]
        l0 = -10.0 * math.log10(max(mses[0], 1e-12))
        q35 = statistics.mean(-10.0 * math.log10(max(mses[i], 1e-12)) for i in q35_idx)
        n0 = h_m["n0"]
        pats = {pat: statistics.median([r[3] / 1000.0 for r in rec_m["timings"] if r[1] == pat and r[2] == label]) for pat in (1, 2, 3, 4, 5)}
        l6 = statistics.median([r[3] / 1000.0 for r in rec_f["timings"] if r[1] == 3 and r[2] == label])
        lines.append(
            f"{label:<14} | {_ubo(label):4d}B | {l0:5.2f} {q35:6.3f} {n0:5.2f}d | "
            f"{pats[1]:6.2f} {pats[2]:6.2f} {pats[3]:6.2f} {pats[4]:6.2f} {pats[5]:7.2f} {l6:6.2f}"
        )

    for mode_tag in ("AF1", "AF4"):
        lines.append("")
        lines.append(f"=== 2. Sponza {mode_tag} 6-Shot 1440x810 Render RGB8 PSNR (weave replaced) ===")
        lines.append(f"{'arm':<15} | {'walk0':>6} {'walk1':>6} {'walk2':>6} {'hold0':>6} {'hold1':>6} {'hold2':>6} | {'6-avg':>6}")
        lines.append("-" * 72)
        for label, vals in shots_res[mode_tag].items():
            lines.append(f"{label:<15} | " + " ".join(f"{v:6.2f}" for v in vals) + f" | {statistics.mean(vals):6.3f}")

    summary = "\n".join(lines)
    atomic(args.work / "iso_unroll_summary.txt", (summary + "\n").encode("utf-8"))
    emit("\n" + summary)


if __name__ == "__main__":
    main()
