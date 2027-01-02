"""FBR-007 Shading-Aware BC7 deployment: Gauss-Newton PBR candidates + nonlinear selection + per-texel adj + head refit.

Upgrades over FBR-006 deploy6.py:
1. Exact Shading-Aware 4x4 Gauss-Newton metric (`pbr7.shading_metric_root`) driving `plane4.planes`
   for all architectures (pure, pure_res4, casc4, casc8) and both `post2n` and Cook-Torrance `pbr` objectives.
2. Live trilinear feature tensor `feat [UV, 21, 4]` with precomputed `truth_relit` for fast exact
   Shading-Aware 4-color filtered block selection over all 18 BC7 candidates/block.
3. Per-texel BC7 index refinement (`_adj_refine`) over F5..F0 using exact analytic local quadrature
   (centers + 2x2 Gauss at integer + adjacent half LODs) via `plane4.indices` / `plane4.write_indices`,
   supporting arbitrary nonlinear single-chain decoders and verified bit-for-bit by texture2ddecoder.
4. Locked-BC7 FP16 head refit (128 steps on independent refit pool) under the exact arm objective.
5. Exports `project_bc7()` for Real-BC7 Proximal ADMM outer rounds in `learn7.py`.
"""

from functools import lru_cache
import math
from time import perf_counter

from common7 import (
    ARCHS, L, SHA, c, decode_torch, head_bytes, head_size,
    m, np, p, pack7, require, torch, unpack7, weights,
)
from codec3 import block_bank
from pbr7 import LOSS_MODES, per_sample_loss_torch, relight_torch, shading_metric_root
import plane4

CODECS = ("fast5", "plane")
_LODS = np.arange(21, dtype=np.float64) / 2.0
_ORDER = tuple(range(10, -1, -1))
_ADJ_ORDER = (5, 4, 3, 2, 1, 0)
_COLORS = (0, 3, 1, 2)
_CHUNK = 8192
_LOCAL = np.stack(np.meshgrid(np.arange(4), np.arange(4)), -1).reshape(16, 2)


def _uv(smoke):
    return m.points(32 if smoke else 512, 53101)


def _pad4(image):
    n = len(image)
    if n < 4:
        return np.pad(image, ((0, 4 - n), (0, 4 - n), (0, 0)), mode="edge")
    return image


def _blocks_rgba(float_layer):
    padded = _pad4(float_layer)
    h, w, _ = padded.shape
    raw = np.clip(padded, -m.LIMIT, m.LIMIT) * 256.0 + 127.5
    return raw.reshape(h // 4, 4, w // 4, 4, 4).transpose(0, 2, 1, 3, 4).reshape(-1, 16, 4)


def _bank(float_layer, head, arch, device, codec, loss_mode, pbr_weight):
    """Generate 5 (fast5) or 18 (plane) legal Shading-Aware BC7 proposals per 4x4 block."""
    require(codec in CODECS, f"unknown codec: {codec}")
    u8_img = _pad4(c.u8(float_layer))
    n = len(u8_img)
    base5 = block_bank(u8_img, 5)
    require(len(base5[0]) == (n // 4) ** 2 and np.all(base5[..., 0]), "invalid base BC7 modes")
    if codec == "fast5":
        return base5
    raw_blocks = _blocks_rgba(float_layer)
    metric_root = shading_metric_root(float_layer, head, arch, device, mode=loss_mode, pbr_weight=pbr_weight)
    nblk = len(raw_blocks)
    extra = np.empty((13, nblk, 16), dtype=np.uint8)
    for start in range(0, nblk, 8192):
        sl = slice(start, start + 8192)
        extra[0, sl] = plane4.same(base5[0, sl], raw_blocks[sl])
        extra[1:, sl] = plane4.planes(raw_blocks[sl], metric_root).swapaxes(0, 1)
    bank = np.concatenate([base5, extra], axis=0)
    require(np.all(bank[..., 0] != 0), "invalid plane4 BC7 modes")
    return bank


def _active_lods(f):
    ids, weights_f = [], []
    for idx, lam in enumerate(_LODS):
        w = max(0.0, 1.0 - abs(lam - f))
        if w > 0.0:
            ids.append(idx)
            weights_f.append(w)
    return np.asarray(ids, dtype=np.int64), np.asarray(weights_f, dtype=np.float32)


def _groups(uv, n):
    side = max(1, n // 4)
    require(n in (1, 2, 4) or n % 8 == 0, "odd BC7 torus")
    xy = uv * n - 0.5
    base = np.floor(xy)
    dx, dy = (xy - base).T
    wt = np.stack(((1 - dx) * (1 - dy), dx * (1 - dy), (1 - dx) * dy, dx * dy), axis=1)
    x, y = base.astype(np.int64).T
    x = (x[:, None] + [0, 1, 0, 1]) % n
    y = (y[:, None] + [0, 0, 1, 1]) % n
    pixel = y * n + x
    block = (y // 4) * side + x // 4
    color = (x // 4) % 2 + 2 * ((y // 4) % 2)
    for k in (_COLORS if side > 1 else (0,)):
        mask = (color == k) & (wt > 0)
        rows = np.flatnonzero(mask.any(1))
        if len(rows):
            ids = np.where(mask[rows], block[rows], -1).max(1)
            yield rows, ids, pixel[rows], wt[rows] * mask[rows]


def _metric(raw, truth, importance, loss_mode, pbr_weight, target_relit=None):
    """[..., LOD, 9] -> [...]. Weighted objective over active LODs."""
    per = per_sample_loss_torch(raw, truth, mode=loss_mode, pbr_weight=pbr_weight, target_relit=target_relit)
    return (per * importance).sum(-1)


def _score_features(feat, truth, head_t, arch, importance, loss_mode, pbr_weight):
    scores = []
    for i in range(0, len(feat), _CHUNK):
        sl = slice(i, i + _CHUNK)
        pred = decode_torch(feat[sl], head_t, arch)
        scores.append(_metric(pred, truth[sl], importance, loss_mode, pbr_weight).double().sum())
    return float(torch.stack(scores).sum() / len(feat))


def _one_level(arch, f, bank, uv, feat, truth, head_t, importance, loss_mode, pbr_weight):
    device = feat.device
    n = L.dims[f]
    k_cand, count = bank.shape[0], bank.shape[1]
    active_ids, active_w = _active_lods(f)
    lods_idx = torch.as_tensor(active_ids, device=device)
    trilin_w = torch.as_tensor(active_w, device=device, dtype=feat.dtype)[None, None, :, None]
    scale = importance[lods_idx]

    values = np.stack([c.decompress(b.tobytes(), n).reshape(-1, 4) for b in bank], axis=1)
    values_t = m.tensor(values, device)
    shifts = (values_t - values_t[:, :1]) / 256.0  # [N_tex, K, 4]

    winners = np.zeros(count, dtype=np.int64)
    support = np.zeros(count, dtype=np.int64)
    use_relight = (loss_mode == "pbr") and (pbr_weight > 0.0)
    # Keep intermediate [C, K, L_act, 6, 3] relit tensors comfortably bounded in VRAM.
    chunk = max(256, (_CHUNK * 3 if use_relight else _CHUNK * 5) // k_cand)

    for rows, blocks, taps, w in _groups(uv, n):
        support += np.bincount(blocks, minlength=count)
        r = torch.as_tensor(rows, device=device)
        stencil = torch.as_tensor(taps, device=device)
        delta_z = (shifts[stencil] * m.tensor(w, device)[..., None, None]).sum(1)  # [len(rows), K, 4]
        costs = []
        for start in range(0, len(rows), chunk):
            sl = slice(start, start + chunk)
            point = r[sl, None]
            bg = feat[point, lods_idx][:, None]  # [C, 1, L_act, 4]
            cand_z = bg + delta_z[sl, :, None, :] * trilin_w  # [C, K, L_act, 4]
            pred = decode_torch(cand_z, head_t, arch)
            target = truth[point, lods_idx]  # [C, L_act, 9]
            tgt_relit = relight_torch(target)[:, None] if use_relight else None
            costs.append(_metric(pred, target[:, None], scale, loss_mode, pbr_weight, target_relit=tgt_relit))
        cost = torch.cat(costs).cpu().numpy()
        require(np.isfinite(cost).all(), "nonfinite BC7 candidate cost")
        totals = np.stack([np.bincount(blocks, v, minlength=count) for v in cost.T])
        win = totals.argmin(0)
        local = win[blocks]
        winners[blocks] = local
        index = torch.as_tensor(local, device=device)
        chosen_dz = delta_z[torch.arange(len(rows), device=device), index]
        feat[r[:, None], lods_idx] += chosen_dz[:, None, :] * trilin_w[0]

    words = bank[winners, np.arange(count)]
    return words.tobytes(), dict(
        level=f,
        blocks=count,
        covered=int((support > 0).sum()),
        min_hits=int(support.min()),
        max_hits=int(support.max()),
        lods=_LODS[active_ids].tolist(),
        choices=np.bincount(winners, minlength=k_cand).tolist(),
        changed=int(np.any(words != bank[0], axis=1).sum()),
    )


@torch.no_grad()
def _select(arch, banks, direct, physical, device, smoke, loss_mode, pbr_weight):
    grid, head = unpack7(direct, arch)
    uv = _uv(smoke)
    feat = torch.empty((len(uv), 21, 4), device=device, dtype=torch.float32)
    truth = torch.empty((len(uv), 21, 9), device=device, dtype=torch.float32)
    dims = m.constants(device, L)
    source = p.fit.data_device(physical, device)
    head_t = m.tensor(head, device)
    importance = m.tensor(weights(), device)

    def replay(g_arr, first):
        g_t = m.tensor(g_arr, device)
        diffs = []
        for i in range(0, len(uv), _CHUNK):
            sl = slice(i, i + _CHUNK)
            st = m.stencils(m.tensor(uv[sl], device), dims)
            if first:
                truth[sl] = m.target(source, st).transpose(0, 1)
            z21 = m.interleave(m.lookup(g_t, st)).transpose(0, 1)
            if not first:
                diffs.append((feat[sl] - z21).abs().max())
            feat[sl] = z21
        if not first:
            return float(torch.stack(diffs).max())

    replay(grid, True)
    before = _score_features(feat, truth, head_t, arch, importance, loss_mode, pbr_weight)
    words = [None] * len(L.dims)
    details = []
    for f in _ORDER:
        words[f], report = _one_level(arch, f, banks[f], uv, feat, truth, head_t, importance, loss_mode, pbr_weight)
        details.append(report)
    selected = b"".join(words) + direct[L.chain :]
    chosen_g, chosen_h = unpack7(selected, arch)
    require(np.array_equal(chosen_h, head), "BC7 selection changed the head")
    diff = replay(chosen_g, False)
    after = _score_features(feat, truth, head_t, arch, importance, loss_mode, pbr_weight)
    return selected, dict(
        levels=details,
        pool=SHA(uv.tobytes()),
        points=len(uv),
        replay_max=diff,
        before=before,
        after=after,
    )


# ---------------------------------------------------------------------------
# Per-texel BC7 index refinement (_adj_refine) via analytic local quadrature
# ---------------------------------------------------------------------------

def _square(axis):
    return np.stack(np.meshgrid(axis, axis), -1).reshape(-1, 2)


@lru_cache(maxsize=4)
def _texel_window(lower):
    """Exact analytic quadrature stencil for a single texel (r=1) on the wrapped torus.

    Matches fbr004/search4.py: centers + 2x2 Gauss on integer LOD f, 2x2 Gauss on f+0.5,
    and 4x finer 2x2 Gauss on f-0.5 (when lower=True, i.e., f > 0).
    """
    gauss = 0.5 + np.array([-1.0, 1.0]) / np.sqrt(12.0)
    finer = ((np.arange(2)[:, None] + gauss - 0.5) / 2.0 % 1.0).ravel()
    centers = _square(np.arange(1))
    cells = _square(np.arange(-1, 1))

    def nodes(axis):
        return (cells[:, None, :] + _square(axis)[None]).reshape(-1, 2)

    g = nodes(gauss)
    blocks = [np.vstack((centers, g)), g]
    if lower:
        blocks.append(nodes(finer))
    xy = np.vstack(blocks)
    coeff = np.maximum(1.0 - np.abs(xy - centers), 0.0).prod(-1)  # [M]
    coeff[len(blocks[0]) :] *= 0.5
    stop = np.cumsum([0] + [len(x) for x in blocks])
    slices = tuple(slice(i, j) for i, j in zip(stop[:-1], stop[1:]))
    return xy + 0.5, coeff, slices


def _sample_2d(image, uv):
    """Bilinear wrap lookup on [N, N, C] tensor with arbitrary batch shape uv [..., 2]."""
    n = image.shape[0]
    xy = uv * n - 0.5
    fl = xy.floor()
    x, y = fl.long().unbind(-1)
    dx, dy = (xy - fl).to(image.dtype).unbind(-1)
    a, b = x % n, (x + 1) % n
    j, k = y % n, (y + 1) % n
    dx, dy = dx[..., None], dy[..., None]
    return torch.lerp(
        torch.lerp(image[j, a], image[j, b], dx),
        torch.lerp(image[k, a], image[k, b], dx),
        dy,
    )


def _encode_phys(x):
    a = x[..., :3].clamp_min(0.0)
    color = torch.where(a <= 0.0031308, 12.92 * a, 1.055 * a.clamp_min(0.0031308).pow(1.0 / 2.4) - 0.055)
    normal = 0.5 + 0.5 * torch.nn.functional.normalize(x[..., 3:6], dim=-1, eps=1.0e-6)
    return torch.cat((color, normal, x[..., 6:]), dim=-1)


def _active_blocks(f, smoke):
    count = L.sizes[f] // 16
    if smoke:
        side = L.dims[f] // 4
        i = np.unique(np.array([0, min(1, side - 1), side // 2, side - 1]))
        return (i[:, None] * side + i).ravel()
    return np.arange(count)


@torch.no_grad()
def _adj_refine(arch, selected, physical, device, smoke, loss_mode, pbr_weight):
    """Coarse-to-fine (F5..F0) 4-color per-texel BC7 index refinement under exact nonlinear + PBR loss."""
    grid, head = unpack7(selected, arch)
    z_layers = [torch.as_tensor(arr, device=device, dtype=torch.float32) for arr in m.split(grid, L)]
    phys_layers = [torch.as_tensor(arr, device=device, dtype=torch.float32) for arr in physical]
    head_t = m.tensor(head, device)
    w_lod = weights()
    use_relight = (loss_mode == "pbr") and (pbr_weight > 0.0)

    ends = np.cumsum((0, *L.sizes))
    raw_levels = [bytearray(selected[a:b]) for a, b in zip(ends, ends[1:])]
    details = []

    for f in _ADJ_ORDER:
        n = L.dims[f]
        side = n // 4
        active = _active_blocks(f, smoke)
        words = np.frombuffer(raw_levels[f], dtype=np.uint8).reshape(-1, 16).copy()
        old = words[active]
        base = np.stack([active % side, active // side], 1) * 4
        xy = base[:, None] + _LOCAL[None]  # [Nblk, 16, 2]
        sites = xy.reshape(-1, 2)          # [N_tex_act, 2]
        colors = (sites[:, 0] % 2) + 2 * (sites[:, 1] % 2)

        # Generate legal 9-slot per-texel BC7 index neighbors in bounded CPU chunks.
        nblk = len(old)
        bank = np.empty((nblk, 16, 9, 4), dtype=np.uint8)
        records = np.empty((nblk, 16, 9), dtype=np.uint8)
        legal_total = 0
        for s0 in range(0, nblk, 4096):
            sl = slice(s0, s0 + 4096)
            pal, rec, cnt = plane4.indices(old[sl], full=False)
            bank[sl] = pal
            records[sl] = rec
            legal_total += int(cnt.sum())
        require(np.array_equal(bank[:, :, 0], plane4.decode(old)), "adj origin palette mismatch")

        offsets_np, coeff_np, slices = _texel_window(f > 0)
        offsets_t = torch.as_tensor(offsets_np, dtype=torch.float64, device=device)  # [M, 2]
        coeff_t = torch.as_tensor(coeff_np, dtype=torch.float32, device=device)      # [M]
        points_t = torch.as_tensor(sites, dtype=torch.long, device=device)
        palette_t = torch.as_tensor(bank.reshape(-1, 9, 4), device=device)           # [N_sites, 9, 4]
        wins = torch.zeros(len(sites), dtype=torch.long, device=device)

        m_pts = len(offsets_np)
        # Bound [B, 9, M, ...] temporary tensors so VRAM stays < 400 MiB.
        budget = (262144 if use_relight else 524288) if torch.device(device).type == "cuda" else 32768
        batch = max(16, budget // (m_pts * 9))
        lod_scales = [
            float(w_lod[2 * f]) / 5.0,
            float(w_lod[2 * f + 1]) / 4.0,
        ]
        if f > 0:
            lod_scales.append(float(w_lod[2 * f - 1]) / 16.0)
        total_gain = 0.0

        for col in _COLORS:
            sel_ids = torch.as_tensor(np.flatnonzero(colors == col), device=device)
            for ids in sel_ids.split(batch):
                if len(ids) == 0:
                    continue
                pos = points_t[ids]                          # [B, 2]
                pix = palette_t[ids].to(torch.float32)       # [B, 9, 4]
                delta_z = (pix - pix[:, :1]) / 256.0         # [B, 9, 4]

                uv = (pos[:, None, :].to(torch.float64) + offsets_t) / float(n)  # [B, M, 2]
                bg_z = _sample_2d(z_layers[f], uv)           # [B, M, 4]
                truth_phys = _sample_2d(phys_layers[f], uv)  # [B, M, 9]
                # Coarser half LOD (f + 0.5)
                sl_hi = slices[1]
                uv_hi = uv[:, sl_hi]
                bg_z[:, sl_hi] = 0.5 * (bg_z[:, sl_hi] + _sample_2d(z_layers[f + 1], uv_hi))
                truth_phys[:, sl_hi] = 0.5 * (truth_phys[:, sl_hi] + _sample_2d(phys_layers[f + 1], uv_hi))
                # Finer half LOD (f - 0.5)
                if f > 0:
                    sl_lo = slices[2]
                    uv_lo = uv[:, sl_lo]
                    bg_z[:, sl_lo] = 0.5 * (bg_z[:, sl_lo] + _sample_2d(z_layers[f - 1], uv_lo))
                    truth_phys[:, sl_lo] = 0.5 * (truth_phys[:, sl_lo] + _sample_2d(phys_layers[f - 1], uv_lo))

                truth = _encode_phys(truth_phys)             # [B, M, 9]
                tgt_relit = relight_torch(truth)[:, None] if use_relight else None

                # Candidate latent features at every quadrature node: [B, 9, M, 4]
                cand_z = bg_z[:, None, :, :] + delta_z[:, :, None, :] * coeff_t[None, None, :, None]
                pred = decode_torch(cand_z, head_t, arch)    # [B, 9, M, 9]
                per = per_sample_loss_torch(
                    pred, truth[:, None], mode=loss_mode, pbr_weight=pbr_weight, target_relit=tgt_relit
                )                                            # [B, 9, M]

                cost = per.new_zeros((len(ids), 9))
                for sl_part, sc_part in zip(slices, lod_scales, strict=True):
                    cost = cost + sc_part * per[:, :, sl_part].sum(-1)
                diff = cost - cost[:, :1]
                win = diff.argmin(-1)
                wins[ids] = win
                total_gain += float(diff[torch.arange(len(ids), device=device), win].double().sum())
                chosen_u8 = pix[torch.arange(len(ids), device=device), win]
                z_layers[f][pos[:, 1], pos[:, 0]] = (chosen_u8 - 127.5) / 256.0

        winner = wins.cpu().numpy()
        picked = np.take_along_axis(records, winner.reshape(-1, 16, 1), -1)[..., 0]
        changed_texels = int((picked != records[:, :, 0]).sum())
        new_words = plane4.write_indices(old, picked)
        chosen_pal = np.take_along_axis(bank, winner.reshape(-1, 16, 1, 1), 2)[:, :, 0]
        require(np.array_equal(plane4.decode(new_words), chosen_pal), f"adj BC7 readback mismatch at F{f}")
        words[active] = new_words
        raw_levels[f] = bytearray(words.tobytes())
        details.append(dict(
            level=f,
            blocks=nblk,
            texels=len(sites),
            legal_candidates=legal_total,
            changed_texels=changed_texels,
            quad_delta=total_gain / float(n * n),
        ))

    polished = b"".join(bytes(b) for b in raw_levels) + selected[L.chain :]
    polished_g, polished_h = unpack7(polished, arch)
    require(np.array_equal(polished_h, head), "adj changed head")
    # Verify exact parity between live z_layers and independent texture2ddecoder unpack!
    max_diff = max(
        float(np.abs(a - b.detach().cpu().numpy()).max())
        for a, b in zip(m.split(polished_g, L), z_layers, strict=True)
    )
    require(max_diff <= 5.0e-5, f"adj replay mismatch: {max_diff}")
    return polished, dict(levels=details, replay_max=max_diff)


def _refit(arch, selected, physical, device, smoke, loss_mode, pbr_weight):
    """Freeze exact BC7 words; optimize only the FP16 head on the independent refit pool."""
    grid, head = unpack7(selected, arch)
    uv = p.pool("refit", smoke)
    st = m.stencils(m.tensor(uv, device), m.constants(device, L))
    truth = m.target(p.fit.data_device(physical, device), st).transpose(0, 1).contiguous()
    feat = m.interleave(m.lookup(m.tensor(grid, device), st)).transpose(0, 1).contiguous()
    importance = m.tensor(weights(), device)
    params = torch.nn.Parameter(m.tensor(head, device))
    opt = torch.optim.Adam([params], lr=0.0006, foreach=False)
    generator = np.random.default_rng(1803)
    steps, batch = (4 if smoke else 128), 4096

    @torch.no_grad()
    def assess(h_t):
        return _score_features(feat, truth, h_t, arch, importance, loss_mode, pbr_weight)

    before = assess(params)
    trace = []
    for i in range(steps):
        ids = torch.as_tensor(generator.integers(len(feat), size=batch, dtype=np.int64), device=device)
        opt.zero_grad(set_to_none=True)
        opt.param_groups[0]["lr"] = 0.0006 * (0.55 + 0.45 * math.cos(math.pi * i / (steps - 1)))
        pred = decode_torch(feat[ids], params, arch)
        loss = _metric(pred, truth[ids], importance, loss_mode, pbr_weight).mean()
        loss.backward()
        opt.step()
        if i == 0 or (i + 1) % 32 == 0 or i + 1 == steps:
            trace.append([i + 1, float(loss.detach())])
    half = params.detach().cpu().numpy().astype("<f2")
    require(np.isfinite(half).all(), "nonfinite FP16 refit")
    candidate = assess(m.tensor(half.astype(np.float32), device))
    accepted = candidate < before
    out = selected[: L.chain] + half.tobytes() if accepted else selected
    return out, dict(
        steps=steps,
        batch=batch,
        seed=1803,
        pool=SHA(uv.tobytes()),
        points=len(uv),
        before=before,
        candidate=candidate,
        accepted=accepted,
        trace=trace,
    )


def project_bc7(arch, grid, head, phys, device, smoke, *, codec="plane", loss_mode="pbr", pbr_weight=1.5):
    """Project continuous latent grid onto real multi-mode Shading-Aware BC7 for ADMM q-step."""
    half = np.asarray(head, dtype=np.float32).reshape(-1).astype("<f2")
    layers = m.split(grid, L)
    banks = [_bank(layer, half.astype(np.float64), arch, device, codec, loss_mode, pbr_weight) for layer in layers]
    direct = pack7(b"".join(bank[0].tobytes() for bank in banks), half, arch)
    selected, sel_log = _select(arch, banks, direct, phys, device, smoke, loss_mode, pbr_weight)
    q_grid, _ = unpack7(selected, arch)
    return q_grid.astype(np.float32), dict(
        before=sel_log["before"],
        after=sel_log["after"],
        replay_max=sel_log["replay_max"],
    )


def deploy(
    arch, grid, head, phys, device, smoke, emit=print,
    *, codec="plane", loss_mode="pbr", pbr_weight=1.5, use_adj=True,
):
    """Generate direct, selected, (optional adj), and refit standard BC7 exports."""
    require(arch in ARCHS and codec in CODECS and loss_mode in LOSS_MODES, "invalid deploy config")
    head = np.asarray(head, dtype=np.float32).reshape(-1)
    require(head.size == head_size(arch), "head layout")
    half = head.astype("<f2")
    require(np.isfinite(half).all() and np.isfinite(grid).all(), "nonfinite model")
    p.fit.sync(device)
    gpu = torch.device(device).type == "cuda"
    if gpu:
        torch.cuda.reset_peak_memory_stats(device)

    t0 = perf_counter()
    emit(f"{arch} BC7 bank ({codec}, {loss_mode}, pbr_w={pbr_weight}), F0..10")
    layers = m.split(grid, L)
    banks = [_bank(layer, half.astype(np.float64), arch, device, codec, loss_mode, pbr_weight) for layer in layers]
    direct = pack7(b"".join(bank[0].tobytes() for bank in banks), half, arch)
    t1 = perf_counter()

    emit(f"{arch} filtered block selection ({banks[0].shape[0]} candidates/block)")
    selected, sel_log = _select(arch, banks, direct, phys, device, smoke, loss_mode, pbr_weight)
    p.fit.sync(device)
    t2 = perf_counter()

    if use_adj:
        emit(f"{arch} per-texel BC7 index refinement (F5..F0)")
        polished, adj_log = _adj_refine(arch, selected, phys, device, smoke, loss_mode, pbr_weight)
        p.fit.sync(device)
    else:
        polished, adj_log = selected, None
    t3 = perf_counter()

    emit(f"{arch} frozen BC7 / FP16 head refit")
    refit, refit_log = _refit(arch, polished, phys, device, smoke, loss_mode, pbr_weight)
    p.fit.sync(device)
    t4 = perf_counter()

    exports = dict(direct=direct, selected=selected, adj=polished, refit=refit)
    record = dict(
        arch=arch,
        codec=codec,
        loss_mode=loss_mode,
        pbr_weight=float(pbr_weight),
        use_adj=bool(use_adj),
        candidates=int(banks[0].shape[0]),
        smoke=bool(smoke),
        seconds=t4 - t0,
        profile_s=dict(bank=t1 - t0, selection=t2 - t1, adj=t3 - t2, refit=t4 - t3),
        peak_allocated=int(torch.cuda.max_memory_allocated(device)) if gpu else 0,
        selection=sel_log,
        adj=adj_log,
        refit=refit_log,
        outputs={k: c.fingerprints(v, L) for k, v in exports.items()},
    )
    for tag, blob in exports.items():
        require(len(blob) == L.chain + head_bytes(arch), f"bad {tag} length")
        g_chk, h_chk = unpack7(blob, arch)
        require(np.isfinite(g_chk).all() and np.isfinite(h_chk).all(), f"nonfinite {tag} readback")
    require(sel_log["replay_max"] <= 5.0e-5, f"selection replay drift: {sel_log['replay_max']}")
    return exports, record
