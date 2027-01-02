"""FBR-006 BC7 deployment: metric-aware candidates + exact nonlinear filtered selection + head refit.

Upgrades over FBR-005 deploy5.py:
1. Supports both `fast5` (ISPC fast + 4 rotations) and `plane` (18 legal BC7 proposals/block:
   fast + 4 rotations + plane4.same ridge endpoint refit + 12 Gauss-Newton Schur-metric dual planes).
2. Maintains live trilinear feature tensor `feat [UV, 21, 4]` (~88 MiB) instead of linear output deltas,
   so block scoring evaluates the EXACT nonlinear/LOD-modulated decoder without linear approximation.
3. Locks the packed standard BC7 bitstream and refits only the FP16 head (128 steps).
"""

import math
from time import perf_counter

from common6 import (
    ARMS, L, SHA, c, decode_torch, head_bytes, head_size, jacobian_metric_root,
    m, np, p, pack6, require, torch, unpack6, weights,
)
from codec3 import block_bank
import plane4
from training3 import post_torch

CODECS = ("fast5", "plane")
_LODS = np.arange(21, dtype=np.float64) / 2.0
_ORDER = tuple(range(10, -1, -1))
_COLORS = (0, 3, 1, 2)
_CHUNK = 8192


def _uv(smoke):
    return m.points(32 if smoke else 512, 53101)


def _pad4(image):
    n = len(image)
    if n < 4:
        return np.pad(image, ((0, 4 - n), (0, 4 - n), (0, 0)), mode="edge")
    return image


def _blocks_rgba(float_layer):
    """[H, W, 4] float grid -> [N_blocks, 16, 4] float in [0, 255] matching c.u8."""
    padded = _pad4(float_layer)
    h, w, _ = padded.shape
    raw = np.clip(padded, -m.LIMIT, m.LIMIT) * 256.0 + 127.5
    return raw.reshape(h // 4, 4, w // 4, 4, 4).transpose(0, 2, 1, 3, 4).reshape(-1, 16, 4)


def _bank(float_layer, head, arm, level, codec):
    """Generate 5 (fast5) or 18 (plane) legal BC7 proposals per 4x4 block."""
    require(codec in CODECS, f"unknown codec: {codec}")
    u8_img = _pad4(c.u8(float_layer))
    n = len(u8_img)
    base5 = block_bank(u8_img, 5)
    require(len(base5[0]) == (n // 4) ** 2 and np.all(base5[..., 0]), "invalid base BC7 modes")
    if codec == "fast5":
        return base5
    raw_blocks = _blocks_rgba(float_layer)
    metric_root = jacobian_metric_root(float_layer, head, arm, float(level))
    # Process in chunks to keep peak CPU RAM bounded on 1024^2 F0 (65,536 blocks).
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
    """Single-fetch trilinear LODs touched by physical level f (exact half-LOD support)."""
    ids = []
    weights_f = []
    for idx, lam in enumerate(_LODS):
        w = max(0.0, 1.0 - abs(lam - f))
        if w > 0.0:
            ids.append(idx)
            weights_f.append(w)
    return np.asarray(ids, dtype=np.int64), np.asarray(weights_f, dtype=np.float32)


def _groups(uv, n):
    """Periodic 4-colour partition of blocks so blocks in one colour never share a bilinear stencil."""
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


def _metric(raw, truth, importance):
    """[..., LOD, 9] -> [...]. Matches FBR-004/005 double normal weight after post_torch."""
    squared = (post_torch(raw) - truth).square()
    loss = squared.sum(-1) + squared[..., 3:6].sum(-1)
    return (loss * importance).sum(-1) / 12.0


def _score_features(feat, truth, head_t, arm, importance):
    lods_t = torch.arange(21, device=feat.device, dtype=feat.dtype).mul_(0.5)[None, :]
    scores = []
    for i in range(0, len(feat), _CHUNK):
        sl = slice(i, i + _CHUNK)
        pred = decode_torch(feat[sl], head_t, arm, lods_t if arm == "pure_lod" else None)
        scores.append(_metric(pred, truth[sl], importance).double().sum())
    return float(torch.stack(scores).sum() / len(feat))


def _one_level(arm, f, bank, uv, feat, truth, head_t, importance):
    device = feat.device
    n = L.dims[f]
    k_cand, count = bank.shape[0], bank.shape[1]
    active_ids, active_w = _active_lods(f)
    lods_idx = torch.as_tensor(active_ids, device=device)
    lod_vals = torch.as_tensor(_LODS[active_ids], device=device, dtype=feat.dtype)[None, None, :]
    trilin_w = torch.as_tensor(active_w, device=device, dtype=feat.dtype)[None, None, :, None]
    scale = importance[lods_idx]

    values = np.stack([c.decompress(b.tobytes(), n).reshape(-1, 4) for b in bank], axis=1)
    values_t = m.tensor(values, device)
    shifts = (values_t - values_t[:, :1]) / 256.0  # [N_tex, K, 4]

    winners = np.zeros(count, dtype=np.int64)
    support = np.zeros(count, dtype=np.int64)
    chunk = max(512, _CHUNK * 5 // k_cand)

    for rows, blocks, taps, w in _groups(uv, n):
        support += np.bincount(blocks, minlength=count)
        r = torch.as_tensor(rows, device=device)
        stencil = torch.as_tensor(taps, device=device)
        # Feature delta at physical level f for every candidate -> [len(rows), K, 4]
        delta_z = (shifts[stencil] * m.tensor(w, device)[..., None, None]).sum(1)
        costs = []
        for start in range(0, len(rows), chunk):
            sl = slice(start, start + chunk)
            point = r[sl, None]
            bg = feat[point, lods_idx][:, None]  # [C, 1, L_act, 4]
            cand_z = bg + delta_z[sl, :, None, :] * trilin_w  # [C, K, L_act, 4]
            pred = decode_torch(cand_z, head_t, arm, lod_vals if arm == "pure_lod" else None)
            target = truth[point, lods_idx][:, None]
            costs.append(_metric(pred, target, scale))
        cost = torch.cat(costs).cpu().numpy()
        require(np.isfinite(cost).all(), "nonfinite BC7 candidate cost")
        totals = np.stack([np.bincount(blocks, v, minlength=count) for v in cost.T])
        win = totals.argmin(0)
        local = win[blocks]
        winners[blocks] = local
        index = torch.as_tensor(local, device=device)
        chosen_dz = delta_z[torch.arange(len(rows), device=device), index]  # [len(rows), 4]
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
def _select(arm, banks, direct, physical, device, smoke):
    grid, head = unpack6(direct, arm)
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
    before = _score_features(feat, truth, head_t, arm, importance)
    words = [None] * len(L.dims)
    details = []
    for f in _ORDER:
        words[f], report = _one_level(arm, f, banks[f], uv, feat, truth, head_t, importance)
        details.append(report)
    selected = b"".join(words) + direct[L.chain :]
    chosen_g, chosen_h = unpack6(selected, arm)
    require(np.array_equal(chosen_h, head), "BC7 selection changed the head")
    diff = replay(chosen_g, False)
    after = _score_features(feat, truth, head_t, arm, importance)
    return selected, dict(
        levels=details,
        pool=SHA(uv.tobytes()),
        points=len(uv),
        replay_max=diff,
        before=before,
        after=after,
    )


def _refit(arm, selected, physical, device, smoke):
    """Freeze exact BC7 words; optimize only the FP16 head on the independent refit pool."""
    grid, head = unpack6(selected, arm)
    uv = p.pool("refit", smoke)
    st = m.stencils(m.tensor(uv, device), m.constants(device, L))
    truth = m.target(p.fit.data_device(physical, device), st).transpose(0, 1).contiguous()
    feat = m.interleave(m.lookup(m.tensor(grid, device), st)).transpose(0, 1).contiguous()
    importance = m.tensor(weights(), device)
    lods_t = torch.arange(21, device=device, dtype=torch.float32).mul_(0.5)[None, :]
    params = torch.nn.Parameter(m.tensor(head, device))
    opt = torch.optim.Adam([params], lr=0.0006, foreach=False)
    generator = np.random.default_rng(1803)
    steps, batch = (4 if smoke else 128), 4096

    @torch.no_grad()
    def assess(h_t):
        return _score_features(feat, truth, h_t, arm, importance)

    before = assess(params)
    trace = []
    for i in range(steps):
        ids = torch.as_tensor(generator.integers(len(feat), size=batch, dtype=np.int64), device=device)
        opt.zero_grad(set_to_none=True)
        opt.param_groups[0]["lr"] = 0.0006 * (0.55 + 0.45 * math.cos(math.pi * i / (steps - 1)))
        pred = decode_torch(feat[ids], params, arm, lods_t if arm == "pure_lod" else None)
        loss = _metric(pred, truth[ids], importance).mean()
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


def deploy(arm, grid, head, phys, device, smoke, emit=print, *, codec="plane"):
    """Generate direct, selected, and refit standard BC7 exports from one fitted model."""
    require(arm in ARMS and codec in CODECS, "deployment architecture or codec")
    head = np.asarray(head, dtype=np.float32).reshape(-1)
    require(head.size == head_size(arm), "head layout")
    half = head.astype("<f2")
    require(np.isfinite(half).all() and np.isfinite(grid).all(), "nonfinite model")
    p.fit.sync(device)
    gpu = torch.device(device).type == "cuda"
    if gpu:
        torch.cuda.reset_peak_memory_stats(device)
    start = perf_counter()
    emit(f"{arm} BC7 candidate bank ({codec}), F0..10")
    layers = m.split(grid, L)
    banks = [_bank(layer, half.astype(np.float64), arm, f, codec) for f, layer in enumerate(layers)]
    direct = pack6(b"".join(bank[0].tobytes() for bank in banks), half, arm)
    one = perf_counter()
    emit(f"{arm} filtered block selection ({banks[0].shape[0]} candidates/block)")
    selected, log = _select(arm, banks, direct, phys, device, smoke)
    p.fit.sync(device)
    two = perf_counter()
    emit(f"{arm} frozen BC7 / FP16 head refit")
    refit, notes = _refit(arm, selected, phys, device, smoke)
    p.fit.sync(device)
    end = perf_counter()
    exports = dict(direct=direct, selected=selected, refit=refit)
    record = dict(
        arm=arm,
        codec=codec,
        candidates=int(banks[0].shape[0]),
        smoke=bool(smoke),
        selection=log,
        refit=notes,
        seconds=end - start,
        peak_allocated=torch.cuda.max_memory_allocated(device) if gpu else 0,
        profile_s=dict(bank=one - start, selection=two - one, refit=end - two),
        outputs={tag: c.fingerprints(blob, L) for tag, blob in exports.items()},
    )
    verify_log(record, arm, smoke)
    return exports, record


def verify_log(log, arm, smoke):
    require(arm in ARMS and log["arm"] == arm and log["smoke"] is bool(smoke), "deployment identity")
    require(log["codec"] in CODECS and log["candidates"] == (5 if log["codec"] == "fast5" else 18), "codec")
    require(
        set(log["profile_s"]) == {"bank", "selection", "refit"}
        and all(math.isfinite(x) and x >= 0 for x in log["profile_s"].values())
        and math.isclose(log["seconds"], sum(log["profile_s"].values()), abs_tol=1e-8)
        and log["peak_allocated"] >= 0,
        "deployment timers",
    )
    sel, fit = log["selection"], log["refit"]
    for row, uv in ((sel, _uv(smoke)), (fit, p.pool("refit", smoke))):
        require(row["pool"] == SHA(uv.tobytes()) and row["points"] == len(uv), "deployment UV")
    require(
        0 <= sel["replay_max"] <= 5e-5
        and 0 <= sel["before"] <= 2
        and 0 <= sel["after"] <= sel["before"] + 1e-8,
        "BC7 replay mismatch",
    )
    k_cand = log["candidates"]
    for f, level in zip(_ORDER, sel["levels"], strict=True):
        count = L.sizes[f] // 16
        choices = level["choices"]
        covered = level["covered"]
        expected_lods = _LODS[_active_lods(f)[0]].tolist()
        require(level["level"] == f and level["blocks"] == count and level["lods"] == expected_lods, "route coverage")
        require(
            0 < covered <= count
            and (smoke or covered == count)
            and 0 <= level["min_hits"] <= level["max_hits"] <= sel["points"]
            and (level["min_hits"] > 0) == (covered == count),
            "BC7 block coverage",
        )
        require(
            len(choices) == k_cand
            and min(choices) >= 0
            and sum(choices) == count
            and count - choices[0] == level["changed"] <= covered,
            "BC7 winners",
        )
    steps = 4 if smoke else 128
    require(
        fit["steps"] == steps
        and fit["batch"] == 4096
        and fit["seed"] == 1803
        and [entry[0] for entry in fit["trace"]] == [1, *range(32, steps, 32), steps]
        and all(0 <= loss <= 2 for _, loss in fit["trace"]),
        "refit budget",
    )
    require(
        0 <= fit["before"] <= 2
        and 0 <= fit["candidate"] <= 2
        and fit["accepted"] is (fit["candidate"] < fit["before"]),
        "refit choice",
    )
    obj = log["outputs"]
    require(set(obj) == {"direct", "selected", "refit"}, "deployment stages")
    for fp in obj.values():
        require(
            fp["size"] == L.chain + head_bytes(arm)
            and len(fp["levels"]) == len(L.dims)
            and all(
                len(s) == 64 and all(ch in "0123456789abcdef" for ch in s)
                for s in [fp["sha"], fp["head"], *fp["levels"]]
            ),
            "deployment hashes",
        )
    require(
        obj["direct"]["head"] == obj["selected"]["head"]
        and obj["selected"]["levels"] == obj["refit"]["levels"]
        and (fit["accepted"] or obj["selected"] == obj["refit"]),
        "locked model changed",
    )
