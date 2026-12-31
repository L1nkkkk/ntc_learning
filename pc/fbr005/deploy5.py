"""Five legal proposals per BC7 block, scored *after* both filters and the head.

All 11 physical levels participate. One coarse-to-fine sweep with a periodic
four-colour grid makes the choice independent for all blocks of one colour.
Only offline calibration pools are used. The on-disk stream is standard BC7
in Mip order followed by one row-major FP16 affine matrix including bias.
"""
import math
from time import perf_counter

from common5 import (
    L, SHA, c, coefficients, forward5, m, np, p, require, torch, unpack5, weights,
)
from codec3 import block_bank
from training3 import post_torch

_LODS = np.arange(21) / 2
_ORDER = tuple(range(10, -1, -1))
_COLORS = (0, 3, 1, 2)
_BANK = 5
_CHUNK = 16384


def _uv(smoke):
    # One sample per 2x2 texel cell at F0 guarantees every BC7 block is scored.
    return m.points(32 if smoke else 512, 53101)


def _bank(image):
    n = len(image)
    if n < 4:
        image = np.pad(image, ((0, 4 - n), (0, 4 - n), (0, 0)), mode="edge")
    # Slot zero is alpha_fast. Slots 1..4 use modes 4/5 with four rotations.
    bank = block_bank(image, _BANK)
    require(len(bank[0]) == ((n + 3) // 4) ** 2 and np.all(bank[..., 0]), "invalid BC7 modes")
    return bank


def _context(grid, physical, uv, device):
    st = m.stencils(m.tensor(uv, device), m.constants(device, L))
    truth = m.target(p.fit.data_device(physical, device), st)
    return m.lookup(m.tensor(grid, device), st), truth


def _projection(arm, f, head):
    # Explicit route derivative dY(lambda) / dF_f. Overlap can give both
    # positive and negative contributions to one physical sample.
    table = coefficients(arm, _LODS)[:, :, f]
    ids = np.flatnonzero(table.any(axis=1))
    a = table[ids].reshape(len(ids), -1, 4)
    w = head[:, :-1].astype(float).reshape(9, -1, 4)
    return ids, np.einsum("ogc,tgc->cto", w, a).reshape(4, -1)


def _groups(uv, n):
    """Yield hit rows, block ids, texel addresses and masked filter weights.

    All four taps must be kept, including repeated hits in 1x1 and 2x2 Mips.
    An even block torus (or a single block) never has two distinct blocks
    of the same colour in a bilinear stencil.
    """
    side = max(1, n // 4)
    require(n in (1, 2, 4) or n % 8 == 0, "odd BC7 torus")
    xy = uv * n - 0.5
    base = np.floor(xy)
    dx, dy = (xy - base).T
    wt = np.stack(((1-dx)*(1-dy), dx*(1-dy), (1-dx)*dy, dx*dy), axis=1)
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
    """[..., LOD, 9] -> [...]. Double normal weight in both offline stages."""
    squared = (post_torch(raw) - truth).square()
    loss = squared.sum(-1) + squared[..., 3:6].sum(-1)
    return (loss * importance).sum(-1) / 12


def _score(raw, truth, importance):
    # Limit temporary tensors even when scoring the full 512² pool.
    scores = [_metric(raw[i:i+_CHUNK], truth[i:i+_CHUNK], importance).double().sum()
              for i in range(0, len(raw), _CHUNK)]
    return float(torch.stack(scores).sum() / len(raw))


def _one_level(arm, f, bank, uv, raw, truth, head, importance):
    device = raw.device
    n, count = L.dims[f], bank.shape[1]
    active, matrix = _projection(arm, f, head)
    lods = torch.as_tensor(active, device=device)
    scale = importance[lods]
    projection = m.tensor(matrix, device)
    values = np.stack([c.decompress(b.tobytes(), n).reshape(-1, 4) for b in bank], axis=1)
    values = m.tensor(values, device)
    shifts = (values - values[:, :1]) / 256
    winners = np.zeros(count, dtype=np.int64)
    support = np.zeros(count, dtype=np.int64)
    for rows, blocks, taps, w in _groups(uv, n):
        support += np.bincount(blocks, minlength=count)
        r = torch.as_tensor(rows, device=device)
        stencil = torch.as_tensor(taps, device=device)
        delta = (shifts[stencil] * m.tensor(w, device)[..., None, None]).sum(1)
        costs = []
        for start in range(0, len(rows), _CHUNK):
            sl = slice(start, start + _CHUNK)
            point = r[sl, None]
            background = raw[point, lods][:, None]
            target = truth[point, lods][:, None]
            change = (delta[sl] @ projection).reshape(-1, _BANK, len(active), 9)
            costs.append(_metric(background + change, target, scale))
        # Stable CPU reduction avoids GPU atomic ordering deciding close ties.
        cost = torch.cat(costs).cpu().numpy()
        require(np.isfinite(cost).all(), "nonfinite BC7 candidate")
        totals = np.stack([np.bincount(blocks, v, minlength=count) for v in cost.T])
        win = totals.argmin(0)  # ties, including unsupported blocks, keep fast
        local = win[blocks]
        winners[blocks] = local
        index = torch.as_tensor(local, device=device)
        step = delta[torch.arange(len(rows), device=device), index] @ projection
        raw[r[:, None], lods] += step.reshape(-1, len(active), 9)
    words = bank[winners, np.arange(count)]
    return words.tobytes(), dict(
        level=f, blocks=count, covered=int((support > 0).sum()),
        min_hits=int(support.min()), max_hits=int(support.max()), lods=_LODS[active].tolist(),
        choices=np.bincount(winners, minlength=_BANK).tolist(),
        changed=int(np.any(words != bank[0], axis=1).sum()),
    )


@torch.no_grad()
def _select(arm, banks, direct, physical, device, smoke):
    grid, head = unpack5(direct, arm)
    uv = _uv(smoke)
    # Keep only two large [UV, LOD, output] tensors live. A complete 512²
    # stencil plus the four unfiltered source taps would cost another 500 MiB.
    raw = torch.empty((len(uv), len(_LODS), 9), device=device)
    truth = torch.empty_like(raw)
    dims = m.constants(device, L)
    source = p.fit.data_device(physical, device)
    w = m.tensor(head, device)
    importance = m.tensor(weights(), device)

    def replay(grid, first):
        grid = m.tensor(grid, device)
        diffs = []
        for i in range(0, len(uv), _CHUNK):
            sl = slice(i, i + _CHUNK)
            st = m.stencils(m.tensor(uv[sl], device), dims)
            if first:
                truth[sl] = m.target(source, st).transpose(0, 1)
            x = m.lookup(grid, st)
            y = m.interleave(forward5(x, w, arm)).transpose(0, 1)
            if not first:
                diffs.append((raw[sl] - y).abs().max())
            raw[sl] = y
        if not first:
            return float(torch.stack(diffs).max())

    replay(grid, True)
    before = _score(raw, truth, importance)
    words = [None] * len(L.dims)
    details = []
    for f in _ORDER:
        words[f], report = _one_level(arm, f, banks[f], uv, raw, truth, head, importance)
        details.append(report)
    selected = b"".join(words) + direct[L.chain:]
    # Independently reconstruct the actual packed words, not the chosen deltas.
    chosen, chosen_w = unpack5(selected, arm)
    require(np.array_equal(chosen_w, head), "BC7 selection changed the head")
    diff = replay(chosen, False)
    after = _score(raw, truth, importance)
    return selected, dict(
        levels=details, pool=SHA(uv.tobytes()), points=len(uv),
        replay_max=diff, before=before, after=after,
    )


def _refit(arm, selected, physical, device, smoke):
    """Keep BC7 words immutable. Accept Adam only on the refit pool after FP16."""
    grid, head = unpack5(selected, arm)
    uv = p.pool("refit", smoke)
    features, truth = _context(grid, physical, uv, device)
    table = m.tensor(coefficients(arm, _LODS), device).reshape(21, -1, 4, 11)
    x = torch.einsum("tgcf,fpc->ptgc", table, features).flatten(2).contiguous()
    truth = truth.transpose(0, 1).contiguous()
    importance = m.tensor(weights(), device)
    params = torch.nn.Parameter(m.tensor(head, device))
    opt = torch.optim.Adam([params], lr=0.0006, foreach=False)
    generator = np.random.default_rng(1803)
    steps, batch = (4 if smoke else 128), 4096

    @torch.no_grad()
    def assess(w):
        return _score(x @ w[:, :-1].T + w[:, -1], truth, importance)

    before = assess(params)
    trace = []
    for i in range(steps):
        ids = torch.as_tensor(generator.integers(len(x), size=batch, dtype=np.int64), device=device)
        opt.zero_grad(set_to_none=True)
        opt.param_groups[0]["lr"] = 0.0006 * (0.55 + 0.45 * math.cos(math.pi*i/(steps-1)))
        raw = x[ids] @ params[:, :-1].T + params[:, -1]
        loss = _metric(raw, truth[ids], importance).mean()
        loss.backward()
        opt.step()
        if i == 0 or (i + 1) % 32 == 0 or i + 1 == steps:
            trace.append([i + 1, float(loss.detach())])
    half = params.detach().cpu().numpy().astype("<f2")
    require(np.isfinite(half).all(), "nonfinite FP16 refit")
    candidate = assess(m.tensor(half, device))
    accepted = candidate < before
    out = selected[:L.chain] + half.tobytes() if accepted else selected
    return out, dict(
        steps=steps, batch=batch, seed=1803, pool=SHA(uv.tobytes()), points=len(uv),
        before=before, candidate=candidate, accepted=accepted, trace=trace,
    )


def deploy(arm, grid, head, phys, device, smoke, emit=print):
    """Generate all three BC7 exports from the *same* fitted floating-point model."""
    require(arm in ("pure", "ramp05"), "deployment architecture")
    require(head.shape == (9, 5 if arm == "pure" else 9), "FP16 head layout")
    half = head.astype("<f2")
    require(np.isfinite(half).all() and np.isfinite(grid).all(), "nonfinite model")
    p.fit.sync(device)
    gpu = torch.device(device).type == "cuda"
    if gpu:
        torch.cuda.reset_peak_memory_stats(device)
    start = perf_counter()
    emit(f"{arm} BC7 fast + 4 rotations, F0..10")
    banks = [_bank(image) for image in m.split(c.u8(grid), L)]
    direct = b"".join(bank[0].tobytes() for bank in banks) + half.tobytes()
    one = perf_counter()
    emit(f"{arm} filtered block selection")
    selected, log = _select(arm, banks, direct, phys, device, smoke)
    p.fit.sync(device)
    two = perf_counter()
    emit(f"{arm} frozen BC7 / FP16 head refit")
    refit, notes = _refit(arm, selected, phys, device, smoke)
    p.fit.sync(device)
    end = perf_counter()
    exports = dict(direct=direct, selected=selected, refit=refit)
    record = dict(
        arm=arm, smoke=bool(smoke), selection=log, refit=notes, seconds=end-start,
        peak_allocated=torch.cuda.max_memory_allocated(device) if gpu else 0,
        profile_s=dict(bank=one-start, selection=two-one, refit=end-two),
        outputs={tag: c.fingerprints(blob, L) for tag, blob in exports.items()},
    )
    verify_log(record, arm, smoke)
    return exports, record


def verify_log(log, arm, smoke):
    """Verify coverage, budgets, actual parent chains and FP16 selection receipts."""
    require(arm in ("pure", "ramp05") and log["arm"] == arm and log["smoke"] is bool(smoke),
            "deployment identity")
    require(set(log["profile_s"]) == {"bank", "selection", "refit"} and
            all(math.isfinite(x) and x >= 0 for x in log["profile_s"].values()) and
            math.isclose(log["seconds"], sum(log["profile_s"].values()), abs_tol=1e-8)
            and log["peak_allocated"] >= 0, "deployment timers")
    sel, fit = log["selection"], log["refit"]
    for row, uv in ((sel, _uv(smoke)), (fit, p.pool("refit", smoke))):
        require(row["pool"] == SHA(uv.tobytes()) and row["points"] == len(uv), "deployment UV")
    require(0 <= sel["replay_max"] <= 5e-5 and 0 <= sel["before"] <= 2 and
            0 <= sel["after"] <= sel["before"] + 1e-8, "BC7 replay mismatch")
    route = coefficients(arm, _LODS)
    for f, level in zip(_ORDER, sel["levels"], strict=True):
        count = L.sizes[f] // 16
        choices = level["choices"]
        covered = level["covered"]
        require(level["level"] == f and level["blocks"] == count and
                level["lods"] == _LODS[route[:, :, f].any(1)].tolist(), "BC7 route coverage")
        require(0 < covered <= count and (smoke or covered == count) and
                0 <= level["min_hits"] <= level["max_hits"] <= sel["points"] and
                (level["min_hits"] > 0) == (covered == count), "BC7 block coverage")
        require(len(choices) == _BANK and min(choices) >= 0 and sum(choices) == count
                and count - choices[0] == level["changed"] <= covered, "BC7 winners")
    steps = 4 if smoke else 128
    require(fit["steps"] == steps and fit["batch"] == 4096 and fit["seed"] == 1803 and
            [entry[0] for entry in fit["trace"]] == [1, *range(32, steps, 32), steps]
            and all(0 <= loss <= 2 for _, loss in fit["trace"]), "refit budget")
    require(0 <= fit["before"] <= 2 and 0 <= fit["candidate"] <= 2 and
            fit["accepted"] is (fit["candidate"] < fit["before"]), "refit choice")
    obj = log["outputs"]
    require(set(obj) == {"direct", "selected", "refit"}, "deployment stages")
    for fp in obj.values():
        require(fp["size"] == L.chain + (90 if arm == "pure" else 162) and
                len(fp["levels"]) == len(L.dims) and all(
                    len(s) == 64 and all(c in "0123456789abcdef" for c in s)
                    for s in [fp["sha"], fp["head"], *fp["levels"]]), "deployment hashes")
    require(obj["direct"]["head"] == obj["selected"]["head"] and
            obj["selected"]["levels"] == obj["refit"]["levels"] and
            (fit["accepted"] or obj["selected"] == obj["refit"]), "locked model changed")
