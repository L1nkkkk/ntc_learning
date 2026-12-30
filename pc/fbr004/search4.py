"""Hard BC7 search after bilinear and LOD filtering on the fixed-F6 path.

One coarse-to-fine Gauss-Seidel sweep. Each color is a noninteracting set
of BC7 blocks (mode arms) or texels (index arms) on the wrapped lattice.
Training quadrature is generated analytically and never reads evaluation UVs.
"""

from functools import lru_cache
from time import perf_counter
from plan3 import L, SHA, c, d, fit, m, np, require, torch
import plane4

SEARCH = ("same_mode", "dual", "adj", "dual_adj", "adj_f3", "full_f3", "adj_f3_free")
COMBO = ("dual", "dual_adj")
COLORS = (0, 3, 1, 2)
ORDER = (5, 4, 3, 2, 1, 0)
START = np.cumsum([0, *L.sizes])
CHUNK = 1024
LOCAL = np.stack(np.meshgrid(np.arange(4), np.arange(4)), -1).reshape(16, 2)


def _active(f, smoke):
    count = L.sizes[f] // 16
    if smoke:
        # Exercise both seams, interior blocks and all four colors in CI.
        side = L.dims[f] // 4
        i = np.array([0, 1, side // 2, side - 1])
        return (i[:, None] * side + i).ravel()
    return np.arange(count)


def _spec(arm, smoke):
    require(arm in SEARCH, "search arm")
    r = 4 if arm in SEARCH[:2] else 1
    order = [3] if "_f3" in arm else list(ORDER)
    slots = dict(same_mode=2, dual=14, full_f3=33).get(arm, 9)
    return dict(
        arm=arm,
        parent="dual" if arm == "dual_adj" else "five_safe",
        smoke=bool(smoke),
        order=order,
        passes=1,
        colors=list(COLORS),
        radius_pixels=r,
        blocks=[len(_active(f, smoke)) for f in order],
        slots=slots,
        guarded=arm != "adj_f3_free",
        quadrature="centers+gauss2x2_integer+gauss2x2_finer_half",
        delta_units=["weighted_sse_double_normal_div12", "integer_sse", "integer_normal_sse"],
        weights=d.WEIGHTS[:12].tolist(),
        normal_weight=2,
    )


def describe(smoke=False):
    return {arm: _spec(arm, smoke) for arm in SEARCH}


def _square(axis):
    return np.stack(np.meshgrid(axis, axis), -1).reshape(-1, 2)


@lru_cache(4)
def _window(r, lower):
    """All samples receiving a nonzero coefficient from a square of r x r texels.

    At half LOD both neighbors optimize exactly the same UVs. A coarser
    texel cell contains four finer cells' worth of Gauss nodes. Re-express
    their offsets relative to the coarser top-left texel, including wrap.
    """
    gauss = 0.5 + np.array([-1, 1]) / np.sqrt(12)
    finer = ((np.arange(2)[:, None] + gauss - 0.5) / 2 % 1).ravel()
    centers = _square(np.arange(r))
    cells = _square(np.arange(-1, r))

    def nodes(axis):
        return (cells[:, None, :] + _square(axis)[None]).reshape(-1, 2)

    g = nodes(gauss)
    blocks = [np.vstack((centers, g)), g]
    if lower:
        blocks.append(nodes(finer))
    # In local coordinates (0,0) is the center of the first editable texel.
    xy = np.vstack(blocks)
    coeff = np.maximum(1 - np.abs(xy[:, None] - centers[None]), 0).prod(-1)
    coeff[len(blocks[0]) :] *= 0.5
    stop = np.cumsum([0] + [len(x) for x in blocks])
    return xy + 0.5, coeff, tuple(slice(i, j) for i, j in zip(stop[:-1], stop[1:]))


def _sample(image, uv):
    """Bilinear repeat in normalized UV, with an arbitrary batch shape."""
    n = image.shape[0]
    xy = uv * n - 0.5
    floor = xy.floor()
    x, y = floor.long().unbind(-1)
    dx, dy = (xy - floor).to(image.dtype).unbind(-1)
    a, b = x % n, (x + 1) % n
    j, k = y % n, (y + 1) % n
    dx, dy = dx[..., None], dy[..., None]
    return torch.lerp(
        torch.lerp(image[j, a], image[j, b], dx), torch.lerp(image[k, a], image[k, b], dx), dy
    )


def _encode(x):
    a = x[..., :3]
    color = torch.where(a <= 0.0031308, 12.92 * a, 1.055 * a.clamp_min(0).pow(1 / 2.4) - 0.055)
    normal = 0.5 + 0.5 * torch.nn.functional.normalize(x[..., 3:6], dim=-1, eps=1.0e-6)
    return torch.cat((color, normal, x[..., 6:]), -1)


class Scorer:
    def __init__(self, f, r, z, phys, head):
        self.f, self.r = f, r
        self.z, self.phys, self.head = z, phys, head
        offsets, coeff, self.rows = _window(r, f > 0)
        # Keep UV construction and phase subtraction in double even on CUDA.
        # FP32 UVs can shift a stencil by 6e-5 of a texel near the F0 seam.
        self.offsets = torch.as_tensor(offsets, dtype=torch.float64, device=head.device)
        self.coeff = torch.as_tensor(coeff.T.copy(), dtype=head.dtype, device=head.device)

    def context(self, origins):
        """Fixed F6 + WR z_f, with detail interpolated to the appropriate neighbor."""
        f, z, w = self.f, self.z, self.head
        uv = (origins[:, None, :] + self.offsets) / len(z[f])
        detail = _sample(z[f], uv)
        truth = _sample(self.phys[f], uv)
        for row, neighbor in zip(self.rows[1:], (f + 1, f - 1)):
            loc = uv[:, row]
            truth[:, row] = 0.5 * (truth[:, row] + _sample(self.phys[neighbor], loc))
            # At LOD 5.5, F6 has no detail; it is already the fixed base.
            other = _sample(z[neighbor], loc) if neighbor < 6 else 0
            detail[:, row] = 0.5 * (detail[:, row] + other)
        raw = detail @ w[:, :4].T + _sample(z[6], uv) @ w[:, 4:8].T + w[:, 8]
        return raw, _encode(truth)

    def losses(self, origins, pixels):
        """B x candidates x editable pixels x RGBA8. Parent is always slot zero."""
        raw, truth = self.context(origins)
        b, k, count, _ = pixels.shape
        q = pixels.to(raw.dtype)
        delta = (q - q[:, :1]) / 256
        # Project changes through the exact local bilinear stencil (zero outside
        # the edit) and the deployed FP16-rounded head before clamp and normalize.
        v = delta.transpose(-2, -1).reshape(-1, count) @ self.coeff
        change = v.reshape(b, k, 4, -1).transpose(-2, -1) @ self.head[:, :4].T
        pred = (raw[:, None] + change).clamp_(0, 1)
        normal = torch.nn.functional.normalize(pred[..., 3:6] - 0.5, dim=-1, eps=5.0e-7)
        pred[..., 3:6] = 0.5 + 0.5 * normal
        diff = (pred - truth[:, None]).square_()
        all_sq = diff.sum(-1)
        norm_sq = diff[..., 3:6].sum(-1)
        total = 0
        # Each global LOD is a mean over its own quadrature grid. The common
        # 1/n^2 is applied to the accumulated differences in the level log.
        for i, (row, count, lod) in enumerate(zip(self.rows, (5, 4, 16), (0, 1, -1))):
            a = all_sq[..., row].sum(-1) / count
            v = norm_sq[..., row].sum(-1) / count
            if i == 0:
                integer, normals = a, v
            total = total + float(d.WEIGHTS[2 * self.f + lod]) * (a + v)
        return torch.stack((total / 12, integer, normals), -1)

    def pick(self, origins, pixels, guard):
        loss = self.losses(origins, pixels)
        delta = loss - loss[:, :1]
        cost = delta[..., 0]
        if guard:
            cost = cost.masked_fill((delta[..., 1:] > 0).any(-1), torch.inf)
        # Stable argmin keeps old bytes on ties, including duplicate proposals.
        win = cost.argmin(-1)
        rows = torch.arange(len(win), device=win.device)
        stats = delta[rows, win].double().sum(0)
        return win, stats


def _bank(arm, words, xy, target, corr, wr):
    """Generate in bounded CPU batches. The expanded palette is U8 on both devices."""
    r = 4 if arm in SEARCH[:2] else 1
    slots = _spec(arm, False)["slots"]
    bank = np.empty((len(words), 16 // (r * r), slots, r * r, 4), "u1")
    if r == 4:
        records = np.empty((len(words), slots, 16), "u1")
    else:
        records = np.empty((len(words), 16, slots), "u1")
    legal = 0
    for start in range(0, len(words), CHUNK):
        sl = slice(start, start + CHUNK)
        if r == 4:
            n = len(target)
            x, y = xy[sl].transpose(2, 0, 1)
            uv = (xy[sl].reshape(-1, 2) + 0.5) / n
            raw = target[y, x] + m.sample(corr, uv).reshape(-1, 16, 4)
            raw = raw.clip(-m.LIMIT, m.LIMIT) * 256 + 127.5
            records[sl, 0] = words[sl]
            records[sl, 1] = plane4.same(words[sl], raw)
            if arm == "dual":
                records[sl, 2:] = plane4.planes(raw, wr)
            bank[sl, 0] = plane4.decode(records[sl])
            legal += len(words[sl]) * slots
        else:
            palette, records[sl], counts = plane4.indices(words[sl], arm == "full_f3")
            bank[sl, :, :, 0] = palette
            legal += int(counts.sum())
    return bank.reshape(-1, slots, r * r, 4), records, legal


def _level(spec, f, blob, z, phys, head, wr, target, corr):
    n = L.dims[f]
    r, slots = spec["radius_pixels"], spec["slots"]
    active = _active(f, spec["smoke"])
    words = np.frombuffer(blob, "u1").reshape(-1, 16).copy()
    old = words[active]
    base = np.stack([active % (n // 4), active // (n // 4)], 1) * 4
    xy = base[:, None] + LOCAL[None]
    sites = base if r == 4 else xy.reshape(-1, 2)
    colors = sites[:, 0] // r % 2 + 2 * (sites[:, 1] // r % 2)
    bank, records, legal = _bank(spec["arm"], old, xy, target, corr, wr)
    require(np.array_equal(bank[:, 0].reshape(-1, 16, 4), plane4.decode(old)), "old BC7 palette")
    scorer = Scorer(f, r, z, phys, head)
    device = head.device
    # Bound candidate x sample x 9 temporary arrays independently of resolution.
    budget = 1048576 if device.type == "cuda" else 65536
    batch = max(1, budget // (len(scorer.offsets) * slots))
    points = torch.as_tensor(sites, device=device)
    local = torch.as_tensor(LOCAL if r == 4 else LOCAL[:1], device=device)
    palette = torch.as_tensor(bank, device=device)
    wins = torch.zeros(len(sites), dtype=torch.long, device=device)
    delta = torch.zeros(3, dtype=torch.float64, device=device)
    for color in COLORS:
        selected = torch.as_tensor(np.flatnonzero(colors == color), device=device)
        for ids in selected.split(batch):
            if not len(ids):
                continue
            positions = points[ids]
            pixels = palette[ids]
            win, change = scorer.pick(positions, pixels, spec["guarded"])
            wins[ids] = win
            delta += change
            x, y = (positions[:, None, :] + local).unbind(-1)
            values = pixels[torch.arange(len(ids), device=device), win]
            z[f][y, x] = (values.to(head.dtype) - 127.5) / 256
    winner = wins.cpu().numpy()
    fields = distance = 0
    if r == 4:
        chosen = records[np.arange(len(old)), winner]
    else:
        q = np.take_along_axis(records, winner.reshape(-1, 16, 1), -1)[..., 0]
        before = records[:, :, 0].astype(int)
        for k in (0, 4):
            gap = np.abs(((before >> k) & 15) - ((q >> k) & 15))
            fields += int((gap != 0).sum())
            distance += int(gap.sum())
        chosen = np.empty_like(old)
        for start in range(0, len(old), CHUNK):
            sl = slice(start, start + CHUNK)
            chosen[sl] = plane4.write_indices(old[sl], q[sl])
    words[active] = chosen
    out = words.tobytes()
    expected = (z[f] * 256 + 127.5).to(torch.uint8).cpu().numpy()
    require(np.array_equal(c.decompress(out, n), expected), "filtered BC7 readback mismatch")
    old_modes, new_modes = (d.bc.modes(d.bc.bits_of(a.tobytes())) for a in (old, chosen))
    return out, dict(
        level=f,
        blocks=len(old),
        sites=len(sites),
        candidates=legal,
        chosen=np.bincount(winner, minlength=slots).tolist(),
        changed=int(np.any(old != chosen, 1).sum()),
        changed_modes=int((old_modes != new_modes).sum()),
        changed_fields=fields,
        index_distance=distance,
        readback=SHA(expected.tobytes()),
        delta=(delta / (n * n)).cpu().tolist(),
    )


def check(arm, log, smoke=False):
    """Offline protocol, coverage, score directions and edit-count consistency."""
    spec = _spec(arm, smoke)
    require(log["spec"] == spec and log["parent"] == spec["parent"], "search parent or budget")
    require(np.isfinite(log["seconds"]) and log["seconds"] >= 0, "search elapsed")
    require(type(log["peak_allocated"]) is int and log["peak_allocated"] >= 0, "search memory")
    for key in ("input_sha", "payload"):
        require(len(log[key]) == 64 and all(v in "0123456789abcdef" for v in log[key]), "search digest")
    require(len(log["levels"]) == len(spec["order"]), "search layer count")
    block = spec["radius_pixels"] == 4
    for f, count, row in zip(spec["order"], spec["blocks"], log["levels"]):
        sites = count if block else count * 16
        hist = row["chosen"]
        edits = sites - hist[0]
        changed = row["changed"]
        require(
            (row["level"], row["blocks"], row["sites"]) == (f, count, sites)
            and len(hist) == spec["slots"]
            and all(type(a) is int and a >= 0 for a in hist)
            and sum(hist) == sites
            and 0 <= changed <= count
            and changed <= edits <= 16 * changed
            and 0 <= row["changed_modes"] <= (changed if arm == "dual" else 0)
            and len(row["readback"]) == 64
            and all(v in "0123456789abcdef" for v in row["readback"]),
            "search coverage, modes or histogram",
        )
        fields, distance = row["changed_fields"], row["index_distance"]
        if block:
            require(
                changed == edits and fields == distance == 0 and row["candidates"] == sites * len(hist),
                "mode candidate count",
            )
        else:
            require(
                2 * sites <= row["candidates"] <= sites * (32 if arm == "full_f3" else 9)
                and edits <= fields <= 2 * edits
                and fields <= distance <= 15 * fields
                and (arm == "full_f3" or fields == distance),
                "index budget or jump",
            )
        total, integer, normal = row["delta"]
        require(
            np.isfinite(row["delta"]).all()
            and total <= 0
            and (not spec["guarded"] or max(integer, normal) <= 0),
            "search loss or integer guards",
        )
    return True


def run(blob, g, phys, device, emit, smoke=False, *, combo_only=False):
    """Yield (arm, complete payload, log). Times are incremental over each parent."""
    require(len(blob) == d.BYTES and len(phys) == len(L.dims), "search inputs")
    targets = m.split(g, L)
    q, w = c.from_payload(blob, L)
    corr, _ = d.projection(g, q, w)
    del q
    dtype = torch.float32 if torch.device(device).type == "cuda" else torch.float64
    head = torch.as_tensor(w, dtype=dtype, device=device)
    physical = [torch.as_tensor(p, dtype=dtype, device=device) for p in phys[:7]]
    dual = None
    for arm in COMBO if combo_only else SEARCH:
        spec = _spec(arm, smoke)
        parent = dual if arm == "dual_adj" else blob
        require(parent is not None, "missing dual parent")
        fit.sync(device)
        cuda = torch.device(device).type == "cuda"
        if cuda:
            torch.cuda.reset_peak_memory_stats(device)
        tick = perf_counter()
        parts = [parent[a:b] for a, b in zip(START[:7], START[1:8])]
        needed = {2, 3, 4, 6} if spec["order"] == [3] else set(range(7))
        levels = []
        with torch.no_grad():
            z = {
                i: (
                    torch.as_tensor(c.decompress(parts[i], L.dims[i]), dtype=dtype, device=device)
                    - 127.5
                )
                / 256
                for i in needed
            }
            for f in spec["order"]:
                emit(f"{arm} filtered search F{f}")
                parts[f], row = _level(spec, f, parts[f], z, physical, head, w[:, :4], targets[f], corr)
                levels.append(row)
            del z
        payload = b"".join(parts[:6]) + parent[d.CUT :]
        require(len(payload) == len(blob) and payload[d.CUT :] == blob[d.CUT :], "search crossed F6")
        if arm == "dual":
            dual = payload
        fit.sync(device)
        log = dict(
            parent=spec["parent"],
            input_sha=SHA(parent),
            payload=SHA(payload),
            spec=spec,
            levels=levels,
            seconds=perf_counter() - tick,
            peak_allocated=torch.cuda.max_memory_allocated(device) if cuda else 0,
        )
        check(arm, log, smoke)
        yield arm, payload, log
