"""Full-resolution endpoint control, global coverage selection, bits and frozen-head ablations."""

from plan3 import d, m, c, np, L, require, prev, REUSE, archives, MAIN, SHA, atomic
from time import perf_counter as clock
import ispc_texcomp as isp
import pack3
import indices3 as ix
import tail3
import training3 as train


def materialize(g, w, phys, emit, legacy=None, smoke=False):
    """Reproduce GT with the exact old pools. Only F6 changes between D0 and GT.0."""
    uv, ref = prev.pools(phys, smoke)
    old, records = c.variants(g, w, uv["pick"], ref["pick"], False, L)
    fast = old["D0"]
    if legacy:
        for name, buf in old.items():
            require(
                c.fingerprints(buf, L) == d.SOURCES[legacy + "/P"][name], "legacy " + name + " " + legacy
            )
    streams, stats, times = d.families(g, fast, uv, ref, emit, False)
    require(old["D1"][d.CUT : d.END] == streams["3T"], "3T mismatch")
    before = fast[: d.CUT] + streams["GT"] + fast[d.END :]
    after, feedback = d.feedback(g, before)
    for tag, obj in [("GT.0", before), ("GT.1", after)]:
        if legacy:
            prior = archives()[2]["exports"][legacy + "/P"]["payloads"][tag]
            require(c.fingerprints(obj, L) == prior, "legacy " + legacy + " " + tag)
    return after, dict(
        d0=SHA(fast),
        d1=SHA(old["D1"]),
        gt0=SHA(before),
        gt1=SHA(after),
        feedback=feedback,
        times=times,
        gt=stats["GT"],
        unique=records["unique"],
    )


def centers(n):
    for j in range(0, n, 64):
        y, x = np.mgrid[j : min(j + 64, n), :n]
        yield slice(j, j + 64), (np.stack((x, y), -1).reshape(-1, 2) + 0.5) / n


def compensated(g, blob):
    q, w = c.from_payload(blob, L)
    delta, _ = d.projection(g, q, w)
    for f in m.split(g, L)[:6]:
        n = len(f)
        raw = np.empty_like(f, dtype=float)
        for sl, uv in centers(n):
            raw[sl] = f[sl] + m.sample(delta, uv).reshape(-1, n, 4)
        yield raw


def block_bank(src, count):
    """Five really runs only fast + four rotations. Modes 6,7/basic/slow are nine-only."""
    n = len(src)
    require(
        count in (5, 9) and n % 4 == 0 and src.shape == (n, n, 4) and src.dtype == np.uint8, "bank input"
    )

    def pack(a, group):
        settings = isp.BC7EncSettings([i == group for i in range(4)], [4] * 8, True, 0, 0, 64, 3, 4, 4)
        return isp.compress_blocks_bc7(isp.RGBASurface(a.tobytes(), n, n), settings)

    words = [c.compress(src)]
    for slot in range(4):
        perm = [0, 1, 2, 3]
        perm[slot], perm[3] = perm[3], perm[slot]
        buf = pack(src[..., perm], 2)
        z = np.frombuffer(buf, "u1").reshape(-1, 16).copy()
        mode = np.where((z[:, 0] & 31) == 16, 4, 5)
        require(np.all((z[:, 0] & ((1 << (mode + 3)) - 1)) == 1 << mode), "mode/rotation")
        z[:, 0] |= np.asarray(((slot + 1) % 4) << (mode + 1), dtype="u1")
        blob = z.tobytes()
        require(np.array_equal(c.decompress(buf, n)[..., perm], c.decompress(blob, n)), "rotation error")
        words.append(blob)
    if count == 9:
        words.extend(
            [pack(src, 3), pack(src, 1), c.compress(src, "alpha_basic"), c.compress(src, "alpha_slow")]
        )
    return np.frombuffer(b"".join(words), "u1").reshape(count, n * n // 16, 16)


def choose(bank, base, w, x, only=None):
    """Score all texel centers. In timed runs materialize just the requested safe result."""
    n = len(x)
    require(len(bank) in (5, 9) and bank.shape[1:] == (n * n // 16, 16), "coverage")
    require(only is None or only == {5: "five_safe", 9: "nine_safe"}[len(bank)], "timed recipe mismatch")
    anchor = np.empty((n, n, 9), "f4")
    for sl, uv in centers(n):
        anchor[sl] = (m.sample(base, uv) @ w[:, 4:8].T + w[:, 8]).reshape(-1, n, 9)
    y = ix.blocks(anchor)
    target = ix.blocks(m.encode(x))
    normal = np.empty((len(bank), len(y), 16), "f4")
    costs = np.empty((len(bank), len(y)), float)
    for j, b in enumerate(bank):
        z = ix.blocks(c.decompress(b.tobytes(), n))
        for i in range(0, len(y), 4096):
            sl = slice(i, i + 4096)
            out = m.post(((z[sl].astype("f4") - 127.5) / 256) @ w[:, :4].astype("f4").T + y[sl])
            diff = (out - target[sl]) ** 2
            costs[j, sl] = diff.sum((1, 2))
            normal[j, sl] = diff[:, :, 3:6].sum(2)
    threshold = float(np.percentile(normal[0], 95))
    nn = normal.sum(2)
    risk = costs + nn + 4 * np.maximum(normal - threshold, 0).sum(2)
    require(np.isfinite(risk).all(), "invalid candidate errors")
    if only:
        masks = {only: risk.argmin(0)}
    else:
        masks = {}
        if len(bank) == 9:
            three = np.asarray([0, 7, 8])
            masks["three"] = three[costs[three].argmin(0)]
            masks["guard"] = np.where(nn <= nn[0], costs, np.inf).argmin(0)
        for nopt, tag in [(5, "five"), (9, "nine")]:
            if nopt <= len(bank):
                for suf, v in [("", costs), ("_n2", costs + nn), ("_safe", risk)]:
                    masks[tag + suf] = v[:nopt].argmin(0)
    words = {}
    counts = {}
    for label, q in masks.items():
        raw = bank[q, np.arange(len(y))]
        words[label] = raw.tobytes()
        counts[label] = dict(
            n=np.bincount(q, minlength=len(bank)).tolist(),
            changed=int(np.any(raw != bank[0], axis=1).sum()),
        )
    return words, dict(blocks=len(y), tau=threshold, choices=counts)


def layer_job(i, raw, base, head, truth, old, emit):
    t = clock()
    v = raw.clip(-m.LIMIT, m.LIMIT)
    bank = block_bank(c.u8(v), 9)
    require(bank[0].tobytes() == old, "feedback differs at F" + str(i))
    tick = clock()
    code, info = choose(bank, base, head, truth)
    info.update(bank_s=tick - t, score_s=clock() - tick, clip=float(np.mean(v != raw)))
    emit(f"F{i} legal BC7 index sweep")
    start = clock()
    wr = head[:, :4]
    word, gains, change = ix.argmin_idx(code["five_safe"], v * 256 + 127.5, wr.T @ wr)
    info.update(index_s=clock() - start, index_gain_pct=gains, index_change=float(change))
    code["index_all"] = word
    code["index12"] = word if i in (1, 2) else code["five_safe"]
    return code, info


def joined(front, tail):
    require(front[d.CUT : d.END] == tail[d.CUT : d.END], "different anchor")
    return front[: d.END] + tail[d.END : L.chain] + front[L.chain :]


def build(folder, g, w, phys, key, total, device, emit, smoke=False):
    start = clock()
    fast, meta = materialize(g, w, phys, emit, key if key in REUSE and total == 2048 else None, smoke)
    meta["seconds"] = clock() - start
    q, head = c.from_payload(fast, L)
    base = m.split(q, L)[6]
    bank = {"fast": fast}
    levels = []
    details = {}
    costs = {}
    for i, raw in enumerate(compensated(g, fast)):
        a, b = sum(L.sizes[:i]), sum(L.sizes[: i + 1])
        emit(f"F{i} {len(raw)}x{len(raw)} all blocks")
        out, record = layer_job(i, raw, base, head, phys[i], fast[a:b], emit)
        levels.append(record)
        for tag, buf in out.items():
            details.setdefault(tag, []).append(buf)
    for tag, parts in details.items():
        bank[tag] = b"".join(parts) + fast[d.CUT :]
    emit("exact F7-F10 DP and F10 lock")
    t = clock()
    tails, tail = tail3.refine(g, fast, phys, smoke)
    tail["seconds"] = clock() - t
    bank.update(tails)
    bank["joint"] = joined(bank["five_safe"], bank["tail_safe"])
    emit("locked blocks / detail matrix")
    bank["refit"], bank["ridge"], costs["refit"] = train.optimize(
        bank["five_safe"], phys, device, emit, smoke=smoke
    )
    bank["joint_refit"] = joined(bank["refit"], bank["tail_safe"])
    bank["index_refit"], _, costs["index_refit"] = train.optimize(
        bank["index_all"], phys, device, emit, smoke=smoke
    )
    for tag in ("qat", "qat_cover"):
        bank[tag], _, costs[tag] = train.optimize(
            bank["five_safe"], phys, device, emit, qat=True, cover=(tag == "qat_cover"), smoke=smoke
        )
        child = tag + "_refit"
        bank[child], _, costs[child] = train.optimize(bank[tag], phys, device, emit, smoke=smoke)
    require(set(bank) == set(MAIN), "incomplete export matrix")
    snaps = {}
    for tag in MAIN:
        payload = bank[tag]
        require(len(payload) == d.BYTES, "export size")
        verify_relation(tag, payload, fast, bank)
        atomic(folder / (tag + ".bin"), payload)
        snaps[tag] = dict(fp=c.fingerprints(payload, L), package=pack3.assess(payload))
    return dict(
        parent=meta, levels=levels, tail=tail, transforms=costs, outputs=snaps, seconds=clock() - start
    )


def _check_fields(before, after, indices_only):
    """Indices preserve all endpoints. QAT may change endpoints but must keep P bits."""
    a, b = (d.bc.bits_of(x[: d.CUT]) for x in (before, after))
    modes = d.bc.modes(a)
    require(np.array_equal(modes, d.bc.modes(b)), "BC7 mode changed")
    for mode in np.unique(modes):
        start, _, index = d.bc.layout(int(mode))
        keep = index if indices_only else start
        active = modes == mode
        require(np.array_equal(a[active, :keep], b[active, :keep]), "BC7 fixed fields changed")
        p = d.bc.LAYOUT[mode][4]
        if p and not indices_only:
            require(
                np.array_equal(a[active, index - p : index], b[active, index - p : index]),
                "BC7 P bits changed",
            )


def verify_relation(tag, obj, fast, bank):
    head = lambda x: np.frombuffer(x[L.chain :], "<u2").reshape(9, 9)
    require(np.array_equal(head(obj)[:, 4:], head(fast)[:, 4:]), "WB or bias changed")
    if tag.startswith("tail_"):
        require(obj[: d.END] == fast[: d.END], "tail edit crossed F6")
    if tag in ("tail_lock", "tail_safe", "joint", "joint_refit"):
        require(obj[L.chain - 16 : L.chain] == fast[L.chain - 16 : L.chain], "F10 changed")
    if tag not in ("tail_open", "tail_safe", "tail_lock", "joint", "joint_refit"):
        require(obj[d.CUT : L.chain] == fast[d.CUT : L.chain], "coarse levels changed")
    parent = {
        "ridge": "five_safe",
        "refit": "five_safe",
        "index_refit": "index_all",
        "joint_refit": "joint",
        "qat_refit": "qat",
        "qat_cover_refit": "qat_cover",
    }.get(tag)
    if parent is None:
        require(obj[L.chain :] == fast[L.chain :], "head changed")
    else:
        require(obj[: L.chain] == bank[parent][: L.chain], "refit changed texture")
    if tag in ("index_all", "qat", "qat_cover"):
        _check_fields(bank["five_safe"], obj, tag == "index_all")
    if tag == "index12":
        end = sum(L.sizes[:3])
        ref = bank["five_safe"]
        require(obj == ref[: L.sizes[0]] + bank["index_all"][L.sizes[0] : end] + ref[end:], "index12 scope")
    if tag in ("joint", "joint_refit"):
        require(
            obj == joined(bank["refit" if tag == "joint_refit" else "five_safe"], bank["tail_safe"]),
            "joint parent mismatch",
        )
    require(obj[d.CUT : d.END] == fast[d.CUT : d.END], "anchor changed")
