"""One independent physical reference for float, fixed and moving bases. No training imports from data."""

from plan3 import m, np, d, c, require, L, metrics, pool, MOBILE, atomic, SHA
from time import perf_counter as clock
import codec3


def endpoints(g, w, uv, distance=6):
    require(distance in (1, 2, 6), "distance")
    f = np.stack([m.sample(q, uv) for q in m.split(g, L)])
    coarse = f[6:] @ w[:, 4:8].T + w[:, 8]
    x = f[:6] @ w[:, :4].T
    y = f[np.minimum(6, np.arange(6) + distance)] @ w[:, 4:8].T + w[:, 8]
    return np.concatenate((x + y, coarse))


def rows(endpoint, gt):
    require(len(endpoint) == 11 and len(gt) == 81, "score protocol")
    r = []
    for i, t in enumerate(gt):
        a, u = divmod(i, 8)
        y = m.post((1 - u / 8) * endpoint[a] + u / 8 * endpoint[min(a + 1, 10)])
        e = (y - t) ** 2
        mse = float(e.mean())
        cos = 4 * np.sum((y[:, 3:6] - 0.5) * (t[:, 3:6] - 0.5), 1)
        r.append(
            [
                float(-10 * np.log10(max(mse, 1.0e-12))),
                mse,
                float(np.percentile(np.degrees(np.arccos(cos.clip(-1, 1))), 95)),
                *[float(np.sqrt(e[:, j].mean())) for j in (6, slice(0, 3), 7, 8)],
            ]
        )
    metrics.summarize(r)
    return r


def reference(phys, uv):
    return d.target_table(c.reference(phys, uv))


def detail_diagnostic(g, w, fast, phys, smoke=False):
    uv = pool("diagnostic", smoke)
    gt = reference(phys, uv)
    q, head = c.from_payload(fast, L)
    ep = c.endpoints(q, head, uv, L)
    stages = {k: ep.copy() for k in ("center", "clip", "u8")}
    for i, x in enumerate(codec3.compensated(g, fast)):
        z = np.clip(x, -m.LIMIT, m.LIMIT)
        for k, y in [("center", x), ("clip", z), ("u8", (c.u8(z).astype(float) - 127.5) / 256)]:
            stages[k][i] = ep[6] + m.sample(y, uv) @ head[:, :4].T
    result = {k: rows(v, gt) for k, v in stages.items()}
    result.update(float=rows(c.endpoints(g, w, uv, L), gt), fast=rows(ep, gt))
    return result


def evaluate(folder, record, phys, split, emit, smoke=False):
    uv = pool(split, smoke)
    target = reference(phys, uv)
    out = {}
    for label, rec in record["outputs"].items():
        payload = (folder / (label + ".bin")).read_bytes()
        require(SHA(payload) == rec["fp"]["sha"], "score input changed " + label)
        out[label] = d.evaluate(payload, uv, target)
        metrics.summarize(out[label])
    emit(f"{split} {len(out)} payloads x 81 LOD")
    return out


def transform(g, w, distance, alpha):
    """Feedback in reverse topological order. The propagated delta includes new BC7 error."""
    require(alpha in (0, 0.5, 1) and distance in (1, 2, 6), "cascade options")
    h = w.astype("<f2")
    wr = h[:, :4].astype(float)
    wb = h[:, 4:8].astype(float)
    inv = np.linalg.pinv(wr, rcond=1e-8).T
    raw = m.split(g, L)
    delta = {}
    words = {}
    log = {}
    for i in range(10, -1, -1):
        n = L.dims[i]
        x = raw[i].astype(float)
        if i < 6 and alpha:
            parent = min(i + distance, 6)
            corr = -alpha * ((delta[parent] @ wb.T) @ inv)
            for s, u in codec3.centers(n):
                x[s] += m.sample(corr, u).reshape(-1, n, 4)
        z = x.clip(-m.LIMIT, m.LIMIT)
        # Same float32 starting conversion as c.variants for an untouched mip.
        words[i] = c.compress(c.u8(raw[i] if i >= 6 or not alpha else z))
        delta[i] = (c.decompress(words[i], n).astype(float) - 127.5) / 256 - raw[i]
        log[str(i)] = dict(
            clip=float((z != x).mean()),
            rms=float(np.sqrt(np.mean(delta[i] ** 2))),
            shift=float(np.sqrt(np.mean((x - raw[i]) ** 2))),
        )
    return b"".join(words[i] for i in range(11)) + h.tobytes(), log


def mobile_export(folder, state, distance, emit):
    g, w = state
    out = {}
    for tag, alpha in zip(MOBILE[1:], (0, 0.5, 1)):
        tick = clock()
        obj, log = transform(g, w, distance, alpha)
        require(len(obj) == d.BYTES, "mobile length")
        if not alpha:
            base = obj
        require(obj[d.CUT :] == base[d.CUT :], "mobile feedback changed tail")
        atomic(folder / (tag + ".bin"), obj)
        out[tag] = dict(fp=c.fingerprints(obj, L), diagnostic=log, seconds=clock() - tick)
        emit(f"d={distance} alpha={alpha} encoded")
    return out


def mobile_eval(folder, state, info, distance, phys, split, smoke=False):
    uv = pool(split, smoke)
    truth = reference(phys, uv)
    result = {"float": rows(endpoints(*state, uv, distance), truth)}
    for tag, rec in info.items():
        data = (folder / (tag + ".bin")).read_bytes()
        require(SHA(data) == rec["fp"]["sha"], "mobile payload")
        q, w = c.from_payload(data, L)
        result[tag] = rows(endpoints(q, w, uv, distance), truth)
    return result


TIMING_ORDERS = ((1, 5, 9), (5, 9, 1), (9, 1, 5))
TIMING_ARM = {1: "fast", 5: "five_safe", 9: "nine_safe"}


def _encode_details(g, blob, base, w, phys, count):
    """One complete compensation and encode pass. Exactly one output per level."""
    code = []
    for i, x in enumerate(codec3.compensated(g, blob)):
        src = c.u8(x.clip(-m.LIMIT, m.LIMIT))
        if count == 1:
            code.append(c.compress(src))
        else:
            bank = codec3.block_bank(src, count)
            tag = TIMING_ARM[count]
            words, _ = codec3.choose(bank, base, w, phys[i], only=tag)
            code.append(words[tag])
    return b"".join(code) + blob[d.CUT :]


def time_encoders(g, blob, phys, fps, emit, smoke=False):
    """Rotate 1/5/9 in a Latin square. Include final BC7 readback for all three."""
    q, w = c.from_payload(blob, L)
    base = m.split(q, L)[6]
    records = []
    require(SHA(blob) == fps["fast"]["fp"]["sha"], "timing parent mismatch")
    for sequence in (TIMING_ORDERS[:1] if smoke else TIMING_ORDERS):
        for n in sequence:
            tic = clock()
            data = _encode_details(g, blob, base, w, phys, n)
            c.from_payload(data, L)
            elapsed = clock() - tic
            digest = SHA(data)
            require(n != 1 or data == blob, "fast re-encode changed bytes")
            require(digest == fps[TIMING_ARM[n]]["fp"]["sha"], "timing bytes mismatch")
            records.append(dict(count=n, seconds=elapsed, sha=digest))
            emit(f"candidate timing {n} {elapsed:.3f}s")
    return records
