"""Per-pass local transactions. No holdout points or baseline scores during coding."""

from time import perf_counter
import gc
import zstandard as zs
import plan4 as cfg
from plan3 import c, d, m, fit, require, SHA, L, np, pool, atomic, metrics, material_hash
import pipeline3 as flow
import codec3
import indices3
import training3
import measures3 as me
import pack3
import sbr4
import fields4
import search4


def package(blob):
    """Keep all deployment bytes including both SBR gains in both containers."""
    if len(blob) == d.BYTES:
        return pack3.assess(blob)
    require(len(blob) == sbr4.SIZE, "unknown layout")
    raw, head = blob[: L.chain], blob[L.chain :]
    result = {}
    for j, k in enumerate(("original", "group8")):
        start = perf_counter()
        out = bytes([j]) + zs.ZstdCompressor(level=9, threads=0).compress(pack3.make(raw, k) + head)
        mid = perf_counter()
        back = zs.ZstdDecompressor().decompress(out[1:])
        restored = pack3.unmake(back[: -len(head)], k, len(raw)) + back[-len(head) :]
        end = perf_counter()
        require(restored == blob, "package roundtrip")
        result[k] = dict(bytes=len(out), sha=SHA(out), encode_s=mid - start, decode_s=end - mid)
    return result


def fingerprint(blob):
    fp = c.fingerprints(blob, L)
    w = np.frombuffer(blob[L.chain :], "<f2")
    require(np.isfinite(w).all() and len(w) in (81, 83), "invalid head")
    fp["base_head"] = SHA(w[:81].reshape(9, 9)[:, 4:].tobytes())
    fp["affine"] = SHA(w[:81].tobytes())
    fp["gain"] = list(map(float, w[81:]))
    return fp


def file(root, label):
    arm, tag = label.split(".")
    return root / arm / (tag + ".bin")


def load(root, label, expected):
    return flow.checked(file(root, label), expected)


def _bank(g, w, phys, emit, smoke):
    """Use exactly the five_safe and index_all paths from FBR-003, no nine-only encodes."""
    tick = perf_counter()
    raw = sbr4.simple(g, w)
    raw_s = perf_counter() - tick
    start = perf_counter()
    fast, origin = codec3.materialize(g, w, phys, emit, smoke=smoke)
    require(SHA(raw) == origin["d0"], "fast encode differs from D0")
    fast_s = perf_counter() - start
    grid, head = c.from_payload(fast, L)
    base = m.split(grid, L)[6]
    cols = []
    normal = []
    ix = []
    for i, x in enumerate(codec3.compensated(g, fast)):
        emit(f"F{i} full five_safe and frozen-endpoint index control")
        start = perf_counter()
        y = x.clip(-m.LIMIT, m.LIMIT)
        bank = codec3.block_bank(c.u8(y), 5)
        k = sum(L.sizes[:i])
        require(bank[0].tobytes() == fast[k : k + L.sizes[i]], "FBR-003 feedback mismatch")
        picked, log = codec3.choose(bank, base, head, phys[i], only="five_safe")
        log["bank_s"] = perf_counter() - start
        normal.append(picked["five_safe"])
        start = perf_counter()
        wr = head[:, :4]
        word, gains, rate = indices3.argmin_idx(normal[-1], y * 256 + 127.5, wr.T @ wr)
        log.update(index_s=perf_counter() - start, gain=gains, rate=float(rate))
        ix.append(word)
        cols.append(log)
    safe = b"".join(normal) + fast[d.CUT :]
    index = b"".join(ix) + fast[d.CUT :]
    codec3._check_fields(safe, index, True)
    require(len(safe) == len(index) == d.BYTES, "export length")
    return dict(raw=raw, fast=fast, five_safe=safe, index_all=index), dict(
        raw_s=raw_s, fast_s=fast_s, origin=origin, levels=cols
    )


def _transforms(arm):
    result = ["index_refit", "dual_adj_refit"]
    if arm == "float":
        result += [
            "qat",
            "qat_cover",
            "refit",
            *fields4.FIELDS,
            *(x + "_refit" for x in cfg.FIELD_REFIT),
        ]
    return result


def _search(arm):
    return search4.SEARCH if arm == "float" else ("dual", "dual_adj")


def _diagnostic(g, w, phys, split, smoke, get):
    pts = cfg.eval_uv("diagnostic", smoke)
    truth = me.reference(phys, pts)

    def score(grid, head):
        if split:
            pred = sbr4.values(sbr4.features(grid, head, pts), head[:, 8], sbr4.TRAIN_GAIN)
        else:
            pred = c.endpoints(grid, head, pts, L)
        return me.rows(pred, truth)

    half = w.astype("<f2").astype(float)
    rows = dict(
        float=score(g, w), half=score(g, half), u8=score((c.u8(g).astype(float) - 127.5) / 256, half)
    )
    for tag in ("mode6", "raw"):
        obj = get(tag)
        rows[tag] = me.rows(sbr4.endpoints(obj, pts), truth) if split else d.evaluate(obj, pts, truth)
    return rows


def branch(root, key, phys, device, emit, arm, smoke=False, *, engine="eager"):
    """Return one complete train/export record; every reusable operation binds its input digest."""
    folder = root / arm
    state, history = cfg.timeplan.train(folder, key, phys, device, emit, arm, smoke, engine=engine)
    g, w = state
    token = [cfg.code(), key, arm, smoke, history["seal"]]
    split = arm in cfg.timeplan.SBR_TIMING
    records = {}
    logs = {}

    def save(tag, blob):
        require(
            tag in cfg.BRANCHES[arm] and len(blob) == (sbr4.SIZE if split else d.BYTES), "deployment"
        )
        fp = fingerprint(blob)
        path = folder / (tag + ".bin")
        if path.exists():
            flow.checked(path, fp["sha"])
        else:
            atomic(path, blob)
        return dict(fp=fp, package=package(blob))

    def get(tag):
        return flow.checked(folder / (tag + ".bin"), records[tag]["fp"]["sha"])

    def base():
        start = perf_counter()
        if split:
            bundle, log = sbr4.build(g, w, phys, emit, smoke)
        else:
            bundle, log = _bank(g, w, phys, emit, smoke)
        # Evaluate the exact training codec at the final weights, including
        # in controls. Separate this from the multi-mode export mismatch.
        fit.sync(device)
        t = perf_counter()
        proxy, fields = cfg.timeplan._mode6(m.tensor(g, device), cfg.timeplan._maps(device))
        payload = cfg.timeplan._pack(fields)
        decoded = cfg.timeplan._decode(payload)
        require(np.array_equal(proxy.cpu().numpy() * 256 + 127.5, decoded), "terminal mode6 mismatch")
        bundle["mode6"] = payload + bundle["raw"][L.chain :]
        log["mode6"] = dict(
            sha=SHA(bundle["mode6"]), seconds=perf_counter() - t, rgba=SHA(decoded.tobytes())
        )
        log["export_s"] = perf_counter() - start
        return dict(log=log, outputs={tag: save(tag, blob) for tag, blob in bundle.items()})

    bank = flow.cache(folder / "bank.json", token, base)
    records.update(bank["outputs"])
    logs["bank"] = bank["log"]
    if not split:
        safe = get("five_safe")

        def sweep():
            outputs = {}
            for tag, result, info in search4.run(
                safe, g, phys, device, emit, smoke=smoke, combo_only=arm != "float"
            ):
                require(tag not in outputs, "duplicate sweep output")
                if tag != "dual":
                    parent = (
                        safe
                        if tag != "dual_adj"
                        else flow.checked(folder / "dual.bin", outputs["dual"]["output"]["fp"]["sha"])
                    )
                    codec3._check_fields(parent, result, tag != "same_mode")
                outputs[tag] = dict(output=save(tag, result), log=info)
            return outputs

        sweep_res = flow.cache(folder / "sweep.json", [token, SHA(safe)], sweep)
        require(set(sweep_res) == set(_search(arm)), "missing search arms")
        for tag, row in sweep_res.items():
            records[tag] = row["output"]
            logs[tag] = row["log"]
        for tag in _transforms(arm):
            parent = cfg.FIXED_REL.get(tag, "five_safe")
            before = get(parent)

            def make():
                emit(f"{key}/{arm} {tag} from {parent}")
                if tag in fields4.FIELDS:
                    buf, rec = fields4.optimize(before, phys, device, emit, tag, smoke)
                else:
                    buf, _, rec = training3.optimize(
                        before,
                        phys,
                        device,
                        emit,
                        qat=tag in ("qat", "qat_cover"),
                        smoke=smoke,
                        cover=tag == "qat_cover",
                    )
                require(buf[d.CUT : L.chain] == before[d.CUT : L.chain], "unexpected tail edit")
                if tag in cfg.FIXED_REL:
                    require(buf[: L.chain] == before[: L.chain], "refit changed texture")
                else:
                    codec3._check_fields(before, buf, tag in ("f3_ste", "f3_softmax", "f0_index"))
                return dict(output=save(tag, buf), log=rec, input=SHA(before))

            row = flow.cache(folder / (tag + ".json"), [token, tag, SHA(before)], make)
            require(row["input"] == SHA(before), "wrong input")
            logs[tag] = row["log"]
            records[tag] = row["output"]
    require(set(records) == set(cfg.BRANCHES[arm]), "branch incomplete")
    for tag, row in records.items():
        require(fingerprint(get(tag)) == row["fp"], "changed payload")
    diag = flow.cache(folder / "stages.json", token, lambda: _diagnostic(g, w, phys, split, smoke, get))
    return dict(fit=history, outputs=records, logs=logs, diagnostic=diag)


def output_table(record):
    return {a + "." + t: row["fp"] for a, r in record.items() for t, row in r["outputs"].items()}


def score(root, key, phys, record, split, freeze, emit, smoke=False):
    require(
        (split == "val" and freeze is None) or (split in ("holdA", "holdB") and freeze),
        "seal required before holdout",
    )
    uv = cfg.eval_uv(split, smoke)
    target = me.reference(phys, uv)
    results = {}
    for arm, row in record.items():
        folder = root / arm
        table = {t: z["fp"]["sha"] for t, z in row["outputs"].items()}

        def batch():
            emit(f"{key} {arm} {split} {len(table)} x 81 LOD")
            out = {}
            for tag, sha in table.items():
                obj = flow.checked(folder / (tag + ".bin"), sha)
                if arm in cfg.timeplan.SBR_TIMING:
                    out[tag] = me.rows(sbr4.endpoints(obj, uv), target)
                else:
                    out[tag] = d.evaluate(obj, uv, target)
                metrics.summarize(out[tag])
            return out

        rows = flow.cache(
            folder / (split + ".json"), [key, arm, table, split, freeze, cfg.code(), smoke], batch
        )
        require(rows.keys() == table.keys(), "changed score combinations")
        results.update({arm + "." + tag: r for tag, r in rows.items()})
    return results
