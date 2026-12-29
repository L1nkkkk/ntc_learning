"""Per-cell transactions. Lock on the original validation set before the first holdout score."""

from pathlib import Path
import gc
import gzip
import json
import time
from plan3 import (
    CASES,
    REUSE,
    STEPS,
    TARGETS,
    SEEDS,
    NEW,
    DEV,
    MAIN,
    DIAG,
    REFIT,
    PACKAGE,
    fit,
    m,
    c,
    d,
    L,
    prev,
    require,
    SHA,
    signature,
    put,
    read,
    atomic,
    source,
    archives,
    material_hash,
    metrics,
    describe,
    torch,
    code,
    np,
    gpu,
    close_scores,
)
import codec3
import training3 as train
import measures3 as me
import verify3 as audit
import moving3


def frozen(path, doc):
    if path.exists():
        require(signature(read(path)) == signature(doc), "immutable record changed at " + str(path))
    else:
        put(path, doc)


def cache(path, key, make):
    return prev.old.cached(path, signature(key), make)


def checked(path, checksum):
    buf = path.read_bytes()
    require(SHA(buf) == checksum, "cached byte mismatch at " + str(path))
    return buf


def state_from(path, expected):
    with np.load(path / "end.npz", allow_pickle=False) as z:
        ans = z["g"], z["w"]
    require(fit.fingerprint(*ans) == expected, "stored endpoint changed " + str(path))
    return ans


def write_piece(folder, key, data):
    """One bounded compressed record per case, no deployment bytes or machine paths."""
    path = folder / (key + ".json.gz")
    raw = fit.jsonbytes(data)
    if path.exists():
        require(gzip.decompress(path.read_bytes()) == raw, "attempt to replace accepted " + str(path))
    else:
        atomic(path, gzip.compress(raw, compresslevel=4, mtime=0))
    buf = path.read_bytes()
    require(gzip.decompress(buf) == raw and len(buf) < 90 * 1024**2, "record size or compression")
    return SHA(buf)


def load_piece(folder, key, digest):
    return json.loads(gzip.decompress(checked(folder / (key + ".json.gz"), digest)))


def receipt(doc):
    return dict(doc, receipt=signature(doc))


def validate_manifest(folder, kind, parent=None):
    doc = read(folder / "manifest.json")
    r = doc.pop("receipt")
    require(
        signature(doc) == r and doc["kind"] == kind and doc["parent"] == parent and doc["code"] == code(),
        "invalid manifest " + str(folder),
    )
    actual = {f.name for f in folder.iterdir() if f.is_file()}
    require(
        actual == {"manifest.json"} | {k + ".json.gz" for k in doc["parts"]},
        "unexpected or incomplete files",
    )
    return {**doc, "receipt": r}


def finish(folder, kind, parts, parent=None, **extra):
    doc = receipt(dict(kind=kind, code=code(), parts=parts, parent=parent, **extra))
    frozen(folder / "manifest.json", doc)
    return doc


def loc(root, key, total):
    return root / "cases" / key / str(total)


def pair(root, key, winner, total=9000):
    folder = loc(root, key, total)
    return tuple((folder / (tag + ".bin")).read_bytes() for tag in ("fast", winner))


def payloads(q):
    return {arm: z["fp"]["sha"] for arm, z in q["outputs"].items()}


def check_pair(folder, table, winner, total):
    paths = folder / str(total)
    return tuple(checked(paths / (k + ".bin"), table[str(total)][k]) for k in ("fast", winner))


def train_origin(root, arg, key, phys, emit, smoke=False):
    st, meta = train.first(root / "cases" / key / "base", key, phys, arg.source, arg.device, emit, smoke)
    require(meta["P"]["final"] == fit.fingerprint(*st), "initial P fingerprint")
    return st, meta


def export(root, arg, key, total, state, phys, emit, smoke=False, seal=None):
    folder = loc(root, key, total)
    k = [key, total, fit.fingerprint(*state), smoke]
    entry = cache(
        folder / "codec.json",
        k,
        lambda: codec3.build(folder, *state, phys, key, total, arg.device, emit, smoke),
    )
    for arm, obj in entry["outputs"].items():
        f = checked(folder / (arm + ".bin"), obj["fp"]["sha"])
        require(c.fingerprints(f, L) == obj["fp"], "saved layout")
    meta = payloads(entry)

    def score(split):
        require(
            split == "val"
            or (seal and (smoke or signature(read(root / "selection.json")) == signature(seal))),
            "holdout scoring needs frozen selection",
        )
        token = [k, split, meta] if split == "val" else [k, split, meta, signature(seal)]
        return cache(
            folder / (split + ".json"), token, lambda: me.evaluate(folder, entry, phys, split, emit, smoke)
        )

    return entry, score


def ensure_lock(root, dest):
    if not (root / "selection.json").is_file():
        require(
            not any(root.glob("cases/*/*/hold*.json")) and not any(dest.glob("*.json.gz")),
            "holdout evidence exists without original selection lock",
        )


def discover(root, arg, emit):
    ensure_lock(root, PACKAGE / "quality")
    curves = {}
    hashes = {}
    for i, key in enumerate(REUSE, 1):
        name = key.split("-")[0]
        emit(f"discovery {i}/{len(REUSE)} {key} P 2048")
        phys = source(name, arg.assets)
        state, _ = train_origin(root, arg, key, phys, emit)
        b, evaluate = export(root, arg, key, 2048, state, phys, emit)
        hashes[key] = payloads(b)
        curves[key] = evaluate("val")
        del phys, state
    seal = audit.lock(curves, hashes)
    frozen(root / "selection.json", seal)
    emit(f"locked {seal['winner']} discovery_pass={seal['eligible']}")
    return seal


def profile(root, arg, key, phys, seal, emit, smoke=False):
    name = key.split("-")[0]
    case = root / "cases" / key
    state, initial = train_origin(root, arg, key, phys, emit, smoke)
    info = dict(
        key=key,
        physical=material_hash(phys),
        source=archives()[0]["materials"][name]["source"],
        selection=signature(seal),
        training=dict(initial=initial),
        steps={},
    )
    physical = fit.data_device(phys, arg.device)
    for total in STEPS:
        folder = loc(root, key, total)
        if total > 2048:
            state, record = train.extend(
                folder / "float", key, state, physical, arg.device, total, 6, emit, smoke
            )
            info["training"][str(total)] = record
        emit(f"{key}/{total} encoding")
        bank, evaluate = export(root, arg, key, total, state, phys, emit, smoke, seal)
        fast = checked(folder / "fast.bin", bank["parent"]["gt1"])
        diag = cache(
            folder / "stage.json",
            [key, total, SHA(fast), fit.fingerprint(*state)],
            lambda: me.detail_diagnostic(*state, fast, phys, smoke),
        )
        curves = {s: evaluate(s) for s in ("val", "holdA", "holdB")}
        info["steps"][str(total)] = dict(codec=bank, curves=curves, diagnostic=diag)
        gc.collect()
    audit.check_record(key, info, smoke)
    return info


def verify_quality(folder, emit=lambda _: None):
    doc = validate_manifest(folder, "quality")
    require(
        set(doc["parts"]) == set(CASES) and doc["protocol"] == describe(), "missing cells/protocol mismatch"
    )
    spec = doc["spec"]
    require(
        spec["device"] == "cuda"
        and spec["os"] == "Windows"
        and "5060 ti" in spec["gpu"].lower()
        and spec["protocol"] == signature(doc["protocol"])
        and spec["torch"].startswith("2.9.1")
        and spec["cuda"] == "12.8"
        and spec["vram"] > 0,
        "wrong runtime",
    )
    hist = archives()[1]
    require(
        spec["reused"] == {k: hist["runs"][k]["arms"]["P"]["fit"]["final"] for k in REUSE}
        and spec["python"].startswith("3.12.")
        and spec["engine"] == gpu.ENGINE
        and spec["drivers"]
        and all(spec["packages"][k] == v for k, v in hist["spec"]["packages"].items())
        and set(spec["materials"]) == set(TARGETS),
        "platform or original P endpoints",
    )
    val = {}
    hashes = {}
    tables = {}
    seen = {}
    sources = {}
    link = {}
    traces = {}
    for i, key in enumerate(CASES, 1):
        r = load_piece(folder, key, doc["parts"][key])
        require(r["selection"] == signature(doc["freeze"]), "different selection lock")
        per = audit.check_record(key, r)
        name, seed = key.split("-")
        require(
            sources.setdefault(name, r["physical"]) == r["physical"] == spec["materials"][name],
            "physical chain",
        )
        for total in ("4096", "9000"):
            stream = r["training"][total]["streams"]
            require(seen.setdefault((total, seed), stream) == stream, "paired stream drift")
        for k, v in per.items():
            if k[0] != "4096" and k[1] != "val":
                tables.setdefault(k, {})[key] = v
        link[key] = {t: payloads(cell["codec"]) for t, cell in r["steps"].items()}
        traces[key] = r["training"]
        traces[key]["d0"] = {n: z["codec"]["parent"]["d0"] for n, z in r["steps"].items()}
        if key in REUSE:
            val[key] = r["steps"]["2048"]["curves"]["val"]
            hashes[key] = link[key]["2048"]
        if i % 10 == 0:
            emit(f"verifying quality {i}/{len(CASES)}")
    seal = audit.lock(val, hashes)
    require(close_scores(seal, doc["freeze"]), "winner does not match preregistered selector")
    require(close_scores(audit.decision(seal, tables), doc["decision"]), "decision mismatch")
    return doc, link, traces


def quality(root, arg, spec, emit):
    dest = PACKAGE / "quality"
    if not (dest / "manifest.json").exists():
        seal = discover(root, arg, emit)
        parts = {}
        tables = {}
        for i, key in enumerate(CASES, 1):
            emit(f"quality {i}/{len(CASES)} {key}")
            name = key.split("-")[0]
            phys = source(name, arg.assets)
            require(material_hash(phys) == spec["materials"][name], "source changed since check")
            r = profile(root, arg, key, phys, seal, emit)
            parts[key] = write_piece(dest, key, r)
            for total in ("2048", "9000"):
                for split in ("holdA", "holdB"):
                    tables.setdefault((total, split), {})[key] = audit.summaries(
                        r["steps"][total]["curves"][split]
                    )
            del r, phys
            gc.collect()
        decision = audit.decision(seal, tables)
        finish(dest, "quality", parts, protocol=describe(), spec=spec, freeze=seal, decision=decision)
    result = verify_quality(dest, emit)
    require(result[0]["spec"] == spec, "runtime changed")
    emit("VERIFIED quality " + result[0]["receipt"])
    return result


def mobility_case(root, arg, key, phys, parent, emit, smoke=False):
    start, initial = train_origin(root, arg, key, phys, emit, smoke)
    require(initial == parent["initial"], "mobility initial")
    physical = fit.data_device(phys, arg.device)
    answer = dict(key=key, distances={})
    for distance in (6, 2, 1):
        state = start
        records = answer["distances"][str(distance)] = {}
        for total in STEPS[1:]:
            folder = root / "mobility" / key / f"d{distance}" / str(total)
            if distance == 6:
                fitrec = parent[str(total)]
                state = state_from(loc(root, key, total) / "float", fitrec["final"])
            else:
                state, fitrec = train.extend(
                    folder / "float", key, state, physical, arg.device, total, distance, emit, smoke
                )
            exports = cache(
                folder / "deploy.json",
                fitrec["final"],
                lambda: me.mobile_export(folder, state, distance, emit),
            )
            for arm, item in exports.items():
                checked(folder / (arm + ".bin"), item["fp"]["sha"])
            curves = {}
            for split in ("val", "holdA", "holdB"):
                curves[split] = cache(
                    folder / (split + ".json"),
                    [split, signature(exports), fitrec["final"]],
                    lambda: me.mobile_eval(folder, state, exports, distance, phys, split, smoke),
                )
            item = records[str(total)] = dict(fit=fitrec, exports=exports, curves=curves)
            if not smoke:
                item["native"] = {}
                for tag, rec in exports.items():
                    emit(f"{key}/{total} d={distance} {tag} Vulkan moving base")
                    blob = checked(folder / (tag + ".bin"), rec["fp"]["sha"])
                    item["native"][tag] = cache(
                        folder / (tag + "-gpu.json"),
                        [distance, SHA(blob)],
                        lambda: moving3.run(folder / "gpu" / tag, arg.exe, blob, distance),
                    )
    audit.check_mobile(key, answer, parent, smoke)
    if not smoke:
        moving3.verify_cell(answer)
    return answer


def verify_mobility(folder, quality, traces):
    doc = validate_manifest(folder, "mobility", quality["receipt"])
    require(set(doc["parts"]) == set(CASES), "missing mobility cells")
    for key, digest in doc["parts"].items():
        cell = load_piece(folder, key, digest)
        audit.check_mobile(key, cell, traces[key])
        moving3.verify_cell(cell)
    return doc


def mobility(root, arg, quality, traces, emit):
    dest = PACKAGE / "mobility"
    if not (dest / "manifest.json").exists():
        parts = {}
        for i, key in enumerate(CASES, 1):
            emit(f"mobility {i}/{len(CASES)} {key}")
            name = key.split("-")[0]
            phys = source(name, arg.assets)
            require(material_hash(phys) == quality["spec"]["materials"][name], "source changed")
            r = mobility_case(root, arg, key, phys, traces[key], emit)
            parts[key] = write_piece(dest, key, r)
            del phys, r
            gc.collect()
        finish(dest, "mobility", parts, quality["receipt"])
    doc = verify_mobility(dest, quality, traces)
    emit("VERIFIED mobility " + doc["receipt"])
