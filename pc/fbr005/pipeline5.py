"""Resumable FBR-005 paired runs. Models and raw sources always stay local."""
from pathlib import Path
from time import perf_counter
import gc
import math
import statistics

from common5 import (
    ARMS, HERE, L, SHA, SEED, c, np, p, atomic, put, read, require, signature,
)
from pipeline3 import checked, frozen, load_piece, receipt, write_piece
import learn5
import deploy5
import score5 as sc

PACKAGE = HERE / "data"
QUALITY = PACKAGE / "quality"
BENCH = PACKAGE / "benchmark"
SCREENS = PACKAGE / "screens"


def bind(path, data):
    """Identity is committed before computation so an interruption can't cross protocols."""
    frozen(path, data)
    return signature(data)


def verify_platform(spec):
    ref = sc.history()
    require(spec["os"] == "Windows" and "5060 ti" in spec["gpu"].lower()
            and spec["device"] == "cuda" and spec["drivers"] and spec["vram"] > 0,
            "formal runs need the Windows RTX 5060 Ti")
    require(spec["protocol"] == signature(sc.protocol()) and spec["materials"] == ref["materials"],
            "protocol or physical chain does not match")
    require(spec["packages"] == ref["packages"] and spec["cuda"] == ref["cuda"]
            and spec["python"].split(".")[:2] == ["3", "12"], "use the FBR-004 Python environment")
    q = spec["acceleration"]
    require(q["engine"] in ("eager", "graph"), "unknown engine")
    if "fallback" in q:
        require(q["engine"] == "eager" and q["fallback"] != 0, "bad fallback")
    else:
        require(q["exact_steps"] == 4 and q["window_steps"] == 32 and set(q["pairs"]) == set(ARMS),
                "graph qualification")
        for rows in q["pairs"].values():
            require(len(rows) == 3 and all(set(v) == {"eager", "graph"} and
                    all(math.isfinite(t) and t > 0 for t in v.values()) for v in rows), "pilot timing")
        def cost(i, method):
            return sum(q["pairs"][arm][i][method] for arm in ARMS)
        ratio = statistics.median(cost(i, "eager") / cost(i, "graph") for i in range(3))
        require(math.isclose(ratio, q["ratio"]) and (q["engine"] == "graph") == (ratio > 1),
                "qualification choice")


def _check_arm(row, arm, spec, name, smoke):
    fit, enc = row["training"], row["deployment"]
    learn5.verify_log(fit, arm, smoke)
    deploy5.verify_log(enc, arm, smoke)
    require(fit["source"] == spec["materials"][name] and fit["engine"] == spec["acceleration"]["engine"],
            "training inputs")
    if not smoke:
        require(fit["runtime"] == [spec["packages"]["torch"], spec["cuda"], spec["packages"]["numpy"],
                                   "cuda", spec["gpu"]], "training runtime")
    require(row["arm"] == arm and row["parent"] == fit["final"], "deployment parent")
    require(math.isfinite(row["eval_s"]) and row["eval_s"] >= 0, "evaluation time")
    sc.verify_curves(arm, row["curves"])
    return enc["outputs"]["refit"]["sha"]


def check_case(row, spec, name, smoke=False):
    require(row["name"] == name and row["smoke"] is smoke and row["session"] == signature(spec)
            and row["seed"] == SEED and set(row["arms"]) == set(ARMS), "case identity")
    expected_order = sc.order(list(p.TARGETS).index(name))
    require(row["order"] == list(expected_order), "paired order")
    pair = row["arms"]
    require(pair["pure"]["training"]["uv"] == pair["ramp05"]["training"]["uv"], "unpaired UV stream")
    return {a: _check_arm(pair[a], a, spec, name, smoke) for a in ARMS}


def _local_blobs(folder, record):
    blobs = {}
    for tag, fp in record["outputs"].items():
        payload = checked(folder / (tag + ".bin"), fp["sha"])
        require(fp == c.fingerprints(payload, L), f"bad {tag} chain")
        blobs[tag] = payload
    return blobs


def case(root, spec, name, phys, device, smoke, emit):
    require(p.material_hash(phys) == spec["materials"][name], "material fingerprint " + name)
    folder = root / "cases" / name
    session = signature(spec)
    bind(folder / "identity.json", dict(session=session, name=name, smoke=smoke))
    order = sc.order(list(p.TARGETS).index(name))
    item = dict(name=name, session=session, smoke=smoke, order=list(order), seed=SEED, arms={})
    for arm in order:
        loc = folder / arm
        emit(f"{name} {arm} begin")
        engine = spec["acceleration"]["engine"]
        grid, head, fit = learn5.train(loc, arm, phys, device, engine, smoke, emit)
        export = loc / "export.json"
        if not export.is_file():
            blobs, log = deploy5.deploy(arm, grid, head, phys, device, smoke, emit)
            for tag, blob in blobs.items():
                atomic(loc / (tag + ".bin"), blob)
            put(export, receipt(dict(parent=fit["final"], record=log)))
        info = read(export)
        require(info.pop("receipt") == signature(info) and info["parent"] == fit["final"],
                "export checksum / parent")
        log = info["record"]
        deploy5.verify_log(log, arm, smoke)
        blobs = _local_blobs(loc, log)
        score = loc / "scores.json"
        if not score.exists():
            start = perf_counter()
            values = sc.curves(phys, arm, grid, head, blobs, smoke, emit)
            put(score, receipt(dict(deployment=signature(info), curves=values, seconds=perf_counter()-start)))
        res = read(score)
        require(res.pop("receipt") == signature(res) and res["deployment"] == signature(info),
                "score checksum / parent")
        item["arms"][arm] = dict(arm=arm, training=fit, deployment=log, parent=fit["final"],
                                 curves=res["curves"], eval_s=res["seconds"])
        emit(f"{name} {arm} done, train loop {fit['seconds']:.1f}s, BC7 {log['seconds']:.1f}s, "
             f"evaluation {res['seconds']:.1f}s")
        del grid, head, blobs
        gc.collect()
    check_case(item, spec, name, smoke)
    return item


def models(root, links):
    """Only the pre-specified, finalized branch goes into both timed and image passes."""
    return {name: {a: checked(root / "cases" / name / a / "refit.bin", fp)
                   for a, fp in pair.items()} for name, pair in links.items()}


def quality(root, spec, assets, emit):
    verify_platform(spec)
    parts, records = {}, {}
    costs = []
    for i, name in enumerate(p.TARGETS, 1):
        path = QUALITY / (name + ".json.gz")
        emit(f"pair {i}/21 {name}, {2*(i-1)}/42 models archived")
        if path.is_file():
            parts[name] = SHA(path.read_bytes())
            row = load_piece(QUALITY, name, parts[name])
            links = check_case(row, spec, name)
            models(root, {name: links})
            emit(f"{name} verified existing pair; no training")
        else:
            t0 = perf_counter()
            fresh = not (root / "cases" / name).exists()
            phys = p.source(name, assets)
            row = case(root, spec, name, phys, "cuda", False, emit)
            del phys
            parts[name] = write_piece(QUALITY, name, row)
            elapsed = perf_counter() - t0
            if fresh:
                costs.append(elapsed)
            if costs:
                eta = sum(costs) / len(costs) * (len(p.TARGETS) - i) / 60
                emit(f"{2*i}/42 complete, last pair {elapsed:.1f}s, remaining quality ~{eta:.1f} min "
                     "(excludes Vulkan and scene replays)")
        records[name] = row
    doc = receipt(dict(phase="quality", protocol=sc.protocol(), spec=spec, parts=parts,
                       paired=sc.paired(records)))
    frozen(QUALITY / "manifest.json", doc)
    return verify_quality(emit)


def _sealed(folder, phase):
    doc = read(folder / "manifest.json")
    r = doc.pop("receipt")
    require(r == signature(doc) and doc["phase"] == phase, "invalid " + phase + " receipt")
    require({x.name for x in folder.iterdir()} == {"manifest.json", *(k + ".json.gz" for k in doc["parts"])},
            "unexpected or missing " + phase + " records")
    return dict(doc, receipt=r)


def verify_quality(emit=print):
    q = _sealed(QUALITY, "quality")
    require(q["protocol"] == sc.protocol() and set(q["parts"]) == set(p.TARGETS), "missing cases / wrong code")
    spec = q["spec"]
    verify_platform(spec)
    records, links = {}, {}
    for name in p.TARGETS:
        row = load_piece(QUALITY, name, q["parts"][name])
        links[name] = check_case(row, spec, name)
        records[name] = row
    require(p.close_scores(sc.paired(records), q["paired"]), "paired summary")
    emit("VERIFIED quality 21 pairs / 42 fits; " + q["receipt"])
    return q, links


def native(root, q, links, arg, exe, emit):
    import native5
    blobs = models(root, links)
    # Cache completed captures locally before copying them to the archive.
    folder = root / "native" / sc.native_code()[:16]
    seal = folder / "capture.json"
    if not seal.exists():
        log, files = native5.run(folder, blobs, arg.assets, exe, arg.models28, arg.fbr4, False, emit)
        links_to_files = {k: str(Path(v).resolve()) for k, v in files.items()}
        put(seal, receipt(dict(parent=q["receipt"], code=sc.native_code(), log=log, files=links_to_files)))
    capture = read(seal)
    require(capture.pop("receipt") == signature(capture) and capture["parent"] == q["receipt"]
            and capture["code"] == sc.native_code(),
            "native cache / parent")
    fps = native5.verify_log(capture["log"], links, False)
    require(fps and set(capture["files"]) == set(fps), "scene file set")
    for name, digest in fps.items():
        require(Path(name).name == name and name.endswith(".png"), "screenshot name")
        buf = checked(Path(capture["files"][name]), digest)
        if (SCREENS / name).exists():
            checked(SCREENS / name, digest)
        else:
            atomic(SCREENS / name, buf)
    part = write_piece(BENCH, "native", capture["log"])
    frozen(BENCH / "manifest.json", receipt(dict(
        phase="benchmark", code=sc.native_code(), parent=q["receipt"], parts={"native": part}, images=fps)))
    verify_native(q, links, emit)


def verify_native(q, links, emit=print):
    import native5
    from PIL import Image
    b = _sealed(BENCH, "benchmark")
    require(b["code"] == sc.native_code() and b["parent"] == q["receipt"] and set(b["parts"]) == {"native"}, "wrong benchmark parent")
    row = load_piece(BENCH, "native", b["parts"]["native"])
    fps = native5.verify_log(row, links, False)
    require(fps and fps == b["images"] and set(fps) == {x.name for x in SCREENS.iterdir()}, "screenshots")
    for name, sha in fps.items():
        path = SCREENS / name
        checked(path, sha)
        with Image.open(path) as im:
            require(im.format == "PNG", "image format")
            im.verify()
    require({x.name for x in PACKAGE.iterdir()} == {"quality", "benchmark", "screens"}, "archive layout")
    emit(f"VERIFIED native {len(fps)} scene captures; " + b["receipt"])
