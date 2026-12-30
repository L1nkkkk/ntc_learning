"""Resumable 63-cell queue. Write once, bind parents, recompute decisions from raw arrays."""

import gc
import gzip
import time
import plan4 as cfg
import tune4
from plan3 import (
    L,
    d,
    SHA,
    signature,
    read,
    require,
    put,
    fit,
    atomic,
    material_hash,
    TARGETS,
    source,
    close_scores,
    CASES,
    gpu,
    prev,
)
from pipeline3 import frozen, cache, checked, write_piece, load_piece, receipt
import exports4 as ex
import verify4 as audit

PACKAGE = cfg.PACKAGE


def finish(folder, kind, parts, parent=None, **extra):
    doc = receipt(dict(kind=kind, code=cfg.code(), parts=parts, parent=parent, **extra))
    frozen(folder / "manifest.json", doc)
    return doc


def validate_manifest(folder, kind, parent=None):
    doc = read(folder / "manifest.json")
    r = doc.pop("receipt")
    require(
        signature(doc) == r
        and doc["kind"] == kind
        and doc["parent"] == parent
        and doc["code"] == cfg.code(),
        "manifest identity " + str(folder),
    )
    require(
        {x.name for x in folder.iterdir()}
        == {"manifest.json", *(k + ".json.gz" for k in doc["parts"])},
        "missing or unexpected files in " + str(folder),
    )
    return {**doc, "receipt": r}


def get_case(root, key):
    return root / "cases" / key


def get_pair(root, key, link, winner):
    return tuple(ex.load(get_case(root, key), tag, link[key][tag]) for tag in (cfg.BASELINE, winner))


def local_branch(root, key, phys, device, arm, emit, smoke=False, *, engine="eager"):
    # A completed branch is immutable, but the validator still opens and fingerprints its files.
    folder = get_case(root, key)
    result = ex.branch(folder, key, phys, device, emit, arm, smoke, engine=engine)
    return result


def run_case(root, key, phys, device, emit, seal=None, smoke=False, *, engine="eager"):
    folder = get_case(root, key)
    branches = {}
    for i, arm in enumerate(cfg.TRAIN, 1):
        emit(f"{key} {i}/{len(cfg.TRAIN)} {arm}")
        branches[arm] = local_branch(root, key, phys, device, arm, emit, smoke, engine=engine)
        gc.collect()
    material = material_hash(phys)
    audit.branches(key, branches, material, smoke)
    fps = ex.output_table(branches)
    curves = {"val": ex.score(folder, key, phys, branches, "val", None, emit, smoke)}
    discovery = audit.curves(curves["val"], fps)
    if seal is None:
        return discovery, dict(payloads=signature(fps), val=signature(curves["val"]))
    require(smoke or read(root / "lock.json") == seal, "missing or changed validation lock")
    for split in ("holdA", "holdB"):
        curves[split] = ex.score(folder, key, phys, branches, split, signature(seal), emit, smoke)
    return dict(
        key=key,
        physical=material,
        training=branches,
        curves=curves,
        selection=signature(seal),
        historical=audit.check_history(key, branches) if not smoke else None,
    )


def lock(root, dest, arg, spec, emit):
    path = root / "lock.json"
    if not path.exists():
        require(
            not any(root.glob("cases/*/*/hold*.json")) and not any(dest.glob("*.json.gz")),
            "cannot reconstruct selection after holdout",
        )
    summaries = {}
    bindings = {}
    for i, key in enumerate(cfg.p.REUSE, 1):
        emit(f"validation only {i}/{len(cfg.p.REUSE)} {key}")
        name = key.split("-")[0]
        phys = source(name, arg.assets)
        require(material_hash(phys) == spec["materials"][name], "discovery source")
        summaries[key], bindings[key] = run_case(
            root, key, phys, arg.device, emit, engine=spec["acceleration"]["selected"]
        )
        del phys
        gc.collect()
    seal = audit.select(summaries, bindings)
    frozen(path, seal)
    emit(f"selection locked {seal['winner']} eligible {seal['eligible']}")
    return seal


def check_case(key, info, spec, seal, smoke=False):
    require(
        info["key"] == key
        and info["physical"] == spec["materials"][key.split("-")[0]]
        and info["selection"] == signature(seal),
        "source or lock mismatch",
    )
    branches = info["training"]
    audit.branches(key, branches, info["physical"], smoke)
    require(
        all(r["fit"]["engine"] == spec["acceleration"]["selected"] for r in branches.values()),
        "model trained with unapproved engine",
    )
    if not smoke:
        require(info["historical"] == audit.check_history(key, branches), "different FBR-003 endpoint")
        for r in branches.values():
            dev = r["fit"]["runtime"]
            require(
                dev == [spec["torch"], spec["cuda"], spec["packages"]["numpy"], "cuda", spec["gpu"]],
                "unexpected runtime in training log",
            )
    fps = ex.output_table(branches)
    require(set(info["curves"]) == {"val", "holdA", "holdB"}, "missing UV split")
    return {k: audit.curves(v, fps) for k, v in info["curves"].items()}, fps


def hardware(spec):
    old = cfg.upstream()["spec"]
    require(
        spec["device"] == "cuda"
        and spec["os"] == "Windows"
        and "5060 ti" in spec["gpu"].lower()
        and spec["packages"] == old["packages"]
        and spec["torch"].startswith("2.9.1")
        and spec["cuda"] == "12.8"
        and spec["vram"] > 0
        and spec["drivers"]
        and spec["python"].startswith("3.12.")
        and spec["engine"] == gpu.ENGINE
        and spec["materials"] == old["materials"]
        and spec["protocol"] == signature(cfg.protocol()),
        "unknown platform, sources or schedule",
    )


def runtime(spec):
    hardware(spec)
    require("acceleration" in spec, "missing accelerator selection")
    tune4.verify(spec["acceleration"], {k: v for k, v in spec.items() if k != "acceleration"})


def inspect(parts, seal, spec, folder, emit):
    require(set(parts) == set(CASES), "incomplete 21×3 population")
    tables = {"holdA": {}, "holdB": {}}
    val = {}
    bindings = {}
    link = {}
    history = {}
    for i, key in enumerate(CASES, 1):
        if i % 8 == 0:
            emit(f"archive check {i}/{len(CASES)}")
        x = load_piece(folder, key, parts[key])
        q, fps = check_case(key, x, spec, seal)
        link[key] = {k: v["sha"] for k, v in fps.items()}
        history[key] = x["historical"]
        if key in cfg.p.REUSE:
            val[key] = q["val"]
            bindings[key] = dict(payloads=signature(fps), val=signature(x["curves"]["val"]))
        for s in tables:
            tables[s][key] = q[s]
        del x
    require(close_scores(seal, audit.select(val, bindings)), "changed selection after lock")
    outcome = audit.decide(seal, tables)
    outcome["historical_matches"] = dict(
        total=len(history),
        float_fit=sum(r["fit"] for r in history.values()),
        payloads={k: sum(r["payloads"][k] for r in history.values()) for k in cfg.HISTORY},
    )
    return link, outcome, audit.effects(tables)


def verify_quality(folder, emit=lambda x: None):
    q = validate_manifest(folder, "quality")
    require(q["protocol"] == cfg.protocol(), "protocol drift")
    runtime(q["spec"])
    link, decision, effects = inspect(q["parts"], q["freeze"], q["spec"], folder, emit)
    require(
        close_scores(q["decision"], decision) and close_scores(q["effects"], effects),
        "changed effect estimates",
    )
    return q, link


def quality(root, arg, spec, emit):
    dest = PACKAGE / "quality"
    if (dest / "manifest.json").is_file():
        q, link = verify_quality(dest, emit)
        require(q["spec"] == spec, "new session")
        return q, link
    runtime(spec)
    seal = lock(root, dest, arg, spec, emit)
    parts = {}
    for i, key in enumerate(CASES, 1):
        start = time.monotonic()
        emit(f"quality {i}/{len(CASES)} {key}")
        name = key.split("-")[0]
        phys = source(name, arg.assets)
        require(material_hash(phys) == spec["materials"][name], "source changed")
        r = run_case(root, key, phys, arg.device, emit, seal, engine=spec["acceleration"]["selected"])
        check_case(key, r, spec, seal)
        parts[key] = write_piece(dest, key, r)
        emit(f"quality {i}/{len(CASES)} {key} sealed, current pass {time.monotonic()-start:.1f}s")
        del r, phys
        gc.collect()
    link, decision, effects = inspect(parts, seal, spec, dest, emit)
    q = finish(
        dest,
        "quality",
        parts,
        spec=spec,
        protocol=cfg.protocol(),
        freeze=seal,
        decision=decision,
        effects=effects,
    )
    validate_manifest(dest, "quality")
    emit("VERIFIED quality " + q["receipt"])
    return q, link
