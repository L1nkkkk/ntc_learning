"""Godot verification, GGX/temporal probes and the historical eight-way Sponza queue."""

import gc
import plan4 as cfg
from plan3 import (
    require,
    material_hash,
    source,
    signature,
    SHA,
    close_scores,
    CASES,
    SEEDS,
    TARGETS,
    atomic,
)
from plan4 import PACKAGE, BASELINE
import pipeline4 as flow
import exports4 as ex
import readback3
import sbr_probe4
import probes3
import native3 as n
from runtime3 import jobs, screens


def identities(row, winner):
    return dict(zip(n.FBR, (row[BASELINE], row[winner])))


def one(root, arg, key, phys, winner, table, emit, smoke=False, dev=False):
    name = key.split("-")[0]
    where = root / "validation" / key
    result = dict(key=key, gpu={}, ggx={}, sbr={})
    for label in (BASELINE, winner, *cfg.SBR_PROBES):
        blob = ex.load(flow.get_case(root, key), label, table[label])
        token = [key, SHA(blob), signature(material_hash(phys)), smoke, label]
        emit(f"{key} {label} Vulkan parity")
        if label in cfg.SBR_PROBES:
            result["sbr"][label] = flow.cache(
                where / (label + ".json"),
                token,
                lambda: sbr_probe4.run(where / label, arg.exe, blob, dev),
            )
        else:
            result["gpu"][label] = flow.cache(
                where / (label + ".json"),
                token,
                lambda: readback3.run(arg.exe, where / label, blob, name, phys, arg.assets, smoke),
            )
            result["ggx"][label] = flow.cache(
                where / (label + "_lights.json"), token, lambda: probes3.run(phys, blob, emit, smoke)
            )
    result["paired"] = probes3.compare(result["ggx"][BASELINE], result["ggx"][winner], smoke)
    check_one(result, key, winner, table, material_hash(phys), smoke, dev)
    return result


def check_one(x, key, winner, table, material, smoke=False, dev=False):
    pair = {BASELINE, winner}
    require(
        x["key"] == key
        and len(pair) == 2
        and set(x["sbr"]) == set(cfg.SBR_PROBES)
        and set(x["gpu"]) == set(x["ggx"]) == pair,
        "Vulkan cell set",
    )
    for tag in pair:
        g = x["gpu"][tag]
        t = x["ggx"][tag]
        readback3.verify(g, key.split("-")[0], table[tag], smoke)
        require(
            (dev or "5060 ti" in g["device"]["gpu"].lower())
            and t["source_sha"] == signature(material)
            and t["payload_sha"] == table[tag],
            "GGX source",
        )
    for tag in cfg.SBR_PROBES:
        sbr_probe4.verify(x["sbr"][tag], table[tag], dev)
    expected = probes3.compare(x["ggx"][BASELINE], x["ggx"][winner], smoke)
    require(close_scores(expected, x["paired"]), "changed GGX comparison")


def verify_validation(dest, q, link, emit=lambda x: None):
    doc = flow.validate_manifest(dest, "validation", q["receipt"])
    require(set(doc["parts"]) == set(CASES), "missing GPU cells")
    for i, key in enumerate(CASES, 1):
        if i % 10 == 0:
            emit(f"checking GPU records {i}/{len(CASES)}")
        item = flow.load_piece(dest, key, doc["parts"][key])
        check_one(
            item, key, q["freeze"]["winner"], link[key], q["spec"]["materials"][key.split("-")[0]]
        )
    return doc


def validate(root, arg, q, link, emit):
    dest = PACKAGE / "validation"
    if not (dest / "manifest.json").exists():
        parts = {}
        for i, key in enumerate(CASES, 1):
            emit(f"native {i}/{len(CASES)} {key}")
            name = key.split("-")[0]
            phys = source(name, arg.assets)
            require(material_hash(phys) == q["spec"]["materials"][name], "different inputs")
            data = one(root, arg, key, phys, q["freeze"]["winner"], link[key], emit)
            parts[key] = flow.write_piece(dest, key, data)
            del data, phys
            gc.collect()
        flow.finish(dest, "validation", parts, q["receipt"])
    doc = verify_validation(dest, q, link, emit)
    emit("VERIFIED validation " + doc["receipt"])
    return doc


def publish_images(where, record, write):
    dest = PACKAGE / "screens"
    table = screens(record)
    require(len(table) == 48, "expected 48 replay screenshots")
    for key, (relative, h) in table.items():
        path = dest / key
        if write and not path.is_file():
            atomic(path, flow.checked(where / relative, h))
        flow.checked(path, h)
    require({x.name for x in dest.iterdir()} == set(table), "unexpected screenshots")


def verify_benchmark(dest, q, link, v):
    doc = flow.validate_manifest(dest, "benchmark", q["receipt"])
    require(
        doc["validation"] == v["receipt"] and doc["seed"] == SEEDS[0] and doc["budget"] == 9000,
        "timing binding",
    )
    require(
        set(doc["parts"]) == {"rd-" + name for name in TARGETS} | {k for k, _, _ in jobs()},
        "incomplete timings",
    )

    old = n._archive()
    manifest = n.pl.read(n.pl.HERE / "data/manifest.json")
    require(
        doc["controls"]
        == dict(
            archive=n.bench.RAW28,
            targets=dict(TARGETS),
            surfaces=dict(old["counts"]),
            fr1_ubo=dict(old["fr1"]),
            generation=n.MODELS_KEY,
            code=manifest["run"]["signature"],
        ),
        "historical controls changed",
    )

    def get(key):
        return flow.load_piece(dest, key, doc["parts"][key])

    computes = {name: get("rd-" + name) for name in TARGETS}
    for name, z in computes.items():
        fps = link[f"{name}-{SEEDS[0]}"]
        require(z["payloads"] == identities(fps, q["freeze"]["winner"]), "timed wrong material")
    scenes = []
    for k, size, step in jobs():
        x = get(k)
        require(x["size"] == list(size) and x["step"] == step, "wrong resolution or step")
        scenes.append(x)
    n.verify_pairing(computes, scenes)
    publish_images(None, scenes[0], False)
    return doc


def benchmark(root, arg, q, link, v, emit):
    dest = PACKAGE / "benchmark"
    if not (dest / "manifest.json").exists():
        controls = n.preflight(arg.models28)
        pairs = {}
        for name in TARGETS:
            key = f"{name}-{SEEDS[0]}"
            pairs[name] = flow.get_pair(root, key, link, q["freeze"]["winner"])
        base = root / "benchmark"
        parts = {}
        computes = {}
        # Keep driver and protocol smoke independent of later balanced passes.
        emit("replay smoke with actual material models")

        def trial():
            c = n.compute(
                base / "pilot-rd", arg.exe, arg.models28, "floor", *pairs["floor"], smoke=True
            )
            s = n.scene(
                base / "pilot-scene",
                arg.exe,
                arg.models28,
                arg.assets,
                pairs,
                *n.IMAGE_SIZE,
                0,
                smoke=True,
            )
            return dict(compute=c, scene=s)

        pilot = flow.cache(base / "pilot.json", q["receipt"], trial)
        n.verify_compute(pilot["compute"], True)
        n.verify_scene(pilot["scene"], *n.IMAGE_SIZE, 0, True)
        for name, pair in pairs.items():
            k = "rd-" + name
            emit(f"native RD {name} {len(n.PATTERNS)} patterns x {n.RD_ROUNDS} rounds")
            x = flow.cache(
                base / (k + ".json"),
                [q["receipt"], k],
                lambda: n.compute(base / k, arg.exe, arg.models28, name, *pair),
            )
            n.verify_compute(x)
            computes[name] = x
            parts[k] = flow.write_piece(dest, k, x)
        scenes = []
        for k, size, step in jobs():
            emit(f"Sponza {size} {step}")
            x = flow.cache(
                base / (k + ".json"),
                [q["receipt"], k],
                lambda: n.scene(base / k, arg.exe, arg.models28, arg.assets, pairs, *size, step),
            )
            n.verify_scene(x, *size, step)
            if step == "images":
                publish_images(base / k, x, True)
            scenes.append(x)
            parts[k] = flow.write_piece(dest, k, x)
        n.verify_pairing(computes, scenes, pairs)
        flow.finish(
            dest,
            "benchmark",
            parts,
            q["receipt"],
            validation=v["receipt"],
            controls=controls,
            seed=SEEDS[0],
            budget=9000,
        )
    doc = verify_benchmark(dest, q, link, v)
    emit("VERIFIED benchmark " + doc["receipt"])
