"""Independent GPU parity, offline filtering and native performance. No tuning after lock."""

from pathlib import Path
import gc
import math
from plan3 import (
    np,
    require,
    signature,
    PACKAGE,
    SEEDS,
    TARGETS,
    CASES,
    STEPS,
    source,
    material_hash,
    SHA,
    code,
    atomic,
    prev,
    close_scores,
)
import pipeline3 as flow
import measures3 as me
import readback3
import probes3
import native3 as n


def identities(row, winner):
    return dict(zip(n.FBR, (row["fast"], row[winner])))


def check_timing(timing, fps, smoke=False):
    order = [1, 5, 9] if smoke else [1, 5, 9, 5, 9, 1, 9, 1, 5]
    expect = {1: "fast", 5: "five_safe", 9: "nine_safe"}
    require(
        [t["count"] for t in timing] == order
        and all(
            t["sha"] == fps[expect[t["count"]]] and math.isfinite(t["seconds"]) and t["seconds"] > 0
            for t in timing
        ),
        "encoder timing sequence",
    )


def one(root, arg, key, total, name, phys, winner, fps, where, emit, smoke=False):
    """Standalone comparison. The same two payloads are used for GPU, GGX and timing."""
    pair = flow.check_pair(root / "cases" / key, {str(total): fps}, winner, total)
    result = {"gpu": {}}
    source_id = signature(material_hash(phys))
    probe = total == 9000 or smoke
    if probe:
        result["ggx"] = {}
    for tag, buf in zip(("fast", winner), pair):
        stamp = [SHA(buf), name, source_id, smoke]
        emit(f"{key}/{total} {tag} Vulkan full-chain check")
        rec = flow.cache(
            where / (tag + "-read.json"),
            stamp,
            lambda: readback3.run(arg.exe, where / tag, buf, name, phys, arg.assets, smoke),
        )
        readback3.verify(rec, name, SHA(buf), smoke)
        result["gpu"][tag] = rec
        if probe:
            emit(f"{key}/{total} {tag} CPU shading and filtering")
            result["ggx"][tag] = flow.cache(
                where / (tag + "-lights.json"), stamp, lambda: probes3.run(phys, buf, emit, smoke)
            )
    if probe:
        result["paired"] = probes3.compare(result["ggx"]["fast"], result["ggx"][winner], smoke)
    return result


def check_one(name, r, winner, fps, physical, probe, smoke=False):
    require(set(r) == ({"gpu", "ggx", "paired"} if probe else {"gpu"}), "readback fields")
    tags = {"fast", winner}
    require(set(r["gpu"]) == tags, "missing GPU readback")
    for label in tags:
        readback3.verify(r["gpu"][label], name, fps[label], smoke)
    if probe:
        require(set(r["ggx"]) == tags, "incomplete lighting pair")
        for label, b in r["ggx"].items():
            require(
                b["source_sha"] == signature(physical) and b["payload_sha"] == fps[label],
                "wrong filter source",
            )
        actual = probes3.compare(r["ggx"]["fast"], r["ggx"][winner], smoke)
        require(close_scores(actual, r["paired"]), "wrong lighting comparison")


def verify_validation(folder, q, link, emit=lambda _: None):
    doc = flow.validate_manifest(folder, "validation", q["receipt"])
    require(set(doc["parts"]) == set(CASES), "missing GPU cells")
    for i, key in enumerate(CASES, 1):
        if i % 10 == 0:
            emit(f"verifying native validation {i}/{len(CASES)}")
        r = flow.load_piece(folder, key, doc["parts"][key])
        name = key.split("-")[0]
        require(r["key"] == key and set(r["checks"]) == set(map(str, STEPS)), "incomplete GPU budgets")
        for num, t in r["checks"].items():
            check_one(
                name, t, q["freeze"]["winner"], link[key][num], q["spec"]["materials"][name], num == "9000"
            )
        check_timing(r["timing"], link[key]["9000"])
    return doc


def validate(root, arg, q, link, traces, emit):
    dest = PACKAGE / "validation"
    winner = q["freeze"]["winner"]
    if not (dest / "manifest.json").exists():
        parts = {}
        for i, key in enumerate(CASES, 1):
            emit(f"validation {i}/{len(CASES)} {key}")
            where = root / "validation" / key
            name = key.split("-")[0]
            phys = source(name, arg.assets)
            require(material_hash(phys) == q["spec"]["materials"][name], "changed source")
            tests = {}
            for total in STEPS:
                tests[str(total)] = one(
                    root,
                    arg,
                    key,
                    total,
                    name,
                    phys,
                    winner,
                    link[key][str(total)],
                    where / str(total),
                    emit,
                )
            loc = flow.loc(root, key, 9000)
            g, _ = flow.state_from(loc / "float", traces[key]["9000"]["final"])
            fps = link[key]["9000"]
            fast = flow.checked(loc / "fast.bin", fps["fast"])
            expected = {k: dict(fp=dict(sha=v)) for k, v in fps.items()}
            timing = flow.cache(
                where / "timing.json", fps, lambda: me.time_encoders(g, fast, phys, expected, emit)
            )
            check_timing(timing, fps)
            parts[key] = flow.write_piece(dest, key, dict(key=key, checks=tests, timing=timing))
            del tests, phys, g, fast
            gc.collect()
        flow.finish(dest, "validation", parts, q["receipt"])
    doc = verify_validation(dest, q, link, emit)
    emit("VERIFIED validation " + doc["receipt"])
    return doc


def jobs():
    yield "images", n.IMAGE_SIZE, "images"
    yield "mask", n.MASK_SIZE, "mask"
    # Rotate the resolution that goes first each row to limit clock and thermal drift.
    for step in range(n.ROUNDS):
        for j in range(len(n.SIZES)):
            size = n.SIZES[(step + j) % len(n.SIZES)]
            yield f"w{size[0]}-{step}", size, step


def screens(record):
    return {
        f"{label}-{track}-{i}.png": (Path(label) / f"{track}-{i}.png", v)
        for label, tracks in record["samples"].items()
        for track, frames in tracks.items()
        for i, v in enumerate(frames)
    }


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

    def get(key):
        return flow.load_piece(dest, key, doc["parts"][key])

    computes = {name: get("rd-" + name) for name in TARGETS}
    for name, z in computes.items():
        fps = link[f"{name}-{SEEDS[0]}"]["9000"]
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
            pairs[name] = flow.check_pair(root / "cases" / key, link[key], q["freeze"]["winner"], 9000)
        base = root / "benchmark"
        parts = {}
        computes = {}
        # Keep driver and protocol smoke independent of later balanced passes.
        emit("replay smoke with actual material models")

        def trial():
            c = n.compute(base / "pilot-rd", arg.exe, arg.models28, "floor", *pairs["floor"], smoke=True)
            s = n.scene(
                base / "pilot-scene", arg.exe, arg.models28, arg.assets, pairs, *n.IMAGE_SIZE, 0, smoke=True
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
